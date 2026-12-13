"""Audit the saved Stage B v2.3.4 probe results against the user gates."""
import argparse
import json
import re
from pathlib import Path

import pynvml as nv
from stage_b_v234_guard import HEAD, gpu_pids, stamp, tree_state

OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def line_match(path, pattern):
    return next((i for i, line in enumerate(path.read_text().splitlines(), 1)
                 if re.search(pattern, line)), 1)


def ref(path, first=1, last=None):
    if not path.exists():
        return "Missing artifact " + path.name
    if last is None:
        with path.open(errors="replace") as log:
            last = max(1, sum(1 for _ in log))
    return f"`{path}:{first}-{last}`"


def gemma(dest, gpu, status, launch):
    results = {arm: read(dest / arm / "result.json") for arm in ("vanilla", "clean_joint")}
    rows, checks = [], {}
    for arm, data in results.items():
        path = dest / arm / "result.json"
        hbm = external = total = blocks = cached = None
        if data:
            hbm = data["after"]["prefix_cache_hits_total"] - data["before"]["prefix_cache_hits_total"]
            external = data["external_hits"]
            total = hbm + external
            blocks = data["loaded_blocks"]
            cached = data["restored_usage"]["prompt_tokens_details"]["cached_tokens"]
        if arm == "clean_joint":
            checks["restored_hit_gate"] = total == 1248 and external > 0
        rows.append(f"{arm} restored hbm_hits={hbm}, external_hits={external}, total_hits={total}, "
                    f"response_cached_tokens={cached}, h2d_blocks={blocks}. {ref(path)}")
        contract = read(dest / arm / "contract.json")
        checks[f"{arm}_contract"] = contract.get("revision") == HEAD and str(contract.get("gpu")) == str(gpu)
    for kind in ("cold", "hbm", "restored"):
        key = f"{kind}_ids"
        a, b = (data.get(key, []) for data in results.values())
        checks[f"{kind}_parity"] = len(a) == len(b) == 32 and a == b
        spans = []
        for arm in results:
            path = dest / arm / "result.json"
            if path.exists():
                start = line_match(path, f'"{key}"')
                spans.append(ref(path, start, start + 33))
            else:
                spans.append(ref(path))
        rows.append(f"{kind} 32-token parity={checks[f'{kind}_parity']}, token_counts={len(a)}/{len(b)}. "
                    + " ".join(spans))
    expected_assert = status == 1 and re.search(r"^AssertionError: clean_joint: external_hits=\d+", launch, re.M)
    checks["probe_exit"] = status == 0 or bool(expected_assert)
    source = OUT / "probe_gemma3_v2.py"
    rows.extend((f"Checks {json.dumps(checks)}.",
                 f"The probe writes arm results before its 1,024 external-hit assertion. "
                 f"Expected internal assertion observed={bool(expected_assert)}. {ref(source, 196, 243)}"))
    return rows, all(checks.values())


def qwen(dest, gpu, status):
    path = dest / "generation-host.json"
    data = read(path)
    contract = read(dest / "contract.json")
    gates = ("external_restore_observed", "both_full_boundaries_external",
             "identical_continuation", "distinct_cold_outputs")
    checks = {key: data.get(key) is True for key in gates}
    checks["probe_exit_zero"] = status == 0
    passed = sum(checks.values())
    verified_contract = contract.get("revision") == HEAD and str(contract.get("gpu")) == str(gpu)
    rows = [f"{key}={value}. {ref(path)}" for key, value in checks.items() if key != "probe_exit_zero"]
    rows.extend((f"probe_exit_zero={checks['probe_exit_zero']}. Checks passed={passed}/5.",
                 f"Probe contract verified={verified_contract}. {ref(dest / 'contract.json')}"))
    return rows, passed == 5 and verified_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("gemma3", "qwen38"))
    parser.add_argument("gpu", type=int, choices=range(4, 8))
    args = parser.parse_args()
    attempt = "13" if args.model == "gemma3" else "03"
    dest = OUT / f"probe-v2-{args.model}-{attempt}"
    launch_path = dest.with_suffix(".launch.log")
    launch = launch_path.read_text()
    status = int(re.findall(r"^gpu run exit status: (-?\d+)$", launch, re.M)[-1])
    nv.nvmlInit()
    try:
        pids = gpu_pids(nv.nvmlDeviceGetHandleByIndex(args.gpu))
    finally:
        nv.nvmlShutdown()
    state = tree_state()
    audit = dest.with_suffix(".terminal-audit.log")
    with audit.open("x") as log:
        print(f"CST {stamp()}\nphysical_gpu={args.gpu}\ngpu_run_exit={status}", file=log)
        print(json.dumps(pids), file=log)
        print(json.dumps(state), file=log)
    if args.model == "gemma3":
        rows, passed = gemma(dest, args.gpu, status, launch)
    else:
        rows, passed = qwen(dest, args.gpu, status)
    launch_ref = ref(launch_path)
    passed = passed and state == {"head": HEAD, "status_porcelain": ""} and not any(pids.values())
    with dest.with_suffix(".parity-audit.log").open("x") as log:
        print(f"Physical GPU {args.gpu}. Scheduler exit={status}. {launch_ref}", file=log)
        print(*rows, sep="\n", file=log)
        print(f"Terminal release and worktree. {ref(audit)}", file=log)
        print(f"Parity gate {'PASS' if passed else 'FAIL'}.", file=log)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
