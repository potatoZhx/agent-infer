"""Use the Stage B v2.3.5 read-only guard for the directly assigned Phase B."""
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

import stage_b_v235_guard as guard

OUT, TREE, HEAD = guard.OUT, guard.TREE, guard.HEAD
PROBE, _, _ = guard.workload("qwen38", "probe")
REPLAY, _, _ = guard.workload("qwen38", "replay")
GATES = (
    "external_restore_observed",
    "both_full_boundaries_external",
    "identical_continuation",
    "distinct_cold_outputs",
)


def require_tree():
    state = guard.prior.tree_state()
    if state != {"head": HEAD, "status_porcelain": ""}:
        raise RuntimeError(f"Unexpected worktree state {state}")
    return state


def available(row):
    return not (row["compute_pids"] or row["graphics_pids"] or row["sm_pct"])


def select_gpu(preferred):
    while True:
        hour = int(guard.checked_cst()[11:13])
        eligible = range(4, 8) if hour >= 23 or hour < 5 else range(8)
        if preferred is not None:
            eligible = [preferred] if preferred in eligible else []
        samples = []
        for gpu in eligible:
            try:
                handle, row = guard.gpu_sample(gpu)
            except ValueError:
                continue
            samples.append((handle, row))
        free = [(handle, row) for handle, row in samples if available(row)]
        if free:
            handle, row = min(free, key=lambda sample: (sample[1]["used_mib"], -sample[1]["gpu"]))
            return handle, row, [entry for _, entry in samples]
        print(f"{guard.checked_cst()} waiting for an eligible clean GPU {preferred}: "
              f"{json.dumps([row for _, row in samples])}", flush=True)
        time.sleep(60)


def launch(mode, preferred=None):
    dest, limit, args = guard.workload("qwen38", mode)
    state = require_tree()
    while True:
        _, selection, samples = select_gpu(preferred)
        gpu = selection["gpu"]
        handle, selected = guard.gpu_sample(gpu)
        if selected["uuid"] == selection["uuid"] and available(selected):
            break
    cmd = ["/usr/bin/gpu", "run", "-G", str(gpu), "-t", limit, "--", guard.PYTHON, *args]
    inputs = [args[0], __file__, guard.__file__, guard.prior.__file__,
              OUT / "run_stage_b_v2.py"]
    hashes = subprocess.check_output(["sha256sum", *dict.fromkeys(map(str, inputs))], text=True)
    with dest.with_suffix(".preflight.log").open("x") as log:
        print(f"CST {guard.checked_cst(gpu)}", file=log)
        print(f"worktree_HEAD={state['head']}\nworktree_status_porcelain={state['status_porcelain']}", file=log)
        print(f"selected={json.dumps(selected)}", file=log)
        print(f"command={shlex.join(cmd)}", file=log)
        print(hashes, end="", file=log)
        print(f"selection_samples={json.dumps(samples)}", file=log)
    print(f"{guard.checked_cst(gpu)} {mode} selected physical GPU {gpu} ({selected['uuid']})", flush=True)
    status = guard.run(dest, gpu, handle, selected["uuid"], cmd, "qwen38", mode)
    _, release = guard.gpu_sample(gpu)
    with dest.with_suffix(".post-release-gpu.log").open("x") as log:
        print(f"CST {guard.checked_cst(gpu)}", file=log)
        print(json.dumps(release), file=log)
    return gpu, status, release


def parity_audit(gpu, status, release):
    ref = guard.parity.ref
    receipt_path = PROBE / "generation-host.json"
    ready_path = PROBE / "ready.metrics"
    contract_path = PROBE / "contract.json"
    receipt = guard.parity.read(receipt_path)
    contract = guard.parity.read(contract_path)
    ready = ready_path.read_text().splitlines() if ready_path.exists() else []
    cache = next(((i, line) for i, line in enumerate(ready, 1)
                  if line.startswith("vllm:cache_config_info{")), None)
    blocks = None
    if cache:
        match = re.search(r'\bnum_gpu_blocks="(\d+)"', cache[1])
        blocks = int(match[1]) if match else None
    slots = None if blocks is None else blocks - 1
    gates = [(key, receipt.get(key) is True, ref(receipt_path)) for key in GATES]
    gates.append(("usable_gpu_slots", slots == 1483, ref(ready_path, cache[0], cache[0]) if cache else ref(ready_path)))
    terminal_path = PROBE.with_suffix(".terminal-audit.log")
    checkpoint_path = PROBE.with_suffix(".checkpoints.jsonl")
    followup_path = PROBE.with_suffix(".post-release-gpu.log")
    rows = [json.loads(line) for line in checkpoint_path.read_text().splitlines()[1:]]
    terminal = rows[-1]
    terminal_clean = terminal.get("compute_pids") == terminal.get("graphics_pids") == []
    followup_clean = release.get("compute_pids") == release.get("graphics_pids") == []
    clean = guard.prior.tree_state() == {"head": HEAD, "status_porcelain": ""}
    guard_errors = sum("monitor_error" in row for row in rows)
    foreign = sorted({pid for row in rows for pid in row.get("foreign_gpu_pids", [])})
    unresolved = sorted({pid for row in rows for pid in row.get("unresolved_gpu_pids", [])})
    contract_ok = contract.get("revision") == HEAD and str(contract.get("gpu")) == str(gpu)
    count = sum(ok for _, ok, _ in gates)
    passed = (status == 0 and count == 5 and contract_ok and clean and terminal_clean
              and followup_clean and not (guard_errors or foreign or unresolved))
    with PROBE.with_suffix(".parity-audit.log").open("x") as log:
        print(f"Physical GPU {gpu}. Scheduler exit={status}. {ref(PROBE.with_suffix('.launch.log'))}", file=log)
        for name, ok, evidence in gates:
            value = slots if name == "usable_gpu_slots" else receipt.get(name)
            print(f"{name}={'PASS' if ok else 'FAIL'} ({value}). {evidence}", file=log)
        print(f"Checks passed={count}/5. Probe contract verified={contract_ok}. {ref(contract_path)}", file=log)
        print(f"Guard polls={len(rows)}, errors={guard_errors}, foreign={foreign}, "
              f"unresolved={unresolved}. {ref(checkpoint_path)}", file=log)
        print(f"Terminal release={terminal_clean}; clean worktree={clean}. {ref(terminal_path)}", file=log)
        print(f"Follow-up release={followup_clean}. {ref(followup_path)}", file=log)
        print(f"Parity gate {'PASS' if passed else 'FAIL'}.", file=log)
    return passed


def main():
    for dest in (PROBE, REPLAY):
        artifacts = set(OUT.glob(f"{dest.name}.*")) - {Path(__file__).resolve()}
        if dest.exists() or artifacts:
            raise FileExistsError(dest)
    require_tree()
    guard.checked_cst()
    guard.nv.nvmlInit()
    try:
        gpu, status, release = launch("probe")
        if not parity_audit(gpu, status, release):
            print(f"FAIL Probe 03. {PROBE.with_suffix('.parity-audit.log')}", flush=True)
            return 1
        print(f"PASS Probe 03. {PROBE.with_suffix('.parity-audit.log')}", flush=True)
        _, status, _ = launch("replay", gpu)
        print(f"Attempt 03 scheduler exit={status}. {REPLAY.with_suffix('.terminal-audit.log')}", flush=True)
        return status
    finally:
        guard.nv.nvmlShutdown()


if __name__ == "__main__":
    raise SystemExit(main())
