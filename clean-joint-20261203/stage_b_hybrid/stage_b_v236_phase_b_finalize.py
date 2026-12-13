"""Corroborate Probe 04 terminal ownership and submit the replay after verified parity."""
import json
import time

import stage_b_v236_phase_b_guard as run

PROBE, REPLAY = run.PROBE, run.REPLAY
ownership = run.ownership


def ownership_with_raw_pids(dest, row):
    return dict(ownership(dest, row), compute_pids=row["compute_pids"], graphics_pids=row["graphics_pids"])


def completed_probe():
    checkpoints = PROBE.with_suffix(".checkpoints.jsonl")
    parity = PROBE.with_suffix(".parity-audit.log")
    offset = 0
    terminal = None
    while terminal is None:
        for offset, raw in run.prior.complete_lines(checkpoints, offset):
            row = json.loads(raw)
            if row["action"] == "start":
                gpu = row["gpu"]
            elif row["action"] == "terminal":
                terminal = row
        if terminal is None:
            time.sleep(1)
    expected_uuid = json.loads(checkpoints.read_text().splitlines()[0])["gpu_uuid"]
    corroboration = run.sample(gpu)
    while not parity.exists() or not parity.read_text().endswith(("Parity gate PASS.\n", "Parity gate FAIL.\n")):
        time.sleep(1)
    return gpu, terminal, expected_uuid, corroboration


def main():
    run.guard.checked_cst()
    run.guard.nv.nvmlInit()
    try:
        gpu, terminal, expected_uuid, corroboration = completed_probe()
        source = PROBE.with_suffix(".checkpoints.jsonl")
        parity = PROBE.with_suffix(".parity-audit.log")
        # The in-process guard checked both NVML lists. The probe logger omitted
        # the two raw lists and retained their partition into three PID classes.
        classes = ("owned_gpu_pids", "foreign_gpu_pids", "unresolved_gpu_pids")
        empty_union = all(terminal.get(key) == [] for key in classes)
        corrected = dict(terminal)
        if empty_union and "monitor_error" not in terminal:
            corrected.update(compute_pids=[], graphics_pids=[])
        independent = PROBE.with_suffix(".terminal-gpu-verification.log")
        with independent.open("x") as log:
            print(f"CST {run.guard.checked_cst(gpu)}", file=log)
            print(json.dumps(corroboration), file=log)
        followup = json.loads(PROBE.with_suffix(".post-release-gpu.log").read_text().splitlines()[1])
        corroborated = (run.released(corroboration) and run.released(followup)
                        and corroboration.get("uuid") == followup.get("uuid") == expected_uuid)
        terminal_path = PROBE.with_suffix(".terminal-audit.log")
        with terminal_path.open("a") as log:
            print("Terminal PID evidence. The monitor classified the complete NVML union into owned, "
                  "foreign and unresolved PIDs. All three lists must be empty to infer two empty raw lists.", file=log)
            print(f"terminal_pid_classes_empty={empty_union} independently_corroborated={corroborated} "
                  f"{run.guard.parity.ref(source)} {run.guard.parity.ref(independent)}", file=log)
            print(json.dumps({key: corrected.get(key) for key in ("compute_pids", "graphics_pids")}), file=log)
        parity.rename(PROBE.with_suffix(".initial-parity-audit.log"))
        release = followup if corroborated else {}
        passed = run.parity_audit(gpu, terminal["gpu_run_exit"], corrected, release)
        print(f"Verified Probe 04 {'PASS' if passed else 'FAIL'}. {parity}", flush=True)
        if not passed:
            return 1
        if REPLAY.exists() or REPLAY.with_suffix(".launch.log").exists():
            raise FileExistsError(REPLAY)
        run.ownership = ownership_with_raw_pids
        _, status, _, _ = run.launch(REPLAY, "3h", [run.OUT / "run_stage_b_v2.py", "qwen38-64x32", "clean_joint", "03"], gpu)
        print(f"Attempt 03 scheduler exit={status}. {REPLAY.with_suffix('.terminal-audit.log')}", flush=True)
        return status
    finally:
        run.guard.checked_cst()
        run.guard.nv.nvmlShutdown()


if __name__ == "__main__":
    raise SystemExit(main())
