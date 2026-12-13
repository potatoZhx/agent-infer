"""Observe Attempt 02 inside its GPU reservation and signal only a confirmed stall."""

import argparse
import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CST = ZoneInfo("Asia/Shanghai")
THROUGHPUT = re.compile(
    rb"(\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*Avg prompt throughput: (\d+\.\d+) tokens/s, "
    rb"Avg generation throughput: (\d+\.\d+) tokens/s"
)
FATAL = re.compile(rb"\b(?:ERROR|FATAL)\b|CUDA error|Traceback \(most recent call last\):")


def new_lines(path, offset):
    if not path.exists():
        return
    with path.open("rb") as stream:
        stream.seek(offset)
        while (line := stream.readline()).endswith(b"\n"):
            yield stream.tell(), line


class Monitor:
    def __init__(self, dest):
        self.events = dest / "events.jsonl"
        self.engine = dest / "engine.log"
        self.event_offset = self.engine_offset = self.engine_line = 0
        self.event_size = None
        self.unchanged_since = time.monotonic()
        self.window_started = self.last_event = self.last_error = None
        self.sends = self.responses = self.failed = self.programs = 0
        self.ended = False
        self.zero_count = 0
        self.first_zero = self.last_zero = None

    def snapshot(self):
        for offset, raw in new_lines(self.events, self.event_offset):
            event = json.loads(raw)
            self.event_offset = offset
            self.last_event = event["event"]
            match self.last_event:
                case "window_start":
                    self.window_started = event["unix_s"]
                case "send":
                    self.sends += 1
                case "response":
                    self.responses += 1
                    self.failed += not (
                        event["status"] == 200 and event["done"] and event["token_match"] and not event["error"]
                    )
                case "slot_finish":
                    self.programs += event["status"] == "completed" and not event["failures"]
                case "window_end":
                    self.ended = True

        stat = self.events.stat() if self.events.exists() else None
        if stat is not None and stat.st_size != self.event_size:
            self.event_size = stat.st_size
            self.unchanged_since = time.monotonic()
            self.zero_count = 0

        now = datetime.now(CST)
        replay = self.window_started is not None and stat is not None and self.sends and not self.ended
        for offset, raw in new_lines(self.engine, self.engine_offset):
            self.engine_offset = offset
            self.engine_line += 1
            if FATAL.search(raw):
                self.last_error = self.engine_line
            match = THROUGHPUT.search(raw)
            if not replay or match is None:
                continue
            stamp = datetime.strptime(f"{now.year}-{match[1].decode()}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST)
            if (stamp - now).days > 300:
                stamp = stamp.replace(year=stamp.year - 1)
            epoch = stamp.timestamp()
            if epoch < max(self.window_started, stat.st_mtime):
                continue
            if float(match[2]) != 0 or float(match[3]) != 0:
                self.zero_count = 0
                continue
            if not self.zero_count:
                self.first_zero = (epoch, self.engine_line)
            self.last_zero = (epoch, self.engine_line)
            self.zero_count += 1

        elapsed = time.monotonic() - self.unchanged_since
        span = self.last_zero[0] - self.first_zero[0] if self.zero_count else 0
        return {
            "time": now.isoformat(),
            "phase": "post-replay" if self.ended else "replay" if replay else "loading-or-warmup",
            "event_bytes": self.event_size,
            "last_event": self.last_event,
            "sends": self.sends,
            "responses": self.responses,
            "failed_responses": self.failed,
            "completed_programs": self.programs,
            "last_error_or_traceback_engine_line": self.last_error,
            "consecutive_zero_samples": self.zero_count,
            "zero_line_range": [self.first_zero[1], self.last_zero[1]] if self.zero_count else [],
            "zero_span_s": span,
            "unchanged_s": round(elapsed, 1),
            "stall_confirmed": bool(
                replay and self.sends > self.responses and self.zero_count >= 4 and span >= 240 and elapsed >= 240
            ),
        }


def run(dest, command):
    monitor = Monitor(dest)
    with dest.with_suffix(".checkpoints.jsonl").open("x", buffering=1) as log:
        job = subprocess.Popen(command)

        def forward_signal(sig, _frame):
            if job.poll() is None:
                job.send_signal(sig)

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, forward_signal)

        print(json.dumps({"time": datetime.now(CST).isoformat(), "guard_pid": os.getpid(),
                          "runner_pid": job.pid, "command": command}), file=log)
        next_checkpoint = 0.0
        signaled = False
        while job.poll() is None:
            try:
                record = monitor.snapshot()
                if time.monotonic() >= next_checkpoint:
                    print(json.dumps(record), file=log)
                    next_checkpoint = time.monotonic() + 60
                if record["stall_confirmed"] and not signaled:
                    record = monitor.snapshot()
                    if (
                        record["stall_confirmed"] and job.poll() is None
                        and monitor.events.stat().st_size == record["event_bytes"]
                    ):
                        print(json.dumps({**record, "action": "SIGINT", "runner_pid": job.pid}), file=log)
                        job.send_signal(signal.SIGINT)
                        signaled = True
            except (OSError, ValueError) as exc:
                print(json.dumps({"time": datetime.now(CST).isoformat(), "monitor_error": str(exc)}), file=log)
            try:
                job.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
        print(json.dumps({**monitor.snapshot(), "runner_exit": job.returncode}), file=log)
        return job.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(run(args.dest, args.command))
