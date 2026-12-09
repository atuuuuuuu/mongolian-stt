"""Runs the training jobs one after another. monitor.py starts this; run/STOP stops the queue too.

A finished job leaves run/done-<name>, so starting the queue again skips it and resumes the next one
(train.py itself resumes from the last Hugging Face checkpoint).
"""
import json
import os
import subprocess
import sys
import time

RUN_DIR = "run"


def event(msg):  # same format as progress.event, without importing transformers
    with open(os.path.join(RUN_DIR, "events.log"), "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

COMMON = ["--lora", "--epochs", "1", "--save-steps", "25", "--eval-steps", "0"]  # tests are too slow mid-run; scored after
JOBS = [
    # A: decoder half only. The encoder stays plain Whisper, so this is fast.
    ("decoder", ["--freeze-encoder", "--no-grad-ckpt", "--batch", "8", "--accum", "4",
                 "--hub-repo", "usukhbayar69/whisper-turbo-mn-decoder", "--out", "ckpt-decoder"]),
    # B: whole model, no activation checkpointing (faster); falls back to checkpointing if it runs out of memory.
    ("full", ["--no-grad-ckpt", "--batch", "4", "--accum", "8",
              "--hub-repo", "usukhbayar69/whisper-turbo-mn-lora", "--out", "ckpt"]),
]


def status():
    try:
        with open(os.path.join(RUN_DIR, "progress.json"), encoding="utf-8") as f:
            return json.load(f).get("status")
    except (OSError, ValueError):
        return None


def log_has_oom(start):
    with open(os.path.join(RUN_DIR, "train.log"), encoding="utf-8", errors="replace") as f:
        f.seek(start)
        return "OutOfMemoryError" in f.read()


def run(args):
    log = os.path.join(RUN_DIR, "train.log")
    start = os.path.getsize(log) if os.path.exists(log) else 0
    with open(log, "a", encoding="utf-8") as out:  # pythonw has no console: write to the log file
        code = subprocess.call([sys.executable, "train.py", *COMMON, *args], stdout=out,
                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return code, start


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    for name, args in JOBS:
        done = os.path.join(RUN_DIR, f"done-{name}")
        if os.path.exists(done):
            continue
        event(f"Queue: starting job '{name}' ({' '.join(args)})")
        for attempt in range(4):  # a crash retries from the last Hugging Face checkpoint
            code, start = run(args)
            if code == 0 and status() == "finished":
                break
            if status() == "stopped" or os.path.exists(os.path.join(RUN_DIR, "STOP")):
                event(f"Queue: job '{name}' stopped by you, queue stopped")
                return
            if "--no-grad-ckpt" in args and name == "full" and log_has_oom(start):
                event("Out of GPU memory: restarting with the memory-saving trick on (slower)")
                args = [a for a in args if a != "--no-grad-ckpt"]
            elif attempt < 3:
                event(f"Queue: job '{name}' crashed, retrying in 1 minute (try {attempt + 2} of 4)")
                time.sleep(60)
        else:
            event(f"Queue: job '{name}' failed 4 times, queue stopped")
            return
        open(done, "w").close()
    event("Queue: all jobs finished")


if __name__ == "__main__":
    main()
