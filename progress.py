"""Writes training progress to run/progress.json and run/events.log for monitor.py to show.

Create the file run/STOP to stop training cleanly: the trainer saves a checkpoint and exits.
"""
import json
import os
import time


RUN_DIR = "run"


def event(msg: str):
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(os.path.join(RUN_DIR, "events.log"), "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")


try:
    from transformers import TrainerCallback
except ImportError:  # queue_runs.py imports this file without needing transformers
    TrainerCallback = object


class ProgressCallback(TrainerCallback):
    def __init__(self, info: dict):
        self.info = info  # model, data, hub repo, clip counts: shown in the monitor header
        self.state = {"status": "starting", "losses": [], "evals": []}
        self.t0 = time.time()
        self.step0 = 0
        os.makedirs(RUN_DIR, exist_ok=True)
        stop = os.path.join(RUN_DIR, "STOP")
        if os.path.exists(stop):
            os.remove(stop)

    def _write(self, state, **extra):
        elapsed = time.time() - self.t0
        done = state.global_step - self.step0
        left = state.max_steps - state.global_step
        self.state.update(
            info=self.info, step=state.global_step, max_steps=state.max_steps,
            epoch=state.epoch or 0, elapsed=elapsed, updated=time.time(),
            sec_per_step=elapsed / done if done else None,
            eta=elapsed / done * left if done else None, **extra)
        _save(self.state)

    def on_train_begin(self, args, state, control, **kw):
        self.t0, self.step0 = time.time(), state.global_step
        self.state["num_epochs"] = args.num_train_epochs
        self.state["started"] = time.time()
        event(f"Training started at step {state.global_step} of {state.max_steps}"
              + (" (resumed)" if state.global_step else ""))
        self._write(state, status="training")

    def on_step_end(self, args, state, control, **kw):
        if os.path.exists(os.path.join(RUN_DIR, "STOP")):
            event("Stop requested: saving a checkpoint, then stopping")
            control.should_save = True
            control.should_training_stop = True
            self.state["status"] = "stopping"
        if state.global_step % 5 == 0 or control.should_training_stop:
            self._write(state)
        return control

    def on_log(self, args, state, control, logs=None, **kw):
        logs = logs or {}
        if "loss" in logs:
            self.state["losses"].append([state.global_step, logs["loss"]])
            self.state["loss"] = logs["loss"]
            self.state["lr"] = logs.get("learning_rate")
            event(f"Step {state.global_step}: loss {logs['loss']:.4f}")
        if "eval_wer" in logs:
            wer, cer = logs["eval_wer"], logs.get("eval_cer")
            self.state["evals"].append([state.global_step, wer, cer])
            self.state["wer"], self.state["cer"] = wer, cer
            best = min(e[1] for e in self.state["evals"])
            self.state["best_wer"] = best
            event(f"Step {state.global_step}: test score {wer:.1f}% words wrong, {cer:.1f}% letters wrong"
                  + ("  (best so far)" if wer == best else ""))
        self._write(state)

    def on_save(self, args, state, control, **kw):
        event(f"Step {state.global_step}: checkpoint saved"
              + ("" if not args.push_to_hub else " and uploading to Hugging Face"))

    def on_train_end(self, args, state, control, **kw):
        status = "stopped" if self.state.get("status") == "stopping" else "finished"
        event(f"Training {status} at step {state.global_step}")
        self._write(state, status=status)


def mark(status: str, msg: str, reset: bool = False, **extra):
    """Set status outside the trainer (loading data, uploading, error)."""
    path = os.path.join(RUN_DIR, "progress.json")
    os.makedirs(RUN_DIR, exist_ok=True)
    state = {"losses": [], "evals": []}
    if not reset:
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, ValueError):
            pass
    state.update(extra)
    state.update(status=status, updated=time.time())
    _save(state)
    event(msg)


def _save(state):
    """Replace progress.json. On Windows this fails while the monitor is reading it, so retry,
    and never let a progress file stop the training."""
    path = os.path.join(RUN_DIR, "progress.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f)
    for _ in range(20):
        try:
            os.replace(path + ".tmp", path)
            return
        except PermissionError:
            time.sleep(0.05)
