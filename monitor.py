"""Training monitor: progress, scores, charts, GPU and a console, read from run/ (see progress.py).

    uv run pythonw monitor.py      (or double-click "Training Monitor.bat")

Start launches train.py in the background; closing this window does not stop training.
Stop asks the trainer to save a checkpoint and exit, so the next Start resumes from it.
"""
import json
import os
import subprocess
import sys
import time
import tkinter as tk
import webbrowser
from tkinter import font as tkfont

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "run")
PROGRESS, EVENTS, LOG, PID = (os.path.join(RUN, n) for n in ("progress.json", "events.log", "train.log", "train.pid"))

HUB_REPO = "usukhbayar69/whisper-turbo-mn-lora"
TRAIN_ARGS = ["queue_runs.py"]  # job list lives in queue_runs.py

C = dict(bg="#0f1115", panel="#171a21", line="#262b36", text="#e6e8ee", dim="#8b93a7",
         accent="#5b8cff", accent2="#8f6bff", good="#3ecf8e", warn="#f5b04b", bad="#ff6b6b",
         console="#0b0d11")
STATUS = {"training": ("Training", C["good"]), "loading": ("Loading data", C["accent"]),
          "starting": ("Starting", C["accent"]), "stopping": ("Stopping", C["warn"]),
          "stopped": ("Stopped", C["warn"]), "uploading": ("Uploading", C["accent"]),
          "finished": ("Finished", C["good"]), "error": ("Error", C["bad"]), "idle": ("Not running", C["dim"])}


def fmt_time(s):
    if s is None:
        return "-"
    s = int(s)
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f"{d}d {h}h" if d else f"{h}h {m}m" if h else f"{m}m {s % 60}s"


def pid_alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    return str(pid) in out


DATA_DIR = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", "datasets--tsejavhaa--mongolian-stt-clean")
DATA_GB = 5.0  # size of the training data download


def folder_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e9


def gpu_stats():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        util, used, total, temp = (float(x) for x in out.strip().split(","))
        return util, used / 1024, total / 1024, temp
    except Exception:
        return None


def launch() -> int:
    """Start train.py detached from this window, output to run/train.log. Returns the process id."""
    os.makedirs(RUN, exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")
    log.write(f"\n===== started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    log.flush()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    python = os.path.join(HERE, ".venv", "Scripts", "pythonw.exe")  # pythonw: no console window
    p = subprocess.Popen([python, *TRAIN_ARGS], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, creationflags=flags)
    with open(PID, "w") as f:
        f.write(str(p.pid))
    return p.pid


class Bar(tk.Canvas):
    """Rounded progress bar with a two-colour fill."""

    def __init__(self, master, **kw):
        super().__init__(master, height=22, bg=C["bg"], highlightthickness=0, **kw)
        self.frac = 0.0
        self.bind("<Configure>", lambda e: self.draw())

    def set(self, frac):
        self.frac = max(0.0, min(1.0, frac))
        self.draw()

    def _round(self, x0, x1, color):
        h, r = 22, 11
        self.create_oval(x0, 0, x0 + h, h, fill=color, outline=color)
        self.create_oval(x1 - h, 0, x1, h, fill=color, outline=color)
        if x1 - x0 > h:
            self.create_rectangle(x0 + r, 0, x1 - r, h, fill=color, outline=color)

    def draw(self):
        self.delete("all")
        w = self.winfo_width()
        self._round(0, w, C["line"])
        x1 = max(22, w * self.frac) if self.frac > 0 else 0
        if x1:
            steps = 24  # simple left-to-right gradient
            a, b = (int(C["accent"][i:i + 2], 16) for i in (1, 3, 5)), (int(C["accent2"][i:i + 2], 16) for i in (1, 3, 5))
            a, b = list(a), list(b)
            self._round(0, x1, C["accent"])
            for i in range(steps):
                t = i / (steps - 1)
                col = "#%02x%02x%02x" % tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))
                xa, xb = 11 + (x1 - 22) * i / steps, 11 + (x1 - 22) * (i + 1) / steps
                self.create_rectangle(xa, 0, xb + 1, 22, fill=col, outline=col)
            self._round(x1 - 22, x1, C["accent2"])


class Chart(tk.Canvas):
    def __init__(self, master, title, color, unit=""):
        super().__init__(master, height=170, bg=C["panel"], highlightthickness=0)
        self.title, self.color, self.unit, self.points = title, color, unit, []
        self.bind("<Configure>", lambda e: self.draw())

    def set(self, points):
        if points != self.points:
            self.points = points
            self.draw()

    def draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        self.create_text(14, 14, text=self.title, anchor="nw", fill=C["dim"], font=("Segoe UI", 10))
        pts = self.points
        if len(pts) < 2:
            self.create_text(w / 2, h / 2 + 8, text="waiting for data", fill=C["line"], font=("Segoe UI", 10))
            return
        L, R, T, B = 48, 14, 40, 26
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if y1 == y0:
            y1 += 1
        pad = (y1 - y0) * 0.1
        y0, y1 = y0 - pad, y1 + pad
        X = lambda x: L + (x - x0) / (x1 - x0 or 1) * (w - L - R)
        Y = lambda y: T + (y1 - y) / (y1 - y0) * (h - T - B)
        for i in range(4):
            v = y0 + (y1 - y0) * i / 3
            self.create_line(L, Y(v), w - R, Y(v), fill=C["line"])
            self.create_text(L - 8, Y(v), text=f"{v:.2f}" if y1 < 10 else f"{v:.0f}", anchor="e",
                             fill=C["dim"], font=("Segoe UI", 8))
        self.create_text(L, h - 8, text=f"step {x0:,}", anchor="w", fill=C["dim"], font=("Segoe UI", 8))
        self.create_text(w - R, h - 8, text=f"step {x1:,}", anchor="e", fill=C["dim"], font=("Segoe UI", 8))
        line = [c for p in pts for c in (X(p[0]), Y(p[1]))]
        self.create_line(*line, fill=self.color, width=2, smooth=len(pts) > 3)
        lx, ly = X(pts[-1][0]), Y(pts[-1][1])
        self.create_oval(lx - 4, ly - 4, lx + 4, ly + 4, fill=self.color, outline=C["panel"], width=2)
        self.create_text(w - R, 14, text=f"{pts[-1][1]:.3g}{self.unit}", anchor="ne", fill=C["text"],
                         font=("Segoe UI Semibold", 11))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mongolian STT training")
        self.configure(bg=C["bg"])
        self.geometry("1040x880")
        try:
            self.iconbitmap(os.path.join(HERE, "icon.ico"))
        except tk.TclError:
            pass
        self.minsize(760, 640)
        self.raw = tk.BooleanVar(value=False)
        self.hub = None
        self.log_pos = {}
        self.last_gpu = 0
        self._build()
        self.after(100, self.tick)

    # ---------- layout ----------
    def _build(self):
        big = tkfont.Font(family="Segoe UI Semibold", size=44)
        pad = dict(padx=24)

        top = tk.Frame(self, bg=C["bg"])
        top.pack(fill="x", pady=(18, 4), **pad)
        tk.Label(top, text="Mongolian speech-to-text", bg=C["bg"], fg=C["text"],
                 font=("Segoe UI Semibold", 16)).pack(side="left")
        self.pill = tk.Label(top, text="", bg=C["panel"], fg=C["dim"], font=("Segoe UI Semibold", 10), padx=12, pady=3)
        self.pill.pack(side="left", padx=12)
        self.btns = tk.Frame(top, bg=C["bg"])
        self.btns.pack(side="right")
        self.start_btn = self._button(self.btns, "Start training", self.start, C["accent"])
        self.stop_btn = self._button(self.btns, "Stop and save", self.stop, C["panel"])
        self._button(self.btns, "Hugging Face", lambda: webbrowser.open(f"https://huggingface.co/{self.hub or HUB_REPO}"), C["panel"])
        self._button(self.btns, "Folder", lambda: os.startfile(HERE), C["panel"])

        tabs = tk.Frame(self, bg=C["bg"])
        tabs.pack(fill="x", pady=(10, 0), **pad)
        self.tab_btn = {}
        for name in ("Training", "Try it"):
            b = tk.Label(tabs, text=name, bg=C["bg"], fg=C["dim"], font=("Segoe UI Semibold", 11),
                         padx=4, pady=4, cursor="hand2")
            b.pack(side="left", padx=(0, 18))
            b.bind("<Button-1>", lambda e, n=name: self.show_tab(n))
            self.tab_btn[name] = b
        tk.Frame(self, bg=C["line"], height=1).pack(fill="x", **pad)

        body = tk.Frame(self, bg=C["bg"])  # holds the visible tab page, above the console
        body.pack(fill="x")
        self.pages = {"Training": tk.Frame(body, bg=C["bg"]), "Try it": tk.Frame(body, bg=C["bg"])}
        page = self.pages["Training"]
        self._build_try(self.pages["Try it"])

        self.sub = tk.Label(page, text="", bg=C["bg"], fg=C["dim"], font=("Segoe UI", 10), anchor="w")
        self.sub.pack(fill="x", pady=(10, 0), **pad)

        mid = tk.Frame(page, bg=C["bg"])
        mid.pack(fill="x", pady=(10, 0), **pad)
        self.pct = tk.Label(mid, text="0%", bg=C["bg"], fg=C["text"], font=big)
        self.pct.pack(side="left")
        right = tk.Frame(mid, bg=C["bg"])
        right.pack(side="left", padx=18, fill="y")
        self.eta = tk.Label(right, text="", bg=C["bg"], fg=C["text"], font=("Segoe UI Semibold", 13), anchor="w")
        self.eta.pack(anchor="w", pady=(14, 0))
        self.steps = tk.Label(right, text="", bg=C["bg"], fg=C["dim"], font=("Segoe UI", 10), anchor="w")
        self.steps.pack(anchor="w")

        self.bar = Bar(page)
        self.bar.pack(fill="x", pady=(6, 16), **pad)

        cards = tk.Frame(page, bg=C["bg"])
        cards.pack(fill="x", **pad)
        self.card = {}
        for i, (key, label, hint) in enumerate([
                ("wer", "Words wrong", "test score, lower is better"),
                ("cer", "Letters wrong", "test score, lower is better"),
                ("loss", "Training loss", "should go down"),
                ("speed", "Speed", "seconds per step"),
                ("gpu", "GPU", "")]):
            f = tk.Frame(cards, bg=C["panel"], padx=14, pady=10)
            f.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            cards.columnconfigure(i, weight=1)
            tk.Label(f, text=label, bg=C["panel"], fg=C["dim"], font=("Segoe UI", 9)).pack(anchor="w")
            v = tk.Label(f, text="-", bg=C["panel"], fg=C["text"], font=("Segoe UI Semibold", 18))
            v.pack(anchor="w")
            h = tk.Label(f, text=hint, bg=C["panel"], fg=C["dim"], font=("Segoe UI", 8))
            h.pack(anchor="w")
            self.card[key] = (v, h)

        charts = tk.Frame(page, bg=C["bg"])
        charts.pack(fill="x", pady=12, **pad)
        charts.columnconfigure(0, weight=1)
        charts.columnconfigure(1, weight=1)
        self.loss_chart = Chart(charts, "Training loss", C["accent"])
        self.loss_chart.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.wer_chart = Chart(charts, "Words wrong on test clips", C["good"], "%")
        self.wer_chart.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        con = tk.Frame(self, bg=C["bg"])
        con.pack(fill="both", expand=True, pady=(0, 18), **pad)
        head = tk.Frame(con, bg=C["bg"])
        head.pack(fill="x")
        tk.Label(head, text="Console", bg=C["bg"], fg=C["text"], font=("Segoe UI Semibold", 11)).pack(side="left")
        tk.Checkbutton(head, text="Show full output", variable=self.raw, command=self.reload_console,
                       bg=C["bg"], fg=C["dim"], selectcolor=C["panel"], activebackground=C["bg"],
                       activeforeground=C["text"], font=("Segoe UI", 9), bd=0).pack(side="right")
        box = tk.Frame(con, bg=C["console"])
        box.pack(fill="both", expand=True, pady=(6, 0))
        self.console = tk.Text(box, bg=C["console"], fg="#c9d1e0", insertbackground=C["text"], bd=0,
                               font=("Cascadia Mono", 9) if "Cascadia Mono" in tkfont.families() else ("Consolas", 9),
                               padx=12, pady=10, wrap="word", state="disabled")
        self.console.pack(fill="both", expand=True)
        for tag, col in (("time", C["dim"]), ("good", C["good"]), ("bad", C["bad"]), ("warn", C["warn"])):
            self.console.tag_configure(tag, foreground=col)
        self.show_tab("Training")

    def show_tab(self, name):
        for n, p in self.pages.items():
            p.pack_forget()
            self.tab_btn[n].config(fg=C["text"] if n == name else C["dim"])
        self.pages[name].pack(fill="x")
        self.tab = name

    # ---------- Try it tab ----------
    def _build_try(self, page):
        pad = dict(padx=24)
        tk.Label(page, text="Say something in Mongolian, or open an audio file, and see what the model writes.",
                 bg=C["bg"], fg=C["dim"], font=("Segoe UI", 10), anchor="w").pack(fill="x", pady=(10, 8), **pad)

        row = tk.Frame(page, bg=C["bg"])
        row.pack(fill="x", **pad)
        tk.Label(row, text="Model", bg=C["bg"], fg=C["dim"], font=("Segoe UI", 9)).pack(side="left", padx=(0, 10))
        self.model_choice = tk.StringVar(value="ours")
        self.model_btn = {}
        for key, text in (("ours", "Ours: newest checkpoint"), ("final", "Ours: final"), ("plain", "Plain Whisper")):
            b = tk.Label(row, text=text, bg=C["panel"], fg=C["dim"], font=("Segoe UI Semibold", 9),
                         padx=12, pady=5, cursor="hand2")
            b.pack(side="left", padx=(0, 6))
            b.bind("<Button-1>", lambda e, k=key: self.pick_model(k))
            self.model_btn[key] = b
        self.pick_model("ours")

        act = tk.Frame(page, bg=C["bg"])
        act.pack(fill="x", pady=16, **pad)
        self.rec_btn = tk.Canvas(act, width=86, height=86, bg=C["bg"], highlightthickness=0, cursor="hand2")
        self.rec_btn.pack(side="left")
        self.rec_btn.bind("<Button-1>", lambda e: self.toggle_record())
        side = tk.Frame(act, bg=C["bg"])
        side.pack(side="left", padx=18, fill="x", expand=True)
        self.rec_label = tk.Label(side, text="Click to record", bg=C["bg"], fg=C["text"],
                                  font=("Segoe UI Semibold", 13), anchor="w")
        self.rec_label.pack(anchor="w")
        self.level = tk.Canvas(side, height=8, bg=C["line"], highlightthickness=0)
        self.level.pack(fill="x", pady=(8, 8))
        self.open_btn = self._button(side, "Open audio file", self.open_file, C["panel"])
        self.open_btn.pack_configure(side="left", padx=0)
        self.draw_rec(False)

        out = tk.Frame(page, bg=C["panel"], padx=16, pady=12)
        out.pack(fill="x", pady=(0, 12), **pad)
        self.result_meta = tk.Label(out, text="Result", bg=C["panel"], fg=C["dim"], font=("Segoe UI", 9), anchor="w")
        self.result_meta.pack(fill="x")
        self.result = tk.Text(out, height=5, bg=C["panel"], fg=C["text"], bd=0, wrap="word",
                              font=("Segoe UI", 16), insertbackground=C["text"])
        self.result.pack(fill="x", pady=(6, 0))
        self.recording, self.busy, self.models = False, False, {}

    def pick_model(self, key):
        self.model_choice.set(key)
        for k, b in self.model_btn.items():
            b.config(bg=C["accent"] if k == key else C["panel"], fg=C["text"] if k == key else C["dim"])

    def draw_rec(self, on):
        c = self.rec_btn
        c.delete("all")
        c.create_oval(4, 4, 82, 82, fill=C["panel"], outline=C["bad"] if on else C["line"], width=3)
        if on:
            c.create_rectangle(31, 31, 55, 55, fill=C["bad"], outline="")
        else:
            c.create_oval(27, 27, 59, 59, fill=C["bad"], outline="")

    def toggle_record(self):
        if self.busy:
            return
        if not self.recording:
            import sounddevice as sd
            self.chunks, self.peak = [], 0.0

            def cb(data, frames, t, status):
                self.chunks.append(data[:, 0].copy())
                self.peak = float(abs(data).max())
            try:
                self.stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=cb)
                self.stream.start()
            except Exception as e:
                self.write_console(f"Microphone error: {e}\n", "bad")
                return
            self.recording, self.rec_t0 = True, time.time()
            self.draw_rec(True)
            self.meter()
        else:
            import numpy as np
            self.stream.stop()
            self.stream.close()
            self.recording = False
            self.draw_rec(False)
            self.level.delete("all")
            audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, "float32")
            if len(audio) < 8000:
                self.rec_label.config(text="Too short. Click to record")
                return
            self.transcribe(audio, f"mic, {len(audio) / 16000:.1f}s")

    def meter(self):
        if not self.recording:
            return
        w = self.level.winfo_width()
        self.level.delete("all")
        self.level.create_rectangle(0, 0, w * min(1.0, self.peak * 3), 8, fill=C["good"], outline="")
        secs = time.time() - self.rec_t0
        self.rec_label.config(text=f"Recording {secs:.0f}s  ·  click to stop" + ("  (only the first 30s is used)" if secs > 30 else ""))
        self.after(60, self.meter)

    def open_file(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.m4a *.flac *.ogg *.webm"), ("All", "*.*")])
        if path:
            import librosa
            audio, _ = librosa.load(path, sr=16000, mono=True)
            self.transcribe(audio, f"{os.path.basename(path)}, {len(audio) / 16000:.1f}s")

    def model_source(self, key):
        if key == "plain":
            return "openai/whisper-large-v3-turbo", None
        import glob
        if key == "final":
            merged = sorted(glob.glob(os.path.join(HERE, "ckpt*", "merged")), key=os.path.getmtime)
            return (merged[-1] if merged else f"{HUB_REPO}-merged"), None
        dirs = [os.path.dirname(f) for f in glob.glob(os.path.join(HERE, "ckpt*", "*", "adapter_config.json"))]
        if not dirs:
            raise RuntimeError("No checkpoint yet. The first one is saved after 500 training steps.")
        return "openai/whisper-large-v3-turbo", max(dirs, key=os.path.getmtime)

    def transcribe(self, audio, what):
        import threading
        self.busy = True
        key = self.model_choice.get()
        self.rec_label.config(text="Writing it out...")
        self.result.delete("1.0", "end")

        def work():
            try:
                import torch
                from transformers import WhisperForConditionalGeneration, WhisperProcessor
                base, adapter = self.model_source(key)
                # Training owns the GPU while it runs; then use the CPU so neither runs out of memory.
                device = "cuda" if torch.cuda.is_available() and not self.running() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                cache_key = (base, adapter, device)
                if cache_key not in self.models:
                    self.models.clear()
                    self.after(0, lambda: self.rec_label.config(text=f"Loading model on {device.upper()}..."))
                    proc = WhisperProcessor.from_pretrained(base)
                    model = WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype)
                    if adapter:
                        from peft import PeftModel
                        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
                    self.models[cache_key] = (proc, model.to(device).eval())
                proc, model = self.models[cache_key]
                self.after(0, lambda: self.rec_label.config(text="Writing it out..."))
                t0 = time.time()
                feats = proc(audio[:16000 * 30], sampling_rate=16000, return_tensors="pt").input_features
                with torch.inference_mode():
                    ids = model.generate(feats.to(device, dtype), language="mongolian", task="transcribe",
                                         max_new_tokens=220)
                text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
                took = time.time() - t0
                name = os.path.basename(adapter) if adapter else base.split("/")[-1]
                self.after(0, lambda: self.show_result(text, f"{name} on {device.upper()}  ·  {what}  ·  {took:.1f}s"))
            except Exception as e:
                msg = str(e)
                self.after(0, lambda: self.show_result("", f"Error: {msg}", error=True))

        threading.Thread(target=work, daemon=True).start()

    def show_result(self, text, meta, error=False):
        self.busy = False
        self.rec_label.config(text="Click to record")
        self.result_meta.config(text=meta, fg=C["bad"] if error else C["dim"])
        self.result.delete("1.0", "end")
        self.result.insert("1.0", text)
        self.write_console(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  Try it ({meta}): {text or '-'}\n",
                           "bad" if error else None)

    def _button(self, parent, text, cmd, color):
        b = tk.Label(parent, text=text, bg=color, fg=C["text"], font=("Segoe UI Semibold", 10),
                     padx=14, pady=6, cursor="hand2")
        b.pack(side="left", padx=(8, 0))
        b.bind("<Button-1>", lambda e: cmd() if b.cget("fg") != C["dim"] else None)
        return b

    # ---------- actions ----------
    def running(self):
        try:
            return pid_alive(int(open(PID).read()))
        except (OSError, ValueError):
            return False

    def start(self):
        if not self.running():
            self.write_console(f"Started training (process {launch()})\n", "good")

    def stop(self):
        if self.running():
            open(os.path.join(RUN, "STOP"), "w").close()
            self.write_console("Stop requested: training saves a checkpoint, then stops. This can take a minute.\n", "warn")

    # ---------- refresh ----------
    def tick(self):
        try:
            self.refresh()
        finally:
            self.after(2000, self.tick)

    def refresh(self):
        try:
            with open(PROGRESS, encoding="utf-8") as f:  # close fast: training replaces this file
                s = json.load(f)
        except (OSError, ValueError):
            s = {}
        alive = self.running()
        status = s.get("status", "idle")
        if not alive and status in ("training", "loading", "starting", "stopping", "uploading"):
            status = "stopped" if status == "stopping" else "error" if status != "finished" else status
        label, color = STATUS.get(status, (status, C["dim"]))
        self.pill.config(text=f"  {label}  ", fg=color)
        self.start_btn.config(fg=C["dim"] if alive else C["text"], bg=C["panel"] if alive else C["accent"],
                              text="Resume training" if not alive and s.get("step") else "Start training")
        self.stop_btn.config(fg=C["text"] if alive else C["dim"])

        info = s.get("info") or {}
        self.hub = info.get("hub")
        parts = [info.get("model", "").split("/")[-1], info.get("mode") and f"{info['mode']} training",
                 info.get("train_clips") and f"{info['train_clips']:,} clips",
                 info.get("batch") and f"batch {info['batch']}", info.get("hub") and f"saving to {info['hub']}"]
        self.sub.config(text="  ·  ".join(p for p in parts if p) or "Press Start training to begin.")

        step, total = s.get("step", 0), s.get("max_steps") or 0
        frac = step / total if total else 0
        self.pct.config(text=f"{frac * 100:.1f}%" if total else "0%")
        self.bar.set(frac)
        if status == "loading" and alive:  # first run downloads the data before step 1
            if time.time() - getattr(self, "last_dl", 0) > 10:
                self.last_dl, self.dl_gb = time.time(), folder_gb(DATA_DIR)
            got = min(self.dl_gb, DATA_GB)
            self.pct.config(text=f"{got / DATA_GB * 100:.0f}%")
            self.bar.set(got / DATA_GB)
            self.eta.config(text="Preparing training data")
            self.steps.config(text=f"Downloaded {got:.1f} of {DATA_GB:.1f} GB. Then the clips are checked, "
                                   "which takes a few minutes. Training starts after that.")
            self.follow_console()
            return
        live = alive and status == "training"
        self.eta.config(text=f"About {fmt_time(s.get('eta'))} left" if live and s.get("eta")
                        else "Done" if status == "finished" else label)
        ep = s.get("epoch") or 0
        self.steps.config(text=(f"Step {step:,} of {total:,}  ·  pass {ep:.2f} of {s.get('num_epochs', 3):g}  ·  "
                                f"running {fmt_time(s.get('elapsed'))}") if total else "")

        wer, cer = s.get("wer"), s.get("cer")
        self.card["wer"][0].config(text=f"{wer:.1f}%" if wer is not None else "-")
        self.card["wer"][1].config(text=f"best {s['best_wer']:.1f}%" if s.get("best_wer") is not None
                                   else "first test after 500 steps")
        self.card["cer"][0].config(text=f"{cer:.1f}%" if cer is not None else "-")
        self.card["loss"][0].config(text=f"{s['loss']:.3f}" if s.get("loss") is not None else "-")
        spd = s.get("sec_per_step")
        self.card["speed"][0].config(text=f"{spd:.1f}s" if spd else "-")
        if time.time() - self.last_gpu > 5:
            self.last_gpu = time.time()
            g = gpu_stats()
            if g:
                util, used, tot, temp = g
                self.card["gpu"][0].config(text=f"{util:.0f}%", fg=C["bad"] if temp >= 83 else C["text"])
                self.card["gpu"][1].config(text=f"{used:.1f}/{tot:.0f} GB  ·  {temp:.0f}°C")

        self.loss_chart.set([tuple(p) for p in s.get("losses", [])][-400:])
        self.wer_chart.set([(e[0], e[1]) for e in s.get("evals", [])])
        self.follow_console()

    # ---------- console ----------
    def write_console(self, text, tag=None):
        at_end = self.console.yview()[1] > 0.98
        self.console.config(state="normal")
        for line in text.splitlines(keepends=True):
            t = tag
            if t is None:
                low = line.lower()
                t = ("bad" if any(w in low for w in ("error", "traceback", "out of memory")) else
                     "good" if any(w in low for w in ("best so far", "started", "done", "finished")) else
                     "warn" if any(w in low for w in ("stop", "warning")) else None)
            if len(line) > 21 and line[4] == "-" and line[19:21] == "  ":
                self.console.insert("end", line[:21], "time")
                self.console.insert("end", line[21:], t or ())
            else:
                self.console.insert("end", line, t or ())
        if int(self.console.index("end-1c").split(".")[0]) > 3000:
            self.console.delete("1.0", "500.0")
        self.console.config(state="disabled")
        if at_end:
            self.console.see("end")

    def reload_console(self):
        self.console.config(state="normal")
        self.console.delete("1.0", "end")
        self.console.config(state="disabled")
        self.log_pos = {}
        self.follow_console()

    def follow_console(self):
        path = LOG if self.raw.get() else EVENTS
        try:
            size = os.path.getsize(path)
        except OSError:
            return
        pos = self.log_pos.get(path)
        if pos is None:
            pos = max(0, size - 200_000)  # show the last part of a long log
        if size < pos:
            pos = 0
        if size == pos:
            return
        with open(path, "rb") as f:
            f.seek(pos)
            data = f.read().decode("utf-8", "replace")
        self.log_pos[path] = size
        if self.raw.get():  # progress bars redraw with \r: keep only the last state of each line
            data = "\n".join(l.split("\r")[-1] for l in data.replace("\r\n", "\n").split("\n"))
        self.write_console(data)


if __name__ == "__main__":
    if "--start" in sys.argv:  # start training without opening the window
        print("training process", launch())
        sys.exit()
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("atu.mongolian-stt.monitor")  # own taskbar icon
        except Exception:
            pass
    App().mainloop()
