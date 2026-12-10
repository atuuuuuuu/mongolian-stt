"""Test app for the Mac: speak or drop an audio file, see the Mongolian text.

    uv run tester.py

Opens a window (Chrome app mode, else the default browser). Models: the newest checkpoint of every
usukhbayar69/whisper-turbo-mn-* repo on Hugging Face (LoRA adapters are merged onto the base model),
plus two models to compare against. One model is kept in memory at a time (8 GB Mac).
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8766  # stt_server.py uses 8765
SR = 16000
OWNER = "usukhbayar69"
COMPARE = [("BuzzASR/mongolian", "BuzzASR (not ours, MIT)"),
           ("Tsedee/whisper-large-v3-turbo-mn-2", "Tsedee turbo (not ours)"),
           ("openai/whisper-large-v3-turbo", "Plain Whisper turbo")]
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float32 if DEVICE == "cpu" else torch.float16  # 32-bit swaps on an 8 GB Mac

api = HfApi()
lock = threading.Lock()
current = {"id": None, "pipe": None}


def train_state(repo):
    """(step, total steps, last validation % words wrong) from a training repo, or Nones."""
    try:
        st = json.load(open(hf_hub_download(repo, "last-checkpoint/trainer_state.json")))
        evals = [h["eval_wer"] for h in st.get("log_history", []) if "eval_wer" in h]
        return st.get("global_step"), st.get("max_steps"), round(evals[-1], 1) if evals else None
    except Exception:
        return None, None, None


def our_models():
    """Our repos that hold a model, newest first. A ready "-merged" copy replaces its adapter repo."""
    infos = {}
    for m in api.list_models(author=OWNER, sort="lastModified"):
        info = api.model_info(m.id, files_metadata=False)
        files = {s.rfilename for s in info.siblings}
        if "adapter_config.json" in files or "config.json" in files:  # else empty: training never saved
            infos[m.id] = info
    out = []
    for repo, info in infos.items():
        if repo + "-merged" in infos:
            continue
        train_repo = repo.removesuffix("-merged")
        step, total, wer = train_state(train_repo)
        name = train_repo.split("/")[1].replace("whisper-turbo-mn", "ours").replace("ours-", "ours: ")
        name = name.replace("ours: lora", "ours: full model").replace("ours: decoder", "ours: decoder only")
        if step and total:
            name += f" ({round(100 * step / total)}% trained)"
        out.append({"id": repo, "label": name, "step": step, "wer": wer, "updated": str(info.last_modified)[:16]})
    return out


def load(model_id):
    if current["id"] == model_id:
        return current["pipe"]
    current["pipe"] = None
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    files = {s.rfilename for s in api.model_info(model_id).siblings}
    if "adapter_config.json" in files:  # LoRA checkpoint: merge onto its base model
        from peft import PeftModel
        path = snapshot_download(model_id, allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
        base = json.load(open(os.path.join(path, "adapter_config.json")))["base_model_name_or_path"]
        model = WhisperForConditionalGeneration.from_pretrained(base, dtype=DTYPE)
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
        proc = WhisperProcessor.from_pretrained(base)
    else:
        model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=DTYPE)
        proc = WhisperProcessor.from_pretrained(model_id)
    model.generation_config.forced_decoder_ids = None
    pipe = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                    feature_extractor=proc.feature_extractor, device=DEVICE, dtype=DTYPE)
    run(pipe, np.zeros(SR, np.float32))  # warm-up: the first call is 3x slower
    current.update(id=model_id, pipe=pipe)
    return pipe


def run(pipe, audio):
    # Cap the text length by the audio length: early checkpoints can repeat one word forever.
    # About 20 tokens per second of speech is generous for Mongolian.
    cap = min(440, 10 + int(min(30, audio.size / SR) * 20))
    return pipe({"raw": audio, "sampling_rate": SR}, chunk_length_s=30, batch_size=4, ignore_warning=True,
                generate_kwargs={"language": "mongolian", "task": "transcribe", "max_new_tokens": cap})["text"].strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, open(os.path.join(HERE, "tester.html"), "rb").read(), "text/html; charset=utf-8")
        if self.path == "/api/models":
            try:
                ours = our_models()
            except Exception as e:
                ours, err = [], f"Couldn't reach Hugging Face: {e}"
            else:
                err = None
            return self.send(200, {"ours": ours, "compare": [{"id": i, "label": l} for i, l in COMPARE],
                                   "loaded": current["id"], "device": DEVICE, "error": err})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            if self.path == "/api/load":
                model_id = json.loads(body)["id"]
                t = time.time()
                with lock:
                    load(model_id)
                return self.send(200, {"loaded": model_id, "seconds": round(time.time() - t, 1)})
            if self.path == "/api/transcribe":
                if len(body) % 4:
                    return self.send(400, {"error": "The audio arrived damaged. Record it again."})
                audio = np.frombuffer(body, dtype=np.float32)  # mono 16 kHz from the page
                if audio.size < SR // 4:
                    return self.send(400, {"error": "Recording is shorter than a quarter second. Hold on a bit longer."})
                with lock:
                    pipe = load(self.headers["X-Model"])
                    t = time.time()
                    text = run(pipe, audio.copy())
                return self.send(200, {"text": text, "seconds": round(time.time() - t, 2),
                                       "audio_seconds": round(audio.size / SR, 1), "model": current["id"]})
        except Exception as e:
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        self.send(404, {"error": "not found"})


def open_window(url):
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if sys.platform == "darwin" and os.path.exists(chrome):
        subprocess.Popen(["open", "-na", "Google Chrome", "--args", f"--app={url}", "--window-size=1100,860"])
    elif shutil.which("google-chrome") or shutil.which("chrome"):
        subprocess.Popen([shutil.which("google-chrome") or shutil.which("chrome"), f"--app={url}"])
    else:
        webbrowser.open(url)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"Mongolian STT test running at {url} on {DEVICE}. Ctrl+C to quit.")
    open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
