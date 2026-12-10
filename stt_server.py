"""Local stand-in for the Duudlaga STT API, running BuzzASR on this PC's GPU.

The voice bot (duudlaga-realtime) talks to it unchanged: set DUUDLAGA_API_BASE=http://127.0.0.1:8765
and any DUUDLAGA_API_KEY. Speaks the bot's "conversation mode":

  WS  /v1/stt/stream     text {"type":"hello"}    -> {"type":"hello","features":["finalize"]}
                         binary 16 kHz pcm_s16le  -> {"type":"interim","seq":n,"text":...} while voiced
                         text {"type":"finalize"} -> {"type":"utterance_end","seq":n,"text":...}
  POST /v1/stt/transcriptions  (multipart "file", a wav) -> {"text": ...}

    .venv/Scripts/python.exe stt_server.py                       # models/buzz-ct2 if present, else BuzzASR/mongolian
    .venv/Scripts/python.exe stt_server.py --model models/buzz-ct2 --compute int8_float16
"""
import argparse
import asyncio
import io
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect

log = logging.getLogger("stt-server")
RATE = 16000
FRAME = 320  # 20 ms
VAD_RMS = 500  # same default as the bot
PRE_S = 0.4  # audio kept from before the first voiced frame
INTERIM_EVERY_S = 0.6
MAX_S = 28.0  # Whisper sees 30 s windows; longer utterances keep only their last 28 s


class Engine:
    """One model on the GPU; calls are serialized by a lock."""

    def __init__(self, model: str, compute: str):
        self.lock = threading.Lock()
        self.ct2 = (Path(model) / "model.bin").exists()
        from transformers import WhisperProcessor
        self.proc = WhisperProcessor.from_pretrained(model)
        self.tok = self.proc.tokenizer
        if self.ct2:
            import ctranslate2
            self.model = ctranslate2.models.Whisper(model, device="cuda", compute_type=compute)
            self.prompt = self.tok.convert_tokens_to_ids(
                ["<|startoftranscript|>", "<|mn|>", "<|transcribe|>", "<|notimestamps|>"])
        else:
            import torch
            from transformers import WhisperForConditionalGeneration
            self.torch = torch
            self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=torch.float16).to("cuda").eval()
        log.info("loaded %s (%s)", model, f"CTranslate2 {compute}" if self.ct2 else "transformers fp16")

    def transcribe(self, audio: np.ndarray, blocking: bool = True) -> str | None:
        """None when blocking=False and the GPU is busy."""
        if not self.lock.acquire(blocking=blocking):
            return None
        try:
            if self.ct2:
                import ctranslate2
                feats = self.proc(audio, sampling_rate=RATE, return_tensors="np").input_features
                res = self.model.generate(ctranslate2.StorageView.from_array(feats), [self.prompt], beam_size=1,
                                          no_repeat_ngram_size=3, repetition_penalty=1.2, max_length=200)
                return self.tok.decode(res[0].sequences_ids[0], skip_special_tokens=True).strip()
            feats = self.proc(audio, sampling_rate=RATE, return_tensors="pt").input_features.to("cuda", self.torch.float16)
            with self.torch.inference_mode():
                ids = self.model.generate(feats, num_beams=1, no_repeat_ngram_size=3, repetition_penalty=1.2,
                                          max_new_tokens=200)
            return self.tok.batch_decode(ids, skip_special_tokens=True)[0].strip()
        finally:
            self.lock.release()


def rms(pcm: np.ndarray) -> float:
    return float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if pcm.size else 0.0


def build_app(engine: Engine) -> FastAPI:
    app = FastAPI()

    async def run(audio: np.ndarray, blocking: bool = True) -> str | None:
        return await asyncio.to_thread(engine.transcribe, audio, blocking)

    @app.post("/v1/stt/transcriptions")
    async def transcriptions(file: UploadFile = File(...)):
        data, sr = sf.read(io.BytesIO(await file.read()), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != RATE:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=RATE)
        return {"text": await run(data)}

    @app.websocket("/v1/stt/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        seq = 1
        buf = np.zeros(0, dtype=np.int16)  # current utterance (from just before its first voiced frame)
        voiced = False
        dirty = False  # new voiced audio since the last interim
        interim_task: asyncio.Task | None = None
        last_interim = 0.0

        async def send(msg: dict):
            try:
                await ws.send_text(json.dumps(msg, ensure_ascii=False))
            except Exception:
                pass

        async def interim(n: int, audio: np.ndarray):
            text = await run(audio.astype(np.float32) / 32768, blocking=False)
            if text is not None and n == seq:
                await send({"type": "interim", "seq": n, "text": text})

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = np.frombuffer(msg["bytes"], dtype=np.int16)
                    loud = any(rms(pcm[i:i + FRAME]) >= VAD_RMS for i in range(0, len(pcm), FRAME))
                    buf = np.concatenate([buf, pcm])
                    if loud:
                        voiced = dirty = True
                    elif not voiced:
                        buf = buf[-int(PRE_S * RATE):]
                    if len(buf) > MAX_S * RATE:
                        buf = buf[-int(MAX_S * RATE):]
                    now = time.monotonic()
                    if (voiced and dirty and now - last_interim >= INTERIM_EVERY_S
                            and (interim_task is None or interim_task.done())):
                        dirty, last_interim = False, now
                        interim_task = asyncio.create_task(interim(seq, buf.copy()))
                    continue
                kind = json.loads(msg.get("text") or "{}").get("type")
                if kind == "hello":
                    await send({"type": "hello", "features": ["finalize"]})
                elif kind == "finalize":
                    n, audio, had_voice = seq, buf, voiced
                    seq, buf, voiced, dirty = seq + 1, np.zeros(0, dtype=np.int16), False, False
                    t = time.perf_counter()
                    text = await run(audio.astype(np.float32) / 32768) if had_voice else ""
                    log.info("utterance %d (%.1f s audio): %r in %.2f s", n, len(audio) / RATE, text,
                             time.perf_counter() - t)
                    await send({"type": "utterance_end", "seq": n, "text": text})
                elif kind == "stop":
                    break
        except WebSocketDisconnect:
            pass

    return app


def main():
    ap = argparse.ArgumentParser()
    default = "models/buzz-ct2" if Path("models/buzz-ct2/model.bin").exists() else "BuzzASR/mongolian"
    ap.add_argument("--model", default=default)
    ap.add_argument("--compute", default="int8_float16", help="CTranslate2 only: int8_float16, float16, int8")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    engine = Engine(args.model, args.compute)
    engine.transcribe(np.zeros(RATE, dtype=np.float32))  # warm up
    uvicorn.run(build_app(engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
