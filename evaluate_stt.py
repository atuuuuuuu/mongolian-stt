"""Score a Whisper model on Mongolian test sets (WER and CER after normalize()).

    uv run python evaluate_stt.py --model bayartsogt/whisper-large-v2-mn-13 --set fleurs
    uv run python evaluate_stt.py --model openai/whisper-tiny --set fleurs --limit 10   # quick local check

Writes results/<set>__<model>.jsonl (every hypothesis) and appends a line to results/scores.csv.
"""
import argparse
import csv
import io
import json
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers import pipeline

from text import normalize

SETS = {
    # Google FLEURS: read Wikipedia sentences, many speakers. Never in our training data.
    "fleurs": dict(path="parquet", text="raw_transcription",
                   data_files="hf://datasets/google/fleurs@refs%2Fconvert%2Fparquet/mn_mn/test/0000.parquet"),
    # Validation split of the cleaned training corpus (Common Voice, FLEURS dev, MBSpeech).
    "clean-val": dict(path="tsejavhaa/mongolian-stt-clean", split="validation", text="sentence_raw"),
}


def load_set(name: str, limit: int | None):
    s = SETS[name]
    if s["path"] == "parquet":
        ds = load_dataset("parquet", data_files={"test": s["data_files"]}, split="test")
    else:
        ds = load_dataset(s["path"], split=s["split"])
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds.cast_column("audio", Audio(decode=False)), s["text"]


def to_16k(audio: dict) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"], dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return librosa.resample(data, orig_sr=sr, target_sr=16000) if sr != 16000 else data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="fleurs", choices=SETS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    asr = pipeline("automatic-speech-recognition", model=args.model, device=device, torch_dtype=dtype)

    ds, text_col = load_set(args.set, args.limit)
    refs, hyps = [], []
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{args.set}__{args.model.replace('/', '__')}.jsonl"
    t0 = time.time()
    audio_sec = 0.0
    with out.open("w", encoding="utf-8") as f:
        for i in range(0, len(ds), args.batch):
            rows = ds[i:i + args.batch]
            wavs = [to_16k(a) for a in rows["audio"]]
            audio_sec += sum(len(w) for w in wavs) / 16000
            preds = asr([{"raw": w, "sampling_rate": 16000} for w in wavs], batch_size=args.batch,
                        generate_kwargs={"language": "mongolian", "task": "transcribe"})
            for ref, p in zip(rows[text_col], preds):
                r, h = normalize(ref), normalize(p["text"])
                refs.append(r)
                hyps.append(h)
                f.write(json.dumps({"ref": r, "hyp": h}, ensure_ascii=False) + "\n")
            print(f"{len(refs)}/{len(ds)}", flush=True)

    keep = [k for k, r in enumerate(refs) if r]
    refs, hyps = [refs[k] for k in keep], [hyps[k] for k in keep]
    wer, cer = jiwer.wer(refs, hyps) * 100, jiwer.cer(refs, hyps) * 100
    rtf = (time.time() - t0) / audio_sec
    print(f"{args.model} on {args.set} ({len(refs)} clips): WER {wer:.2f}%  CER {cer:.2f}%  RTF {rtf:.3f} on {device}")

    scores = out_dir / "scores.csv"
    new = not scores.exists()
    with scores.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "set", "clips", "wer", "cer", "rtf", "device"])
        w.writerow([args.model, args.set, len(refs), f"{wer:.2f}", f"{cer:.2f}", f"{rtf:.3f}", device])


if __name__ == "__main__":
    main()
