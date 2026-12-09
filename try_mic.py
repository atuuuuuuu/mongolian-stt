"""Talk Mongolian into the microphone and see the text.

    uv run try_mic.py                      # record from the mic, Enter to start/stop
    uv run try_mic.py voice.m4a            # transcribe audio files instead
    uv run try_mic.py --model usukhbayar69/whisper-turbo-mn   # our model, once trained
"""
import argparse

import librosa
import numpy as np
import sounddevice as sd
import torch
from transformers import pipeline

SR = 16000

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="*")
ap.add_argument("--model", default="Tsedee/whisper-large-v3-turbo-mn-2")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Loading {args.model} on {device} (first time downloads ~1.6 GB)...")
asr = pipeline("automatic-speech-recognition", model=args.model, device=device,
               dtype=torch.float32 if device == "cpu" else torch.float16)  # 32-bit swaps on an 8 GB Mac: 142 s vs 7 s


def transcribe(audio):
    out = asr({"raw": audio, "sampling_rate": SR}, chunk_length_s=30, batch_size=4,
              generate_kwargs={"language": "mongolian", "task": "transcribe"})
    print("\n>>", out["text"].strip(), "\n")


asr({"raw": np.zeros(SR, np.float32), "sampling_rate": SR})  # warm-up: the first call is 3x slower
print("Ready.")


if args.files:
    for f in args.files:
        print(f)
        transcribe(librosa.load(f, sr=SR)[0])
else:
    while True:
        if input("Enter = start recording (q + Enter = quit): ").strip().lower() == "q":
            break
        chunks = []
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            callback=lambda d, *_: chunks.append(d.copy())):
            input("Recording... speak now, then Enter = stop")
        audio = np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)
        if np.abs(audio).max(initial=0) < 1e-3:
            print("Heard only silence. Allow the mic: System Settings > Privacy & Security > Microphone > Terminal.\n")
            continue
        print(f"Transcribing {len(audio) / SR:.1f} s...")
        transcribe(audio)
