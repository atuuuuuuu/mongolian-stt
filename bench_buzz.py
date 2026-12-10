"""Score a BuzzASR-style model (own tokenizer, prompt baked into generation_config) on FLEURS mn test.

    .venv/Scripts/python.exe bench_buzz.py --model BuzzASR/mongolian
    .venv/Scripts/python.exe bench_buzz.py --model models/buzz-ct2-int8 --ct2

Accuracy: WER/CER over the whole test set (batch 8, greedy, BuzzASR card settings).
Speed: median seconds per sentence at batch 1 over the first 40 clips (what the voice bot sees).
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import jiwer
import torch

from evaluate_stt import load_set, to_16k
from text import normalize

GEN = dict(num_beams=1, no_repeat_ngram_size=3, repetition_penalty=1.2, max_new_tokens=200)


def hf_runner(name):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16).to("cuda").eval()
    proc = WhisperProcessor.from_pretrained(name)

    def run(wavs):
        feats = proc(wavs, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
        with torch.inference_mode():
            ids = model.generate(feats, **GEN)
        return proc.batch_decode(ids, skip_special_tokens=True)
    return run


def prompt_ids(path) -> list[int]:
    """Decoder prompt from generation_config.json. BuzzASR's tokenizer gives other ids for the token
    names (<|mn|> etc.), so the names can't be used."""
    g = json.loads((Path(path) / "generation_config.json").read_text(encoding="utf-8"))
    return [g["decoder_start_token_id"], g["lang_to_id"]["<|mn|>"], g["task_to_id"]["transcribe"],
            g["no_timestamps_token_id"]]


def ct2_runner(path):
    import ctranslate2
    from transformers import WhisperProcessor
    model = ctranslate2.models.Whisper(path, device="cuda", compute_type="int8_float16")
    proc = WhisperProcessor.from_pretrained(path)
    tok = proc.tokenizer
    prompt = prompt_ids(path)

    def run(wavs):
        feats = proc(wavs, sampling_rate=16000, return_tensors="np").input_features
        res = model.generate(ctranslate2.StorageView.from_array(feats), [prompt] * len(wavs), beam_size=1,
                             no_repeat_ngram_size=3, repetition_penalty=1.2, max_length=200)
        return [tok.decode(r.sequences_ids[0], skip_special_tokens=True) for r in res]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ct2", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    run = ct2_runner(args.model) if args.ct2 else hf_runner(args.model)
    ds, col = load_set("fleurs", args.limit)
    audio = ds["audio"]  # still encoded; decoded a batch at a time to keep RAM low
    refs_raw = ds[col]
    first = [to_16k(a) for a in audio[:40]]

    run(first[:2])  # warm up
    lat = []
    for w in first:
        torch.cuda.synchronize()
        t = time.perf_counter()
        run([w])
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t)
    audio_s = statistics.median(len(w) / 16000 for w in first)
    del first

    hyps = []
    for i in range(0, len(audio), args.batch):
        hyps += run([to_16k(a) for a in audio[i:i + args.batch]])
        print(f"{len(hyps)}/{len(audio)}", flush=True)

    pairs = [(normalize(r), normalize(h)) for r, h in zip(refs_raw, hyps) if normalize(r)]
    refs, hy = [p[0] for p in pairs], [p[1] for p in pairs]
    wer, cer = jiwer.wer(refs, hy) * 100, jiwer.cer(refs, hy) * 100
    med = statistics.median(lat)
    print(f"{args.model}: WER {wer:.2f}%  CER {cer:.2f}%  {med:.2f}s per sentence (median clip {audio_s:.1f}s audio)  "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    out = Path("results")
    out.mkdir(exist_ok=True)
    tag = args.model.replace("/", "__")
    with (out / f"buzz__{tag}.jsonl").open("w", encoding="utf-8") as f:
        for r, h in pairs:
            f.write(json.dumps({"ref": r, "hyp": h}, ensure_ascii=False) + "\n")
    new = not (out / "buzz_scores.csv").exists()
    with (out / "buzz_scores.csv").open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "clips", "wer", "cer", "sec_per_sentence", "ct2"])
        w.writerow([args.model, len(refs), f"{wer:.2f}", f"{cer:.2f}", f"{med:.3f}", args.ct2])


if __name__ == "__main__":
    main()
