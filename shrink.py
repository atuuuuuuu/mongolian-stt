"""Shrink BuzzASR: keep 4 of its 32 decoder layers and teach them to copy the full model (distillation).

The decoder runs once per word piece, so it sets the speed; the encoder runs once per utterance and is
kept as is (frozen, shared with the teacher). This is how OpenAI made large-v3-turbo from large-v3.

    .venv/Scripts/python.exe shrink.py --limit 200 --steps 20       # quick test
    .venv/Scripts/python.exe shrink.py                              # full run; rerun to resume
    .venv/Scripts/python.exe bench_buzz.py --model models/buzz-small

Loss per token: cross-entropy on the real transcript + 0.8 * KL to the teacher's softened guesses (T=2).
Checkpoints every --save-every steps to models/buzz-small-ckpt; the student is saved to models/buzz-small.
The GPU pauses whenever it is hotter than --max-temp.
"""
import argparse
import copy
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from text import normalize
from train import MAX_LABEL_TOKENS, TRAIN_DATA, test_sentences, to_16k

TEACHER = "BuzzASR/mongolian"
OUT = Path("models/buzz-small")
CKPT = Path("models/buzz-small-ckpt/state.pt")


def gpu_temp() -> int:
    try:
        return int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True).split()[0])
    except Exception:
        return 0


def build_student(teacher: WhisperForConditionalGeneration, keep: list[int]) -> WhisperForConditionalGeneration:
    cfg = copy.deepcopy(teacher.config)
    cfg.decoder_layers = len(keep)
    student = WhisperForConditionalGeneration(cfg)
    student.model.encoder = teacher.model.encoder  # shared, frozen
    sd, td = student.model.decoder, teacher.model.decoder
    sd.embed_tokens = td.embed_tokens  # shared, frozen (also the output projection)
    sd.embed_positions.load_state_dict(td.embed_positions.state_dict())
    sd.layer_norm.load_state_dict(td.layer_norm.state_dict())
    for i, j in enumerate(keep):
        sd.layers[i].load_state_dict(td.layers[j].state_dict())
    student.proj_out = teacher.proj_out
    student.generation_config = copy.deepcopy(teacher.generation_config)
    return student


class Collate:
    def __init__(self, proc: WhisperProcessor, start: int):
        self.proc, self.start = proc, start

    def __call__(self, rows):
        wavs = [to_16k(r["audio"]) for r in rows]
        feats = self.proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
        ids = [r["labels"] for r in rows]
        n = max(map(len, ids))
        labels = torch.full((len(ids), n), -100, dtype=torch.long)
        for k, x in enumerate(ids):
            labels[k, :len(x)] = torch.tensor(x)
        if (labels[:, 0] == self.start).all():
            labels = labels[:, 1:]
        return feats, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default="0,10,20,31", help="teacher decoder layers the student starts from")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, help="stop after this many steps (testing)")
    ap.add_argument("--limit", type=int, help="use only this many training clips (testing)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-temp", type=int, default=80)
    args = ap.parse_args()
    torch.manual_seed(0)

    proc = WhisperProcessor.from_pretrained(TEACHER)
    teacher = WhisperForConditionalGeneration.from_pretrained(TEACHER, dtype=torch.bfloat16).to("cuda").eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    keep = [int(x) for x in args.keep.split(",")]
    student = build_student(teacher, keep)
    for layer in student.model.decoder.layers:
        layer.to("cuda", torch.float32)
    student.model.decoder.layer_norm.to("cuda", torch.float32)
    student.model.decoder.embed_positions.to("cuda", torch.float32)
    student.config.use_cache = False
    trainable = [p for n, p in student.model.decoder.named_parameters()
                 if not n.startswith("embed_tokens")]
    for p in trainable:
        p.requires_grad_(True)
    print(f"student decoder: {len(keep)} layers, {sum(p.numel() for p in trainable) / 1e6:.0f} M trainable")

    tok = proc.tokenizer
    gen = teacher.generation_config
    prefix = [gen.decoder_start_token_id, gen.lang_to_id["<|mn|>"], gen.task_to_id["transcribe"],
              gen.no_timestamps_token_id]
    eos = gen.eos_token_id
    unseen = test_sentences()
    ds = load_dataset(TRAIN_DATA, split="train").cast_column("audio", Audio(decode=False))
    ds = ds.filter(lambda t: normalize(t) not in unseen, input_columns="sentence_raw")
    ds = ds.map(lambda t: {"labels": prefix + tok(t, add_special_tokens=False).input_ids + [eos]},
                input_columns="sentence_raw")
    ds = ds.filter(lambda x: len(x) <= MAX_LABEL_TOKENS, input_columns="labels")
    if args.limit:
        ds = ds.shuffle(seed=0).select(range(args.limit))
    ds = ds.select_columns(["audio", "labels"])
    print(f"{len(ds)} training clips")

    total = args.steps or int(len(ds) / args.batch * args.epochs)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * max(0.0, 1 - s / total))
    step = 0
    if CKPT.exists():
        st = torch.load(CKPT, map_location="cuda")
        student.model.decoder.load_state_dict(st["decoder"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        print(f"resumed at step {step}")

    def save():
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        dec = {k: v for k, v in student.model.decoder.state_dict().items() if not k.startswith("embed_tokens")}
        torch.save({"decoder": dec, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, CKPT)

    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True,
                        collate_fn=Collate(proc, gen.decoder_start_token_id),
                        generator=torch.Generator().manual_seed(step))
    T, alpha = 2.0, 0.8
    t0, done = time.time(), False
    try:
        while not done:
            for feats, labels in loader:
                if step >= total:
                    done = True
                    break
                feats, labels = feats.to("cuda", torch.bfloat16), labels.to("cuda")
                dec_in = labels.masked_fill(labels == -100, eos)
                dec_in = torch.cat([torch.full_like(dec_in[:, :1], gen.decoder_start_token_id), dec_in[:, :-1]], 1)
                with torch.no_grad():
                    enc = teacher.model.encoder(feats).last_hidden_state
                    t_logits = teacher(encoder_outputs=(enc,), decoder_input_ids=dec_in).logits.float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_logits = student(encoder_outputs=(enc,), decoder_input_ids=dec_in).logits.float()
                mask = labels != -100
                ce = F.cross_entropy(s_logits[mask], labels[mask])
                kl = F.kl_div(F.log_softmax(s_logits[mask] / T, -1), F.log_softmax(t_logits[mask] / T, -1),
                              log_target=True, reduction="batchmean") * T * T
                loss = ce + alpha * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    rate = (time.time() - t0) / 25
                    t0 = time.time()
                    temp = gpu_temp()
                    print(f"step {step}/{total}  loss {loss.item():.3f} (ce {ce.item():.3f} kl {kl.item():.3f})  "
                          f"{rate:.2f} s/step  ~{(total - step) * rate / 3600:.1f} h left  GPU {temp}C", flush=True)
                    while temp > args.max_temp:
                        time.sleep(20)
                        temp = gpu_temp()
                if step % args.save_every == 0:
                    save()
    except KeyboardInterrupt:
        print("stopped by hand")
    save()

    student.config.use_cache = True
    student.to(torch.float16)
    OUT.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(OUT)
    proc.save_pretrained(OUT)
    print(f"saved student to {OUT} at step {step}")


if __name__ == "__main__":
    main()
