"""Fine-tune Whisper on Mongolian. Made for one free 16 GB GPU (Colab T4 / Kaggle T4 or P100).

    python train.py --model openai/whisper-large-v3-turbo --hub-repo <user>/whisper-turbo-mn

On an 8 GB GPU (RTX 3070) add --lora: the base model stays frozen in 16-bit and only small
adapter layers are trained. The merged model is pushed to <hub-repo>-merged at the end.

Checkpoints are pushed to the Hugging Face repo every --save-steps, so a session that gets
cut off resumes where it stopped: run the same command again.
"""
import argparse
import io
import os
from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                          WhisperProcessor)

from evaluate_stt import SETS
from progress import ProgressCallback, event, mark
from text import normalize

TRAIN_DATA = "tsejavhaa/mongolian-stt-clean"  # CC-BY-4.0: Common Voice + FLEURS train/dev + MBSpeech
MAX_LABEL_TOKENS = 440  # Whisper decoder limit is 448


def to_16k(audio: dict) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"], dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return librosa.resample(data, orig_sr=sr, target_sr=16000) if sr != 16000 else data


def test_sentences() -> set[str]:
    """Normalized FLEURS test sentences, removed from training so the test stays unseen."""
    s = SETS["fleurs"]
    ds = load_dataset("parquet", data_files={"test": s["data_files"]}, split="test", columns=[s["text"]])
    return {normalize(t) for t in ds[s["text"]]}


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start: int
    dtype: torch.dtype = torch.float32  # the model's weights: test-time generate() has no autocast

    def __call__(self, rows):
        feats = self.processor.feature_extractor([r["wav"] for r in rows], sampling_rate=16000,
                                                 return_tensors="pt").input_features
        labels = self.processor.tokenizer.pad({"input_ids": [r["labels"] for r in rows]}, return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.decoder_start).all():  # the model adds the start token itself
            ids = ids[:, 1:]
        return {"input_features": feats.to(self.dtype), "labels": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--hub-repo", required=True, help="Hugging Face repo for checkpoints and the final model")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--freeze-encoder", action="store_true", help="train the decoder only (less memory, faster)")
    ap.add_argument("--save-steps", type=int, default=500, help="save and upload a checkpoint every N steps")
    ap.add_argument("--eval-steps", type=int, default=500, help="score the test clips every N steps (slow)")
    ap.add_argument("--limit", type=int, help="use only N training clips (smoke test)")
    ap.add_argument("--eval-clips", type=int, default=400, help="validation clips scored at each save")
    ap.add_argument("--lora", action="store_true", help="LoRA adapters on a frozen 16-bit model (8 GB GPUs)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--no-hub", action="store_true", help="keep checkpoints local only (tests)")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (tests)")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="keep all activations in memory: about 25%% faster, needs more GPU memory")
    ap.add_argument("--out", default="ckpt")
    args = ap.parse_args()
    if args.lora and args.lr == 1e-5:
        args.lr = 1e-4  # adapters start from zero and need a larger step than full fine-tuning
    info = {"model": args.model, "data": TRAIN_DATA, "hub": None if args.no_hub else args.hub_repo,
            "mode": ("LoRA" if args.lora else "full") + (", decoder only" if args.freeze_encoder else ""), "batch": args.batch * args.accum, "lr": args.lr}
    mark("loading", f"Loading {args.model} and {TRAIN_DATA}", reset=True, info=info)

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    processor = WhisperProcessor.from_pretrained(args.model, language="mongolian", task="transcribe")
    dtype = (torch.bfloat16 if bf16 else torch.float16) if (args.lora and cuda) else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    model.generation_config.language = "mongolian"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.apply_spec_augment = True  # SpecAugment: cheap regularization for a small dataset
    model.config.mask_time_prob = 0.05
    model.config.use_cache = False  # training: incompatible with activation checkpointing
    model.generation_config.use_cache = True  # tests: without the cache, writing text is ~10x slower
    if args.freeze_encoder:
        model.freeze_encoder()
    if args.lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
            # decoder only: adapters skip the encoder, so no gradients flow through its 32 layers
            target_modules=(r".*decoder.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)" if args.freeze_encoder
                            else ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])))
        model.print_trainable_parameters()

    unseen = test_sentences()
    ds = load_dataset(TRAIN_DATA).cast_column("audio", Audio(decode=False))
    # The "fleurs" part of this corpus contains FLEURS test clips (833 train, 30 validation).
    for split in ("train", "validation"):
        before = len(ds[split])
        ds[split] = ds[split].filter(lambda t: normalize(t) not in unseen, input_columns="sentence_raw")
        print(f"removed {before - len(ds[split])} {split} clips whose text is in the FLEURS test set")
        # Whisper's decoder takes at most 448 tokens; longer texts are also longer than the 30 s it hears.
        before = len(ds[split])
        ds[split] = ds[split].filter(
            lambda texts: [len(ids) <= MAX_LABEL_TOKENS for ids in processor.tokenizer(texts).input_ids],
            input_columns="sentence_raw", batched=True, batch_size=1000)
        mark("loading", f"Removed {before - len(ds[split])} {split} clips with text too long for Whisper")
    if args.limit:
        ds["train"] = ds["train"].shuffle(seed=0).select(range(args.limit))
        ds["validation"] = ds["validation"].select(range(min(args.limit // 4 + 1, len(ds["validation"]))))
    if len(ds["validation"]) > args.eval_clips:  # generating text for every clip is slow
        ds["validation"] = ds["validation"].shuffle(seed=0).select(range(args.eval_clips))

    info.update(train_clips=len(ds["train"]), eval_clips=len(ds["validation"]))
    mark("loading", f"Data ready: {len(ds['train'])} training clips, {len(ds['validation'])} test clips",
         info=info)
    tok = processor.tokenizer

    def prep(row):
        return {"wav": to_16k(row["audio"]), "labels": tok(row["sentence_raw"]).input_ids}

    # Decode audio lazily, per batch, so 150 h never sits in RAM.
    train = ds["train"].with_transform(lambda b: _batch(prep, b))
    val = ds["validation"].with_transform(lambda b: _batch(prep, b))

    def metrics(pred):
        import jiwer
        ids = np.where(pred.label_ids != -100, pred.label_ids, tok.pad_token_id)
        hyp = [normalize(t) for t in tok.batch_decode(pred.predictions, skip_special_tokens=True)]
        ref = [normalize(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        keep = [i for i, r in enumerate(ref) if r]
        ref, hyp = [ref[i] for i in keep], [hyp[i] for i in keep]
        return {"wer": 100 * jiwer.wer(ref, hyp), "cer": 100 * jiwer.cer(ref, hyp)}

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_steps=0.05,  # below 1 = fraction of all steps (transformers 5 dropped warmup_ratio)
        num_train_epochs=args.epochs,
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # needed with frozen LoRA base weights
        ddp_find_unused_parameters=False,
        fp16=cuda and not bf16 and not args.lora,
        bf16=bf16,
        # 8-bit Adam fits full large-v3-turbo on 16 GB; LoRA has few weights, so plain Adam is fine.
        optim="adamw_bnb_8bit" if cuda and not args.lora else "adamw_torch",
        eval_strategy="steps" if args.eval_steps > 0 else "no",
        eval_steps=args.eval_steps if args.eval_steps > 0 else None,
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=False,  # saves every few steps don't line up with tests; 1 pass ends on the best anyway
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=0 if os.name == "nt" else 2,  # Windows workers can't pickle the transform
        report_to="none",
        max_steps=args.max_steps,
        push_to_hub=not args.no_hub,
        hub_model_id=args.hub_repo,
        hub_strategy="checkpoint",  # pushes last-checkpoint/ so a new session can resume
        hub_private_repo=True,
    )
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                             data_collator=Collator(processor, model.config.decoder_start_token_id, dtype),
                             compute_metrics=metrics, processing_class=processor,
                             callbacks=[ProgressCallback(info)])

    resume = None if args.no_hub else _fetch_last_checkpoint(args.hub_repo, args.out)
    trainer.train(resume_from_checkpoint=resume)
    processor.save_pretrained(args.out)
    trainer.save_model(args.out)
    if cuda:
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    if not args.no_hub:  # adapter first: merging below removes the adapter layers
        mark("uploading", f"Uploading the final model to {args.hub_repo}")
        trainer.push_to_hub(language="mn", finetuned_from=args.model, dataset=[TRAIN_DATA],
                            tasks="automatic-speech-recognition")
    if args.lora:  # a plain Whisper model, usable by faster-whisper and try_mic.py
        merged = trainer.model.merge_and_unload()
        merged_dir = os.path.join(args.out, "merged")
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        event(f"Merged model saved to {merged_dir}")
        if not args.no_hub:
            merged.push_to_hub(f"{args.hub_repo}-merged", private=True)
            processor.push_to_hub(f"{args.hub_repo}-merged", private=True)
    if args.no_hub:
        mark("finished", "Done (local only)")
        return
    mark("finished", f"Done. Model at huggingface.co/{args.hub_repo}"
         + (f" (ready-to-use copy: {args.hub_repo}-merged)" if args.lora else ""))


def _batch(prep, batch):
    rows = [prep({k: batch[k][i] for k in batch}) for i in range(len(batch["audio"]))]
    return {k: [r[k] for r in rows] for k in rows[0]}


def _fetch_last_checkpoint(repo: str, out: str):
    try:
        if "last-checkpoint" not in {f.split("/")[0] for f in HfApi().list_repo_files(repo)}:
            return None
    except Exception:  # repo does not exist yet: fresh start
        return None
    snapshot_download(repo, allow_patterns="last-checkpoint/*", local_dir=out)
    print("resuming from the checkpoint on the Hub")
    return os.path.join(out, "last-checkpoint")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # show crashes and Ctrl+C in the monitor too
        mark("error", f"Stopped with an error: {type(e).__name__}: {e}")
        raise
