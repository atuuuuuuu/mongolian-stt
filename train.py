"""Fine-tune Whisper on Mongolian. Made for one free 16 GB GPU (Colab T4 / Kaggle T4 or P100).

    python train.py --model openai/whisper-large-v3-turbo --hub-repo <user>/whisper-turbo-mn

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

    def __call__(self, rows):
        feats = self.processor.feature_extractor([r["wav"] for r in rows], sampling_rate=16000,
                                                 return_tensors="pt").input_features
        labels = self.processor.tokenizer.pad({"input_ids": [r["labels"] for r in rows]}, return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.decoder_start).all():  # the model adds the start token itself
            ids = ids[:, 1:]
        return {"input_features": feats, "labels": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--hub-repo", required=True, help="Hugging Face repo for checkpoints and the final model")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--freeze-encoder", action="store_true", help="train the decoder only (less memory, faster)")
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--limit", type=int, help="use only N training clips (smoke test)")
    ap.add_argument("--out", default="ckpt")
    args = ap.parse_args()

    processor = WhisperProcessor.from_pretrained(args.model, language="mongolian", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "mongolian"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.apply_spec_augment = True  # SpecAugment: cheap regularization for a small dataset
    model.config.mask_time_prob = 0.05
    model.config.use_cache = False
    if args.freeze_encoder:
        model.freeze_encoder()

    unseen = test_sentences()
    ds = load_dataset(TRAIN_DATA).cast_column("audio", Audio(decode=False))
    # The "fleurs" part of this corpus contains FLEURS test clips (833 train, 30 validation).
    for split in ("train", "validation"):
        before = len(ds[split])
        ds[split] = ds[split].filter(lambda t: normalize(t) not in unseen, input_columns="sentence_raw")
        print(f"removed {before - len(ds[split])} {split} clips whose text is in the FLEURS test set")
    if args.limit:
        ds["train"] = ds["train"].shuffle(seed=0).select(range(args.limit))
        ds["validation"] = ds["validation"].select(range(min(args.limit // 4 + 1, len(ds["validation"]))))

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

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_steps=0.05,  # below 1 = fraction of all steps (transformers 5 dropped warmup_ratio)
        num_train_epochs=args.epochs,
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        fp16=cuda and not bf16,
        bf16=bf16,
        optim="adamw_bnb_8bit" if cuda else "adamw_torch",  # 8-bit Adam: fits large-v3-turbo on 16 GB
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        push_to_hub=True,
        hub_model_id=args.hub_repo,
        hub_strategy="checkpoint",  # pushes last-checkpoint/ so a new session can resume
        hub_private_repo=True,
    )
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                             data_collator=Collator(processor, model.config.decoder_start_token_id),
                             compute_metrics=metrics, processing_class=processor)

    resume = _fetch_last_checkpoint(args.hub_repo, args.out)
    trainer.train(resume_from_checkpoint=resume)
    processor.save_pretrained(args.out)
    trainer.save_model(args.out)
    trainer.push_to_hub(language="mn", finetuned_from=args.model, dataset=[TRAIN_DATA],
                        tasks="automatic-speech-recognition")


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
    main()
