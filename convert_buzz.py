"""Convert BuzzASR to CTranslate2 (faster-whisper format) and fix its special tokens.

    .venv/Scripts/python.exe convert_buzz.py                                  # 8-bit, models/buzz-ct2-int8
    .venv/Scripts/python.exe convert_buzz.py --quant float16 --out models/buzz-ct2

BuzzASR's tokenizer names its special tokens at other ids (<|startoftranscript|> = 1) than the model was
trained with (generation_config.json: 47473). CTranslate2 finds the prompt and end tokens by name, so the
names in vocabulary.json are swapped to the trained ids. The original list is kept as vocabulary.orig.json.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

FILES = ["tokenizer_config.json", "preprocessor_config.json", "vocab.json", "merges.txt", "added_tokens.json",
         "special_tokens_map.json", "normalizer.json", "generation_config.json"]


def fix_tokens(out: Path) -> dict:
    v = json.loads((out / "vocabulary.json").read_text(encoding="utf-8"))
    (out / "vocabulary.orig.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    g = json.loads((out / "generation_config.json").read_text(encoding="utf-8"))
    right = {"<|endoftext|>": g["eos_token_id"], "<|startoftranscript|>": g["decoder_start_token_id"],
             "<|mn|>": g["lang_to_id"]["<|mn|>"], "<|transcribe|>": g["task_to_id"]["transcribe"],
             "<|translate|>": g["task_to_id"]["translate"], "<|notimestamps|>": g["no_timestamps_token_id"]}
    for name, rid in right.items():
        old = v.index(name)
        v[old], v[rid] = v[rid], v[old]
    (out / "vocabulary.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    cfg = json.loads((out / "config.json").read_text())
    cfg["lang_ids"] = [right["<|mn|>"]]
    (out / "config.json").write_text(json.dumps(cfg))
    return {n: v.index(n) for n in right}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BuzzASR/mongolian")
    ap.add_argument("--quant", default="int8_float16")
    ap.add_argument("--out", default="models/buzz-ct2-int8")
    args = ap.parse_args()
    exe = Path(sys.executable).with_name("ct2-transformers-converter.exe")
    subprocess.run([str(exe), "--model", args.model, "--output_dir", args.out, "--quantization", args.quant,
                    "--copy_files", *FILES, "--force"], check=True)
    print(fix_tokens(Path(args.out)))


if __name__ == "__main__":
    main()
