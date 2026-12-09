# mongolian-stt

Mongolian (Khalkha, Cyrillic) speech-to-text built only from free, openly licensed data. Whisper is fine-tuned on a free GPU (Google Colab or Kaggle). The goal is the lowest word and character error rate we can reach without paid data or a paid API.

Status: baseline evaluation and v1 training scripts are ready. No results yet.

## Data

| Source | Hours | License | Used for |
|---|---|---|---|
| [`tsejavhaa/mongolian-stt-clean`](https://huggingface.co/datasets/tsejavhaa/mongolian-stt-clean) (Common Voice, FLEURS train/dev, MBSpeech) | ~145 | CC-BY-4.0 | training |
| [Google FLEURS](https://huggingface.co/datasets/google/fleurs) `mn_mn` test | ~3 | CC-BY-4.0 | test only |
| [YODAS](https://huggingface.co/datasets/espnet/yodas2) `mn000` (Creative Commons YouTube, human subtitles) | 3.9 | CC-BY | planned |

Training clips whose sentence also appears in the FLEURS test set are removed before training, so the test stays unseen.

Not used: TV, ordinary YouTube and school broadcast recordings. They are copyrighted, and a public model trained on them could be taken down.

## Scores

FLEURS test, after the normalization in [`text.py`](text.py) (lowercase, punctuation removed). Lower is better.

| Model | WER | CER |
|---|---|---|
| to be measured | | |

## Run

Local (Mac, CPU/MPS, for quick checks):

```bash
uv sync
uv run python evaluate_stt.py --model Blgn94/whisper-small-mn-v3 --set fleurs --limit 24
```

GPU: open [`colab.ipynb`](colab.ipynb) in Kaggle (GPU T4 x2, Internet on) or Google Colab (T4 GPU), add a Hugging Face write token as the secret `HF_TOKEN`, and run the cells. Training pushes a checkpoint to the Hub every 500 steps; if the session is cut off, run it again and it resumes.

## Files

- `evaluate_stt.py`: scores a model, writes every transcript to `results/` and a line to `results/scores.csv`.
- `train.py`: fine-tunes Whisper (default `openai/whisper-large-v3-turbo`) with 8-bit Adam and gradient checkpointing, so it fits a 16 GB GPU.
- `text.py`: text normalization shared by both.

## License

Code: MIT. Models inherit the CC-BY-4.0 attribution terms of their training data.

## Try it on a Mac

`uv run tester.py` opens a test window: click the ring (or press Space) and speak, or drop an audio file. It lists the newest checkpoint of each of our Hugging Face repos plus two models to compare against.
