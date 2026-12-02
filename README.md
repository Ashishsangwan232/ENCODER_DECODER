# English → Hindi Neural Machine Translation

A 5th-semester project for **Deep Learning for Natural Language Processing**.
We build an English → Hindi translator four times, each time with a better encoder-decoder
architecture, and compare them on the same test set (IIT Bombay English-Hindi corpus) with the same
metrics (BLEU, chrF, TER and more). The goal is not just a working translator, but understanding
*why* each new model is better than the one before.

## The 4 models

| # | Model | Big idea |
|---|-------|----------|
| M1 | LSTM Encoder-Decoder (Seq2Seq) | Basic encoder-decoder; the whole sentence is squeezed into one "context vector" |
| M2 | LSTM + Bahdanau Attention | The decoder can look back at every English word while writing Hindi |
| M3 | Transformer (built from scratch) | Self-attention, no recurrence, trains in parallel |
| M4 | MarianMT `Helsinki-NLP/opus-mt-en-hi`, fine-tuned | Transfer learning: start from a model pre-trained on millions of sentences |

M1–M3 are written by us in PyTorch. M4 uses Hugging Face `transformers`.

## Folder structure

```
├── config/            all hyperparameters (YAML) — code never hard-codes them
├── data/              raw + cleaned parallel data (not in git)
├── tokenizers/        SentencePiece subword models
├── src/
│   ├── data/          download, cleaning, dataloaders
│   ├── models/        M1, M2, M3 implementations
│   └── utils/         seeds, config loading, paths, plotting
├── notebooks/         Kaggle / Colab notebooks
├── checkpoints/       saved model weights (not in git)
├── results/           metrics, loss curves, parameter tables per model
├── app/               demo app
├── docs/
│   ├── figures/       all plots
│   ├── viva/          simple-language notes (open the .html files in a browser)
│   └── report/
├── PROGRESS.md        what's done so far
└── requirements.txt
```

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m src.utils.env_check
```

## Running on Kaggle

**All model training (M1–M4) runs on Kaggle.** The local machine is used for writing code, quick debug
runs on a 2,000-pair subset, translation and evaluation. A full training run is blocked locally
(`allow_local_training: false` in `config/base.yaml`).

In the first notebook cell (turn **Internet ON** in the notebook settings):

```python
!git clone https://github.com/Ashishsangwan232/ENCODER_DECODER.git
%cd ENCODER_DECODER
!pip install -q sentencepiece sacrebleu
```

Data, tokenizers and checkpoints are not in git. They are uploaded once as a Kaggle Dataset.

---

**Author:** Ashish Sangwan
