"""
download.py — Step 1a: download the IIT Bombay English-Hindi corpus.

Run:  python -m src.data.download

Saves plain text files, one sentence per line, line N of .en is the
translation of line N of .hi:
    data/raw/train.en  data/raw/train.hi   (1,659,083 lines)
    data/raw/dev.en    data/raw/dev.hi     (520 lines)
    data/raw/test.en   data/raw/test.hi    (2,507 lines)

Nothing is cleaned here (that is clean.py). The only change: a newline
INSIDE a sentence is replaced by a space, otherwise one sentence would
become two lines and the .en / .hi files would no longer line up.
"""
from datasets import load_dataset

from src.utils.config import load_config
from src.utils.paths import project_path

# Hugging Face calls the dev set "validation"; we call it "dev".
SPLITS = {"train": "train", "validation": "dev", "test": "test"}


def one_line(text: str) -> str:
    """Make sure a sentence stays on a single line."""
    return " ".join((text or "").splitlines())


def main() -> None:
    cfg = load_config()
    raw_dir = project_path(cfg["paths"]["raw_data"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    # cache_dir inside data/raw so the big download stays in the (git-ignored) data folder
    dataset = load_dataset(cfg["data"]["dataset_name"], cache_dir=str(raw_dir / "hf_cache"))

    for hf_name, our_name in SPLITS.items():
        pairs = dataset[hf_name]["translation"]      # list of {"en": ..., "hi": ...}
        for lang in ("en", "hi"):
            out = raw_dir / f"{our_name}.{lang}"
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                for pair in pairs:
                    f.write(one_line(pair[lang]) + "\n")
        print(f"{our_name:<5}: {len(pairs):>9,} pairs  ->  {raw_dir / our_name}.{{en,hi}}")


if __name__ == "__main__":
    main()
