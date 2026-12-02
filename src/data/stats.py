"""
stats.py — Step 1c: numbers and figures about our data (before vs after cleaning).

Run:  python -m src.data.stats      (after download.py and clean.py)

Writes:
  results/data/stats.json              all numbers
  docs/figures/step01_cleaning_funnel.png
  docs/figures/step01_length_hist.png
  docs/figures/step01_length_scatter.png
  docs/figures/step01_top_words.png
"""
import json
import random
import re
import statistics
from collections import Counter

import numpy as np

from src.data.text_utils import read_lines
from src.utils.config import load_config
from src.utils.paths import project_path
from src.utils.plotting import plt, setup_hindi_font

# Length buckets (in English words) — the SAME buckets are used later for "BLEU by sentence length".
BUCKETS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 10_000)]
BUCKET_NAMES = ["1-10", "11-20", "21-30", "31-40", ">40"]

EN_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
HI_PUNCT = "।॥.,!?;:\"'()[]{}-–—‘’“”…"


def en_words(sentence: str) -> list[str]:
    """English words for counting: lowercase letters only (punctuation and numbers dropped)."""
    return EN_WORD.findall(sentence.lower())


def hi_words(sentence: str) -> list[str]:
    """Hindi words for counting: split on spaces, strip punctuation, keep only Devanagari words."""
    words = (w.strip(HI_PUNCT) for w in sentence.split())
    return [w for w in words if w and re.search(r"[ऀ-ॿ]", w)]


def length_summary(lines: list[str]) -> dict:
    lengths = [len(s.split()) for s in lines]
    return {"mean": round(statistics.mean(lengths), 2), "median": statistics.median(lengths),
            "max": max(lengths), "min": min(lengths)}


def split_summary(en: list[str], hi: list[str]) -> dict:
    return {
        "pairs": len(en),
        "en_words": length_summary(en),
        "hi_words": length_summary(hi),
        "en_vocab_size": len({w for s in en for w in en_words(s)}),
        "hi_vocab_size": len({w for s in hi for w in hi_words(s)}),
    }


def bucket_counts(lines: list[str]) -> dict:
    counts = dict.fromkeys(BUCKET_NAMES, 0)
    for s in lines:
        n = len(s.split())
        for (lo, hi), name in zip(BUCKETS, BUCKET_NAMES):
            if lo <= n <= hi:
                counts[name] += 1
    return counts


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
NICE_NAMES = {
    "raw": "Raw IITB train", "unicode_whitespace_normalised": "1. Unicode + spaces fixed",
    "english_apostrophes_joined": "1b. English apostrophes joined", "empty": "2. Empty removed", "junk_or_software_string": "3. Junk / software strings",
    "wrong_script": "4. Wrong script", "identical_source_target": "5. Untranslated copies",
    "too_short": "6. Too short (< 3 words)", "too_long": "7. Too long (> 40 words)",
    "bad_length_ratio": "8. Bad length ratio (> 2)", "duplicate": "9. Duplicates",
    "leakage_dev_test": "10. Overlap with dev/test",
}


def plot_funnel(funnel, subset_size, path):
    names = [NICE_NAMES[n] for n, _ in funnel] + ["Random training subset"]
    counts = [c for _, c in funnel] + [subset_size]
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#9aa5b8"] + ["#4c78c8"] * (len(counts) - 2) + ["#1d7a4f"]
    bars = ax.barh(names[::-1], counts[::-1], color=colors[::-1])
    for bar, c in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{c:,}", va="center", fontsize=10)
    ax.set_xlabel("Sentence pairs left after this rule")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:.2f}M" if x else "0")
    ax.set_title("Cleaning funnel — IITB English-Hindi training data")
    ax.set_xlim(0, max(counts) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_length_hist(raw_en, raw_hi, tr_en, tr_hi, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    bins = np.arange(0, 82, 2)
    for ax, raw, clean, lang in [(axes[0], raw_en, tr_en, "English"), (axes[1], raw_hi, tr_hi, "Hindi")]:
        raw_len = np.clip([len(s.split()) for s in raw], 0, 80)
        clean_len = [len(s.split()) for s in clean]
        ax.hist(raw_len, bins=bins, density=True, alpha=0.5, color="#9aa5b8", label="Before cleaning (all 1.66M)")
        ax.hist(clean_len, bins=bins, density=True, alpha=0.7, color="#4c78c8", label="After cleaning (our 150k)")
        ax.axvline(40, color="#c0392b", linestyle="--", linewidth=1)
        ax.text(41, ax.get_ylim()[1] * 0.9, "40-word limit", color="#c0392b", fontsize=9)
        ax.set_title(f"{lang} sentence length")
        ax.set_xlabel("Words per sentence (80 = 80 or more)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of sentences")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_length_scatter(raw_en, raw_hi, tr_en, tr_hi, path, rng):
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for en, hi, color, label in [(raw_en, raw_hi, "#9aa5b8", "Before cleaning (sample of 5,000)"),
                                 (tr_en, tr_hi, "#4c78c8", "After cleaning (sample of 5,000)")]:
        idx = rng.sample(range(len(en)), 5000)
        x = [min(len(en[i].split()), 80) for i in idx]
        y = [min(len(hi[i].split()), 80) for i in idx]
        jitter = lambda v: np.array(v) + np.random.uniform(-0.3, 0.3, len(v))   # spread overlapping dots
        ax.scatter(jitter(x), jitter(y), s=4, alpha=0.35, color=color, label=label)
    xs = np.linspace(1, 80, 100)
    ax.plot(xs, xs, color="#333", linewidth=0.8, label="Same length")
    ax.plot(xs, 2 * xs, "--", color="#c0392b", linewidth=0.8, label="Ratio limit (2×)")
    ax.plot(xs, xs / 2, "--", color="#c0392b", linewidth=0.8)
    ax.set_xlim(0, 82); ax.set_ylim(0, 82)
    ax.set_xlabel("English words"); ax.set_ylabel("Hindi words")
    ax.set_title("English length vs Hindi length")
    ax.legend(loc="upper left", fontsize=9, markerscale=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_top_words(top_en, top_hi, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, top, lang, color in [(axes[0], top_en, "English", "#4c78c8"), (axes[1], top_hi, "Hindi", "#e07b39")]:
        words = [w for w, _ in top][::-1]
        counts = [c for _, c in top][::-1]
        ax.barh(words, counts, color=color)
        ax.set_title(f"Top 20 {lang} words (our 150k training pairs)")
        ax.set_xlabel("Count")
        ax.tick_params(axis="y", labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    rng = random.Random(seed)
    np.random.seed(seed)
    font = setup_hindi_font()

    raw = project_path(cfg["paths"]["raw_data"])
    proc = project_path(cfg["paths"]["processed_data"])
    fig_dir = project_path(cfg["paths"]["figures"])
    stats_dir = project_path(cfg["paths"]["results"]) / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_stats = json.loads((stats_dir / "clean_stats.json").read_text(encoding="utf-8"))

    raw_en, raw_hi = read_lines(raw / "train.en"), read_lines(raw / "train.hi")
    splits = {s: (read_lines(proc / f"{s}.en"), read_lines(proc / f"{s}.hi")) for s in ("train", "dev", "test")}
    tr_en, tr_hi = splits["train"]

    # Only non-empty raw lines are used for "before" lengths (empty lines have 0 words).
    raw_nonempty = [(e, h) for e, h in zip(raw_en, raw_hi) if e.strip() and h.strip()]
    raw_en_ne = [e for e, _ in raw_nonempty]
    raw_hi_ne = [h for _, h in raw_nonempty]

    top_en = Counter(w for s in tr_en for w in en_words(s)).most_common(20)
    top_hi = Counter(w for s in tr_hi for w in hi_words(s)).most_common(20)

    stats = {
        **clean_stats,
        "splits": {
            "raw_train_before_cleaning": split_summary(raw_en_ne, raw_hi_ne),
            **{name: split_summary(en, hi) for name, (en, hi) in splits.items()},
        },
        "length_buckets_en_words": {name: bucket_counts(en) for name, (en, _) in splits.items()},
        "top20_en": top_en,
        "top20_hi": top_hi,
        "plot_font": font,
    }
    (stats_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_funnel(clean_stats["funnel"], clean_stats["train_subset_size"], fig_dir / "step01_cleaning_funnel.png")
    plot_length_hist(raw_en_ne, raw_hi_ne, tr_en, tr_hi, fig_dir / "step01_length_hist.png")
    plot_length_scatter(raw_en_ne, raw_hi_ne, tr_en, tr_hi, fig_dir / "step01_length_scatter.png", rng)
    plot_top_words(top_en, top_hi, fig_dir / "step01_top_words.png")

    # Short printout
    for name, s in stats["splits"].items():
        print(f"{name:<28} pairs {s['pairs']:>9,} | en words mean {s['en_words']['mean']:>5} max {s['en_words']['max']:>4}"
              f" | hi words mean {s['hi_words']['mean']:>5} max {s['hi_words']['max']:>4}"
              f" | vocab en {s['en_vocab_size']:,} hi {s['hi_vocab_size']:,}")
    print("test length buckets:", stats["length_buckets_en_words"]["test"])
    print(f"saved {stats_dir / 'stats.json'} and 4 figures in {fig_dir}")


if __name__ == "__main__":
    main()
