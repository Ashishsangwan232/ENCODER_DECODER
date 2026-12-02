"""
clean.py — Step 1b: clean the training data and build our train/dev/test files.

Run:  python -m src.data.clean            (full data)
      python -m src.data.clean --limit 20000   (quick test on the first 20k pairs)

How it works:
  * Each cleaning rule is ONE small function. It looks at one (English, Hindi) pair and
    returns True if the pair should be REMOVED.
  * Rules run in a fixed order. For every rule we count how many pairs it removed
    (the "cleaning funnel") and save a few real removed examples for the viva.
  * Only TRAIN is filtered. Dev and test only get Unicode + whitespace normalisation,
    so our scores stay comparable with other people's IITB results.
  * After cleaning, we take a random sample of 150k pairs (seed 42).
"""
import argparse
import json
import random
import re

from src.data.text_utils import n_words, normalize, read_lines, write_lines
from src.utils.config import load_config
from src.utils.paths import project_path
from src.utils.seed import set_seed

# ---------------------------------------------------------------------------
# Regular expressions used by the rules
# ---------------------------------------------------------------------------
JUNK_PATTERNS = re.compile(
    r"https?://|www\.|"                 # web links
    r"\S+@\S+\.[A-Za-z]{2,}|"           # e-mail addresses
    r"<[^>]+>|"                         # HTML / XML tags like <b> or </span>
    r"&[A-Za-z]+;|&#\d+;|"              # HTML entities like &amp; &#39;
    r"%\s?[sdifuxXc]\b|%\s?\d|\{\d*\}|\$\d|"   # software placeholders: %s "% s" %d %1 {0} $1
    r"_|~|"                             # menu shortcuts "_Open", "Ne _ w", "(_ w)" and game
                                        # placeholders "~ a" — normal sentences don't use _ or ~
    r"(?:^|\s)&[A-Za-z]"                # menu shortcut: "&File"
)
# Note: IITB text is already split into tokens with spaces, so placeholders often appear
# as "% s" or "_ Last" (with a space). The patterns above allow for that.
# Devanagari LETTERS and vowel signs (U+0900–U+097F), without the danda (।॥) and Devanagari digits.
DEVANAGARI = re.compile(r"[ऀ-ॣॱ-ॿ]")
# Latin letters, including accented ones like é.
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
# Any other letter (Chinese, Arabic, ...): a "word character" that is not a digit, "_", Latin or Devanagari.
OTHER_LETTER = re.compile(r"[^\W\d_A-Za-zÀ-ɏऀ-ॿ]")


# IITB training English is often pre-split: "Nurpur 's", "do n't", "they 're".
# The test English is normal text ("America's"), so we join these back (TRAIN English only).
SPLIT_APOSTROPHE = re.compile(r" ([’'](?:s|t|re|ll|ve|d|m))\b", re.IGNORECASE)
SPLIT_NOT = re.compile(r"(\w) (n[’']t)\b", re.IGNORECASE)


def join_apostrophes(en: str) -> str:
    """Rule 1b: "Nurpur 's" -> "Nurpur's", "do n't" -> "don't"."""
    return SPLIT_NOT.sub(r"\1\2", SPLIT_APOSTROPHE.sub(r"\1", en))


def script_counts(text: str) -> tuple[int, int, int]:
    """Count (Devanagari, Latin, other) letters in a sentence."""
    return (len(DEVANAGARI.findall(text)), len(LATIN.findall(text)), len(OTHER_LETTER.findall(text)))


# ---------------------------------------------------------------------------
# The rules. Each returns True = REMOVE this pair.
# ---------------------------------------------------------------------------
def is_empty(en: str, hi: str, cfg: dict) -> bool:
    return en == "" or hi == ""


def is_junk(en: str, hi: str, cfg: dict) -> bool:
    return bool(JUNK_PATTERNS.search(en) or JUNK_PATTERNS.search(hi))


def is_wrong_script(en: str, hi: str, cfg: dict) -> bool:
    min_ratio = cfg["min_script_ratio"]
    deva_hi, latin_hi, other_hi = script_counts(hi)
    deva_en, latin_en, other_en = script_counts(en)
    letters_hi = deva_hi + latin_hi + other_hi
    letters_en = deva_en + latin_en + other_en
    hindi_ok = letters_hi > 0 and deva_hi / letters_hi >= min_ratio
    english_ok = letters_en > 0 and deva_en == 0 and latin_en / letters_en >= min_ratio
    return not (hindi_ok and english_ok)


def is_identical(en: str, hi: str, cfg: dict) -> bool:
    return en.lower() == hi.lower()


def is_too_short(en: str, hi: str, cfg: dict) -> bool:
    return n_words(en) < cfg["min_words"] or n_words(hi) < cfg["min_words"]


def is_too_long(en: str, hi: str, cfg: dict) -> bool:
    return n_words(en) > cfg["max_words"] or n_words(hi) > cfg["max_words"]


def is_bad_ratio(en: str, hi: str, cfg: dict) -> bool:
    a, b = n_words(en), n_words(hi)
    return max(a, b) / min(a, b) > cfg["max_length_ratio"]   # min >= 3 here (rule 6 ran first)


# Rules 1–8 look at ONE pair at a time. Rules 9 (duplicates) and 10 (leakage) need memory
# of other pairs, so they are handled in clean_train() below.
PAIR_RULES = [
    ("empty", is_empty),
    ("junk_or_software_string", is_junk),
    ("wrong_script", is_wrong_script),
    ("identical_source_target", is_identical),
    ("too_short", is_too_short),
    ("too_long", is_too_long),
    ("bad_length_ratio", is_bad_ratio),
]


def dedup_key(en: str, hi: str, dedup_on: str) -> str:
    """What counts as 'the same'. source: same English (ignoring case). pair: same English AND Hindi."""
    return en.lower() if dedup_on == "source" else en.lower() + "\t" + hi


def clean_train(en_lines, hi_lines, dev_test_en, dev_test_hi, cfg, rng):
    """Apply all rules in order. Returns kept pairs, the funnel, and removed examples."""
    funnel = [("raw", len(en_lines))]
    removed = {}                      # rule name -> list of removed (en, hi) pairs

    # Rule 1: normalise every sentence (removes nothing).
    pairs = [(normalize(e, cfg["unicode_form"]), normalize(h, cfg["unicode_form"]))
             for e, h in zip(en_lines, hi_lines)]
    funnel.append(("unicode_whitespace_normalised", len(pairs)))

    # Rule 1b: join split apostrophes in English (removes nothing).
    if cfg["fix_split_apostrophes"]:
        pairs = [(join_apostrophes(e), h) for e, h in pairs]
        funnel.append(("english_apostrophes_joined", len(pairs)))

    # Rules 2–8: one pair at a time.
    for name, rule in PAIR_RULES:
        kept, dropped = [], []
        for en, hi in pairs:
            (dropped if rule(en, hi, cfg) else kept).append((en, hi))
        pairs = kept
        removed[name] = dropped
        funnel.append((name, len(pairs)))

    # Rule 9: duplicates — keep the first time we see a sentence.
    seen, kept, dropped = set(), [], []
    for en, hi in pairs:
        key = dedup_key(en, hi, cfg["dedup_on"])
        (dropped if key in seen else kept).append((en, hi))
        seen.add(key)
    pairs, removed["duplicate"] = kept, dropped
    funnel.append(("duplicate", len(pairs)))

    # Rule 10: leakage — the pair's English or Hindi also appears in dev/test.
    kept, dropped = [], []
    for en, hi in pairs:
        leak = en.lower() in dev_test_en or hi in dev_test_hi
        (dropped if leak else kept).append((en, hi))
    pairs, removed["leakage_dev_test"] = kept, dropped
    funnel.append(("leakage_dev_test", len(pairs)))

    # Save a few random examples of each removed type (for the viva).
    k = cfg["removed_examples_per_rule"]
    examples = {name: rng.sample(lst, min(k, len(lst))) for name, lst in removed.items()}
    removed_counts = {name: len(lst) for name, lst in removed.items()}
    return pairs, funnel, removed_counts, examples


def write_removed_examples(path, examples, removed_counts) -> None:
    """Markdown file with real removed pairs per rule."""
    lines = ["# Step 1 — examples of removed training pairs", "",
             "Random examples (seed 42) of pairs each cleaning rule removed. Real data from IITB train.", ""]
    for name, pairs in examples.items():
        lines += [f"## {name} — {removed_counts[name]:,} pairs removed", "",
                  "| English | Hindi |", "|---|---|"]
        for en, hi in pairs:
            esc = lambda s: (s or "*(empty)*").replace("|", "\\|")
            lines.append(f"| {esc(en)} | {esc(hi)} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="only use the first N training pairs (quick test)")
    args = parser.parse_args()

    cfg_all = load_config()
    cfg = cfg_all["data"]
    set_seed(cfg_all["seed"])
    rng = random.Random(cfg_all["seed"])

    raw = project_path(cfg_all["paths"]["raw_data"])
    out = project_path(cfg_all["paths"]["processed_data"])
    stats_dir = project_path(cfg_all["paths"]["results"]) / "data"
    out.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    # --- Dev and test: only normalise (no filtering, see plan D1) ---
    dev_test = {}
    for split in ("dev", "test"):
        en = [normalize(s, cfg["unicode_form"]) for s in read_lines(raw / f"{split}.en")]
        hi = [normalize(s, cfg["unicode_form"]) for s in read_lines(raw / f"{split}.hi")]
        assert len(en) == len(hi), f"{split}: {len(en)} English vs {len(hi)} Hindi lines"
        dev_test[split] = (en, hi)
    dev_test_en = {s.lower() for split in dev_test.values() for s in split[0]}
    dev_test_hi = {s for split in dev_test.values() for s in split[1]}

    # --- Train: all rules ---
    train_en, train_hi = read_lines(raw / "train.en"), read_lines(raw / "train.hi")
    assert len(train_en) == len(train_hi), "train .en and .hi have different line counts"
    if args.limit:
        train_en, train_hi = train_en[: args.limit], train_hi[: args.limit]

    pool, funnel, removed_counts, examples = clean_train(
        train_en, train_hi, dev_test_en, dev_test_hi, cfg, rng)

    for name, count in funnel:
        print(f"{name:<32}{count:>12,}")

    # --- Random 150k subset (seed 42) ---
    size = cfg["train_subset_size"]
    if len(pool) < size and not args.limit:
        raise SystemExit(f"STOP: only {len(pool):,} clean pairs, fewer than {size:,}. Ask before loosening rules.")
    subset = rng.sample(pool, min(size, len(pool)))
    debug = subset[: cfg["debug_subset_size"]]

    # --- Write files ---
    suffix = "_limit" if args.limit else ""    # a quick test never overwrites the real files
    files = {f"train{suffix}": subset, f"debug_train{suffix}": debug}
    if not args.limit:
        files["dev"] = list(zip(*dev_test["dev"]))
        files["test"] = list(zip(*dev_test["test"]))
    for name, pairs in files.items():
        write_lines(out / f"{name}.en", [e for e, _ in pairs])
        write_lines(out / f"{name}.hi", [h for _, h in pairs])

    # --- Final leakage check on what we actually wrote ---
    overlap = sum(1 for e, h in subset if e.lower() in dev_test_en or h in dev_test_hi)
    print(f"\nclean pool: {len(pool):,}   train subset: {len(subset):,}   "
          f"debug: {len(debug):,}   leakage overlaps: {overlap}")

    if not args.limit:
        clean_stats = {
            "funnel": funnel,
            "removed_counts": removed_counts,
            "clean_pool_size": len(pool),
            "train_subset_size": len(subset),
            "debug_subset_size": len(debug),
            "dev_size": len(dev_test["dev"][0]),
            "test_size": len(dev_test["test"][0]),
            "leakage_overlaps_in_train_subset": overlap,
            "config": cfg,
        }
        (stats_dir / "clean_stats.json").write_text(json.dumps(clean_stats, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
        write_removed_examples(stats_dir / "removed_examples.md", examples, removed_counts)
        print(f"saved {stats_dir / 'clean_stats.json'} and removed_examples.md")


if __name__ == "__main__":
    main()
