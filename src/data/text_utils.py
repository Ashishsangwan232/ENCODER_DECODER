"""
text_utils.py — small text helpers shared by clean.py and stats.py.
"""
import re
import unicodedata

# Zero-width / invisible characters we delete. We KEEP ZWJ (U+200D) and ZWNJ (U+200C),
# because in Hindi they change how letters join (e.g. half-letters) — removing them can
# change the spelling.
_INVISIBLE = re.compile(r"[​‎‏⁠﻿­]")
_SPACES = re.compile(r"\s+")


def normalize(text: str, form: str = "NFC") -> str:
    """Rule 1: one Unicode form + clean whitespace.
    - NFC: the same letter is always stored the same way.
    - control characters (tabs, etc.) become spaces; invisible characters are removed.
    - many spaces -> one space; no spaces at the start or end."""
    text = unicodedata.normalize(form, text)
    text = _INVISIBLE.sub("", text)
    text = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in text)
    return _SPACES.sub(" ", text).strip()


def n_words(text: str) -> int:
    """Number of words = pieces separated by spaces."""
    return len(text.split())


def read_lines(path) -> list[str]:
    """Read a file with one sentence per line (keeps empty lines, so .en and .hi stay aligned)."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().split("\n")[:-1]   # file ends with "\n" -> drop the last empty piece


def write_lines(path, lines) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
