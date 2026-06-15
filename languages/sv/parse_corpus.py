"""Parse Swedish PAROLE corpus."""

import re
from collections import defaultdict
from pathlib import Path

import lang as _lang

EXCLUDED_CLASSES = {"MAD", "MID", "PAD"}
EXCLUDED_EXACT = {"RG.GEN", "RO.GEN"}
EXCLUDED_PREFIXES: tuple[str, ...] = ()
EXCLUDED_SUFFIXES = (".AN", ".SMS")
MIN_LENGTH = 2
MIN_FREQUENCY = 50


def parse_corpus(corpus_dir: Path) -> list[tuple[str, int]]:
    """Parse PAROLE corpus, return (word, frequency) sorted by freq desc.

    Expected file: corpus_dir/parole.txt
    Format: tab-delimited, columns: word_form, word_class, _, _, frequency
    Source: https://spraakbanken.gu.se/resurser/parole (CC-BY 4.0)
    """
    valid_chars = re.compile(rf"^[{_lang.alphabet_regex()}]+$")
    freqs: defaultdict[str, int] = defaultdict(int)

    corpus_file = corpus_dir / "parole.txt"
    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue

            word_form = parts[0].lower()
            word_class = parts[1]
            freq = int(parts[4])

            if word_class in EXCLUDED_CLASSES or word_class in EXCLUDED_EXACT:
                continue
            if any(word_class.startswith(p) for p in EXCLUDED_PREFIXES):
                continue
            if any(word_class.endswith(s) for s in EXCLUDED_SUFFIXES):
                continue
            if len(word_form) < MIN_LENGTH:
                continue
            if not valid_chars.match(word_form):
                continue

            freqs[word_form] += freq

    words = [(w, f) for w, f in freqs.items() if f >= MIN_FREQUENCY]
    words.sort(key=lambda x: x[1], reverse=True)
    return words
