"""Parse English Google Books n-gram corpus (via hackerb9/gwordlist)."""

import re
from pathlib import Path

import lang as _lang

MIN_LENGTH = 2
MIN_FREQUENCY = 2_000_000


def parse_corpus(corpus_dir: Path) -> list[tuple[str, int]]:
    """Parse gwordlist frequency-alpha-alldicts.txt.

    Expected file: corpus_dir/frequency-alpha-alldicts.txt
    Format: fixed-width columns — ranking, word, count (with commas), percent, cumulative
    Source: https://github.com/hackerb9/gwordlist (CC-BY 3.0)
    """
    valid_chars = re.compile(rf"^[{_lang.alphabet_regex()}]+$")

    corpus_file = corpus_dir / "frequency-alpha-alldicts.txt"
    freqs: dict[str, int] = {}

    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 3:
                continue

            # parts[0] = ranking, parts[1] = word, parts[2] = count with commas
            # All-uppercase source forms are Roman numerals (II, XIV) and
            # acronyms (IL, DC), not words; they pollute the letter statistics.
            if parts[1].isupper():
                continue
            word = parts[1].lower()
            freq = int(parts[2].replace(",", ""))

            if len(word) < MIN_LENGTH:
                continue
            if not valid_chars.match(word):
                continue

            freqs[word] = freqs.get(word, 0) + freq

    words = [(w, f) for w, f in freqs.items() if f >= MIN_FREQUENCY]
    words.sort(key=lambda x: x[1], reverse=True)
    return words
