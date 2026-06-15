"""Parse Norwegian NB Digital n-gram corpus (Bokmål)."""

import csv
import re
from pathlib import Path

import lang as _lang

MIN_LENGTH = 2
MIN_FREQUENCY = 60_000


def parse_corpus(corpus_dir: Path) -> list[tuple[str, int]]:
    """Parse NB Digital unigram CSV, filtering for Bokmål.

    Expected file: corpus_dir/ngram-2022-digibok-unigram.csv
    Format: CSV with columns: first, lang, freq, json
    Source: https://data.norge.no/en/datasets/9e7a8dc9-2c74-3fab-a502-d9363a5fc738 (CC0)
    """
    valid_chars = re.compile(rf"^[{_lang.alphabet_regex()}]+$")

    corpus_file = corpus_dir / "ngram-2022-digibok-unigram.csv"
    freqs: dict[str, int] = {}

    with open(corpus_file, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["lang"] != "nob":
                continue

            # All-uppercase forms are Roman numerals (II, XIV), acronyms, and
            # all-caps OCR headings, not words; they pollute letter statistics.
            if row["first"].isupper():
                continue

            word = row["first"].lower()
            freq = int(row["freq"])

            if len(word) < MIN_LENGTH:
                continue
            if not valid_chars.match(word):
                continue

            freqs[word] = freqs.get(word, 0) + freq

    words = [(w, f) for w, f in freqs.items() if f >= MIN_FREQUENCY]
    words.sort(key=lambda x: x[1], reverse=True)
    return words
