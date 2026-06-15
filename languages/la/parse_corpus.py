"""Parse Latin LatinISE corpus (Sketch Engine vertical format)."""

import re
from collections import defaultdict
from pathlib import Path

import lang as _lang

MIN_LENGTH = 2
MIN_FREQUENCY = 50

EXCLUDED_POS = {"PUN", "NUM", "NONLAT"}
# Strict Roman numeral grammar. Real numerals also hide under wrong POS tags,
# but di/dii/mi/vi are genuine Latin words that happen to parse as numerals.
ROMAN_RE = re.compile(r"^(?=[ivxlcdm])m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
ROMAN_WHITELIST = {"di", "dii", "mi", "vi"}


def parse_corpus(corpus_dir: Path) -> list[tuple[str, int]]:
    """Parse LatinISE vertical file, return (word, frequency) sorted by freq desc.

    Expected file: corpus_dir/latin14.txt
    Format: one token per line: word<TAB>POS<TAB>lemma; structural lines start with "<"
    Source: https://lindat.mff.cuni.cz/repository/xmlui/handle/11372/LRT-6140 (CC BY-NC-SA 4.0)
    """
    valid_chars = re.compile(rf"^[{_lang.alphabet_regex()}]+$")
    freqs: defaultdict[str, int] = defaultdict(int)

    corpus_file = corpus_dir / "latin14.txt"
    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            if line.startswith("<"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue

            word = parts[0].lower()
            pos = parts[1].strip()

            if pos in EXCLUDED_POS:
                continue
            if len(word) < MIN_LENGTH:
                continue
            if not valid_chars.match(word):
                continue
            if ROMAN_RE.match(word) and word not in ROMAN_WHITELIST:
                continue

            freqs[word] += 1

    words = [(w, f) for w, f in freqs.items() if f >= MIN_FREQUENCY]
    words.sort(key=lambda x: x[1], reverse=True)
    return words
