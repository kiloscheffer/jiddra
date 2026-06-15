"""Parse German OpenSubtitles 2018 frequency list (hermitdave/FrequencyWords)."""

import re
from pathlib import Path

import lang as _lang

MIN_LENGTH = 2
MIN_FREQUENCY = 200


def parse_corpus(corpus_dir: Path) -> list[tuple[str, int]]:
    """Parse de_full.txt: one "word count" pair per line, frequency-sorted.

    ß is folded to ss (always a valid German spelling) and kept out of the
    alphabet: Python's "ß".upper() is "SS", so an uppercase input letter
    mapping to ß would emit two characters and break the roundtrip.

    Expected file: corpus_dir/de_full.txt
    Source: https://github.com/hermitdave/FrequencyWords (content/2018/de,
    derived from OpenSubtitles 2018, CC-BY-SA 4.0)
    """
    valid_chars = re.compile(rf"^[{_lang.alphabet_regex()}]+$")

    corpus_file = corpus_dir / "de_full.txt"
    freqs: dict[str, int] = {}

    with open(corpus_file, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            word, freq = parts[0].replace("ß", "ss"), int(parts[1])

            if len(word) < MIN_LENGTH:
                continue
            if not valid_chars.match(word):
                continue

            freqs[word] = freqs.get(word, 0) + freq

    words = [(w, f) for w, f in freqs.items() if f >= MIN_FREQUENCY]
    words.sort(key=lambda x: x[1], reverse=True)
    return words
