"""Shared constants, loaders, and Markov ranking for the cipher."""

import json
import re

import lang as _lang

SMOOTH_K = 3  # backoff blend: each level weighs n/(n + SMOOTH_K), n = level's corpus count

# Per-language caches
_features_cache: dict[str, dict[str, dict[str, float]]] = {}
_derived_cache: dict[str, dict] = {}
_follower_cache: dict[str, dict[str, dict[str, int]]] = {}
_start_cache: dict[str, dict[str, int]] = {}
_pos_cache: dict[str, dict[int, dict[str, int]]] = {}


def features() -> dict[str, dict[str, float]]:
    """Load and cache letter features for the current language."""
    code = _lang.get_lang()
    if code not in _features_cache:
        with open(_lang.features_path(), encoding="utf-8") as f:
            _features_cache[code] = json.load(f)
    return _features_cache[code]


def is_vowel(ch: str) -> bool:
    """Check if a letter is a vowel based on its features."""
    return bool(features()[ch]["Vowel"])


def _derived():
    """Load and cache derived constants for the current language."""
    code = _lang.get_lang()
    if code not in _derived_cache:
        feat = features()
        ltrs = sorted(feat.keys())
        alpha = _lang.alphabet()
        regex = _lang.alphabet_regex()
        vow = sorted(ch for ch in ltrs if feat[ch]["Vowel"])
        _derived_cache[code] = {
            "letters": ltrs,
            "vowels": vow,
            "vowel_set": set(vow),
            "consonants": sorted(ch for ch in ltrs if not feat[ch]["Vowel"]),
            "alphabet": set(alpha),
            "alpha_lower_re": re.compile(rf"^[{regex}]+$"),
            "non_alpha_re": re.compile(f"([^{alpha}{alpha.upper()}]+)"),
        }
    return _derived_cache[code]


def letters() -> list[str]:
    return _derived()["letters"]


def vowels() -> list[str]:
    return _derived()["vowels"]


def vowel_set() -> set[str]:
    return _derived()["vowel_set"]


def consonants() -> list[str]:
    return _derived()["consonants"]


def alphabet() -> set[str]:
    return _derived()["alphabet"]


def alpha_lower_re() -> re.Pattern:
    return _derived()["alpha_lower_re"]


def non_alpha_re() -> re.Pattern:
    return _derived()["non_alpha_re"]


def alpha_len(word):
    """Count encryptable lowercase alphabet characters in a word."""
    alph = alphabet()
    return sum(1 for ch in word if ch.lower() in alph)


def load_wordlist():
    """Load filtered word list as [(word, frequency), ...]."""
    with open(_lang.wordlist_path(), encoding="utf-8") as f:
        return json.load(f)


def load_bigram_transitions():
    """Load bigram transition counts."""
    with open(_lang.bigram_transitions_path(), encoding="utf-8") as f:
        return json.load(f)


def load_trigram_transitions():
    """Load trigram transition counts."""
    with open(_lang.trigram_transitions_path(), encoding="utf-8") as f:
        return json.load(f)


def _follower_counts(bigram_transitions):
    """Aggregate follower counts per last letter: all bigram_transitions[*X] rows summed."""
    code = _lang.get_lang()
    if code not in _follower_cache:
        ltrs = letters()
        table: dict[str, dict[str, int]] = {}
        for key, nexts in bigram_transitions.items():
            last = key[-1]
            row = table.setdefault(last, dict.fromkeys(ltrs, 0))
            for ch, count in nexts.items():
                if ch in row:
                    row[ch] += count
        _follower_cache[code] = table
    return _follower_cache[code]


def _start_counts(bigram_transitions):
    """Word-initial letter counts: total corpus weight of words starting with each letter."""
    code = _lang.get_lang()
    if code not in _start_cache:
        _start_cache[code] = {
            ch: sum(bigram_transitions.get("^" + ch, {}).values()) for ch in letters()
        }
    return _start_cache[code]


def _pos_anchor_counts(bigram_transitions, trigram_transitions=None):
    """Aggregate letter counts by word position (2 and 3), for ^-anchored contexts.

    Position-blind follower counts leak mid-word patterns into word starts
    (doubled letters like "tt" are common mid-word but never start words), so
    ^-anchored contexts back off to position-specific letter statistics.
    """
    code = _lang.get_lang()
    table = _pos_cache.get(code)
    # Rebuild if missing, or if a trigram-less first caller left the pos-3
    # level out and we now have trigram data (cache shape must not depend on
    # call order).
    if table is None or (trigram_transitions is not None and 3 not in table):
        ltrs = letters()
        pos2 = dict.fromkeys(ltrs, 0)
        for key, nexts in bigram_transitions.items():
            if key.startswith("^"):
                for ch, count in nexts.items():
                    if ch in pos2:
                        pos2[ch] += count
        table = {2: pos2}
        if trigram_transitions is not None:
            pos3 = dict.fromkeys(ltrs, 0)
            for key, nexts in trigram_transitions.items():
                if key.startswith("^"):
                    for ch, count in nexts.items():
                        if ch in pos3:
                            pos3[ch] += count
            table[3] = pos3
        _pos_cache[code] = table
    return _pos_cache[code]


def markov_counts(ltrs, bigram_transitions, context, trigram_transitions=None):
    """Smoothed Markov scores for each letter given context.

    Interpolated backoff instead of hard fallback: starting from the global
    letter frequency distribution, each available level blends in with weight
    n/(n + SMOOTH_K) where n is that level's corpus count. Levels from lowest
    to highest: letter frequency, follower counts of the last letter, exact
    bigram context (last 2 chars), exact trigram context (3 chars). For the
    "^" context the word-initial letter counts are the only level.

    Scores are probability-scale floats and never exactly zero, so letters
    unseen in a rich context still rank by lower-order plausibility rather
    than collapsing to global frequency order.
    """
    feat = features()
    freq_total = sum(feat[ch]["Frequency"] for ch in ltrs) or 1
    dist = {ch: feat[ch]["Frequency"] / freq_total for ch in ltrs}

    levels = []
    if context == "^":
        levels.append(_start_counts(bigram_transitions))
    else:
        if context.startswith("^"):
            # ^-anchored: next char is at word position len(context)+1-1 = 2 or 3
            pos_tables = _pos_anchor_counts(bigram_transitions, trigram_transitions)
            pos = len(context)
            if pos in pos_tables:
                levels.append(pos_tables[pos])
        else:
            follower = _follower_counts(bigram_transitions)
            if context[-1] in follower:
                levels.append(follower[context[-1]])
        if len(context) >= 2 and context[-2:] in bigram_transitions:
            levels.append(bigram_transitions[context[-2:]])
        if trigram_transitions is not None and len(context) == 3 and context in trigram_transitions:
            levels.append(trigram_transitions[context])

    for table in levels:  # low to high: each level overrides the blend below it
        row = {ch: table.get(ch, 0) for ch in ltrs}
        n = sum(row.values())
        if n <= 0:
            continue
        w = n / (n + SMOOTH_K)
        dist = {ch: w * row[ch] / n + (1 - w) * dist[ch] for ch in ltrs}

    return dist


def rank_by_markov(ltrs, bigram_transitions, context, trigram_transitions=None):
    """Rank letters by Markov transition probability from context, descending.

    Uses trigram context when trigram_transitions is provided and context is 3 chars.
    Falls back to bigram then unigram.
    Tiebreak: letter frequency, then alphabetical.
    """
    counts = markov_counts(ltrs, bigram_transitions, context, trigram_transitions)
    feat = features()
    return sorted(ltrs, key=lambda ch: (-counts[ch], -feat[ch]["Frequency"], ch))
