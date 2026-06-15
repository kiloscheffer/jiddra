"""Per-language tuning harness: one-factor-at-a-time sweeps around the current config.

For each tunable in SWEEPS, vary it over its candidate values while holding
everything else at the language's effective config (module defaults plus its
config.json cipher block). Tunables are injected directly into
cipher._tunables_cache, so config.json overrides can't shadow swept values.

Encrypts the top-SAMPLE wordlist words (frequency-weighted) per config and
reports letter MSE, real-word rate, zero-support rates, and roundtrip plus
encrypt-twice (involution) failure counts. Run after corpus or scoring
changes; adopted values go into cipher.py defaults (tuned for English) or a
language's config.json cipher block.
"""

import sys
from collections import Counter

import cipher
import common
import lang as _lang

SAMPLE = 3000

SWEEPS = {
    "BIGRAM_WEIGHT": (0, 1, 2),
    "PAIR_FLOOR": (0.02, 0.005),
    "LENGTH_START_WEIGHT": (0, 1),
    "LENGTH_END_WEIGHT": (0, 0.5, 1),
    "TRIE_WEIGHT": (0, 0.8, 0.9, 0.95),
    "CONT_WEIGHT": (0, 0.5, 1),
    "PENULT_WEIGHT": (0, 0.5, 1),
}


def metrics(words, vocab, bi, tri):
    LETTERS = common.letters()
    feat = common.features()
    cache = {}
    letter_counts = Counter()
    total_chars = 0
    pair0 = pair_t = start0 = end0 = tri0 = tri_t = bound_t = 0
    rt_fail = inv_fail = 0
    real_w = total_w = 0

    for word, freq in words:
        if common.alpha_len(word) < 2:
            continue
        enc = cipher.encrypt_word(word, bi, tri, cache)
        if cipher.decrypt_word(enc, bi, tri, cache) != word:
            rt_fail += 1
        if cipher.encrypt_word(enc, bi, tri, cache) != word:
            inv_fail += 1

        total_w += freq
        if enc in vocab:
            real_w += freq

        for ch in enc:
            letter_counts[ch] += freq
            total_chars += freq
        for i in range(len(enc) - 1):
            pair_t += freq
            if enc[i : i + 2] not in bi:
                pair0 += freq
        bound_t += freq
        if bi.get("^" + enc[0], {}).get(enc[1], 0) == 0:
            start0 += freq
        if bi.get(enc[-2:], {}).get("$", 0) == 0:
            end0 += freq
        for i in range(len(enc) - 2):
            tri_t += freq
            if bi.get(enc[i : i + 2], {}).get(enc[i + 2], 0) == 0:
                tri0 += freq

    mse = sum(
        (letter_counts.get(ch, 0) / total_chars * 100 - feat[ch]["Frequency"]) ** 2
        for ch in LETTERS
    ) / len(LETTERS)
    return {
        "real": real_w / total_w * 100,
        "mse": mse,
        "pair0": pair0 / pair_t * 100,
        "start0": start0 / bound_t * 100,
        "end0": end0 / bound_t * 100,
        "tri0": tri0 / tri_t * 100,
        "rt": rt_fail,
        "inv": inv_fail,
    }


def run_config(code, tun, words, vocab, bi, tri):
    cipher._tunables_cache.clear()
    cipher._tunables_cache[code] = dict(tun)
    # PAIR_FLOOR is baked into these tables at build time; rebuild per config.
    # The prefix trie reads TRIE_WEIGHT at blend time and can stay cached.
    cipher._pair_freq_cache.clear()
    cipher._length_tables_cache.clear()
    return metrics(words, vocab, bi, tri)


def show(label, m):
    print(
        f"{label:<24} | {m['real']:>6.1f} | {m['mse']:>6.3f} {m['pair0']:>6.3f} "
        f"{m['start0']:>7.3f} {m['end0']:>6.3f} {m['tri0']:>6.3f} | "
        f"{m['rt']:>3} {m['inv']:>3}"
    )


def main():
    code = sys.argv[1] if len(sys.argv) > 1 else "en"
    _lang.set_lang(code)
    bi = common.load_bigram_transitions()
    tri = common.load_trigram_transitions()
    all_words = common.load_wordlist()
    vocab = {w for w, _ in all_words}
    words = all_words[:SAMPLE]

    base = {name: getattr(cipher, name) for name in cipher._TUNABLE_NAMES}
    for key, val in _lang.config().get("cipher", {}).items():
        base[key.upper()] = val

    print(
        f"lang={code} sample={SAMPLE} (frequency-weighted), "
        f"one-factor-at-a-time around current config"
    )
    print(
        f"{'config':<24} | {'real%':>6} | {'mse':>6} {'pair0':>6} {'start0':>7} "
        f"{'end0':>6} {'tri0':>6} | {'rt':>3} {'inv':>3}"
    )
    show("base", run_config(code, base, words, vocab, bi, tri))
    for key, values in SWEEPS.items():
        for val in values:
            if val == base[key]:
                continue
            m = run_config(code, {**base, key: val}, words, vocab, bi, tri)
            show(f"{key.lower()}={val}", m)


if __name__ == "__main__":
    main()
