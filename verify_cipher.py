"""Verify trigram dual-context rank cipher: roundtrip correctness and output quality."""

from collections import Counter

import common
import lang as _lang


def verify_roundtrip(words, bigram_transitions, trigram_transitions):
    """Verify decrypt(encrypt(word)) == word AND encrypt(encrypt(word)) == word.

    The decrypt check exercises the inverse-permutation path; the
    encrypt-twice check is the involution property itself. The latter is the
    one that fails if the cost matrix ever loses its transpose symmetry —
    decrypt would still pass by construction.
    """
    from cipher import decrypt_word, encrypt_word

    cache = {}
    failures = []

    for word, _freq in words:
        encrypted = encrypt_word(word, bigram_transitions, trigram_transitions, cache)
        decrypted = decrypt_word(encrypted, bigram_transitions, trigram_transitions, cache)
        if decrypted != word:
            failures.append((word, encrypted, decrypted))
        twice = encrypt_word(encrypted, bigram_transitions, trigram_transitions, cache)
        if twice != word:
            failures.append((word, encrypted, twice))

    return failures, len(words)


def output_quality_metrics(words, bigram_transitions, trigram_transitions):
    """Encrypt the full wordlist and measure ciphertext quality."""
    from cipher import encrypt_word

    ALPHABET = common.alphabet()
    LETTERS = common.letters()
    feat = common.features()

    cache = {}
    cipher_counts = Counter()
    total_chars = 0
    bigram_counts = Counter()
    trigram_hit_count = 0
    trigram_total_count = 0
    vocab = {w for w, _ in words}
    real_words = total_words = 0
    real_46 = total_46 = 0

    for word, freq in words:
        alen = common.alpha_len(word)
        if alen <= 1:
            continue

        # Track trigram context hits for stats
        plain_ctx = "^"
        for ch in word:
            if ch not in ALPHABET:
                continue
            if len(plain_ctx) == 3 and plain_ctx in trigram_transitions:
                trigram_hit_count += freq
            trigram_total_count += freq
            plain_ctx = (plain_ctx + ch)[-3:]

        encrypted = encrypt_word(word, bigram_transitions, trigram_transitions, cache)
        total_words += freq
        if encrypted in vocab:
            real_words += freq
        if 4 <= len(word) <= 6:
            total_46 += freq
            if encrypted in vocab:
                real_46 += freq
        for ch in encrypted:
            cipher_counts[ch] += freq
            total_chars += freq
        for i in range(len(encrypted) - 1):
            bigram_counts[encrypted[i : i + 2]] += freq

    # Ciphertext letter frequencies
    cipher_freq = {ch: cipher_counts.get(ch, 0) / total_chars * 100 for ch in LETTERS}

    # Natural frequencies from features (already in %)
    natural_freq = {ch: feat[ch]["Frequency"] for ch in LETTERS}

    # MSE
    mse = sum((cipher_freq[ch] - natural_freq[ch]) ** 2 for ch in LETTERS) / len(LETTERS)

    # Rare letter stats (letters with frequency < 0.5%)
    rare_letters = [ch for ch in LETTERS if feat[ch]["Frequency"] < 0.5]

    # Bigram overlap: compare top-50 cipher vs top-50 natural
    natural_bigram_counts = Counter()
    for ctx, nexts in bigram_transitions.items():
        if not all(c in ALPHABET for c in ctx):
            continue
        for next_ch, count in nexts.items():
            if next_ch in ALPHABET:
                natural_bigram_counts[ctx[-1] + next_ch] += count

    natural_top50 = {b for b, _ in natural_bigram_counts.most_common(50)}
    cipher_top50 = {b for b, _ in bigram_counts.most_common(50)}
    bigram_overlap = len(natural_top50 & cipher_top50)

    # Top-10 bigrams for display
    top_cipher_bigrams = bigram_counts.most_common(10)
    total_bigrams = sum(bigram_counts.values())

    # Trigram hit rate
    trigram_hit_rate = trigram_hit_count / trigram_total_count * 100 if trigram_total_count else 0

    # Bigram ratio: cipher_count / natural_count — top-10 most overrepresented
    natural_bigram_total = sum(natural_bigram_counts.values())
    overrep_bigrams = []
    for bg, c_count in bigram_counts.items():
        n_count = natural_bigram_counts.get(bg, 0)
        c_rel = c_count / total_bigrams
        n_rel = n_count / natural_bigram_total if natural_bigram_total else 0
        ratio = c_rel / n_rel if n_rel > 0 else float("inf")
        overrep_bigrams.append((bg, ratio, c_rel * 100, n_rel * 100))
    overrep_bigrams.sort(key=lambda t: -t[1])
    top_overrep = overrep_bigrams[:10]

    return {
        "cipher_freq": cipher_freq,
        "natural_freq": natural_freq,
        "mse": mse,
        "rare_letters": rare_letters,
        "bigram_overlap": bigram_overlap,
        "top_cipher_bigrams": top_cipher_bigrams,
        "total_bigrams": total_bigrams,
        "trigram_hit_rate": trigram_hit_rate,
        "trigram_hits": trigram_hit_count,
        "trigram_total": trigram_total_count,
        "top_overrep_bigrams": top_overrep,
        "real_word_rate": real_words / total_words * 100 if total_words else 0.0,
        "real_word_rate_46": real_46 / total_46 * 100 if total_46 else 0.0,
    }


def zero_corpus_word_endings(words, bigram_transitions, trigram_transitions):
    """Encrypt wordlist and count words whose encrypted form doesn't end with
    a letter that commonly ends words in the corpus."""
    from cipher import encrypt_word

    ALPHABET = common.alphabet()

    # Build set of letters that appear before $ in bigram_transitions
    word_end_letters = set()
    for ctx, nexts in bigram_transitions.items():
        if "$" in nexts and ctx[-1] in ALPHABET:
            word_end_letters.add(ctx[-1])

    cache = {}
    bad_endings = 0
    total_words = 0
    bad_examples = []

    for word, freq in words:
        alen = common.alpha_len(word)
        if alen < 2:
            continue
        encrypted = encrypt_word(word, bigram_transitions, trigram_transitions, cache)
        last_alpha = next((ch for ch in reversed(encrypted) if ch.lower() in ALPHABET), None)
        if last_alpha and last_alpha.lower() not in word_end_letters:
            bad_endings += freq
            if len(bad_examples) < 5:
                bad_examples.append((word, encrypted))
        total_words += freq

    return bad_endings, total_words, bad_examples


def structural_metrics(words, bigram_transitions, trigram_transitions):
    """Encrypt the wordlist and measure structural defects in the ciphertext:
    letter pairs/triples with zero corpus support, and start/end letter drift.

    Support lookups: a pair (x, y) occurs somewhere in the corpus iff "xy" is a
    bigram key; "^x" -> y gives word-initial support, "xy" -> "$" word-final
    support, and "xy" -> z support for the triple xyz.
    """
    from cipher import encrypt_word

    LETTERS = common.letters()

    cache = {}
    counts = {key: [0, 0] for key in ("pair", "start_pair", "end_pair", "triple")}  # [zero, total]
    plain_start = Counter()
    plain_end = Counter()
    cipher_start = Counter()
    cipher_end = Counter()
    zero_examples = []

    for word, freq in words:
        if common.alpha_len(word) < 2:
            continue
        encrypted = encrypt_word(word, bigram_transitions, trigram_transitions, cache)

        plain_start[word[0]] += freq
        plain_end[word[-1]] += freq
        cipher_start[encrypted[0]] += freq
        cipher_end[encrypted[-1]] += freq

        for i in range(len(encrypted) - 1):
            counts["pair"][1] += freq
            if encrypted[i : i + 2] not in bigram_transitions:
                counts["pair"][0] += freq
                if len(zero_examples) < 8:
                    zero_examples.append((word, encrypted, encrypted[i : i + 2]))

        counts["start_pair"][1] += freq
        if bigram_transitions.get("^" + encrypted[0], {}).get(encrypted[1], 0) == 0:
            counts["start_pair"][0] += freq

        counts["end_pair"][1] += freq
        if bigram_transitions.get(encrypted[-2:], {}).get("$", 0) == 0:
            counts["end_pair"][0] += freq

        for i in range(len(encrypted) - 2):
            counts["triple"][1] += freq
            if bigram_transitions.get(encrypted[i : i + 2], {}).get(encrypted[i + 2], 0) == 0:
                counts["triple"][0] += freq

    def rate(key):
        zero, total = counts[key]
        return zero / total * 100 if total else 0.0

    def dist_mse(plain_counter, cipher_counter):
        p_total = sum(plain_counter.values()) or 1
        c_total = sum(cipher_counter.values()) or 1
        return sum(
            (cipher_counter.get(ch, 0) / c_total * 100 - plain_counter.get(ch, 0) / p_total * 100)
            ** 2
            for ch in LETTERS
        ) / len(LETTERS)

    return {
        "pair_zero_rate": rate("pair"),
        "start_pair_zero_rate": rate("start_pair"),
        "end_pair_zero_rate": rate("end_pair"),
        "triple_zero_rate": rate("triple"),
        "start_letter_mse": dist_mse(plain_start, cipher_start),
        "end_letter_mse": dist_mse(plain_end, cipher_end),
        "zero_pair_examples": zero_examples,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify cipher roundtrip and quality")
    parser.add_argument(
        "--lang", required=True, choices=_lang.available_languages(), help="language code"
    )
    args = parser.parse_args()

    _lang.set_lang(args.lang)

    lang_name = _lang.config()["name"]
    words = common.load_wordlist()
    bigram_transitions = common.load_bigram_transitions()
    trigram_transitions = common.load_trigram_transitions()

    # Roundtrip verification
    print("Running roundtrip test on full wordlist...")
    failures, n_words = verify_roundtrip(words, bigram_transitions, trigram_transitions)
    if failures:
        print(f"ROUNDTRIP FAILURES ({len(failures)}):")
        for w, e, d in failures[:10]:
            print(f"  {w} -> {e} -> {d}")
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more")
    else:
        print(f"Roundtrip: ALL {n_words} words passed")

    # Output quality metrics
    print(f"\nOutput quality metrics ({lang_name}, frequency-weighted wordlist encryption):")
    metrics = output_quality_metrics(words, bigram_transitions, trigram_transitions)

    print(f"  Letter frequency MSE vs {lang_name}: {metrics['mse']:.4f}")
    print(
        f"  Real-word rate: {metrics['real_word_rate']:.1f}% of word occurrences "
        f"({metrics['real_word_rate_46']:.1f}% for 4-6 letter words)"
    )

    print("\n  Rare letter usage:")
    for ch in metrics["rare_letters"]:
        cf = metrics["cipher_freq"][ch]
        nf = metrics["natural_freq"][ch]
        print(f"    {ch}: cipher {cf:.2f}%  natural {nf:.2f}%")

    print(f"\n  Top-50 bigram overlap with {lang_name}: {metrics['bigram_overlap']}/50")

    print("\n  Top-10 ciphertext bigrams:")
    for bg, count in metrics["top_cipher_bigrams"]:
        pct = count / metrics["total_bigrams"] * 100
        print(f"    {bg}: {pct:.2f}%")

    print(f"\n  Trigram context hit rate: {metrics['trigram_hit_rate']:.1f}%")
    print(
        f"  ({metrics['trigram_hits']} / {metrics['trigram_total']} char positions had full trigram context)"
    )

    print("\n  Top-10 overrepresented bigrams (cipher/natural ratio):")
    for bg, ratio, c_pct, n_pct in metrics["top_overrep_bigrams"]:
        if ratio == float("inf"):
            print(f"    {bg}: inf  (cipher {c_pct:.3f}%  natural 0%)")
        else:
            print(f"    {bg}: {ratio:.1f}x  (cipher {c_pct:.3f}%  natural {n_pct:.3f}%)")

    # Structural naturalness
    print("\nStructural naturalness (frequency-weighted, zero = no corpus support):")
    s = structural_metrics(words, bigram_transitions, trigram_transitions)
    print(f"  Pair zero-rate: {s['pair_zero_rate']:.2f}%")
    print(f"  Start-pair zero-rate: {s['start_pair_zero_rate']:.2f}%")
    print(f"  End-pair zero-rate: {s['end_pair_zero_rate']:.2f}%")
    print(f"  Triple zero-rate: {s['triple_zero_rate']:.2f}%")
    print(f"  Start-letter MSE: {s['start_letter_mse']:.4f}")
    print(f"  End-letter MSE: {s['end_letter_mse']:.4f}")
    if s["zero_pair_examples"]:
        print("  Zero-pair examples:")
        for plain, enc, pair in s["zero_pair_examples"][:5]:
            print(f"    {plain} -> {enc} ({pair})")

    # Zero-corpus word endings
    print(
        f"\nZero-corpus word endings (encrypted words ending in letter that never ends a {lang_name} word):"
    )
    bad, total_w, examples = zero_corpus_word_endings(
        words, bigram_transitions, trigram_transitions
    )
    rate = bad / total_w * 100 if total_w else 0
    print(f"  {bad}/{total_w} word-occurrences ({rate:.2f}%)")
    if examples:
        print("  Examples:")
        for plain, enc in examples:
            print(f"    {plain} -> {enc}")
