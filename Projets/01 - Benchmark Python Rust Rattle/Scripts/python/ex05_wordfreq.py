#!/usr/bin/env python3
"""EX05 - Frequence de mots & HashMap (300_000 mots) - Python."""

import time

NUM_WORDS = 300_000
VOCAB_SIZE = 2048
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717


def build_vocab(size: int) -> list[str]:
    consonants = "bcdfghjklmnpqrstvwxz"
    vowels = "aeiouy"
    vocab: list[str] = []
    for idx in range(size):
        length = 4 + (idx % 6)
        h = ((idx + 1) * 0x9E3779B97F4A7C15) & MASK64
        chars: list[str] = []
        for pos in range(length):
            h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            if pos % 2 == 0:
                chars.append(consonants[h % len(consonants)])
            else:
                chars.append(vowels[h % len(vowels)])
        vocab.append("".join(chars))
    return vocab


def build_corpus(num_words: int, vocab: list[str]) -> str:
    state = 0x123456789ABCDEF0
    vlen = len(vocab)
    parts: list[str] = []
    for i in range(num_words):
        state ^= state >> 12
        state = (state ^ (state << 25)) & MASK64
        state ^= state >> 27
        r = (state * MULT) & MASK64
        u = r % vlen
        v = (r >> 16) % vlen
        w = vocab[u if u < v else v]
        if i % 5 == 0:
            w = w[0].upper() + w[1:]
        if i % 23 == 0:
            w = w + "."
        elif i % 11 == 0:
            w = w + ","
        parts.append(w)
    return " ".join(parts)


def count_word_frequencies(text: str) -> tuple[int, int, list[tuple[str, int]]]:
    counts: dict[str, int] = {}
    total_tokens = 0
    buf: list[str] = []

    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:
            buf.append(chr(code + 32))
        elif 97 <= code <= 122:
            buf.append(ch)
        else:
            if buf:
                word = "".join(buf)
                buf.clear()
                counts[word] = counts.get(word, 0) + 1
                total_tokens += 1
    if buf:
        word = "".join(buf)
        counts[word] = counts.get(word, 0) + 1
        total_tokens += 1

    items = list(counts.items())
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return len(counts), total_tokens, items[:10]


def fnv1a_top10(top10: list[tuple[str, int]]) -> int:
    h = 0xCBF29CE484222325
    for word, cnt in top10:
        entry = f"{word}:{cnt};".encode("ascii")
        for b in entry:
            h = ((h ^ b) * 0x100000001B3) & MASK64
    return h


def main() -> None:
    vocab = build_vocab(VOCAB_SIZE)
    corpus = build_corpus(NUM_WORDS, vocab)

    t0 = time.perf_counter_ns()
    distinct, total_tokens, top10 = count_word_frequencies(corpus)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    h = fnv1a_top10(top10)
    print(f"RESULT|exercise=ex05_wordfreq|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={distinct}:{total_tokens}:{h:016x}")


if __name__ == "__main__":
    main()
