#!/usr/bin/env python3
"""EX05 - Frequence de mots & HashMap (300_000 mots) - Python+ (Numba @njit open-addressing HashMap)."""

import time

import numba as nb
import numpy as np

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


@nb.njit(cache=True)
def _grow_table(
    ht_entry: np.ndarray,
    word_hash: np.ndarray,
    distinct: int,
) -> np.ndarray:
    new_cap = ht_entry.shape[0] * 2
    mask_u = np.uint64(new_cap - 1)
    mask_i = np.int64(new_cap - 1)
    new_ht = np.full(new_cap, -1, dtype=np.int32)
    for eid in range(distinct):
        slot = np.int64(word_hash[eid] & mask_u)
        while new_ht[slot] != -1:
            slot = (slot + 1) & mask_i
        new_ht[slot] = eid
    return new_ht


@nb.njit(cache=True)
def count_words_jit(raw: np.ndarray):
    n = raw.shape[0]
    ht_cap = 8192
    ht_entry = np.full(ht_cap, -1, dtype=np.int32)

    entry_cap = 4096
    word_hash = np.empty(entry_cap, dtype=np.uint64)
    word_off = np.empty(entry_cap, dtype=np.int32)
    word_len = np.empty(entry_cap, dtype=np.int32)
    word_cnt = np.empty(entry_cap, dtype=np.int32)

    buf_cap = 65536
    word_buf = np.empty(buf_cap, dtype=np.uint8)
    buf_used = 0

    distinct = 0
    total_tokens = 0
    fnv_init = np.uint64(0xCBF29CE484222325)
    fnv_prime = np.uint64(0x100000001B3)

    in_word = False
    w_start = 0
    h = fnv_init

    for i in range(n + 1):
        if i < n:
            b = raw[i]
            if 65 <= b <= 90:
                lb = b + np.uint8(32)
                is_alpha = True
            elif 97 <= b <= 122:
                lb = b
                is_alpha = True
            else:
                lb = np.uint8(0)
                is_alpha = False
        else:
            lb = np.uint8(0)
            is_alpha = False

        if is_alpha:
            if not in_word:
                in_word = True
                w_start = i
                h = fnv_init
            h = (h ^ np.uint64(lb)) * fnv_prime
        elif in_word:
            in_word = False
            wlen = i - w_start
            total_tokens += 1

            mask_u = np.uint64(ht_cap - 1)
            mask_i = np.int64(ht_cap - 1)
            slot = np.int64(h & mask_u)
            found = -1
            while True:
                eid = ht_entry[slot]
                if eid == -1:
                    break
                if word_hash[eid] == h and word_len[eid] == wlen:
                    off = word_off[eid]
                    eq = True
                    for k in range(wlen):
                        cb = raw[w_start + k]
                        if 65 <= cb <= 90:
                            cb = cb + np.uint8(32)
                        if word_buf[off + k] != cb:
                            eq = False
                            break
                    if eq:
                        found = eid
                        break
                slot = (slot + 1) & mask_i

            if found != -1:
                word_cnt[found] += 1
            else:
                if distinct >= entry_cap:
                    new_ec = entry_cap * 2
                    nh = np.empty(new_ec, dtype=np.uint64)
                    no = np.empty(new_ec, dtype=np.int32)
                    nl = np.empty(new_ec, dtype=np.int32)
                    nc = np.empty(new_ec, dtype=np.int32)
                    nh[:entry_cap] = word_hash
                    no[:entry_cap] = word_off
                    nl[:entry_cap] = word_len
                    nc[:entry_cap] = word_cnt
                    word_hash, word_off, word_len, word_cnt = nh, no, nl, nc
                    entry_cap = new_ec
                if buf_used + wlen > buf_cap:
                    new_bc = max(buf_cap * 2, buf_used + wlen)
                    nbuf = np.empty(new_bc, dtype=np.uint8)
                    nbuf[:buf_used] = word_buf[:buf_used]
                    word_buf = nbuf
                    buf_cap = new_bc

                eid = distinct
                word_hash[eid] = h
                word_off[eid] = buf_used
                word_len[eid] = wlen
                word_cnt[eid] = 1
                for k in range(wlen):
                    cb = raw[w_start + k]
                    if 65 <= cb <= 90:
                        cb = cb + np.uint8(32)
                    word_buf[buf_used + k] = cb
                buf_used += wlen
                distinct += 1
                ht_entry[slot] = eid

                if distinct * 2 >= ht_cap:
                    ht_entry = _grow_table(ht_entry, word_hash, distinct)
                    ht_cap = ht_entry.shape[0]

    return distinct, total_tokens, word_buf[:buf_used], word_off[:distinct], word_len[:distinct], word_cnt[:distinct]


def count_word_frequencies(text: str) -> tuple[int, int, list[tuple[str, int]]]:
    raw = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    distinct, total_tokens, word_buf, word_off, word_len, word_cnt = count_words_jit(raw)
    buf_bytes = word_buf.tobytes()
    items = [
        (buf_bytes[int(word_off[i]) : int(word_off[i] + word_len[i])].decode("ascii"), int(word_cnt[i]))
        for i in range(distinct)
    ]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return distinct, total_tokens, items[:10]


def fnv1a_top10(top10: list[tuple[str, int]]) -> int:
    h = 0xCBF29CE484222325
    for word, cnt in top10:
        entry = f"{word}:{cnt};".encode("ascii")
        for b in entry:
            h = ((h ^ b) * 0x100000001B3) & MASK64
    return h


def main() -> None:
    # Chauffe JIT hors chrono
    _ = count_word_frequencies("Hello, World! hello.")

    vocab = build_vocab(VOCAB_SIZE)
    corpus = build_corpus(NUM_WORDS, vocab)

    t0 = time.perf_counter_ns()
    distinct, total_tokens, top10 = count_word_frequencies(corpus)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    h = fnv1a_top10(top10)
    print(f"RESULT|exercise=ex05_wordfreq|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={distinct}:{total_tokens}:{h:016x}")


if __name__ == "__main__":
    main()
