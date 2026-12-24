#!/usr/bin/env python3
"""EX27 (Angle mort #7) : Gestion d'Erreurs & Parseur Binaire Adversarial - Python+ (Numba @njit codes retour sans exceptions)."""

import time

import numba as nb
import numpy as np

N_PACKETS = 150_000

ERR_TRUNCATED = 0
ERR_VARINT = 1
ERR_TAG = 2
ERR_UTF8 = 3
ERR_RANGE = 4
ERR_CRC = 5


@nb.njit(cache=True)
def build_crc32_table() -> np.ndarray:
    tbl = np.empty(256, dtype=np.uint32)
    poly = np.uint32(0xEDB88320)
    u1 = np.uint32(1)
    for i in range(256):
        c = np.uint32(i)
        for _ in range(8):
            if (c & u1) != np.uint32(0):
                c = poly ^ (c >> u1)
            else:
                c = c >> u1
        tbl[i] = c
    return tbl


@nb.njit(inline="always")
def crc32_slice(tbl: np.ndarray, data: np.ndarray, start: int, end: int) -> np.uint32:
    c = np.uint32(0xFFFFFFFF)
    mask = np.uint32(0xFF)
    s8 = np.uint32(8)
    for i in range(start, end):
        c = tbl[(c ^ np.uint32(data[i])) & mask] ^ (c >> s8)
    return c ^ np.uint32(0xFFFFFFFF)


@nb.njit(inline="always")
def _encode_varint(buf: np.ndarray, pos: int, val: int) -> int:
    while True:
        b = val & 0x7F
        val >>= 7
        if val != 0:
            buf[pos] = np.uint8(b | 0x80)
            pos += 1
        else:
            buf[pos] = np.uint8(b)
            pos += 1
            break
    return pos


@nb.njit(inline="always")
def _put_u32_le(buf: np.ndarray, pos: int, v: np.uint32) -> int:
    mask = np.uint32(0xFF)
    buf[pos] = np.uint8(v & mask)
    buf[pos + 1] = np.uint8((v >> np.uint32(8)) & mask)
    buf[pos + 2] = np.uint8((v >> np.uint32(16)) & mask)
    buf[pos + 3] = np.uint8((v >> np.uint32(24)) & mask)
    return pos + 4


@nb.njit(cache=True)
def _build_corpus_jit(
    crc_tbl: np.ndarray,
    p_flat: np.ndarray,
    p_offs: np.ndarray,
    bad_utf8: np.ndarray,
    n_packets: int,
) -> tuple[np.ndarray, np.ndarray]:
    data = np.empty(n_packets * 40, dtype=np.uint8)
    offsets = np.empty(n_packets + 1, dtype=np.int32)
    pos = 0

    for i in range(n_packets):
        offsets[i] = pos
        pkt_start = pos
        tag = np.uint8(1 + (i & 3))
        p_idx = i & 3
        p_s = p_offs[p_idx]
        p_e = p_offs[p_idx + 1]
        plen = p_e - p_s
        value = np.uint32((i * 17) % 900_000)

        if (i & 1) == 0:
            data[pos] = tag
            pos += 1
            pos = _encode_varint(data, pos, plen)
            for k in range(plen):
                data[pos + k] = p_flat[p_s + k]
            pos += plen
            pos = _put_u32_le(data, pos, value)
            crc = crc32_slice(crc_tbl, data, pkt_start, pos)
            pos = _put_u32_le(data, pos, crc)
        else:
            mode = (i >> 1) % 6
            if mode == 0:
                data[pos] = tag
                pos += 1
                pos = _encode_varint(data, pos, plen)
                for k in range(4):
                    data[pos + k] = p_flat[p_s + k]
                pos += 4
            elif mode == 1:
                data[pos] = tag
                pos += 1
                for _ in range(11):
                    data[pos] = np.uint8(0x81)
                    pos += 1
                data[pos] = np.uint8(0x01)
                pos += 1
            elif mode == 2:
                data[pos] = np.uint8(0x77)
                pos += 1
                pos = _encode_varint(data, pos, plen)
                for k in range(plen):
                    data[pos + k] = p_flat[p_s + k]
                pos += plen
                pos = _put_u32_le(data, pos, value)
                crc = crc32_slice(crc_tbl, data, pkt_start, pos)
                pos = _put_u32_le(data, pos, crc)
            elif mode == 3:
                data[pos] = tag
                pos += 1
                blen = bad_utf8.shape[0]
                pos = _encode_varint(data, pos, blen)
                for k in range(blen):
                    data[pos + k] = bad_utf8[k]
                pos += blen
                pos = _put_u32_le(data, pos, value)
                crc = crc32_slice(crc_tbl, data, pkt_start, pos)
                pos = _put_u32_le(data, pos, crc)
            elif mode == 4:
                data[pos] = tag
                pos += 1
                pos = _encode_varint(data, pos, plen)
                for k in range(plen):
                    data[pos + k] = p_flat[p_s + k]
                pos += plen
                pos = _put_u32_le(data, pos, np.uint32(2_000_000 + (i & 255)))
                crc = crc32_slice(crc_tbl, data, pkt_start, pos)
                pos = _put_u32_le(data, pos, crc)
            else:
                data[pos] = tag
                pos += 1
                pos = _encode_varint(data, pos, plen)
                for k in range(plen):
                    data[pos + k] = p_flat[p_s + k]
                pos += plen
                pos = _put_u32_le(data, pos, value)
                crc = crc32_slice(crc_tbl, data, pkt_start, pos) ^ np.uint32(1)
                pos = _put_u32_le(data, pos, crc)

    offsets[n_packets] = pos
    return data[:pos], offsets


def build_corpus(crc_tbl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_payloads = [
        b"sensor_alpha_01",
        "météo_nord_42€".encode("utf-8"),
        b"frame_ok_payload_99",
        "donnée_vérifiée_7".encode("utf-8"),
    ]
    bad_utf8 = bytes([0x61, 0xFF, 0xFE, 0xC0, 0xAF, 0xED, 0xA0, 0x80])

    p_flat = np.frombuffer(b"".join(valid_payloads), dtype=np.uint8).copy()
    p_offs = np.array(
        [
            0,
            len(valid_payloads[0]),
            len(valid_payloads[0]) + len(valid_payloads[1]),
            len(valid_payloads[0]) + len(valid_payloads[1]) + len(valid_payloads[2]),
            len(p_flat),
        ],
        dtype=np.int32,
    )
    bad_arr = np.frombuffer(bad_utf8, dtype=np.uint8).copy()
    return _build_corpus_jit(crc_tbl, p_flat, p_offs, bad_arr, N_PACKETS)


@nb.njit(cache=True)
def run_benchmark(crc_tbl: np.ndarray, data: np.ndarray, offsets: np.ndarray):
    n_pkts = offsets.shape[0] - 1
    ok_count = 0
    err_counts = np.zeros(6, dtype=np.int64)
    ok_hash = np.uint64(0)

    s40 = np.uint64(40)
    u64_64 = np.uint64(64)
    u7 = np.uint64(7)
    fnv_init = np.uint64(0xCBF29CE484222325)
    fnv_prime = np.uint64(0x100000001B3)
    c_init = np.uint32(0xFFFFFFFF)
    c_mask = np.uint32(0xFF)
    c_s8 = np.uint32(8)
    s8 = np.uint32(8)
    s16 = np.uint32(16)
    s24 = np.uint32(24)
    max_val = np.uint32(1_000_000)

    for idx in range(n_pkts):
        p0 = int(offsets[idx])
        pend = int(offsets[idx + 1])
        if p0 >= pend:
            err_counts[ERR_TRUNCATED] += 1
            continue
        tag = data[p0]
        if tag < 1 or tag > 4:
            err_counts[ERR_TAG] += 1
            continue

        # 1. Decodage Varint LEB128
        val_v = np.uint64(0)
        shift = np.uint64(0)
        pos = p0 + 1
        verr = -1
        while True:
            if pos >= pend:
                verr = ERR_TRUNCATED
                break
            if shift >= u64_64:
                verr = ERR_VARINT
                break
            b = data[pos]
            pos += 1
            val_v |= np.uint64(b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift = shift + u7
        if verr != -1:
            err_counts[verr] += 1
            continue

        plen = int(val_v)
        if pos + plen + 8 > pend:
            err_counts[ERR_TRUNCATED] += 1
            continue

        # 2. Validation stricte UTF-8 (RFC 3629) + hash FNV-1a en une passe
        i = pos
        uend = pos + plen
        utf_ok = True
        h = fnv_init
        while i < uend:
            b0 = data[i]
            if b0 < 0x80:
                h = (h ^ np.uint64(b0)) * fnv_prime
                i += 1
            elif 0xC2 <= b0 <= 0xDF:
                if i + 1 >= uend or (data[i + 1] & 0xC0) != 0x80:
                    utf_ok = False
                    break
                h = (h ^ np.uint64(b0)) * fnv_prime
                h = (h ^ np.uint64(data[i + 1])) * fnv_prime
                i += 2
            elif b0 == 0xE0:
                if i + 2 >= uend or not (0xA0 <= data[i + 1] <= 0xBF) or (data[i + 2] & 0xC0) != 0x80:
                    utf_ok = False
                    break
                h = (h ^ np.uint64(b0)) * fnv_prime
                h = (h ^ np.uint64(data[i + 1])) * fnv_prime
                h = (h ^ np.uint64(data[i + 2])) * fnv_prime
                i += 3
            elif (0xE1 <= b0 <= 0xEC) or (0xEE <= b0 <= 0xEF):
                if i + 2 >= uend or (data[i + 1] & 0xC0) != 0x80 or (data[i + 2] & 0xC0) != 0x80:
                    utf_ok = False
                    break
                h = (h ^ np.uint64(b0)) * fnv_prime
                h = (h ^ np.uint64(data[i + 1])) * fnv_prime
                h = (h ^ np.uint64(data[i + 2])) * fnv_prime
                i += 3
            elif b0 == 0xED:
                if i + 2 >= uend or not (0x80 <= data[i + 1] <= 0x9F) or (data[i + 2] & 0xC0) != 0x80:
                    utf_ok = False
                    break
                h = (h ^ np.uint64(b0)) * fnv_prime
                h = (h ^ np.uint64(data[i + 1])) * fnv_prime
                h = (h ^ np.uint64(data[i + 2])) * fnv_prime
                i += 3
            elif b0 == 0xF0:
                if (
                    i + 3 >= uend
                    or not (0x90 <= data[i + 1] <= 0xBF)
                    or (data[i + 2] & 0xC0) != 0x80
                    or (data[i + 3] & 0xC0) != 0x80
                ):
                    utf_ok = False
                    break
                for k in range(4):
                    h = (h ^ np.uint64(data[i + k])) * fnv_prime
                i += 4
            elif 0xF1 <= b0 <= 0xF3:
                if (
                    i + 3 >= uend
                    or (data[i + 1] & 0xC0) != 0x80
                    or (data[i + 2] & 0xC0) != 0x80
                    or (data[i + 3] & 0xC0) != 0x80
                ):
                    utf_ok = False
                    break
                for k in range(4):
                    h = (h ^ np.uint64(data[i + k])) * fnv_prime
                i += 4
            elif b0 == 0xF4:
                if (
                    i + 3 >= uend
                    or not (0x80 <= data[i + 1] <= 0x8F)
                    or (data[i + 2] & 0xC0) != 0x80
                    or (data[i + 3] & 0xC0) != 0x80
                ):
                    utf_ok = False
                    break
                for k in range(4):
                    h = (h ^ np.uint64(data[i + k])) * fnv_prime
                i += 4
            else:
                utf_ok = False
                break
        if not utf_ok:
            err_counts[ERR_UTF8] += 1
            continue

        # 3. Lecture valeur u32 LE + verification CRC32 + borne metier
        val_pos = uend
        crc_pos = val_pos + 4
        value = (
            np.uint32(data[val_pos])
            | (np.uint32(data[val_pos + 1]) << s8)
            | (np.uint32(data[val_pos + 2]) << s16)
            | (np.uint32(data[val_pos + 3]) << s24)
        )
        expected_crc = (
            np.uint32(data[crc_pos])
            | (np.uint32(data[crc_pos + 1]) << s8)
            | (np.uint32(data[crc_pos + 2]) << s16)
            | (np.uint32(data[crc_pos + 3]) << s24)
        )
        c = c_init
        for k in range(p0, crc_pos):
            c = crc_tbl[(c ^ np.uint32(data[k])) & c_mask] ^ (c >> c_s8)
        if (c ^ c_init) != expected_crc:
            err_counts[ERR_CRC] += 1
            continue
        if value > max_val:
            err_counts[ERR_RANGE] += 1
            continue

        ok_count += 1
        ok_hash ^= h + (np.uint64(tag) << s40) + np.uint64(value)

    return ok_count, err_counts, ok_hash


def main() -> None:
    crc_tbl = build_crc32_table()
    data, offsets = build_corpus(crc_tbl)

    # Chauffe JIT hors chrono
    _ = run_benchmark(crc_tbl, data, offsets[:17])

    t0 = time.perf_counter_ns()
    ok_count, err_counts, ok_hash = run_benchmark(crc_tbl, data, offsets)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    ec = ":".join(str(int(x)) for x in err_counts)
    checksum = f"{ok_count}:{ec}:{int(ok_hash):016x}"
    print(f"RESULT|exercise=ex27_am_error_parser|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
