#!/usr/bin/env python3
"""EX27 (Angle mort #7) : Gestion d'Erreurs (Result / Exceptions), panic=abort & Parseur Binaire Adversarial."""

import time

MASK64 = (1 << 64) - 1
N_PACKETS = 150_000

ERR_TRUNCATED = 0
ERR_VARINT = 1
ERR_TAG = 2
ERR_UTF8 = 3
ERR_RANGE = 4
ERR_CRC = 5


class ParseError(Exception):
    __slots__ = ("code",)

    def __init__(self, code: int) -> None:
        self.code = code


def build_crc32_table() -> list[int]:
    tbl = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8):
            if c & 1:
                c = 0xEDB88320 ^ (c >> 1)
            else:
                c >>= 1
        tbl[i] = c
    return tbl


CRC_TABLE = build_crc32_table()


def crc32_bytes(data: bytes | bytearray, end: int) -> int:
    c = 0xFFFFFFFF
    tbl = CRC_TABLE
    for i in range(end):
        c = tbl[(c ^ data[i]) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def encode_varint(out: bytearray, val: int) -> None:
    while True:
        b = val & 0x7F
        val >>= 7
        if val != 0:
            out.append(b | 0x80)
        else:
            out.append(b)
            break


def build_corpus() -> list[bytes]:
    packets: list[bytes] = []
    valid_payloads = [
        b"sensor_alpha_01",
        "météo_nord_42€".encode("utf-8"),
        b"frame_ok_payload_99",
        "donnée_vérifiée_7".encode("utf-8"),
    ]
    bad_utf8 = bytes([0x61, 0xFF, 0xFE, 0xC0, 0xAF, 0xED, 0xA0, 0x80])

    for i in range(N_PACKETS):
        buf = bytearray()
        tag = 1 + (i & 3)
        payload = valid_payloads[i & 3]
        value = (i * 17) % 900_000

        if (i & 1) == 0:
            buf.append(tag)
            encode_varint(buf, len(payload))
            buf.extend(payload)
            buf.extend(value.to_bytes(4, "little"))
            crc = crc32_bytes(buf, len(buf))
            buf.extend(crc.to_bytes(4, "little"))
        else:
            mode = (i >> 1) % 6
            if mode == 0:
                # Truncated
                buf.append(tag)
                encode_varint(buf, len(payload))
                buf.extend(payload[:4])
            elif mode == 1:
                # Varint overflow (> 10 octets)
                buf.append(tag)
                buf.extend(b"\x81" * 11)
                buf.append(0x01)
            elif mode == 2:
                # Invalid tag
                buf.append(0x77)
                encode_varint(buf, len(payload))
                buf.extend(payload)
                buf.extend(value.to_bytes(4, "little"))
                crc = crc32_bytes(buf, len(buf))
                buf.extend(crc.to_bytes(4, "little"))
            elif mode == 3:
                # Invalid UTF-8 avec CRC valide
                buf.append(tag)
                encode_varint(buf, len(bad_utf8))
                buf.extend(bad_utf8)
                buf.extend(value.to_bytes(4, "little"))
                crc = crc32_bytes(buf, len(buf))
                buf.extend(crc.to_bytes(4, "little"))
            elif mode == 4:
                # Range violation (value > 1_000_000) avec CRC valide
                buf.append(tag)
                encode_varint(buf, len(payload))
                buf.extend(payload)
                buf.extend((2_000_000 + (i & 255)).to_bytes(4, "little"))
                crc = crc32_bytes(buf, len(buf))
                buf.extend(crc.to_bytes(4, "little"))
            else:
                # Bad CRC
                buf.append(tag)
                encode_varint(buf, len(payload))
                buf.extend(payload)
                buf.extend(value.to_bytes(4, "little"))
                crc = crc32_bytes(buf, len(buf)) ^ 1
                buf.extend(crc.to_bytes(4, "little"))
        packets.append(bytes(buf))
    return packets


def read_varint(data: bytes, offset: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(data)
    pos = offset
    while True:
        if pos >= n:
            raise ParseError(ERR_TRUNCATED)
        if shift >= 64:
            raise ParseError(ERR_VARINT)
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def read_utf8_hash(data: bytes, start: int, end: int) -> int:
    chunk = data[start:end]
    try:
        chunk.decode("utf-8")
    except UnicodeDecodeError:
        raise ParseError(ERR_UTF8)
    h = 0xCBF29CE484222325
    for b in chunk:
        h = ((h ^ b) * 0x100000001B3) & MASK64
    return h


def read_value_and_crc(data: bytes, val_pos: int) -> int:
    crc_pos = val_pos + 4
    value = int.from_bytes(data[val_pos:crc_pos], "little")
    expected_crc = int.from_bytes(data[crc_pos : crc_pos + 4], "little")
    actual_crc = crc32_bytes(data, crc_pos)
    if actual_crc != expected_crc:
        raise ParseError(ERR_CRC)
    if value > 1_000_000:
        raise ParseError(ERR_RANGE)
    return value


def parse_frame(data: bytes) -> tuple[int, int, int]:
    if not data:
        raise ParseError(ERR_TRUNCATED)
    tag = data[0]
    if tag < 1 or tag > 4:
        raise ParseError(ERR_TAG)
    plen, pos = read_varint(data, 1)
    if pos + plen + 8 > len(data):
        raise ParseError(ERR_TRUNCATED)
    phash = read_utf8_hash(data, pos, pos + plen)
    val = read_value_and_crc(data, pos + plen)
    return tag, phash, val


def run_benchmark(corpus: list[bytes]) -> str:
    ok_count = 0
    err_counts = [0] * 6
    ok_hash = 0
    for pkt in corpus:
        try:
            tag, phash, val = parse_frame(pkt)
            ok_count += 1
            ok_hash ^= (phash + (tag << 40) + val) & MASK64
        except ParseError as e:
            err_counts[e.code] += 1

    ec = ":".join(str(x) for x in err_counts)
    return f"{ok_count}:{ec}:{ok_hash:016x}"


def main() -> None:
    corpus = build_corpus()
    t0 = time.perf_counter_ns()
    checksum = run_benchmark(corpus)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex27_am_error_parser|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
