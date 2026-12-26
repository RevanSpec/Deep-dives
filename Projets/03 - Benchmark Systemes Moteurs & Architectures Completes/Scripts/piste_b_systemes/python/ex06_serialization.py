#!/usr/bin/env python3
"""
LAB-03 Piste B — EX06 : Serialisation & Zero-Copie Haute Frequence (JSON, orjson, msgspec, Protobuf).
Modes : json_stdlib | orjson | msgspec_json | msgspec_msgpack | protobuf

200 000 messages (180 000 valides + 20 000 trames adversariales = 10 %) :
  - Phase 1 : Encodage des 180 000 structures (12 champs + UTF-8 + tableaux imbriques 1..16 + optionnel)
  - Injection deterministe des 20 000 trames adversariales (5 classes d'attaques)
  - Phase 2 : Decodage + validation stricte + agregation selective (exact bit-a-bit)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from typing import Optional

import msgspec
import orjson

TOTAL_MSGS = 200_000
SYMBOLS = [
    "EUR/USD-é🚀",
    'BTC/EUR-"quote"',
    "NVDA-αβγ",
    "SOL/USD-⚡",
    "CAC40-été",
    "ETH/EUR-\\slash",
    "AAPL-ok",
    "MSFT-🔥",
]
REGIONS = ["eu-west-1", "us-east-1", "ap-tokyo-1", "eu-central-2"]


class MsgStruct(msgspec.Struct):
    id: int
    ts_ns: int
    seq: int
    flags: int
    price: float
    qty: float
    bid: float
    ask: float
    symbol: str
    region: str
    note: Optional[str]
    levels: list[int]


def make_valid_records_dict() -> list[dict]:
    recs = []
    for i in range(TOTAL_MSGS):
        if i % 10 == 9:
            continue
        price = 100.0 + (i % 1000) * 0.125
        qty = 1.0 + (i % 64) * 0.25
        n_lvl = 1 + (i % 16)
        recs.append(
            {
                "id": 1_000_000 + i,
                "ts_ns": 1_700_000_000_000 + i * 1337,
                "seq": ((i * 2654435761) >> 16) & 0xFFFF,
                "flags": i & 15,
                "price": price,
                "qty": qty,
                "bid": price - 0.125,
                "ask": price + 0.125,
                "symbol": SYMBOLS[i & 7],
                "region": REGIONS[i & 3],
                "note": "note-valide" if (i % 3 == 0) else None,
                "levels": [i * 7 + k * 13 for k in range(n_lvl)],
            }
        )
    return recs


def make_valid_records_struct() -> list[MsgStruct]:
    recs = []
    for i in range(TOTAL_MSGS):
        if i % 10 == 9:
            continue
        price = 100.0 + (i % 1000) * 0.125
        qty = 1.0 + (i % 64) * 0.25
        n_lvl = 1 + (i % 16)
        recs.append(
            MsgStruct(
                id=1_000_000 + i,
                ts_ns=1_700_000_000_000 + i * 1337,
                seq=((i * 2654435761) >> 16) & 0xFFFF,
                flags=i & 15,
                price=price,
                qty=qty,
                bid=price - 0.125,
                ask=price + 0.125,
                symbol=SYMBOLS[i & 7],
                region=REGIONS[i & 3],
                note="note-valide" if (i % 3 == 0) else None,
                levels=[i * 7 + k * 13 for k in range(n_lvl)],
            )
        )
    return recs


# --- Protobuf wire format manuel conforme Proto3 (100% compatible prost Rust, sans codegen .proto) ---
def _enc_varint(v: int) -> bytes:
    if v < 0:
        v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _dec_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint overflow")
    raise ValueError("truncated varint")


def _build_pb_message_class():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "ex06_msg.proto"
    fdp.package = "ex06"
    fdp.syntax = "proto3"
    m = fdp.message_type.add()
    m.name = "TelemetryMsg"
    fields = [
        ("id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("ts_ns", 2, descriptor_pb2.FieldDescriptorProto.TYPE_INT64, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("seq", 3, descriptor_pb2.FieldDescriptorProto.TYPE_UINT32, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("flags", 4, descriptor_pb2.FieldDescriptorProto.TYPE_UINT32, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("price", 5, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("qty", 6, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("bid", 7, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("ask", 8, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("symbol", 9, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("region", 10, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("note", 11, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL),
        ("levels", 12, descriptor_pb2.FieldDescriptorProto.TYPE_INT64, descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED),
    ]
    for name, num, ftype, lbl in fields:
        f = m.field.add()
        f.name = name
        f.number = num
        f.type = ftype
        f.label = lbl
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    desc = pool.FindMessageTypeByName("ex06.TelemetryMsg")
    return message_factory.GetMessageClass(desc)


def make_adversarial_frame(cls_id: int, sample_valid: bytes, fmt: str) -> bytes:
    if cls_id == 0:
        # Trame tronquee
        return sample_valid[: max(3, len(sample_valid) // 3)]
    if cls_id == 1:
        # UTF-8 invalide
        if fmt == "protobuf":
            # champ 9 (string) avec octets UTF-8 invalides 0xFF 0xFE
            return b"\x4a\x04\xff\xfe\xff\xfe"
        if fmt == "msgpack":
            return b"\x81\xa6symbol\xa3\xff\xfe\xff"
        return b'{"id":1,"price":100.0,"qty":1.0,"symbol":"\xff\xfe","levels":[1]}'
    if cls_id == 2:
        # NaN / Inf interdit
        if fmt == "protobuf":
            return sample_valid + b"\x29" + struct.pack("<d", float("nan"))
        if fmt == "msgpack":
            return msgspec.msgpack.encode(
                {"id": 1, "ts_ns": 1, "seq": 1, "flags": 1, "price": float("nan"), "qty": 1.0,
                 "bid": 1.0, "ask": 1.0, "symbol": "A", "region": "r", "note": None, "levels": [1]}
            )
        return b'{"id":1,"ts_ns":1,"seq":1,"flags":1,"price":NaN,"qty":1.0,"bid":1.0,"ask":1.0,"symbol":"A","region":"r","note":null,"levels":[1]}'
    if cls_id == 3:
        # Valeur hors bornes (qty negative)
        if fmt == "protobuf":
            return sample_valid + b"\x31" + struct.pack("<d", -5.0)
        if fmt == "msgpack":
            return msgspec.msgpack.encode(
                {"id": 1, "ts_ns": 1, "seq": 1, "flags": 1, "price": 100.0, "qty": -5.0,
                 "bid": 1.0, "ask": 1.0, "symbol": "A", "region": "r", "note": None, "levels": [1]}
            )
        return b'{"id":1,"ts_ns":1,"seq":1,"flags":1,"price":100.0,"qty":-5.0,"bid":1.0,"ask":1.0,"symbol":"A","region":"r","note":null,"levels":[1]}'
    # cls_id == 4 : syntaxe / wire type corrompu
    if fmt == "protobuf":
        return b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"
    if fmt == "msgpack":
        return b"\xc1\xc1\xde\xff\xff"
    return b'{"id":1,"levels":[[[[[[broken'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["json_stdlib", "orjson", "msgspec_json", "msgspec_msgpack", "protobuf"],
        default="orjson",
    )
    args = ap.parse_args()

    valid_cnt = 0
    rejected_cnt = 0
    agg_price8 = 0
    agg_id_xor = 0
    levels_total = 0

    if args.mode == "json_stdlib":
        recs = make_valid_records_dict()
        t0 = time.perf_counter()
        encoded = [json.dumps(r, ensure_ascii=False).encode("utf-8") for r in recs]
        encode_s = time.perf_counter() - t0
        enc_bytes = sum(len(b) for b in encoded)

        # Interleave 10% adversarial
        frames: list[bytes] = []
        vi = 0
        for i in range(TOTAL_MSGS):
            if i % 10 == 9:
                frames.append(make_adversarial_frame((i // 10) % 5, encoded[0], "json"))
            else:
                frames.append(encoded[vi])
                vi += 1
        dec_bytes = sum(len(b) for b in frames)

        t1 = time.perf_counter()
        for raw in frames:
            try:
                obj = json.loads(raw.decode("utf-8"))
                price = obj["price"]
                qty = obj["qty"]
                lvls = obj["levels"]
                if not (isinstance(price, (int, float)) and isinstance(qty, (int, float))
                        and math.isfinite(price) and math.isfinite(qty) and price > 0.0 and qty > 0.0
                        and 1 <= len(lvls) <= 16):
                    rejected_cnt += 1
                    continue
                valid_cnt += 1
                agg_id_xor ^= int(obj["id"])
                levels_total += len(lvls)
                if obj["flags"] & 1:
                    agg_price8 += int(round(price * 8.0))
            except Exception:
                rejected_cnt += 1
        decode_s = time.perf_counter() - t1

    elif args.mode == "orjson":
        recs = make_valid_records_dict()
        t0 = time.perf_counter()
        encoded = [orjson.dumps(r) for r in recs]
        encode_s = time.perf_counter() - t0
        enc_bytes = sum(len(b) for b in encoded)

        frames = []
        vi = 0
        for i in range(TOTAL_MSGS):
            if i % 10 == 9:
                frames.append(make_adversarial_frame((i // 10) % 5, encoded[0], "json"))
            else:
                frames.append(encoded[vi])
                vi += 1
        dec_bytes = sum(len(b) for b in frames)

        t1 = time.perf_counter()
        loads = orjson.loads
        isfinite = math.isfinite
        for raw in frames:
            try:
                obj = loads(raw)
                price = obj["price"]
                qty = obj["qty"]
                lvls = obj["levels"]
                if not (isfinite(price) and isfinite(qty) and price > 0.0 and qty > 0.0 and 1 <= len(lvls) <= 16):
                    rejected_cnt += 1
                    continue
                valid_cnt += 1
                agg_id_xor ^= obj["id"]
                levels_total += len(lvls)
                if obj["flags"] & 1:
                    agg_price8 += int(round(price * 8.0))
            except Exception:
                rejected_cnt += 1
        decode_s = time.perf_counter() - t1

    elif args.mode in ("msgspec_json", "msgspec_msgpack"):
        recs_s = make_valid_records_struct()
        is_mp = args.mode == "msgspec_msgpack"
        enc = msgspec.msgpack.Encoder() if is_mp else msgspec.json.Encoder()
        dec = msgspec.msgpack.Decoder(MsgStruct) if is_mp else msgspec.json.Decoder(MsgStruct)
        fmt = "msgpack" if is_mp else "json"

        t0 = time.perf_counter()
        encode_fn = enc.encode
        encoded = [encode_fn(r) for r in recs_s]
        encode_s = time.perf_counter() - t0
        enc_bytes = sum(len(b) for b in encoded)

        frames = []
        vi = 0
        for i in range(TOTAL_MSGS):
            if i % 10 == 9:
                frames.append(make_adversarial_frame((i // 10) % 5, encoded[0], fmt))
            else:
                frames.append(encoded[vi])
                vi += 1
        dec_bytes = sum(len(b) for b in frames)

        t1 = time.perf_counter()
        decode_fn = dec.decode
        isfinite = math.isfinite
        for raw in frames:
            try:
                obj = decode_fn(raw)
                price = obj.price
                qty = obj.qty
                n_lvls = len(obj.levels)
                if not (isfinite(price) and isfinite(qty) and price > 0.0 and qty > 0.0 and 1 <= n_lvls <= 16):
                    rejected_cnt += 1
                    continue
                valid_cnt += 1
                agg_id_xor ^= obj.id
                levels_total += n_lvls
                if obj.flags & 1:
                    agg_price8 += int(round(price * 8.0))
            except Exception:
                rejected_cnt += 1
        decode_s = time.perf_counter() - t1

    else:  # protobuf
        PbMsg = _build_pb_message_class()
        recs_d = make_valid_records_dict()
        pb_objs = []
        for r in recs_d:
            pb_objs.append(
                PbMsg(
                    id=r["id"], ts_ns=r["ts_ns"], seq=r["seq"], flags=r["flags"],
                    price=r["price"], qty=r["qty"], bid=r["bid"], ask=r["ask"],
                    symbol=r["symbol"], region=r["region"], note=r["note"] or "",
                    levels=r["levels"],
                )
            )
        t0 = time.perf_counter()
        encoded = [m.SerializeToString() for m in pb_objs]
        encode_s = time.perf_counter() - t0
        enc_bytes = sum(len(b) for b in encoded)

        frames = []
        vi = 0
        for i in range(TOTAL_MSGS):
            if i % 10 == 9:
                frames.append(make_adversarial_frame((i // 10) % 5, encoded[0], "protobuf"))
            else:
                frames.append(encoded[vi])
                vi += 1
        dec_bytes = sum(len(b) for b in frames)

        t1 = time.perf_counter()
        isfinite = math.isfinite
        for raw in frames:
            try:
                m = PbMsg()
                m.ParseFromString(raw)
                n_lvls = len(m.levels)
                if not (m.id > 0 and isfinite(m.price) and isfinite(m.qty)
                        and m.price > 0.0 and m.qty > 0.0 and 1 <= n_lvls <= 16 and len(m.symbol) > 0):
                    rejected_cnt += 1
                    continue
                valid_cnt += 1
                agg_id_xor ^= m.id
                levels_total += n_lvls
                if m.flags & 1:
                    agg_price8 += int(round(m.price * 8.0))
            except Exception:
                rejected_cnt += 1
        decode_s = time.perf_counter() - t1

    total_ms = (encode_s + decode_s) * 1000.0
    enc_mbs = enc_bytes / (encode_s * 1024.0 * 1024.0)
    dec_mbs = dec_bytes / (decode_s * 1024.0 * 1024.0)
    msgs_s = TOTAL_MSGS / decode_s
    lang = f"python_{args.mode}"

    print(
        f"EXTRA|encode_ms={encode_s * 1000.0:.3f}|decode_ms={decode_s * 1000.0:.3f}"
        f"|enc_mbs={enc_mbs:.2f}|dec_mbs={dec_mbs:.2f}|msgs_s={msgs_s:.1f}"
        f"|valid={valid_cnt}|rejected={rejected_cnt}|payload_mb={dec_bytes / (1024.0 * 1024.0):.2f}"
    )
    print(
        f"RESULT|exercise=ex06_serialization|lang={lang}|kernel_ms={decode_s * 1000.0:.6f}"
        f"|e2e_ms={total_ms:.6f}|vram_mb=0.00|metric_name=Mo/s|metric_val={dec_mbs:.2f}"
        f"|checksum=exact:{valid_cnt}:{rejected_cnt}:{agg_price8}:{agg_id_xor:016x}:{levels_total}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
