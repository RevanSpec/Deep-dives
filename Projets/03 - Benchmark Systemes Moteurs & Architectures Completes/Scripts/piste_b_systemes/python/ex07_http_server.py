#!/usr/bin/env python3
"""
LAB-03 Piste B — EX07 : Serveur HTTP/1.1 Keep-Alive haute concurrence (Python asyncio / uvloop / granian ASGI).
Modes : asyncio | uvloop | granian
"""

from __future__ import annotations

import argparse
import asyncio
import os
import resource
import socket
import sys

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(data: bytes | bytearray | memoryview) -> int:
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def parse_id(query_or_hdr: bytes) -> int:
    pos = query_or_hdr.find(b"id=")
    if pos == -1:
        return 0
    p = pos + 3
    n = len(query_or_hdr)
    val = 0
    while p < n and 48 <= query_or_hdr[p] <= 57:
        val = val * 10 + (query_or_hdr[p] - 48)
        p += 1
    return val


def parse_content_len(hdr: bytes) -> int:
    low = hdr.lower()
    pos = low.find(b"content-length:")
    if pos == -1:
        return 0
    p = pos + 15
    n = len(low)
    while p < n and low[p] in (32, 9):
        p += 1
    val = 0
    while p < n and 48 <= low[p] <= 57:
        val = val * 10 + (low[p] - 48)
        p += 1
    return val


class HttpKeepAliveProtocol(asyncio.Protocol):
    __slots__ = ("transport", "buf")

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        self.buf = bytearray()

    def data_received(self, data: bytes) -> None:
        buf = self.buf
        buf.extend(data)
        while True:
            hend = buf.find(b"\r\n\r\n")
            if hend == -1:
                return
            hend += 4
            hdr = bytes(buf[:hend])
            is_post = hdr.startswith(b"POST ")
            clen = parse_content_len(hdr) if is_post else 0
            total = hend + clen
            if len(buf) < total:
                return
            req_id = parse_id(hdr)
            if is_post:
                h = fnv1a_64(memoryview(buf)[hend:total])
                payload = f"CHK:{req_id}:{h:016x}\n".encode("ascii")
            else:
                payload = f"OK:{req_id}\n".encode("ascii")
            resp = (
                f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nConnection: keep-alive\r\n\r\n"
            ).encode("ascii") + payload
            self.transport.write(resp)
            if total == len(buf):
                buf.clear()
                return
            del buf[:total]


# Application ASGI standard pour Granian (pont Rust HTTP/1.1 <-> Python handler)
async def asgi_app(scope, receive, send):
    if scope["type"] != "http":
        return
    qs = scope.get("query_string", b"")
    req_id = parse_id(qs)
    method = scope.get("method", "GET")
    if method == "POST":
        chunks = []
        while True:
            msg = await receive()
            body_part = msg.get("body", b"")
            if body_part:
                chunks.append(body_part)
            if not msg.get("more_body", False):
                break
        body = b"".join(chunks) if len(chunks) != 1 else chunks[0]
        h = fnv1a_64(body)
        payload = f"CHK:{req_id}:{h:016x}\n".encode("ascii")
    else:
        payload = f"OK:{req_id}\n".encode("ascii")

    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-length", str(len(payload)).encode("ascii")),
                (b"connection", b"keep-alive"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


def raise_nofile():
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    except Exception:
        pass


async def serve_async(port: int, mode: str):
    loop = asyncio.get_running_loop()
    server = await loop.create_server(
        HttpKeepAliveProtocol,
        host="127.0.0.1",
        port=port,
        backlog=4096,
        reuse_address=True,
    )
    print(f"READY|mode=python_{mode}|port={port}|pid={os.getpid()}", flush=True)
    async with server:
        await server.serve_forever()


def main() -> int:
    raise_nofile()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["asyncio", "uvloop", "granian"], default="asyncio")
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()

    if args.mode == "asyncio":
        asyncio.run(serve_async(args.port, "asyncio"))
    elif args.mode == "uvloop":
        import uvloop
        uvloop.run(serve_async(args.port, "uvloop"))
    else:
        # Granian (serveur Rust Hyper/Tokio + runtime Python ASGI)
        from granian import Granian
        from granian.constants import HTTPModes, Interfaces, Loops

        print(f"READY|mode=python_granian|port={args.port}|pid={os.getpid()}", flush=True)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        Granian(
            "ex07_http_server:asgi_app",
            address="127.0.0.1",
            port=args.port,
            interface=Interfaces.ASGI,
            http=HTTPModes.http1,
            websockets=False,
            workers=1,
            runtime_threads=2,
            blocking_threads=1,
            backlog=4096,
            backpressure=16384,
            loop=Loops.uvloop,
            log_enabled=False,
        ).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
