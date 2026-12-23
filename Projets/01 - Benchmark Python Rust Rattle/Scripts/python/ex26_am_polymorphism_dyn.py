#!/usr/bin/env python3
"""EX26 (Angle mort #6) : Polymorphisme Dynamique (dyn Trait) & Génériques (Swift-style vs Monomorphisation)."""

import time

MASK64 = (1 << 64) - 1
N_FILTERS = 2_048
N_STREAMS = 600
GEN_ITERS = 50_000


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def rotl64(x: int, r: int) -> int:
    return (((x << r) | (x >> (64 - r))) & MASK64)


class AffineFilter:
    __slots__ = ("a", "b")

    def __init__(self, a: int, b: int) -> None:
        self.a = a | 1
        self.b = b

    def apply(self, x: int, step: int) -> int:
        return (x * self.a + self.b + step) & MASK64

    def tag(self) -> int:
        return 1


class XorShiftFilter:
    __slots__ = ("s1", "s2")

    def __init__(self, s1: int, s2: int) -> None:
        self.s1 = s1
        self.s2 = s2

    def apply(self, x: int, step: int) -> int:
        y = x ^ (x >> self.s1) ^ step
        return (y ^ ((y << self.s2) & MASK64)) & MASK64

    def tag(self) -> int:
        return 2


class RotateMixFilter:
    __slots__ = ("r", "k")

    def __init__(self, r: int, k: int) -> None:
        self.r = r
        self.k = k

    def apply(self, x: int, step: int) -> int:
        return (rotl64(x, self.r) ^ self.k ^ step) & MASK64

    def tag(self) -> int:
        return 3


class FoldClampFilter:
    __slots__ = ("mask", "bias")

    def __init__(self, mask: int, bias: int) -> None:
        self.mask = mask
        self.bias = bias

    def apply(self, x: int, step: int) -> int:
        hi = x >> 32
        lo = x & 0xFFFFFFFF
        return (((lo ^ hi) & self.mask) + self.bias + step) & MASK64

    def tag(self) -> int:
        return 4


class PolyQuadFilter:
    __slots__ = ("c1", "c2")

    def __init__(self, c1: int, c2: int) -> None:
        self.c1 = c1
        self.c2 = c2

    def apply(self, x: int, step: int) -> int:
        return ((x * x) ^ (x * self.c1) ^ (self.c2 + step)) & MASK64

    def tag(self) -> int:
        return 5


class BitSwapFilter:
    __slots__ = ("m",)

    def __init__(self, m: int) -> None:
        self.m = m

    def apply(self, x: int, step: int) -> int:
        swapped = ((x & 0x00FF00FF00FF00FF) << 8) | ((x >> 8) & 0x00FF00FF00FF00FF)
        return ((swapped ^ self.m) + step) & MASK64

    def tag(self) -> int:
        return 6


class ModScaleFilter:
    __slots__ = ("m", "add")

    def __init__(self, m: int, add: int) -> None:
        self.m = m
        self.add = add

    def apply(self, x: int, step: int) -> int:
        return ((x % self.m) * 0x517CC1B727220A95 + self.add + step) & MASK64

    def tag(self) -> int:
        return 7


class FeistelFilter:
    __slots__ = ("k1", "k2")

    def __init__(self, k1: int, k2: int) -> None:
        self.k1 = k1
        self.k2 = k2

    def apply(self, x: int, step: int) -> int:
        l = x >> 32
        r = x & 0xFFFFFFFF
        f = ((r * self.k1 + self.k2 + step) ^ (r >> 7)) & 0xFFFFFFFF
        nl = r
        nr = (l ^ f) & 0xFFFFFFFF
        return ((nl << 32) | nr) & MASK64

    def tag(self) -> int:
        return 8


class KAdd:
    __slots__ = ("c",)

    def __init__(self, c: int) -> None:
        self.c = c

    def step(self, x: int) -> int:
        return (x + self.c) & MASK64


class KMul:
    __slots__ = ("c",)

    def __init__(self, c: int) -> None:
        self.c = c | 1

    def step(self, x: int) -> int:
        return (x * self.c) & MASK64


class KRot:
    __slots__ = ("r",)

    def __init__(self, r: int) -> None:
        self.r = r

    def step(self, x: int) -> int:
        return rotl64(x, self.r) ^ (x >> 13)


class KXor:
    __slots__ = ("c",)

    def __init__(self, c: int) -> None:
        self.c = c

    def step(self, x: int) -> int:
        return (x ^ self.c ^ (x >> 17)) & MASK64


def run_pipeline(a, b, c, seed: int, n: int) -> int:
    x = seed
    for _ in range(n):
        x = c.step(b.step(a.step(x)))
    return x


def run_benchmark() -> str:
    state = 0x2626262626262626
    filters = []
    for _ in range(N_FILTERS):
        state, u = splitmix64(state)
        state, v = splitmix64(state)
        kind = u & 7
        if kind == 0:
            filters.append(AffineFilter(u, v))
        elif kind == 1:
            filters.append(XorShiftFilter(1 + (u % 19), 1 + (v % 19)))
        elif kind == 2:
            filters.append(RotateMixFilter(1 + (u % 63), v))
        elif kind == 3:
            filters.append(FoldClampFilter(u | 0xFFFF, v))
        elif kind == 4:
            filters.append(PolyQuadFilter(u, v))
        elif kind == 5:
            filters.append(BitSwapFilter(v))
        elif kind == 6:
            filters.append(ModScaleFilter(1000 + (u % 65521), v))
        else:
            filters.append(FeistelFilter(u & 0xFFFFFFFF, v & 0xFFFFFFFF))

    # Phase A : appels polymorphiques dynamiques imprévisibles
    dyn_hash = 0
    for s in range(N_STREAMS):
        acc = ((s * 0x9E3779B97F4A7C15) ^ 0x26262626) & MASK64
        for f in filters:
            acc = f.apply(acc, s)
        dyn_hash ^= acc
    for f in filters:
        dyn_hash = (dyn_hash + f.tag()) & MASK64

    # Phase B : 12 combinaisons génériques de pipelines à 3 étages
    ka = KAdd(0x9E3779B97F4A7C15)
    km = KMul(0xBF58476D1CE4E5B9)
    kr = KRot(23)
    kx = KXor(0x94D049BB133111EB)

    gen_hash = 0
    gen_hash ^= run_pipeline(ka, km, kr, 1, GEN_ITERS)
    gen_hash ^= run_pipeline(km, kr, kx, 2, GEN_ITERS)
    gen_hash ^= run_pipeline(kr, kx, ka, 3, GEN_ITERS)
    gen_hash ^= run_pipeline(kx, ka, km, 4, GEN_ITERS)
    gen_hash ^= run_pipeline(ka, kr, km, 5, GEN_ITERS)
    gen_hash ^= run_pipeline(km, kx, kr, 6, GEN_ITERS)
    gen_hash ^= run_pipeline(kr, ka, kx, 7, GEN_ITERS)
    gen_hash ^= run_pipeline(kx, km, ka, 8, GEN_ITERS)
    gen_hash ^= run_pipeline(ka, kx, kr, 9, GEN_ITERS)
    gen_hash ^= run_pipeline(km, ka, kx, 10, GEN_ITERS)
    gen_hash ^= run_pipeline(kr, km, ka, 11, GEN_ITERS)
    gen_hash ^= run_pipeline(kx, kr, km, 12, GEN_ITERS)

    return f"{dyn_hash:016x}:{gen_hash:016x}"


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex26_am_polymorphism_dyn|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
