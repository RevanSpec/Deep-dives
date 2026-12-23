use std::hint::black_box;
use std::time::Instant;

const N_FILTERS: usize = 2_048;
const N_STREAMS: usize = 600;
const GEN_ITERS: usize = 50_000;

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

trait Filter {
    fn apply(&self, x: u64, step: u64) -> u64;
    fn tag(&self) -> u64;
}

struct AffineFilter {
    a: u64,
    b: u64,
}
impl Filter for AffineFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        x.wrapping_mul(self.a).wrapping_add(self.b).wrapping_add(step)
    }
    fn tag(&self) -> u64 {
        1
    }
}

struct XorShiftFilter {
    s1: u32,
    s2: u32,
}
impl Filter for XorShiftFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        let y = x ^ (x >> self.s1) ^ step;
        y ^ (y << self.s2)
    }
    fn tag(&self) -> u64 {
        2
    }
}

struct RotateMixFilter {
    r: u32,
    k: u64,
}
impl Filter for RotateMixFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        x.rotate_left(self.r) ^ self.k ^ step
    }
    fn tag(&self) -> u64 {
        3
    }
}

struct FoldClampFilter {
    mask: u64,
    bias: u64,
}
impl Filter for FoldClampFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        let hi = x >> 32;
        let lo = x & 0xFFFFFFFF;
        ((lo ^ hi) & self.mask)
            .wrapping_add(self.bias)
            .wrapping_add(step)
    }
    fn tag(&self) -> u64 {
        4
    }
}

struct PolyQuadFilter {
    c1: u64,
    c2: u64,
}
impl Filter for PolyQuadFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        x.wrapping_mul(x) ^ x.wrapping_mul(self.c1) ^ self.c2.wrapping_add(step)
    }
    fn tag(&self) -> u64 {
        5
    }
}

struct BitSwapFilter {
    m: u64,
}
impl Filter for BitSwapFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        let swapped = ((x & 0x00FF00FF00FF00FF) << 8) | ((x >> 8) & 0x00FF00FF00FF00FF);
        (swapped ^ self.m).wrapping_add(step)
    }
    fn tag(&self) -> u64 {
        6
    }
}

struct ModScaleFilter {
    m: u64,
    add: u64,
}
impl Filter for ModScaleFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        (x % self.m)
            .wrapping_mul(0x517CC1B727220A95)
            .wrapping_add(self.add)
            .wrapping_add(step)
    }
    fn tag(&self) -> u64 {
        7
    }
}

struct FeistelFilter {
    k1: u64,
    k2: u64,
}
impl Filter for FeistelFilter {
    fn apply(&self, x: u64, step: u64) -> u64 {
        let l = x >> 32;
        let r = x & 0xFFFFFFFF;
        let f = (r.wrapping_mul(self.k1).wrapping_add(self.k2).wrapping_add(step) ^ (r >> 7))
            & 0xFFFFFFFF;
        let nl = r;
        let nr = (l ^ f) & 0xFFFFFFFF;
        (nl << 32) | nr
    }
    fn tag(&self) -> u64 {
        8
    }
}

trait Kernel {
    fn step(&self, x: u64) -> u64;
}

struct KAdd(u64);
impl Kernel for KAdd {
    fn step(&self, x: u64) -> u64 {
        x.wrapping_add(self.0)
    }
}

struct KMul(u64);
impl Kernel for KMul {
    fn step(&self, x: u64) -> u64 {
        x.wrapping_mul(self.0)
    }
}

struct KRot(u32);
impl Kernel for KRot {
    fn step(&self, x: u64) -> u64 {
        x.rotate_left(self.0) ^ (x >> 13)
    }
}

struct KXor(u64);
impl Kernel for KXor {
    fn step(&self, x: u64) -> u64 {
        x ^ self.0 ^ (x >> 17)
    }
}

#[inline(never)]
fn run_pipeline<A: Kernel, B: Kernel, C: Kernel>(a: &A, b: &B, c: &C, seed: u64, n: usize) -> u64 {
    let mut x = black_box(seed);
    for _ in 0..n {
        x = c.step(b.step(a.step(x)));
    }
    x
}

fn run_benchmark() -> String {
    let mut state: u64 = 0x2626262626262626;
    let mut filters: Vec<Box<dyn Filter>> = Vec::with_capacity(N_FILTERS);
    for _ in 0..N_FILTERS {
        let u = splitmix64(&mut state);
        let v = splitmix64(&mut state);
        match u & 7 {
            0 => filters.push(Box::new(AffineFilter { a: u | 1, b: v })),
            1 => filters.push(Box::new(XorShiftFilter {
                s1: (1 + (u % 19)) as u32,
                s2: (1 + (v % 19)) as u32,
            })),
            2 => filters.push(Box::new(RotateMixFilter {
                r: (1 + (u % 63)) as u32,
                k: v,
            })),
            3 => filters.push(Box::new(FoldClampFilter {
                mask: u | 0xFFFF,
                bias: v,
            })),
            4 => filters.push(Box::new(PolyQuadFilter { c1: u, c2: v })),
            5 => filters.push(Box::new(BitSwapFilter { m: v })),
            6 => filters.push(Box::new(ModScaleFilter {
                m: 1000 + (u % 65521),
                add: v,
            })),
            _ => filters.push(Box::new(FeistelFilter {
                k1: u & 0xFFFFFFFF,
                k2: v & 0xFFFFFFFF,
            })),
        }
    }

    // Phase A : 1,23M appels virtuels (Box<dyn Filter>) imprévisibles
    let mut dyn_hash: u64 = 0;
    for s in 0..N_STREAMS {
        let su = s as u64;
        let mut acc = su.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x26262626;
        for f in &filters {
            acc = f.apply(acc, su);
        }
        dyn_hash ^= acc;
    }
    for f in &filters {
        dyn_hash = dyn_hash.wrapping_add(f.tag());
    }

    // Phase B : 12 pipelines génériques à 3 paramètres de type (monomorphisation vs witness tables)
    let ka = KAdd(0x9E3779B97F4A7C15);
    let km = KMul(0xBF58476D1CE4E5B9 | 1);
    let kr = KRot(23);
    let kx = KXor(0x94D049BB133111EB);

    let mut gen_hash: u64 = 0;
    gen_hash ^= run_pipeline(&ka, &km, &kr, 1, GEN_ITERS);
    gen_hash ^= run_pipeline(&km, &kr, &kx, 2, GEN_ITERS);
    gen_hash ^= run_pipeline(&kr, &kx, &ka, 3, GEN_ITERS);
    gen_hash ^= run_pipeline(&kx, &ka, &km, 4, GEN_ITERS);
    gen_hash ^= run_pipeline(&ka, &kr, &km, 5, GEN_ITERS);
    gen_hash ^= run_pipeline(&km, &kx, &kr, 6, GEN_ITERS);
    gen_hash ^= run_pipeline(&kr, &ka, &kx, 7, GEN_ITERS);
    gen_hash ^= run_pipeline(&kx, &km, &ka, 8, GEN_ITERS);
    gen_hash ^= run_pipeline(&ka, &kx, &kr, 9, GEN_ITERS);
    gen_hash ^= run_pipeline(&km, &ka, &kx, 10, GEN_ITERS);
    gen_hash ^= run_pipeline(&kr, &km, &ka, 11, GEN_ITERS);
    gen_hash ^= run_pipeline(&kx, &kr, &km, 12, GEN_ITERS);

    format!("{dyn_hash:016x}:{gen_hash:016x}")
}

fn main() {
    let t0 = Instant::now();
    let checksum = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex26_am_polymorphism_dyn|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
