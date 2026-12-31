//! lab06_ffi_cdylib — Bibliothèque dynamique C-ABI compilée en Rust natif (-O3 LTO AVX2)
//! appelée directement in-process par Rattle `proved-o3` via `dlopen` (zéro copie, ns FFI).

use lab06_common::deterministic_stage_work;
use std::slice;

/// Fonction FFI minimale (overhead pur de traversée Rattle <-> Rust C-ABI).
#[unsafe(no_mangle)]
pub extern "C" fn lab06_rust_noop(x: u64) -> u64 {
    x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
}

/// Traitement in-process zéro-copie sur tranche f32 (identique aux autres transports J1).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lab06_rust_stage_work(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    len: usize,
    work_iters: u32,
) -> u64 {
    if in_ptr.is_null() || out_ptr.is_null() || len == 0 {
        return 0;
    }
    let inp = unsafe { slice::from_raw_parts(in_ptr, len) };
    let out = unsafe { slice::from_raw_parts_mut(out_ptr, len) };
    deterministic_stage_work(inp, out, work_iters)
}

/// Somme pondérée / dot-product AVX2 in-process (validation Phase 0 V0.2).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lab06_rust_dot_f32(
    a_ptr: *const f32,
    b_ptr: *const f32,
    len: usize,
) -> f32 {
    if a_ptr.is_null() || b_ptr.is_null() || len == 0 {
        return 0.0;
    }
    let a = unsafe { slice::from_raw_parts(a_ptr, len) };
    let b = unsafe { slice::from_raw_parts(b_ptr, len) };
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = len / 4;
    for i in 0..chunks {
        let j = i * 4;
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..len {
        sum += a[i] * b[i];
    }
    sum
}
