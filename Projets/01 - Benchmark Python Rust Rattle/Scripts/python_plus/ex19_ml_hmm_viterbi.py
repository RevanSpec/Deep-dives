#!/usr/bin/env python3
"""EX19 - Machine Learning : Hidden Markov Model (Forward Log-Sum-Exp + Decodage de Viterbi) - Python+ (Numba @njit)."""

import math
import time

import numba as nb
import numpy as np

N_STATES = 20
N_OBS = 24
SEQ_LEN = 100
N_SEQS = 180


@nb.njit(cache=True)
def build_hmm_and_sequences() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state = np.uint64(0x484D4D5F56495445)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    pi = np.empty(N_STATES, dtype=np.float64)
    s_pi = 0.0
    for s in range(N_STATES):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        u = np.float64((state * mult) >> s11) * scale
        pi[s] = 0.2 + u
        s_pi += pi[s]

    log_pi = np.empty(N_STATES, dtype=np.float64)
    pi_norm = np.empty(N_STATES, dtype=np.float64)
    for s in range(N_STATES):
        log_pi[s] = math.log(pi[s] / s_pi)
        pi_norm[s] = math.exp(log_pi[s])

    a_prob = np.empty((N_STATES, N_STATES), dtype=np.float64)
    log_a = np.empty((N_STATES, N_STATES), dtype=np.float64)
    for i in range(N_STATES):
        tot = 0.0
        for j in range(N_STATES):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            base = 0.02 + 0.03 * u
            if j == (i + 1) % N_STATES:
                base += 3.2
            elif j == i:
                base += 1.4
            elif j == (i + 2) % N_STATES:
                base += 0.6
            a_prob[i, j] = base
            tot += base
        for j in range(N_STATES):
            a_prob[i, j] /= tot
            log_a[i, j] = math.log(a_prob[i, j])

    b_prob = np.empty((N_STATES, N_OBS), dtype=np.float64)
    log_b = np.empty((N_STATES, N_OBS), dtype=np.float64)
    for i in range(N_STATES):
        tot = 0.0
        for o in range(N_OBS):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            base = 0.03 + 0.04 * u
            if o == (i % N_OBS):
                base += 4.0
            elif o == ((i + 1) % N_OBS):
                base += 1.3
            b_prob[i, o] = base
            tot += base
        for o in range(N_OBS):
            b_prob[i, o] /= tot
            log_b[i, o] = math.log(b_prob[i, o])

    obs_all = np.empty((N_SEQS, SEQ_LEN), dtype=np.int32)
    true_states = np.empty((N_SEQS, SEQ_LEN), dtype=np.int32)

    for seq in range(N_SEQS):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        u0 = np.float64((state * mult) >> s11) * scale
        acc = 0.0
        st = N_STATES - 1
        for k in range(N_STATES):
            acc += pi_norm[k]
            if u0 <= acc:
                st = k
                break

        for t in range(SEQ_LEN):
            true_states[seq, t] = st
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            uo = np.float64((state * mult) >> s11) * scale
            acc = 0.0
            ob = N_OBS - 1
            for k in range(N_OBS):
                acc += b_prob[st, k]
                if uo <= acc:
                    ob = k
                    break
            obs_all[seq, t] = ob

            if t + 1 < SEQ_LEN:
                state ^= state >> s12
                state ^= state << s25
                state ^= state >> s27
                ut = np.float64((state * mult) >> s11) * scale
                acc = 0.0
                nst = N_STATES - 1
                for k in range(N_STATES):
                    acc += a_prob[st, k]
                    if ut <= acc:
                        nst = k
                        break
                st = nst

    return log_pi, log_a, log_b, obs_all, true_states


@nb.njit(cache=True)
def run_all_hmm(
    log_pi: np.ndarray,
    log_a: np.ndarray,
    log_b: np.ndarray,
    obs_all: np.ndarray,
    true_states: np.ndarray,
) -> tuple[int, float, np.uint64]:
    n_seqs = obs_all.shape[0]
    log_a_t = np.ascontiguousarray(log_a.T)
    log_b_t = np.ascontiguousarray(log_b.T)

    alpha = np.empty(N_STATES, dtype=np.float64)
    vit = np.empty(N_STATES, dtype=np.float64)
    alpha_next = np.empty(N_STATES, dtype=np.float64)
    vit_next = np.empty(N_STATES, dtype=np.float64)
    buf = np.empty(N_STATES, dtype=np.float64)
    backptr = np.empty((SEQ_LEN, N_STATES), dtype=np.int32)
    path = np.empty(SEQ_LEN, dtype=np.int32)

    matched = 0
    total_ll = 0.0
    h = np.uint64(0xCBF29CE484222325)
    fnv_prime = np.uint64(0x100000001B3)

    for seq in range(n_seqs):
        o0 = obs_all[seq, 0]
        for s in range(N_STATES):
            v0 = log_pi[s] + log_b_t[o0, s]
            alpha[s] = v0
            vit[s] = v0

        for t in range(1, SEQ_LEN):
            ot = obs_all[seq, t]
            for j in range(N_STATES):
                emit = log_b_t[ot, j]
                max_a = -1.0e300
                best_v = -1.0e300
                best_prev = 0
                for i in range(N_STATES):
                    tr = log_a_t[j, i]
                    va = alpha[i] + tr
                    buf[i] = va
                    if va > max_a:
                        max_a = va
                    vv = vit[i] + tr
                    if vv > best_v:
                        best_v = vv
                        best_prev = i
                sum_exp = 0.0
                for i in range(N_STATES):
                    sum_exp += math.exp(buf[i] - max_a)
                alpha_next[j] = emit + max_a + math.log(sum_exp)
                vit_next[j] = emit + best_v
                backptr[t, j] = best_prev

            alpha, alpha_next = alpha_next, alpha
            vit, vit_next = vit_next, vit

        max_f = alpha[0]
        for s in range(1, N_STATES):
            if alpha[s] > max_f:
                max_f = alpha[s]
        sum_f = 0.0
        for s in range(N_STATES):
            sum_f += math.exp(alpha[s] - max_f)
        total_ll += max_f + math.log(sum_f)

        best_last = 0
        best_score = vit[0]
        for s in range(1, N_STATES):
            if vit[s] > best_score:
                best_score = vit[s]
                best_last = s

        path[SEQ_LEN - 1] = best_last
        for t in range(SEQ_LEN - 1, 0, -1):
            path[t - 1] = backptr[t, path[t]]

        for t in range(SEQ_LEN):
            ps = path[t]
            if ps == true_states[seq, t]:
                matched += 1
            h = (h ^ np.uint64(ps)) * fnv_prime

    return matched, total_ll, h


def main() -> None:
    log_pi, log_a, log_b, obs_all, true_states = build_hmm_and_sequences()
    # Chauffe JIT hors chrono
    _ = run_all_hmm(log_pi, log_a, log_b, obs_all[:1], true_states[:1])

    t0 = time.perf_counter_ns()
    matched, total_ll, h = run_all_hmm(log_pi, log_a, log_b, obs_all, true_states)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    ll_q = int(abs(total_ll) * 10.0 + 0.5)
    print(f"RESULT|exercise=ex19_ml_hmm_viterbi|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={matched}:{ll_q}:{int(h):016x}")


if __name__ == "__main__":
    main()
