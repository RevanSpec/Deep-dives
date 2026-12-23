#!/usr/bin/env python3
"""EX19 - Machine Learning : Hidden Markov Model (Forward Log-Sum-Exp + Decodage de Viterbi) - Python."""

import math
import time

N_STATES = 20
N_OBS = 24
SEQ_LEN = 100
N_SEQS = 180
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def next_u01(state: int) -> tuple[int, float]:
    state ^= state >> 12
    state = (state ^ (state << 25)) & MASK64
    state ^= state >> 27
    r = (state * MULT) & MASK64
    return state, (r >> 11) * SCALE


def build_hmm_and_sequences() -> tuple[list[float], list[float], list[float], list[int], list[int]]:
    state = 0x484D4D5F56495445
    ln = math.log

    # Distribution initiale pi
    pi = [0.0] * N_STATES
    s_pi = 0.0
    for s in range(N_STATES):
        state, u = next_u01(state)
        pi[s] = 0.2 + u
        s_pi += pi[s]
    log_pi = [ln(p / s_pi) for p in pi]

    # Matrice de transition A [S x S] fortement structuree (evite tout ex-aequo de chemin Viterbi)
    a_prob = [0.0] * (N_STATES * N_STATES)
    log_a = [0.0] * (N_STATES * N_STATES)
    for i in range(N_STATES):
        row = i * N_STATES
        tot = 0.0
        for j in range(N_STATES):
            state, u = next_u01(state)
            base = 0.02 + 0.03 * u
            if j == (i + 1) % N_STATES:
                base += 3.2
            elif j == i:
                base += 1.4
            elif j == (i + 2) % N_STATES:
                base += 0.6
            a_prob[row + j] = base
            tot += base
        for j in range(N_STATES):
            a_prob[row + j] /= tot
            log_a[row + j] = ln(a_prob[row + j])

    # Matrice d'emission B [S x O] informative
    b_prob = [0.0] * (N_STATES * N_OBS)
    log_b = [0.0] * (N_STATES * N_OBS)
    for i in range(N_STATES):
        row = i * N_OBS
        tot = 0.0
        for o in range(N_OBS):
            state, u = next_u01(state)
            base = 0.03 + 0.04 * u
            if o == (i % N_OBS):
                base += 4.0
            elif o == ((i + 1) % N_OBS):
                base += 1.3
            b_prob[row + o] = base
            tot += base
        for o in range(N_OBS):
            b_prob[row + o] /= tot
            log_b[row + o] = ln(b_prob[row + o])

    # Echantillonnage de N_SEQS sequences d'observations et vrais etats caches
    obs_all = [0] * (N_SEQS * SEQ_LEN)
    true_states = [0] * (N_SEQS * SEQ_LEN)

    def sample_cat(probs: list[float], off: int, length: int, u: float) -> int:
        acc = 0.0
        for k in range(length):
            acc += probs[off + k]
            if u <= acc:
                return k
        return length - 1

    pi_norm = [math.exp(lp) for lp in log_pi]
    for seq in range(N_SEQS):
        base_off = seq * SEQ_LEN
        state, u0 = next_u01(state)
        st = sample_cat(pi_norm, 0, N_STATES, u0)
        for t in range(SEQ_LEN):
            true_states[base_off + t] = st
            state, uo = next_u01(state)
            obs_all[base_off + t] = sample_cat(b_prob, st * N_OBS, N_OBS, uo)
            if t + 1 < SEQ_LEN:
                state, ut = next_u01(state)
                st = sample_cat(a_prob, st * N_STATES, N_STATES, ut)

    return log_pi, log_a, log_b, obs_all, true_states


def forward_and_viterbi(
    log_pi: list[float], log_a: list[float], log_b: list[float], obs: list[int], off: int
) -> tuple[float, list[int]]:
    exp = math.exp
    ln = math.log

    # Initialisation t = 0
    o0 = obs[off]
    alpha = [log_pi[s] + log_b[s * N_OBS + o0] for s in range(N_STATES)]
    vit = list(alpha)
    backptr = [0] * (SEQ_LEN * N_STATES)

    alpha_next = [0.0] * N_STATES
    vit_next = [0.0] * N_STATES
    buf = [0.0] * N_STATES

    for t in range(1, SEQ_LEN):
        ot = obs[off + t]
        bp_off = t * N_STATES
        for j in range(N_STATES):
            emit = log_b[j * N_OBS + ot]
            max_a = -1.0e300
            best_v = -1.0e300
            best_prev = 0
            for i in range(N_STATES):
                tr = log_a[i * N_STATES + j]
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
                sum_exp += exp(buf[i] - max_a)
            alpha_next[j] = emit + max_a + ln(sum_exp)
            vit_next[j] = emit + best_v
            backptr[bp_off + j] = best_prev

        alpha, alpha_next = alpha_next, alpha
        vit, vit_next = vit_next, vit

    # Terminaison Forward (log-sum-exp final)
    max_f = max(alpha)
    log_lik = max_f + ln(sum(exp(a - max_f) for a in alpha))

    # Terminaison & Backtracking Viterbi
    best_last = 0
    best_score = vit[0]
    for s in range(1, N_STATES):
        if vit[s] > best_score:
            best_score = vit[s]
            best_last = s

    path = [0] * SEQ_LEN
    path[SEQ_LEN - 1] = best_last
    for t in range(SEQ_LEN - 1, 0, -1):
        path[t - 1] = backptr[t * N_STATES + path[t]]

    return log_lik, path


def main() -> None:
    log_pi, log_a, log_b, obs_all, true_states = build_hmm_and_sequences()

    t0 = time.perf_counter_ns()
    matched = 0
    total_ll = 0.0
    h = 0xCBF29CE484222325

    for seq in range(N_SEQS):
        off = seq * SEQ_LEN
        ll, path = forward_and_viterbi(log_pi, log_a, log_b, obs_all, off)
        total_ll += ll
        for t in range(SEQ_LEN):
            ps = path[t]
            if ps == true_states[off + t]:
                matched += 1
            h = ((h ^ ps) * 0x100000001B3) & MASK64

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    ll_q = int(abs(total_ll) * 10.0 + 0.5)
    print(f"RESULT|exercise=ex19_ml_hmm_viterbi|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={matched}:{ll_q}:{h:016x}")


if __name__ == "__main__":
    main()
