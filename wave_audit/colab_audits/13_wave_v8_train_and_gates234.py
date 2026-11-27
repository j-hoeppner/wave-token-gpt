#!/usr/bin/env python3
"""WAVE-AUDIT v8 Phases 2-3: Dual-Track (`v8_open` Apache-2.0 vs `v8_research` Research-Only)
LOSO Training of `WAVE-GPT` and Gates 1-4 & 6 Adversarial Falsification Suite.

Key scientific & provenance invariants:
  1. Dual-Track Strict Segregation (`--track open` vs `--track research`):
       - `--track open` (`v8_open`, Apache-2.0): strictly Public Domain + CC-BY-4.0;
         blocks Ambracia_001/002, LOSO holdouts, NOAA DCLDE non-commercial, Watkins,
         and raw `archive-orcasound-net` (CC-BY-NC-SA).
       - `--track research` (`v8_research`, Non-Apache-2.0 / Research-Only): unlocks
         research-tier corpora (Orcasound S3 CC-BY-NC-SA, Watkins, DCLDE) under
         strictly segregated output paths (`<out_dir>/v8_research/`) and stamps
         `license_tier = "research_non_commercial_only"`, while STILL hard-blocking
         `Ambracia_001`/`002` and LOSO held-out test sites!
  2. Gate 1 (Transformer Hidden-State Site Probe vs Biological Utility Probe).
  3. Gate 2 (Null Ladder + Self-Bout vs Cross-Motif Decomposition + Bootstrapped 95% CIs):
       - Unigram marginal (0th order)
       - 1st-order Markov + continuous `dt` hazard
       - 2nd-order Markov + continuous `dt` hazard
       - Within-minute rate-preserving shuffle null (Paper 1 SIGID null)
       - Latent-state HMM null (Baum-Welch EM + exact forward log-likelihood)
       - Hawkes renewal-process null (exponential self-exciting intensity + repeat boost)
  4. Gate 3 (Blind Zero-Shot Motif ARI/Purity + Minute-5 Surprisal on Unseen `002.wav`
     Paired With the Minute-5 Noise-Injection Thinning Null).
  5. Gate 4 (4-Ch Drift-Corrected Bearing Split `|dtheta| > 15 deg` vs `<= 10 deg` via
     `wave_audit.depth_multipath`).
  6. Gate 6 (Honest Bounded / Negative Verdict JSON).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import optimize, stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

from wave_audit.depth_multipath import (
    bootstrap_median_ci,
    rectangle_positions,
    solve_plane_wave_bearing,
    t6_to_arrivals,
)
from wave_audit.wave_gpt import (
    BOS_ID,
    CleanWaveRVQCodec,
    DEFAULT_V2_VOCAB,
    PAD_ID,
    RawRVQCodec,
    UNK_ID,
    WaveGPT,
    WaveGPTConfig,
    train_rvq_codec,
)
from wave_audit.wave_token_v2 import (
    decode_v2_to_wave,
    encode_v1_token,
    encode_v2_token,
    parse_v2_token,
)


# Dynamically load shared helpers from 11 & 12 without modifying them
def _load_sibling_module(filename: str, mod_name: str) -> Any:
    path = os.path.join(_HERE, filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_prep_mod = _load_sibling_module("11_wave_token_dataset_prep.py", "wave_v8_prep_ro")
_g15_mod = _load_sibling_module("12_wave_v8_gate1_gate5_real.py", "wave_v8_g15_ro")

SplitPolicyViolation = _prep_mod.SplitPolicyViolation
AMBRACIA_SEALED_SUBSTRINGS = _prep_mod.AMBRACIA_SEALED_SUBSTRINGS
AMBRACIA_SEALED_BASENAMES = _prep_mod.AMBRACIA_SEALED_BASENAMES
NONCOMMERCIAL_OR_RESTRICTED_PATTERNS = _prep_mod.NONCOMMERCIAL_OR_RESTRICTED_PATTERNS
RESTRICTED_LICENSE_TOKENS = _prep_mod.RESTRICTED_LICENSE_TOKENS
compute_corpus_sampling_weights = _prep_mod.compute_corpus_sampling_weights
evaluate_frozen_probes = _g15_mod.evaluate_frozen_probes


# ---------------------------------------------------------------------------
# Dual-Track Split & Provenance Enforcement (`open` vs `research`)
# ---------------------------------------------------------------------------

def enforce_track_split_policy(
    path_or_uri: str,
    corpus: str = "",
    license_str: str = "",
    track: str = "open",
    eval_only: bool = False,
    held_out_sites: Sequence[str] = (),
) -> Dict[str, Any]:
    """Enforce dual-track (`open` vs `research`) provenance and sealed-vault zero-leakage.

    BOTH tracks ALWAYS hard-block `Ambracia_001`/`002` and `held_out_sites` from training!
    """
    tr = str(track).strip().lower()
    if tr not in ("open", "research"):
        raise ValueError(f"Unsupported track {track!r}; expected 'open' or 'research'.")

    norm_path = str(path_or_uri).replace("\\", "/").lower()
    base_name = os.path.basename(norm_path)
    norm_corpus = str(corpus).strip().lower()
    norm_lic = str(license_str).strip().lower()
    haystack = f"{norm_path} {norm_corpus}"

    is_ambracia = (
        base_name in AMBRACIA_SEALED_BASENAMES
        or any(p in haystack for p in AMBRACIA_SEALED_SUBSTRINGS)
    )
    is_restricted_src = any(p in haystack for p in NONCOMMERCIAL_OR_RESTRICTED_PATTERNS)
    is_restricted_lic = any(tok in norm_lic for tok in RESTRICTED_LICENSE_TOKENS)
    matched_loso = [s for s in held_out_sites if s and s.strip().lower() in haystack]

    if not eval_only:
        # INVARIANT FOR BOTH TRACKS: Ambracia & LOSO holdouts NEVER enter training!
        if is_ambracia:
            raise SplitPolicyViolation(
                f"BLOCKED ({tr} track, Ambracia sealed vault): {path_or_uri!r} is permanently sealed eval-only."
            )
        if matched_loso:
            raise SplitPolicyViolation(
                f"BLOCKED ({tr} track, LOSO held-out site {matched_loso}): {path_or_uri!r} is reserved for LOSO eval."
            )
        if tr == "open":
            if is_restricted_src:
                raise SplitPolicyViolation(
                    f"BLOCKED (v8_open Apache-2.0): {path_or_uri!r} (corpus={corpus!r}) is non-commercial/restricted."
                )
            if is_restricted_lic:
                raise SplitPolicyViolation(
                    f"BLOCKED (v8_open Apache-2.0): license {license_str!r} on {path_or_uri!r} is non-commercial."
                )

    license_tier = "apache2_open" if tr == "open" else "research_non_commercial_only"
    model_family = "v8_open" if tr == "open" else "v8_research"
    return {
        "allowed": True,
        "track": tr,
        "model_family": model_family,
        "license_tier": license_tier,
        "apache2_clean": bool(tr == "open" and not (is_ambracia or is_restricted_src or is_restricted_lic)),
        "split": "sealed_eval" if eval_only else "train",
        "corpus": corpus or "unknown",
        "license": license_str or ("eval_only" if eval_only else "unspecified"),
    }


def resolve_track_output_dir(base_out_dir: str, track: str) -> str:
    """Strictly segregate `v8_open` (Apache-2.0) and `v8_research` (Research-Only) output trees."""
    tr = str(track).strip().lower()
    if tr not in ("open", "research"):
        raise ValueError(f"Unsupported track: {track!r}")
    sub = "v8_open" if tr == "open" else "v8_research"
    out_dir = os.path.join(os.path.abspath(base_out_dir), sub)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# ---------------------------------------------------------------------------
# Gate 2 Null Models (Unigram, 1st/2nd-Order Markov + dt Hazard, Shuffle, HMM, Hawkes)
# ---------------------------------------------------------------------------

class ContinuousDtHazard:
    """Parametric log-normal inter-call gap hazard model on y = log1p(max(0, dt) / tau0)."""

    def __init__(self, tau0_s: float = 0.05) -> None:
        self.tau0_s = float(tau0_s)
        self.mu: float = 1.0
        self.sigma: float = 1.0

    def fit(self, dt_seqs: Sequence[np.ndarray]) -> "ContinuousDtHazard":
        vals = []
        for dts in dt_seqs:
            arr = np.asarray(dts, dtype=np.float64)
            if arr.size > 1:
                y = np.log1p(np.maximum(0.0, arr[1:]) / max(self.tau0_s, 1e-4))
                vals.append(y)
        if vals:
            all_y = np.concatenate(vals)
            self.mu = float(np.mean(all_y))
            self.sigma = max(float(np.std(all_y)), 0.10)
        return self

    def nll_per_event(self, dt_s: np.ndarray) -> np.ndarray:
        """Return per-event Gaussian NLL on log1p(dt/tau0) for positions 1..L-1."""
        arr = np.asarray(dt_s, dtype=np.float64)
        y = np.log1p(np.maximum(0.0, arr[1:]) / max(self.tau0_s, 1e-4))
        return 0.5 * (((y - self.mu) / self.sigma) ** 2 + 2.0 * math.log(self.sigma) + math.log(2.0 * math.pi))


class UnigramNull:
    """0th-order Laplace-smoothed marginal null over discrete symbol sequences."""

    def __init__(self, vocab_size: int, alpha: float = 0.5) -> None:
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.log_probs = np.full(self.vocab_size, -math.log(max(self.vocab_size, 1)), dtype=np.float64)

    def fit(self, seqs: Sequence[np.ndarray]) -> "UnigramNull":
        counts = np.full(self.vocab_size, self.alpha, dtype=np.float64)
        for s in seqs:
            for tok in np.asarray(s, dtype=np.int64):
                if 0 <= tok < self.vocab_size:
                    counts[tok] += 1.0
        probs = counts / np.sum(counts)
        self.log_probs = np.log(np.maximum(probs, 1e-12))
        return self

    def nll_per_step(self, seq: np.ndarray) -> np.ndarray:
        arr = np.asarray(seq, dtype=np.int64)
        return -self.log_probs[np.clip(arr[1:], 0, self.vocab_size - 1)]


class MarkovNull:
    """1st-order or 2nd-order Laplace-smoothed discrete Markov chain with backoff."""

    def __init__(self, vocab_size: int, order: int = 1, alpha: float = 0.25) -> None:
        if order not in (1, 2):
            raise ValueError(f"MarkovNull supports order 1 or 2, got {order}")
        self.vocab_size = int(vocab_size)
        self.order = int(order)
        self.alpha = float(alpha)
        self.unigram = UnigramNull(vocab_size, alpha=alpha)
        self.counts1: Dict[int, np.ndarray] = {}
        self.counts2: Dict[Tuple[int, int], np.ndarray] = {}

    def fit(self, seqs: Sequence[np.ndarray]) -> "MarkovNull":
        self.unigram.fit(seqs)
        self.counts1 = {}
        self.counts2 = {}
        for s in seqs:
            arr = np.asarray(s, dtype=np.int64)
            for t in range(1, arr.size):
                p1 = int(arr[t - 1])
                y = int(arr[t])
                if not (0 <= y < self.vocab_size):
                    continue
                if p1 not in self.counts1:
                    self.counts1[p1] = np.full(self.vocab_size, self.alpha, dtype=np.float64)
                self.counts1[p1][y] += 1.0
                if self.order == 2 and t >= 2:
                    key2 = (int(arr[t - 2]), p1)
                    if key2 not in self.counts2:
                        self.counts2[key2] = np.full(self.vocab_size, self.alpha, dtype=np.float64)
                    self.counts2[key2][y] += 1.0
        return self

    def nll_per_step(self, seq: np.ndarray) -> np.ndarray:
        arr = np.asarray(seq, dtype=np.int64)
        out = np.zeros(max(0, arr.size - 1), dtype=np.float64)
        for t in range(1, arr.size):
            y = int(np.clip(arr[t], 0, self.vocab_size - 1))
            if self.order == 2 and t >= 2:
                key2 = (int(arr[t - 2]), int(arr[t - 1]))
                if key2 in self.counts2:
                    c = self.counts2[key2]
                    out[t - 1] = -math.log(max(float(c[y] / np.sum(c)), 1e-12))
                    continue
            p1 = int(arr[t - 1])
            if p1 in self.counts1:
                c = self.counts1[p1]
                out[t - 1] = -math.log(max(float(c[y] / np.sum(c)), 1e-12))
            else:
                out[t - 1] = -float(self.unigram.log_probs[y])
        return out


class LatentStateHMMNull:
    """Discrete-emission Hidden Markov Model (Baum-Welch EM in log-space) capturing
    slow latent behavioral states (e.g., foraging vs socializing) without syntax.
    """

    def __init__(self, vocab_size: int, n_states: int = 4, n_iter: int = 20, seed: int = 42) -> None:
        self.vocab_size = int(vocab_size)
        self.K = int(n_states)
        self.n_iter = int(n_iter)
        self.seed = int(seed)
        self.log_pi = np.full(self.K, -math.log(self.K), dtype=np.float64)
        self.log_A = np.full((self.K, self.K), -math.log(self.K), dtype=np.float64)
        self.log_B = np.full((self.K, self.vocab_size), -math.log(max(self.vocab_size, 1)), dtype=np.float64)
        self.ll_history: List[float] = []

    @staticmethod
    def _logsumexp(a: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
        m = np.max(a, axis=axis, keepdims=True)
        res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True) + 1e-300)
        return np.squeeze(res, axis=axis) if axis is not None else float(res)

    def _forward(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        T = obs.size
        alpha = np.full((T, self.K), -np.inf, dtype=np.float64)
        alpha[0] = self.log_pi + self.log_B[:, obs[0]]
        for t in range(1, T):
            # alpha[t, j] = log_B[j, obs[t]] + logsumexp_i(alpha[t-1, i] + log_A[i, j])
            alpha[t] = self.log_B[:, obs[t]] + self._logsumexp(alpha[t - 1][:, None] + self.log_A, axis=0)
        ll = float(self._logsumexp(alpha[-1], axis=0))
        return alpha, ll

    def _backward(self, obs: np.ndarray) -> np.ndarray:
        T = obs.size
        beta = np.zeros((T, self.K), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            beta[t] = self._logsumexp(self.log_A + self.log_B[:, obs[t + 1]][None, :] + beta[t + 1][None, :], axis=1)
        return beta

    def fit(self, seqs: Sequence[np.ndarray]) -> "LatentStateHMMNull":
        rng = np.random.default_rng(self.seed)
        # Sticky initialization (encourages slow behavioral state persistence)
        pi = rng.dirichlet(np.ones(self.K))
        A = np.eye(self.K) * 0.70 + (1.0 - np.eye(self.K)) * (0.30 / max(self.K - 1, 1))
        A = A + rng.uniform(0.0, 0.05, size=(self.K, self.K))
        A /= A.sum(axis=1, keepdims=True)
        B = rng.dirichlet(np.full(self.vocab_size, 1.5), size=self.K)

        self.log_pi = np.log(np.maximum(pi, 1e-12))
        self.log_A = np.log(np.maximum(A, 1e-12))
        self.log_B = np.log(np.maximum(B, 1e-12))
        self.ll_history = []

        valid_seqs = [np.clip(np.asarray(s, dtype=np.int64), 0, self.vocab_size - 1) for s in seqs if len(s) >= 2]
        if not valid_seqs:
            return self

        for _ in range(self.n_iter):
            pi_acc = np.full(self.K, 1e-3, dtype=np.float64)
            A_acc = np.full((self.K, self.K), 1e-3, dtype=np.float64)
            B_acc = np.full((self.K, self.vocab_size), 1e-2, dtype=np.float64)
            tot_ll = 0.0

            for obs in valid_seqs:
                alpha, ll = self._forward(obs)
                beta = self._backward(obs)
                tot_ll += ll

                log_gamma = alpha + beta - ll
                gamma = np.exp(np.clip(log_gamma, -50.0, 0.0))
                pi_acc += gamma[0]
                for t in range(obs.size):
                    B_acc[:, obs[t]] += gamma[t]

                # Expected transitions xi
                for t in range(obs.size - 1):
                    log_xi = (
                        alpha[t][:, None]
                        + self.log_A
                        + self.log_B[:, obs[t + 1]][None, :]
                        + beta[t + 1][None, :]
                        - ll
                    )
                    A_acc += np.exp(np.clip(log_xi, -50.0, 0.0))

            self.log_pi = np.log(pi_acc / np.sum(pi_acc))
            self.log_A = np.log(A_acc / np.sum(A_acc, axis=1, keepdims=True))
            self.log_B = np.log(B_acc / np.sum(B_acc, axis=1, keepdims=True))
            self.ll_history.append(tot_ll)
        return self

    def nll_per_step(self, seq: np.ndarray) -> np.ndarray:
        """Exact predictive NLL -log P(x_t | x_{0..t-1}) for t = 1..T-1."""
        obs = np.clip(np.asarray(seq, dtype=np.int64), 0, self.vocab_size - 1)
        T = obs.size
        if T <= 1:
            return np.zeros(0, dtype=np.float64)
        out = np.zeros(T - 1, dtype=np.float64)
        # Filtering belief b_t(k) = log P(z_t = k | x_{0..t})
        log_b = self.log_pi + self.log_B[:, obs[0]]
        log_b = log_b - float(self._logsumexp(log_b, axis=0))
        for t in range(1, T):
            # Predictive state distribution P(z_t | x_{0..t-1})
            log_pred_z = self._logsumexp(log_b[:, None] + self.log_A, axis=0)
            # Predictive observation log-prob log P(x_t | x_{0..t-1})
            log_joint = log_pred_z + self.log_B[:, obs[t]]
            log_px = float(self._logsumexp(log_joint, axis=0))
            out[t - 1] = -log_px
            log_b = log_joint - log_px
        return out


class HawkesRenewalNull:
    """Self-exciting exponential Hawkes process for inter-call timing:
        lambda(t) = mu + sum_{t_j < t} alpha * exp(-beta * (t - t_j))
    paired with an excitation-dependent self-repeat emission model for token identities.
    """

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)
        self.mu: float = 0.5
        self.alpha: float = 0.5
        self.beta: float = 1.5
        self.base_probs: np.ndarray = np.full(self.vocab_size, 1.0 / max(self.vocab_size, 1), dtype=np.float64)
        self.repeat_weight: float = 0.5

    @staticmethod
    def _hawkes_nll(params: np.ndarray, time_seqs: Sequence[np.ndarray]) -> float:
        mu = math.exp(float(np.clip(params[0], -8.0, 5.0)))
        alpha = math.exp(float(np.clip(params[1], -8.0, 5.0)))
        beta = math.exp(float(np.clip(params[2], -5.0, 5.0)))
        if alpha >= 0.98 * beta:
            return 1e9 + 1e4 * (alpha - 0.98 * beta) ** 2

        nll = 0.0
        for ts in time_seqs:
            if ts.size < 2:
                continue
            R = 0.0
            for i in range(1, ts.size):
                dt = max(float(ts[i] - ts[i - 1]), 1e-4)
                decay = math.exp(-beta * dt)
                # Integral of lambda(s) from t_{i-1} to t_i
                R_prev = R + 1.0
                integ = mu * dt + (alpha / beta) * R_prev * (1.0 - decay)
                R = R_prev * decay
                lam = mu + alpha * R
                nll += integ - math.log(max(lam, 1e-12))
        return float(nll)

    def fit(self, seqs: Sequence[np.ndarray], dt_seqs: Sequence[np.ndarray]) -> "HawkesRenewalNull":
        time_seqs = []
        counts = np.full(self.vocab_size, 0.5, dtype=np.float64)
        n_rep = 0
        n_tot = 0
        for s, dts in zip(seqs, dt_seqs):
            arr = np.asarray(s, dtype=np.int64)
            dt_pos = np.maximum(np.asarray(dts, dtype=np.float64), 1e-3)
            ts = np.cumsum(dt_pos)
            time_seqs.append(ts)
            for tok in arr:
                if 0 <= tok < self.vocab_size:
                    counts[tok] += 1.0
            if arr.size >= 2:
                n_rep += int(np.sum(arr[1:] == arr[:-1]))
                n_tot += int(arr.size - 1)

        self.base_probs = counts / np.sum(counts)
        self.repeat_weight = float(np.clip(n_rep / max(n_tot, 1), 0.02, 0.95))

        res = optimize.minimize(
            self._hawkes_nll,
            x0=np.array([math.log(0.4), math.log(0.5), math.log(1.5)], dtype=np.float64),
            args=(time_seqs,),
            method="Nelder-Mead",
            options={"maxiter": 250},
        )
        self.mu = math.exp(float(np.clip(res.x[0], -8.0, 5.0)))
        self.alpha = math.exp(float(np.clip(res.x[1], -8.0, 5.0)))
        self.beta = max(math.exp(float(np.clip(res.x[2], -5.0, 5.0))), self.alpha * 1.05 + 1e-3)
        return self

    def nll_per_step(self, seq: np.ndarray, dt_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (symbol_nll [T-1], timing_nll [T-1]) under the Hawkes renewal model."""
        arr = np.clip(np.asarray(seq, dtype=np.int64), 0, self.vocab_size - 1)
        dts = np.maximum(np.asarray(dt_s, dtype=np.float64), 1e-3)
        T = arr.size
        sym_nll = np.zeros(max(0, T - 1), dtype=np.float64)
        tim_nll = np.zeros(max(0, T - 1), dtype=np.float64)

        R = 0.0
        for i in range(1, T):
            dt = float(dts[i])
            decay = math.exp(-self.beta * dt)
            R_prev = R + 1.0
            integ = self.mu * dt + (self.alpha / self.beta) * R_prev * (1.0 - decay)
            R = R_prev * decay
            lam = self.mu + self.alpha * R
            tim_nll[i - 1] = integ - math.log(max(lam, 1e-12))

            # Excitation-modulated self-repeat mixture: high excitation -> stronger self-bout repeat
            exc_frac = (self.alpha * R) / max(lam, 1e-12)
            w_rep = float(np.clip(self.repeat_weight * (0.4 + 1.2 * exc_frac), 0.01, 0.96))
            p = (1.0 - w_rep) * self.base_probs[arr[i]] + (w_rep if arr[i] == arr[i - 1] else 0.0)
            sym_nll[i - 1] = -math.log(max(float(p), 1e-12))
        return sym_nll, tim_nll


def within_minute_rate_preserving_shuffle(
    events: Sequence[Dict[str, Any]],
    rng: np.random.Generator,
    bin_s: float = 60.0,
) -> List[Dict[str, Any]]:
    """Paper 1 SIGID null: shuffle event token payloads within each 60-second bin
    while preserving exact timestamps (`t0`, `t1`, `dt_s`) and call rate.
    """
    out = [dict(e) for e in events]
    bins: Dict[int, List[int]] = defaultdict(list)
    for idx, ev in enumerate(out):
        b = int(math.floor(float(ev.get("t0", idx * 0.5)) / max(bin_s, 1.0)))
        bins[b].append(idx)

    payload_keys = (
        "token_v2",
        "token_v2_fields",
        "token_v1",
        "rvq_v2b_codes",
        "rvq_raw_codes",
        "motif_label",
        "physics_class",
        "f_median",
        "dur_s",
    )
    for idxs in bins.values():
        if len(idxs) <= 1:
            continue
        perm = rng.permutation(idxs)
        orig_payloads = [{k: out[i].get(k) for k in payload_keys if k in out[i]} for i in idxs]
        for dst_i, p_dict in zip(perm, orig_payloads):
            for k, v in p_dict.items():
                out[int(dst_i)][k] = v
    return out


# ---------------------------------------------------------------------------
# Bootstrap CI & Self-Bout vs Cross-Motif Decomposition
# ---------------------------------------------------------------------------

def bootstrap_delta_ci(
    null_nlls: np.ndarray,
    model_nlls: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute mean delta = mean(null - model) and percentile 95% bootstrap CI.
    Positive delta with ci95_lo > 0 means `model` significantly beats `null`.
    """
    diff = np.asarray(null_nlls, dtype=np.float64) - np.asarray(model_nlls, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "delta_mean_nats": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "significant_win": False}
    mean_d = float(np.mean(diff))
    if n == 1:
        return {
            "n": 1,
            "delta_mean_nats": round(mean_d, 5),
            "ci95_lo": round(mean_d, 5),
            "ci95_hi": round(mean_d, 5),
            "significant_win": bool(mean_d > 0.0),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "delta_mean_nats": round(mean_d, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "significant_win": bool(lo > 0.0),
    }


def compute_cross_motif_mutual_information(motif_seqs: Sequence[Sequence[str]]) -> float:
    """Mutual information I(M_{t-1}; M_t | M_t != M_{t-1}) in bits over cross-motif transitions."""
    pairs: List[Tuple[str, str]] = []
    for seq in motif_seqs:
        for a, b in zip(seq[:-1], seq[1:]):
            if a != b:
                pairs.append((str(a), str(b)))
    if len(pairs) < 4:
        return 0.0
    n = float(len(pairs))
    c_xy = Counter(pairs)
    c_x = Counter(a for a, _ in pairs)
    c_y = Counter(b for _, b in pairs)
    mi = 0.0
    for (a, b), cnt in c_xy.items():
        pxy = cnt / n
        px = c_x[a] / n
        py = c_y[b] / n
        mi += pxy * math.log2(max(pxy / max(px * py, 1e-12), 1e-12))
    return float(max(0.0, mi))


# ---------------------------------------------------------------------------
# Synthetic Multi-Site Encounter Generator (For CPU End-to-End Verification)
# ---------------------------------------------------------------------------

def _motif_to_event_dict(
    motif: str,
    t0: float,
    dt_s: Optional[float],
    site_id: str,
    corpus: str,
    rng: np.random.Generator,
    snr_db: float = 18.0,
    azimuth_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate a realistic verified-event dict for a named dolphin motif."""
    specs = {
        "Family_A_hump": (9200.0, 0.36, [0.0, 3.2, 5.5, 2.0, -1.5, 4.0, 1.0, -2.0]),
        "Family_A_spike": (10800.0, 0.30, [0.0, -2.0, 6.5, -1.0, 5.5, 0.0, -3.0, -2.5]),
        "Arch_box": (7600.0, 0.42, [-3.0, 2.5, 4.5, 4.8, 4.6, 4.2, 2.0, -3.2]),
        "G02": (6200.0, 0.28, [-4.5, -2.8, -0.5, 1.5, 3.2, 4.4, 5.0, 5.2]),
        "Type_B": (2400.0, 0.50, [1.5, 1.0, 0.4, 0.0, -0.4, -0.8, -1.0, -1.2]),
    }
    f_med_base, dur_base, st_knots = specs.get(motif, specs["Arch_box"])
    f_med = f_med_base * float(rng.uniform(0.94, 1.06))
    dur_s = dur_base * float(rng.uniform(0.90, 1.10))
    u = np.linspace(0.0, 1.0, len(st_knots))
    st = np.asarray(st_knots, dtype=np.float64) + rng.normal(0.0, 0.35, size=len(st_knots))
    cf = f_med * (2.0 ** (st / 12.0))
    ct = t0 + u * dur_s

    ev = {
        "physics_class": "tonal",
        "t0": round(float(t0), 5),
        "t1": round(float(t0 + dur_s), 5),
        "dur_s": round(float(dur_s), 5),
        "dt_s": round(float(dt_s), 5) if dt_s is not None else None,
        "f_min": round(float(np.min(cf)), 2),
        "f_median": round(float(np.median(cf)), 2),
        "f_max": round(float(np.max(cf)), 2),
        "contour_t": [round(float(v), 5) for v in ct],
        "contour_f": [round(float(v), 2) for v in cf],
        "best_k_harmonics": 2,
        "biphonic_detected": False,
        "snr_db": round(float(snr_db), 2),
        "site_id": site_id,
        "corpus": corpus,
        "motif_label": motif,
        "azimuth_deg": round(float(azimuth_deg), 2) if azimuth_deg is not None else None,
    }
    tok2 = encode_v2_token(ev, dt_s=dt_s)
    ev["token_v2"] = tok2.to_string()
    ev["token_v2_fields"] = tok2.to_dict()
    return ev


def build_synthetic_loso_encounters(
    n_train_encounters: int = 18,
    seq_len: int = 48,
    seed: int = 8300,
) -> Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Build synthetic multi-site training encounters, LOSO held-out encounters,
    and an unseen `Ambracia_002`-like 600s encounter with Minute-5 shift & 4-ch bearings.

    Includes genuine higher-order sequence structure:
      - Signature-whistle self-bouts (Family_A_hump -> Family_A_hump)
      - Cross-motif 2-step & 3-step transitions (Arch_box -> Family_A_hump -> G02)
      - Minute-5 shift on unseen `002` (`t in [270, 359] s`: Family_A_spike + Type_B burst).
    """
    rng = np.random.default_rng(seed)
    motifs = ["Family_A_hump", "Family_A_spike", "Arch_box", "G02", "Type_B"]
    train_sites = [
        ("SanctSound_SB01", "NOAA_SanctSound"),
        ("DiNardo_2023", "DiNardo2023"),
        ("OpenWhistle_DR", "OpenWhistle"),
    ]
    loso_site = ("Garraf_2024", "Garraf_2024")

    def _gen_seq(site_id: str, corpus: str, L: int, is_unseen_002: bool = False) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        t_cur = 10.0
        prev_t1: Optional[float] = None
        history: List[str] = []

        for step in range(L):
            if is_unseen_002 and 270.0 <= t_cur <= 359.0:
                # Minute-5 boat shift: novel regime (Family_A_spike + Type_B switching)
                m = "Family_A_spike" if (step % 2 == 0) else "Type_B"
                gap = float(rng.uniform(0.15, 0.85))
                snr = float(rng.uniform(11.0, 22.0))
            else:
                if len(history) >= 2 and history[-2] == "Arch_box" and history[-1] == "Family_A_hump":
                    m = "G02" if rng.random() < 0.80 else str(rng.choice(motifs))
                elif len(history) >= 1 and history[-1] == "Arch_box":
                    m = "Family_A_hump" if rng.random() < 0.78 else "Arch_box"
                elif len(history) >= 1 and history[-1] == "Family_A_hump":
                    m = "Family_A_hump" if rng.random() < 0.55 else "Arch_box"
                elif len(history) >= 1 and history[-1] == "G02":
                    m = "Arch_box" if rng.random() < 0.72 else "Type_B"
                else:
                    m = str(rng.choice(["Arch_box", "Family_A_hump", "G02"], p=[0.45, 0.35, 0.20]))
                gap = float(rng.uniform(0.12, 1.4)) if (history and history[-1] == m) else float(rng.uniform(0.4, 3.2))
                snr = float(rng.uniform(12.0, 26.0))

            if prev_t1 is not None:
                t_cur = prev_t1 + gap
                dt_s: Optional[float] = gap
            else:
                dt_s = None

            # Synthetic 4-ch azimuth for unseen 002: cross-motif exchanges come from distinct callers (|dtheta|>15)
            az: Optional[float] = None
            if is_unseen_002:
                if not events:
                    az = 20.0
                elif history[-1] == m:
                    # Same-sector solo bout (|dtheta| <= 10 deg)
                    az = float(events[-1]["azimuth_deg"]) + float(rng.uniform(-5.0, 5.0))
                else:
                    # Distinct caller turn-taking (|dtheta| > 15 deg)
                    az = float(events[-1]["azimuth_deg"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 55.0))

            ev = _motif_to_event_dict(
                motif=m, t0=t_cur, dt_s=dt_s, site_id=site_id, corpus=corpus, rng=rng, snr_db=snr, azimuth_deg=az
            )
            events.append(ev)
            prev_t1 = float(ev["t1"])
            history.append(m)
        return events

    train_seqs = [
        _gen_seq(*train_sites[i % len(train_sites)], L=seq_len, is_unseen_002=False)
        for i in range(n_train_encounters)
    ]
    loso_seqs = [
        _gen_seq(loso_site[0], loso_site[1], L=seq_len, is_unseen_002=False)
        for _ in range(max(4, n_train_encounters // 4))
    ]
    # Unseen Ambracia_002 encounter spanning ~500 s (covering quiet Minute 2 and shifted Minute 5)
    unseen_002 = _gen_seq("Ambracia_002", "Ambracia_002_sealed", L=180, is_unseen_002=True)
    return train_seqs, loso_seqs, unseen_002


# ---------------------------------------------------------------------------
# Multi-Stream Sequence Encoding (`v2`, `v1`, `v2b`, `raw_rvq`) & LOSO Training
# ---------------------------------------------------------------------------

def _event_to_v1_token_str(ev: Dict[str, Any]) -> str:
    if isinstance(ev.get("token_v1"), str) and ev["token_v1"]:
        return str(ev["token_v1"])
    ici_val = float(ev["dt_s"]) if ev.get("dt_s") is not None else 5.0
    tok1, _ = encode_v1_token(ev, ici_s=ici_val)
    return str(tok1)


class WaveTokenV1Vocab:
    """Deterministic vocabulary for WAVE-Token v1 streams (PAD=0, BOS=1, UNK=2)."""

    def __init__(self, max_vocab_size: int = 512) -> None:
        self.max_vocab_size = int(max_vocab_size)
        self.id2tok: List[str] = ["<PAD>", "<BOS>", "<UNK>"]
        self.tok2id: Dict[str, int] = {"<PAD>": PAD_ID, "<BOS>": BOS_ID, "<UNK>": UNK_ID}

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    def fit(self, seqs: Sequence[Sequence[Dict[str, Any]]]) -> "WaveTokenV1Vocab":
        counts: Counter = Counter()
        for seq in seqs:
            for ev in seq:
                counts[_event_to_v1_token_str(ev)] += 1
        self.id2tok = ["<PAD>", "<BOS>", "<UNK>"]
        limit = max(1, self.max_vocab_size - 3)
        for tok, _ in counts.most_common(limit):
            self.id2tok.append(tok)
        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        return self

    def encode_sequence(
        self,
        events: Sequence[Dict[str, Any]],
        prepend_bos: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rows: List[List[int]] = []
        dts: List[float] = []
        if prepend_bos:
            rows.append([BOS_ID])
            dts.append(0.0)
        for ev in events:
            t_str = _event_to_v1_token_str(ev)
            rows.append([self.tok2id.get(t_str, UNK_ID)])
            dts.append(float(ev["dt_s"]) if ev.get("dt_s") is not None else 0.0)
        return np.asarray(rows, dtype=np.int64), np.asarray(dts, dtype=np.float32)


def _encode_rvq_sequence(
    events: Sequence[Dict[str, Any]],
    code_key: str,
    n_codebooks: int = 4,
    codebook_size: int = 64,
    prepend_bos: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[List[int]] = []
    dts: List[float] = []
    max_id = int(codebook_size) + 2
    if prepend_bos:
        rows.append([BOS_ID] * n_codebooks)
        dts.append(0.0)
    for ev in events:
        raw_c = ev.get(code_key)
        if raw_c is not None and len(raw_c) >= n_codebooks:
            row = [int(np.clip(int(raw_c[k]), 3, max_id)) for k in range(n_codebooks)]
        else:
            row = [UNK_ID] * n_codebooks
        rows.append(row)
        dts.append(float(ev["dt_s"]) if ev.get("dt_s") is not None else 0.0)
    return np.asarray(rows, dtype=np.int64), np.asarray(dts, dtype=np.float32)


def encode_sequence_for_stream(
    events: Sequence[Dict[str, Any]],
    stream_mode: str = "v2",
    v1_vocab: Optional[WaveTokenV1Vocab] = None,
    n_codebooks: int = 4,
    codebook_size: int = 64,
    prepend_bos: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    sm = str(stream_mode).strip().lower()
    if sm == "v2":
        return DEFAULT_V2_VOCAB.encode_sequence(events, prepend_bos=prepend_bos)
    if sm == "v1":
        if v1_vocab is None:
            raise ValueError("v1_vocab is required when stream_mode='v1'")
        return v1_vocab.encode_sequence(events, prepend_bos=prepend_bos)
    if sm == "v2b":
        return _encode_rvq_sequence(
            events, code_key="rvq_v2b_codes", n_codebooks=n_codebooks, codebook_size=codebook_size, prepend_bos=prepend_bos
        )
    if sm == "raw_rvq":
        return _encode_rvq_sequence(
            events, code_key="rvq_raw_codes", n_codebooks=n_codebooks, codebook_size=codebook_size, prepend_bos=prepend_bos
        )
    raise ValueError(f"Unsupported stream_mode: {stream_mode!r}")


def _collate_v2_sequences(
    seqs: Sequence[Sequence[Dict[str, Any]]],
    max_seq_len: int,
    stream_mode: str = "v2",
    v1_vocab: Optional[WaveTokenV1Vocab] = None,
    n_codebooks: int = 4,
    codebook_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encoded = [
        encode_sequence_for_stream(
            s[: max_seq_len - 1],
            stream_mode=stream_mode,
            v1_vocab=v1_vocab,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            prepend_bos=True,
        )
        for s in seqs
    ]
    max_l = max(ids.shape[0] for ids, _ in encoded)
    n_f = encoded[0][0].shape[1]
    B = len(encoded)
    ids_pad = np.full((B, max_l, n_f), PAD_ID, dtype=np.int64)
    dt_pad = np.zeros((B, max_l), dtype=np.float32)
    for i, (ids, dts) in enumerate(encoded):
        L = ids.shape[0]
        ids_pad[i, :L, :] = ids
        dt_pad[i, :L] = dts
    return torch.from_numpy(ids_pad), torch.from_numpy(dt_pad)


def train_wave_gpt_loso(
    train_seqs: Sequence[Sequence[Dict[str, Any]]],
    cfg: WaveGPTConfig,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 2e-3,
    device: str = "cpu",
    seed: int = 42,
    openwhistle_max_share: float = 0.15,
    v1_vocab: Optional[WaveTokenV1Vocab] = None,
) -> Tuple[WaveGPT, Dict[str, Any]]:
    """Train `WAVE-GPT` on LOSO training encounters with corpus stratification & OpenWhistle cap."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    n_cb = len(cfg.factor_vocab_sizes) if cfg.stream_mode in ("v2b", "raw_rvq") else 4
    cb_sz = max(4, int(cfg.factor_vocab_sizes[0]) - 3) if cfg.stream_mode in ("v2b", "raw_rvq") else 64

    model = WaveGPT(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    # Compute corpus sampling weights (capping OpenWhistle share)
    seq_corpora = [str(s[0].get("corpus", "unknown")) if s else "unknown" for s in train_seqs]
    counts = Counter(seq_corpora)
    corp_w = compute_corpus_sampling_weights(dict(counts), temperature=0.5, openwhistle_max_share=openwhistle_max_share)
    seq_weights = np.array([corp_w.get(c, 1.0) / max(counts[c], 1) for c in seq_corpora], dtype=np.float32)
    seq_weights = seq_weights / max(float(np.mean(seq_weights)), 1e-8)

    loss_hist: List[float] = []
    model.train()
    n = len(train_seqs)
    for _ in range(epochs):
        perm = rng.permutation(n)
        ep_losses: List[float] = []
        for i in range(0, n, batch_size):
            idxs = perm[i : i + batch_size]
            batch_seqs = [train_seqs[int(j)] for j in idxs]
            ids_b, dt_b = _collate_v2_sequences(
                batch_seqs,
                max_seq_len=cfg.max_seq_len,
                stream_mode=cfg.stream_mode,
                v1_vocab=v1_vocab,
                n_codebooks=n_cb,
                codebook_size=cb_sz,
            )
            w_b = torch.from_numpy(seq_weights[idxs]).to(dev)
            ids_b, dt_b = ids_b.to(dev), dt_b.to(dev)

            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(ids_b, dt_s=dt_b, dt_loss_weight=0.1, sample_weights=w_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.detach().cpu()))
        loss_hist.append(float(np.mean(ep_losses)))

    model.eval()
    return model, {
        "stream_mode": cfg.stream_mode,
        "n_params": model.count_parameters(),
        "n_train_sequences": n,
        "epochs": epochs,
        "corpus_sampling_weights": {k: round(v, 4) for k, v in corp_w.items()},
        "initial_loss_nats": round(loss_hist[0], 4) if loss_hist else None,
        "final_loss_nats": round(loss_hist[-1], 4) if loss_hist else None,
    }


# ---------------------------------------------------------------------------
# Gate 1 (Transformer Hidden-State Site Probe vs Biological Utility Probe)
# ---------------------------------------------------------------------------

def run_gate1_transformer_hidden_probes(
    model: WaveGPT,
    eval_seqs: Sequence[Sequence[Dict[str, Any]]],
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract frozen last-layer WAVE-GPT hidden states and run Linear + MLP site vs motif probes."""
    dev = torch.device(device)
    model.eval()
    H_list: List[np.ndarray] = []
    sites: List[str] = []
    motifs: List[str] = []

    for seq in eval_seqs:
        if len(seq) < 2:
            continue
        ids_np, dt_np = DEFAULT_V2_VOCAB.encode_sequence(seq[: model.cfg.max_seq_len - 1], prepend_bos=True)
        ids_t = torch.from_numpy(ids_np).unsqueeze(0).to(dev)
        dt_t = torch.from_numpy(dt_np).unsqueeze(0).to(dev)
        res = model.compute_token_surprisals(ids_t, dt_s=dt_t, return_hidden=True)
        h = res["hidden"][0]  # (L-1, d_model) aligned with seq[0..L-2]
        n_ev = min(h.shape[0], len(seq))
        H_list.append(h[:n_ev])
        sites.extend(str(ev.get("site_id", "unknown")) for ev in seq[:n_ev])
        motifs.extend(str(ev.get("motif_label", ev.get("physics_class", "tonal"))) for ev in seq[:n_ev])

    if not H_list:
        return {"gate": "gate1_transformer_hidden", "n_events": 0, "passed": False}

    H = np.concatenate(H_list, axis=0)
    site_p = evaluate_frozen_probes(H, sites, n_splits=5, seed=seed)
    util_p = evaluate_frozen_probes(H, motifs, n_splits=5, seed=seed)
    return {
        "gate": "gate1_transformer_hidden",
        "n_events": int(H.shape[0]),
        "hidden_dim": int(H.shape[1]),
        "site_probe": site_p,
        "bio_utility_probe": util_p,
    }


# ---------------------------------------------------------------------------
# Gate 2: Null Ladder (Unigram, Markov-1/2 + dt, Shuffle, HMM, Hawkes) + Decomposition
# ---------------------------------------------------------------------------

def run_gate2_null_battle(
    model: WaveGPT,
    train_seqs: Sequence[Sequence[Dict[str, Any]]],
    eval_seqs: Sequence[Sequence[Dict[str, Any]]],
    device: str = "cpu",
    n_boot: int = 400,
    seed: int = 42,
    v1_vocab: Optional[WaveTokenV1Vocab] = None,
) -> Dict[str, Any]:
    """Compare held-out per-event NLL of WAVE-GPT against all 6 nulls on the EXACT same
    stream probability space (`v2`, `v1`, `v2b`, or `raw_rvq`), decomposed into self-bout
    persistence vs cross-motif transitions.
    """
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    model.eval()
    sm = model.cfg.stream_mode
    n_cb = len(model.cfg.factor_vocab_sizes) if sm in ("v2b", "raw_rvq") else 4
    cb_sz = max(4, int(model.cfg.factor_vocab_sizes[0]) - 3) if sm in ("v2b", "raw_rvq") else 64

    # Encode training & eval factor arrays in this stream mode
    tr_enc = [
        encode_sequence_for_stream(
            s[: model.cfg.max_seq_len - 1],
            stream_mode=sm,
            v1_vocab=v1_vocab,
            n_codebooks=n_cb,
            codebook_size=cb_sz,
            prepend_bos=True,
        )
        for s in train_seqs
    ]
    ev_enc = [
        encode_sequence_for_stream(
            s[: model.cfg.max_seq_len - 1],
            stream_mode=sm,
            v1_vocab=v1_vocab,
            n_codebooks=n_cb,
            codebook_size=cb_sz,
            prepend_bos=True,
        )
        for s in eval_seqs
    ]
    n_factors = len(model.cfg.factor_vocab_sizes)

    # Fit per-factor Unigram, Markov-1, Markov-2, Latent-State HMM, Hawkes + continuous dt hazard
    uni_models = [UnigramNull(v_sz).fit([ids[:, f] for ids, _ in tr_enc]) for f, v_sz in enumerate(model.cfg.factor_vocab_sizes)]
    m1_models = [MarkovNull(v_sz, order=1).fit([ids[:, f] for ids, _ in tr_enc]) for f, v_sz in enumerate(model.cfg.factor_vocab_sizes)]
    m2_models = [MarkovNull(v_sz, order=2).fit([ids[:, f] for ids, _ in tr_enc]) for f, v_sz in enumerate(model.cfg.factor_vocab_sizes)]
    hmm_models = [LatentStateHMMNull(v_sz, n_states=3, n_iter=12, seed=seed + f).fit([ids[:, f] for ids, _ in tr_enc]) for f, v_sz in enumerate(model.cfg.factor_vocab_sizes)]
    hawkes_models = [HawkesRenewalNull(v_sz).fit([ids[:, f] for ids, _ in tr_enc], [dts for _, dts in tr_enc]) for f, v_sz in enumerate(model.cfg.factor_vocab_sizes)]
    dt_hazard = ContinuousDtHazard(tau0_s=model.cfg.dt_tau0_s).fit([dts for _, dts in tr_enc])

    gpt_nlls_all: List[np.ndarray] = []
    shuf_nlls_all: List[np.ndarray] = []
    uni_nlls_all: List[np.ndarray] = []
    m1_nlls_all: List[np.ndarray] = []
    m2_nlls_all: List[np.ndarray] = []
    hmm_nlls_all: List[np.ndarray] = []
    hawk_nlls_all: List[np.ndarray] = []
    dt_haz_nlls_all: List[np.ndarray] = []
    hawk_dt_nlls_all: List[np.ndarray] = []
    is_self_bout_all: List[np.ndarray] = []
    motif_seqs_eval: List[List[str]] = []

    for seq, (ids_np, dt_np) in zip(eval_seqs, ev_enc):
        if ids_np.shape[0] < 3:
            continue
        ids_t = torch.from_numpy(ids_np).unsqueeze(0).to(dev)
        dt_t = torch.from_numpy(dt_np).unsqueeze(0).to(dev)
        gpt_surp = model.compute_token_surprisals(ids_t, dt_s=dt_t)["surprisal_nats"][0]  # (L-1,)

        # Within-minute rate-preserving shuffle evaluated under the same WAVE-GPT
        shuf_seq = within_minute_rate_preserving_shuffle(seq[: model.cfg.max_seq_len - 1], rng=rng, bin_s=60.0)
        sh_ids, sh_dt = encode_sequence_for_stream(
            shuf_seq,
            stream_mode=sm,
            v1_vocab=v1_vocab,
            n_codebooks=n_cb,
            codebook_size=cb_sz,
            prepend_bos=True,
        )
        sh_surp = model.compute_token_surprisals(
            torch.from_numpy(sh_ids).unsqueeze(0).to(dev),
            dt_s=torch.from_numpy(sh_dt).unsqueeze(0).to(dev),
        )["surprisal_nats"][0]

        L_m1 = gpt_surp.size
        u_sum = np.zeros(L_m1, dtype=np.float64)
        m1_sum = np.zeros(L_m1, dtype=np.float64)
        m2_sum = np.zeros(L_m1, dtype=np.float64)
        hmm_sum = np.zeros(L_m1, dtype=np.float64)
        hwk_sum = np.zeros(L_m1, dtype=np.float64)
        hwk_tim = np.zeros(L_m1, dtype=np.float64)
        for f in range(n_factors):
            col = ids_np[:, f]
            u_sum += uni_models[f].nll_per_step(col)
            m1_sum += m1_models[f].nll_per_step(col)
            m2_sum += m2_models[f].nll_per_step(col)
            hmm_sum += hmm_models[f].nll_per_step(col)
            hs, ht = hawkes_models[f].nll_per_step(col, dt_np)
            hwk_sum += hs
            if f == 0:
                hwk_tim = ht

        dt_h = dt_hazard.nll_per_event(dt_np)

        # Skip position 0 (BOS -> first event) for transition decomposition
        sl = slice(1, L_m1)
        gpt_nlls_all.append(gpt_surp[sl])
        shuf_nlls_all.append(sh_surp[sl])
        uni_nlls_all.append(u_sum[sl])
        m1_nlls_all.append(m1_sum[sl])
        m2_nlls_all.append(m2_sum[sl])
        hmm_nlls_all.append(hmm_sum[sl])
        hawk_nlls_all.append(hwk_sum[sl])
        dt_haz_nlls_all.append(dt_h[sl])
        hawk_dt_nlls_all.append(hwk_tim[sl])

        # Self-bout mask: same motif_label (or identical shape_fsq) as previous event
        m_labels = [str(ev.get("motif_label", ev.get("token_v2", ""))) for ev in seq[: L_m1]]
        motif_seqs_eval.append(m_labels)
        sb = np.array([m_labels[t] == m_labels[t - 1] for t in range(1, len(m_labels))], dtype=bool)
        is_self_bout_all.append(sb[: gpt_surp[sl].size])

    gpt_v = np.concatenate(gpt_nlls_all)
    shuf_v = np.concatenate(shuf_nlls_all)
    uni_v = np.concatenate(uni_nlls_all)
    m1_v = np.concatenate(m1_nlls_all)
    m2_v = np.concatenate(m2_nlls_all)
    hmm_v = np.concatenate(hmm_nlls_all)
    hawk_v = np.concatenate(hawk_nlls_all)
    dt_h_v = np.concatenate(dt_haz_nlls_all)
    hawk_dt_v = np.concatenate(hawk_dt_nlls_all)
    sb_mask = np.concatenate(is_self_bout_all)
    xm_mask = ~sb_mask

    null_map = {
        "unigram": uni_v,
        "markov_1": m1_v,
        "markov_2": m2_v,
        "within_minute_shuffle": shuf_v,
        "latent_state_hmm": hmm_v,
        "hawkes_renewal": hawk_v,
    }

    overall_cmp = {k: bootstrap_delta_ci(v, gpt_v, n_boot=n_boot, seed=seed) for k, v in null_map.items()}
    self_bout_cmp = {
        k: bootstrap_delta_ci(v[sb_mask], gpt_v[sb_mask], n_boot=n_boot, seed=seed + 1)
        for k, v in null_map.items()
    }
    cross_motif_cmp = {
        k: bootstrap_delta_ci(v[xm_mask], gpt_v[xm_mask], n_boot=n_boot, seed=seed + 2)
        for k, v in null_map.items()
    }

    beats_all_overall = all(c["significant_win"] for c in overall_cmp.values())
    beats_all_cross_motif = all(c["significant_win"] for c in cross_motif_cmp.values())
    beats_self_bout = all(c["significant_win"] for c in self_bout_cmp.values())

    return {
        "gate": "gate2_syntax_null_battle",
        "stream_mode": sm,
        "n_transitions": int(gpt_v.size),
        "n_self_bout": int(np.sum(sb_mask)),
        "n_cross_motif": int(np.sum(xm_mask)),
        "cross_motif_mutual_info_bits": round(compute_cross_motif_mutual_information(motif_seqs_eval), 4),
        "mean_nll_nats": {
            "wave_gpt": round(float(np.mean(gpt_v)), 4),
            "unigram": round(float(np.mean(uni_v)), 4),
            "markov_1": round(float(np.mean(m1_v)), 4),
            "markov_2": round(float(np.mean(m2_v)), 4),
            "within_minute_shuffle": round(float(np.mean(shuf_v)), 4),
            "latent_state_hmm": round(float(np.mean(hmm_v)), 4),
            "hawkes_renewal": round(float(np.mean(hawk_v)), 4),
            "dt_lognormal_hazard": round(float(np.mean(dt_h_v)), 4),
            "hawkes_timing_nll": round(float(np.mean(hawk_dt_v)), 4),
        },
        "delta_nll_vs_nulls_overall": overall_cmp,
        "delta_nll_vs_nulls_self_bout": self_bout_cmp,
        "delta_nll_vs_nulls_cross_motif": cross_motif_cmp,
        "beats_all_nulls_overall": beats_all_overall,
        "beats_all_nulls_self_bout": beats_self_bout,
        "beats_all_nulls_cross_motif": beats_all_cross_motif,
    }


def _ensure_rvq_codes_on_sequences(
    train_seqs: Sequence[Sequence[Dict[str, Any]]],
    eval_seqs: Sequence[Sequence[Dict[str, Any]]],
    raw_codec: Optional[RawRVQCodec] = None,
    clean_codec: Optional[CleanWaveRVQCodec] = None,
    device: str = "cpu",
    seed: int = 42,
) -> None:
    """Attach `rvq_v2b_codes` and `rvq_raw_codes` onto event dicts when not already present.

    If pre-trained codecs from Gate 1 are passed, batch-encodes reconstructed clean waves
    (and site-channeled raw waves if `rvq_raw_codes` are missing) directly on `device`.
    """
    all_evs = [ev for seq in list(train_seqs) + list(eval_seqs) for ev in seq]
    need_v2b = any(ev.get("rvq_v2b_codes") is None for ev in all_evs)
    need_raw = any(ev.get("rvq_raw_codes") is None for ev in all_evs)
    if not (need_v2b or need_raw):
        return

    rng = np.random.default_rng(seed)
    fs = 48000.0
    if clean_codec is None and need_v2b:
        clean_codec = CleanWaveRVQCodec(code_dim=32, n_codebooks=4, codebook_size=64, target_fs=fs, frame_samples=4096)
    if raw_codec is None and need_raw:
        raw_codec = RawRVQCodec(code_dim=32, n_codebooks=4, codebook_size=64, target_fs=fs, frame_samples=4096)

    def _ev_clean_wave(ev: Dict[str, Any]) -> np.ndarray:
        if ev.get("token_v2_fields") is not None:
            return decode_v2_to_wave(ev["token_v2_fields"], fs=fs)[0]
        if isinstance(ev.get("token_v2"), str):
            return decode_v2_to_wave(parse_v2_token(ev["token_v2"]), fs=fs)[0]
        return decode_v2_to_wave(encode_v2_token(ev, dt_s=ev.get("dt_s")), fs=fs)[0]

    # Train codecs briefly if they were freshly instantiated (e.g., synthetic CPU test)
    if need_v2b and clean_codec is not None and not getattr(clean_codec, "_v8_trained", False):
        sample_evs = all_evs[: min(128, len(all_evs))]
        waves_c = [clean_codec.preprocess_waveform(_ev_clean_wave(e), fs_in=fs) for e in sample_evs]
        train_rvq_codec(clean_codec, waves_c, epochs=3, batch_size=16, lr=2e-3, device=device, seed=seed, augment_gain_dc=True)
        setattr(clean_codec, "_v8_trained", True)
    if need_raw and raw_codec is not None and not getattr(raw_codec, "_v8_trained", False):
        sample_evs = all_evs[: min(128, len(all_evs))]
        waves_r = [
            raw_codec.preprocess_waveform(
                _g15_mod._site_acoustic_channel(_ev_clean_wave(e), fs=fs, site_id=str(e.get("site_id", "unknown")), rng=rng),
                fs_in=fs,
            )
            for e in sample_evs
        ]
        train_rvq_codec(raw_codec, waves_r, epochs=3, batch_size=16, lr=2e-3, device=device, seed=seed)
        setattr(raw_codec, "_v8_trained", True)

    dev = torch.device(device)
    bs = 128
    if need_v2b and clean_codec is not None:
        clean_codec.to(dev).eval()
        missing = [ev for ev in all_evs if ev.get("rvq_v2b_codes") is None]
        with torch.no_grad():
            for i in range(0, len(missing), bs):
                batch_evs = missing[i : i + bs]
                arr = np.stack([clean_codec.preprocess_waveform(_ev_clean_wave(e), fs_in=fs) for e in batch_evs], axis=0)
                xt = torch.from_numpy(arr).unsqueeze(1).to(dev)
                codes = clean_codec(xt)["event_codes"].cpu().numpy()
                for e, c_row in zip(batch_evs, codes):
                    e["rvq_v2b_codes"] = [int(v) for v in c_row]

    if need_raw and raw_codec is not None:
        raw_codec.to(dev).eval()
        missing = [ev for ev in all_evs if ev.get("rvq_raw_codes") is None]
        with torch.no_grad():
            for i in range(0, len(missing), bs):
                batch_evs = missing[i : i + bs]
                arr = np.stack(
                    [
                        raw_codec.preprocess_waveform(
                            _g15_mod._site_acoustic_channel(
                                _ev_clean_wave(e), fs=fs, site_id=str(e.get("site_id", "unknown")), rng=rng
                            ),
                            fs_in=fs,
                        )
                        for e in batch_evs
                    ],
                    axis=0,
                )
                xt = torch.from_numpy(arr).unsqueeze(1).to(dev)
                codes = raw_codec(xt)["event_codes"].cpu().numpy()
                for e, c_row in zip(batch_evs, codes):
                    e["rvq_raw_codes"] = [int(v) for v in c_row]


def run_gate2_4way_ablation(
    train_seqs: Sequence[Sequence[Dict[str, Any]]],
    eval_seqs: Sequence[Sequence[Dict[str, Any]]],
    preset: str = "compact_3m",
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    device: str = "cpu",
    n_boot: int = 400,
    seed: int = 42,
    raw_codec: Optional[RawRVQCodec] = None,
    clean_codec: Optional[CleanWaveRVQCodec] = None,
    max_seq_len: int = 512,
    openwhistle_max_share: float = 0.15,
) -> Dict[str, Any]:
    """Matched 4-way Gate 2 LOSO ablation (`raw_rvq`, `v1`, `v2`, `v2b`) trained on the
    EXACT same train/LOSO split with `preset` (default `compact_3m`), each scored against
    its own Unigram / Markov-1 / Markov-2 / Shuffle / HMM / Hawkes nulls.
    """
    t0 = time.time()
    _ensure_rvq_codes_on_sequences(
        train_seqs, eval_seqs, raw_codec=raw_codec, clean_codec=clean_codec, device=device, seed=seed
    )
    v1_vocab = WaveTokenV1Vocab(max_vocab_size=512).fit(train_seqs)

    per_mode: Dict[str, Any] = {}
    comparison_table: Dict[str, Any] = {}

    for mode in ("raw_rvq", "v1", "v2", "v2b"):
        cfg = WaveGPTConfig.from_preset(
            preset=preset,
            stream_mode=mode,
            v1_vocab_size=v1_vocab.vocab_size,
            rvq_n_codebooks=4,
            rvq_codebook_size=64,
            max_seq_len=max_seq_len,
        )
        mdl, tr_info = train_wave_gpt_loso(
            train_seqs=train_seqs,
            cfg=cfg,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=seed,
            openwhistle_max_share=openwhistle_max_share,
            v1_vocab=v1_vocab if mode == "v1" else None,
        )
        g2 = run_gate2_null_battle(
            mdl,
            train_seqs,
            eval_seqs,
            device=device,
            n_boot=n_boot,
            seed=seed,
            v1_vocab=v1_vocab if mode == "v1" else None,
        )
        per_mode[mode] = {
            "config": cfg.to_dict(),
            "training": tr_info,
            "gate2_null_battle": g2,
        }
        comparison_table[mode] = {
            "n_params": tr_info["n_params"],
            "wave_gpt_nll": g2["mean_nll_nats"]["wave_gpt"],
            "markov_1_nll": g2["mean_nll_nats"]["markov_1"],
            "markov_2_nll": g2["mean_nll_nats"]["markov_2"],
            "latent_state_hmm_nll": g2["mean_nll_nats"]["latent_state_hmm"],
            "delta_vs_hmm_overall": g2["delta_nll_vs_nulls_overall"]["latent_state_hmm"],
            "delta_vs_hmm_self_bout": g2["delta_nll_vs_nulls_self_bout"]["latent_state_hmm"],
            "delta_vs_hmm_cross_motif": g2["delta_nll_vs_nulls_cross_motif"]["latent_state_hmm"],
            "delta_vs_markov1_overall": g2["delta_nll_vs_nulls_overall"]["markov_1"],
            "beats_all_nulls_overall": g2["beats_all_nulls_overall"],
            "beats_all_nulls_self_bout": g2["beats_all_nulls_self_bout"],
            "beats_all_nulls_cross_motif": g2["beats_all_nulls_cross_motif"],
        }
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "gate": "gate2_4way_ablation_loso",
        "preset": preset,
        "n_train_sequences": len(train_seqs),
        "n_eval_sequences": len(eval_seqs),
        "v1_vocab_size": v1_vocab.vocab_size,
        "comparison_table": comparison_table,
        "modes": per_mode,
        "runtime_s": round(time.time() - t0, 2),
    }


def run_indomain_megaptera_control(
    humpback_seqs: Sequence[Sequence[Dict[str, Any]]],
    preset: str = "compact_3m",
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    device: str = "cpu",
    n_boot: int = 400,
    seed: int = 42,
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    """Positive syntax control: train an IN-DOMAIN `compact_3m` WaveGPT strictly on
    *Megaptera novaeangliae* humpback song encounters (chronological held-out encounter split)
    and evaluate against all 6 nulls decomposed into `self_bout` vs `cross_motif`.
    """
    t0 = time.time()
    valid_seqs = [list(s) for s in humpback_seqs if len(s) >= 8]
    if len(valid_seqs) < 3:
        return {
            "control": "indomain_megaptera_humpback_song",
            "status": "insufficient_encounters",
            "n_encounters": len(valid_seqs),
            "n_total_events": sum(len(s) for s in valid_seqs),
        }

    n_eval = max(1, int(round(0.20 * len(valid_seqs))))
    if len(valid_seqs) - n_eval < 2:
        n_eval = 1
    tr_seqs = valid_seqs[:-n_eval]
    ev_seqs = valid_seqs[-n_eval:]

    cfg = WaveGPTConfig.from_preset(preset=preset, stream_mode="v2", max_seq_len=max_seq_len)
    mdl, tr_info = train_wave_gpt_loso(
        train_seqs=tr_seqs,
        cfg=cfg,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        seed=seed,
        openwhistle_max_share=1.0,
    )
    g2 = run_gate2_null_battle(mdl, tr_seqs, ev_seqs, device=device, n_boot=n_boot, seed=seed)
    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "control": "indomain_megaptera_humpback_song",
        "status": "ok",
        "preset": preset,
        "n_total_events": sum(len(s) for s in valid_seqs),
        "n_train_encounters": len(tr_seqs),
        "n_eval_encounters": len(ev_seqs),
        "n_train_events": sum(len(s) for s in tr_seqs),
        "n_eval_events": sum(len(s) for s in ev_seqs),
        "config": cfg.to_dict(),
        "training": tr_info,
        "gate2_null_battle": g2,
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Gate 3: Blind Zero-Shot Motif Discovery + Minute-5 Noise-Injection Thinning Null
# ---------------------------------------------------------------------------

def run_minute5_thinning_null(
    model: WaveGPT,
    quiet_events: Sequence[Dict[str, Any]],
    boat_masking_db: float = 23.0,
    snr_detection_floor_db: float = 10.0,
    n_trials: int = 20,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Minute-5 Noise-Injection Thinning Null:
    Simulates +23 dB motorboat masking on quiet Minute-2 events by censoring faint calls
    (whose SNR drops below `snr_detection_floor_db` under boat masking), truncating surviving
    contours slightly, and recomputing inter-call gaps `dt_s` before measuring `WAVE-GPT`
    surprisal shift. Tests whether Minute-5 surprisal could be a detector-thinning artifact.
    """
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    model.eval()
    if len(quiet_events) < 6:
        return {"n_trials": 0, "null_surprisal_shift_p95": 0.0, "null_surprisal_shift_mean": 0.0}

    # Baseline surprisal on unthinned quiet segment
    q_ids, q_dt = DEFAULT_V2_VOCAB.encode_sequence(quiet_events[: model.cfg.max_seq_len - 1], prepend_bos=True)
    base_surp = model.compute_token_surprisals(
        torch.from_numpy(q_ids).unsqueeze(0).to(dev),
        dt_s=torch.from_numpy(q_dt).unsqueeze(0).to(dev),
    )["surprisal_nats"][0]
    base_mean = float(np.mean(base_surp[1:])) if base_surp.size > 1 else float(np.mean(base_surp))

    shifts: List[float] = []
    retention_rates: List[float] = []
    # Effective SNR loss scales with boat masking; preserve realistic stochastic survival curve
    effective_penalty_db = 0.35 * float(boat_masking_db)

    for _ in range(n_trials):
        thinned: List[Dict[str, Any]] = []
        prev_t1: Optional[float] = None
        for ev in quiet_events:
            snr = float(ev.get("snr_db", 18.0))
            eff_snr = snr - effective_penalty_db + float(rng.normal(0.0, 2.0))
            if eff_snr < snr_detection_floor_db:
                continue
            ev_c = dict(ev)
            dt_new = (float(ev_c.get("t0", 0.0)) - prev_t1) if prev_t1 is not None else None
            ev_c["dt_s"] = round(float(dt_new), 5) if dt_new is not None else None
            # Re-encode token with updated post-thinning gap `dt_new`
            tok_new = encode_v2_token(ev_c, dt_s=dt_new)
            ev_c["token_v2"] = tok_new.to_string()
            ev_c["token_v2_fields"] = tok_new.to_dict()
            prev_t1 = float(ev_c.get("t1", float(ev_c.get("t0", 0.0)) + float(ev_c.get("dur_s", 0.3))))
            thinned.append(ev_c)

        retention_rates.append(len(thinned) / max(len(quiet_events), 1))
        if len(thinned) < 3:
            continue
        t_ids, t_dt = DEFAULT_V2_VOCAB.encode_sequence(thinned[: model.cfg.max_seq_len - 1], prepend_bos=True)
        t_surp = model.compute_token_surprisals(
            torch.from_numpy(t_ids).unsqueeze(0).to(dev),
            dt_s=torch.from_numpy(t_dt).unsqueeze(0).to(dev),
        )["surprisal_nats"][0]
        t_mean = float(np.mean(t_surp[1:])) if t_surp.size > 1 else float(np.mean(t_surp))
        shifts.append(t_mean - base_mean)

    return {
        "n_trials": len(shifts),
        "boat_masking_db": float(boat_masking_db),
        "baseline_quiet_surprisal_nats": round(base_mean, 4),
        "mean_retention_rate": round(float(np.mean(retention_rates)), 4),
        "null_surprisal_shift_mean": round(float(np.mean(shifts)) if shifts else 0.0, 4),
        "null_surprisal_shift_p95": round(float(np.percentile(shifts, 95)) if shifts else 0.0, 4),
    }


def _extract_direct_v2_fsq_features(events: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Extract direct `WAVE-Token v2` FSQ contour-space feature vectors for unsupervised clustering."""
    rows: List[np.ndarray] = []
    for ev in events:
        if ev.get("feature_vec") is not None and len(ev["feature_vec"]) >= 4:
            vec = np.asarray(ev["feature_vec"], dtype=np.float64)
        elif ev.get("contour_f") is not None and len(ev["contour_f"]) >= 2:
            tok2 = encode_v2_token(ev, dt_s=ev.get("dt_s"))
            vec = np.asarray(tok2.feature_vec, dtype=np.float64)
        else:
            f_ids = DEFAULT_V2_VOCAB.encode_event(ev)
            # [cls_phys, log_f0_med, dur_bin, shape_fsq_0..3, timbre_pulse]
            vec = np.array(
                [
                    float(f_ids[0]),
                    float(f_ids[2]),
                    float(f_ids[3]),
                    float(f_ids[4]),
                    float(f_ids[5]),
                    float(f_ids[6]),
                    float(f_ids[7]),
                    float(f_ids[8]),
                ],
                dtype=np.float64,
            )
        rows.append(np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0))
    # Align dimensions if mixed lengths appear
    dim = max(r.size for r in rows)
    mat = np.zeros((len(rows), dim), dtype=np.float64)
    for i, r in enumerate(rows):
        mat[i, : r.size] = r
    return mat


def _cluster_ari_and_purity(
    X: np.ndarray,
    labels: Sequence[str],
    k_clusters: int,
    seed: int = 42,
) -> Tuple[float, float]:
    Xs = StandardScaler().fit_transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
    km = KMeans(n_clusters=k_clusters, n_init=10, random_state=seed)
    preds = km.fit_predict(Xs)
    ari = float(adjusted_rand_score(labels, preds))
    purity_hits = 0
    for c in range(k_clusters):
        c_lbls = [labels[i] for i in range(len(labels)) if preds[i] == c]
        if c_lbls:
            purity_hits += Counter(c_lbls).most_common(1)[0][1]
    purity = float(purity_hits / max(len(labels), 1))
    return ari, purity


def run_gate3_unseen_002_audit(
    model: WaveGPT,
    unseen_events: Sequence[Dict[str, Any]],
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Gate 3: Blind zero-shot motif ARI/purity (BOTH WaveGPT hidden-state AND direct v2 FSQ
    contour-space) + Minute-5 surprisal vs Thinning Null on unseen 002.wav.
    """
    dev = torch.device(device)
    model.eval()
    seq = list(unseen_events[: model.cfg.max_seq_len - 1])
    ids_np, dt_np = DEFAULT_V2_VOCAB.encode_sequence(seq, prepend_bos=True)
    res = model.compute_token_surprisals(
        torch.from_numpy(ids_np).unsqueeze(0).to(dev),
        dt_s=torch.from_numpy(dt_np).unsqueeze(0).to(dev),
        return_hidden=True,
    )
    surp = res["surprisal_nats"][0]  # (L-1,)
    hidden = res["hidden"][0]        # (L-1, d_model)

    # Zero-shot unsupervised motif discovery:
    #   (a) WaveGPT frozen hidden-state KMeans
    #   (b) Direct v2 FSQ contour-space KMeans
    labels = [str(ev.get("motif_label", "unknown")) for ev in seq]
    uniq_lbl = sorted(set(labels))
    k_clusters = max(2, min(len(uniq_lbl), len(seq) // 2))
    ari, purity = _cluster_ari_and_purity(hidden, labels, k_clusters=k_clusters, seed=seed)
    fsq_feats = _extract_direct_v2_fsq_features(seq)
    fsq_ari, fsq_purity = _cluster_ari_and_purity(fsq_feats, labels, k_clusters=k_clusters, seed=seed)

    # Minute-5 (270-359 s) vs Quiet baseline (60-180 s) surprisal shift
    t0s = np.array([float(ev.get("t0", i * 2.0)) for i, ev in enumerate(seq)], dtype=np.float64)
    quiet_mask = (t0s >= 60.0) & (t0s <= 180.0)
    min5_mask = (t0s >= 270.0) & (t0s <= 359.0)
    if np.sum(quiet_mask) < 5:
        quiet_mask = np.arange(len(seq)) < len(seq) // 3
    if np.sum(min5_mask) < 5:
        min5_mask = (np.arange(len(seq)) >= len(seq) // 2) & (np.arange(len(seq)) < (3 * len(seq)) // 4)

    quiet_surp = float(np.mean(surp[quiet_mask]))
    min5_surp = float(np.mean(surp[min5_mask]))
    real_shift = min5_surp - quiet_surp

    quiet_events = [seq[i] for i in range(len(seq)) if quiet_mask[i]]
    thinning_null = run_minute5_thinning_null(model, quiet_events, device=device, seed=seed)
    exceeds_thinning_null = bool(real_shift > float(thinning_null["null_surprisal_shift_p95"]))

    return {
        "gate": "gate3_unseen_002_zero_shot_and_minute5_thinning",
        "n_events": len(seq),
        "zero_shot_motif_ari": round(ari, 4),
        "zero_shot_motif_purity": round(purity, 4),
        "hidden_state_motif_ari": round(ari, 4),
        "hidden_state_motif_purity": round(purity, 4),
        "direct_v2_fsq_motif_ari": round(fsq_ari, 4),
        "direct_v2_fsq_motif_purity": round(fsq_purity, 4),
        "quiet_baseline_surprisal_nats": round(quiet_surp, 4),
        "minute5_surprisal_nats": round(min5_surp, 4),
        "real_minute5_surprisal_shift_nats": round(real_shift, 4),
        "minute5_noise_injection_thinning_null": thinning_null,
        "exceeds_thinning_null_p95": exceeds_thinning_null,
    }


# ---------------------------------------------------------------------------
# Gate 4: 4-Ch Drift-Corrected Bearing Split (|dtheta| > 15 deg vs <= 10 deg)
# ---------------------------------------------------------------------------

def _angular_diff_deg(a_deg: float, b_deg: float) -> float:
    return float(abs(((a_deg - b_deg) + 180.0) % 360.0 - 180.0))


def run_gate4_bearing_split(
    model: WaveGPT,
    events_4ch: Sequence[Dict[str, Any]],
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Gate 4: Split successive calls by drift-corrected 4-ch bearing separation
    (|dtheta| > 15 deg distinct-caller exchange vs |dtheta| <= 10 deg same-sector solo bout)
    using `wave_audit.depth_multipath.solve_plane_wave_bearing` whenever raw `t6_ms` TDOAs
    are provided (or directly from drift-corrected `azimuth_deg`).
    """
    dev = torch.device(device)
    model.eval()
    seq = list(events_4ch[: model.cfg.max_seq_len - 1])
    P_xy = rectangle_positions()[:, :2]

    az_list: List[Optional[float]] = []
    for ev in seq:
        if ev.get("t6_ms") is not None:
            a_ms = t6_to_arrivals(np.asarray(ev["t6_ms"], dtype=np.float64))
            sol = solve_plane_wave_bearing(P_xy, a_ms)
            az_list.append(float(sol["az_deg"]))
        elif ev.get("azimuth_deg") is not None:
            az_list.append(float(ev["azimuth_deg"]))
        else:
            az_list.append(None)

    ids_np, dt_np = DEFAULT_V2_VOCAB.encode_sequence(seq, prepend_bos=True)
    surp = model.compute_token_surprisals(
        torch.from_numpy(ids_np).unsqueeze(0).to(dev),
        dt_s=torch.from_numpy(dt_np).unsqueeze(0).to(dev),
    )["surprisal_nats"][0]

    distinct_caller_nll: List[float] = []
    same_sector_nll: List[float] = []
    for i in range(1, len(seq)):
        if az_list[i] is None or az_list[i - 1] is None:
            continue
        dtheta = _angular_diff_deg(float(az_list[i]), float(az_list[i - 1]))
        if dtheta > 15.0:
            distinct_caller_nll.append(float(surp[i]))
        elif dtheta <= 10.0:
            same_sector_nll.append(float(surp[i]))

    med_dist, lo_dist, hi_dist = bootstrap_median_ci(distinct_caller_nll, n_boot=400, seed=seed)
    med_same, lo_same, hi_same = bootstrap_median_ci(same_sector_nll, n_boot=400, seed=seed + 1)

    mwu_p: Optional[float] = None
    if len(distinct_caller_nll) >= 3 and len(same_sector_nll) >= 3:
        _, pval = stats.mannwhitneyu(distinct_caller_nll, same_sector_nll, alternative="two-sided")
        mwu_p = round(float(pval), 6)

    return {
        "gate": "gate4_4ch_bearing_split",
        "n_distinct_caller_gt15deg": len(distinct_caller_nll),
        "n_same_sector_le10deg": len(same_sector_nll),
        "distinct_caller_nll_median_ci95": [med_dist, lo_dist, hi_dist],
        "same_sector_nll_median_ci95": [med_same, lo_same, hi_same],
        "mann_whitney_p": mwu_p,
        "separates_exchange_vs_solo": bool(mwu_p is not None and mwu_p < 0.05),
    }


# ---------------------------------------------------------------------------
# Gate 6: Honest Bounded / Negative Verdict Aggregator
# ---------------------------------------------------------------------------

def build_gate6_honest_verdict(
    track: str,
    gate1: Dict[str, Any],
    gate2: Dict[str, Any],
    gate3: Dict[str, Any],
    gate4: Dict[str, Any],
) -> Dict[str, Any]:
    """Gate 6: Transparently synthesize an honest bounded or negative scientific verdict."""
    g2_cross = bool(gate2.get("beats_all_nulls_cross_motif", False))
    g2_self = bool(gate2.get("beats_all_nulls_self_bout", False))
    g3_thin = bool(gate3.get("exceeds_thinning_null_p95", False))
    g4_sep = bool(gate4.get("separates_exchange_vs_solo", False))

    if g2_cross and g3_thin:
        verdict = "PASS_CROSS_MOTIF_STRUCTURE"
        summary = (
            "WAVE-GPT outperforms all nulls (including latent-state HMM & Hawkes renewal) "
            "on cross-motif transitions AND Minute-5 surprisal exceeds the Noise-Injection Thinning Null."
        )
    elif g2_self and not g2_cross:
        verdict = "BOUNDED_SELF_BOUT_ONLY"
        summary = (
            "Honest bounded finding: WAVE-GPT beats nulls on signature-whistle self-bout persistence "
            "but does NOT significantly exceed Markov/HMM/Hawkes nulls on cross-motif transitions."
        )
    else:
        verdict = "NULL_MARKOV_HMM_SUFFICIENT"
        summary = (
            "Honest negative finding: Markov / latent-state HMM / Hawkes renewal or detector-thinning "
            "nulls explain the observed sequence statistics; publish transparently without syntax claims."
        )

    return {
        "gate": "gate6_honest_verdict",
        "track": track,
        "verdict": verdict,
        "summary": summary,
        "checklist": {
            "gate2_beats_all_nulls_overall": bool(gate2.get("beats_all_nulls_overall", False)),
            "gate2_beats_all_nulls_self_bout": g2_self,
            "gate2_beats_all_nulls_cross_motif": g2_cross,
            "gate3_exceeds_minute5_thinning_null": g3_thin,
            "gate4_separates_bearing_exchange_vs_solo": g4_sep,
        },
        "gate1_hidden_site_acc": gate1.get("site_probe", {}).get("linear_acc"),
        "gate1_hidden_bio_utility_acc": gate1.get("bio_utility_probe", {}).get("linear_acc"),
    }


# ---------------------------------------------------------------------------
# End-to-End Runner & CLI
# ---------------------------------------------------------------------------

def load_jsonl_encounters(
    jsonl_paths: Sequence[str],
    track: str,
    held_out_sites: Sequence[str] = (),
    eval_only: bool = False,
) -> List[List[Dict[str, Any]]]:
    """Load JSONL token streams while enforcing dual-track split & provenance policy."""
    encounters: List[List[Dict[str, Any]]] = []
    for p in jsonl_paths:
        recs: List[Dict[str, Any]] = []
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                enforce_track_split_policy(
                    path_or_uri=p,
                    corpus=str(rec.get("corpus", "")),
                    license_str=str(rec.get("license", "")),
                    track=track,
                    eval_only=eval_only,
                    held_out_sites=held_out_sites,
                )
                recs.append(rec)
        if recs:
            encounters.append(recs)
    return encounters


def run_full_v8_pipeline(
    track: str = "open",
    preset: str = "cpu",
    stream_mode: str = "v2",
    out_dir: str = os.path.join(_PROJ, "v8_out"),
    train_jsonl: Sequence[str] = (),
    eval_jsonl: Sequence[str] = (),
    unseen_002_jsonl: Optional[str] = None,
    held_out_sites: Sequence[str] = ("Garraf_2024",),
    epochs: int = 20,
    n_boot: int = 400,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute full dual-track LOSO training + Gates 1, 2, 3, 4, and 6 and save JSON receipt."""
    t_start = time.time()
    track_dir = resolve_track_output_dir(out_dir, track=track)
    license_tier = "apache2_open" if track == "open" else "research_non_commercial_only"
    model_family = "v8_open" if track == "open" else "v8_research"

    if train_jsonl:
        train_seqs = load_jsonl_encounters(train_jsonl, track=track, held_out_sites=held_out_sites, eval_only=False)
        eval_seqs = load_jsonl_encounters(eval_jsonl, track=track, held_out_sites=(), eval_only=True) if eval_jsonl else train_seqs[-2:]
        unseen_002 = (
            load_jsonl_encounters([unseen_002_jsonl], track=track, held_out_sites=(), eval_only=True)[0]
            if unseen_002_jsonl
            else eval_seqs[0]
        )
        source_mode = "jsonl_streams"
    else:
        train_seqs, eval_seqs, unseen_002 = build_synthetic_loso_encounters(
            n_train_encounters=18, seq_len=48, seed=seed
        )
        source_mode = "synthetic_loso_benchmark"

    cfg = WaveGPTConfig.from_preset(preset=preset, stream_mode=stream_mode)
    model, train_info = train_wave_gpt_loso(
        train_seqs=train_seqs, cfg=cfg, epochs=epochs, batch_size=8, lr=2e-3, device=device, seed=seed
    )

    gate1 = run_gate1_transformer_hidden_probes(model, train_seqs[:6] + eval_seqs, device=device, seed=seed)
    gate2 = run_gate2_null_battle(model, train_seqs, eval_seqs, device=device, n_boot=n_boot, seed=seed)
    gate3 = run_gate3_unseen_002_audit(model, unseen_002, device=device, seed=seed)
    gate4 = run_gate4_bearing_split(model, unseen_002, device=device, seed=seed)
    gate6 = build_gate6_honest_verdict(track=track, gate1=gate1, gate2=gate2, gate3=gate3, gate4=gate4)

    ckpt_path = os.path.join(track_dir, f"wave_gpt_{model_family}_{preset}.pt")
    torch.save(
        {
            "model_family": model_family,
            "track": track,
            "license_tier": license_tier,
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    receipt = {
        "schema": "wave_audit_v8_gates2346_v1",
        "track": track,
        "model_family": model_family,
        "license_tier": license_tier,
        "output_dir": track_dir,
        "checkpoint_path": ckpt_path,
        "source_mode": source_mode,
        "held_out_sites": list(held_out_sites),
        "config": cfg.to_dict(),
        "training": train_info,
        "gate1_transformer_hidden": gate1,
        "gate2_null_battle": gate2,
        "gate3_unseen_002": gate3,
        "gate4_bearing_split": gate4,
        "gate6_verdict": gate6,
        "runtime_s": round(time.time() - t_start, 2),
    }

    receipt_path = os.path.join(track_dir, f"v8_{track}_gates2346_receipt.json")
    with open(receipt_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(receipt, fh, indent=2)
    receipt["receipt_path"] = receipt_path
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WAVE-AUDIT v8 Dual-Track LOSO Training & Gates 1-4, 6 Falsification Suite"
    )
    parser.add_argument("--track", choices=("open", "research"), default="open", help="Release track: open (Apache-2.0) or research (non-commercial).")
    parser.add_argument("--preset", type=str, default="cpu", help="WAVE-GPT preset: cpu | base_12m | large_28m.")
    parser.add_argument("--stream-mode", choices=("v2", "v1", "v2b", "raw_rvq"), default="v2")
    parser.add_argument("--train-jsonl", nargs="*", default=(), help="Training JSONL token stream paths.")
    parser.add_argument("--eval-jsonl", nargs="*", default=(), help="Held-out LOSO evaluation JSONL paths.")
    parser.add_argument("--unseen-002-jsonl", type=str, default=None, help="Sealed unseen Ambracia 002.wav JSONL path.")
    parser.add_argument("--held-out-sites", nargs="*", default=("Garraf_2024",), help="LOSO held-out sites blocked from training.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=400)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=os.path.join(_PROJ, "v8_out"))
    args = parser.parse_args(argv)

    receipt = run_full_v8_pipeline(
        track=args.track,
        preset=args.preset,
        stream_mode=args.stream_mode,
        out_dir=args.out_dir,
        train_jsonl=args.train_jsonl,
        eval_jsonl=args.eval_jsonl,
        unseen_002_jsonl=args.unseen_002_jsonl,
        held_out_sites=args.held_out_sites,
        epochs=args.epochs,
        n_boot=args.n_boot,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
