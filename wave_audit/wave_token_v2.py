"""WAVE-Token v2: Factored Physics + Finite Scalar Quantization (FSQ) Tokenizer,
Deterministic C^2 Spline Wave Synthesis, and Fair Gate 1 Resampled PCEN Baseline.

Schema (7 factors, NO GUILD token, f_rep masked to R0 when physics_class == 'tonal'):
    [CLS_PHYS | TIMING_BIN | LOG_F0_MED | DUR_BIN | SHAPE_FSQ_1..4 | TIMBRE_PULSE_TOKEN | OVERLAP_FLAG]

Example token string:
    <TON|T2|F09|D4|S2-3-2-1|R0_H2_B0|OV0>

Design goals (v8):
  1. Remove v7 `WAVE-Token v1` leakage:
       - Drop `GUILD` (prevents `taxon.py` songbird misrouting on pelagic Tursiops).
       - Mask `f_rep` strictly to `R0` whenever `physics_class == "tonal"` (prevents
         background snapping-shrimp / click autocorrelation leaking into whistle tokens).
  2. Fix v7 hard-bin clutter instability (30.0% exact match under +3 dB clutter):
       - Separate absolute pitch register (`LOG_F0_MED`) from relative semitone contour
         shape (`12 * log2(f0(u) / f_med)`), making `SHAPE_FSQ_1..4` strictly shift-invariant.
       - Project smoothed C^2 cubic spline semitone contours onto 4 orthonormal Legendre
         shape modes (slope, curvature, inflection, quartic) and quantize via Finite Scalar
         Quantization (FSQ, Mentzer et al. 2023).
  3. Deterministic zero-hallucination wave synthesis (`decode_v2_to_wave`):
       - Reconstructs C^2 cubic spline f0(t) and synthesizes clean phase-continuous audio
         for tonal, periodic_pulse, and impulse tokens.
  4. Fair Gate 1 raw-audio baseline (`extract_fair_raw_pcen_embedding`):
       - Fixes v7's `fs_enc` and +-0.25 s padding bugs by resampling to a common `target_fs`
         BEFORE filterbank extraction, cropping strictly to `[t0, t1]`, and applying PCEN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Constants & Quantization Grids
# ---------------------------------------------------------------------------

CLS_MAP: Dict[str, str] = {
    "tonal": "TON",
    "periodic_pulse": "PUL",
    "impulse": "IMP",
    "click_train": "CLK",
    "terminal_buzz": "BZZ",
}
CLS_INV: Dict[str, str] = {v: k for k, v in CLS_MAP.items()}

# Timing gap bins on inter-call gap dt = t0_i - t1_{i-1} (seconds)
TIMING_EDGES_S: Tuple[float, ...] = (0.08, 0.30, 1.00, 3.50, 15.0)
TIMING_LABELS: Tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4", "T5")

# LOG_F0_MED: 16 uniform bins in log2(f_hz) spanning 31.25 Hz .. 128 kHz (0.75 octaves/bin)
LOG_F0_MIN_HZ: float = 31.25   # log2 = 4.9658
LOG_F0_MAX_HZ: float = 128000.0
LOG_F0_N_BINS: int = 16

# DUR_BIN: 8 uniform bins in log2(dur_s) spanning 8 ms .. 6.0 s
DUR_MIN_S: float = 0.008
DUR_MAX_S: float = 6.0
DUR_N_BINS: int = 8

# FSQ levels for the 4 orthonormal semitone-shape Legendre modes:
#   mode 1: linear slope (rising/falling sweep)
#   mode 2: quadratic curvature (arch / valley)
#   mode 3: cubic inflection (S-curve)
#   mode 4: quartic multi-inflection (hump/spike)
# Total shape vocabulary = 5 * 5 * 5 * 3 = 375 codes.
FSQ_LEVELS: Tuple[int, int, int, int] = (5, 5, 5, 3)
# Characteristic scale (in semitones) for tanh compression of each Legendre mode
FSQ_SCALES_ST: Tuple[float, float, float, float] = (8.0, 5.0, 3.5, 2.5)
N_SPLINE_KNOTS: int = 8
N_EVAL_GRID: int = 64

# Pass 4 (`v2_poly`) Harmonic Brightness & Polyphonic Track Quantization Grids
HARM_BIN_LABELS: Tuple[str, ...] = ("H0", "H1", "H2", "H3")
MAX_VOICE_SLOTS: int = 4
VOICE_SLOT_LABELS: Tuple[str, ...] = ("V0", "V1", "V2", "V3")
OVERLAP_MS_EDGES: Tuple[float, ...] = (0.0, 50.0, 150.0, 400.0)
OVERLAP_MS_LABELS: Tuple[str, ...] = ("OM0", "OM1", "OM2", "OM3", "OM4")
OVERLAP_MS_REP_VALUES: Tuple[float, ...] = (0.0, 25.0, 100.0, 275.0, 600.0)
_TIMING_REP_GAP_S: Dict[str, float] = {
    "T_INIT": 0.0,
    "OVL": 0.0,
    "T0": 0.04,
    "T1": 0.16,
    "T2": 0.45,
    "T3": 1.20,
    "T4": 2.50,
    "T5": 4.00,
}


# ---------------------------------------------------------------------------
# Orthonormal Legendre Shape Basis on u in [0, 1]
# ---------------------------------------------------------------------------

def _legendre_basis(n_pts: int = N_EVAL_GRID) -> np.ndarray:
    """Return (4, n_pts) orthonormal discrete Legendre polynomial basis (degrees 1..4)
    over x = 2u - 1 in [-1, 1], with zero mean and unit RMS norm per mode.
    """
    x = np.linspace(-1.0, 1.0, n_pts, dtype=np.float64)
    p1 = x
    p2 = 0.5 * (3.0 * x ** 2 - 1.0)
    p3 = 0.5 * (5.0 * x ** 3 - 3.0 * x)
    p4 = 0.125 * (35.0 * x ** 4 - 30.0 * x ** 2 + 3.0)
    B = np.stack([p1, p2, p3, p4], axis=0)
    # Gram-Schmidt orthonormalization on the discrete grid (RMS = 1 -> dot(b_i, b_j)/n = delta_ij)
    Q = np.zeros_like(B)
    for k in range(B.shape[0]):
        v = B[k] - np.mean(B[k])
        for j in range(k):
            v = v - np.dot(v, Q[j]) / max(float(np.dot(Q[j], Q[j])), 1e-12) * Q[j]
        rms = math.sqrt(float(np.mean(v * v)) + 1e-12)
        Q[k] = v / rms
    return Q


_BASIS_GRID = _legendre_basis(N_EVAL_GRID)
_U_GRID = np.linspace(0.0, 1.0, N_EVAL_GRID, dtype=np.float64)
_U_KNOTS = np.linspace(0.0, 1.0, N_SPLINE_KNOTS, dtype=np.float64)


# ---------------------------------------------------------------------------
# Finite Scalar Quantization (FSQ) Primitives
# ---------------------------------------------------------------------------

def fsq_quantize(
    coeffs: Sequence[float],
    levels: Tuple[int, ...] = FSQ_LEVELS,
    scales: Tuple[float, ...] = FSQ_SCALES_ST,
) -> Tuple[Tuple[int, ...], np.ndarray]:
    """Apply Finite Scalar Quantization to continuous shape coefficients.

    Each coefficient c_k is smoothly bounded via z_k = tanh(c_k / scale_k) in (-1, 1),
    mapped to integer code q_k in {0, ..., L_k - 1}, and dequantized to
    z_hat_k in [-1, 1] at the exact FSQ grid point.
    """
    codes: List[int] = []
    z_hat = np.zeros(len(levels), dtype=np.float64)
    for k, (L, sc) in enumerate(zip(levels, scales)):
        c = float(coeffs[k]) if k < len(coeffs) else 0.0
        z = math.tanh(c / max(sc, 1e-6))  # (-1, 1)
        half = (L - 1) / 2.0
        # Map [-1, 1] -> [0, L-1] with nearest-integer rounding
        u = (z + 1.0) * half
        q = int(np.clip(round(u), 0, L - 1))
        codes.append(q)
        z_hat[k] = (q / max(half, 1e-6)) - 1.0
    return tuple(codes), z_hat


def fsq_dequantize(
    codes: Sequence[int],
    levels: Tuple[int, ...] = FSQ_LEVELS,
    scales: Tuple[float, ...] = FSQ_SCALES_ST,
) -> np.ndarray:
    """Invert FSQ integer codes back to continuous semitone Legendre coefficients."""
    out = np.zeros(len(levels), dtype=np.float64)
    for k, (L, sc) in enumerate(zip(levels, scales)):
        q = int(np.clip(codes[k], 0, L - 1)) if k < len(codes) else (L // 2)
        half = (L - 1) / 2.0
        z_hat = (q / max(half, 1e-6)) - 1.0
        # Clamp strictly inside (-1, 1) before atanh so endpoint codes remain finite
        z_safe = float(np.clip(z_hat * 0.92, -0.96, 0.96))
        out[k] = sc * math.atanh(z_safe)
    return out


# ---------------------------------------------------------------------------
# Scalar Quantizers (LOG_F0_MED, DUR_BIN, TIMING_BIN, TIMBRE_PULSE)
# ---------------------------------------------------------------------------

def _quantize_log2(val: float, vmin: float, vmax: float, n_bins: int) -> int:
    lv = math.log2(max(float(val), 1e-6))
    lo = math.log2(vmin)
    hi = math.log2(vmax)
    u = (lv - lo) / max(hi - lo, 1e-9)
    return int(np.clip(round(u * (n_bins - 1)), 0, n_bins - 1))


def _dequantize_log2(idx: int, vmin: float, vmax: float, n_bins: int) -> float:
    lo = math.log2(vmin)
    hi = math.log2(vmax)
    u = float(np.clip(idx, 0, n_bins - 1)) / max(n_bins - 1, 1)
    return float(2.0 ** (lo + u * (hi - lo)))


def quantize_log_f0_med(f_med_hz: float) -> Tuple[str, int]:
    idx = _quantize_log2(f_med_hz, LOG_F0_MIN_HZ, LOG_F0_MAX_HZ, LOG_F0_N_BINS)
    return f"F{idx:02d}", idx


def dequantize_log_f0_med(tok_or_idx: Union[str, int]) -> float:
    idx = int(tok_or_idx[1:]) if isinstance(tok_or_idx, str) else int(tok_or_idx)
    return _dequantize_log2(idx, LOG_F0_MIN_HZ, LOG_F0_MAX_HZ, LOG_F0_N_BINS)


def quantize_dur_bin(dur_s: float) -> Tuple[str, int]:
    idx = _quantize_log2(dur_s, DUR_MIN_S, DUR_MAX_S, DUR_N_BINS)
    return f"D{idx}", idx


def dequantize_dur_bin(tok_or_idx: Union[str, int]) -> float:
    idx = int(tok_or_idx[1:]) if isinstance(tok_or_idx, str) else int(tok_or_idx)
    return _dequantize_log2(idx, DUR_MIN_S, DUR_MAX_S, DUR_N_BINS)


def quantize_timing(dt_s: Optional[float], overlap: Optional[bool] = None) -> Tuple[str, str]:
    """Quantize inter-call gap dt_s = t0_i - t1_{i-1} into (TIMING_BIN, OVERLAP_FLAG)."""
    if overlap is True or (dt_s is not None and dt_s < 0.0):
        return "OVL", "OV1"
    if dt_s is None:
        return "T_INIT", "OV0"
    g = max(0.0, float(dt_s))
    for edge, lbl in zip(TIMING_EDGES_S, TIMING_LABELS[:-1]):
        if g < edge:
            return lbl, "OV0"
    return TIMING_LABELS[-1], "OV0"


def quantize_overlap_ms(overlap_ms: Optional[float]) -> Tuple[str, int]:
    """Quantize concurrent overlap duration (ms) into 5 discrete bins (`OM0`..`OM4`).

    - `OM0`: no overlap (`<= 0 ms`)
    - `OM1`: slight overlap (`0 < ms < 50`)
    - `OM2`: short overlap (`50 <= ms < 150`)
    - `OM3`: medium overlap (`150 <= ms < 400`)
    - `OM4`: long overlap (`>= 400 ms`)
    """
    if overlap_ms is None or not np.isfinite(overlap_ms) or float(overlap_ms) <= 0.0:
        return OVERLAP_MS_LABELS[0], 0
    ov = float(overlap_ms)
    if ov < OVERLAP_MS_EDGES[1]:
        return OVERLAP_MS_LABELS[1], 1
    if ov < OVERLAP_MS_EDGES[2]:
        return OVERLAP_MS_LABELS[2], 2
    if ov < OVERLAP_MS_EDGES[3]:
        return OVERLAP_MS_LABELS[3], 3
    return OVERLAP_MS_LABELS[4], 4


def dequantize_overlap_ms(tok_or_idx: Union[str, int]) -> float:
    """Invert `OM0`..`OM4` (or index 0..4) to a representative overlap duration in ms."""
    if isinstance(tok_or_idx, str):
        s = tok_or_idx.strip().upper()
        if s in OVERLAP_MS_LABELS:
            idx = OVERLAP_MS_LABELS.index(s)
        elif s.startswith("OM") and s[2:].isdigit():
            idx = int(s[2:])
        else:
            idx = 0
    else:
        idx = int(tok_or_idx)
    idx = int(np.clip(idx, 0, len(OVERLAP_MS_REP_VALUES) - 1))
    return float(OVERLAP_MS_REP_VALUES[idx])


def _normalize_harm_bin(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in HARM_BIN_LABELS:
        return s
    return None


def extract_harmonic_bin(
    ev: Optional[Dict[str, Any]] = None,
    wave: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
    f0_hz: Optional[float] = None,
    contour_t: Optional[Sequence[float]] = None,
    contour_f: Optional[Sequence[float]] = None,
) -> Tuple[str, Dict[str, float]]:
    """Extract harmonic brightness / timbre bin (`H0`..`H3`) and energy ratios.

    Bins:
      - `H0`: pure fundamental (or no waveform/harmonic metadata available)
      - `H1`: mild 2nd harmonic (`E2/E1` modest, weak 3rd harmonic)
      - `H2`: bright multi-harmonic (strong 2nd harmonic and/or clear 3rd harmonic)
      - `H3`: rich / biphonic / pulsed (biphonic call, very strong multi-harmonic energy,
              or periodic pulse / terminal buzz with rich spectrum)

    Defaults cleanly to `H0` when waveform and harmonic cues are absent.
    """
    ev_d = ev if isinstance(ev, dict) else {}
    pcls = str(ev_d.get("physics_class", "tonal")).strip().lower()
    biph = bool(ev_d.get("biphonic_detected", False))

    # 1. Explicit pre-assigned harm_bin on event dict
    explicit = _normalize_harm_bin(ev_d.get("harm_bin"))
    if explicit is not None and wave is None:
        return explicit, {
            "e2_e1": float(ev_d.get("e2_e1", ev_d.get("harm_e2_e1", 0.0)) or 0.0),
            "e3_e1": float(ev_d.get("e3_e1", ev_d.get("harm_e3_e1", 0.0)) or 0.0),
            "spectral_brightness": float(ev_d.get("spectral_brightness", 0.0) or 0.0),
        }

    # 2. Precomputed harmonic energy ratios on event dict (when raw wave is not passed)
    if wave is None and ("e2_e1" in ev_d or "harm_e2_e1" in ev_d or "e3_e1" in ev_d or "harm_e3_e1" in ev_d):
        e2 = max(0.0, float(ev_d.get("e2_e1", ev_d.get("harm_e2_e1", 0.0)) or 0.0))
        e3 = max(0.0, float(ev_d.get("e3_e1", ev_d.get("harm_e3_e1", 0.0)) or 0.0))
        bright = e2 + e3
        if biph or pcls in ("periodic_pulse", "terminal_buzz") or e3 >= 0.10 or bright >= 0.45:
            hbin = "H3"
        elif e2 >= 0.14 or (e2 >= 0.05 and e3 >= 0.02):
            hbin = "H2"
        elif e2 >= 0.04:
            hbin = "H1"
        else:
            hbin = "H0"
        return hbin, {"e2_e1": e2, "e3_e1": e3, "spectral_brightness": bright}

    # 3. Direct waveform harmonic extraction (E2/E1, E3/E1 + spectral brightness)
    w_in = wave if wave is not None else ev_d.get("wave")
    fs_in = fs if fs is not None else ev_d.get("fs")
    if w_in is not None and fs_in is not None and float(fs_in) > 0.0:
        arr = np.asarray(w_in, dtype=np.float64).ravel()
        fs_f = float(fs_in)
        if arr.size >= 64 and float(np.max(np.abs(arr))) > 1e-12:
            arr = arr - float(np.mean(arr))
            nperseg = min(512, max(64, 1 << int(math.floor(math.log2(max(64, arr.size // 2))))))
            nperseg = min(nperseg, arr.size)
            hop = max(16, nperseg // 4)
            freqs, times_stft, Z = signal.stft(
                arr, fs=fs_f, window="hann", nperseg=nperseg, noverlap=nperseg - hop, boundary="zeros"
            )
            P = np.abs(Z) ** 2  # (F, T)
            nyq_safe = 0.47 * fs_f
            df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0

            # Resolve contour f0(t) across STFT frames
            cf_src = contour_f if contour_f is not None else ev_d.get("contour_f")
            ct_src = contour_t if contour_t is not None else ev_d.get("contour_t")
            f_fallback = float(
                f0_hz
                if (f0_hz is not None and f0_hz > 1.0)
                else (ev_d.get("f_median") or 0.0)
            )
            if cf_src is not None and len(cf_src) >= 2:
                cf_arr = np.asarray(cf_src, dtype=np.float64)
                valid = np.isfinite(cf_arr) & (cf_arr > 20.0) & (cf_arr < nyq_safe)
                cf_arr = cf_arr[valid]
                if cf_arr.size >= 2:
                    if ct_src is not None and len(ct_src) == len(valid):
                        ct_arr = np.asarray(ct_src, dtype=np.float64)[valid]
                        t_span = float(ct_arr[-1] - ct_arr[0])
                        u_c = (ct_arr - ct_arr[0]) / t_span if t_span > 1e-9 else np.linspace(0.0, 1.0, cf_arr.size)
                    else:
                        u_c = np.linspace(0.0, 1.0, cf_arr.size)
                    u_stft = np.linspace(0.0, 1.0, times_stft.size)
                    f0_frames = np.interp(u_stft, u_c, cf_arr)
                else:
                    f0_frames = None
            else:
                f0_frames = None

            if f0_frames is None:
                if f_fallback > 20.0 and f_fallback < nyq_safe:
                    f0_frames = np.full(times_stft.size, f_fallback, dtype=np.float64)
                else:
                    # Estimate dominant frequency per frame above 500 Hz
                    mask_f = freqs >= min(500.0, 0.1 * fs_f)
                    P_sub = P[mask_f] if np.any(mask_f) else P
                    f_sub = freqs[mask_f] if np.any(mask_f) else freqs
                    f0_frames = f_sub[np.argmax(P_sub, axis=0)]

            e1_sum = 0.0
            e2_sum = 0.0
            e3_sum = 0.0
            hi_energy_sum = 0.0
            tot_energy_sum = float(np.sum(P)) + 1e-12
            for m in range(times_stft.size):
                f1 = float(f0_frames[m])
                if f1 <= 20.0 or f1 >= nyq_safe:
                    continue
                bw1 = max(1.5 * df, 0.04 * f1)
                m1 = np.abs(freqs - f1) <= bw1
                p1 = float(np.sum(P[m1, m])) if np.any(m1) else 0.0
                e1_sum += p1
                if 2.0 * f1 < nyq_safe:
                    bw2 = max(1.5 * df, 0.04 * 2.0 * f1)
                    m2 = np.abs(freqs - 2.0 * f1) <= bw2
                    e2_sum += float(np.sum(P[m2, m])) if np.any(m2) else 0.0
                if 3.0 * f1 < nyq_safe:
                    bw3 = max(1.5 * df, 0.04 * 3.0 * f1)
                    m3 = np.abs(freqs - 3.0 * f1) <= bw3
                    e3_sum += float(np.sum(P[m3, m])) if np.any(m3) else 0.0
                hi_mask = freqs >= min(1.5 * f1, nyq_safe)
                hi_energy_sum += float(np.sum(P[hi_mask, m])) if np.any(hi_mask) else 0.0

            e2_e1 = e2_sum / max(e1_sum, 1e-12)
            e3_e1 = e3_sum / max(e1_sum, 1e-12)
            brightness = hi_energy_sum / tot_energy_sum

            if biph or pcls in ("periodic_pulse", "terminal_buzz") or e3_e1 >= 0.10 or (e2_e1 + e3_e1) >= 0.45:
                hbin = "H3"
            elif e2_e1 >= 0.14 or (e2_e1 >= 0.05 and e3_e1 >= 0.02):
                hbin = "H2"
            elif e2_e1 >= 0.04:
                hbin = "H1"
            else:
                hbin = "H0"
            return hbin, {
                "e2_e1": float(e2_e1),
                "e3_e1": float(e3_e1),
                "spectral_brightness": float(brightness),
            }

    # 4. Metadata-only fallback (defaults cleanly to H0 when absent!)
    if biph or pcls in ("periodic_pulse", "terminal_buzz"):
        return "H3", {"e2_e1": 0.0, "e3_e1": 0.0, "spectral_brightness": 0.0}
    k_raw = ev_d.get("best_k_harmonics")
    if k_raw is not None:
        k_int = int(k_raw)
        if k_int >= 3:
            return "H2", {"e2_e1": 0.0, "e3_e1": 0.0, "spectral_brightness": 0.0}
        if k_int == 2:
            return "H1", {"e2_e1": 0.0, "e3_e1": 0.0, "spectral_brightness": 0.0}
    return "H0", {"e2_e1": 0.0, "e3_e1": 0.0, "spectral_brightness": 0.0}


def assign_polyphonic_voice_slots(
    events: Sequence[Dict[str, Any]],
    max_voices: int = MAX_VOICE_SLOTS,
) -> List[Dict[str, Any]]:
    """Assign overlapping concurrent calls (`t0_i < t1_j`) to non-colliding `voice_slot`
    tracks (`0..max_voices-1`) with quantized overlap offset (`OM0`..`OM4`).

    Returns a new chronologically sorted list of event dicts (copies) augmented with:
      - `voice_slot` (int in `0..max_voices-1`)
      - `voice_slot_tok` (`"V0"`..`"V3"`)
      - `overlap_ms` (float >= 0.0)
      - `overlap_ms_bin` (`"OM0"`..`"OM4"`)
      - `is_overlapping` (bool)
    """
    if not events:
        return []
    n_slots = max(1, int(max_voices))

    # Build normalized (t0, t1, orig_idx, copy_dict) entries
    prepared: List[Tuple[float, float, int, Dict[str, Any]]] = []
    running_t = 0.0
    for idx, ev in enumerate(events):
        d = dict(ev)
        if "t0" in d and d["t0"] is not None:
            t0 = float(d["t0"])
            if "t1" in d and d["t1"] is not None:
                t1 = max(t0, float(d["t1"]))
                dur_s = max(0.0, t1 - t0)
            else:
                dur_s = max(0.0, float(d.get("dur_s", 0.25)))
                t1 = t0 + dur_s
        else:
            dt_v = float(d.get("dt_s", 0.0) or 0.0)
            t0 = max(0.0, running_t + dt_v)
            dur_s = max(0.0, float(d.get("dur_s", 0.25)))
            t1 = t0 + dur_s
            d["t0"] = t0
            d["t1"] = t1
        running_t = max(running_t, t1)
        prepared.append((t0, t1, idx, d))

    # Sort chronologically by (t0, t1, original index) for greedy interval-graph coloring
    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    slot_end_times: List[float] = [-math.inf] * n_slots
    max_active_t1: float = -math.inf
    out: List[Dict[str, Any]] = []

    for t0, t1, _, d in prepared:
        overlap_s = max(0.0, max_active_t1 - t0) if math.isfinite(max_active_t1) else 0.0
        overlap_ms = overlap_s * 1000.0
        om_tok, _ = quantize_overlap_ms(overlap_ms)

        # Pick lowest free slot where slot_end_times[s] <= t0; else earliest-finishing slot
        chosen_slot: Optional[int] = None
        for s in range(n_slots):
            if slot_end_times[s] <= t0 + 1e-9:
                chosen_slot = s
                break
        if chosen_slot is None:
            chosen_slot = int(np.argmin(slot_end_times))

        slot_end_times[chosen_slot] = max(slot_end_times[chosen_slot], t1)
        max_active_t1 = max(max_active_t1, t1)

        d["voice_slot"] = int(chosen_slot)
        d["voice_slot_tok"] = f"V{int(chosen_slot)}"
        d["overlap_ms"] = round(float(overlap_ms), 2)
        d["overlap_ms_bin"] = om_tok
        d["is_overlapping"] = bool(overlap_ms > 0.0)
        out.append(d)

    return out


def _encode_timbre_pulse(
    physics_class: str,
    f_rep_hz: Optional[float],
    best_k_harmonics: int,
    biphonic_detected: bool,
) -> Tuple[str, float]:
    """Encode TIMBRE_PULSE_TOKEN and return (token, effective_f_rep_hz).

    CRITICAL v8 INVARIANT:
      When physics_class == 'tonal', f_rep is strictly masked to R0 (effective_f_rep = 0.0)
      so background snapping-shrimp or click-train autocorrelation NEVER leaks into tonal
      whistle tokens!
    """
    pcls = str(physics_class).strip().lower()
    bi = "B1" if bool(biphonic_detected) else "B0"

    if pcls == "tonal":
        # Strictly mask f_rep to R0 for tonal calls!
        k_int = max(1, int(best_k_harmonics))
        h_tok = "H1" if k_int <= 1 else ("H2" if k_int == 2 else "H3P")
        return f"R0_{h_tok}_{bi}", 0.0

    if pcls == "periodic_pulse":
        fr = float(f_rep_hz) if (f_rep_hz is not None and np.isfinite(f_rep_hz)) else 0.0
        if fr <= 1.0:
            r_tok = "R0"
        elif fr < 150.0:
            r_tok = "R_LO"
        elif fr < 450.0:
            r_tok = "R_MID"
        else:
            r_tok = "R_HI"
        return f"{r_tok}_P_{bi}", max(0.0, fr)

    if pcls == "impulse":
        return f"R0_IMP_{bi}", 0.0

    if pcls == "click_train":
        fr = float(f_rep_hz) if (f_rep_hz is not None and np.isfinite(f_rep_hz)) else 0.0
        ici_ms = (1000.0 / fr) if fr > 0.1 else 100.0
        c_tok = "R_CLK_SLOW" if ici_ms >= 50.0 else "R_CLK_MED"
        return f"{c_tok}_{bi}", max(0.0, fr)

    if pcls == "terminal_buzz":
        fr = float(f_rep_hz) if (f_rep_hz is not None and np.isfinite(f_rep_hz)) else 120.0
        b_tok = "R_BZZ_HI" if fr >= 250.0 else "R_BZZ_LO"
        return f"{b_tok}_{bi}", max(0.0, fr)

    return f"R0_OTH_{bi}", 0.0


# ---------------------------------------------------------------------------
# Semitone-Normalized C^2 Cubic Spline Contour Extraction
# ---------------------------------------------------------------------------

def extract_semitone_spline_coeffs(
    contour_t: Optional[Sequence[float]],
    contour_f: Optional[Sequence[float]],
    f_min: Optional[float] = None,
    f_median: Optional[float] = None,
    f_max: Optional[float] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Fit a smoothed C^2 cubic spline to semitone-normalized contour
    Delta_st(u) = 12 * log2(f0(u) / f_med) and project onto the 4-mode Legendre basis.

    Returns:
      - coeffs: shape (4,) continuous semitone Legendre coefficients
      - f_med_hz: median contour frequency in Hz
      - knot_st: shape (N_SPLINE_KNOTS,) C^2 spline control values in semitones
    """
    if contour_f is not None and len(contour_f) >= 2:
        cf = np.asarray(contour_f, dtype=np.float64)
        valid = np.isfinite(cf) & (cf > 1.0)
        cf = cf[valid]
        if contour_t is not None and len(contour_t) == len(valid):
            ct = np.asarray(contour_t, dtype=np.float64)[valid]
        else:
            ct = np.linspace(0.0, 1.0, cf.size, dtype=np.float64)
    else:
        cf = np.array([], dtype=np.float64)
        ct = np.array([], dtype=np.float64)

    if cf.size < 2:
        f_med_use = float(f_median) if (f_median is not None and f_median > 1.0) else 8000.0
        f_lo = float(f_min) if (f_min is not None and f_min > 1.0) else f_med_use
        f_hi = float(f_max) if (f_max is not None and f_max > 1.0) else f_med_use
        cf = np.array([f_lo, f_med_use, f_hi], dtype=np.float64)
        ct = np.array([0.0, 0.5, 1.0], dtype=np.float64)

    # Sort & deduplicate timestamps for strict monotonicity required by CubicSpline
    order = np.argsort(ct)
    ct = ct[order]
    cf = cf[order]
    t_span = float(ct[-1] - ct[0])
    if t_span <= 1e-9:
        u_raw = np.linspace(0.0, 1.0, cf.size, dtype=np.float64)
    else:
        u_raw = (ct - ct[0]) / t_span

    # Collapse duplicate u values by median frequency
    u_uniq, inv = np.unique(np.round(u_raw, 6), return_inverse=True)
    if u_uniq.size < u_raw.size:
        cf_uniq = np.array([float(np.median(cf[inv == i])) for i in range(u_uniq.size)], dtype=np.float64)
        u_raw, cf = u_uniq, cf_uniq

    # Median frequency strictly from contour (ensures exact shift invariance under f -> c*f!)
    f_med_hz = float(np.median(cf))
    f_med_hz = max(f_med_hz, 1.0)

    # Semitone-normalized contour: 12 * log2(f0(u) / f_med)
    st_raw = 12.0 * np.log2(np.maximum(cf, 1.0) / f_med_hz)

    # Light median pre-smoothing if long enough (suppresses 1-frame snapping-shrimp glitches)
    if st_raw.size >= 5:
        st_smooth = signal.medfilt(st_raw, kernel_size=3)
    else:
        st_smooth = st_raw

    # Resample onto N_SPLINE_KNOTS via local interpolation and fit C^2 cubic spline
    if st_smooth.size >= 4:
        knot_vals = np.interp(_U_KNOTS, u_raw, st_smooth)
        cs = CubicSpline(_U_KNOTS, knot_vals, bc_type="natural")
        st_grid = cs(_U_GRID)
    elif st_smooth.size >= 2:
        st_grid = np.interp(_U_GRID, u_raw, st_smooth)
        knot_vals = np.interp(_U_KNOTS, _U_GRID, st_grid)
    else:
        st_grid = np.zeros(N_EVAL_GRID, dtype=np.float64)
        knot_vals = np.zeros(N_SPLINE_KNOTS, dtype=np.float64)

    # Project onto orthonormal 4-mode Legendre basis: c_k = mean(st_grid * basis_k)
    coeffs = np.mean(_BASIS_GRID * st_grid[None, :], axis=1)
    return coeffs.astype(np.float64), f_med_hz, knot_vals.astype(np.float64)


# ---------------------------------------------------------------------------
# WAVE-Token v2 Data Structure & Encoder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WaveTokenV2:
    cls_phys: str
    timing_bin: str
    log_f0_med: str
    dur_bin: str
    shape_fsq: Tuple[int, int, int, int]
    timbre_pulse: str
    overlap_flag: str
    feature_vec: Tuple[float, ...]
    harm_bin: str = "H0"
    voice_slot: int = 0
    overlap_ms_bin: str = "OM0"

    @property
    def shape_str(self) -> str:
        return "S" + "-".join(str(q) for q in self.shape_fsq)

    @property
    def voice_slot_tok(self) -> str:
        idx = int(np.clip(int(self.voice_slot), 0, MAX_VOICE_SLOTS - 1))
        return VOICE_SLOT_LABELS[idx]

    def to_string(self) -> str:
        return (
            f"<{self.cls_phys}|{self.timing_bin}|{self.log_f0_med}|"
            f"{self.dur_bin}|{self.shape_str}|{self.timbre_pulse}|{self.overlap_flag}>"
        )

    def to_poly_string(self) -> str:
        return (
            f"<{self.cls_phys}|{self.timing_bin}|{self.log_f0_med}|"
            f"{self.dur_bin}|{self.shape_str}|{self.timbre_pulse}|{self.overlap_flag}|"
            f"{self.harm_bin}|{self.voice_slot_tok}|{self.overlap_ms_bin}>"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "token": self.to_string(),
            "token_v2_poly": self.to_poly_string(),
            "cls_phys": self.cls_phys,
            "timing_bin": self.timing_bin,
            "log_f0_med": self.log_f0_med,
            "dur_bin": self.dur_bin,
            "shape_fsq": list(self.shape_fsq),
            "timbre_pulse": self.timbre_pulse,
            "overlap_flag": self.overlap_flag,
            "harm_bin": self.harm_bin,
            "voice_slot": int(self.voice_slot),
            "voice_slot_tok": self.voice_slot_tok,
            "overlap_ms_bin": self.overlap_ms_bin,
            "feature_vec": [round(float(v), 5) for v in self.feature_vec],
        }


def parse_v2_token(token_str: str) -> Dict[str, Any]:
    """Parse canonical WAVE-Token v2 (7-field) or v2_poly (10-field) string into factored fields."""
    s = token_str.strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1]
    parts = s.split("|")
    if len(parts) not in (7, 10):
        raise ValueError(
            f"Expected 7 (v2) or 10 (v2_poly) pipe-delimited fields, got {len(parts)}: {token_str!r}"
        )
    cls_phys, timing_bin, log_f0_med, dur_bin, shape_s, timbre_pulse, overlap_flag = parts[:7]
    if not shape_s.startswith("S"):
        raise ValueError(f"Invalid SHAPE_FSQ field: {shape_s!r}")
    shape_fsq = tuple(int(x) for x in shape_s[1:].split("-"))
    if len(shape_fsq) != 4:
        raise ValueError(f"Expected 4 FSQ shape digits, got {len(shape_fsq)}: {shape_s!r}")

    if len(parts) == 10:
        harm_raw, voice_raw, om_raw = parts[7], parts[8], parts[9]
        harm_bin = _normalize_harm_bin(harm_raw) or "H0"
        vs = voice_raw.strip().upper()
        if vs.startswith("V") and vs[1:].isdigit():
            voice_slot = int(np.clip(int(vs[1:]), 0, MAX_VOICE_SLOTS - 1))
        elif vs.isdigit():
            voice_slot = int(np.clip(int(vs), 0, MAX_VOICE_SLOTS - 1))
        else:
            voice_slot = 0
        om = om_raw.strip().upper()
        overlap_ms_bin = om if om in OVERLAP_MS_LABELS else "OM0"
        has_poly = True
    else:
        harm_bin = "H0"
        voice_slot = 0
        overlap_ms_bin = "OM0"
        has_poly = False

    return {
        "cls_phys": cls_phys,
        "timing_bin": timing_bin,
        "log_f0_med": log_f0_med,
        "dur_bin": dur_bin,
        "shape_fsq": shape_fsq,
        "timbre_pulse": timbre_pulse,
        "overlap_flag": overlap_flag,
        "harm_bin": harm_bin,
        "voice_slot": voice_slot,
        "voice_slot_tok": VOICE_SLOT_LABELS[voice_slot],
        "overlap_ms_bin": overlap_ms_bin,
        "has_poly_fields": has_poly,
    }


def encode_v2_token(
    ev: Dict[str, Any],
    dt_s: Optional[float] = None,
    overlap: Optional[bool] = None,
    wave: Optional[np.ndarray] = None,
    fs: Optional[float] = None,
    harm_bin: Optional[str] = None,
    voice_slot: Optional[int] = None,
    overlap_ms_bin: Optional[str] = None,
) -> WaveTokenV2:
    """Encode a verified acoustic event dictionary into a WAVE-Token v2 / v2_poly tuple.

    Parameters
    ----------
    ev : dict
        Verified event dict from `wave_audit.core.verify_event(...)` (or compatible dict
        with `physics_class`, `contour_t`, `contour_f`, `f_median`, `dur_s`, etc.).
    dt_s : float or None
        Inter-call gap `t0_i - t1_{i-1}` in seconds. Negative values set `OVERLAP_FLAG=OV1`.
    overlap : bool or None
        Optional explicit overlap override.
    wave : np.ndarray or None
        Optional raw or isolated call waveform for harmonic brightness (`HARM_BIN`) extraction.
    fs : float or None
        Sample rate in Hz corresponding to `wave`.
    harm_bin : str or None
        Optional explicit `HARM_BIN` override (`"H0"`..`"H3"`).
    voice_slot : int or None
        Optional polyphonic track index (`0..3`); falls back to `ev.get("voice_slot", 0)`.
    overlap_ms_bin : str or None
        Optional quantized overlap offset bin (`"OM0"`..`"OM4"`); falls back to `ev` or `-dt_s`.
    """
    pcls_raw = str(ev.get("physics_class", "tonal")).strip().lower()
    cls_phys = CLS_MAP.get(pcls_raw, "OTH")

    timing_bin, overlap_flag = quantize_timing(dt_s, overlap=overlap)

    coeffs, f_med_hz, _ = extract_semitone_spline_coeffs(
        contour_t=ev.get("contour_t"),
        contour_f=ev.get("contour_f"),
        f_min=ev.get("f_min"),
        f_median=ev.get("f_median"),
        f_max=ev.get("f_max"),
    )
    log_f0_tok, log_f0_idx = quantize_log_f0_med(f_med_hz)

    dur_s = float(ev.get("dur_s", 0.25))
    dur_tok, dur_idx = quantize_dur_bin(dur_s)

    shape_codes, z_hat = fsq_quantize(coeffs, levels=FSQ_LEVELS, scales=FSQ_SCALES_ST)

    best_k = int(ev.get("best_k_harmonics", 1) or 1)
    biph = bool(ev.get("biphonic_detected", False))
    timbre_tok, eff_f_rep = _encode_timbre_pulse(
        physics_class=pcls_raw,
        f_rep_hz=ev.get("f_rep_hz"),
        best_k_harmonics=best_k,
        biphonic_detected=biph,
    )

    # Harmonic brightness bin (`H0`..`H3`)
    explicit_h = _normalize_harm_bin(harm_bin)
    if explicit_h is not None:
        resolved_harm = explicit_h
    else:
        resolved_harm, _ = extract_harmonic_bin(
            ev=ev,
            wave=wave,
            fs=fs,
            f0_hz=f_med_hz,
            contour_t=ev.get("contour_t"),
            contour_f=ev.get("contour_f"),
        )

    # Polyphonic voice slot (`0..3`)
    if voice_slot is not None:
        resolved_voice = int(np.clip(int(voice_slot), 0, MAX_VOICE_SLOTS - 1))
    else:
        raw_v = ev.get("voice_slot", 0)
        if isinstance(raw_v, str) and raw_v.strip().upper().startswith("V") and raw_v.strip()[1:].isdigit():
            resolved_voice = int(np.clip(int(raw_v.strip()[1:]), 0, MAX_VOICE_SLOTS - 1))
        else:
            resolved_voice = int(np.clip(int(raw_v or 0), 0, MAX_VOICE_SLOTS - 1))

    # Quantized overlap offset (`OM0`..`OM4`)
    if overlap_ms_bin is not None and str(overlap_ms_bin).strip().upper() in OVERLAP_MS_LABELS:
        resolved_om = str(overlap_ms_bin).strip().upper()
    elif isinstance(ev.get("overlap_ms_bin"), str) and ev["overlap_ms_bin"].strip().upper() in OVERLAP_MS_LABELS:
        resolved_om = ev["overlap_ms_bin"].strip().upper()
    elif ev.get("overlap_ms") is not None:
        resolved_om, _ = quantize_overlap_ms(float(ev["overlap_ms"]))
    elif dt_s is not None and dt_s < 0.0:
        resolved_om, _ = quantize_overlap_ms((-float(dt_s)) * 1000.0)
    else:
        resolved_om = "OM0"

    # Continuous normalized 13-D feature vector (strictly background-free, f_rep=0 for tonal!)
    z_cont = np.tanh(coeffs / np.asarray(FSQ_SCALES_ST, dtype=np.float64))
    log_dt_feat = (
        math.log1p(max(0.0, float(dt_s)) / 0.05) / 6.0
        if (dt_s is not None and dt_s >= 0.0)
        else 0.0
    )
    vec = (
        1.0 if pcls_raw == "tonal" else 0.0,
        1.0 if pcls_raw in ("periodic_pulse", "terminal_buzz") else 0.0,
        1.0 if pcls_raw in ("impulse", "click_train") else 0.0,
        float(log_f0_idx) / max(LOG_F0_N_BINS - 1, 1),
        float(dur_idx) / max(DUR_N_BINS - 1, 1),
        float(z_cont[0]),
        float(z_cont[1]),
        float(z_cont[2]),
        float(z_cont[3]),
        math.log10(max(eff_f_rep, 1.0)) / 3.5 if eff_f_rep > 0.0 else 0.0,
        min(best_k, 4) / 4.0 if pcls_raw == "tonal" else 0.0,
        1.0 if biph else 0.0,
        1.0 if overlap_flag == "OV1" else log_dt_feat,
    )

    return WaveTokenV2(
        cls_phys=cls_phys,
        timing_bin=timing_bin,
        log_f0_med=log_f0_tok,
        dur_bin=dur_tok,
        shape_fsq=(shape_codes[0], shape_codes[1], shape_codes[2], shape_codes[3]),
        timbre_pulse=timbre_tok,
        overlap_flag=overlap_flag,
        feature_vec=vec,
        harm_bin=resolved_harm,
        voice_slot=resolved_voice,
        overlap_ms_bin=resolved_om,
    )


def fsq_shape_l1_distance(tok_a: Union[WaveTokenV2, str], tok_b: Union[WaveTokenV2, str]) -> int:
    """L1 grid distance between two WAVE-Token v2 SHAPE_FSQ_1..4 codes."""
    sa = tok_a.shape_fsq if isinstance(tok_a, WaveTokenV2) else parse_v2_token(tok_a)["shape_fsq"]
    sb = tok_b.shape_fsq if isinstance(tok_b, WaveTokenV2) else parse_v2_token(tok_b)["shape_fsq"]
    return int(sum(abs(int(a) - int(b)) for a, b in zip(sa, sb)))


def v2_nearest_match(tok_a: Union[WaveTokenV2, str], tok_b: Union[WaveTokenV2, str], max_shape_l1: int = 1) -> bool:
    """Check whether two v2 tokens match within +-1 bin on FSQ shape/pitch/dur and identical physics class."""
    pa = tok_a if isinstance(tok_a, WaveTokenV2) else None
    da = parse_v2_token(tok_a.to_string() if pa else tok_a)
    db = parse_v2_token(tok_b.to_string() if isinstance(tok_b, WaveTokenV2) else tok_b)
    if da["cls_phys"] != db["cls_phys"]:
        return False
    f_diff = abs(int(da["log_f0_med"][1:]) - int(db["log_f0_med"][1:]))
    d_diff = abs(int(da["dur_bin"][1:]) - int(db["dur_bin"][1:]))
    s_diff = sum(abs(a - b) for a, b in zip(da["shape_fsq"], db["shape_fsq"]))
    return f_diff <= 1 and d_diff <= 1 and s_diff <= max_shape_l1


# ---------------------------------------------------------------------------
# Reference WAVE-Token v1 Encoder (for Head-to-Head Gate 5 Comparison)
# ---------------------------------------------------------------------------

def encode_v1_token(ev: Dict[str, Any], ici_s: float = 0.5, guild: Optional[str] = None) -> Tuple[str, np.ndarray]:
    """Exact WAVE-Token v1 schema from 09_v7_diffusion_and_dolphingemma_rd.py
    (<GUILD|PHYS|BAND|SLOPE|DUR|F_REP|BIPH|ICI>) for controlled v1 vs v2 benchmarks.
    """
    if guild is None:
        try:
            from wave_audit.taxon import classify_level2_guild
            g_out = classify_level2_guild(ev)
            guild = g_out[0] if isinstance(g_out, tuple) else str(g_out)
        except Exception:
            guild = "DELPHI"
    pcls = str(ev.get("physics_class", "tonal"))
    f_med = float(ev.get("f_median", 8000.0))
    f_lo = float(ev.get("f_min", f_med))
    f_hi = float(ev.get("f_max", f_med))
    dur = float(ev.get("dur_s", 0.3))
    f_rep = float(ev.get("f_rep_hz") or 0.0)
    bi = int(bool(ev.get("biphonic_detected", False)))

    f_bin = "LF" if f_med < 200 else ("MF_LO" if f_med < 2500 else ("MF" if f_med < 9000 else ("HF" if f_med < 22000 else "US")))
    bw_rel = (f_hi - f_lo) / max(f_med, 1.0)
    slope_b = "FLAT" if bw_rel < 0.12 else ("MOD" if bw_rel < 0.55 else "SWEEP")
    dur_b = "SHORT" if dur < 0.10 else ("MED" if dur < 0.55 else "LONG")
    rep_b = "R0" if f_rep <= 1.0 else ("R_LO" if f_rep < 250 else "R_HI")
    ici_b = "BURST" if ici_s < 0.35 else ("SEQ" if ici_s < 2.0 else "ISO")
    g_short = guild.split()[0][:6].upper()
    tok = f"<{g_short}|{pcls[:3].upper()}|{f_bin}|{slope_b}|{dur_b}|{rep_b}|BI{bi}|{ici_b}>"

    vec = np.array([
        math.log10(max(f_med, 10.0)) / 5.0,
        math.log10(max(f_lo, 10.0)) / 5.0,
        math.log10(max(f_hi, 10.0)) / 5.0,
        min(bw_rel, 3.0) / 3.0,
        math.log10(max(dur, 0.002) * 1000.0) / 4.0,
        1.0 if pcls == "tonal" else 0.0,
        1.0 if pcls == "periodic_pulse" else 0.0,
        1.0 if pcls == "impulse" else 0.0,
        math.log10(max(f_rep, 1.0)) / 3.5,
        float(bi),
    ], dtype=np.float64)
    return tok, vec


# ---------------------------------------------------------------------------
# Deterministic C^2 Spline Wave Synthesis (`decode_v2_to_wave`) & Polyphonic Mix
# ---------------------------------------------------------------------------

def _biological_envelope(n_samples: int, attack_frac: float = 0.12, decay_frac: float = 0.22) -> np.ndarray:
    """Smooth biological whistle attack/decay amplitude envelope (100% deterministic).

    Uses a raised-cosine attack, gentle natural sustain, and graceful raised-cosine decay
    to avoid harsh click edges and boxcar artifacts.
    """
    if n_samples <= 4:
        return np.ones(max(0, n_samples), dtype=np.float64)
    n_att = max(2, min(n_samples // 3, int(round(attack_frac * n_samples))))
    n_dec = max(2, min(n_samples // 2, int(round(decay_frac * n_samples))))
    env = np.ones(n_samples, dtype=np.float64)
    # Smooth half-cosine rise [0 -> 1]
    att_u = np.linspace(0.0, math.pi, n_att, dtype=np.float64)
    env[:n_att] = 0.5 * (1.0 - np.cos(att_u))
    # Smooth half-cosine release [1 -> 0]
    dec_u = np.linspace(0.0, math.pi, n_dec, dtype=np.float64)
    env[-n_dec:] = np.minimum(env[-n_dec:], 0.5 * (1.0 + np.cos(dec_u)))
    return env


def _apply_ocean_reverb(
    wave: np.ndarray,
    fs: float,
    wet: float = 0.22,
    rt60_s: float = 0.32,
) -> np.ndarray:
    """Deterministic underwater multipath + diffuse ocean reverb for listening demos.

    Models surface/seabed early reflections plus a low-pass-absorbed exponential tail
    (high frequencies attenuate faster in seawater).
    """
    arr = np.asarray(wave, dtype=np.float64).ravel()
    if arr.size == 0 or fs <= 0.0:
        return arr.copy()

    # Deterministic early reflections (delay_s, gain) + sparse exponential tail
    tail_s = min(0.45, max(0.18, rt60_s))
    n_ir = max(32, int(round(tail_s * fs)))
    ir = np.zeros(n_ir, dtype=np.float64)
    ir[0] = 1.0

    early_taps = (
        (0.014, 0.28),
        (0.031, -0.21),
        (0.053, 0.16),
        (0.082, -0.11),
        (0.119, 0.08),
        (0.165, -0.05),
    )
    for d_s, g in early_taps:
        idx = int(round(d_s * fs))
        if 0 < idx < n_ir:
            ir[idx] += g

    # Deterministic sparse diffuse tail via fixed-seed PRNG
    rng = np.random.default_rng(202604)
    start_diff = min(n_ir - 1, int(round(0.025 * fs)))
    if start_diff < n_ir:
        n_diff = n_ir - start_diff
        t_diff = np.arange(n_diff, dtype=np.float64) / fs
        decay = np.exp(-6.907755 * t_diff / max(rt60_s, 0.05))
        noise = rng.standard_normal(n_diff) * decay * 0.035
        # Light seawater low-pass absorption on the diffuse tail (~6 kHz cutoff)
        fc = min(6000.0, 0.35 * fs)
        if fc > 100.0:
            b_lp, a_lp = signal.butter(2, fc / (0.5 * fs), btype="low")
            noise = signal.lfilter(b_lp, a_lp, noise)
        ir[start_diff:] += noise

    wet_sig = signal.fftconvolve(arr, ir, mode="full")[: arr.size + min(n_ir // 2, int(round(0.20 * fs)))]
    dry_pad = np.zeros_like(wet_sig)
    dry_pad[: arr.size] = arr
    out = (1.0 - wet) * dry_pad + wet * wet_sig
    return out.astype(np.float64)


def _resolve_harmonic_gains(harm_bin: Optional[str], timbre_pulse: str) -> Tuple[str, float, float, float]:
    """Return `(resolved_harm_bin, h2_gain, h3_gain, h4_gain)` for tonal synthesis."""
    hb = _normalize_harm_bin(harm_bin)
    if hb is None:
        # Backward-compatible inference for legacy 7-field v2 tokens without explicit harm_bin
        if timbre_pulse.endswith("_B1"):
            hb = "H3"
        elif "_H3P_" in timbre_pulse:
            hb = "H2"
        elif "_H2_" in timbre_pulse:
            hb = "H1"
        else:
            hb = "H0"

    if hb == "H0":
        return "H0", 0.0, 0.0, 0.0
    if hb == "H1":
        return "H1", 0.28, 0.04, 0.0
    if hb == "H2":
        return "H2", 0.42, 0.22, 0.0
    return "H3", 0.52, 0.34, 0.12


def decode_v2_to_wave(
    token: Union[WaveTokenV2, str, Dict[str, Any]],
    fs: float = 96000.0,
    amplitude: float = 0.85,
    override_f_med_hz: Optional[float] = None,
    override_dur_s: Optional[float] = None,
    harm_bin: Optional[str] = None,
    add_ocean_reverb: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministically decode a WAVE-Token v2 / v2_poly into an artifact-free waveform via
    C^2 cubic spline contour inversion + multi-harmonic (`H0`..`H3`) biological envelope
    or pulse / click-train / impulse synthesis.

    Parameters
    ----------
    harm_bin : str or None
        Optional harmonic brightness override (`"H0"`..`"H3"`). When None, uses the token's
        `harm_bin` field (if present) or falls back cleanly to `timbre_pulse`.
    add_ocean_reverb : bool
        If True, apply deterministic underwater multipath/reverb for listening demos.
        Defaults to False (100% dry for scientific Gates 1 & 5).

    Returns (wave_1d_float64, meta_dict).
    """
    explicit_harm: Optional[str] = _normalize_harm_bin(harm_bin)
    if isinstance(token, WaveTokenV2):
        d: Dict[str, Any] = {
            "cls_phys": token.cls_phys,
            "log_f0_med": token.log_f0_med,
            "dur_bin": token.dur_bin,
            "shape_fsq": token.shape_fsq,
            "timbre_pulse": token.timbre_pulse,
            "harm_bin": token.harm_bin,
            "has_poly_fields": True,
        }
    elif isinstance(token, str):
        d = parse_v2_token(token)
    elif isinstance(token, dict):
        if "token_v2_poly" in token and isinstance(token["token_v2_poly"], str):
            d = parse_v2_token(token["token_v2_poly"])
        elif "token_v2" in token and isinstance(token["token_v2"], str) and "shape_fsq" not in token:
            d = parse_v2_token(token["token_v2"])
        else:
            d = dict(token)
        if "harm_bin" in token and _normalize_harm_bin(token.get("harm_bin")) is not None:
            d["harm_bin"] = _normalize_harm_bin(token.get("harm_bin"))
            d["has_poly_fields"] = True
    else:
        raise TypeError(f"Unsupported token type: {type(token)}")

    cls_phys = str(d["cls_phys"])
    f_med_hz = float(override_f_med_hz) if override_f_med_hz is not None else dequantize_log_f0_med(d["log_f0_med"])
    dur_s = float(override_dur_s) if override_dur_s is not None else dequantize_dur_bin(d["dur_bin"])
    dur_s = max(dur_s, 0.005)
    shape_codes = tuple(int(x) for x in d["shape_fsq"])
    timbre_pulse = str(d["timbre_pulse"])

    tok_harm = _normalize_harm_bin(d.get("harm_bin")) if d.get("has_poly_fields", False) else None
    resolved_harm, h2_gain, h3_gain, h4_gain = _resolve_harmonic_gains(
        explicit_harm if explicit_harm is not None else tok_harm,
        timbre_pulse=timbre_pulse,
    )

    # Reconstruct continuous semitone contour on N_SPLINE_KNOTS and fit C^2 CubicSpline
    coeffs = fsq_dequantize(shape_codes, levels=FSQ_LEVELS, scales=FSQ_SCALES_ST)
    st_grid = np.sum(coeffs[:, None] * _BASIS_GRID, axis=0)
    knot_st = np.interp(_U_KNOTS, _U_GRID, st_grid)
    cs = CubicSpline(_U_KNOTS, knot_st, bc_type="natural")

    n_samples = max(32, int(round(dur_s * fs)))
    t = np.arange(n_samples, dtype=np.float64) / fs
    u = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    st_t = cs(u)
    nyq_safe = 0.47 * fs
    f0_t = np.clip(f_med_hz * (2.0 ** (st_t / 12.0)), 20.0, nyq_safe)

    # Smooth biological attack/decay envelope (no spectral click edges)
    env = _biological_envelope(n_samples, attack_frac=0.12, decay_frac=0.22)

    if cls_phys == "TON":
        phase = 2.0 * math.pi * np.cumsum(f0_t) / fs
        # Fundamental + realistic multi-harmonic overtones with tighter harmonic envelopes
        wave = env * np.sin(phase)
        if h2_gain > 0.0 and float(np.max(2.0 * f0_t)) < nyq_safe:
            wave = wave + h2_gain * (env ** 1.25) * np.sin(2.0 * phase)
        if h3_gain > 0.0 and float(np.max(3.0 * f0_t)) < nyq_safe:
            wave = wave + h3_gain * (env ** 1.50) * np.sin(3.0 * phase)
        if h4_gain > 0.0 and float(np.max(4.0 * f0_t)) < nyq_safe:
            wave = wave + h4_gain * (env ** 1.75) * np.sin(4.0 * phase)
        if timbre_pulse.endswith("_B1"):
            f2_t = np.clip(f0_t * 1.618, 20.0, nyq_safe)
            ph2 = 2.0 * math.pi * np.cumsum(f2_t) / fs
            wave = wave + 0.35 * (env ** 1.2) * np.sin(ph2)

    elif cls_phys == "PUL":
        # Decode pulse repetition rate band
        if timbre_pulse.startswith("R_LO"):
            f_rep = 80.0
        elif timbre_pulse.startswith("R_MID"):
            f_rep = 260.0
        elif timbre_pulse.startswith("R_HI"):
            f_rep = 600.0
        else:
            f_rep = 120.0
        # Deterministic band-limited pulse train carrier modulated along C^2 spline f0_t
        pulse_phase = 2.0 * math.pi * f_rep * t
        # Sharpened periodic envelope (raised cosine pulse train)
        pulse_env = np.maximum(0.0, np.cos(0.5 * pulse_phase)) ** 6
        carrier_phase = 2.0 * math.pi * np.cumsum(f0_t) / fs
        wave = env * pulse_env * (np.sin(carrier_phase) + 0.35 * np.sin(2.0 * carrier_phase))

    elif cls_phys in ("CLK", "BZZ"):
        # Deterministic click-train or terminal foraging buzz synthesis
        if cls_phys == "BZZ":
            f_rep = 320.0 if timbre_pulse.startswith("R_BZZ_HI") else 120.0
        else:
            f_rep = 12.0 if timbre_pulse.startswith("R_CLK_SLOW") else 32.0
        ici_s = 1.0 / max(f_rep, 1.0)
        wave = np.zeros(n_samples, dtype=np.float64)
        sigma_c = 0.00025 if cls_phys == "BZZ" else 0.00035
        click_times = np.arange(0.5 * ici_s, max(dur_s, ici_s), ici_s)
        f_c = float(np.clip(f_med_hz, 2000.0, nyq_safe))
        for tc in click_times:
            i_c = int(round(tc * fs))
            half_w = max(8, int(round(4.0 * sigma_c * fs)))
            a = max(0, i_c - half_w)
            b = min(n_samples, i_c + half_w + 1)
            if b <= a:
                continue
            dt_loc = (np.arange(a, b, dtype=np.float64) / fs) - tc
            wave[a:b] += np.exp(-0.5 * (dt_loc / sigma_c) ** 2) * np.cos(2.0 * math.pi * f_c * dt_loc)
        wave = wave * env

    else:
        # IMP or OTH: deterministic Gabor wavelet centered at mid-window
        t_c = 0.5 * dur_s
        sigma_t = max(0.0005, min(0.004, 0.15 * dur_s))
        g_env = np.exp(-0.5 * ((t - t_c) / sigma_t) ** 2)
        phase = 2.0 * math.pi * np.cumsum(f0_t) / fs
        wave = g_env * np.sin(phase)

    if add_ocean_reverb:
        wave = _apply_ocean_reverb(wave, fs=fs)

    peak = float(np.max(np.abs(wave)))
    if peak > 1e-12:
        wave = (wave / peak) * float(amplitude)

    meta = {
        "cls_phys": cls_phys,
        "fs": float(fs),
        "dur_s": float(wave.size / fs),
        "f_med_hz": float(f_med_hz),
        "f_min_hz": float(np.min(f0_t)),
        "f_max_hz": float(np.max(f0_t)),
        "harm_bin": resolved_harm,
        "add_ocean_reverb": bool(add_ocean_reverb),
        "t": t,
        "f0_t": f0_t,
    }
    return wave.astype(np.float64), meta


def render_polyphonic_sequence(
    tokens_or_events: Sequence[Union[WaveTokenV2, str, Dict[str, Any]]],
    fs: float = 48000.0,
    add_ocean_reverb: bool = False,
    target_peak: float = 0.90,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render a sequence of `v2` / `v2_poly` tokens or event dicts into a single mixed
    waveform at their true overlapping onset times so 2-4 dolphins genuinely whistle
    simultaneously without clipping.

    Onset resolution priority per item:
      1. Explicit `"t0"` in event dict (shifted by `min(t0)` so output starts cleanly at 0 s).
      2. Explicit `"dt_s"` in event dict (negative values overlap the previous call).
      3. Token timing/overlap fields (`OVERLAP_FLAG == "OV1"` / `OVERLAP_MS_BIN` / `TIMING_BIN`).

    Returns `(mix_1d_float64, meta_dict)`.
    """
    if not tokens_or_events:
        return np.zeros(0, dtype=np.float64), {
            "fs": float(fs),
            "dur_s": 0.0,
            "n_events": 0,
            "max_simultaneous_voices": 0,
            "voice_slots_used": [],
            "add_ocean_reverb": bool(add_ocean_reverb),
            "peak_abs": 0.0,
        }

    rendered_calls: List[Tuple[float, np.ndarray, int, str]] = []
    explicit_t0s: List[Optional[float]] = []
    parsed_items: List[Tuple[Any, Dict[str, Any], Optional[float], Optional[float]]] = []

    for item in tokens_or_events:
        ov_f_med: Optional[float] = None
        ov_dur: Optional[float] = None
        t0_val: Optional[float] = None
        if isinstance(item, WaveTokenV2):
            meta_d = item.to_dict()
            tok_in: Any = item
        elif isinstance(item, str):
            meta_d = parse_v2_token(item)
            tok_in = item
        elif isinstance(item, dict):
            meta_d = dict(item)
            if "t0" in item and item["t0"] is not None:
                t0_val = float(item["t0"])
            if "f_median" in item and item["f_median"] is not None:
                ov_f_med = float(item["f_median"])
            if "dur_s" in item and item["dur_s"] is not None:
                ov_dur = float(item["dur_s"])
            elif "t0" in item and "t1" in item and item["t0"] is not None and item["t1"] is not None:
                ov_dur = max(0.01, float(item["t1"]) - float(item["t0"]))
            # If dict is a raw event without token fields, encode it on the fly
            if not any(k in item for k in ("token_v2_poly", "token_v2", "shape_fsq")):
                tok_obj = encode_v2_token(item, dt_s=item.get("dt_s"))
                tok_in = tok_obj
                meta_d = {**tok_obj.to_dict(), **item}
            else:
                tok_in = item
                if "token_v2_poly" in item and isinstance(item["token_v2_poly"], str):
                    meta_d = {**parse_v2_token(item["token_v2_poly"]), **item}
                elif "token_v2" in item and isinstance(item["token_v2"], str):
                    meta_d = {**parse_v2_token(item["token_v2"]), **item}
        else:
            raise TypeError(f"Unsupported item type in render_polyphonic_sequence: {type(item)}")
        explicit_t0s.append(t0_val)
        parsed_items.append((tok_in, meta_d, ov_f_med, ov_dur))

    # Synthesize each call dry first so we know exact sample durations
    prev_t0 = 0.0
    prev_t1 = 0.0
    t_origin = min((t for t in explicit_t0s if t is not None), default=0.0)

    for idx, (tok_in, meta_d, ov_f_med, ov_dur) in enumerate(parsed_items):
        w_call, w_meta = decode_v2_to_wave(
            tok_in,
            fs=fs,
            amplitude=0.80,
            override_f_med_hz=ov_f_med,
            override_dur_s=ov_dur,
            harm_bin=meta_d.get("harm_bin"),
            add_ocean_reverb=False,
        )
        call_dur = float(w_call.size / fs)

        if explicit_t0s[idx] is not None:
            t0_cur = float(explicit_t0s[idx]) - t_origin
        elif idx == 0:
            t0_cur = 0.0
        else:
            dt_explicit = meta_d.get("dt_s")
            ov_flag = str(meta_d.get("overlap_flag", "OV0"))
            om_bin = str(meta_d.get("overlap_ms_bin", "OM0"))
            t_bin = str(meta_d.get("timing_bin", "T1"))
            if dt_explicit is not None:
                t0_cur = max(prev_t0 + 0.01, prev_t1 + float(dt_explicit))
            elif ov_flag == "OV1" or om_bin != "OM0" or t_bin == "OVL":
                ov_s = dequantize_overlap_ms(om_bin) / 1000.0
                if ov_s <= 0.0:
                    ov_s = 0.5 * max(0.05, prev_t1 - prev_t0)
                t0_cur = max(prev_t0 + 0.015, prev_t1 - ov_s)
            else:
                gap_s = _TIMING_REP_GAP_S.get(t_bin, 0.20)
                t0_cur = prev_t1 + gap_s

        v_raw = meta_d.get("voice_slot", 0)
        if isinstance(v_raw, str) and v_raw.upper().startswith("V") and v_raw[1:].isdigit():
            v_slot = int(v_raw[1:])
        else:
            v_slot = int(v_raw or 0)
        v_slot = int(np.clip(v_slot, 0, MAX_VOICE_SLOTS - 1))

        rendered_calls.append((t0_cur, w_call, v_slot, w_meta["harm_bin"]))
        prev_t0 = t0_cur
        prev_t1 = max(prev_t1, t0_cur + call_dur)

    # Shift if any negative relative onset occurred
    min_rel = min(t0 for t0, _, _, _ in rendered_calls)
    if min_rel < 0.0:
        rendered_calls = [(t0 - min_rel, w, v, h) for t0, w, v, h in rendered_calls]

    total_samples = max(
        int(round(t0 * fs)) + w.size for t0, w, _, _ in rendered_calls
    )
    mix = np.zeros(total_samples, dtype=np.float64)
    active_count = np.zeros(total_samples, dtype=np.int32)
    voice_slots_used: set[int] = set()

    for t0, w_call, v_slot, _ in rendered_calls:
        i0 = max(0, int(round(t0 * fs)))
        i1 = min(total_samples, i0 + w_call.size)
        if i1 > i0:
            mix[i0:i1] += w_call[: i1 - i0]
            active_count[i0:i1] += 1
            voice_slots_used.add(v_slot)

    if add_ocean_reverb:
        mix = _apply_ocean_reverb(mix, fs=fs)

    # Anti-clipping normalization: guarantee peak <= target_peak < 1.0
    safe_peak = float(np.clip(target_peak, 0.1, 0.99))
    peak = float(np.max(np.abs(mix))) if mix.size > 0 else 0.0
    if peak > safe_peak:
        mix = mix * (safe_peak / peak)
        peak = safe_peak

    meta = {
        "fs": float(fs),
        "dur_s": float(mix.size / fs),
        "n_events": int(len(rendered_calls)),
        "max_simultaneous_voices": int(np.max(active_count)) if active_count.size > 0 else 0,
        "voice_slots_used": sorted(voice_slots_used),
        "add_ocean_reverb": bool(add_ocean_reverb),
        "peak_abs": float(peak),
        "t_origin_s": float(t_origin),
    }
    return mix.astype(np.float64), meta


# ---------------------------------------------------------------------------
# Fair Gate 1 Raw-Audio Baseline Helper (Resampled + Call-Cropped + PCEN)
# ---------------------------------------------------------------------------

def resample_audio(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """High-quality polyphase/FFT resampling to a common target sample rate."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0 or abs(fs_in - fs_out) < 1.0:
        return arr.copy()
    g = math.gcd(int(round(fs_in)), int(round(fs_out)))
    up = int(round(fs_out)) // g
    dn = int(round(fs_in)) // g
    if max(up, dn) <= 128:
        return signal.resample_poly(arr, up, dn).astype(np.float64)
    n_out = max(16, int(round(arr.size * fs_out / fs_in)))
    return signal.resample(arr, n_out).astype(np.float64)


def _hz_to_mel(f_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f_hz / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _build_mel_filterbank(
    freqs: np.ndarray,
    n_mels: int,
    fmin_hz: float,
    fmax_hz: float,
) -> np.ndarray:
    """Triangular Mel filterbank matrix of shape (n_mels, len(freqs)) in fixed physical Hz."""
    m_lo = float(_hz_to_mel(np.array([fmin_hz]))[0])
    m_hi = float(_hz_to_mel(np.array([fmax_hz]))[0])
    m_pts = np.linspace(m_lo, m_hi, n_mels + 2)
    f_pts = _mel_to_hz(m_pts)

    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        up = (freqs - fl) / max(fc - fl, 1e-9)
        dn = (fr - freqs) / max(fr - fc, 1e-9)
        tri = np.maximum(0.0, np.minimum(up, dn))
        s = float(np.sum(tri))
        if s > 1e-12:
            fb[m] = tri / s
    return fb


def _apply_pcen(
    E: np.ndarray,
    s_coeff: float = 0.06,
    alpha: float = 0.98,
    delta: float = 2.0,
    r: float = 0.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Per-Channel Energy Normalization (Wang et al. 2017) on (F, T) nonnegative magnitude/energy."""
    F_bins, T_frames = E.shape
    M = np.empty_like(E)
    # Initialize IIR smoother with per-channel median so short call crops have no startup transient
    M[:, 0] = np.median(E, axis=1)
    one_minus_s = 1.0 - s_coeff
    for t in range(1, T_frames):
        M[:, t] = one_minus_s * M[:, t - 1] + s_coeff * E[:, t]
    agc = E / ((eps + M) ** alpha)
    return (agc + delta) ** r - (delta ** r)


def extract_fair_raw_pcen_embedding(
    x: np.ndarray,
    fs_in: float,
    t0: Optional[float] = None,
    t1: Optional[float] = None,
    x_start_s: float = 0.0,
    target_fs: float = 48000.0,
    n_mels: int = 32,
    fmin_hz: float = 500.0,
    fmax_hz: float = 20000.0,
) -> np.ndarray:
    """Fair Gate 1 raw-audio baseline embedding (64-D standardized PCEN Mel mean+std).

    Fixes BOTH v7 `_raw_codec_rvq_embed` confounds:
      1. Crops strictly to `[t0, t1]` (ZERO +-0.25 s ambient padding!).
      2. Resamples to a common `target_fs` BEFORE STFT & Mel filterbank extraction so
         every Mel bin covers identical physical Hz across 48 kHz, 96 kHz, 192 kHz, and 250 kHz!
      3. Uses Per-Channel Energy Normalization (PCEN) for automatic gain & stationary
         noise-floor adaptation.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[0] if arr.shape[0] <= arr.shape[1] else arr[:, 0]
    arr = arr.ravel()

    # 1. Strict [t0, t1] call crop (NO ambient padding!)
    if t0 is not None and t1 is not None:
        i0 = max(0, int(round((float(t0) - float(x_start_s)) * fs_in)))
        i1 = min(arr.size, int(round((float(t1) - float(x_start_s)) * fs_in)))
        if i1 - i0 >= 16:
            arr = arr[i0:i1]

    # 2. Resample to common target_fs BEFORE STFT / Mel / PCEN!
    x_rs = resample_audio(arr, fs_in=fs_in, fs_out=target_fs)
    x_rs = x_rs - float(np.mean(x_rs))
    rms = float(np.sqrt(np.mean(x_rs ** 2)) + 1e-12)
    x_rs = x_rs / rms

    # 3. Fixed physical STFT window (~10.7 ms at 48 kHz -> 512 samples)
    nperseg = min(512, max(64, int(round(0.010667 * target_fs))))
    if x_rs.size < nperseg:
        x_rs = np.pad(x_rs, (0, nperseg - x_rs.size), mode="constant")
    hop = max(16, nperseg // 4)
    freqs, _, Z = signal.stft(
        x_rs, fs=target_fs, window="hann", nperseg=nperseg, noverlap=nperseg - hop, boundary="zeros"
    )
    mag = np.abs(Z)
    fmax_eff = min(float(fmax_hz), 0.45 * target_fs)
    fmin_eff = min(float(fmin_hz), 0.5 * fmax_eff)

    fb = _build_mel_filterbank(freqs, n_mels=n_mels, fmin_hz=fmin_eff, fmax_hz=fmax_eff)
    mel_e = fb @ (mag ** 2)
    pcen = _apply_pcen(np.sqrt(mel_e + 1e-12))

    v = np.concatenate([np.mean(pcen, axis=1), np.std(pcen, axis=1)])
    v = (v - float(np.mean(v))) / (float(np.std(v)) + 1e-9)
    return v.astype(np.float64)


# ---------------------------------------------------------------------------
# Click-Train & Terminal Foraging Buzz Event Tracker (ICI < 15 ms -> buzz)
# ---------------------------------------------------------------------------

def track_click_trains_and_buzzes(
    click_events: Sequence[Dict[str, Any]],
    chunk_offset_s: float = 0.0,
    scale_factor: float = 1.0,
    buzz_ici_ms: float = 15.0,
    max_train_gap_s: float = 0.35,
    min_clicks: int = 4,
    default_f_peak_hz: float = 32000.0,
) -> List[Dict[str, Any]]:
    """Group broadband echolocation clicks from `core.peel_clicks(...)` into structured
    `click_train` (search ICI >= buzz_ici_ms) and `terminal_buzz` (foraging ICI < buzz_ici_ms)
    events so `WAVE-GPT` captures `click_train -> terminal_buzz` and `whistle <-> buzz` transitions.

    Parameters
    ----------
    click_events : sequence of dict
        Each dict contains at least `"t_s"` (in virtual/chunk seconds) and optional `"snr_mad"`.
    buzz_ici_ms : float
        Inter-click interval threshold separating terminal foraging buzzes (`< 15 ms`)
        from regular echolocation search click trains (`>= 15 ms`).
    """
    if not click_events or len(click_events) < min_clicks:
        return []

    times = sorted(float(c["t_s"]) * float(scale_factor) for c in click_events if "t_s" in c)
    if len(times) < min_clicks:
        return []

    # 1. Split into bouts separated by > max_train_gap_s
    bouts: List[List[float]] = []
    cur_bout: List[float] = [times[0]]
    for t_val in times[1:]:
        if (t_val - cur_bout[-1]) > max_train_gap_s:
            if len(cur_bout) >= min_clicks:
                bouts.append(cur_bout)
            cur_bout = [t_val]
        else:
            cur_bout.append(t_val)
    if len(cur_bout) >= min_clicks:
        bouts.append(cur_bout)

    # 2. Within each bout, segment contiguous search click-train vs terminal-buzz sub-runs
    buzz_ici_s = float(buzz_ici_ms) * 1e-3
    out_events: List[Dict[str, Any]] = []

    for bout in bouts:
        icis = np.diff(np.asarray(bout, dtype=np.float64))
        if icis.size < (min_clicks - 1):
            continue
        is_buzz = icis < buzz_ici_s

        # Run-length encode is_buzz over intervals
        runs: List[Tuple[bool, int, int]] = []
        r_start = 0
        for idx in range(1, is_buzz.size):
            if bool(is_buzz[idx]) != bool(is_buzz[r_start]):
                runs.append((bool(is_buzz[r_start]), r_start, idx))
                r_start = idx
        runs.append((bool(is_buzz[r_start]), r_start, int(is_buzz.size)))

        # Emit each run with at least (min_clicks - 1) intervals (i.e. >= min_clicks clicks)
        for buzz_flag, i0, i1 in runs:
            n_intervals = i1 - i0
            if n_intervals < (min_clicks - 1):
                continue
            seg_times = bout[i0:i1 + 1]
            seg_icis = icis[i0:i1]
            med_ici_s = float(np.median(seg_icis))
            med_ici_ms = med_ici_s * 1000.0
            f_rep_hz = 1.0 / max(med_ici_s, 1e-4)
            t0_phys = float(chunk_offset_s + seg_times[0])
            t1_phys = float(chunk_offset_s + seg_times[-1])
            dur_s = max(0.008, t1_phys - t0_phys)

            # Encode click-rate evolution contour (scaled to carrier band) for FSQ shape
            inst_rates = 1.0 / np.maximum(seg_icis, 1e-4)
            ct_mid = [round(float(chunk_offset_s + 0.5 * (seg_times[k] + seg_times[k + 1])), 5) for k in range(seg_icis.size)]
            cf_rate = [round(float(r), 2) for r in inst_rates]

            out_events.append({
                "physics_class": "terminal_buzz" if buzz_flag else "click_train",
                "verdict": "impulse",
                "t0": round(t0_phys, 5),
                "t1": round(t1_phys, 5),
                "dur_s": round(dur_s, 5),
                "n_clicks": int(len(seg_times)),
                "median_ici_ms": round(med_ici_ms, 3),
                "f_rep_hz": round(f_rep_hz, 2),
                "f_median": round(float(default_f_peak_hz / max(scale_factor, 1e-6)), 1),
                "f_min": round(float(0.5 * default_f_peak_hz / max(scale_factor, 1e-6)), 1),
                "f_max": round(float(1.25 * default_f_peak_hz / max(scale_factor, 1e-6)), 1),
                "best_k_harmonics": 1,
                "biphonic_detected": False,
                "contour_t": ct_mid,
                "contour_f": cf_rate,
            })

    out_events.sort(key=lambda e: e["t0"])
    return out_events

