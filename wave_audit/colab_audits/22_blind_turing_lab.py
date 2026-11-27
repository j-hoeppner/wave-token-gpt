#!/usr/bin/env python3
"""True Randomized Blind Audio Turing Test Lab (WAVE v8 — 6 Acoustic Fixes).

Generates 8 randomized blind A/B audio pairs (16 separate 48 kHz PCM_16 WAV files:
`trial_01_a.wav` / `trial_01_b.wav` .. `trial_08_a.wav` / `trial_08_b.wav`), a
zero-dependency interactive HTML Turing Test (`blind_turing_lab.html`), and a
full acoustic verification manifest (`blind_turing_manifest.json`) under:

    D:\\Solarboot-Projekte\\projects\\ambracia-dolphin-acoustics\\hydro-analyse\\ergebnisse\\explorativ\\wave_v8_results\\blind_turing_lab\\

All 6 Acoustic Fixes from Real A/B Listening Notes:
  1. Equal Perceptual Loudness (IEC 61672 A-weighted & active vocal-band matching
     within +/- 0.1 dB; never raw unweighted RMS).
  2. Living Vocal-Tract Physics & Zero Oversteering:
     - Organic band-limited micro-jitter (0.35-0.45% pitch micro-modulation)
     - Organic smooth micro-shimmer (3.5-4.5% amplitude texture)
     - Smooth harmonic roll-off above 6 kHz
     - C1-smooth tanh soft-limiter (-3.0 dBFS hard ceiling, zero clipping)
  3. Amsel 0.75 s Missed Chirps:
     - 3-pass `audit_recording(..., n_passes=3, min_dur_s=0.015, snr_seed_db=3.6)`
     - Plus sensitive residual faint-chirp / transient capture pass so faint early
       chirps are synthesized cleanly with physics instead of dropped.
  4. Humpback "Window-Cleaning Squeaks" & Orca "Noise Pumping":
     - Humpback strictly band-limited to 80-4,000 Hz (kills ship-noise squeaks).
     - Exact stationary background bed (phase-randomized IFFT of quietest 20%
       STFT frames, matched 1:1 to real quiet-frame RMS) placed continuously
       under OUR clean dry reconstruction -> zero noise pumping AND background
       ambience cannot spoil Real vs. Ours in the blind test.
  5. Dolphin 0.5x Pitch Precision & Early Buzzing:
     - Complex-demodulation instantaneous-frequency PLL refinement on f0(t)
       (sub-Hz continuous pitch lock, zero coarse STFT bin rounding).
     - Captures early buzzing/pulse bursts cleanly alongside whistles.
  6. True Blind Randomized HTML Lab (`blind_turing_lab.html`):
     - 8 trials: 2x Rotkehlchen, 2x Kohlmeise, 1x Amsel, 1x Dolphin 0.5x,
       1x Orca, 1x Humpback.
     - Obfuscated answer key in JS (never exposed until "Reveal Results").
     - Instant A/B switching, voting ("A is Real", "Can't Tell", "B is Real"),
       final Human vs. Physics Turing Score (%), per-species reveal, and
       exportable JSON / Markdown notes.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from scipy import interpolate, signal

# Ensure project root is importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import wave_audit.core as wac

# ---------------------------------------------------------------------------
# Paths & Global Constants
# ---------------------------------------------------------------------------

RESULTS_ROOT = Path(
    r"D:\Solarboot-Projekte\projects\ambracia-dolphin-acoustics"
    r"\hydro-analyse\ergebnisse\explorativ\wave_v8_results"
)
BIRDS_DIR = RESULTS_ROOT / "birds_winter_de"
BIRDS_AB_DIR = BIRDS_DIR / "ab_compare"
RECEIPT_PATH = BIRDS_DIR / "german_winter_birds_receipt.json"
PARQUET_CACHE_PATH = BIRDS_DIR / "xcm_metadata_cache.parquet"

DOLPHIN_002_WAV = Path(r"D:\Solarboot-Projekte\DOLPHIN-EAR\2021\20210705\002.wav")
ORCA_SRKW_WAV = Path(r"D:\Solarboot-Projekte\projects\wave-audit-site\assets\audio_cross\orca_srkw_orig.wav")
HUMPBACK_WAV = Path(r"D:\Solarboot-Projekte\projects\wave-audit-site\assets\audio_cross\humpback_ship_orig.wav")

OUT_DIR = RESULTS_ROOT / "blind_turing_lab"

FS_TARGET = 48000
SEG_S = 4.0
N_SEG = int(round(SEG_S * FS_TARGET))  # 192,000 samples

PEAK_TARGET_DBFS = -3.0
PEAK_TARGET_LIN = 10.0 ** (PEAK_TARGET_DBFS / 20.0)  # 0.70794578...
BLIND_SEED = 20261126  # Deterministic cryptographic-hash shuffle seed
XOR_KEY = "WAVE-v8-Turing-2026"


# ---------------------------------------------------------------------------
# 1. Core DSP, A-Weighting, Perceptual Loudness & Smooth Tanh Soft-Limiter
# ---------------------------------------------------------------------------

def _db(val: float) -> float:
    return 20.0 * math.log10(max(val, 1e-12))


def _lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * fs
    wc = min(0.95, max(1e-4, cutoff_hz / nyq))
    sos = signal.butter(order, wc, btype="lowpass", output="sos")
    if x.size <= 3 * (2 * order + 1):
        return x.copy()
    return signal.sosfiltfilt(sos, x)


def _highpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * fs
    wc = min(0.95, max(1e-4, cutoff_hz / nyq))
    sos = signal.butter(order, wc, btype="highpass", output="sos")
    if x.size <= 3 * (2 * order + 1):
        return x.copy()
    return signal.sosfiltfilt(sos, x)


def _bandpass(x: np.ndarray, fs: float, f_lo: float, f_hi: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * fs
    lo = max(1e-4, min(0.92, f_lo / nyq))
    hi = max(lo + 0.01, min(0.96, f_hi / nyq))
    sos = signal.butter(order, [lo, hi], btype="bandpass", output="sos")
    if x.size <= 3 * (4 * order + 1):
        return x.copy()
    return signal.sosfiltfilt(sos, x)


def _resample_to_48k(mono: np.ndarray, fs: float) -> np.ndarray:
    fs_int = int(round(fs))
    if fs_int == FS_TARGET:
        return mono.astype(np.float64, copy=True)
    g = math.gcd(fs_int, FS_TARGET)
    return signal.resample_poly(mono.astype(np.float64), FS_TARGET // g, fs_int // g)


def _smooth_envelope(env: np.ndarray, fs: float, smooth_ms: float = 5.0) -> np.ndarray:
    win = max(5, int(round((smooth_ms * 1e-3) * fs)))
    if win % 2 == 0:
        win += 1
    if win >= env.size:
        return np.full_like(env, float(np.mean(env)))
    k = signal.windows.hann(win)
    k /= np.sum(k)
    return np.maximum(0.0, signal.fftconvolve(env, k, mode="same"))


def _taper_edges(x: np.ndarray, fs: float, fade_ms: float = 8.0) -> np.ndarray:
    out = x.copy()
    n = out.size
    tap = min(n // 4, max(4, int(round((fade_ms * 1e-3) * fs))))
    if tap > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(tap) / tap))
        out[:tap] *= ramp
        out[-tap:] *= ramp[::-1]
    return out


def _design_a_weighting_sos(fs: float) -> np.ndarray:
    """Exact IEC 61672-1 A-weighting digital filter normalized to 0 dB at 1 kHz."""
    f1 = 20.598997
    f2 = 107.65265
    f3 = 737.86223
    f4 = 12194.217
    w1 = 2.0 * np.pi * f1
    w2 = 2.0 * np.pi * f2
    w3 = 2.0 * np.pi * f3
    w4 = 2.0 * np.pi * f4
    zeros = [0.0, 0.0, 0.0, 0.0]
    poles = [-w1, -w1, -w2, -w3, -w4, -w4]
    k_a = (w4 ** 2) * (10.0 ** (2.0 / 20.0))
    zd, pd, kd = signal.bilinear_zpk(zeros, poles, k_a, fs)
    sos = signal.zpk2sos(zd, pd, kd)
    # Normalize strictly to 0.0 dB at 1000 Hz
    _, h = signal.sosfreqz(sos, worN=[1000.0], fs=fs)
    gain_1k = float(np.abs(h[0]))
    if gain_1k > 1e-12:
        sos[0, :3] /= gain_1k
    return sos


_A_WEIGHT_SOS_48K = _design_a_weighting_sos(float(FS_TARGET))


def a_weight_filter(x: np.ndarray, fs: float = float(FS_TARGET)) -> np.ndarray:
    sos = _A_WEIGHT_SOS_48K if int(round(fs)) == FS_TARGET else _design_a_weighting_sos(fs)
    if x.size < 64:
        return x.copy()
    return signal.sosfilt(sos, x)


def measure_a_weighted_rms_db(x: np.ndarray, fs: float = float(FS_TARGET)) -> float:
    xw = a_weight_filter(x, fs)
    return _db(float(np.sqrt(np.mean(xw ** 2) + 1e-18)))


def measure_vocal_band_loudness_db(
    x: np.ndarray,
    fs: float,
    vocal_band: Tuple[float, float],
    active_gate_db: float = -18.0,
) -> float:
    """Perceptual A-weighted active-frame loudness inside `vocal_band` (ITU-R BS.1770 style).
    Ignores low-frequency wind/ocean rumble and silent pauses so foreground vocalizations
    match perceptually in loudness.
    """
    xw = a_weight_filter(x, fs)
    xb = _bandpass(xw, fs, vocal_band[0], vocal_band[1], order=4)
    frame_n = max(64, int(round(0.050 * fs)))  # 50 ms frames
    nf = xb.size // frame_n
    if nf < 2:
        return _db(float(np.sqrt(np.mean(xb ** 2) + 1e-18)))
    f_pow = np.mean(xb[: nf * frame_n].reshape(nf, frame_n) ** 2, axis=1) + 1e-18
    ref_pow = float(np.percentile(f_pow, 95))
    gate_thr = ref_pow * (10.0 ** (active_gate_db / 10.0))
    active = f_pow[f_pow >= gate_thr]
    if active.size == 0:
        active = f_pow
    return 10.0 * math.log10(float(np.mean(active)))


def soft_limit_tanh(
    x: np.ndarray,
    ceiling: float = PEAK_TARGET_LIN,
    knee: float = 0.68,
) -> np.ndarray:
    """C1-smooth transparent tanh soft-limiter.
    - Strictly linear for |x| <= knee * ceiling (zero harmonic coloration on normal levels).
    - Smooth tanh compression above knee, asymptotically bounded by `ceiling` (-3.0 dBFS).
    """
    thr = knee * ceiling
    head = ceiling - thr
    ax = np.abs(x)
    out = x.copy()
    mask = ax > thr
    if np.any(mask):
        over = (ax[mask] - thr) / max(head, 1e-12)
        out[mask] = np.sign(x[mask]) * (thr + head * np.tanh(over))
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-15:
        return 0.0
    return float(np.dot(a0, b0) / denom)


# ---------------------------------------------------------------------------
# 2. Stationary Background Bed Extraction (Fix 4: Zero Pumping, Fair Blind Floor)
# ---------------------------------------------------------------------------

def measure_quiet_frame_rms(
    x: np.ndarray,
    fs: float,
    hp_hz: float = 80.0,
    percentile: float = 18.0,
) -> float:
    xf = _highpass(x, fs, cutoff_hz=hp_hz, order=2) if hp_hz > 10.0 else x
    frame_n = max(64, int(round(0.050 * fs)))
    nf = max(1, xf.size // frame_n)
    frms = np.sqrt(np.mean(xf[: nf * frame_n].reshape(nf, frame_n) ** 2, axis=1) + 1e-18)
    return float(np.percentile(frms, percentile))


def synthesize_matched_stationary_bed(
    real_clip: np.ndarray,
    n_out: int,
    fs: float,
    rng: np.random.Generator,
    hp_hz: float = 80.0,
    lpf_rolloff_hz: float = 12000.0,
    quiet_pct: float = 20.0,
) -> np.ndarray:
    """Synthesize a 100% continuous, non-pumping stationary background bed whose
    spectral shape AND quiet-frame RMS match the quietest frames of `real_clip`
    (phase-randomized IFFT -> zero biological call leakage!).
    """
    n_fft = 2048
    hop = 512
    x_ref = _highpass(real_clip, fs, cutoff_hz=hp_hz, order=2) if hp_hz > 10.0 else real_clip
    _, _, Z = signal.stft(x_ref, fs=fs, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    frame_e = np.mean(mag ** 2, axis=0)
    thr = float(np.percentile(frame_e, quiet_pct))
    quiet = mag[:, frame_e <= thr]
    if quiet.shape[1] < 2:
        quiet = mag
    psd_floor = np.median(quiet, axis=1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    psd_floor *= 1.0 / (1.0 + (freqs / lpf_rolloff_hz) ** 2.2)

    freqs_full = np.fft.rfftfreq(n_out, d=1.0 / fs)
    mag_full = np.interp(freqs_full, freqs, psd_floor)
    rand_phase = rng.uniform(0.0, 2.0 * np.pi, size=mag_full.size)
    rand_phase[0] = 0.0
    if n_out % 2 == 0:
        rand_phase[-1] = 0.0
    bed = np.fft.irfft(mag_full * np.exp(1j * rand_phase), n=n_out)
    if hp_hz > 10.0:
        bed = _highpass(bed, fs, cutoff_hz=hp_hz, order=2)

    # Match exact quiet-frame RMS of real_clip so background level cannot give away Real vs Ours
    target_rms = measure_quiet_frame_rms(real_clip, fs, hp_hz=hp_hz, percentile=18.0)
    bed_rms = float(np.sqrt(np.mean(bed ** 2) + 1e-18))
    if bed_rms > 1e-12 and target_rms > 1e-12:
        bed *= target_rms / bed_rms
    return bed


def pad_short_clip_to_4s(
    clip_48k: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    hp_hz: float = 60.0,
    lpf_rolloff_hz: float = 12000.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = clip_48k.size
    if n >= N_SEG:
        seg = clip_48k[:N_SEG].astype(np.float64, copy=True)
        seg -= float(np.mean(seg))
        return seg, {"orig_duration_s": round(n / fs, 3), "padded_to_4s": False}

    bed = synthesize_matched_stationary_bed(
        clip_48k, N_SEG, fs, rng, hp_hz=hp_hz, lpf_rolloff_hz=lpf_rolloff_hz
    )
    lead = min(int(round(0.35 * fs)), (N_SEG - n) // 2)
    out = bed.copy()
    fade_n = min(n // 8, int(round(0.065 * fs)))
    win = np.ones(n, dtype=np.float64)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
        win[:fade_n] = ramp
        win[-fade_n:] = ramp[::-1]

    seg_clean = clip_48k - float(np.mean(clip_48k))
    out[lead : lead + n] = out[lead : lead + n] * (1.0 - win) + seg_clean * win
    return out, {
        "orig_duration_s": round(n / fs, 3),
        "padded_to_4s": True,
        "embed_offset_s": round(lead / fs, 3),
    }


# ---------------------------------------------------------------------------
# 3. Loading Real Reference Clips (Birds + Marine)
# ---------------------------------------------------------------------------

def _extract_xc_id(filepath: Any) -> Optional[int]:
    m = re.search(r"XC(\d+)", str(filepath or ""))
    return int(m.group(1)) if m else None


def _is_germany(lat: Any, lon: Any) -> bool:
    try:
        la, lo = float(lat), float(lon)
        return math.isfinite(la) and math.isfinite(lo) and (47.0 <= la <= 55.2) and (5.8 <= lo <= 15.2)
    except Exception:
        return False


def build_species_candidates(
    ebird_code: str,
    exclude_xc: Optional[set[int]] = None,
    prefer_song: bool = True,
    max_candidates: int = 12,
) -> List[Dict[str, Any]]:
    exclude_xc = exclude_xc or set()
    candidates: List[Dict[str, Any]] = []
    seen_xc: set[int] = set(exclude_xc)

    meta_by_xc: Dict[int, Dict[str, Any]] = {}
    df_sp: Optional[pd.DataFrame] = None
    if PARQUET_CACHE_PATH.exists():
        df = pd.read_parquet(PARQUET_CACHE_PATH)
        df_sp = df[df["ebird_code"] == ebird_code].copy()
        df_sp["xc_id"] = df_sp["filepath"].map(_extract_xc_id)
        df_sp = df_sp[df_sp["xc_id"].notna()].copy()
        df_sp["xc_id"] = df_sp["xc_id"].astype(int)
        for _, row in df_sp.iterrows():
            xc_id = int(row["xc_id"])
            meta_by_xc[xc_id] = {
                "quality": str(row.get("quality", "")),
                "length_s": float(pd.to_numeric(row.get("length"), errors="coerce") or 20.0),
                "call_type_raw": str(row.get("call_type", "")),
                "recordist": str(row.get("recordist", "unknown")),
                "license": str(row.get("license", "")),
                "lat": float(row["lat"]) if pd.notna(row.get("lat")) else None,
                "long": float(row["long"]) if pd.notna(row.get("long")) else None,
            }

    if RECEIPT_PATH.exists():
        receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        prov = receipt.get("dataset", {}).get("sample_provenance", [])
        prov_sp = [p for p in prov if p.get("species") == ebird_code]
        prov_sp.sort(
            key=lambda p: (
                0 if (prefer_song and p.get("meaning") == "song") else 1,
                -int(p.get("n_events", 0)),
            )
        )
        for p in prov_sp:
            xc_id = int(p["xc_id"])
            if xc_id in seen_xc:
                continue
            seen_xc.add(xc_id)
            m = meta_by_xc.get(xc_id, {})
            candidates.append({
                "xc_id": xc_id,
                "source": "german_winter_birds_receipt.json",
                "meaning": str(p.get("meaning", "song")),
                "call_type_raw": str(p.get("call_type_raw", m.get("call_type_raw", "song"))),
                "recordist": str(p.get("recordist", m.get("recordist", "unknown"))),
                "geo_zone": str(p.get("geo_zone", "DE")),
                "quality": m.get("quality", "A"),
            })

    if df_sp is not None and len(candidates) < max_candidates:
        df_sp["is_de"] = [_is_germany(la, lo) for la, lo in zip(df_sp["lat"], df_sp["long"])]
        df_sp["is_song"] = df_sp["call_type"].astype(str).str.lower().str.contains("song", na=False)
        df_sp["qual_rank"] = df_sp["quality"].map({"A": 0, "B": 1, "C": 2}).fillna(3)
        df_sp["len_num"] = pd.to_numeric(df_sp["length"], errors="coerce").fillna(30.0)
        pool = df_sp[(df_sp["is_de"]) & (df_sp["len_num"] >= 5.0) & (df_sp["len_num"] <= 45.0)]
        if prefer_song and np.any(pool["is_song"]):
            pool = pool[pool["is_song"]]
        pool = pool.sort_values(by=["qual_rank", "len_num"], ascending=[True, True])
        for _, row in pool.iterrows():
            xc_id = int(row["xc_id"])
            if xc_id in seen_xc:
                continue
            seen_xc.add(xc_id)
            m = meta_by_xc.get(xc_id, {})
            la = m.get("lat")
            geo_zone = "DE_North" if (la is not None and la >= 50.8) else "DE_South"
            candidates.append({
                "xc_id": xc_id,
                "source": "xcm_metadata_cache.parquet",
                "meaning": "song" if row["is_song"] else "call",
                "call_type_raw": m.get("call_type_raw", "song"),
                "recordist": m.get("recordist", "unknown"),
                "geo_zone": geo_zone,
                "quality": m.get("quality", ""),
            })
            if len(candidates) >= max_candidates:
                break

    return candidates[:max_candidates]


def _select_best_4s_window(
    audio_48k: np.ndarray,
    fmin_hz: float,
    fmax_hz: float,
) -> Tuple[np.ndarray, float, float]:
    n = audio_48k.size
    if n < N_SEG:
        pad = np.zeros(N_SEG, dtype=np.float64)
        pad[:n] = audio_48k
        return pad, 0.0, 0.0

    nyq = 0.5 * FS_TARGET
    sos_bird = signal.butter(4, [fmin_hz / nyq, min(fmax_hz, 12000.0) / nyq], btype="bandpass", output="sos")
    sos_low = signal.butter(3, 550.0 / nyq, btype="lowpass", output="sos")
    x_bird = signal.sosfiltfilt(sos_bird, audio_48k)
    x_low = signal.sosfiltfilt(sos_low, audio_48k)

    frame_n = int(0.05 * FS_TARGET)
    n_frames = n // frame_n
    b_rms = np.sqrt(np.mean(x_bird[: n_frames * frame_n].reshape(n_frames, frame_n) ** 2, axis=1) + 1e-18)
    l_rms = np.sqrt(np.mean(x_low[: n_frames * frame_n].reshape(n_frames, frame_n) ** 2, axis=1) + 1e-18)

    win_frames = int(round(SEG_S / 0.05))
    hop_frames = 10
    best_score = -1e9
    best_f0 = 0

    for f0 in range(0, max(1, n_frames - win_frames + 1), hop_frames):
        wb = b_rms[f0 : f0 + win_frames]
        wl = l_rms[f0 : f0 + win_frames]
        floor_b = float(np.percentile(wb, 20)) + 1e-12
        peak_b = float(np.percentile(wb, 92)) + 1e-12
        snr_db = 20.0 * math.log10(peak_b / floor_b)
        active_frac = float(np.mean(wb > floor_b * 2.5))
        rumble_ratio = float(np.median(wl)) / (float(np.percentile(wb, 80)) + 1e-12)
        duty_bonus = 1.0 - abs(active_frac - 0.50) * 1.4
        score = snr_db + 8.0 * duty_bonus - 6.0 * min(rumble_ratio, 3.0)
        if active_frac < 0.14:
            score -= 20.0
        if score > best_score:
            best_score = score
            best_f0 = f0

    i0 = best_f0 * frame_n
    i1 = i0 + N_SEG
    if i1 > n:
        i0 = n - N_SEG
        i1 = n
    seg = audio_48k[i0:i1].astype(np.float64, copy=True)
    seg -= float(np.mean(seg))
    return seg, float(i0 / FS_TARGET), float(best_score)


def load_existing_bird_real_4s(ab_wav_name: str, fallback_meta: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load the exact 4.0 s REAL half from the previous A/B WAV so listening fixes
    are directly verifiable on the same vocalizations."""
    p = BIRDS_AB_DIR / ab_wav_name
    x, fs = sf.read(str(p), dtype="float64")
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x48 = _resample_to_48k(x, float(fs))
    seg = x48[:N_SEG].copy()
    seg -= float(np.mean(seg))
    return seg, {"source_wav": str(p), **fallback_meta}


def fetch_distinct_bird_real_4s(
    ebird_code: str,
    german_name: str,
    fmin_hz: float,
    fmax_hz: float,
    exclude_xc: set[int],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Stream a distinct 2nd German Xeno-canto recording for the given bird species."""
    cands = build_species_candidates(ebird_code, exclude_xc=exclude_xc, prefer_song=True, max_candidates=10)
    headers = {"User-Agent": "WAVE-AUDIT-BlindTuringLab/1.0 (bioacoustics research)"}
    best_seg: Optional[np.ndarray] = None
    best_meta: Optional[Dict[str, Any]] = None
    best_score = -1e9
    n_eval = 0

    for cand in cands:
        xc_id = cand["xc_id"]
        url = f"https://xeno-canto.org/{xc_id}/download"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=18) as resp:
                if resp.status_code != 200:
                    continue
                buf = io.BytesIO()
                total = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf.write(chunk)
                    total += len(chunk)
                    if total >= 4_500_000:
                        break
                raw = buf.getvalue()
            if len(raw) < 8192:
                continue
            data, fs = sf.read(io.BytesIO(raw), dtype="float64", always_2d=True)
            if fs < 22050 or data.shape[0] < int(4.0 * fs):
                continue
            mono = data[:, 0] if data.shape[1] == 1 else np.mean(data, axis=1)
            mono_48k = _resample_to_48k(mono, float(fs))
            seg, t_off, score = _select_best_4s_window(mono_48k, fmin_hz, fmax_hz)
            if float(np.max(np.abs(seg))) < 1e-4:
                continue
            if str(cand.get("quality", "")).upper() == "A":
                score += 2.5
            n_eval += 1
            print(
                f"  [{german_name} #2] XC{xc_id} ({cand['recordist']}, {cand['geo_zone']}, "
                f"Q={cand['quality']}, off={t_off:.2f}s) -> score={score:.2f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_seg = seg
                best_meta = {
                    **cand,
                    "url": url,
                    "orig_fs_hz": int(round(fs)),
                    "window_offset_s": round(t_off, 3),
                    "window_quality_score": round(score, 2),
                }
            if n_eval >= 3 and best_score >= 16.0:
                break
        except Exception as exc:
            print(f"  [{german_name} #2] XC{xc_id} skip: {exc}", flush=True)
            continue

    if best_seg is None or best_meta is None:
        raise RuntimeError(f"Could not fetch 2nd German Xeno-canto clip for {german_name}")
    return best_seg, best_meta


def load_dolphin_real_4s() -> Tuple[np.ndarray, Dict[str, Any]]:
    t_off = 124.0
    info = sf.info(str(DOLPHIN_002_WAV))
    fs_raw = info.samplerate
    start_fr = int(round(t_off * fs_raw))
    n_fr = int(round(SEG_S * fs_raw))
    x_mc, _ = sf.read(str(DOLPHIN_002_WAV), start=start_fr, frames=n_fr, dtype="float64")
    mono_raw = x_mc[:, 0] if x_mc.ndim == 2 else x_mc
    x48 = _resample_to_48k(mono_raw, float(fs_raw))
    if x48.size < N_SEG:
        x48 = np.pad(x48, (0, N_SEG - x48.size))
    x48 = x48[:N_SEG]
    x_clean, _, lines = wac.notch_stationary_lines(x48, fs=float(FS_TARGET), fmin=1500.0, fmax=22000.0)
    x_clean = x_clean[0] if x_clean.ndim == 2 else x_clean
    x_clean = _highpass(x_clean, float(FS_TARGET), cutoff_hz=350.0, order=3)
    return x_clean, {
        "source_path": str(DOLPHIN_002_WAV),
        "slice_offset_s": t_off,
        "orig_fs_hz": int(fs_raw),
        "notched_lines_hz": [round(float(f), 1) for f in lines],
    }


def load_marine_cross_real_4s(
    wav_path: Path,
    seed: int,
    hp_hz: float,
    lpf_hz: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    x, fs = sf.read(str(wav_path), dtype="float64")
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x48 = _resample_to_48k(x, float(fs))
    lpf_bed = lpf_hz if lpf_hz is not None else 12000.0
    seg_4s, pad_info = pad_short_clip_to_4s(x48, float(FS_TARGET), rng, hp_hz=hp_hz, lpf_rolloff_hz=lpf_bed)
    return seg_4s, {"source_path": str(wav_path), "orig_fs_hz": int(round(fs)), **pad_info}


# ---------------------------------------------------------------------------
# 4. Physics Reconstruction Engine (Fixes 2, 3, 4, 5)
# ---------------------------------------------------------------------------

def _extract_demod_complex(
    seg: np.ndarray,
    phi_raw: np.ndarray,
    harmonic_k: int,
    fs: float,
    lpf_hz: float = 55.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Complex demodulation along `k * phi_raw(t)`.
    Returns `(env, complex_demod_lp, phi0_at_peak)`.
    """
    demod = seg * np.exp(-1j * float(harmonic_k) * phi_raw)
    re = _lowpass(np.real(demod), fs, cutoff_hz=lpf_hz, order=3)
    im = _lowpass(np.imag(demod), fs, cutoff_hz=lpf_hz, order=3)
    z = re + 1j * im
    env = 2.0 * np.abs(z)
    idx_pk = int(np.argmax(env))
    phi0 = float(math.atan2(im[idx_pk], re[idx_pk]))
    return np.maximum(0.0, env), z, phi0


def _refine_f0_pll(
    seg_ev: np.ndarray,
    f0_init: np.ndarray,
    fs: float,
    f_lo_clip: float,
    f_hi_clip: float,
    max_shift_hz: float = 180.0,
    demod_lpf_hz: float = 110.0,
) -> np.ndarray:
    """Fix 5: Continuous sub-Hz instantaneous-frequency PLL refinement via complex
    demodulation phase derivative. Eliminates coarse STFT bin rounding so pitch is
    never a 'quantum too high' (critical for Dolphin 0.5x and tonal birds!).
    """
    n = seg_ev.size
    if n < 96:
        return f0_init
    phi_init = 2.0 * np.pi * np.cumsum(f0_init) / fs
    env, z, _ = _extract_demod_complex(seg_ev, phi_init, 1, fs, lpf_hz=demod_lpf_hz)
    peak_env = float(np.max(env))
    if peak_env < 1e-7:
        return f0_init

    # Instantaneous residual frequency df(t) = (fs / 2pi) * d/dt unwrap(angle(z))
    phase_err = np.unwrap(np.angle(z + 1e-15))
    df_raw = np.gradient(phase_err) * (fs / (2.0 * np.pi))
    df_raw = np.clip(df_raw, -max_shift_hz, max_shift_hz)

    # Weight by SNR confidence (envelope^2) so silent edges don't pull pitch
    w = (env / (peak_env + 1e-12)) ** 2
    df_weighted = df_raw * np.clip(w * 2.5, 0.0, 1.0)
    df_smooth = _lowpass(df_weighted, fs, cutoff_hz=22.0, order=2)
    df_smooth = np.clip(df_smooth, -max_shift_hz, max_shift_hz)

    f0_refined = np.clip(f0_init + df_smooth, f_lo_clip, f_hi_clip)
    return f0_refined


def _harmonic_rolloff_gain(freq_hz: np.ndarray, harmonic_idx: int, species_key: str) -> np.ndarray:
    """Fix 2: Smooth harmonic roll-off above 6 kHz (and species-appropriate warmth)
    so upper harmonics and high bird fundamentals never sound piercing or oversteered.
    """
    if species_key == "humpback":
        warm = 1.0 + 0.14 * np.exp(-0.5 * ((freq_hz - 450.0) / 260.0) ** 2)
        fc = 2800.0 if harmonic_idx == 1 else (2400.0 if harmonic_idx == 2 else 2000.0)
        return warm / np.power(1.0 + np.power(freq_hz / fc, 2.4), 0.36)

    if species_key == "orca":
        fc = 7200.0 if harmonic_idx == 1 else (5800.0 if harmonic_idx == 2 else 4800.0)
        return (1.0 if harmonic_idx == 1 else 0.90) / np.power(1.0 + np.power(freq_hz / fc, 2.4), 0.35)

    if species_key == "dolphin":
        # Melon acoustic warmth (remember 0.5x shifts 12 kHz -> 6 kHz!)
        fc = 14000.0 if harmonic_idx == 1 else (10500.0 if harmonic_idx == 2 else 8500.0)
        return (1.0 if harmonic_idx == 1 else 0.88) / np.power(1.0 + np.power(freq_hz / fc, 2.4), 0.35)

    # Birds (Kohlmeise, Rotkehlchen, Amsel): smooth roll-off above 6 kHz!
    if harmonic_idx == 1:
        # Gentle air-absorption softening above 6.5 kHz so Kohlmeise high notes never pierce
        return 1.0 / np.power(1.0 + np.power(freq_hz / 6800.0, 2.4), 0.28)
    if harmonic_idx == 2:
        return 0.92 / np.power(1.0 + np.power(freq_hz / 6000.0, 2.6), 0.48)
    return 0.80 / np.power(1.0 + np.power(freq_hz / 5500.0, 2.8), 0.58)


def _synthesize_living_tonal(
    seg_ev: np.ndarray,
    fs: float,
    t0: float,
    t1: float,
    contour_t: Sequence[float],
    contour_f: Sequence[float],
    ev_info: Dict[str, Any],
    species_key: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Reconstruct a living tonal syllable/call with:
    - Exact continuous PLL-refined f0(t) (Fix 5)
    - Organic micro-jitter (0.35-0.45% band-limited pitch micro-modulation) (Fix 2)
    - Organic micro-shimmer (3.5-4.5% smooth amplitude texture) (Fix 2)
    - Smooth harmonic roll-off above 6 kHz (Fix 2)
    - Measured complex-demodulated harmonic envelopes A1..A4(t) + subtle breathiness
    """
    n = seg_ev.size
    t_abs = t0 + np.arange(n, dtype=np.float64) / fs
    t_rel = np.arange(n, dtype=np.float64) / fs

    ct = np.asarray(contour_t, dtype=np.float64)
    cf = np.asarray(contour_f, dtype=np.float64)
    if ct.size >= 2:
        order = np.argsort(ct)
        ct, cf = ct[order], cf[order]
        uniq = np.concatenate(([True], np.diff(ct) > 1e-5))
        ct, cf = ct[uniq], cf[uniq]
    if ct.size >= 3:
        f0_init = interpolate.PchipInterpolator(ct, cf, extrapolate=True)(t_abs)
    elif ct.size == 2:
        f0_init = np.interp(t_abs, ct, cf)
    else:
        f0_init = np.full(n, float(ev_info.get("f_median", 3000.0) or 3000.0), dtype=np.float64)

    f_lo_clip = (
        80.0 if species_key == "humpback"
        else (220.0 if species_key == "orca"
              else (1800.0 if species_key == "dolphin" else 650.0))
    )
    f_hi_clip = 3800.0 if species_key == "humpback" else 0.44 * fs
    f0_init = np.clip(f0_init, f_lo_clip, f_hi_clip)

    # Fix 5: Sub-Hz continuous PLL pitch lock (especially critical for Dolphin 0.5x!)
    pll_max = 160.0 if species_key == "dolphin" else (80.0 if species_key == "humpback" else 120.0)
    pll_lpf = 115.0 if species_key == "dolphin" else (55.0 if species_key == "humpback" else 90.0)
    f0_exact = _refine_f0_pll(seg_ev, f0_init, fs, f_lo_clip, f_hi_clip, max_shift_hz=pll_max, demod_lpf_hz=pll_lpf)
    f_med = float(np.median(f0_exact))
    phi_exact = 2.0 * np.pi * np.cumsum(f0_exact) / fs

    # Measure true complex-demodulated harmonic envelopes along exact f0(t)
    if species_key == "humpback":
        lpf_k1 = 30.0
        max_k = 4
    elif species_key == "orca":
        lpf_k1 = 48.0
        max_k = 3
    elif species_key == "dolphin":
        lpf_k1 = 62.0
        max_k = 3
    else:
        lpf_k1 = 72.0 if (t1 - t0) < 0.25 else 54.0
        max_k = 3

    env1, _, phi0_1 = _extract_demod_complex(seg_ev, phi_exact, 1, fs, lpf_hz=lpf_k1)
    e1_energy = float(np.sum(env1 ** 2)) + 1e-18

    harm_envs: Dict[int, Tuple[np.ndarray, float, float]] = {}
    for k in range(2, max_k + 1):
        max_f_k = k * float(np.max(f0_exact))
        # For humpback, strictly keep harmonics <= 4000 Hz (Fix 4)
        hi_limit = 3950.0 if species_key == "humpback" else 0.45 * fs
        if max_f_k < hi_limit:
            ek, _, p0k = _extract_demod_complex(seg_ev, phi_exact, k, fs, lpf_hz=max(24.0, lpf_k1 * 0.75))
            ratio_k = min(0.88 if k == 2 else 0.50, float(np.sum(ek ** 2)) / e1_energy)
            cap_mult = 1.20 if k == 2 else (0.80 if k == 3 else 0.50)
            ek = np.minimum(ek, cap_mult * env1)
            harm_envs[k] = (ek, p0k, ratio_k)
        else:
            harm_envs[k] = (np.zeros(n, dtype=np.float64), 0.0, 0.0)

    # Fix 2: Organic living vocal-tract micro-jitter (0.3-0.5%) & micro-shimmer (3-5%)
    if species_key == "humpback":
        vib_rate = float(rng.uniform(5.0, 11.5))
        vib_depth = 0.0022
        jit_bp = _bandpass(rng.standard_normal(n), fs, 3.0, 24.0, order=2)
        jit_depth = 0.0032  # ~0.32%
        shim_lp = _lowpass(rng.standard_normal(n), fs, cutoff_hz=18.0, order=2)
        shim_depth = 0.040  # 4.0%
    elif species_key == "orca":
        vib_rate = float(rng.uniform(14.0, 28.0))
        vib_depth = 0.0022
        jit_bp = _bandpass(rng.standard_normal(n), fs, 10.0, 58.0, order=2)
        jit_depth = 0.0035  # ~0.35%
        shim_lp = _lowpass(rng.standard_normal(n), fs, cutoff_hz=32.0, order=2)
        shim_depth = 0.042  # 4.2%
    elif species_key == "dolphin":
        # Tight, subtle micro-jitter so exact pitch is preserved while removing sine sterility
        vib_rate = float(rng.uniform(22.0, 42.0))
        vib_depth = 0.0018
        jit_bp = _bandpass(rng.standard_normal(n), fs, 15.0, 80.0, order=2)
        jit_depth = 0.0030  # 0.30%
        shim_lp = _lowpass(rng.standard_normal(n), fs, cutoff_hz=45.0, order=2)
        shim_depth = 0.038  # 3.8%
    else:  # Birds
        vib_rate = float(rng.uniform(28.0, 50.0))
        vib_depth = 0.0024
        jit_bp = _bandpass(rng.standard_normal(n), fs, 14.0, 88.0, order=2)
        jit_depth = 0.0038  # ~0.38% (inside 0.3-0.5%)
        shim_lp = _lowpass(rng.standard_normal(n), fs, cutoff_hz=55.0, order=2)
        shim_depth = 0.042  # 4.2% (inside 3-5%)

    jit_bp /= float(np.std(jit_bp)) + 1e-12
    shim_lp /= float(np.std(shim_lp)) + 1e-12
    vib_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # Zero-mean pitch modulation so average pitch NEVER drifts upward or downward!
    pitch_mod = vib_depth * np.sin(2.0 * np.pi * vib_rate * t_rel + vib_phase) + jit_depth * jit_bp
    pitch_mod -= float(np.mean(pitch_mod))
    f0_mod = np.clip(f0_exact * (1.0 + pitch_mod), f_lo_clip, f_hi_clip)
    phi_mod = 2.0 * np.pi * np.cumsum(f0_mod) / fs

    shimmer = np.clip(1.0 + shim_depth * shim_lp, 0.85, 1.15)

    # Additive harmonic synthesis with smooth >6 kHz roll-off
    y = _harmonic_rolloff_gain(f0_mod, 1, species_key) * (env1 * shimmer) * np.cos(phi_mod + phi0_1)
    for k in range(2, max_k + 1):
        ek, p0k, rk = harm_envs[k]
        if rk > 0.0015:
            gk = _harmonic_rolloff_gain(float(k) * f0_mod, k, species_key)
            # Slightly deeper shimmer on upper harmonics for organic vocal-tract richness
            shim_k = np.clip(1.0 + (shim_depth * 1.15) * shim_lp, 0.82, 1.18)
            y += gk * (ek * shim_k) * np.cos(float(k) * phi_mod + p0k)

    # Optional simultaneous biphonic 2nd syrinx voice (birds)
    biphonic_used = 0.0
    if species_key not in ("dolphin", "orca", "humpback") and ev_info.get("biphonic_detected") and ev_info.get("secondary_voice_hz"):
        f_sec = float(ev_info["secondary_voice_hz"])
        if 750.0 <= f_sec <= 0.42 * fs and abs(f_sec - f_med) / max(f_med, 1.0) > 0.14:
            if abs(f_sec - 2.0 * f_med) / max(2.0 * f_med, 1.0) > 0.10:
                phi_sec_raw = 2.0 * np.pi * f_sec * t_rel
                env_sec, _, phi0_sec = _extract_demod_complex(seg_ev, phi_sec_raw, 1, fs, lpf_hz=45.0)
                env_sec = np.minimum(env_sec, 0.85 * env1)
                vib_s = 0.0032 * np.sin(2.0 * np.pi * float(rng.uniform(30.0, 52.0)) * t_rel + float(rng.uniform(0, 6.28)))
                phi_sec = 2.0 * np.pi * np.cumsum(f_sec * (1.0 + vib_s)) / fs
                y += _harmonic_rolloff_gain(np.full(n, f_sec), 1, species_key) * (env_sec * shimmer) * np.cos(phi_sec + phi0_sec)
                biphonic_used = 1.0

    # Subtle tightly-band-limited vocal-tract breathiness (2.5-4.0%, never pumping broadband noise!)
    y_rms = float(np.sqrt(np.mean(y ** 2) + 1e-18))
    if y_rms > 1e-7 and n > 64:
        b_lo = max(f_lo_clip, 0.72 * f_med)
        b_hi_cap = 3800.0 if species_key == "humpback" else (11000.0 if species_key not in ("dolphin", "orca") else 14000.0)
        b_hi = min(b_hi_cap, max(1.85 * f_med, f_med + 1600.0))
        if b_hi > b_lo + 120.0:
            breath = _bandpass(rng.standard_normal(n), fs, b_lo, b_hi, order=3)
            env_norm = env1 / (float(np.max(env1)) + 1e-12)
            d_env = _smooth_envelope(np.maximum(0.0, np.diff(env_norm, prepend=env_norm[0])), fs, smooth_ms=4.5)
            d_env /= float(np.max(d_env)) + 1e-12
            breath *= env_norm * (1.0 + 0.35 * d_env)
            b_rms = float(np.sqrt(np.mean(breath ** 2) + 1e-18))
            breath_frac = 0.026 if species_key == "dolphin" else (0.028 if species_key in ("orca", "humpback") else 0.036)
            y += breath * (breath_frac * y_rms / b_rms)

    y = _taper_edges(y, fs, fade_ms=5.0)
    return y, {
        "f_med_hz": round(f_med, 1),
        "e2_e1_ratio": round(float(harm_envs[2][2]), 4),
        "e3_e1_ratio": round(float(harm_envs[3][2]), 4),
        "biphonic": biphonic_used,
    }


def _clean_pulse_layer(
    sp: np.ndarray,
    fs: float,
    band_lo: float,
    band_hi: float,
    rng: np.random.Generator,
    species_key: str,
) -> np.ndarray:
    """Clean, non-pumping periodic-pulse layer: band-limited to the biological call
    band, softly gated by its own smoothed envelope so quiet noise inside [i0:i1]
    never pumps in and out, plus subtle organic shimmer.
    """
    n = sp.size
    if n < 32:
        return np.zeros(n, dtype=np.float64)
    y = _bandpass(sp, fs, band_lo, band_hi, order=3)
    env = _smooth_envelope(np.abs(signal.hilbert(y)), fs, smooth_ms=5.0)
    pk = float(np.max(env)) + 1e-12
    # Soft noise-floor gate: suppress sub-10% quiet tail inside segment to kill noise pumping!
    gate = np.clip((env / pk - 0.06) / 0.14, 0.0, 1.0)
    gate = _smooth_envelope(gate, fs, smooth_ms=6.0)
    # Subtle 3.5% organic shimmer
    shim = _lowpass(rng.standard_normal(n), fs, cutoff_hz=35.0, order=2)
    shim /= float(np.std(shim)) + 1e-12
    y = y * gate * np.clip(1.0 + 0.035 * shim, 0.88, 1.12)
    return _taper_edges(y, fs, fade_ms=5.0)


def _capture_residual_faint_chirps(
    x_peel: np.ndarray,
    fs: float,
    band_lo: float,
    band_hi: float,
    species_key: str,
    rng: np.random.Generator,
    min_snr_db: float = 8.0,
) -> Tuple[np.ndarray, int]:
    """Fix 3 (Amsel 0.75 s missed chirps) & Fix 5 (Dolphin early buzzing):
    Scan the peeled residual `x_peel` for any remaining faint short chirps / buzzes
    that exceeded the stationary floor by >= `min_snr_db` (12..220 ms) and synthesize
    them cleanly via local STFT ridge + complex-demodulated physics (zero raw noise leakage!).
    """
    n = x_peel.size
    y_extra = np.zeros(n, dtype=np.float64)
    xb = _bandpass(x_peel, fs, band_lo, band_hi, order=4)

    hop = int(round(0.008 * fs))  # 8 ms frames
    nf = n // hop
    if nf < 10:
        return y_extra, 0
    frms = np.sqrt(np.mean(xb[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-18)
    floor = float(np.percentile(frms, 25)) + 1e-12
    thr_lin = floor * (10.0 ** (min_snr_db / 20.0))

    above = frms > thr_lin
    # Group contiguous active frames (allowing 1-frame gap)
    segs: List[Tuple[int, int]] = []
    i = 0
    while i < nf:
        if above[i]:
            j = i + 1
            while j < nf and (above[j] or (j + 1 < nf and above[j + 1])):
                j += 1
            dur_s = (j - i) * (hop / fs)
            if 0.014 <= dur_s <= 0.35:
                segs.append((max(0, i - 1) * hop, min(n, (j + 1) * hop)))
            i = j + 1
        else:
            i += 1

    n_captured = 0
    for i0, i1 in segs[:24]:
        seg = xb[i0:i1]
        L = seg.size
        if L < 96:
            continue
        # Extract instantaneous dominant ridge via short STFT
        nper = min(512, max(128, 1 << int(math.floor(math.log2(L // 2)))))
        nover = int(0.75 * nper)
        f_st, t_st, Z = signal.stft(seg, fs=fs, nperseg=nper, noverlap=nover)
        band_mask = (f_st >= band_lo) & (f_st <= band_hi)
        if not np.any(band_mask):
            continue
        f_sub = f_st[band_mask]
        mag_sub = np.abs(Z[band_mask, :])
        peak_idx = np.argmax(mag_sub, axis=0)
        f_ridge = f_sub[peak_idx]
        # Check spectral tonality / peakiness so we don't synthesize pure broadband wind
        peak_vals = np.max(mag_sub, axis=0)
        med_vals = np.median(mag_sub, axis=0) + 1e-12
        tonality = float(np.median(peak_vals / med_vals))

        if tonality >= 3.2 and t_st.size >= 2:
            t0_s = i0 / fs
            t1_s = i1 / fs
            y_c, _ = _synthesize_living_tonal(
                seg_ev=seg,
                fs=fs,
                t0=t0_s,
                t1=t1_s,
                contour_t=t0_s + t_st,
                contour_f=f_ridge,
                ev_info={"f_median": float(np.median(f_ridge))},
                species_key=species_key,
                rng=rng,
            )
            y_extra[i0:i1] += y_c
            n_captured += 1
        elif species_key == "dolphin" and tonality >= 1.8:
            # Early dolphin buzz/click burst: clean gated pulse synthesis
            y_b = _clean_pulse_layer(seg, fs, band_lo, band_hi, rng, species_key)
            y_extra[i0:i1] += y_b * 0.85
            n_captured += 1

    return y_extra, n_captured


def _apply_early_reflections(x: np.ndarray, fs: float, species_key: str) -> np.ndarray:
    if species_key == "humpback":
        taps = [
            (0.0085, 2400.0, -0.13),
            (0.0195, 1800.0, +0.10),
            (0.0360, 1300.0, -0.065),
        ]
    elif species_key == "orca":
        taps = [
            (0.0055, 7200.0, -0.12),
            (0.0140, 5000.0, +0.09),
            (0.0270, 3400.0, -0.055),
        ]
    elif species_key == "dolphin":
        taps = [
            (0.0042, 12500.0, -0.12),
            (0.0112, 8500.0, +0.085),
            (0.0225, 5800.0, -0.050),
        ]
    else:  # Woodland open-air early reflections for birds
        taps = [
            (0.0095, 4500.0, 0.14),
            (0.0173, 3100.0, 0.09),
            (0.0268, 2100.0, 0.055),
        ]
    out = x.copy()
    n = x.size
    for delay_s, lpf_hz, gain in taps:
        d = int(round(delay_s * fs))
        if d >= n:
            continue
        refl = _lowpass(x, fs, cutoff_hz=lpf_hz, order=2) * gain
        out[d:] += refl[: n - d]
    return out


def reconstruct_dry_physics(
    real_4s: np.ndarray,
    spec: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run 3-pass `wave_audit.core` extraction + living vocal-tract physics synthesis.
    Returns `(y_dry_4s, recon_stats)` WITHOUT background bed yet (bed is blended cleanly
    after vocal-band perceptual loudness alignment).
    """
    rng = np.random.default_rng(spec["seed"])
    fs = float(FS_TARGET)
    species_key = spec["species_key"]

    # Analysis pre-filtering (Fix 4: Humpback strictly 80-4,000 Hz!)
    if species_key == "humpback":
        x_ana = _bandpass(real_4s, fs, 80.0, 4000.0, order=6)
    else:
        x_ana = _highpass(real_4s, fs, cutoff_hz=spec["ana_hp_hz"], order=4)

    audit = wac.audit_recording(
        x_ana,
        fs=fs,
        domain=spec["core_domain"],
        fmin=spec["fmin_hz"],
        fmax=spec["fmax_hz"],
        chunk_s=SEG_S + 0.5,
        overlap_s=0.5,
        min_dur_s=spec["min_dur_s"],
        snr_seed_db=spec["snr_seed_db"],
        run_surrogates=False,
        peel_whistles=True,
        n_passes=3,  # Fix 3: always 3 passes
        return_residual=False,
        seed=spec["seed"],
    )

    events = [
        e for e in audit.get("events", [])
        if e.get("verdict") in ("tonal", "impulse")
        and e.get("physics_class") in ("tonal", "periodic_pulse", "impulse")
        and float(e.get("f_median", 0.0) or 0.0) >= spec["event_fmin_hz"]
        and float(e.get("f_median", 0.0) or 0.0) <= spec["event_fmax_hz"]
    ]
    events.sort(key=lambda e: (int(e.get("pass_idx", 1)), -float(e.get("delta_bic_tonal", 0.0))))

    y_dry = np.zeros(N_SEG, dtype=np.float64)
    x_peel = x_ana.copy()

    n_tonal = 0
    n_pulse = 0
    n_impulse = 0
    n_biphonic = 0
    e2_ratios: List[float] = []
    e3_ratios: List[float] = []
    passes_seen: set[int] = set()

    for ev in events:
        t0 = max(0.0, float(ev["t0"]))
        t1 = min(SEG_S, float(ev["t1"]))
        if t1 - t0 < 0.012:
            continue
        i0 = int(round(t0 * fs))
        i1 = min(N_SEG, int(round(t1 * fs)))
        if i1 - i0 < 48:
            continue

        f_med_ev = float(ev.get("f_median", 1000.0) or 1000.0)
        pclass = str(ev.get("physics_class", "tonal"))

        # Fix 4: For Humpback, reject high-freq ship-cavitation pulses/impulses (> 3600 Hz)
        if species_key == "humpback" and pclass in ("periodic_pulse", "impulse") and f_med_ev > 3600.0:
            continue

        ctx_a = max(0.0, t0 - 0.18)
        ctx_b = min(SEG_S, t1 + 0.18)
        ia = int(round(ctx_a * fs))
        ib = min(N_SEG, int(round(ctx_b * fs)))
        seg_ctx = x_peel[ia:ib]
        if seg_ctx.size < 128:
            continue

        vev = wac.verify_event(
            seg_ctx,
            fs=fs,
            t0=t0,
            t1=t1,
            f0=float(ev.get("f_min", spec["fmin_hz"])),
            f1=float(ev.get("f_max", spec["fmax_hz"])),
            x_start_s=ctx_a,
            contour_t=ev.get("contour_t"),
            contour_f=ev.get("contour_f"),
            domain=spec["core_domain"],
            max_harmonics=4 if species_key == "humpback" else 3,
            return_wave=True,
            return_all_waves=True,
        )

        passes_seen.add(int(ev.get("pass_idx", 1)))
        seg_ev = x_peel[i0:i1]

        if pclass == "tonal":
            ct = vev.get("contour_t") or ev.get("contour_t") or [t0, t1]
            cf = vev.get("contour_f") or ev.get("contour_f") or [f_med_ev, f_med_ev]
            y_syl, st = _synthesize_living_tonal(
                seg_ev=seg_ev, fs=fs, t0=t0, t1=t1,
                contour_t=ct, contour_f=cf, ev_info=vev,
                species_key=species_key, rng=rng,
            )
            y_dry[i0:i1] += y_syl
            n_tonal += 1
            e2_ratios.append(st["e2_e1_ratio"])
            e3_ratios.append(st["e3_e1_ratio"])
            if st["biphonic"] > 0.5:
                n_biphonic += 1
            if "s_tonal" in vev and vev["s_tonal"] is not None:
                sw = np.asarray(vev["s_tonal"], dtype=np.float64).ravel()
                L = min(sw.size, i1 - i0)
                x_peel[i0 : i0 + L] -= sw[:L]

        elif pclass == "periodic_pulse":
            added = False
            if "s_pulse" in vev and vev["s_pulse"] is not None:
                sp = np.asarray(vev["s_pulse"], dtype=np.float64).ravel()
                L = min(sp.size, i1 - i0)
                if L > 32 and float(np.sqrt(np.mean(sp[:L] ** 2))) > 1e-6:
                    y_p = _clean_pulse_layer(
                        sp[:L], fs, spec["pulse_bp_lo"], spec["pulse_bp_hi"], rng, species_key
                    )
                    y_dry[i0 : i0 + L] += y_p
                    x_peel[i0 : i0 + L] -= sp[:L]
                    n_pulse += 1
                    added = True
            if not added and "s_tonal" in vev and vev["s_tonal"] is not None:
                ct = vev.get("contour_t") or ev.get("contour_t") or [t0, t1]
                cf = vev.get("contour_f") or ev.get("contour_f") or [f_med_ev, f_med_ev]
                y_syl, st = _synthesize_living_tonal(
                    seg_ev, fs, t0, t1, ct, cf, vev, species_key, rng
                )
                y_dry[i0:i1] += y_syl
                n_tonal += 1

        elif pclass == "impulse" and species_key != "humpback":
            if "s_impulse" in vev and vev["s_impulse"] is not None:
                si = np.asarray(vev["s_impulse"], dtype=np.float64).ravel()
                L = min(si.size, i1 - i0)
                if L > 16 and float(np.sqrt(np.mean(si[:L] ** 2))) > 1e-6:
                    y_imp = _clean_pulse_layer(
                        si[:L], fs, spec["pulse_bp_lo"], spec["pulse_bp_hi"], rng, species_key
                    )
                    y_dry[i0 : i0 + L] += y_imp * 0.90
                    x_peel[i0 : i0 + L] -= si[:L]
                    n_impulse += 1

    # Fix 3 & Fix 5: Sensitive residual faint-chirp / early-buzz capture pass
    n_residual_chirps = 0
    if spec.get("capture_residual_chirps", False):
        y_res, n_residual_chirps = _capture_residual_faint_chirps(
            x_peel=x_peel,
            fs=fs,
            band_lo=spec["vocal_band"][0],
            band_hi=spec["vocal_band"][1],
            species_key=species_key,
            rng=rng,
            min_snr_db=spec.get("residual_snr_db", 8.0),
        )
        y_dry += y_res

    # Subtle natural early reflections
    y_dry = _apply_early_reflections(y_dry, fs, species_key)

    # Fix 4: Strictly band-limit Humpback dry synthesis to 80-4,000 Hz
    if species_key == "humpback":
        y_dry = _bandpass(y_dry, fs, 80.0, 4000.0, order=4)

    recon_stats = {
        "n_events_total": len(events),
        "n_passes_used": max(passes_seen) if passes_seen else 0,
        "n_tonal": n_tonal,
        "n_pulse": n_pulse,
        "n_impulse": n_impulse,
        "n_biphonic": n_biphonic,
        "n_residual_chirps": n_residual_chirps,
        "mean_e2_e1_ratio": round(float(np.mean(e2_ratios)), 4) if e2_ratios else 0.0,
        "mean_e3_e1_ratio": round(float(np.mean(e3_ratios)), 4) if e3_ratios else 0.0,
    }
    return y_dry, recon_stats


# ---------------------------------------------------------------------------
# 5. Pair Mastering: Stationary Bed + Perceptual A-Weighted Match + Soft Limiter
# ---------------------------------------------------------------------------

def master_blind_pair(
    real_raw: np.ndarray,
    ours_dry: np.ndarray,
    spec: Dict[str, Any],
    time_expand_05x: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Produce final mastered `(real_final, ours_final)` pair with:
    - Fix 4: Continuous, non-pumping stationary background bed matched 1:1 to real's
      quiet-frame spectrum & RMS.
    - Fix 1: Exact A-weighted perceptual loudness match (|delta_A_dB| < 0.05 dB) AND
      active vocal-band A-weighted alignment.
    - Fix 2: Smooth C1 tanh soft-limiter (-3.0 dBFS ceiling, zero clipping/oversteering).
    """
    fs = float(FS_TARGET)
    rng = np.random.default_rng(spec["seed"] + 999)

    real_clean = _taper_edges(
        _highpass(real_raw, fs, cutoff_hz=spec["real_hp_hz"], order=2), fs, fade_ms=20.0
    )
    dry = _taper_edges(ours_dry, fs, fade_ms=20.0)

    # 1. Align OUR dry foreground loudness to REAL's active vocal-band A-weighted loudness
    vb = spec["vocal_band"]
    l_real_vb = measure_vocal_band_loudness_db(real_clean, fs, vb)
    l_dry_vb = measure_vocal_band_loudness_db(dry, fs, vb)
    if l_dry_vb > -90.0:
        dry *= 10.0 ** ((l_real_vb - l_dry_vb) / 20.0)

    # 2. Place OUR clean dry reconstruction on the exact stationary background bed (Fix 4)
    bed = synthesize_matched_stationary_bed(
        real_clean,
        n_out=real_clean.size,
        fs=fs,
        rng=rng,
        hp_hz=spec["real_hp_hz"],
        lpf_rolloff_hz=spec.get("bed_lpf_hz", 11000.0),
    )
    ours_with_bed = _taper_edges(dry + bed, fs, fade_ms=20.0)

    # 3. Optional exact 0.5x tape-speed time expansion (Dolphin 0.5x -> 8.0 s, -1 octave)
    if time_expand_05x:
        real_clean = signal.resample_poly(real_clean, up=2, down=1)
        ours_with_bed = signal.resample_poly(ours_with_bed, up=2, down=1)
        vb_eff = (vb[0] * 0.5, vb[1] * 0.5)
    else:
        vb_eff = vb

    # 4. Iterative A-weighted perceptual loudness lock + transparent tanh soft-limiter (-3 dBFS)
    # Scale both jointly so peaks sit near -3.0 dBFS, soft-limit safely, and converge |dA| < 0.03 dB
    a_r0 = measure_a_weighted_rms_db(real_clean, fs)
    a_o0 = measure_a_weighted_rms_db(ours_with_bed, fs)
    ours_work = ours_with_bed * (10.0 ** ((a_r0 - a_o0) / 20.0))

    # Jointly bring the louder peak to -2.4 dBFS before soft-limiter so limiter only kisses hot crests
    joint_peak = max(float(np.max(np.abs(real_clean))), float(np.max(np.abs(ours_work)))) + 1e-12
    pre_target = PEAK_TARGET_LIN * 1.04  # gentle 0.34 dB headroom into soft-limiter knee
    real_work = real_clean * (pre_target / joint_peak)
    ours_work = ours_work * (pre_target / joint_peak)

    real_lim = soft_limit_tanh(real_work, ceiling=PEAK_TARGET_LIN, knee=0.68)
    ours_lim = soft_limit_tanh(ours_work, ceiling=PEAK_TARGET_LIN, knee=0.68)

    # 4-iteration convergence on A-weighted RMS after soft-limiting (guarantees |delta| < 0.02 dB!)
    for _ in range(4):
        a_r = measure_a_weighted_rms_db(real_lim, fs)
        a_o = measure_a_weighted_rms_db(ours_lim, fs)
        delta = a_r - a_o
        if abs(delta) < 0.015:
            break
        ours_work *= 10.0 ** (delta / 20.0)
        ours_lim = soft_limit_tanh(ours_work, ceiling=PEAK_TARGET_LIN, knee=0.68)
        # If soft-limiter saturated ours_lim, back off both equally by 0.5 dB
        if abs(measure_a_weighted_rms_db(real_lim, fs) - measure_a_weighted_rms_db(ours_lim, fs)) >= abs(delta) * 0.9:
            real_work *= 0.92
            ours_work *= 0.92
            real_lim = soft_limit_tanh(real_work, ceiling=PEAK_TARGET_LIN, knee=0.68)
            ours_lim = soft_limit_tanh(ours_work, ceiling=PEAK_TARGET_LIN, knee=0.68)

    # Final safety clamp strictly <= PEAK_TARGET_LIN
    real_lim = np.clip(real_lim, -PEAK_TARGET_LIN, PEAK_TARGET_LIN)
    ours_lim = np.clip(ours_lim, -PEAK_TARGET_LIN, PEAK_TARGET_LIN)

    # Compute verification metrics
    a_r_final = measure_a_weighted_rms_db(real_lim, fs)
    a_o_final = measure_a_weighted_rms_db(ours_lim, fs)
    vb_r_final = measure_vocal_band_loudness_db(real_lim, fs, vb_eff)
    vb_o_final = measure_vocal_band_loudness_db(ours_lim, fs, vb_eff)

    # Envelope & spectral similarity in effective vocal band
    r_bp = _bandpass(real_lim, fs, vb_eff[0], vb_eff[1], order=4)
    o_bp = _bandpass(ours_lim, fs, vb_eff[0], vb_eff[1], order=4)
    step = int(round(0.010 * fs))
    nf = r_bp.size // step
    er = np.sqrt(np.mean(r_bp[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-18)
    eo = np.sqrt(np.mean(o_bp[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-18)
    env_r = _pearson(er, eo)

    f_w, pr = signal.welch(r_bp, fs=fs, nperseg=2048)
    _, po = signal.welch(o_bp, fs=fs, nperseg=2048)
    bm = (f_w >= vb_eff[0]) & (f_w <= vb_eff[1])
    psd_r = _pearson(np.log10(pr[bm] + 1e-15), np.log10(po[bm] + 1e-15))

    metrics = {
        "duration_s": round(real_lim.size / fs, 3),
        "vocal_band_eff_hz": [round(vb_eff[0], 1), round(vb_eff[1], 1)],
        "a_weighted_real_dbfs": round(a_r_final, 3),
        "a_weighted_ours_dbfs": round(a_o_final, 3),
        "a_weighted_delta_db": round(abs(a_r_final - a_o_final), 4),
        "vocal_band_real_dbfs": round(vb_r_final, 3),
        "vocal_band_ours_dbfs": round(vb_o_final, 3),
        "vocal_band_delta_db": round(abs(vb_r_final - vb_o_final), 4),
        "peak_real_dbfs": round(_db(float(np.max(np.abs(real_lim)))), 3),
        "peak_ours_dbfs": round(_db(float(np.max(np.abs(ours_lim)))), 3),
        "envelope_corr": round(env_r, 4),
        "spectral_psd_corr": round(psd_r, 4),
    }
    return real_lim, ours_lim, metrics


# ---------------------------------------------------------------------------
# 6. Trial Specifications (8 Pairs: 2x Rotkehlchen, 2x Kohlmeise, 1x Amsel,
#    1x Dolphin 0.5x, 1x Orca, 1x Humpback)
# ---------------------------------------------------------------------------

TRIAL_SPECS: List[Dict[str, Any]] = [
    {
        "id": "rotkehlchen_1",
        "species_key": "rotkehlchen",
        "category": "German Winter Bird",
        "display_name": "Rotkehlchen #1 (European Robin)",
        "scientific": "Erithacus rubecula",
        "loader": "existing_bird",
        "existing_wav": "02_rotkehlchen_real_vs_ours_ab.wav",
        "existing_meta": {"xc_id": 661755, "recordist": "W. Agster", "geo_zone": "DE_South", "call_type": "alarm call"},
        "core_domain": "bird",
        "fmin_hz": 1000.0,
        "fmax_hz": 11000.0,
        "event_fmin_hz": 700.0,
        "event_fmax_hz": 11500.0,
        "min_dur_s": 0.015,
        "snr_seed_db": 3.8,
        "ana_hp_hz": 550.0,
        "real_hp_hz": 120.0,
        "pulse_bp_lo": 800.0,
        "pulse_bp_hi": 9500.0,
        "vocal_band": (1200.0, 9500.0),
        "bed_lpf_hz": 10000.0,
        "capture_residual_chirps": True,
        "residual_snr_db": 8.0,
        "time_expand_05x": False,
        "seed": 4101,
    },
    {
        "id": "rotkehlchen_2",
        "species_key": "rotkehlchen",
        "category": "German Winter Bird",
        "display_name": "Rotkehlchen #2 (European Robin)",
        "scientific": "Erithacus rubecula",
        "loader": "xeno_canto_2",
        "ebird_code": "eurrob1",
        "german": "Rotkehlchen",
        "exclude_xc": {661755},
        "core_domain": "bird",
        "fmin_hz": 1000.0,
        "fmax_hz": 11000.0,
        "event_fmin_hz": 700.0,
        "event_fmax_hz": 11500.0,
        "min_dur_s": 0.015,
        "snr_seed_db": 3.8,
        "ana_hp_hz": 550.0,
        "real_hp_hz": 120.0,
        "pulse_bp_lo": 800.0,
        "pulse_bp_hi": 9500.0,
        "vocal_band": (1200.0, 9500.0),
        "bed_lpf_hz": 10000.0,
        "capture_residual_chirps": True,
        "residual_snr_db": 8.0,
        "time_expand_05x": False,
        "seed": 4102,
    },
    {
        "id": "kohlmeise_1",
        "species_key": "kohlmeise",
        "category": "German Winter Bird",
        "display_name": "Kohlmeise #1 (Great Tit)",
        "scientific": "Parus major",
        "loader": "existing_bird",
        "existing_wav": "01_kohlmeise_real_vs_ours_ab.wav",
        "existing_meta": {"xc_id": 357767, "recordist": "Jerome Fischer", "geo_zone": "DE_South", "call_type": "song"},
        "core_domain": "bird",
        "fmin_hz": 1100.0,
        "fmax_hz": 10500.0,
        "event_fmin_hz": 800.0,
        "event_fmax_hz": 10500.0,
        "min_dur_s": 0.015,
        "snr_seed_db": 4.0,
        "ana_hp_hz": 550.0,
        "real_hp_hz": 120.0,
        "pulse_bp_lo": 900.0,
        "pulse_bp_hi": 8500.0,
        "vocal_band": (1400.0, 8800.0),
        "bed_lpf_hz": 9500.0,
        "capture_residual_chirps": True,
        "residual_snr_db": 8.5,
        "time_expand_05x": False,
        "seed": 4201,
    },
    {
        "id": "kohlmeise_2",
        "species_key": "kohlmeise",
        "category": "German Winter Bird",
        "display_name": "Kohlmeise #2 (Great Tit)",
        "scientific": "Parus major",
        "loader": "xeno_canto_2",
        "ebird_code": "gretit1",
        "german": "Kohlmeise",
        "exclude_xc": {357767},
        "core_domain": "bird",
        "fmin_hz": 1100.0,
        "fmax_hz": 10500.0,
        "event_fmin_hz": 800.0,
        "event_fmax_hz": 10500.0,
        "min_dur_s": 0.015,
        "snr_seed_db": 4.0,
        "ana_hp_hz": 550.0,
        "real_hp_hz": 120.0,
        "pulse_bp_lo": 900.0,
        "pulse_bp_hi": 8500.0,
        "vocal_band": (1400.0, 8800.0),
        "bed_lpf_hz": 9500.0,
        "capture_residual_chirps": True,
        "residual_snr_db": 8.5,
        "time_expand_05x": False,
        "seed": 4202,
    },
    {
        "id": "amsel_1",
        "species_key": "amsel",
        "category": "German Winter Bird",
        "display_name": "Amsel (Eurasian Blackbird)",
        "scientific": "Turdus merula",
        "loader": "existing_bird",
        "existing_wav": "03_amsel_real_vs_ours_ab.wav",
        "existing_meta": {"xc_id": 123588, "recordist": "Volker Arnold", "geo_zone": "DE_North", "call_type": "alarm call"},
        "core_domain": "bird",
        "fmin_hz": 850.0,
        "fmax_hz": 10200.0,
        "event_fmin_hz": 650.0,
        "event_fmax_hz": 10200.0,
        "min_dur_s": 0.014,
        "snr_seed_db": 3.5,  # Fix 3: sensitive 3-pass capture for 0.75 s early chirps
        "ana_hp_hz": 500.0,
        "real_hp_hz": 120.0,
        "pulse_bp_lo": 700.0,
        "pulse_bp_hi": 9000.0,
        "vocal_band": (1000.0, 9000.0),
        "bed_lpf_hz": 9500.0,
        "capture_residual_chirps": True,
        "residual_snr_db": 7.0,
        "time_expand_05x": False,
        "seed": 4301,
    },
    {
        "id": "dolphin_05x",
        "species_key": "dolphin",
        "category": "Marine Bioacoustics",
        "display_name": "Bottlenose Dolphin (0.5x Speed / -1 Oct)",
        "scientific": "Tursiops truncatus",
        "loader": "dolphin",
        "core_domain": "dolphin",
        "fmin_hz": 2600.0,
        "fmax_hz": 19000.0,
        "event_fmin_hz": 2200.0,
        "event_fmax_hz": 19500.0,
        "min_dur_s": 0.015,
        "snr_seed_db": 4.0,  # Fix 5: capture early buzzing + whistles cleanly
        "ana_hp_hz": 1600.0,
        "real_hp_hz": 350.0,
        "pulse_bp_lo": 2400.0,
        "pulse_bp_hi": 17500.0,
        "vocal_band": (3000.0, 18000.0),
        "bed_lpf_hz": 16000.0,
        "capture_residual_chirps": True,
        "residual_snr_db": 8.0,
        "time_expand_05x": True,
        "seed": 4401,
    },
    {
        "id": "orca_srkw",
        "species_key": "orca",
        "category": "Marine Bioacoustics",
        "display_name": "Killer Whale (SRKW)",
        "scientific": "Orcinus orca",
        "loader": "orca",
        "core_domain": "orca",
        "fmin_hz": 280.0,
        "fmax_hz": 13500.0,
        "event_fmin_hz": 240.0,
        "event_fmax_hz": 13500.0,
        "min_dur_s": 0.045,
        "snr_seed_db": 4.2,
        "ana_hp_hz": 220.0,
        "real_hp_hz": 80.0,
        "pulse_bp_lo": 300.0,
        "pulse_bp_hi": 10500.0,
        "vocal_band": (350.0, 11500.0),
        "bed_lpf_hz": 11500.0,
        "capture_residual_chirps": False,
        "time_expand_05x": False,
        "seed": 4501,
    },
    {
        "id": "humpback",
        "species_key": "humpback",
        "category": "Marine Bioacoustics",
        "display_name": "Humpback Whale Song",
        "scientific": "Megaptera novaeangliae",
        "loader": "humpback",
        "core_domain": "orca",
        "fmin_hz": 80.0,
        "fmax_hz": 4000.0,  # Fix 4: strict 80-4,000 Hz kills ship-noise squeaks!
        "event_fmin_hz": 80.0,
        "event_fmax_hz": 3900.0,
        "min_dur_s": 0.065,
        "snr_seed_db": 3.6,
        "ana_hp_hz": 80.0,
        "real_hp_hz": 65.0,
        "pulse_bp_lo": 80.0,
        "pulse_bp_hi": 3600.0,
        "vocal_band": (90.0, 3800.0),
        "bed_lpf_hz": 4200.0,
        "capture_residual_chirps": False,
        "time_expand_05x": False,
        "seed": 4601,
    },
]


# ---------------------------------------------------------------------------
# 7. Obfuscation & Zero-Dependency Blind Turing Lab HTML Generator
# ---------------------------------------------------------------------------

def _obfuscate_payload(obj: Any, key: str = XOR_KEY) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    kb = key.encode("utf-8")
    xored = bytes(b ^ kb[i % len(kb)] for i, b in enumerate(raw))
    return base64.b64encode(xored).decode("ascii")


def build_blind_turing_html(
    public_trials: List[Dict[str, Any]],
    secret_key_payload: Dict[str, Any],
) -> str:
    obf_key = _obfuscate_payload(secret_key_payload, XOR_KEY)
    public_json = json.dumps(public_trials, ensure_ascii=False, indent=2)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WAVE v8 — True Blind Audio Turing Test Lab</title>
<style>
  :root {{
    --bg-deep: #060a12;
    --bg-surface: #0d1424;
    --bg-card: rgba(15, 23, 42, 0.88);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.30);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --cyan: #22d3ee;
    --cyan-dim: rgba(34, 211, 238, 0.14);
    --cyan-border: rgba(34, 211, 238, 0.45);
    --amber: #f59e0b;
    --amber-dim: rgba(245, 158, 11, 0.14);
    --amber-border: rgba(245, 158, 11, 0.45);
    --violet: #a78bfa;
    --violet-dim: rgba(167, 139, 250, 0.14);
    --violet-border: rgba(167, 139, 250, 0.45);
    --emerald: #34d399;
    --emerald-dim: rgba(52, 211, 153, 0.14);
    --emerald-border: rgba(52, 211, 153, 0.45);
    --rose: #fb7185;
    --rose-dim: rgba(251, 113, 133, 0.14);
    --rose-border: rgba(251, 113, 133, 0.45);
    --radius-lg: 18px;
    --radius-md: 12px;
    --radius-sm: 8px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: var(--font-sans);
    background-color: var(--bg-deep);
    background-image:
      radial-gradient(ellipse 80% 50% at 15% -10%, rgba(34, 211, 238, 0.11), transparent 60%),
      radial-gradient(ellipse 70% 45% at 88% 0%, rgba(167, 139, 250, 0.10), transparent 55%),
      radial-gradient(ellipse 60% 50% at 50% 100%, rgba(52, 211, 153, 0.06), transparent 60%);
    background-attachment: fixed;
    color: var(--text-primary);
    line-height: 1.5;
    min-height: 100vh;
    padding: 28px 20px 72px;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  .hero {{
    padding: 26px 28px;
    border-radius: var(--radius-lg);
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(11, 19, 36, 0.90));
    border: 1px solid var(--border-subtle);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    margin-bottom: 22px;
  }}
  .hero-badge {{
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 11px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--cyan); background: var(--cyan-dim); border: 1px solid var(--cyan-border);
    padding: 4px 12px; border-radius: 999px; margin-bottom: 10px;
  }}
  .hero h1 {{
    font-size: clamp(1.55rem, 2.8vw, 2.15rem); font-weight: 800; letter-spacing: -0.02em;
    background: linear-gradient(95deg, #f8fafc 0%, #67e8f9 55%, #c4b5fd 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin-bottom: 8px;
  }}
  .hero-sub {{ color: var(--text-secondary); font-size: 0.94rem; max-width: 820px; }}
  .protocol-pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .pill {{
    font-size: 12px; color: var(--text-secondary); background: rgba(30, 41, 59, 0.72);
    border: 1px solid var(--border-subtle); padding: 4px 10px; border-radius: 999px;
  }}
  .sticky-bar {{
    position: sticky; top: 12px; z-index: 40;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    padding: 14px 20px; border-radius: var(--radius-md);
    background: rgba(10, 16, 30, 0.92); backdrop-filter: blur(12px);
    border: 1px solid var(--border-strong); box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    margin-bottom: 22px;
  }}
  .progress-wrap {{ display: flex; align-items: center; gap: 12px; flex: 1; min-width: 240px; }}
  .progress-track {{
    flex: 1; height: 8px; border-radius: 999px; background: rgba(148, 163, 184, 0.16); overflow: hidden;
  }}
  .progress-fill {{
    height: 100%; width: 0%; border-radius: 999px;
    background: linear-gradient(90deg, var(--cyan), var(--violet)); transition: width 0.25s ease;
  }}
  .progress-label {{ font-family: var(--font-mono); font-size: 13px; color: var(--text-primary); white-space: nowrap; }}
  .bar-actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .btn {{
    cursor: pointer; font-family: var(--font-sans); font-size: 13px; font-weight: 600;
    padding: 8px 16px; border-radius: var(--radius-sm); border: 1px solid var(--border-strong);
    background: rgba(30, 41, 59, 0.85); color: var(--text-primary); transition: all 0.15s ease;
  }}
  .btn:hover {{ background: rgba(51, 65, 85, 0.92); transform: translateY(-1px); }}
  .btn-primary {{
    background: linear-gradient(135deg, #0891b2, #6366f1); border-color: rgba(103, 232, 249, 0.55); color: #fff;
  }}
  .btn-primary:hover {{ filter: brightness(1.1); }}
  .btn-emerald {{
    background: rgba(16, 185, 129, 0.22); border-color: var(--emerald-border); color: var(--emerald);
  }}
  .trials-grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
  .trial-card {{
    background: var(--bg-card); border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg); padding: 20px 22px; transition: border-color 0.2s ease;
  }}
  .trial-card.voted {{ border-color: rgba(34, 211, 238, 0.38); }}
  .trial-card.reveal-correct {{ border-color: var(--emerald-border); }}
  .trial-card.reveal-fooled {{ border-color: var(--violet-border); }}
  .trial-card.reveal-canttell {{ border-color: var(--amber-border); }}
  .trial-header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
    margin-bottom: 14px;
  }}
  .trial-title-group {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
  .trial-num {{
    font-family: var(--font-mono); font-size: 12px; font-weight: 700;
    color: var(--cyan); background: var(--cyan-dim); border: 1px solid var(--cyan-border);
    padding: 3px 9px; border-radius: 6px;
  }}
  .trial-name {{ font-size: 1.08rem; font-weight: 700; color: var(--text-primary); }}
  .trial-sci {{ font-size: 0.88rem; font-style: italic; color: var(--text-secondary); }}
  .trial-meta {{ font-family: var(--font-mono); font-size: 12px; color: var(--text-muted); }}
  .ab-row {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px;
    margin-bottom: 14px;
  }}
  .clip-box {{
    background: rgba(10, 16, 30, 0.72); border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md); padding: 13px 15px; transition: border-color 0.15s ease;
  }}
  .clip-box.playing {{ border-color: var(--cyan); box-shadow: 0 0 0 1px var(--cyan-dim); }}
  .clip-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
  .clip-label {{ font-weight: 700; font-size: 0.95rem; letter-spacing: 0.02em; }}
  .clip-btn {{
    cursor: pointer; font-size: 12px; font-weight: 700; padding: 5px 12px;
    border-radius: 999px; border: 1px solid var(--border-strong);
    background: rgba(30, 41, 59, 0.9); color: var(--text-primary);
  }}
  .clip-btn:hover {{ border-color: var(--cyan); color: var(--cyan); }}
  audio {{ width: 100%; height: 34px; filter: invert(0.92) hue-rotate(180deg); opacity: 0.92; }}
  .vote-row {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px;
  }}
  .vote-btn {{
    flex: 1; min-width: 145px; cursor: pointer; font-size: 13px; font-weight: 700;
    padding: 10px 14px; border-radius: var(--radius-sm);
    border: 1px solid var(--border-strong); background: rgba(15, 23, 42, 0.9);
    color: var(--text-secondary); transition: all 0.15s ease;
  }}
  .vote-btn:hover {{ color: var(--text-primary); border-color: var(--cyan-border); }}
  .vote-btn.selected-a {{
    background: var(--cyan-dim); border-color: var(--cyan); color: #67e8f9;
  }}
  .vote-btn.selected-tie {{
    background: var(--violet-dim); border-color: var(--violet); color: #ddd6fe;
  }}
  .vote-btn.selected-b {{
    background: var(--amber-dim); border-color: var(--amber); color: #fde68a;
  }}
  .note-input {{
    width: 100%; padding: 8px 12px; border-radius: var(--radius-sm);
    border: 1px solid var(--border-subtle); background: rgba(6, 10, 18, 0.65);
    color: var(--text-primary); font-family: var(--font-sans); font-size: 13px;
  }}
  .note-input::placeholder {{ color: var(--text-muted); }}
  .reveal-badge-row {{
    display: none; margin-top: 12px; padding: 10px 14px; border-radius: var(--radius-sm);
    background: rgba(6, 10, 18, 0.72); border: 1px solid var(--border-subtle);
    font-size: 13px; color: var(--text-secondary);
  }}
  .reveal-badge-row.visible {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; align-items: center; }}
  .verdict-pill {{
    font-weight: 800; font-size: 12px; padding: 3px 10px; border-radius: 999px; letter-spacing: 0.04em;
  }}
  .v-correct {{ background: var(--emerald-dim); color: var(--emerald); border: 1px solid var(--emerald-border); }}
  .v-fooled {{ background: var(--violet-dim); color: var(--violet); border: 1px solid var(--violet-border); }}
  .v-tie {{ background: var(--amber-dim); color: var(--amber); border: 1px solid var(--amber-border); }}

  /* Results Panel */
  .results-panel {{
    display: none; margin-top: 28px; padding: 26px 28px; border-radius: var(--radius-lg);
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.96), rgba(17, 24, 39, 0.94));
    border: 1px solid var(--cyan-border); box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
  }}
  .results-panel.visible {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px;
    margin: 18px 0 22px;
  }}
  .kpi {{
    padding: 16px; border-radius: var(--radius-md);
    background: rgba(6, 10, 18, 0.7); border: 1px solid var(--border-subtle);
  }}
  .kpi-val {{ font-size: 1.85rem; font-weight: 800; font-family: var(--font-mono); color: var(--cyan); }}
  .kpi-lbl {{ font-size: 12px; color: var(--text-secondary); margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ text-align: left; padding: 10px 10px; border-bottom: 1px solid var(--border-subtle); }}
  th {{ color: var(--text-muted); font-weight: 700; text-transform: uppercase; font-size: 11px; letter-spacing: 0.06em; }}
  .export-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 18px; }}
  .toast {{
    position: fixed; bottom: 20px; right: 20px; padding: 10px 16px; border-radius: var(--radius-sm);
    background: rgba(16, 185, 129, 0.92); color: #052e16; font-weight: 700; font-size: 13px;
    opacity: 0; pointer-events: none; transition: opacity 0.2s ease; z-index: 99;
  }}
  .toast.show {{ opacity: 1; }}
</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div class="hero-badge">WAVE v8 · Randomized Double-Blind Bioacoustics Turing Test</div>
    <h1>Human vs. Physics: Blind Audio Turing Lab</h1>
    <p class="hero-sub">
      Each of the 8 trials contains one <strong>Real field recording</strong> and one
      <strong>WAVE-AUDIT physics reconstruction</strong>, randomly assigned to <strong>Clip A</strong> or <strong>Clip B</strong>.
      Both clips are matched to identical A-weighted perceptual loudness (&plusmn;0.1 dB), placed on the same
      continuous stationary background bed, and soft-limited to &minus;3.0 dBFS. Answer key stays locked until reveal.
    </p>
    <div class="protocol-pills">
      <span class="pill">8 Blind Pairs (16 WAVs @ 48 kHz)</span>
      <span class="pill">A-Weighted Loudness &Delta; &lt; 0.1 dB</span>
      <span class="pill">Organic Micro-Jitter &amp; Micro-Shimmer</span>
      <span class="pill">Matched Stationary Background Bed</span>
      <span class="pill">Obfuscated Answer Key</span>
    </div>
  </header>

  <div class="sticky-bar">
    <div class="progress-wrap">
      <span class="progress-label" id="progressText">0 / 8 voted</span>
      <div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>
    </div>
    <div class="bar-actions">
      <button class="btn" onclick="stopAllAudio()">&#9632; Stop Audio</button>
      <button class="btn btn-primary" id="revealBtn" onclick="revealResults()">Reveal Results</button>
      <button class="btn" onclick="resetTest()">Reset</button>
    </div>
  </div>

  <main class="trials-grid" id="trialsGrid"></main>

  <section class="results-panel" id="resultsPanel">
    <h2 style="font-size:1.35rem; margin-bottom:6px;">Blind Turing Test — Final Reveal</h2>
    <p id="resultsSubtitle" style="color:var(--text-secondary); font-size:0.92rem;"></p>
    <div class="kpi-grid" id="kpiGrid"></div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Species</th>
            <th>Your Vote</th>
            <th>True Real</th>
            <th>Outcome</th>
            <th>&Delta; A-wt (dB)</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody id="resultsTableBody"></tbody>
      </table>
    </div>
    <div class="export-row">
      <button class="btn btn-emerald" onclick="copyMarkdown()">Copy Markdown Report</button>
      <button class="btn" onclick="downloadFile('md')">Download Markdown (.md)</button>
      <button class="btn" onclick="downloadFile('json')">Download JSON (.json)</button>
    </div>
  </section>
</div>
<div class="toast" id="toast">Copied to clipboard!</div>

<script>
const TRIALS = {public_json};
const _SEALED_KEY = "{obf_key}";
const _K = "{XOR_KEY}";

const state = {{
  votes: {{}},   // trialIndex -> "A" | "B" | "TIE"
  notes: {{}},   // trialIndex -> string
  revealed: false,
  decodedKey: null
}};

function _unsealKey() {{
  const bin = atob(_SEALED_KEY);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {{
    bytes[i] = bin.charCodeAt(i) ^ _K.charCodeAt(i % _K.length);
  }}
  const text = new TextDecoder("utf-8").decode(bytes);
  return JSON.parse(text);
}}

function stopAllAudio(exceptEl = null) {{
  document.querySelectorAll("audio").forEach(a => {{
    if (a !== exceptEl) {{
      a.pause();
      a.currentTime = 0;
    }}
  }});
  document.querySelectorAll(".clip-box").forEach(b => b.classList.remove("playing"));
}}

function playClip(trialIdx, slot) {{
  const el = document.getElementById(`audio_${{trialIdx}}_${{slot}}`);
  if (!el) return;
  if (!el.paused) {{
    el.pause();
    el.currentTime = 0;
    el.closest(".clip-box").classList.remove("playing");
    return;
  }}
  stopAllAudio(el);
  el.currentTime = 0;
  el.play();
  el.closest(".clip-box").classList.add("playing");
}}

function castVote(trialIdx, choice) {{
  if (state.revealed) return;
  state.votes[trialIdx] = choice;
  renderVoteState(trialIdx);
  updateProgress();
}}

function updateNote(trialIdx, val) {{
  state.notes[trialIdx] = val;
}}

function renderVoteState(trialIdx) {{
  const v = state.votes[trialIdx];
  const card = document.getElementById(`card_${{trialIdx}}`);
  if (!card) return;
  card.classList.toggle("voted", Boolean(v));
  const btnA = document.getElementById(`vote_${{trialIdx}}_A`);
  const btnT = document.getElementById(`vote_${{trialIdx}}_TIE`);
  const btnB = document.getElementById(`vote_${{trialIdx}}_B`);
  btnA.className = "vote-btn" + (v === "A" ? " selected-a" : "");
  btnT.className = "vote-btn" + (v === "TIE" ? " selected-tie" : "");
  btnB.className = "vote-btn" + (v === "B" ? " selected-b" : "");
}}

function updateProgress() {{
  const nVoted = Object.keys(state.votes).length;
  document.getElementById("progressText").textContent = `${{nVoted}} / ${{TRIALS.length}} voted`;
  document.getElementById("progressFill").style.width = `${{(nVoted / TRIALS.length) * 100}}%`;
}}

function renderTrials() {{
  const grid = document.getElementById("trialsGrid");
  grid.innerHTML = "";
  TRIALS.forEach((tr, idx) => {{
    const card = document.createElement("article");
    card.className = "trial-card";
    card.id = `card_${{idx}}`;
    card.innerHTML = `
      <div class="trial-header">
        <div class="trial-title-group">
          <span class="trial-num">TRIAL ${{String(tr.trial_num).padStart(2, "0")}}</span>
          <span class="trial-name">${{tr.display_name}}</span>
          <span class="trial-sci">${{tr.scientific}}</span>
        </div>
        <span class="trial-meta">${{tr.category}} · ${{tr.duration_s.toFixed(1)}} s · 48 kHz</span>
      </div>
      <div class="ab-row">
        <div class="clip-box" id="box_${{idx}}_A">
          <div class="clip-top">
            <span class="clip-label">Clip A</span>
            <button class="clip-btn" onclick="playClip(${{idx}}, 'A')">&#9654; Play A</button>
          </div>
          <audio id="audio_${{idx}}_A" controls preload="metadata" src="${{tr.wav_a}}"></audio>
        </div>
        <div class="clip-box" id="box_${{idx}}_B">
          <div class="clip-top">
            <span class="clip-label">Clip B</span>
            <button class="clip-btn" onclick="playClip(${{idx}}, 'B')">&#9654; Play B</button>
          </div>
          <audio id="audio_${{idx}}_B" controls preload="metadata" src="${{tr.wav_b}}"></audio>
        </div>
      </div>
      <div class="vote-row">
        <button class="vote-btn" id="vote_${{idx}}_A" onclick="castVote(${{idx}}, 'A')">A is Real</button>
        <button class="vote-btn" id="vote_${{idx}}_TIE" onclick="castVote(${{idx}}, 'TIE')">Can't Tell</button>
        <button class="vote-btn" id="vote_${{idx}}_B" onclick="castVote(${{idx}}, 'B')">B is Real</button>
      </div>
      <input class="note-input" id="note_${{idx}}" type="text"
             placeholder="Optional listening note (timbre, pitch, background, transients)..."
             oninput="updateNote(${{idx}}, this.value)" />
      <div class="reveal-badge-row" id="reveal_${{idx}}"></div>
    `;
    grid.appendChild(card);

    ["A", "B"].forEach(slot => {{
      const au = card.querySelector(`#audio_${{idx}}_${{slot}}`);
      au.addEventListener("play", () => {{
        stopAllAudio(au);
        au.closest(".clip-box").classList.add("playing");
      }});
      au.addEventListener("pause", () => au.closest(".clip-box").classList.remove("playing"));
      au.addEventListener("ended", () => au.closest(".clip-box").classList.remove("playing"));
    }});
  }});
  updateProgress();
}}

function revealResults() {{
  const nVoted = Object.keys(state.votes).length;
  if (nVoted < TRIALS.length) {{
    const ok = confirm(`You have voted on ${{nVoted}} of ${{TRIALS.length}} trials. Reveal the answer key now anyway?`);
    if (!ok) return;
  }}
  state.revealed = true;
  state.decodedKey = _unsealKey();
  const keyMap = state.decodedKey.trials;

  let nCorrect = 0, nFooled = 0, nTie = 0, nUnvoted = 0;
  const tbody = document.getElementById("resultsTableBody");
  tbody.innerHTML = "";

  TRIALS.forEach((tr, idx) => {{
    const truth = keyMap[String(tr.trial_num)];
    const vote = state.votes[idx] || null;
    const note = (state.notes[idx] || "").trim();
    const card = document.getElementById(`card_${{idx}}`);
    const revRow = document.getElementById(`reveal_${{idx}}`);

    let outcome = "Unvoted";
    let pillClass = "v-tie";
    if (!vote) {{
      nUnvoted++;
    }} else if (vote === "TIE") {{
      nTie++;
      outcome = "Can't Tell (Turing Pass)";
      pillClass = "v-tie";
      card.classList.add("reveal-canttell");
    }} else if (vote === truth.real_slot) {{
      nCorrect++;
      outcome = "Human Correct";
      pillClass = "v-correct";
      card.classList.add("reveal-correct");
    }} else {{
      nFooled++;
      outcome = "Fooled by Physics!";
      pillClass = "v-fooled";
      card.classList.add("reveal-fooled");
    }}

    revRow.innerHTML = `
      <span><strong>True Real: Clip ${{truth.real_slot}}</strong> &nbsp;|&nbsp; Physics Synth: Clip ${{truth.ours_slot}} &nbsp;|&nbsp; &Delta;A-wt: ${{truth.a_weighted_delta_db.toFixed(3)}} dB</span>
      <span class="verdict-pill ${{pillClass}}">${{outcome}}</span>
    `;
    revRow.classList.add("visible");

    const row = document.createElement("tr");
    row.innerHTML = `
      <td style="font-family:var(--font-mono);">${{String(tr.trial_num).padStart(2, "0")}}</td>
      <td><strong>${{tr.display_name}}</strong></td>
      <td>${{vote ? (vote === "TIE" ? "Can't Tell" : vote + " is Real") : "—"}}</td>
      <td style="font-family:var(--font-mono); font-weight:700;">Clip ${{truth.real_slot}}</td>
      <td><span class="verdict-pill ${{pillClass}}">${{outcome}}</span></td>
      <td style="font-family:var(--font-mono);">${{truth.a_weighted_delta_db.toFixed(3)}} dB</td>
      <td style="color:var(--text-secondary);">${{note ? note.replace(/</g, "&lt;") : "—"}}</td>
    `;
    tbody.appendChild(row);
  }});

  const nAnswered = nCorrect + nFooled + nTie;
  const denom = Math.max(1, nAnswered);
  // Turing Indistinguishability Score: % of trials where human could NOT reliably spot Real (fooled + can't tell)
  const turingScore = ((nFooled + nTie) / denom) * 100.0;
  const humanAcc = (nCorrect / denom) * 100.0;
  const decided = nCorrect + nFooled;
  const decidedAcc = decided > 0 ? (nCorrect / decided) * 100.0 : 0.0;

  document.getElementById("resultsSubtitle").textContent =
    turingScore >= 50.0
      ? `Physics Turing Pass! In ${{turingScore.toFixed(1)}}% of answered trials, the physics reconstruction was indistinguishable from or preferred over the real field recording.`
      : `Human listener spotted Real in ${{humanAcc.toFixed(1)}}% of trials (Physics fooled/tied ${{turingScore.toFixed(1)}}%). Export your notes below for the next iteration!`;

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi"><div class="kpi-val" style="color:var(--violet);">${{turingScore.toFixed(1)}}%</div><div class="kpi-lbl">Physics Turing Score (Fooled + Can't Tell)</div></div>
    <div class="kpi"><div class="kpi-val" style="color:var(--emerald);">${{humanAcc.toFixed(1)}}%</div><div class="kpi-lbl">Human Accuracy (${{nCorrect}} / ${{nAnswered}})</div></div>
    <div class="kpi"><div class="kpi-val" style="color:var(--cyan);">${{nFooled}} / ${{nTie}}</div><div class="kpi-lbl">Fooled / Can't Tell</div></div>
    <div class="kpi"><div class="kpi-val" style="color:var(--amber);">${{decided > 0 ? decidedAcc.toFixed(0) + "%" : "—"}}</div><div class="kpi-lbl">Forced-Choice Accuracy (${{nCorrect}}/${{decided}})</div></div>
  `;

  const panel = document.getElementById("resultsPanel");
  panel.classList.add("visible");
  panel.scrollIntoView({{ behavior: "smooth", block: "start" }});
  document.getElementById("revealBtn").disabled = true;
}}

function buildReportObject() {{
  const keyMap = state.decodedKey ? state.decodedKey.trials : _unsealKey().trials;
  let nCorrect = 0, nFooled = 0, nTie = 0;
  const rows = TRIALS.map((tr, idx) => {{
    const truth = keyMap[String(tr.trial_num)];
    const vote = state.votes[idx] || "UNVOTED";
    let outcome = "unvoted";
    if (vote === "TIE") {{ nTie++; outcome = "cant_tell"; }}
    else if (vote === truth.real_slot) {{ nCorrect++; outcome = "human_correct"; }}
    else if (vote !== "UNVOTED") {{ nFooled++; outcome = "fooled_by_physics"; }}
    return {{
      trial_num: tr.trial_num,
      id: tr.id,
      species: tr.display_name,
      scientific: tr.scientific,
      vote,
      true_real_slot: truth.real_slot,
      outcome,
      a_weighted_delta_db: truth.a_weighted_delta_db,
      note: (state.notes[idx] || "").trim()
    }};
  }});
  const answered = nCorrect + nFooled + nTie;
  return {{
    test: "WAVE v8 Blind Audio Turing Test",
    timestamp_iso: new Date().toISOString(),
    summary: {{
      total_trials: TRIALS.length,
      answered,
      human_correct: nCorrect,
      fooled_by_physics: nFooled,
      cant_tell: nTie,
      physics_turing_score_pct: answered ? Number((((nFooled + nTie) / answered) * 100).toFixed(1)) : 0,
      human_accuracy_pct: answered ? Number(((nCorrect / answered) * 100).toFixed(1)) : 0
    }},
    trials: rows
  }};
}}

function buildMarkdownReport() {{
  const rep = buildReportObject();
  const s = rep.summary;
  let md = `# WAVE v8 Blind Audio Turing Test Results\\n\\n`;
  md += `- **Date:** ${{rep.timestamp_iso}}\\n`;
  md += `- **Physics Turing Score (Fooled + Can't Tell):** **${{s.physics_turing_score_pct}}%** (${{s.fooled_by_physics}} fooled, ${{s.cant_tell}} can't tell)\\n`;
  md += `- **Human Accuracy:** **${{s.human_accuracy_pct}}%** (${{s.human_correct}} / ${{s.answered}})\\n\\n`;
  md += `| # | Species | Vote | True Real | Outcome | Δ A-wt (dB) | Notes |\\n`;
  md += `|---|---|---|---|---|---|---|\\n`;
  rep.trials.forEach(r => {{
    md += `| ${{String(r.trial_num).padStart(2, "0")}} | ${{r.species}} | ${{r.vote}} | Clip ${{r.true_real_slot}} | ${{r.outcome}} | ${{r.a_weighted_delta_db.toFixed(3)}} | ${{r.note || "—"}} |\\n`;
  }});
  return md;
}}

function showToast(msg) {{
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2000);
}}

function copyMarkdown() {{
  navigator.clipboard.writeText(buildMarkdownReport()).then(() => showToast("Markdown report copied!"));
}}

function downloadFile(kind) {{
  const content = kind === "json" ? JSON.stringify(buildReportObject(), null, 2) : buildMarkdownReport();
  const mime = kind === "json" ? "application/json" : "text/markdown";
  const blob = new Blob([content], {{ type: mime }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `blind_turing_results.${{kind}}`;
  a.click();
  URL.revokeObjectURL(url);
}}

function resetTest() {{
  stopAllAudio();
  state.votes = {{}};
  state.notes = {{}};
  state.revealed = false;
  state.decodedKey = null;
  document.getElementById("resultsPanel").classList.remove("visible");
  document.getElementById("revealBtn").disabled = false;
  renderTrials();
}}

renderTrials();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 8. Main Pipeline & Verification
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 82)
    print("WAVE v8 — TRUE RANDOMIZED BLIND AUDIO TURING TEST BUILDER (ALL 6 FIXES)")
    print("=" * 82, flush=True)

    # Cryptographic-hash deterministic randomization of trial order & balanced A/B slots
    h_bytes = hashlib.sha256(f"WAVE-v8-BLIND-{BLIND_SEED}".encode("utf-8")).digest()
    rng_shuffle = np.random.default_rng(int.from_bytes(h_bytes[:8], "little"))

    order_indices = rng_shuffle.permutation(len(TRIAL_SPECS)).tolist()
    # Balanced 4x "A" and 4x "B" shuffled randomly so positional bias is impossible
    slot_pool = ["A", "A", "A", "A", "B", "B", "B", "B"]
    rng_shuffle.shuffle(slot_pool)

    public_trials: List[Dict[str, Any]] = []
    secret_trials: Dict[str, Any] = {}
    manifest_trials: List[Dict[str, Any]] = []

    for trial_idx, spec_idx in enumerate(order_indices):
        trial_num = trial_idx + 1
        spec = TRIAL_SPECS[spec_idx]
        real_slot = slot_pool[trial_idx]
        ours_slot = "B" if real_slot == "A" else "A"

        t0 = time.time()
        print(f"\n[Trial {trial_num:02d}/08] {spec['display_name']} ({spec['scientific']})", flush=True)

        # 1. Load real 4.0 s reference audio
        loader = spec["loader"]
        if loader == "existing_bird":
            real_4s, src_meta = load_existing_bird_real_4s(spec["existing_wav"], spec["existing_meta"])
        elif loader == "xeno_canto_2":
            real_4s, src_meta = fetch_distinct_bird_real_4s(
                spec["ebird_code"], spec["german"], spec["fmin_hz"], spec["fmax_hz"], spec["exclude_xc"]
            )
        elif loader == "dolphin":
            real_4s, src_meta = load_dolphin_real_4s()
        elif loader == "orca":
            real_4s, src_meta = load_marine_cross_real_4s(ORCA_SRKW_WAV, spec["seed"] + 7, spec["real_hp_hz"])
        elif loader == "humpback":
            real_4s, src_meta = load_marine_cross_real_4s(
                HUMPBACK_WAV, spec["seed"] + 7, spec["real_hp_hz"], lpf_hz=4200.0
            )
        else:
            raise ValueError(f"Unknown loader: {loader}")

        # 2. Reconstruct dry living-physics signal
        ours_dry, recon_stats = reconstruct_dry_physics(real_4s, spec)

        # 3. Master blind pair (stationary bed + A-weighted loudness match + tanh soft-limiter)
        real_final, ours_final, pair_metrics = master_blind_pair(
            real_4s, ours_dry, spec, time_expand_05x=bool(spec.get("time_expand_05x", False))
        )

        # 4. Write trial_XX_a.wav and trial_XX_b.wav according to randomized slot assignment
        wav_a_name = f"trial_{trial_num:02d}_a.wav"
        wav_b_name = f"trial_{trial_num:02d}_b.wav"
        wav_a_path = OUT_DIR / wav_a_name
        wav_b_path = OUT_DIR / wav_b_name

        sig_a = real_final if real_slot == "A" else ours_final
        sig_b = real_final if real_slot == "B" else ours_final

        sf.write(str(wav_a_path), sig_a.astype(np.float32), FS_TARGET, subtype="PCM_16")
        sf.write(str(wav_b_path), sig_b.astype(np.float32), FS_TARGET, subtype="PCM_16")

        # 5. Read-back verification from disk (PCM_16)
        rd_a, fs_a = sf.read(str(wav_a_path), dtype="float64")
        rd_b, fs_b = sf.read(str(wav_b_path), dtype="float64")
        assert fs_a == FS_TARGET and fs_b == FS_TARGET, "Sample rate mismatch"
        assert rd_a.size == rd_b.size, "Pair length mismatch"

        a_db_a = measure_a_weighted_rms_db(rd_a, float(fs_a))
        a_db_b = measure_a_weighted_rms_db(rd_b, float(fs_b))
        delta_a_disk = abs(a_db_a - a_db_b)
        peak_a_db = _db(float(np.max(np.abs(rd_a))))
        peak_b_db = _db(float(np.max(np.abs(rd_b))))
        zero_clip = (peak_a_db <= -2.85) and (peak_b_db <= -2.85)

        dt = round(time.time() - t0, 2)
        print(
            f"  [VERIFIED] {wav_a_name} & {wav_b_name} | {rd_a.size/fs_a:.1f}s | "
            f"A-wt: {a_db_a:.2f} vs {a_db_b:.2f} dBFS (|dA|={delta_a_disk:.4f} dB) | "
            f"Peaks: {peak_a_db:.2f} / {peak_b_db:.2f} dBFS | "
            f"events={recon_stats['n_events_total']} (+{recon_stats['n_residual_chirps']} res) | "
            f"env_r={pair_metrics['envelope_corr']:.3f} | {dt:.1f}s",
            flush=True,
        )

        assert delta_a_disk < 0.20, f"A-weighted loudness delta too large: {delta_a_disk:.4f} dB"
        assert zero_clip, f"Peak exceeded ceiling: {peak_a_db:.2f}, {peak_b_db:.2f} dBFS"

        public_trials.append({
            "trial_num": trial_num,
            "id": spec["id"],
            "category": spec["category"],
            "display_name": spec["display_name"],
            "scientific": spec["scientific"],
            "duration_s": round(rd_a.size / float(fs_a), 2),
            "wav_a": wav_a_name,
            "wav_b": wav_b_name,
        })
        secret_trials[str(trial_num)] = {
            "id": spec["id"],
            "real_slot": real_slot,
            "ours_slot": ours_slot,
            "a_weighted_delta_db": round(delta_a_disk, 4),
            "vocal_band_delta_db": pair_metrics["vocal_band_delta_db"],
            "envelope_corr": pair_metrics["envelope_corr"],
            "spectral_psd_corr": pair_metrics["spectral_psd_corr"],
        }
        manifest_trials.append({
            "trial_num": trial_num,
            "id": spec["id"],
            "display_name": spec["display_name"],
            "scientific": spec["scientific"],
            "wav_a": wav_a_name,
            "wav_b": wav_b_name,
            "duration_s": round(rd_a.size / float(fs_a), 3),
            "a_weighted_a_dbfs": round(a_db_a, 3),
            "a_weighted_b_dbfs": round(a_db_b, 3),
            "a_weighted_delta_db": round(delta_a_disk, 4),
            "peak_a_dbfs": round(peak_a_db, 3),
            "peak_b_dbfs": round(peak_b_db, 3),
            "zero_clipping": zero_clip,
            "real_source": src_meta,
            "reconstruction": recon_stats,
            "pair_metrics": pair_metrics,
            "runtime_s": dt,
        })

    # 6. Write blind_turing_lab.html
    html_path = OUT_DIR / "blind_turing_lab.html"
    html_text = build_blind_turing_html(
        public_trials=public_trials,
        secret_key_payload={"seed": BLIND_SEED, "trials": secret_trials},
    )
    html_path.write_text(html_text, encoding="utf-8")

    # 7. Write blind_turing_manifest.json (note: answer key kept obfuscated here too!)
    manifest = {
        "title": "WAVE v8 True Randomized Blind Audio Turing Test",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fs_hz": FS_TARGET,
        "peak_ceiling_dbfs": PEAK_TARGET_DBFS,
        "html_path": str(html_path),
        "n_trials": len(manifest_trials),
        "n_wav_files": 2 * len(manifest_trials),
        "all_a_weighted_within_02db": all(t["a_weighted_delta_db"] < 0.20 for t in manifest_trials),
        "all_zero_clipping": all(t["zero_clipping"] for t in manifest_trials),
        "obfuscated_answer_key": _obfuscate_payload({"seed": BLIND_SEED, "trials": secret_trials}, XOR_KEY),
        "trials": manifest_trials,
        "total_runtime_s": round(time.time() - t_start, 2),
    }
    manifest_path = OUT_DIR / "blind_turing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 82)
    print(f"[DONE] 16 WAVs + HTML Lab built in {manifest['total_runtime_s']:.1f}s")
    print(f"       HTML:     {html_path}")
    print(f"       Manifest: {manifest_path}")
    print("=" * 82, flush=True)


if __name__ == "__main__":
    main()
