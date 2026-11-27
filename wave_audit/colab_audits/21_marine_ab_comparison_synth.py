#!/usr/bin/env python3
"""Standalone A/B Real-vs-Ours Marine Bioacoustics Physics Synthesis Script.

Creates 4 side-by-side 48 kHz A/B comparison `.wav` files:
    [4.0 s REAL marine vocalization]
  -> [1.0 s silence]
  -> [4.0 s OUR layered multi-harmonic physics reconstruction]
(plus a 0.5x time-expanded dolphin track at 18.0 s for effortless human listening).

Tracks:
  1. 01_dolphin_ambracia_real_vs_ours_ab.wav  (Tursiops truncatus, Ambracia 002.wav)
  2. 01b_dolphin_ambracia_05x_ab.wav          (Exact same A/B track at 0.5x speed, 1 octave warmer)
  3. 02_orca_srkw_real_vs_ours_ab.wav         (Orcinus orca, SRKW pulsed + tonal call)
  4. 03_humpback_real_vs_ours_ab.wav          (Megaptera novaeangliae, humpback whale song)

Design goals for "OUR" 4.0 s layered physics reconstruction (warm, living marine acoustics,
NOT sterile sine waves):
  - Multi-pass `wave_audit.core.audit_recording(..., peel_whistles=True, n_passes=3)`
    + `wave_audit.core.verify_event(..., return_wave=True, return_all_waves=True)`
    capturing primary & overlapping tonal voices, periodic pulse trains (`s_pulse`),
    harmonics, and biphonic components.
  - Real complex-demodulated amplitude envelopes A_k(t) (k = 1..4) along the PCHIP-smoothed
    f0(t) contour (no flat boxcars), with subtle species-appropriate physiological micro-FM
    vibrato/jitter.
  - Measured 2nd/3rd/(4th) harmonic ratios with gentle vocal-tract warmth & high-frequency
    roll-off, plus subtle envelope-modulated hydrodynamic breathiness.
  - Subtle underwater multipath micro-reverb (phase-inverted sea-surface reflection +
    damped seafloor reflections) and phase-randomized stationary ocean floor ambience
    at -24 dB (zero biological call leakage).
  - Exact RMS loudness match between the real 4.0 s half and our 4.0 s half, jointly
    peak-normalized to -3.0 dBFS (non-clipping), with full metrics saved to
    `marine_ab_manifest.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import interpolate, signal

# Ensure project root is importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import wave_audit.core as wac

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

WHISTLE_HSBK_WAV = Path(r"D:\Solarboot-Projekte\projects\wave-audit-site\assets\audio\whistle_hsbk_orig.wav")
DOLPHIN_002_WAV = Path(r"D:\Solarboot-Projekte\DOLPHIN-EAR\2021\20210705\002.wav")
ORCA_SRKW_WAV = Path(r"D:\Solarboot-Projekte\projects\wave-audit-site\assets\audio_cross\orca_srkw_orig.wav")
HUMPBACK_WAV = Path(r"D:\Solarboot-Projekte\projects\wave-audit-site\assets\audio_cross\humpback_ship_orig.wav")

OUT_DIR = Path(
    r"D:\Solarboot-Projekte\projects\ambracia-dolphin-acoustics"
    r"\hydro-analyse\ergebnisse\explorativ\wave_v8_results\marine_ab_compare"
)

FS_TARGET = 48000
SEG_S = 4.0
SIL_S = 1.0
TOTAL_S = 2.0 * SEG_S + SIL_S  # 9.0 s
N_SEG = int(round(SEG_S * FS_TARGET))
N_SIL = int(round(SIL_S * FS_TARGET))
N_TOTAL = int(round(TOTAL_S * FS_TARGET))

PEAK_TARGET_DBFS = -3.0
PEAK_TARGET_LIN = 10.0 ** (PEAK_TARGET_DBFS / 20.0)
AMBIENCE_REL_DB = -24.0


# ---------------------------------------------------------------------------
# Signal-Processing Utilities
# ---------------------------------------------------------------------------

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


def _smooth_envelope(env: np.ndarray, fs: float, smooth_ms: float = 6.0) -> np.ndarray:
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


def _resample_to_48k(mono: np.ndarray, fs: float) -> np.ndarray:
    fs_int = int(round(fs))
    if fs_int == FS_TARGET:
        return mono.astype(np.float64, copy=True)
    g = math.gcd(fs_int, FS_TARGET)
    return signal.resample_poly(mono.astype(np.float64), FS_TARGET // g, fs_int // g)


def _db(val: float) -> float:
    return 20.0 * math.log10(max(val, 1e-12))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-15:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def _synthesize_stationary_ocean_bed(
    ref_audio: np.ndarray,
    n_out: int,
    fs: float,
    rng: np.random.Generator,
    hp_hz: float = 60.0,
    lpf_rolloff_hz: float = 14000.0,
) -> np.ndarray:
    """Synthesize a pure stationary underwater ambient floor matching the quietest
    25% of STFT frames of `ref_audio` via phase-randomized IFFT (zero call leakage).
    """
    n_fft = 2048
    hop = 512
    _, _, Z = signal.stft(ref_audio, fs=fs, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    frame_energy = np.mean(mag ** 2, axis=0)
    thr = float(np.percentile(frame_energy, 25))
    quiet = mag[:, frame_energy <= thr]
    if quiet.shape[1] < 2:
        quiet = mag
    psd_floor = np.median(quiet, axis=1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    psd_floor *= 1.0 / (1.0 + (freqs / lpf_rolloff_hz) ** 2.0)

    freqs_full = np.fft.rfftfreq(n_out, d=1.0 / fs)
    mag_full = np.interp(freqs_full, freqs, psd_floor)
    rand_phase = rng.uniform(0.0, 2.0 * np.pi, size=mag_full.size)
    rand_phase[0] = 0.0
    if n_out % 2 == 0:
        rand_phase[-1] = 0.0
    bed = np.fft.irfft(mag_full * np.exp(1j * rand_phase), n=n_out)
    bed = _highpass(bed, fs, cutoff_hz=hp_hz, order=2)
    return bed


def _pad_short_clip_to_4s(
    clip_48k: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    hp_hz: float = 60.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Embed a shorter (< 4.0 s) real underwater clip cleanly into a 4.0 s window
    with seamless stationary ocean-floor ambience before/after (zero abrupt cuts).
    """
    n = clip_48k.size
    if n >= N_SEG:
        seg = clip_48k[:N_SEG].astype(np.float64, copy=True)
        seg -= float(np.mean(seg))
        return seg, {"orig_duration_s": round(n / fs, 3), "padded_to_4s": False}

    # Measure quiet-frame RMS of clip to match ocean bed naturally
    frame_n = int(0.05 * fs)
    nf = max(1, n // frame_n)
    frms = np.sqrt(np.mean(clip_48k[: nf * frame_n].reshape(nf, frame_n) ** 2, axis=1) + 1e-18)
    quiet_rms = float(np.percentile(frms, 15))

    bed = _synthesize_stationary_ocean_bed(clip_48k, N_SEG, fs, rng, hp_hz=hp_hz)
    bed_rms = float(np.sqrt(np.mean(bed ** 2) + 1e-18))
    if bed_rms > 1e-12:
        bed *= quiet_rms / bed_rms

    # Place clip nicely inside the 4.0 s window (slight lead-in ~0.35 s)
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
# 1. Load Real 4.0 s Reference Clips
# ---------------------------------------------------------------------------

def load_dolphin_real_4s() -> Tuple[np.ndarray, Dict[str, Any]]:
    """Check `whistle_hsbk_orig.wav` duration first; if < 4.0 s, extract a rich 4.0 s
    *Tursiops truncatus* whistle bout from `002.wav` (t = 124.0..128.0 s, resampled 192->48 kHz).
    """
    hsbk_dur = sf.info(str(WHISTLE_HSBK_WAV)).duration if WHISTLE_HSBK_WAV.exists() else 0.0
    if hsbk_dur >= SEG_S - 0.01:
        x, fs = sf.read(str(WHISTLE_HSBK_WAV), dtype="float64")
        if x.ndim == 2:
            x = np.mean(x, axis=1)
        x48 = _resample_to_48k(x, float(fs))[:N_SEG]
        return x48, {"source_path": str(WHISTLE_HSBK_WAV), "orig_duration_s": round(hsbk_dur, 3), "used_fallback_002": False}

    # Rich Ambracia 002.wav whistle bout at t = 124.0 s (verified 13 tonal whistles, max dBIC ~155k)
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
    # Remove any stationary inverter tone (e.g. 19.66 kHz) cleanly so real & ours are fair
    x_clean, _, lines = wac.notch_stationary_lines(x48, fs=float(FS_TARGET), fmin=1500.0, fmax=22000.0)
    x_clean = x_clean[0] if x_clean.ndim == 2 else x_clean
    x_clean = _highpass(x_clean, float(FS_TARGET), cutoff_hz=350.0, order=3)
    return x_clean, {
        "source_path": str(DOLPHIN_002_WAV),
        "checked_hsbk_path": str(WHISTLE_HSBK_WAV),
        "checked_hsbk_duration_s": round(hsbk_dur, 3),
        "used_fallback_002": True,
        "slice_offset_s": t_off,
        "orig_fs_hz": int(fs_raw),
        "notched_lines_hz": [round(float(f), 1) for f in lines],
    }


def load_cross_species_real_4s(wav_path: Path, seed: int, hp_hz: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    x, fs = sf.read(str(wav_path), dtype="float64")
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    x48 = _resample_to_48k(x, float(fs))
    seg_4s, pad_info = _pad_short_clip_to_4s(x48, float(FS_TARGET), rng, hp_hz=hp_hz)
    return seg_4s, {"source_path": str(wav_path), "orig_fs_hz": int(round(fs)), **pad_info}


# ---------------------------------------------------------------------------
# 2. Layered Multi-Harmonic Marine Physics Reconstruction
# ---------------------------------------------------------------------------

def _marine_vocal_tract_gain(freq_hz: np.ndarray, harmonic_idx: int, species_key: str) -> np.ndarray:
    """Species-specific vocal-tract / melon warmth & high-frequency acoustic roll-off
    so reconstructed harmonics sound resonant and harmonious rather than harsh.
    """
    if species_key == "dolphin":
        # Melon acoustic lens: warm fundamental, smooth roll-off on upper harmonics
        if harmonic_idx == 1:
            return 1.0 / np.power(1.0 + np.power(freq_hz / 15500.0, 2.2), 0.22)
        if harmonic_idx == 2:
            return 0.92 / np.power(1.0 + np.power(freq_hz / 13500.0, 2.4), 0.35)
        return 0.78 / np.power(1.0 + np.power(freq_hz / 11500.0, 2.6), 0.45)

    if species_key == "orca":
        if harmonic_idx == 1:
            return 1.0 / np.power(1.0 + np.power(freq_hz / 11000.0, 2.2), 0.22)
        if harmonic_idx == 2:
            return 0.95 / np.power(1.0 + np.power(freq_hz / 9500.0, 2.4), 0.32)
        return 0.85 / np.power(1.0 + np.power(freq_hz / 8200.0, 2.5), 0.40)

    # Humpback whale: warm resonant laryngeal/nasal cavity around 250-900 Hz, gentle roll-off > 2.8 kHz
    warm_shelf = 1.0 + 0.14 * np.exp(-0.5 * ((freq_hz - 480.0) / 280.0) ** 2)
    if harmonic_idx == 1:
        return warm_shelf / np.power(1.0 + np.power(freq_hz / 3400.0, 2.2), 0.28)
    if harmonic_idx == 2:
        return 0.96 * warm_shelf / np.power(1.0 + np.power(freq_hz / 3000.0, 2.4), 0.35)
    return 0.82 / np.power(1.0 + np.power(freq_hz / 2600.0, 2.6), 0.42)


def _extract_demod_envelope(
    seg: np.ndarray,
    phi_raw: np.ndarray,
    harmonic_k: int,
    fs: float,
    lpf_hz: float = 48.0,
) -> Tuple[np.ndarray, float]:
    demod = seg * np.exp(-1j * float(harmonic_k) * phi_raw)
    re = _lowpass(np.real(demod), fs, cutoff_hz=lpf_hz, order=3)
    im = _lowpass(np.imag(demod), fs, cutoff_hz=lpf_hz, order=3)
    env = 2.0 * np.hypot(re, im)
    idx_pk = int(np.argmax(env))
    phi0 = float(math.atan2(im[idx_pk], re[idx_pk]))
    return np.maximum(0.0, env), phi0


def _synthesize_organic_marine_tonal(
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
    """Reconstruct a warm, living marine tonal call from extracted f0(t), real measured
    harmonic envelopes A1..A4(t), subtle physiological micro-FM, vocal-tract warmth,
    and gentle hydrodynamic breathiness.
    """
    n = seg_ev.size
    t_abs = t0 + np.arange(n, dtype=np.float64) / fs

    ct = np.asarray(contour_t, dtype=np.float64)
    cf = np.asarray(contour_f, dtype=np.float64)
    if ct.size >= 2:
        order = np.argsort(ct)
        ct, cf = ct[order], cf[order]
        uniq = np.concatenate(([True], np.diff(ct) > 1e-5))
        ct, cf = ct[uniq], cf[uniq]
    if ct.size >= 3:
        f0_raw = interpolate.PchipInterpolator(ct, cf, extrapolate=True)(t_abs)
    elif ct.size == 2:
        f0_raw = np.interp(t_abs, ct, cf)
    else:
        f0_raw = np.full(n, float(ev_info.get("f_median", 1000.0) or 1000.0), dtype=np.float64)

    f_lo_clip = 80.0 if species_key == "humpback" else (250.0 if species_key == "orca" else 1500.0)
    f0_raw = np.clip(f0_raw, f_lo_clip, 0.45 * fs)
    f_med = float(np.median(f0_raw))
    phi_raw = 2.0 * np.pi * np.cumsum(f0_raw) / fs

    # Measure true complex-demodulated envelopes for k = 1, 2, 3 (, 4 for humpback)
    lpf_k1 = 30.0 if species_key == "humpback" else (48.0 if species_key == "orca" else 56.0)
    env1, phi0_1 = _extract_demod_envelope(seg_ev, phi_raw, 1, fs, lpf_hz=lpf_k1)
    e1_energy = float(np.sum(env1 ** 2)) + 1e-18

    max_k = 4 if species_key == "humpback" else 3
    harm_envs: Dict[int, Tuple[np.ndarray, float, float]] = {}
    for k in range(2, max_k + 1):
        if k * float(np.max(f0_raw)) < 0.46 * fs:
            ek, p0k = _extract_demod_envelope(seg_ev, phi_raw, k, fs, lpf_hz=max(22.0, lpf_k1 * 0.75))
            ratio_k = min(0.90 if k == 2 else 0.55, float(np.sum(ek ** 2)) / e1_energy)
            # Gate harmonic gently by fundamental presence so background noise doesn't leak
            cap_mult = 1.25 if k == 2 else (0.85 if k == 3 else 0.55)
            ek = np.minimum(ek, cap_mult * env1)
            harm_envs[k] = (ek, p0k, ratio_k)
        else:
            harm_envs[k] = (np.zeros(n, dtype=np.float64), 0.0, 0.0)

    # Subtle physiological micro-FM vibrato & airflow/nasal-sac micro-jitter
    t_rel = np.arange(n, dtype=np.float64) / fs
    if species_key == "humpback":
        vib_rate = float(rng.uniform(5.5, 13.0))
        vib_depth = 0.0024
        jit_bp = _bandpass(rng.standard_normal(n), fs, 3.0, 28.0, order=2)
        jit_depth = 0.0014
    elif species_key == "orca":
        vib_rate = float(rng.uniform(14.0, 32.0))
        vib_depth = 0.0022
        jit_bp = _bandpass(rng.standard_normal(n), fs, 10.0, 65.0, order=2)
        jit_depth = 0.0015
    else:  # dolphin
        vib_rate = float(rng.uniform(22.0, 44.0))
        vib_depth = 0.0018
        jit_bp = _bandpass(rng.standard_normal(n), fs, 15.0, 85.0, order=2)
        jit_depth = 0.0012

    jit_bp /= float(np.std(jit_bp)) + 1e-12
    vib_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    f0_mod = f0_raw * (1.0 + vib_depth * np.sin(2.0 * np.pi * vib_rate * t_rel + vib_phase) + jit_depth * jit_bp)
    f0_mod = np.clip(f0_mod, f_lo_clip, 0.45 * fs)
    phi_mod = 2.0 * np.pi * np.cumsum(f0_mod) / fs

    # Additive harmonic synthesis with species vocal-tract warmth
    y = _marine_vocal_tract_gain(f0_mod, 1, species_key) * env1 * np.cos(phi_mod + phi0_1)
    for k in range(2, max_k + 1):
        ek, p0k, rk = harm_envs[k]
        if rk > 0.0015:
            gk = _marine_vocal_tract_gain(float(k) * f0_mod, k, species_key)
            y += gk * ek * np.cos(float(k) * phi_mod + p0k)

    # Subtle envelope-modulated hydrodynamic breathiness (2.5% - 3.8%)
    y_rms = float(np.sqrt(np.mean(y ** 2) + 1e-18))
    if y_rms > 1e-7 and n > 64:
        b_lo = max(80.0, 0.65 * f_med)
        b_hi = min(18000.0, max(2.2 * f_med, f_med + 1200.0))
        breath = _bandpass(rng.standard_normal(n), fs, b_lo, b_hi, order=3)
        env_norm = env1 / (float(np.max(env1)) + 1e-12)
        d_env = _smooth_envelope(np.maximum(0.0, np.diff(env_norm, prepend=env_norm[0])), fs, smooth_ms=5.0)
        d_env /= float(np.max(d_env)) + 1e-12
        breath *= env_norm * (1.0 + 0.35 * d_env)
        b_rms = float(np.sqrt(np.mean(breath ** 2) + 1e-18))
        breath_frac = 0.028 if species_key == "dolphin" else (0.036 if species_key == "orca" else 0.032)
        y += breath * (breath_frac * y_rms / b_rms)

    y = _taper_edges(y, fs, fade_ms=6.0)
    return y, {
        "f_med_hz": round(f_med, 1),
        "e2_e1_ratio": round(float(harm_envs[2][2]), 4),
        "e3_e1_ratio": round(float(harm_envs[3][2]), 4),
    }


def _apply_underwater_micro_reverb(x: np.ndarray, fs: float, species_key: str) -> np.ndarray:
    """Subtle shallow-water / pelagic multipath reflections:
    - Phase-inverted sea-surface reflection (Lloyd's mirror micro-echo)
    - Low-passed seafloor & water-column scatter reflections
    """
    if species_key == "humpback":
        taps = [
            (0.0085, 2800.0, -0.14),  # sea-surface reflection (phase-inverted)
            (0.0195, 2000.0, +0.11),  # seafloor bounce
            (0.0360, 1400.0, -0.075), # surface-bottom bounce
            (0.0580, 950.0,  +0.048), # distant pelagic tail
        ]
    elif species_key == "orca":
        taps = [
            (0.0055, 8500.0, -0.13),
            (0.0140, 5800.0, +0.10),
            (0.0270, 3800.0, -0.065),
            (0.0440, 2400.0, +0.040),
        ]
    else:  # Ambracia shallow gulf dolphin
        taps = [
            (0.0042, 13500.0, -0.13),
            (0.0112, 9500.0,  +0.095),
            (0.0225, 6500.0,  -0.060),
            (0.0380, 4200.0,  +0.035),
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


def reconstruct_our_4s_marine(
    real_4s: np.ndarray,
    spec: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run multi-pass `wave_audit.core` extraction on `real_4s` and build OUR
    layered multi-harmonic (+ periodic pulse for orca) physics reconstruction.
    """
    rng = np.random.default_rng(spec["seed"])
    fs = float(FS_TARGET)
    species_key = spec["species_key"]

    x_ana = _highpass(real_4s, fs, cutoff_hz=spec["ana_hp_hz"], order=3)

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
        n_passes=3,
        return_residual=False,
        seed=spec["seed"],
    )

    events = [
        e for e in audit.get("events", [])
        if e.get("verdict") in ("tonal", "impulse")
        and e.get("physics_class") in ("tonal", "periodic_pulse", "impulse")
        and float(e.get("f_median", 0.0) or 0.0) >= spec["event_fmin_hz"]
    ]
    events.sort(key=lambda e: (int(e.get("pass_idx", 1)), -float(e.get("delta_bic_tonal", 0.0))))

    y_ours = np.zeros(N_SEG, dtype=np.float64)
    x_peel = x_ana.copy()

    n_tonal = 0
    n_pulse = 0
    n_impulse = 0
    e2_ratios: List[float] = []
    e3_ratios: List[float] = []
    passes_seen: set[int] = set()

    for ev in events:
        t0 = max(0.0, float(ev["t0"]))
        t1 = min(SEG_S, float(ev["t1"]))
        if t1 - t0 < 0.015:
            continue
        i0 = int(round(t0 * fs))
        i1 = min(N_SEG, int(round(t1 * fs)))
        if i1 - i0 < 64:
            continue

        ctx_a = max(0.0, t0 - 0.20)
        ctx_b = min(SEG_S, t1 + 0.20)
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
            max_harmonics=4,
            return_wave=True,
            return_all_waves=True,
        )

        pclass = str(ev.get("physics_class", "tonal"))
        passes_seen.add(int(ev.get("pass_idx", 1)))
        seg_ev = x_peel[i0:i1]

        if pclass == "periodic_pulse":
            added = False
            if "s_pulse" in vev and vev["s_pulse"] is not None:
                sp = np.asarray(vev["s_pulse"], dtype=np.float64).ravel()
                L = min(sp.size, i1 - i0)
                if L > 32 and float(np.sqrt(np.mean(sp[:L] ** 2))) > 1e-6:
                    # Warm gentle vocal-tract low-pass on pulse train + subtle breathiness
                    sp_warm = _lowpass(sp[:L], fs, cutoff_hz=spec["pulse_lpf_hz"], order=2)
                    env_p = _smooth_envelope(np.abs(signal.hilbert(sp_warm)), fs, smooth_ms=6.0)
                    f_m = float(ev.get("f_median", 1500.0) or 1500.0)
                    br = _bandpass(rng.standard_normal(L), fs, max(120.0, 0.5 * f_m), min(14000.0, 2.2 * f_m), order=2)
                    br *= env_p / (float(np.max(env_p)) + 1e-12)
                    br *= 0.032 * float(np.sqrt(np.mean(sp_warm ** 2))) / (float(np.sqrt(np.mean(br ** 2))) + 1e-12)
                    y_ours[i0 : i0 + L] += _taper_edges(sp_warm + br, fs, fade_ms=5.0)
                    x_peel[i0 : i0 + L] -= sp[:L]
                    n_pulse += 1
                    added = True
            if not added and "s_tonal" in vev and vev["s_tonal"] is not None:
                ct = vev.get("contour_t") or ev.get("contour_t") or [t0, t1]
                cf = vev.get("contour_f") or ev.get("contour_f") or [ev.get("f_median", 1500.0)] * 2
                y_syl, st = _synthesize_organic_marine_tonal(seg_ev, fs, t0, t1, ct, cf, vev, species_key, rng)
                y_ours[i0:i1] += y_syl
                e2_ratios.append(st["e2_e1_ratio"])
                e3_ratios.append(st["e3_e1_ratio"])
                n_tonal += 1

        elif pclass == "tonal":
            ct = vev.get("contour_t") or ev.get("contour_t") or [t0, t1]
            cf = vev.get("contour_f") or ev.get("contour_f") or [ev.get("f_median", 1500.0)] * 2
            y_syl, st = _synthesize_organic_marine_tonal(seg_ev, fs, t0, t1, ct, cf, vev, species_key, rng)
            y_ours[i0:i1] += y_syl
            n_tonal += 1
            e2_ratios.append(st["e2_e1_ratio"])
            e3_ratios.append(st["e3_e1_ratio"])

            if "s_tonal" in vev and vev["s_tonal"] is not None:
                sw = np.asarray(vev["s_tonal"], dtype=np.float64).ravel()
                L = min(sw.size, i1 - i0)
                x_peel[i0 : i0 + L] -= sw[:L]

        elif pclass == "impulse" and species_key == "orca":
            if "s_impulse" in vev and vev["s_impulse"] is not None:
                si = np.asarray(vev["s_impulse"], dtype=np.float64).ravel()
                L = min(si.size, i1 - i0)
                if L > 16 and float(np.sqrt(np.mean(si[:L] ** 2))) > 1e-6:
                    y_ours[i0 : i0 + L] += _taper_edges(_lowpass(si[:L], fs, spec["pulse_lpf_hz"], 2), fs, fade_ms=3.0)
                    x_peel[i0 : i0 + L] -= si[:L]
                    n_impulse += 1

    # Subtle underwater multipath micro-reverb
    y_ours = _apply_underwater_micro_reverb(y_ours, fs, species_key)

    # Gentle stationary underwater ocean bed at -24 dB relative to call RMS
    call_rms = float(np.sqrt(np.mean(y_ours ** 2) + 1e-18))
    ocean = _synthesize_stationary_ocean_bed(real_4s, N_SEG, fs, rng, hp_hz=spec["real_hp_hz"])
    ocean_rms = float(np.sqrt(np.mean(ocean ** 2) + 1e-18))
    if call_rms > 1e-7 and ocean_rms > 1e-12:
        y_ours = y_ours + ocean * ((10.0 ** (AMBIENCE_REL_DB / 20.0)) * (call_rms / ocean_rms))

    y_ours = _taper_edges(y_ours, fs, fade_ms=25.0)

    recon_stats = {
        "n_events_total": len(events),
        "n_passes_used": max(passes_seen) if passes_seen else 0,
        "n_tonal": n_tonal,
        "n_pulse": n_pulse,
        "n_impulse": n_impulse,
        "mean_e2_e1_ratio": round(float(np.mean(e2_ratios)), 4) if e2_ratios else 0.0,
        "mean_e3_e1_ratio": round(float(np.mean(e3_ratios)), 4) if e3_ratios else 0.0,
        "ambience_rel_db": AMBIENCE_REL_DB,
    }
    return y_ours, recon_stats


# ---------------------------------------------------------------------------
# 3. A/B Assembly, 0.5x Time Expansion, Verification & Metrics
# ---------------------------------------------------------------------------

def compute_ab_metrics(
    real_4s: np.ndarray,
    ours_4s: np.ndarray,
    fs: float,
    band_lo: float,
    band_hi: float,
) -> Dict[str, Any]:
    r_bp = _bandpass(real_4s, fs, band_lo, band_hi, order=4)
    o_bp = _bandpass(ours_4s, fs, band_lo, band_hi, order=4)

    # 1. Envelope correlation (10 ms RMS)
    step = int(round(0.010 * fs))
    nf = r_bp.size // step
    env_r = np.sqrt(np.mean(r_bp[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-18)
    env_o = np.sqrt(np.mean(o_bp[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-18)
    env_corr = _pearson(env_r, env_o)
    env_log_corr = _pearson(np.log1p(env_r / (np.median(env_r) + 1e-12)), np.log1p(env_o / (np.median(env_o) + 1e-12)))

    # 2. Spectral PSD correlation (Welch log-PSD in species band)
    f_w, p_r = signal.welch(r_bp, fs=fs, nperseg=2048)
    _, p_o = signal.welch(o_bp, fs=fs, nperseg=2048)
    band = (f_w >= band_lo) & (f_w <= band_hi)
    spec_psd_corr = _pearson(np.log10(p_r[band] + 1e-15), np.log10(p_o[band] + 1e-15))

    # 3. STFT log-magnitude spectrogram correlation
    f_s, _, Z_r = signal.stft(r_bp, fs=fs, nperseg=1024, noverlap=768)
    _, _, Z_o = signal.stft(o_bp, fs=fs, nperseg=1024, noverlap=768)
    s_band = (f_s >= band_lo) & (f_s <= band_hi)
    stft_corr = _pearson(
        np.log10(np.abs(Z_r[s_band, :]) + 1e-6).ravel(),
        np.log10(np.abs(Z_o[s_band, :]) + 1e-6).ravel(),
    )

    # 4. Waveform correlation (zero-lag & max normalized cross-corr within +/- 5 ms)
    wf_zero = _pearson(r_bp, o_bp)
    max_lag = int(round(0.005 * fs))
    r_n = r_bp / (float(np.linalg.norm(r_bp)) + 1e-15)
    o_n = o_bp / (float(np.linalg.norm(o_bp)) + 1e-15)
    n_fft_c = 1 << int(math.ceil(math.log2(r_n.size + o_n.size)))
    cc = np.fft.irfft(np.fft.rfft(r_n, n_fft_c) * np.conj(np.fft.rfft(o_n, n_fft_c)), n=n_fft_c)
    lags = np.concatenate((cc[-max_lag:], cc[: max_lag + 1]))
    wf_xcorr_max = float(np.max(np.abs(lags)))

    return {
        "eval_band_hz": [band_lo, band_hi],
        "envelope_corr": round(env_corr, 4),
        "envelope_log_corr": round(env_log_corr, 4),
        "spectral_psd_corr": round(spec_psd_corr, 4),
        "spectrogram_stft_corr": round(stft_corr, 4),
        "waveform_corr_zero_lag": round(wf_zero, 4),
        "waveform_xcorr_max_5ms": round(wf_xcorr_max, 4),
    }


def assemble_and_save_ab(
    real_4s_raw: np.ndarray,
    ours_4s_raw: np.ndarray,
    out_path: Path,
    real_hp_hz: float,
    band_lo: float,
    band_hi: float,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    real_4s = _taper_edges(_highpass(real_4s_raw, float(FS_TARGET), cutoff_hz=real_hp_hz, order=2), float(FS_TARGET), fade_ms=25.0)
    ours_4s = ours_4s_raw.copy()

    rms_r = float(np.sqrt(np.mean(real_4s ** 2) + 1e-18))
    rms_o = float(np.sqrt(np.mean(ours_4s ** 2) + 1e-18))
    if rms_o > 1e-12:
        ours_4s = ours_4s * (rms_r / rms_o)

    ab = np.concatenate([real_4s, np.zeros(N_SIL, dtype=np.float64), ours_4s])
    peak = float(np.max(np.abs(ab))) + 1e-12
    ab *= PEAK_TARGET_LIN / peak

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), ab.astype(np.float32), FS_TARGET, subtype="PCM_16")

    rd, fs_rd = sf.read(str(out_path), dtype="float64")
    assert fs_rd == FS_TARGET and rd.size == N_TOTAL

    real_f = rd[:N_SEG]
    sil_f = rd[N_SEG : N_SEG + N_SIL]
    ours_f = rd[N_SEG + N_SIL :]
    rms_real_db = _db(float(np.sqrt(np.mean(real_f ** 2) + 1e-18)))
    rms_ours_db = _db(float(np.sqrt(np.mean(ours_f ** 2) + 1e-18)))
    peak_db = _db(float(np.max(np.abs(rd))))

    checks = {
        "fs_hz": int(fs_rd),
        "duration_s": round(rd.size / float(fs_rd), 4),
        "n_samples": int(rd.size),
        "structure": "[0.0-4.0s REAL] -> [4.0-5.0s SILENCE] -> [5.0-9.0s OURS]",
        "peak_dbfs": round(peak_db, 3),
        "non_clipping": bool(peak_db <= -2.90),
        "rms_real_dbfs": round(rms_real_db, 3),
        "rms_ours_dbfs": round(rms_ours_db, 3),
        "rms_delta_db": round(abs(rms_real_db - rms_ours_db), 4),
        "silence_max_abs": round(float(np.max(np.abs(sil_f))), 6),
    }
    metrics = compute_ab_metrics(real_f, ours_f, float(FS_TARGET), band_lo, band_hi)
    return ab, checks, metrics


def save_time_expanded_05x(
    ab_1x: np.ndarray,
    out_path: Path,
    band_lo_1x: float,
    band_hi_1x: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Exact artifact-free 0.5x tape-speed time expansion (2x slower, 1 octave warmer)
    by 2x polyphase upsampling played back at 48 kHz: [8.0s REAL] -> [2.0s SILENCE] -> [8.0s OURS].
    """
    ab_05x = signal.resample_poly(ab_1x, up=2, down=1)
    # Keep silence segment strictly zero and re-normalize peak to -3.0 dBFS
    n_seg_2 = 2 * N_SEG
    n_sil_2 = 2 * N_SIL
    ab_05x[n_seg_2 : n_seg_2 + n_sil_2] = 0.0
    peak = float(np.max(np.abs(ab_05x))) + 1e-12
    ab_05x *= PEAK_TARGET_LIN / peak

    sf.write(str(out_path), ab_05x.astype(np.float32), FS_TARGET, subtype="PCM_16")
    rd, fs_rd = sf.read(str(out_path), dtype="float64")
    assert fs_rd == FS_TARGET and rd.size == 2 * N_TOTAL

    real_f = rd[:n_seg_2]
    sil_f = rd[n_seg_2 : n_seg_2 + n_sil_2]
    ours_f = rd[n_seg_2 + n_sil_2 :]
    rms_real_db = _db(float(np.sqrt(np.mean(real_f ** 2) + 1e-18)))
    rms_ours_db = _db(float(np.sqrt(np.mean(ours_f ** 2) + 1e-18)))
    peak_db = _db(float(np.max(np.abs(rd))))

    checks = {
        "fs_hz": int(fs_rd),
        "duration_s": round(rd.size / float(fs_rd), 4),
        "n_samples": int(rd.size),
        "speed_factor": 0.5,
        "pitch_shift_octaves": -1.0,
        "structure": "[0.0-8.0s REAL @ 0.5x] -> [8.0-10.0s SILENCE] -> [10.0-18.0s OURS @ 0.5x]",
        "peak_dbfs": round(peak_db, 3),
        "non_clipping": bool(peak_db <= -2.90),
        "rms_real_dbfs": round(rms_real_db, 3),
        "rms_ours_dbfs": round(rms_ours_db, 3),
        "rms_delta_db": round(abs(rms_real_db - rms_ours_db), 4),
        "silence_max_abs": round(float(np.max(np.abs(sil_f))), 6),
    }
    metrics = compute_ab_metrics(real_f, ours_f, float(FS_TARGET), band_lo_1x * 0.5, band_hi_1x * 0.5)
    return checks, metrics


# ---------------------------------------------------------------------------
# 4. Main Entry Point
# ---------------------------------------------------------------------------

SPECIES_SPECS = [
    {
        "out_wav": "01_dolphin_ambracia_real_vs_ours_ab.wav",
        "out_wav_05x": "01b_dolphin_ambracia_05x_ab.wav",
        "species_key": "dolphin",
        "common": "Bottlenose Dolphin (Ambracia Gulf)",
        "scientific": "Tursiops truncatus",
        "core_domain": "dolphin",
        "fmin_hz": 3000.0,
        "fmax_hz": 19000.0,
        "event_fmin_hz": 2500.0,
        "min_dur_s": 0.030,
        "snr_seed_db": 5.0,
        "ana_hp_hz": 1800.0,
        "real_hp_hz": 350.0,
        "pulse_lpf_hz": 15000.0,
        "eval_band": (3000.0, 18500.0),
        "seed": 1101,
    },
    {
        "out_wav": "02_orca_srkw_real_vs_ours_ab.wav",
        "species_key": "orca",
        "common": "Killer Whale (Southern Resident SRKW)",
        "scientific": "Orcinus orca",
        "core_domain": "orca",
        "fmin_hz": 300.0,
        "fmax_hz": 14000.0,
        "event_fmin_hz": 250.0,
        "min_dur_s": 0.045,
        "snr_seed_db": 4.2,
        "ana_hp_hz": 220.0,
        "real_hp_hz": 80.0,
        "pulse_lpf_hz": 11500.0,
        "eval_band": (350.0, 13500.0),
        "seed": 2202,
    },
    {
        "out_wav": "03_humpback_real_vs_ours_ab.wav",
        "species_key": "humpback",
        "common": "Humpback Whale Song",
        "scientific": "Megaptera novaeangliae",
        "core_domain": "orca",
        "fmin_hz": 100.0,
        "fmax_hz": 4800.0,
        "event_fmin_hz": 100.0,
        "min_dur_s": 0.075,
        "snr_seed_db": 3.8,
        "ana_hp_hz": 90.0,
        "real_hp_hz": 55.0,
        "pulse_lpf_hz": 3800.0,
        "eval_band": (120.0, 4500.0),
        "seed": 3303,
    },
]


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("MARINE BIOACOUSTICS — A/B REAL vs OURS LAYERED PHYSICS SYNTHESIS (48 kHz)")
    print("=" * 78, flush=True)

    manifest: Dict[str, Any] = {
        "title": "Marine Bioacoustics A/B Real-vs-Ours Layered Physics Reconstruction",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fs_hz": FS_TARGET,
        "segment_real_s": SEG_S,
        "segment_silence_s": SIL_S,
        "segment_ours_s": SEG_S,
        "total_duration_1x_s": TOTAL_S,
        "peak_target_dbfs": PEAK_TARGET_DBFS,
        "synthesis_features": [
            "3-pass wave_audit.core.audit_recording(peel_whistles=True, n_passes=3)",
            "wave_audit.core.verify_event(return_wave=True, return_all_waves=True, max_harmonics=4)",
            "real complex-demodulated harmonic envelopes A1..A4(t) along PCHIP f0(t) contour",
            "species-specific vocal-tract / melon warmth roll-off & physiological micro-FM",
            "layered periodic-pulse (s_pulse) + tonal (s_tonal) reconstruction for Orca calls",
            "underwater multipath micro-reverb (phase-inverted surface + damped seafloor taps)",
            "phase-randomized stationary ocean-floor ambience at -24 dB (zero call leakage)",
        ],
        "files": [],
    }

    for spec in SPECIES_SPECS:
        t0 = time.time()
        print(f"\n--- {spec['common']} ({spec['scientific']}) ---", flush=True)

        if spec["species_key"] == "dolphin":
            real_4s, src_meta = load_dolphin_real_4s()
        elif spec["species_key"] == "orca":
            real_4s, src_meta = load_cross_species_real_4s(ORCA_SRKW_WAV, spec["seed"] + 7, spec["real_hp_hz"])
        else:
            real_4s, src_meta = load_cross_species_real_4s(HUMPBACK_WAV, spec["seed"] + 7, spec["real_hp_hz"])

        ours_4s, recon_stats = reconstruct_our_4s_marine(real_4s, spec)

        out_wav = OUT_DIR / spec["out_wav"]
        ab_1x, checks, metrics = assemble_and_save_ab(
            real_4s, ours_4s, out_wav, spec["real_hp_hz"], spec["eval_band"][0], spec["eval_band"][1]
        )
        dt = round(time.time() - t0, 2)

        entry = {
            "filename": spec["out_wav"],
            "path": str(out_wav),
            "species_key": spec["species_key"],
            "common": spec["common"],
            "scientific": spec["scientific"],
            "real_source": src_meta,
            "reconstruction": recon_stats,
            "audio_verification": checks,
            "similarity_metrics": metrics,
            "runtime_s": dt,
        }
        manifest["files"].append(entry)

        print(
            f"  [SAVED] {out_wav.name} | {checks['duration_s']:.1f}s | "
            f"peak={checks['peak_dbfs']:.2f} dBFS | "
            f"RMS real={checks['rms_real_dbfs']:.2f} vs ours={checks['rms_ours_dbfs']:.2f} dBFS "
            f"(d={checks['rms_delta_db']:.3f} dB)",
            flush=True,
        )
        print(
            f"  [EVENTS] total={recon_stats['n_events_total']} (passes={recon_stats['n_passes_used']}, "
            f"tonal={recon_stats['n_tonal']}, pulse={recon_stats['n_pulse']}, imp={recon_stats['n_impulse']}) | "
            f"E2/E1={recon_stats['mean_e2_e1_ratio']:.3f}, E3/E1={recon_stats['mean_e3_e1_ratio']:.3f}",
            flush=True,
        )
        print(
            f"  [METRICS] env_r={metrics['envelope_corr']:.3f} (log={metrics['envelope_log_corr']:.3f}) | "
            f"spec_psd_r={metrics['spectral_psd_corr']:.3f} | stft_r={metrics['spectrogram_stft_corr']:.3f} | "
            f"wf_xcorr5ms={metrics['waveform_xcorr_max_5ms']:.3f} | {dt:.1f}s",
            flush=True,
        )

        # Also emit 0.5x time-expanded dolphin A/B track (1 octave warmer)
        if "out_wav_05x" in spec:
            out_05x = OUT_DIR / spec["out_wav_05x"]
            checks_05, metrics_05 = save_time_expanded_05x(
                ab_1x, out_05x, spec["eval_band"][0], spec["eval_band"][1]
            )
            manifest["files"].append({
                "filename": spec["out_wav_05x"],
                "path": str(out_05x),
                "species_key": "dolphin_05x",
                "common": spec["common"] + " (0.5x speed / -1 octave)",
                "scientific": spec["scientific"],
                "derived_from": spec["out_wav"],
                "audio_verification": checks_05,
                "similarity_metrics": metrics_05,
            })
            print(
                f"  [SAVED] {out_05x.name} | {checks_05['duration_s']:.1f}s | "
                f"peak={checks_05['peak_dbfs']:.2f} dBFS | "
                f"RMS real={checks_05['rms_real_dbfs']:.2f} vs ours={checks_05['rms_ours_dbfs']:.2f} dBFS "
                f"(d={checks_05['rms_delta_db']:.3f} dB) | "
                f"env_r={metrics_05['envelope_corr']:.3f} | spec_psd_r={metrics_05['spectral_psd_corr']:.3f}",
                flush=True,
            )

    manifest["total_runtime_s"] = round(time.time() - t_start, 2)
    manifest_path = OUT_DIR / "marine_ab_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Manifest saved -> {manifest_path} (total {manifest['total_runtime_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
