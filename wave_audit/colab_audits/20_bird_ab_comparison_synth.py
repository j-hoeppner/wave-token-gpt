#!/usr/bin/env python3
"""Standalone A/B Real-vs-Ours German Winter Bird Physics Synthesis Script.

Creates 3 side-by-side 48 kHz A/B comparison `.wav` files (9.0 s each):
    [4.0 s REAL Xeno-canto German bird song/call]
  -> [1.0 s silence]
  -> [4.0 s OUR layered physics-reconstructed variant]

Species:
  1. 01_kohlmeise_real_vs_ours_ab.wav  (Parus major, Great Tit)
  2. 02_rotkehlchen_real_vs_ours_ab.wav (Erithacus rubecula, European Robin)
  3. 03_amsel_real_vs_ours_ab.wav      (Turdus merula, Eurasian Blackbird)

Design goals for "OUR" 4.0 s physics-reconstructed variant (natural living bird,
NOT a sterile sine wave):
  - Multi-pass `wave_audit.core.audit_recording(..., domain="bird", peel_whistles=True, n_passes=3)`
    plus `wave_audit.core.verify_event(..., domain="bird", return_wave=True, return_all_waves=True)`
    to capture layered syllables: primary voice, overlapping/secondary syrinx voice,
    harmonics, periodic pulse-train textures, and sharp avian transients.
  - True extracted f0(t) contour with subtle physiological syrinx micro-FM vibrato/jitter
    and true per-syllable Hilbert/complex-demodulated amplitude envelopes (no flat boxcars).
  - Measured 2nd & 3rd harmonic energy ratios (E2/E1, E3/E1) with gentle natural avian
    vocal-tract formant & high-frequency air-absorption roll-off.
  - Subtle band-limited syrinx breathiness (3.5-5.0% envelope-modulated band-passed airflow
    noise, slightly enhanced on syllable attacks and high notes).
  - Subtle open-air woodland early reflections (3 low-passed taps at 9.5, 17.3, 26.8 ms)
    plus ultra-soft phase-randomized stationary winter-air ambience at -26 dB.
  - Matched RMS loudness between the real 4.0 s half and our 4.0 s half, peak-normalized
    to -3.0 dBFS (non-clipping), with full metrics written to `ab_compare_manifest.json`.
"""
from __future__ import annotations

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
# Paths & Constants
# ---------------------------------------------------------------------------

BIRDS_DIR = Path(
    r"D:\Solarboot-Projekte\projects\ambracia-dolphin-acoustics"
    r"\hydro-analyse\ergebnisse\explorativ\wave_v8_results\birds_winter_de"
)
RECEIPT_PATH = BIRDS_DIR / "german_winter_birds_receipt.json"
PARQUET_CACHE_PATH = BIRDS_DIR / "xcm_metadata_cache.parquet"
OUT_DIR = BIRDS_DIR / "ab_compare"

FS_TARGET = 48000
SEG_S = 4.0
SIL_S = 1.0
TOTAL_S = 2.0 * SEG_S + SIL_S  # 9.0 s
N_SEG = int(round(SEG_S * FS_TARGET))
N_SIL = int(round(SIL_S * FS_TARGET))
N_TOTAL = int(round(TOTAL_S * FS_TARGET))

PEAK_TARGET_DBFS = -3.0
PEAK_TARGET_LIN = 10.0 ** (PEAK_TARGET_DBFS / 20.0)
AMBIENCE_REL_DB = -26.0

SPECIES_SPECS = [
    {
        "out_wav": "01_kohlmeise_real_vs_ours_ab.wav",
        "ebird_code": "gretit1",
        "german": "Kohlmeise",
        "english": "Great Tit",
        "scientific": "Parus major",
        "seed": 101,
        "fmin_hz": 1200.0,
        "fmax_hz": 11500.0,
    },
    {
        "out_wav": "02_rotkehlchen_real_vs_ours_ab.wav",
        "ebird_code": "eurrob1",
        "german": "Rotkehlchen",
        "english": "European Robin",
        "scientific": "Erithacus rubecula",
        "seed": 202,
        "fmin_hz": 1100.0,
        "fmax_hz": 11500.0,
    },
    {
        "out_wav": "03_amsel_real_vs_ours_ab.wav",
        "ebird_code": "eurbla",
        "german": "Amsel",
        "english": "Eurasian Blackbird",
        "scientific": "Turdus merula",
        "seed": 303,
        "fmin_hz": 900.0,
        "fmax_hz": 10500.0,
    },
]


# ---------------------------------------------------------------------------
# 1. Candidate Selection & Streaming Real German Bird Recordings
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


def build_species_candidates(ebird_code: str, max_candidates: int = 8) -> List[Dict[str, Any]]:
    """Gather clean German song/call Xeno-canto candidates from `german_winter_birds_receipt.json`
    first, supplemented by Quality-A German songs from `xcm_metadata_cache.parquet`.
    """
    candidates: List[Dict[str, Any]] = []
    seen_xc: set[int] = set()

    # Load parquet metadata for detected_events / quality lookup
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
            ev_list: List[Tuple[float, float]] = []
            det_ev = row.get("detected_events")
            if det_ev is not None and hasattr(det_ev, "__len__"):
                for pair in det_ev:
                    try:
                        if len(pair) >= 2:
                            ev_list.append((float(pair[0]), float(pair[1])))
                    except Exception:
                        pass
            peaks_list: List[float] = []
            peaks = row.get("peaks")
            if peaks is not None and hasattr(peaks, "__len__"):
                for p in peaks[:20]:
                    try:
                        pf = float(p)
                        if math.isfinite(pf):
                            peaks_list.append(pf)
                    except Exception:
                        pass
            meta_by_xc[xc_id] = {
                "quality": str(row.get("quality", "")),
                "length_s": float(pd.to_numeric(row.get("length"), errors="coerce") or 20.0),
                "call_type_raw": str(row.get("call_type", "")),
                "recordist": str(row.get("recordist", "unknown")),
                "license": str(row.get("license", "")),
                "lat": float(row["lat"]) if pd.notna(row.get("lat")) else None,
                "long": float(row["long"]) if pd.notna(row.get("long")) else None,
                "detected_events": ev_list[:20],
                "peaks": peaks_list,
            }

    # 1) Prioritize verified German songs from german_winter_birds_receipt.json
    if RECEIPT_PATH.exists():
        receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        prov = receipt.get("dataset", {}).get("sample_provenance", [])
        # Songs first, then calls
        prov_sp = [p for p in prov if p.get("species") == ebird_code]
        prov_sp.sort(key=lambda p: (0 if p.get("meaning") == "song" else 1, -int(p.get("n_events", 0))))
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
                "license": str(p.get("license", m.get("license", ""))),
                "quality": m.get("quality", "A"),
                "detected_events": m.get("detected_events", []),
                "peaks": m.get("peaks", []),
            })

    # 2) Supplement with Quality-A German songs from parquet cache
    if df_sp is not None and len(candidates) < max_candidates:
        df_sp["is_de"] = [_is_germany(la, lo) for la, lo in zip(df_sp["lat"], df_sp["long"])]
        df_sp["is_song"] = df_sp["call_type"].astype(str).str.lower().str.contains("song", na=False)
        df_sp["qual_rank"] = df_sp["quality"].map({"A": 0, "B": 1, "C": 2}).fillna(3)
        df_sp["len_num"] = pd.to_numeric(df_sp["length"], errors="coerce").fillna(30.0)
        pool = df_sp[(df_sp["is_de"]) & (df_sp["is_song"]) & (df_sp["len_num"] >= 5.0) & (df_sp["len_num"] <= 45.0)]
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
                "meaning": "song",
                "call_type_raw": m.get("call_type_raw", "song"),
                "recordist": m.get("recordist", "unknown"),
                "geo_zone": geo_zone,
                "license": m.get("license", ""),
                "quality": m.get("quality", ""),
                "detected_events": m.get("detected_events", []),
                "peaks": m.get("peaks", []),
            })
            if len(candidates) >= max_candidates:
                break

    return candidates[:max_candidates]


def _resample_to_48k(mono: np.ndarray, fs: float) -> np.ndarray:
    fs_int = int(round(fs))
    if fs_int == FS_TARGET:
        return mono.astype(np.float64, copy=True)
    g = math.gcd(fs_int, FS_TARGET)
    up = FS_TARGET // g
    down = fs_int // g
    return signal.resample_poly(mono.astype(np.float64), up, down)


def _select_best_4s_window(
    audio_48k: np.ndarray,
    fmin_hz: float,
    fmax_hz: float,
) -> Tuple[np.ndarray, float, float]:
    """Slide a 4.0 s window over a 48 kHz mono recording and select the cleanest,
    highest-SNR active bird-song window (avoiding silence, heavy rumble, or clipping).
    Returns `(seg_4s, t_offset_s, quality_score)`.
    """
    n = audio_48k.size
    if n < N_SEG:
        pad = np.zeros(N_SEG, dtype=np.float64)
        pad[:n] = audio_48k
        return pad, 0.0, 0.0

    # Band-pass for bird band & low-frequency rumble band
    nyq = 0.5 * FS_TARGET
    sos_bird = signal.butter(4, [fmin_hz / nyq, min(fmax_hz, 14000.0) / nyq], btype="bandpass", output="sos")
    sos_low = signal.butter(3, 550.0 / nyq, btype="lowpass", output="sos")
    x_bird = signal.sosfiltfilt(sos_bird, audio_48k)
    x_low = signal.sosfiltfilt(sos_low, audio_48k)

    # Frame RMS at 50 ms
    frame_n = int(0.05 * FS_TARGET)
    n_frames = n // frame_n
    b_rms = np.sqrt(np.mean(x_bird[: n_frames * frame_n].reshape(n_frames, frame_n) ** 2, axis=1) + 1e-18)
    l_rms = np.sqrt(np.mean(x_low[: n_frames * frame_n].reshape(n_frames, frame_n) ** 2, axis=1) + 1e-18)

    win_frames = int(round(SEG_S / 0.05))  # 80 frames
    hop_frames = 10  # 0.5 s hop
    best_score = -1e9
    best_f0 = 0

    for f0 in range(0, max(1, n_frames - win_frames + 1), hop_frames):
        wb = b_rms[f0 : f0 + win_frames]
        wl = l_rms[f0 : f0 + win_frames]
        floor_b = float(np.percentile(wb, 20)) + 1e-12
        peak_b = float(np.percentile(wb, 92)) + 1e-12
        snr_db = 20.0 * math.log10(peak_b / floor_b)
        active_frac = float(np.mean(wb > floor_b * 2.5))  # frames > +8 dB above floor
        rumble_ratio = float(np.median(wl)) / (float(np.percentile(wb, 80)) + 1e-12)
        # Prefer rich vocal activity (25%-75% duty), strong SNR, low rumble
        duty_bonus = 1.0 - abs(active_frac - 0.50) * 1.4
        score = snr_db + 8.0 * duty_bonus - 6.0 * min(rumble_ratio, 3.0)
        if active_frac < 0.12:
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


def fetch_best_real_4s_clip(spec: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Stream up to 4 top German candidates in RAM from Xeno-canto and pick the cleanest 4.0 s clip."""
    cands = build_species_candidates(spec["ebird_code"], max_candidates=8)
    headers = {"User-Agent": "WAVE-AUDIT-BirdABSynth/1.0 (bioacoustics research)"}
    best_seg: Optional[np.ndarray] = None
    best_meta: Optional[Dict[str, Any]] = None
    best_score = -1e9
    n_evaluated = 0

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
            if fs < 22050 or data.shape[0] < int(3.8 * fs):
                continue
            mono = data[:, 0] if data.shape[1] == 1 else np.mean(data, axis=1)
            mono_48k = _resample_to_48k(mono, float(fs))
            seg, t_off, score = _select_best_4s_window(mono_48k, spec["fmin_hz"], spec["fmax_hz"])
            if float(np.max(np.abs(seg))) < 1e-4:
                continue
            # Bonus for Quality A and receipt provenance
            if str(cand.get("quality", "")).upper() == "A":
                score += 2.5
            if cand.get("source") == "german_winter_birds_receipt.json":
                score += 2.0
            n_evaluated += 1
            print(
                f"  [{spec['german']}] XC{xc_id} ({cand['recordist']}, {cand['geo_zone']}, Q={cand['quality']}, "
                f"fs={int(fs)}Hz, off={t_off:.2f}s) -> window_score={score:.2f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_seg = seg
                best_meta = {
                    **{k: v for k, v in cand.items() if k not in ("detected_events", "peaks")},
                    "url": url,
                    "orig_fs_hz": int(round(fs)),
                    "window_offset_s": round(t_off, 3),
                    "window_quality_score": round(score, 2),
                }
            if n_evaluated >= 3 and best_score >= 16.0:
                break
        except Exception as exc:
            print(f"  [{spec['german']}] XC{xc_id} fetch/decode skip: {exc}", flush=True)
            continue

    if best_seg is None or best_meta is None:
        raise RuntimeError(f"Could not fetch a clean real 4.0 s clip for {spec['german']} ({spec['ebird_code']})")
    return best_seg, best_meta


# ---------------------------------------------------------------------------
# 2. Multi-Pass WAVE-AUDIT Extraction & Living-Bird Physics Reconstruction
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


def _smooth_envelope(env: np.ndarray, fs: float, smooth_ms: float = 5.0) -> np.ndarray:
    """Zero-phase Gaussian-like smoothing of a non-negative amplitude envelope."""
    win = max(5, int(round((smooth_ms * 1e-3) * fs)))
    if win % 2 == 0:
        win += 1
    if win >= env.size:
        return np.full_like(env, float(np.mean(env)))
    k = signal.windows.hann(win)
    k /= np.sum(k)
    return np.maximum(0.0, signal.fftconvolve(env, k, mode="same"))


def _taper_edges(x: np.ndarray, fs: float, fade_ms: float = 6.0) -> np.ndarray:
    out = x.copy()
    n = out.size
    tap = min(n // 4, max(4, int(round((fade_ms * 1e-3) * fs))))
    if tap > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(tap) / tap))
        out[:tap] *= ramp
        out[-tap:] *= ramp[::-1]
    return out


def _vocal_tract_formant_gain(freq_hz: np.ndarray, harmonic_idx: int) -> np.ndarray:
    """Gentle avian vocal-tract & air-absorption high-frequency roll-off so upper
    harmonics and very high fundamentals sound warm and organic rather than piercing.
    """
    if harmonic_idx == 1:
        # Very mild high-end air softening above 7.5 kHz
        return 1.0 / np.power(1.0 + np.power(freq_hz / 9500.0, 2.2), 0.20)
    if harmonic_idx == 2:
        return 1.0 / np.power(1.0 + np.power(freq_hz / 7200.0, 2.4), 0.38)
    return 1.0 / np.power(1.0 + np.power(freq_hz / 6200.0, 2.6), 0.48)


def _extract_demod_envelope(
    seg: np.ndarray,
    phi_raw: np.ndarray,
    harmonic_k: int,
    fs: float,
    lpf_hz: float = 55.0,
) -> Tuple[np.ndarray, float]:
    """Measure the true instantaneous amplitude envelope A_k(t) and initial phase of
    harmonic `k` from `seg` via complex demodulation along `k * phi_raw(t)`.
    """
    demod = seg * np.exp(-1j * float(harmonic_k) * phi_raw)
    re = _lowpass(np.real(demod), fs, cutoff_hz=lpf_hz, order=3)
    im = _lowpass(np.imag(demod), fs, cutoff_hz=lpf_hz, order=3)
    env = 2.0 * np.hypot(re, im)
    # Peak-weighted initial phase estimate
    idx_pk = int(np.argmax(env))
    phi0 = float(math.atan2(im[idx_pk], re[idx_pk]))
    return np.maximum(0.0, env), phi0


def _synthesize_organic_tonal_syllable(
    seg_ev: np.ndarray,
    fs: float,
    t0: float,
    t1: float,
    contour_t: Sequence[float],
    contour_f: Sequence[float],
    ev_info: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Reconstruct a single living-bird tonal syllable from extracted f0(t), measured
    harmonic envelopes A1(t), A2(t), A3(t), organic micro-FM vibrato/jitter, vocal-tract
    formant roll-off, optional biphonic 2nd syrinx voice, and band-limited syrinx breathiness.
    """
    n = seg_ev.size
    t_abs = t0 + np.arange(n, dtype=np.float64) / fs

    # 1. Smoothly interpolate extracted f0(t) contour
    ct = np.asarray(contour_t, dtype=np.float64)
    cf = np.asarray(contour_f, dtype=np.float64)
    if ct.size >= 2:
        order = np.argsort(ct)
        ct, cf = ct[order], cf[order]
        uniq_mask = np.concatenate(([True], np.diff(ct) > 1e-5))
        ct, cf = ct[uniq_mask], cf[uniq_mask]
    if ct.size >= 3:
        pchip = interpolate.PchipInterpolator(ct, cf, extrapolate=True)
        f0_raw = pchip(t_abs)
    elif ct.size == 2:
        f0_raw = np.interp(t_abs, ct, cf)
    else:
        f_med_fallback = float(ev_info.get("f_median", 3500.0) or 3500.0)
        f0_raw = np.full(n, f_med_fallback, dtype=np.float64)

    f0_raw = np.clip(f0_raw, 600.0, 0.44 * fs)
    f_med = float(np.median(f0_raw))
    phi_raw = 2.0 * np.pi * np.cumsum(f0_raw) / fs

    # 2. Measure true Hilbert/complex-demodulated amplitude envelopes for harmonics k = 1, 2, 3
    # Faster LPF (65 Hz) for short bird syllables so crisp attacks/trills stay alive
    lpf_k1 = 68.0 if (t1 - t0) < 0.25 else 52.0
    env1, phi0_1 = _extract_demod_envelope(seg_ev, phi_raw, 1, fs, lpf_hz=lpf_k1)
    e1_energy = float(np.sum(env1 ** 2)) + 1e-18

    env2 = np.zeros(n, dtype=np.float64)
    phi0_2 = 0.0
    e2_ratio = 0.0
    if 2.0 * float(np.max(f0_raw)) < 0.46 * fs:
        env2, phi0_2 = _extract_demod_envelope(seg_ev, phi_raw, 2, fs, lpf_hz=42.0)
        e2_energy = float(np.sum(env2 ** 2))
        e2_ratio = min(0.85, e2_energy / e1_energy)
        # Gate harmonic envelope gently by fundamental presence so noise doesn't bleed in pauses
        env2 = np.minimum(env2, 1.15 * env1)

    env3 = np.zeros(n, dtype=np.float64)
    phi0_3 = 0.0
    e3_ratio = 0.0
    if 3.0 * float(np.max(f0_raw)) < 0.46 * fs:
        env3, phi0_3 = _extract_demod_envelope(seg_ev, phi_raw, 3, fs, lpf_hz=36.0)
        e3_energy = float(np.sum(env3 ** 2))
        e3_ratio = min(0.45, e3_energy / e1_energy)
        env3 = np.minimum(env3, 0.75 * env1)

    # 3. Physiological syrinx micro-FM vibrato & subtle airflow micro-jitter
    # Keeps pitch strictly on the bird's real contour while removing synthetic oscillator sterility
    t_rel = np.arange(n, dtype=np.float64) / fs
    vib_rate = float(rng.uniform(28.0, 52.0))
    vib_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    hi_factor = min(1.5, max(0.85, f_med / 4000.0))
    vib_depth = 0.0026 * hi_factor  # ~0.26%-0.39% micro-vibrato

    # Band-limited organic syrinx pitch jitter (15-95 Hz)
    raw_jit = rng.standard_normal(n)
    jit_bp = _bandpass(raw_jit, fs, 15.0, 95.0, order=2)
    jit_bp /= float(np.std(jit_bp)) + 1e-12
    jit_depth = 0.0018 * hi_factor

    f0_mod = f0_raw * (1.0 + vib_depth * np.sin(2.0 * np.pi * vib_rate * t_rel + vib_phase) + jit_depth * jit_bp)
    f0_mod = np.clip(f0_mod, 550.0, 0.45 * fs)
    phi_mod = 2.0 * np.pi * np.cumsum(f0_mod) / fs

    # 4. Additive harmonic synthesis with avian vocal-tract formant shaping
    g1 = _vocal_tract_formant_gain(f0_mod, 1)
    y = g1 * env1 * np.cos(phi_mod + phi0_1)

    if e2_ratio > 0.002:
        g2 = _vocal_tract_formant_gain(2.0 * f0_mod, 2)
        y += g2 * env2 * np.cos(2.0 * phi_mod + phi0_2)

    if e3_ratio > 0.001:
        g3 = _vocal_tract_formant_gain(3.0 * f0_mod, 3)
        y += g3 * env3 * np.cos(3.0 * phi_mod + phi0_3)

    # 5. Optional simultaneous second syrinx voice (biphonic)
    biphonic_used = 0.0
    if ev_info.get("biphonic_detected") and ev_info.get("secondary_voice_hz"):
        f_sec = float(ev_info["secondary_voice_hz"])
        if 750.0 <= f_sec <= 0.43 * fs and abs(f_sec - f_med) / max(f_med, 1.0) > 0.14:
            if abs(f_sec - 2.0 * f_med) / max(2.0 * f_med, 1.0) > 0.10:
                phi_sec_raw = 2.0 * np.pi * f_sec * t_rel
                env_sec, phi0_sec = _extract_demod_envelope(seg_ev, phi_sec_raw, 1, fs, lpf_hz=45.0)
                env_sec = np.minimum(env_sec, 0.85 * env1)
                vib_s = 0.003 * np.sin(2.0 * np.pi * float(rng.uniform(32.0, 56.0)) * t_rel + float(rng.uniform(0, 6.28)))
                phi_sec = 2.0 * np.pi * np.cumsum(f_sec * (1.0 + vib_s)) / fs
                y += _vocal_tract_formant_gain(np.full(n, f_sec), 1) * env_sec * np.cos(phi_sec + phi0_sec)
                biphonic_used = 1.0

    # 6. Subtle band-limited syrinx breathiness (3.5-5.0% organic bird-throat texture)
    y_rms = float(np.sqrt(np.mean(y ** 2) + 1e-18))
    if y_rms > 1e-7 and n > 64:
        b_lo = max(650.0, 0.72 * f_med)
        b_hi = min(14500.0, max(1.85 * f_med, f_med + 2200.0))
        breath_noise = _bandpass(rng.standard_normal(n), fs, b_lo, b_hi, order=3)
        # Modulate tightly by the syllable envelope + subtle boost on onset attack
        env_norm = env1 / (float(np.max(env1)) + 1e-12)
        d_env = np.maximum(0.0, np.diff(env_norm, prepend=env_norm[0]))
        d_env = _smooth_envelope(d_env, fs, smooth_ms=4.0)
        d_env /= float(np.max(d_env)) + 1e-12
        mod_env = env_norm * (1.0 + 0.45 * d_env)
        breath = breath_noise * mod_env
        b_rms = float(np.sqrt(np.mean(breath ** 2) + 1e-18))
        # 3.5% at lower bird pitches (~2 kHz), gently up to 5.0% at high pitches (>= 5.5 kHz)
        breath_frac = float(np.clip(0.034 + 0.016 * ((f_med - 2200.0) / 3800.0), 0.032, 0.052))
        y += breath * (breath_frac * y_rms / b_rms)

    y = _taper_edges(y, fs, fade_ms=5.0)
    stats = {
        "f_med_hz": round(f_med, 1),
        "e2_e1_ratio": round(float(e2_ratio), 4),
        "e3_e1_ratio": round(float(e3_ratio), 4),
        "biphonic": biphonic_used,
    }
    return y, stats


def _apply_forest_early_reflections(x: np.ndarray, fs: float) -> np.ndarray:
    """Apply 3 subtle open-air woodland early reflections (9.5, 17.3, 26.8 ms, low-passed)
    so the reconstructed bird sits naturally in open air instead of an anechoic vacuum.
    """
    taps = [
        (0.0095, 4800.0, 0.16),   # ~3.2 m nearby branch/trunk reflection (-15.9 dB)
        (0.0173, 3300.0, 0.105),  # ~5.9 m mid canopy reflection (-19.6 dB)
        (0.0268, 2200.0, 0.065),  # ~9.1 m distant foliage reflection (-23.7 dB)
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


def _synthesize_stationary_winter_air(
    real_4s: np.ndarray,
    fs: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a pure stationary winter-air background floor matching the quietest
    20% of frames of the real recording (via phase-randomized IFFT — zero bird leakage!).
    """
    n_fft = 2048
    hop = 512
    _, _, Z = signal.stft(real_4s, fs=fs, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    frame_energy = np.mean(mag ** 2, axis=0)
    thr = float(np.percentile(frame_energy, 22))
    quiet_frames = mag[:, frame_energy <= thr]
    if quiet_frames.shape[1] < 2:
        quiet_frames = mag
    psd_floor = np.median(quiet_frames, axis=1)
    # Soften high frequencies above 10 kHz so air stays gentle and never hissy
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    psd_floor *= 1.0 / (1.0 + (freqs / 9000.0) ** 2.0)

    # Synthesize N_SEG stationary noise with this exact magnitude spectrum
    n_full = real_4s.size
    freqs_full = np.fft.rfftfreq(n_full, d=1.0 / fs)
    mag_full = np.interp(freqs_full, freqs, psd_floor)
    rand_phase = rng.uniform(0.0, 2.0 * np.pi, size=mag_full.size)
    rand_phase[0] = 0.0
    if n_full % 2 == 0:
        rand_phase[-1] = 0.0
    spec = mag_full * np.exp(1j * rand_phase)
    air = np.fft.irfft(spec, n=n_full)
    air = _highpass(air, fs, cutoff_hz=120.0, order=2)
    return air


def reconstruct_our_4s_bird(
    real_4s: np.ndarray,
    spec: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run multi-pass `wave_audit.core` extraction on the 4.0 s real clip and synthesize
    OUR layered living-bird physics reconstruction.
    """
    rng = np.random.default_rng(spec["seed"])
    fs = float(FS_TARGET)

    # Gentle high-pass analysis copy to strip winter wind/traffic rumble during extraction
    x_ana = _highpass(real_4s, fs, cutoff_hz=550.0, order=4)

    # Multi-pass audit_recording (3 passes with residual whistle peeling!)
    audit = wac.audit_recording(
        x_ana,
        fs=fs,
        domain="bird",
        fmin=spec["fmin_hz"] * 0.7,
        fmax=spec["fmax_hz"],
        chunk_s=SEG_S + 0.5,
        overlap_s=0.5,
        min_dur_s=0.025,
        snr_seed_db=5.2,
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
        and float(e.get("f_median", 0.0) or 0.0) >= 650.0
    ]
    # Sort by pass_idx ascending, then strongest Delta-BIC first (mirrors peeling order)
    events.sort(key=lambda e: (int(e.get("pass_idx", 1)), -float(e.get("delta_bic_tonal", 0.0))))

    y_ours = np.zeros(N_SEG, dtype=np.float64)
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
        if t1 - t0 < 0.015:
            continue
        i0 = int(round(t0 * fs))
        i1 = min(N_SEG, int(round(t1 * fs)))
        if i1 - i0 < 64:
            continue

        # Context window for verify_event(..., return_wave=True, return_all_waves=True)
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
            domain="bird",
            return_wave=True,
            return_all_waves=True,
        )

        pclass = str(ev.get("physics_class", "tonal"))
        passes_seen.add(int(ev.get("pass_idx", 1)))
        seg_ev = x_peel[i0:i1]

        if pclass == "tonal":
            ct = vev.get("contour_t") or ev.get("contour_t") or [t0, t1]
            cf = vev.get("contour_f") or ev.get("contour_f") or [ev.get("f_median", 3500.0)] * 2
            y_syl, st = _synthesize_organic_tonal_syllable(
                seg_ev=seg_ev,
                fs=fs,
                t0=t0,
                t1=t1,
                contour_t=ct,
                contour_f=cf,
                ev_info=vev,
                rng=rng,
            )
            y_ours[i0:i1] += y_syl
            n_tonal += 1
            e2_ratios.append(st["e2_e1_ratio"])
            e3_ratios.append(st["e3_e1_ratio"])
            if st["biphonic"] > 0.5:
                n_biphonic += 1

            # Peel tonal wave from residual so pass 2 / pass 3 overlapping voices stay distinct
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
                    # Add subtle breathiness modulated by pulse envelope
                    env_p = _smooth_envelope(np.abs(signal.hilbert(sp[:L])), fs, smooth_ms=5.0)
                    f_m = float(ev.get("f_median", 3500.0) or 3500.0)
                    br = _bandpass(rng.standard_normal(L), fs, max(650.0, 0.7 * f_m), min(14000.0, 2.0 * f_m), order=2)
                    br *= env_p / (float(np.max(env_p)) + 1e-12)
                    br *= 0.04 * float(np.sqrt(np.mean(sp[:L] ** 2))) / (float(np.sqrt(np.mean(br ** 2))) + 1e-12)
                    y_p = _taper_edges(sp[:L] + br, fs, fade_ms=4.0)
                    y_ours[i0 : i0 + L] += y_p
                    x_peel[i0 : i0 + L] -= sp[:L]
                    n_pulse += 1
                    added = True
            if not added and "s_tonal" in vev and vev["s_tonal"] is not None:
                # Fallback to organic tonal reconstruction if pulse-train wave was empty
                ct = vev.get("contour_t") or ev.get("contour_t") or [t0, t1]
                cf = vev.get("contour_f") or ev.get("contour_f") or [ev.get("f_median", 3500.0)] * 2
                y_syl, st = _synthesize_organic_tonal_syllable(seg_ev, fs, t0, t1, ct, cf, vev, rng)
                y_ours[i0:i1] += y_syl
                n_tonal += 1

        elif pclass == "impulse":
            if "s_impulse" in vev and vev["s_impulse"] is not None:
                si = np.asarray(vev["s_impulse"], dtype=np.float64).ravel()
                L = min(si.size, i1 - i0)
                if L > 16 and float(np.sqrt(np.mean(si[:L] ** 2))) > 1e-6:
                    y_ours[i0 : i0 + L] += _taper_edges(si[:L], fs, fade_ms=3.0)
                    x_peel[i0 : i0 + L] -= si[:L]
                    n_impulse += 1

    # Subtle open-air woodland early reflections
    y_ours = _apply_forest_early_reflections(y_ours, fs)

    # Ultra-soft natural stationary winter-air ambience at -26 dB relative to bird RMS
    bird_rms = float(np.sqrt(np.mean(y_ours ** 2) + 1e-18))
    air = _synthesize_stationary_winter_air(real_4s, fs, rng)
    air_rms = float(np.sqrt(np.mean(air ** 2) + 1e-18))
    if bird_rms > 1e-7 and air_rms > 1e-12:
        air_gain = (10.0 ** (AMBIENCE_REL_DB / 20.0)) * (bird_rms / air_rms)
        y_ours = y_ours + air * air_gain

    y_ours = _taper_edges(y_ours, fs, fade_ms=25.0)

    recon_stats = {
        "n_events_total": len(events),
        "n_passes_used": max(passes_seen) if passes_seen else 0,
        "n_tonal": n_tonal,
        "n_pulse": n_pulse,
        "n_impulse": n_impulse,
        "n_biphonic": n_biphonic,
        "mean_e2_e1_ratio": round(float(np.mean(e2_ratios)), 4) if e2_ratios else 0.0,
        "mean_e3_e1_ratio": round(float(np.mean(e3_ratios)), 4) if e3_ratios else 0.0,
        "ambience_rel_db": AMBIENCE_REL_DB,
    }
    return y_ours, recon_stats


# ---------------------------------------------------------------------------
# 3. A/B Assembly, RMS Matching, Non-Clipping Normalization & Metrics
# ---------------------------------------------------------------------------

def _db(val: float) -> float:
    return 20.0 * math.log10(max(val, 1e-12))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-15:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def compute_ab_metrics(real_4s: np.ndarray, ours_4s: np.ndarray, fs: float) -> Dict[str, Any]:
    """Compute envelope, spectral (PSD + STFT), and waveform correlation between
    the 4.0 s real recording and our 4.0 s physics-reconstructed variant in the bird band.
    """
    r_bp = _bandpass(real_4s, fs, 800.0, 10500.0, order=4)
    o_bp = _bandpass(ours_4s, fs, 800.0, 10500.0, order=4)

    # 1. Envelope correlation (10 ms RMS envelope)
    step = int(round(0.010 * fs))
    nf = r_bp.size // step
    env_r = np.sqrt(np.mean(r_bp[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-18)
    env_o = np.sqrt(np.mean(o_bp[: nf * step].reshape(nf, step) ** 2, axis=1) + 1e-18)
    env_corr = _pearson(env_r, env_o)
    env_log_corr = _pearson(np.log1p(env_r / (np.median(env_r) + 1e-12)), np.log1p(env_o / (np.median(env_o) + 1e-12)))

    # 2. Spectral PSD correlation (Welch log-PSD in 0.8-10.5 kHz)
    f_w, p_r = signal.welch(r_bp, fs=fs, nperseg=2048)
    _, p_o = signal.welch(o_bp, fs=fs, nperseg=2048)
    band = (f_w >= 800.0) & (f_w <= 10500.0)
    spec_psd_corr = _pearson(np.log10(p_r[band] + 1e-15), np.log10(p_o[band] + 1e-15))

    # 3. Time-frequency STFT log-magnitude spectrogram correlation (0.8-10.5 kHz)
    f_s, _, Z_r = signal.stft(r_bp, fs=fs, nperseg=1024, noverlap=768)
    _, _, Z_o = signal.stft(o_bp, fs=fs, nperseg=1024, noverlap=768)
    s_band = (f_s >= 800.0) & (f_s <= 10500.0)
    S_r = np.log10(np.abs(Z_r[s_band, :]) + 1e-6)
    S_o = np.log10(np.abs(Z_o[s_band, :]) + 1e-6)
    stft_corr = _pearson(S_r.ravel(), S_o.ravel())

    # 4. Waveform correlation (zero-lag & max normalized cross-corr within +/- 5 ms)
    wf_zero = _pearson(r_bp, o_bp)
    max_lag = int(round(0.005 * fs))
    r_n = r_bp / (float(np.linalg.norm(r_bp)) + 1e-15)
    o_n = o_bp / (float(np.linalg.norm(o_bp)) + 1e-15)
    # Compute correlation over lags [-max_lag, +max_lag] via FFT
    n_fft_c = 1 << int(math.ceil(math.log2(r_n.size + o_n.size)))
    cc = np.fft.irfft(np.fft.rfft(r_n, n_fft_c) * np.conj(np.fft.rfft(o_n, n_fft_c)), n=n_fft_c)
    lags = np.concatenate((cc[-max_lag:], cc[: max_lag + 1]))
    wf_xcorr_max = float(np.max(np.abs(lags)))

    return {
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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Assemble `[4.0 s real] + [1.0 s silence] + [4.0 s ours]` at 48 kHz with matched RMS
    and peak normalization to -3.0 dBFS.
    """
    # Gentle 120 Hz high-pass on real half to remove DC / sub-audible mic handling rumble
    real_4s = _taper_edges(_highpass(real_4s_raw, float(FS_TARGET), cutoff_hz=120.0, order=2), float(FS_TARGET), fade_ms=25.0)
    ours_4s = ours_4s_raw.copy()

    # Match RMS loudness of ours_4s to real_4s
    rms_r = float(np.sqrt(np.mean(real_4s ** 2) + 1e-18))
    rms_o = float(np.sqrt(np.mean(ours_4s ** 2) + 1e-18))
    if rms_o > 1e-12:
        ours_4s = ours_4s * (rms_r / rms_o)

    # Assemble 9.0 s A/B clip and peak-normalize jointly to -3.0 dBFS (preserves exact RMS match!)
    ab = np.concatenate([real_4s, np.zeros(N_SIL, dtype=np.float64), ours_4s])
    peak = float(np.max(np.abs(ab))) + 1e-12
    scale = PEAK_TARGET_LIN / peak
    ab *= scale
    real_final = ab[:N_SEG]
    sil_final = ab[N_SEG : N_SEG + N_SIL]
    ours_final = ab[N_SEG + N_SIL :]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), ab.astype(np.float32), FS_TARGET, subtype="PCM_16")

    # Verify written WAV by reading back
    rd, fs_rd = sf.read(str(out_path), dtype="float64")
    assert fs_rd == FS_TARGET, f"Unexpected fs {fs_rd}"
    assert rd.size == N_TOTAL, f"Unexpected length {rd.size} != {N_TOTAL}"

    rms_real_db = _db(float(np.sqrt(np.mean(real_final ** 2) + 1e-18)))
    rms_ours_db = _db(float(np.sqrt(np.mean(ours_final ** 2) + 1e-18)))
    peak_ab_db = _db(float(np.max(np.abs(rd))))
    sil_peak = float(np.max(np.abs(sil_final)))

    audio_checks = {
        "fs_hz": int(fs_rd),
        "duration_s": round(rd.size / float(fs_rd), 4),
        "n_samples": int(rd.size),
        "structure": "[0.0-4.0s REAL] -> [4.0-5.0s SILENCE] -> [5.0-9.0s OURS]",
        "peak_dbfs": round(peak_ab_db, 3),
        "non_clipping": bool(peak_ab_db <= -2.90),
        "rms_real_dbfs": round(rms_real_db, 3),
        "rms_ours_dbfs": round(rms_ours_db, 3),
        "rms_delta_db": round(abs(rms_real_db - rms_ours_db), 4),
        "silence_max_abs": sil_peak,
    }
    sim_metrics = compute_ab_metrics(real_final, ours_final, float(FS_TARGET))
    return audio_checks, sim_metrics


# ---------------------------------------------------------------------------
# 4. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("GERMAN WINTER BIRDS — A/B REAL vs OURS LAYERED PHYSICS SYNTHESIS (48 kHz)")
    print("=" * 78, flush=True)

    manifest: Dict[str, Any] = {
        "title": "German Winter Birds A/B Real-vs-Ours Layered Physics Reconstruction",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fs_hz": FS_TARGET,
        "segment_real_s": SEG_S,
        "segment_silence_s": SIL_S,
        "segment_ours_s": SEG_S,
        "total_duration_s": TOTAL_S,
        "peak_target_dbfs": PEAK_TARGET_DBFS,
        "synthesis_features": [
            "3-pass wave_audit.core.audit_recording(domain='bird', peel_whistles=True, n_passes=3)",
            "wave_audit.core.verify_event(domain='bird', return_wave=True, return_all_waves=True)",
            "true extracted f0(t) PCHIP contour + organic physiological micro-FM vibrato/jitter",
            "per-syllable complex-demodulated Hilbert amplitude envelopes (no flat boxcars)",
            "measured 2nd & 3rd harmonic ratios (E2/E1, E3/E1) + vocal-tract formant roll-off",
            "simultaneous biphonic second syrinx voice + periodic pulse-train & impulse layers",
            "3.5-5.0% envelope-modulated band-limited syrinx breathiness (onset-enhanced)",
            "open-air woodland early reflections (9.5, 17.3, 26.8 ms, low-passed)",
            "phase-randomized stationary winter-air ambience at -26 dB (zero bird leakage)",
        ],
        "files": [],
    }

    for spec in SPECIES_SPECS:
        t0 = time.time()
        print(f"\n--- {spec['german']} ({spec['scientific']} / {spec['english']}) ---", flush=True)
        real_4s, real_meta = fetch_best_real_4s_clip(spec)
        ours_4s, recon_stats = reconstruct_our_4s_bird(real_4s, spec)

        out_wav_path = OUT_DIR / spec["out_wav"]
        audio_checks, sim_metrics = assemble_and_save_ab(real_4s, ours_4s, out_wav_path)
        dt = round(time.time() - t0, 2)

        entry = {
            "filename": spec["out_wav"],
            "path": str(out_wav_path),
            "ebird_code": spec["ebird_code"],
            "german": spec["german"],
            "english": spec["english"],
            "scientific": spec["scientific"],
            "real_source": real_meta,
            "reconstruction": recon_stats,
            "audio_verification": audio_checks,
            "similarity_metrics": sim_metrics,
            "runtime_s": dt,
        }
        manifest["files"].append(entry)

        print(
            f"  [SAVED] {out_wav_path.name} | {audio_checks['duration_s']:.1f}s | "
            f"peak={audio_checks['peak_dbfs']:.2f} dBFS | "
            f"RMS real={audio_checks['rms_real_dbfs']:.2f} vs ours={audio_checks['rms_ours_dbfs']:.2f} dBFS "
            f"(d={audio_checks['rms_delta_db']:.3f} dB)",
            flush=True,
        )
        print(
            f"  [EVENTS] total={recon_stats['n_events_total']} (passes={recon_stats['n_passes_used']}, "
            f"tonal={recon_stats['n_tonal']}, pulse={recon_stats['n_pulse']}, imp={recon_stats['n_impulse']}, "
            f"biph={recon_stats['n_biphonic']}) | E2/E1={recon_stats['mean_e2_e1_ratio']:.3f}, "
            f"E3/E1={recon_stats['mean_e3_e1_ratio']:.3f}",
            flush=True,
        )
        print(
            f"  [SIMILARITY] env_r={sim_metrics['envelope_corr']:.3f} (log={sim_metrics['envelope_log_corr']:.3f}) | "
            f"spec_psd_r={sim_metrics['spectral_psd_corr']:.3f} | stft_r={sim_metrics['spectrogram_stft_corr']:.3f} | "
            f"wf_xcorr5ms={sim_metrics['waveform_xcorr_max_5ms']:.3f} | {dt:.1f}s",
            flush=True,
        )

    manifest["total_runtime_s"] = round(time.time() - t_start, 2)
    manifest_path = OUT_DIR / "ab_compare_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Manifest saved -> {manifest_path} (total {manifest['total_runtime_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
