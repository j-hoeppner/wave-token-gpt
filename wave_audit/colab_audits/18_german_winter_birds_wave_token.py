#!/usr/bin/env python3
"""German Winter Birds (WAVE-Token v2) Call-Meaning Decoder & Clean Physics Synth.

Standalone bioacoustic pipeline for 5 iconic German winter resident bird species:
  1. Parus major        (Kohlmeise / Great Tit)     — contact/food vs. mobbing "D" vs. sky-alarm "seet" + "ABC-D"
  2. Cyanistes caeruleus (Blaumeise / Blue Tit)     — contact "tsee-tsit" vs. silvery trill vs. scold alarm
  3. Erithacus rubecula (Rotkehlchen / Euro. Robin) — "tic" ground alarm vs. "tseee" hawk alarm vs. winter song
  4. Turdus merula      (Amsel / Eurasian Blackbird)— "tix" cat/ground alarm vs. "sriee" aerial alarm vs. song
  5. Passer domesticus  (Haussperling / House Sparrow)— feeder food-recruitment chirp vs. alarm vs. chatter song

Pipeline:
  1. Fetch real open-licensed labeled recordings via Hugging Face `DBD-research-group/BirdSet`
     (`XCM_metadata.parquet`, prioritizing Germany/DACH + Central Europe) and stream audio
     in RAM directly from Xeno-canto (`https://xeno-canto.org/{id}/download`) — no giant tarballs.
  2. Extract background-free `WAVE-Token v2` sheet-music vectors using `wave_audit.core.audit_recording`
     (`domain="bird"`) + `wave_audit.wave_token_v2.encode_v2_token` (erasing German winter wind & traffic).
  3. Train & cross-validate lightweight classifiers (recording-grouped & recordist-grouped CV) for:
       (a) Species (5 German winter birds)
       (b) Call Meaning (`contact_food` vs `alarm_danger` vs `song`)
       (c) Gate 1 Recording-Location / Recordist Invariance vs. fair resampled call-cropped Raw PCEN.
  4. Synthesize clean, playable 48 kHz `.wav` physics templates via `decode_v2_to_wave` /
     `render_polyphonic_sequence`, save `german_winter_birds_receipt.json` + portable JSON decoder
     weights, and provide `--demo`, `--decode <wav>`, and `--listen` CLI modes with a built-in
     German winter wildlife-care ethics note.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import os
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Keep Hugging Face / cache strictly on D:
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

os.environ.setdefault("HF_HOME", r"D:\Solarboot-Projekte\.hf_cache")

import wave_audit.core as wac
from wave_audit.wave_token_v2 import (
    WaveTokenV2,
    assign_polyphonic_voice_slots,
    decode_v2_to_wave,
    encode_v2_token,
    extract_fair_raw_pcen_embedding,
    extract_harmonic_bin,
    render_polyphonic_sequence,
)

# ---------------------------------------------------------------------------
# Paths, Constants & German Winter Bird Ethology
# ---------------------------------------------------------------------------

OUT_DIR = Path(
    r"D:\Solarboot-Projekte\projects\ambracia-dolphin-acoustics"
    r"\hydro-analyse\ergebnisse\explorativ\wave_v8_results\birds_winter_de"
)
BIRDSET_XCM_PARQUET_URL = (
    "https://huggingface.co/datasets/DBD-research-group/BirdSet/resolve/data/XCM/XCM_metadata.parquet"
)

WILDLIFE_CARE_NOTE = (
    "WILDLIFE-CARE & WINTER ETHICS NOTE (Naturschutz-Hinweis):\n"
    "  * Winter birds in Germany operate on razor-thin overnight fat reserves.\n"
    "  * PLAYBACK: If you play synthesized calls near a feeder, use ONLY gentle, low-volume\n"
    "    contact/food calls (e.g. kohlmeise_contact_food.wav, haussperling_feeder_recruitment.wav)\n"
    "    for a few seconds at most — never loop continuously.\n"
    "  * DO NOT SPAM ALARM CALLS: Decode incoming alarm calls (mobbing 'D', ground 'tic'/'tix',\n"
    "    aerial 'seet'/'tseee'/'sriee') passively with --listen / --decode to spot cats or hawks,\n"
    "    rather than broadcasting danger alarms that force birds to flee feeders and burn calories."
)

SPECIES_META: Dict[str, Dict[str, str]] = {
    "gretit1": {
        "scientific": "Parus major",
        "german": "Kohlmeise",
        "english": "Great Tit",
        "meaning_notes": (
            "Contact/food: 'tink-tink' / 'zi-zi-bae'; "
            "Mobbing alarm: harsh 'D' churr + compositional 'ABC-D' (Suzuki et al. 2016); "
            "Aerial predator alarm: high ~7.5 kHz pure 'seet'."
        ),
    },
    "blutit": {
        "scientific": "Cyanistes caeruleus",
        "german": "Blaumeise",
        "english": "Blue Tit",
        "meaning_notes": (
            "Contact/food: high 'tsee-tsee-tsit'; "
            "Alarm: rapid scolding 'churr-tsee' or high aerial whistle; "
            "Song: 2-3 high pure intro notes + silvery descending trill."
        ),
    },
    "eurrob1": {
        "scientific": "Erithacus rubecula",
        "german": "Rotkehlchen",
        "english": "European Robin",
        "meaning_notes": (
            "Ground alarm: sharp percussive 'tic-tic-tic'; "
            "Hawk/aerial alarm: thin high ~7.8 kHz 'tseee'; "
            "Winter song: both sexes sing melancholic cascading territorial phrases all winter."
        ),
    },
    "eurbla": {
        "scientific": "Turdus merula",
        "german": "Amsel",
        "english": "Eurasian Blackbird",
        "meaning_notes": (
            "Cat/ground alarm: explosive 'tix-tix-tix' / 'chink-chink' rattle; "
            "Aerial alarm: thin high 'sriee' (~7 kHz); "
            "Song: rich mellow 1.8-4.2 kHz fluty whistles."
        ),
    },
    "houspa": {
        "scientific": "Passer domesticus",
        "german": "Haussperling",
        "english": "House Sparrow",
        "meaning_notes": (
            "Feeder food-recruitment: rhythmic harmonic 'chirrup / cheep' (Elgar 1986); "
            "Alarm: harsh rapid 'churr-r-r' / 'quer-quer'; "
            "Song: social colony chatter bouts."
        ),
    },
}

SPECIES_ORDER = ["gretit1", "blutit", "eurrob1", "eurbla", "houspa"]
MEANING_ORDER = ["contact_food", "alarm_danger", "song"]

MEANING_DISPLAY: Dict[str, str] = {
    "contact_food": "Contact / Food (Kontakt- & Futterruf)",
    "alarm_danger": "Alarm / Danger (Warn- & Hassruf)",
    "song": "Song / Territory (Gesang / Revierruf)",
}


# ---------------------------------------------------------------------------
# 1. BirdSet Metadata Loader & Balanced German/European Clip Selector
# ---------------------------------------------------------------------------

def map_call_meaning(call_type_raw: Any) -> Optional[str]:
    """Map BirdSet/Xeno-canto free-text `call_type` to 3 clean biological meanings."""
    if call_type_raw is None or (isinstance(call_type_raw, float) and math.isnan(call_type_raw)):
        return None
    s = str(call_type_raw).strip().lower()
    if not s or s == "uncertain":
        return None
    if "alarm" in s or "mobbing" in s or "scold" in s or "distress" in s:
        return "alarm_danger"
    has_song = ("song" in s)
    has_call = ("call" in s) or ("flock" in s) or ("begging" in s) or ("flight" in s)
    if has_song and not has_call:
        return "song"
    if has_call and not has_song:
        return "contact_food"
    return None


def extract_xc_id(filepath: str) -> Optional[int]:
    m = re.search(r"XC(\d+)", str(filepath))
    return int(m.group(1)) if m else None


def assign_geo_zone(lat: Any, lon: Any) -> str:
    """Coarse European recording-location zone for Gate 1 location-invariance check."""
    try:
        la = float(lat)
        lo = float(lon)
        if not (math.isfinite(la) and math.isfinite(lo)):
            return "unknown"
    except Exception:
        return "unknown"
    if 46.0 <= la <= 55.5 and 5.5 <= lo <= 15.5:
        return "DE_North" if la >= 50.8 else "DE_South"
    if lo < 5.5:
        return "West_EU"
    if lo > 15.5:
        return "East_EU"
    return "North_EU" if la > 55.5 else "South_EU"


def load_birdset_metadata(cache_path: Path) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 1_000_000:
        return pd.read_parquet(cache_path)
    print(f"[fetch] Downloading BirdSet XCM metadata parquet (~16.7 MB) -> {cache_path}", flush=True)
    r = requests.get(BIRDSET_XCM_PARQUET_URL, timeout=60)
    r.raise_for_status()
    cache_path.write_bytes(r.content)
    return pd.read_parquet(io.BytesIO(r.content))


def select_balanced_recordings(
    df: pd.DataFrame,
    clips_per_cell: int = 16,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select balanced real recordings across 5 species x 3 call meanings,
    prioritizing Germany/DACH, open CC licenses, quality A/B, and compact duration.
    """
    sub = df[df["ebird_code"].isin(SPECIES_ORDER)].copy()
    sub["meaning"] = sub["call_type"].map(map_call_meaning)
    sub = sub[sub["meaning"].isin(MEANING_ORDER)].copy()
    sub["xc_id"] = sub["filepath"].map(extract_xc_id)
    sub = sub[sub["xc_id"].notna()].copy()
    sub["xc_id"] = sub["xc_id"].astype(int)
    sub["length_num"] = pd.to_numeric(sub["length"], errors="coerce").fillna(30.0)
    sub = sub[(sub["length_num"] >= 1.5) & (sub["length_num"] <= 90.0)].copy()

    def _lic_rank(lic: Any) -> int:
        s = str(lic or "").lower()
        if "publicdomain/zero" in s or "cc0" in s:
            return 0
        if "by-sa" in s and "nc" not in s:
            return 1
        if "/by/" in s and "nc" not in s:
            return 1
        if "by-nc-sa" in s:
            return 2
        return 3

    def _geo_rank(row: pd.Series) -> int:
        la, lo = row.get("lat"), row.get("long")
        try:
            la_f, lo_f = float(la), float(lo)
            if 46.5 <= la_f <= 55.2 and 5.8 <= lo_f <= 15.2:
                return 0  # Germany / DACH core
            if 42.0 <= la_f <= 60.0 and -5.0 <= lo_f <= 22.0:
                return 1  # Central / Western Europe
        except Exception:
            pass
        return 2

    def _qual_rank(q: Any) -> int:
        return {"A": 0, "B": 1, "C": 2}.get(str(q or "").upper(), 3)

    sub["lic_rank"] = sub["license"].map(_lic_rank)
    sub["geo_rank"] = sub.apply(_geo_rank, axis=1)
    sub["qual_rank"] = sub["quality"].map(_qual_rank)
    sub["dur_pen"] = (sub["length_num"] > 35.0).astype(int)
    sub["geo_zone"] = [assign_geo_zone(la, lo) for la, lo in zip(sub["lat"], sub["long"])]

    rng = np.random.default_rng(seed)
    sub["tie_break"] = rng.random(len(sub))

    selected: List[Dict[str, Any]] = []
    used_xc: set[int] = set()

    for sp in SPECIES_ORDER:
        for meaning in MEANING_ORDER:
            pool = sub[(sub["ebird_code"] == sp) & (sub["meaning"] == meaning)].copy()
            # Sort by Germany/DACH first, quality A/B, compact length, open license, tie_break
            pool = pool.sort_values(
                by=["geo_rank", "qual_rank", "dur_pen", "lic_rank", "tie_break"],
                ascending=True,
            )
            # Pick up to clips_per_cell * 1.4 candidates (extra buffer in case any download fails)
            n_want = int(math.ceil(clips_per_cell * 1.35))
            picked = 0
            for _, row in pool.iterrows():
                xc_id = int(row["xc_id"])
                if xc_id in used_xc:
                    continue
                used_xc.add(xc_id)
                det_ev = row.get("detected_events")
                peaks = row.get("peaks")
                ev_list: List[Tuple[float, float]] = []
                if det_ev is not None and hasattr(det_ev, "__len__"):
                    for pair in det_ev:
                        try:
                            if len(pair) >= 2:
                                ev_list.append((float(pair[0]), float(pair[1])))
                        except Exception:
                            pass
                peak_list: List[float] = []
                if peaks is not None and hasattr(peaks, "__len__"):
                    try:
                        peak_list = [float(p) for p in peaks[:16] if math.isfinite(float(p))]
                    except Exception:
                        pass

                selected.append({
                    "xc_id": xc_id,
                    "species": sp,
                    "scientific": SPECIES_META[sp]["scientific"],
                    "german": SPECIES_META[sp]["german"],
                    "meaning": meaning,
                    "call_type_raw": str(row.get("call_type", "")),
                    "recordist": str(row.get("recordist", "unknown")).strip() or "unknown",
                    "lat": float(row["lat"]) if pd.notna(row["lat"]) else None,
                    "long": float(row["long"]) if pd.notna(row["long"]) else None,
                    "geo_zone": str(row["geo_zone"]),
                    "is_de_dach": bool(row["geo_rank"] == 0),
                    "quality": str(row.get("quality", "")),
                    "license": str(row.get("license", "")),
                    "length_s": float(row["length_num"]),
                    "detected_events": ev_list[:20],
                    "peaks": peak_list,
                })
                picked += 1
                if picked >= n_want:
                    break
    return selected


# ---------------------------------------------------------------------------
# 2. Streaming RAM Audio Fetcher & Active-Window Slicer
# ---------------------------------------------------------------------------

def _pick_active_window(
    n_samples: int,
    fs: float,
    detected_events: Sequence[Tuple[float, float]],
    peaks: Sequence[float],
    win_s: float = 6.0,
) -> Tuple[int, int, float]:
    """Choose a compact `win_s` active bird-call slice centered on BirdSet's detected events."""
    dur = n_samples / max(fs, 1.0)
    if dur <= win_s + 0.25:
        return 0, n_samples, 0.0
    center = None
    if detected_events:
        # Pick the first reasonable event near the start/middle
        valid = [(a, b) for a, b in detected_events if 0.0 <= a < dur - 0.1]
        if valid:
            a0, b0 = valid[0]
            center = 0.5 * (a0 + min(b0, a0 + 2.0))
    if center is None and peaks:
        valid_p = [p for p in peaks if 0.0 <= p < dur - 0.1]
        if valid_p:
            center = valid_p[0]
    if center is None:
        center = min(dur * 0.5, 3.0)
    t0 = max(0.0, min(dur - win_s, center - 0.35 * win_s))
    i0 = int(round(t0 * fs))
    i1 = min(n_samples, i0 + int(round(win_s * fs)))
    return i0, i1, t0


def stream_xc_clip_in_ram(
    rec: Dict[str, Any],
    win_s: float = 6.0,
    max_download_bytes: int = 5_500_000,
    timeout_s: int = 18,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """Stream a single Xeno-canto recording in RAM, decode via soundfile, and return
    a compact mono float64 active window `(seg_1d, fs, t_offset_s)` without writing raw audio to disk.
    """
    xc_id = rec["xc_id"]
    url = f"https://xeno-canto.org/{xc_id}/download"
    headers = {"User-Agent": "WAVE-AUDIT-GermanWinterBirds/1.0 (bioacoustics research)"}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=timeout_s) as resp:
            if resp.status_code != 200:
                return None
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_download_bytes * 2:
                return None
            buf = io.BytesIO()
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                buf.write(chunk)
                total += len(chunk)
                if total >= max_download_bytes:
                    break
            raw_bytes = buf.getvalue()
        if len(raw_bytes) < 4096:
            return None
        data, fs = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=True)
        if data.shape[0] < int(0.5 * fs) or fs < 16000:
            return None
        mono = data[:, 0] if data.shape[1] == 1 else np.mean(data, axis=1)
        i0, i1, t_off = _pick_active_window(
            mono.size, float(fs), rec.get("detected_events", []), rec.get("peaks", []), win_s=win_s
        )
        seg = mono[i0:i1].astype(np.float64, copy=True)
        seg = seg - float(np.mean(seg))
        peak = float(np.max(np.abs(seg)))
        if peak < 1e-6:
            return None
        return seg, float(fs), float(t_off)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. WAVE-Token v2 + Fair PCEN Feature Extraction (Erasing Winter Wind/Traffic)
# ---------------------------------------------------------------------------

def extract_clip_wave_tokens(
    seg: np.ndarray,
    fs: float,
    compute_pcen: bool = True,
) -> Optional[Dict[str, Any]]:
    """Run `wave_audit.core.audit_recording(..., domain='bird')` + `encode_v2_token`
    on a single audio segment and extract both event-level and clip-level features.
    """
    dur_s = seg.size / max(fs, 1.0)
    fmax_eff = min(12500.0, 0.45 * fs)
    audit = wac.audit_recording(
        seg,
        fs=fs,
        domain="bird",
        fmin=650.0,
        fmax=fmax_eff,
        chunk_s=max(dur_s + 0.5, 5.0),
        overlap_s=0.5,
        min_dur_s=0.035,
        snr_seed_db=6.0,
        run_surrogates=False,
        peel_whistles=False,
        n_passes=1,
        return_residual=False,
    )

    # Keep verified physical events (tonal, periodic_pulse, impulse) with real energy
    raw_events = [
        e for e in audit.get("events", [])
        if e.get("verdict") in ("tonal", "impulse")
        and e.get("physics_class") in ("tonal", "periodic_pulse", "impulse")
        and float(e.get("f_median", 0.0) or 0.0) >= 600.0
    ]
    if not raw_events:
        return None

    raw_events.sort(key=lambda e: float(e.get("t0", 0.0)))
    # Cap to top-24 strongest events per 4.5s clip so dense trills don't overwhelm one clip
    if len(raw_events) > 24:
        raw_events = sorted(
            raw_events,
            key=lambda e: float(e.get("delta_bic_tonal", 0.0) or 0.0),
            reverse=True,
        )[:24]
        raw_events.sort(key=lambda e: float(e.get("t0", 0.0)))

    poly_events = assign_polyphonic_voice_slots(raw_events)

    event_records: List[Dict[str, Any]] = []
    v2_vecs: List[np.ndarray] = []
    pcen_vecs: List[np.ndarray] = []
    harm_e2s: List[float] = []
    harm_e3s: List[float] = []
    brights: List[float] = []
    f_meds: List[float] = []
    durs: List[float] = []
    bws_st: List[float] = []
    dts: List[float] = []
    pcls_list: List[str] = []
    token_strings: List[str] = []

    prev_t1: Optional[float] = None
    prev_f: Optional[float] = None

    for idx, ev in enumerate(poly_events):
        t0 = float(ev.get("t0", 0.0))
        t1 = float(ev.get("t1", t0 + float(ev.get("dur_s", 0.08))))
        dt_s = (t0 - prev_t1) if prev_t1 is not None else None
        prev_t1 = max(prev_t1 or 0.0, t1)

        i0 = max(0, int(round(t0 * fs)))
        i1 = min(seg.size, max(i0 + 32, int(round(t1 * fs))))
        ev_wave = seg[i0:i1]

        hbin, h_stats = extract_harmonic_bin(
            ev=ev,
            wave=ev_wave,
            fs=fs,
            f0_hz=float(ev.get("f_median", 3500.0)),
            contour_t=ev.get("contour_t"),
            contour_f=ev.get("contour_f"),
        )
        tok = encode_v2_token(
            ev,
            dt_s=dt_s,
            wave=ev_wave,
            fs=fs,
            harm_bin=hbin,
            voice_slot=int(ev.get("voice_slot", 0)),
            overlap_ms_bin=str(ev.get("overlap_ms_bin", "OM0")),
        )
        v13 = np.asarray(tok.feature_vec, dtype=np.float64)
        v2_vecs.append(v13)
        token_strings.append(tok.to_string())

        f_med = max(float(ev.get("f_median", 3500.0)), 100.0)
        f_lo = max(float(ev.get("f_min", f_med)), 100.0)
        f_hi = max(float(ev.get("f_max", f_med)), f_lo)
        bw_st = 12.0 * math.log2(max(f_hi, f_lo) / max(f_lo, 100.0))
        dur_ev = max(float(ev.get("dur_s", t1 - t0)), 0.005)
        df_prev_st = 12.0 * math.log2(f_med / prev_f) if prev_f is not None else 0.0
        prev_f = f_med

        harm_e2s.append(float(h_stats.get("e2_e1", 0.0)))
        harm_e3s.append(float(h_stats.get("e3_e1", 0.0)))
        brights.append(float(h_stats.get("spectral_brightness", 0.0)))
        f_meds.append(f_med)
        durs.append(dur_ev)
        bws_st.append(bw_st)
        if dt_s is not None and dt_s >= 0.0:
            dts.append(dt_s)
        pcls_list.append(str(ev.get("physics_class", "tonal")))

        pcen_v: Optional[np.ndarray] = None
        if compute_pcen:
            pcen_v = extract_fair_raw_pcen_embedding(
                seg,
                fs_in=fs,
                t0=t0,
                t1=t1,
                x_start_s=0.0,
                target_fs=32000.0,
                n_mels=32,
                fmin_hz=600.0,
                fmax_hz=12000.0,
            )
            pcen_vecs.append(pcen_v)

        event_records.append({
            "t0": round(t0, 4),
            "t1": round(t1, 4),
            "f_median_hz": round(f_med, 1),
            "dur_s": round(dur_ev, 4),
            "bw_semitones": round(bw_st, 2),
            "physics_class": str(ev.get("physics_class", "tonal")),
            "token_v2": tok.to_string(),
            "token_v2_poly": tok.to_poly_string(),
            "v2_vec13": v13,
            "v2_ext": np.concatenate([
                v13,
                np.array([
                    math.log2(f_med / 1000.0),
                    math.log2(dur_ev / 0.1),
                    min(bw_st, 36.0) / 12.0,
                    float(np.clip(df_prev_st, -24.0, 24.0)) / 12.0,
                    min(float(h_stats.get("e2_e1", 0.0)), 2.0),
                    min(float(h_stats.get("e3_e1", 0.0)), 2.0),
                    float(h_stats.get("spectral_brightness", 0.0)),
                ], dtype=np.float64),
            ]),
            "pcen_vec64": pcen_v,
        })

    V13 = np.stack(v2_vecs, axis=0)  # (N_ev, 13)
    f_arr = np.asarray(f_meds, dtype=np.float64)
    d_arr = np.asarray(durs, dtype=np.float64)
    bw_arr = np.asarray(bws_st, dtype=np.float64)
    dt_arr = np.asarray(dts, dtype=np.float64) if dts else np.array([0.5], dtype=np.float64)

    # Clip-level background-free WAVE-Token v2 sheet-music summary vector (42-D)
    n_ev = len(event_records)
    call_rate = n_ev / max(dur_s, 0.5)
    frac_ton = float(np.mean([p == "tonal" for p in pcls_list]))
    frac_pul = float(np.mean([p == "periodic_pulse" for p in pcls_list]))
    frac_imp = float(np.mean([p == "impulse" for p in pcls_list]))
    unique_tok_ratio = len(set(token_strings)) / max(n_ev, 1)
    # Pitch transitions (captures Robin cascading song vs Great Tit 2-note vs Sparrow flat chirp!)
    log_f = np.log2(np.maximum(f_arr, 100.0))
    df_steps = np.abs(np.diff(log_f)) * 12.0 if log_f.size >= 2 else np.array([0.0])
    # High-pitched aerial alarm cue fraction (>= 6.2 kHz pure tonal)
    frac_aerial_seet = float(np.mean((f_arr >= 6200.0) & (np.array([p == "tonal" for p in pcls_list]))))
    # Low-mid fluty blackbird band (1.6 - 4.0 kHz tonal)
    frac_fluty = float(np.mean((f_arr >= 1600.0) & (f_arr <= 4000.0) & (np.array([p == "tonal" for p in pcls_list]))))

    clip_v2_vec = np.concatenate([
        np.mean(V13, axis=0),                                  # 13
        np.std(V13, axis=0),                                   # 13
        np.array([
            math.log2(float(np.median(f_arr)) / 1000.0),       # 1
            math.log2(float(np.percentile(f_arr, 10)) / 1000.0),
            math.log2(float(np.percentile(f_arr, 90)) / 1000.0),
            float(np.std(log_f)) * 12.0,                       # pitch spread in semitones
            float(np.median(df_steps)),                        # median pitch jump (st)
            float(np.percentile(df_steps, 90)),                # max/p90 pitch jump (st)
            math.log2(float(np.median(d_arr)) / 0.1),          # median dur
            float(np.std(np.log2(np.maximum(d_arr, 0.005)))),  # dur variability
            float(np.median(bw_arr)) / 12.0,                   # median contour bandwidth (oct)
            math.log1p(call_rate),                             # events/s
            math.log1p(float(np.median(dt_arr)) / 0.05),       # median inter-call gap
            float(np.std(np.log1p(dt_arr / 0.05))),            # rhythm regularity
            frac_ton,
            frac_pul,
            frac_imp,
            unique_tok_ratio,                                  # motif diversity (song > alarm!)
            float(np.mean(harm_e2s)),
            float(np.mean(harm_e3s)),
            float(np.mean(brights)),
            frac_aerial_seet,
            frac_fluty,
        ], dtype=np.float64),                                  # 21 -> total 47-D
    ])

    clip_pcen_vec = np.mean(np.stack(pcen_vecs, axis=0), axis=0) if pcen_vecs else None

    return {
        "n_events": n_ev,
        "duration_s": round(dur_s, 3),
        "energy_explained_frac": audit["residual_stats"]["energy_explained_frac"],
        "n_clicks_peeled": audit["summary"]["n_clicks_peeled"],
        "events": event_records,
        "clip_v2_vec": clip_v2_vec,
        "clip_v2_13_mean": np.mean(V13, axis=0),
        "clip_pcen_vec": clip_pcen_vec,
        "sample_tokens": token_strings[:8],
        "f_median_hz": round(float(np.median(f_arr)), 1),
        "dur_median_s": round(float(np.median(d_arr)), 4),
    }


# ---------------------------------------------------------------------------
# 4. Cross-Validation, Gate 1 Invariance Probe & Portable Model Serialization
# ---------------------------------------------------------------------------

def evaluate_grouped_probes(
    X: np.ndarray,
    y: Sequence[Any],
    groups: Optional[Sequence[Any]] = None,
    n_splits: int = 5,
    seed: int = 42,
    mlp_max_iter: int = 300,
) -> Dict[str, Any]:
    """Run StratifiedGroupKFold (when groups supplied) or StratifiedKFold Linear + MLP probes."""
    X_arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_raw = np.asarray(list(y))
    classes, y_idx = np.unique(y_raw, return_inverse=True)
    n_classes = int(classes.size)
    n_samples = int(X_arr.shape[0])
    if n_classes < 2 or n_samples < 6:
        return {
            "n_samples": n_samples,
            "n_classes": n_classes,
            "classes": [str(c) for c in classes],
            "chance_acc": round(1.0 / max(n_classes, 1), 4),
            "linear_acc": None,
            "linear_macro_f1": None,
            "mlp_acc": None,
            "mlp_macro_f1": None,
            "silhouette": None,
        }

    counts = np.bincount(y_idx)
    chance_acc = float(np.max(counts) / max(n_samples, 1))
    min_count = int(np.min(counts))

    if groups is not None:
        g_arr = np.asarray(list(groups))
        # Ensure enough unique groups per class
        min_groups_per_class = min(
            len(set(g_arr[y_idx == c])) for c in range(n_classes)
        )
        k_eff = max(2, min(int(n_splits), min_count, min_groups_per_class))
        splitter = StratifiedGroupKFold(n_splits=k_eff, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_arr, y_idx, g_arr))
    else:
        k_eff = max(2, min(int(n_splits), min_count))
        splitter = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_arr, y_idx))

    lin_preds = np.zeros(n_samples, dtype=np.int64)
    mlp_preds = np.zeros(n_samples, dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_idx, te_idx in splits:
            if len(np.unique(y_idx[tr_idx])) < 2:
                continue
            lin = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=800, C=1.0, class_weight="balanced", random_state=seed),
            )
            lin.fit(X_arr[tr_idx], y_idx[tr_idx])
            lin_preds[te_idx] = lin.predict(X_arr[te_idx])

            mlp = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=2e-2,
                    max_iter=mlp_max_iter,
                    random_state=seed,
                ),
            )
            mlp.fit(X_arr[tr_idx], y_idx[tr_idx])
            mlp_preds[te_idx] = mlp.predict(X_arr[te_idx])

    sil: Optional[float] = None
    try:
        Xs = StandardScaler().fit_transform(X_arr)
        if np.std(Xs) > 1e-8 and n_samples > n_classes:
            sil = round(float(silhouette_score(Xs, y_idx, metric="cosine")), 4)
    except Exception:
        sil = None

    cm = confusion_matrix(y_idx, lin_preds, labels=list(range(n_classes))).tolist()
    return {
        "n_samples": n_samples,
        "n_classes": n_classes,
        "n_splits": k_eff,
        "classes": [str(c) for c in classes],
        "chance_acc": round(chance_acc, 4),
        "linear_acc": round(float(accuracy_score(y_idx, lin_preds)), 4),
        "linear_macro_f1": round(float(f1_score(y_idx, lin_preds, average="macro")), 4),
        "mlp_acc": round(float(accuracy_score(y_idx, mlp_preds)), 4),
        "mlp_macro_f1": round(float(f1_score(y_idx, mlp_preds, average="macro")), 4),
        "silhouette": sil,
        "linear_confusion_matrix": cm,
    }


def fit_portable_logreg(X: np.ndarray, y: Sequence[str], seed: int = 42) -> Dict[str, Any]:
    """Fit StandardScaler + LogisticRegression and export JSON-serializable weights."""
    X_arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler().fit(X_arr)
    Xs = scaler.transform(X_arr)
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)
    clf.fit(Xs, list(y))
    return {
        "classes": [str(c) for c in clf.classes_],
        "mean": [round(float(v), 6) for v in scaler.mean_],
        "scale": [round(float(v if v > 1e-9 else 1.0), 6) for v in scaler.scale_],
        "coef": [[round(float(w), 6) for w in row] for row in clf.coef_],
        "intercept": [round(float(b), 6) for b in clf.intercept_],
    }


def predict_portable_logreg(model: Dict[str, Any], x_vec: np.ndarray) -> Tuple[str, Dict[str, float]]:
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    intercept = np.asarray(model["intercept"], dtype=np.float64)
    xs = (np.nan_to_num(np.asarray(x_vec, dtype=np.float64)) - mean) / np.maximum(scale, 1e-9)
    logits = coef @ xs + intercept
    if logits.ndim == 0 or logits.size == 1:
        p1 = 1.0 / (1.0 + math.exp(-float(logits[0])))
        probs = np.array([1.0 - p1, p1], dtype=np.float64)
    else:
        logits = logits - float(np.max(logits))
        ex = np.exp(logits)
        probs = ex / float(np.sum(ex))
    classes = model["classes"]
    best_i = int(np.argmax(probs))
    return classes[best_i], {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}


# ---------------------------------------------------------------------------
# 5. Clean 48 kHz Physics Synthesizer for German Winter Bird Calls
# ---------------------------------------------------------------------------

def _make_note_event(
    t0: float,
    dur_s: float,
    f_points_hz: Sequence[float],
    physics_class: str = "tonal",
    harm_bin: str = "H1",
    f_rep_hz: float = 0.0,
    voice_slot: int = 0,
) -> Dict[str, Any]:
    """Build a WAVE-Token v2 event dict from a physical frequency contour."""
    pts = np.asarray(f_points_hz, dtype=np.float64)
    ct = np.linspace(t0, t0 + dur_s, pts.size)
    ev: Dict[str, Any] = {
        "physics_class": physics_class,
        "t0": float(t0),
        "t1": float(t0 + dur_s),
        "dur_s": float(dur_s),
        "f_min": float(np.min(pts)),
        "f_median": float(np.median(pts)),
        "f_max": float(np.max(pts)),
        "contour_t": ct.tolist(),
        "contour_f": pts.tolist(),
        "best_k_harmonics": 1 if harm_bin == "H0" else (2 if harm_bin == "H1" else 3),
        "biphonic_detected": False,
        "harm_bin": harm_bin,
        "voice_slot": int(voice_slot),
    }
    if f_rep_hz > 0.0:
        ev["f_rep_hz"] = float(f_rep_hz)
    tok = encode_v2_token(ev, harm_bin=harm_bin, voice_slot=voice_slot)
    ev["token_v2"] = tok.to_string()
    ev["token_v2_poly"] = tok.to_poly_string()
    ev["shape_fsq"] = list(tok.shape_fsq)
    return ev


def _render_bird_phrase(
    events: Sequence[Dict[str, Any]],
    fs: int = 48000,
    lead_sil_s: float = 0.25,
    tail_sil_s: float = 0.35,
    target_peak: float = 0.86,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    mix, meta = render_polyphonic_sequence(
        events, fs=float(fs), add_ocean_reverb=False, target_peak=target_peak
    )
    lead = np.zeros(int(round(lead_sil_s * fs)), dtype=np.float64)
    tail = np.zeros(int(round(tail_sil_s * fs)), dtype=np.float64)
    full = np.concatenate([lead, mix, tail])
    meta["dur_s"] = round(float(full.size / fs), 3)
    meta["tokens_v2"] = [e["token_v2"] for e in events]
    return full, meta


def synthesize_german_winter_bird_templates(
    out_dir: Path,
    fs: int = 48000,
) -> Dict[str, Dict[str, Any]]:
    """Synthesize clean, playable 48 kHz WAV physics templates for all 5 German winter birds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts: Dict[str, Dict[str, Any]] = {}

    # 1. Kohlmeise (Parus major) — Friendly Contact / Food ("tink-tink" + gentle "zi-zi-bae")
    km_contact_ev: List[Dict[str, Any]] = []
    t = 0.0
    for _ in range(3):
        # Bright metallic "tink" (clear ~3.8 -> 4.3 -> 3.5 kHz arch)
        km_contact_ev.append(_make_note_event(t, 0.075, [3700, 4350, 4100, 3450], "tonal", "H1"))
        t += 0.22
        km_contact_ev.append(_make_note_event(t, 0.070, [3800, 4450, 4200, 3550], "tonal", "H1"))
        t += 0.55
    # Gentle foraging "zi-zi-bae" contact phrase
    for _ in range(2):
        km_contact_ev.append(_make_note_event(t, 0.065, [5200, 5600, 5400], "tonal", "H0"))
        t += 0.13
        km_contact_ev.append(_make_note_event(t, 0.065, [5300, 5700, 5450], "tonal", "H0"))
        t += 0.14
        km_contact_ev.append(_make_note_event(t, 0.130, [3900, 3600, 3300], "tonal", "H1"))
        t += 0.65
    w_km_c, m_km_c = _render_bird_phrase(km_contact_ev, fs=fs)
    p_km_c = out_dir / "kohlmeise_contact_food.wav"
    sf.write(str(p_km_c), w_km_c, fs, subtype="PCM_16")
    receipts["kohlmeise_contact_food.wav"] = {
        "path": str(p_km_c),
        "species": "gretit1",
        "meaning": "contact_food",
        "description": "Parus major (Kohlmeise) friendly contact/food 'tink-tink' & gentle 'zi-zi-bae' foraging calls.",
        "safe_for_gentle_playback": True,
        "dur_s": m_km_c["dur_s"],
        "n_notes": m_km_c["n_events"],
        "sample_tokens": m_km_c["tokens_v2"][:6],
    }

    # 2. Kohlmeise (Parus major) — Alarm vs Contact Demo:
    #    Section A: Contact/food ("tink-tink")
    #    Section B: Compositional "ABC-D" mobbing alarm (Suzuki et al. 2016: high A-B-C + pulsed D-D-D)
    #    Section C: Aerial predator sky-alarm ("seet" pure ~7.6 kHz whistle)
    km_demo_ev: List[Dict[str, Any]] = []
    # Section A (0.0 .. 1.3 s): Contact/food
    km_demo_ev.append(_make_note_event(0.00, 0.075, [3750, 4350, 4050, 3500], "tonal", "H1"))
    km_demo_ev.append(_make_note_event(0.24, 0.075, [3800, 4400, 4100, 3550], "tonal", "H1"))
    km_demo_ev.append(_make_note_event(0.55, 0.065, [5250, 5600, 5350], "tonal", "H0"))
    km_demo_ev.append(_make_note_event(0.70, 0.120, [3850, 3550, 3250], "tonal", "H1"))
    # Pause 1.2s -> Section B (2.0 .. 3.9 s): Compositional "ABC-D" mobbing alarm
    t = 2.00
    km_demo_ev.append(_make_note_event(t, 0.055, [6200, 6800, 6500], "tonal", "H0"))  # A (alert)
    t += 0.09
    km_demo_ev.append(_make_note_event(t, 0.060, [6700, 5900, 5400], "tonal", "H0"))  # B (scan)
    t += 0.09
    km_demo_ev.append(_make_note_event(t, 0.055, [5800, 6300, 5900], "tonal", "H0"))  # C
    t += 0.12
    for _ in range(5):  # D-D-D-D-D harsh pulsed mobbing churr (recruit to approach predator)
        km_demo_ev.append(_make_note_event(t, 0.115, [3200, 3050, 2900], "periodic_pulse", "H3", f_rep_hz=110.0))
        t += 0.165
    # Pause 1.1s -> Section C (4.6 .. 6.2 s): Sky-alarm "seet" (freeze/hide from sparrowhawk!)
    t = 4.65
    km_demo_ev.append(_make_note_event(t, 0.34, [7350, 7650, 7750, 7550, 7250], "tonal", "H0"))
    t += 0.65
    km_demo_ev.append(_make_note_event(t, 0.36, [7400, 7700, 7800, 7600, 7300], "tonal", "H0"))
    w_km_d, m_km_d = _render_bird_phrase(km_demo_ev, fs=fs)
    p_km_d = out_dir / "kohlmeise_alarm_vs_contact_demo.wav"
    sf.write(str(p_km_d), w_km_d, fs, subtype="PCM_16")
    receipts["kohlmeise_alarm_vs_contact_demo.wav"] = {
        "path": str(p_km_d),
        "species": "gretit1",
        "meaning": "alarm_danger",
        "description": (
            "Parus major (Kohlmeise) 3-part contrast demo: "
            "[0-1.3s] friendly contact/food -> [2.0-3.9s] compositional 'ABC-D' mobbing alarm -> "
            "[4.6-6.0s] ~7.6 kHz aerial hawk 'seet' alarm. For human listening & decoder demo only!"
        ),
        "safe_for_gentle_playback": False,
        "dur_s": m_km_d["dur_s"],
        "n_notes": m_km_d["n_events"],
        "sample_tokens": m_km_d["tokens_v2"][:8],
    }

    # 3. Blaumeise (Cyanistes caeruleus) — Contact + Silvery Trill Song
    bm_ev: List[Dict[str, Any]] = []
    t = 0.0
    # Contact "tsee-tsee-tsit"
    bm_ev.append(_make_note_event(t, 0.08, [6400, 6800, 6500], "tonal", "H0"))
    t += 0.16
    bm_ev.append(_make_note_event(t, 0.08, [6500, 6900, 6600], "tonal", "H0"))
    t += 0.16
    bm_ev.append(_make_note_event(t, 0.05, [7100, 6400], "tonal", "H0"))
    t += 0.65
    # Classic Blue Tit song: 2 high sustained intro notes + rapid silvery descending trill
    for _ in range(2):
        bm_ev.append(_make_note_event(t, 0.15, [6800, 6850, 6800], "tonal", "H0"))
        t += 0.21
        bm_ev.append(_make_note_event(t, 0.15, [6850, 6900, 6850], "tonal", "H0"))
        t += 0.22
        for k in range(9):
            f_hi = 5700 - k * 140
            f_lo = 4500 - k * 120
            bm_ev.append(_make_note_event(t, 0.055, [f_hi, f_lo, f_hi - 100], "tonal", "H0"))
            t += 0.072
        t += 0.65
    w_bm, m_bm = _render_bird_phrase(bm_ev, fs=fs)
    p_bm = out_dir / "blaumeise_contact_and_song.wav"
    sf.write(str(p_bm), w_bm, fs, subtype="PCM_16")
    receipts["blaumeise_contact_and_song.wav"] = {
        "path": str(p_bm),
        "species": "blutit",
        "meaning": "song",
        "description": "Cyanistes caeruleus (Blaumeise) high contact 'tsee-tsee-tsit' + silvery descending song trill.",
        "safe_for_gentle_playback": True,
        "dur_s": m_bm["dur_s"],
        "n_notes": m_bm["n_events"],
        "sample_tokens": m_bm["tokens_v2"][:6],
    }

    # 4. Rotkehlchen (Erithacus rubecula) — Melancholic Cascading Winter Song
    rk_song_ev: List[Dict[str, Any]] = []
    # High crystalline start -> cascading liquid phrases with wide pitch intervals
    robin_phrases = [
        [(0.00, 0.14, [6600, 6900, 6400]), (0.18, 0.11, [4800, 5600, 4500]),
         (0.32, 0.13, [3400, 4200, 3100]), (0.49, 0.16, [5200, 4400, 3600, 2900]),
         (0.69, 0.12, [4100, 4900, 4300]), (0.85, 0.20, [3600, 3100, 2600, 2400])],
        [(1.55, 0.15, [6900, 7200, 6700]), (1.74, 0.10, [5400, 4700, 5100]),
         (1.88, 0.14, [4300, 3500, 3900]), (2.06, 0.12, [5900, 5100, 4600]),
         (2.22, 0.15, [3700, 4500, 3400]), (2.41, 0.22, [3200, 2700, 2350])],
        [(3.15, 0.13, [6400, 6750, 6200]), (3.32, 0.11, [4600, 5300, 4200]),
         (3.47, 0.16, [3800, 3200, 3600, 2800]), (3.68, 0.18, [4900, 4100, 3300])],
    ]
    for phr in robin_phrases:
        for t0_n, d_n, pts in phr:
            rk_song_ev.append(_make_note_event(t0_n, d_n, pts, "tonal", "H0"))
    w_rk_s, m_rk_s = _render_bird_phrase(rk_song_ev, fs=fs)
    p_rk_s = out_dir / "rotkehlchen_winter_song.wav"
    sf.write(str(p_rk_s), w_rk_s, fs, subtype="PCM_16")
    receipts["rotkehlchen_winter_song.wav"] = {
        "path": str(p_rk_s),
        "species": "eurrob1",
        "meaning": "song",
        "description": "Erithacus rubecula (Rotkehlchen) cascading melancholic winter territorial song.",
        "safe_for_gentle_playback": True,
        "dur_s": m_rk_s["dur_s"],
        "n_notes": m_rk_s["n_events"],
        "sample_tokens": m_rk_s["tokens_v2"][:6],
    }

    # 5. Rotkehlchen (Erithacus rubecula) — Ground "tic" vs Aerial Hawk "tseee" Alarm
    rk_al_ev: List[Dict[str, Any]] = []
    t = 0.0
    for k in range(7):
        rk_al_ev.append(_make_note_event(t, 0.028, [5200, 3900, 3200], "impulse", "H2"))
        t += 0.19 if k < 3 else 0.14
    t += 0.85
    rk_al_ev.append(_make_note_event(t, 0.48, [7650, 7900, 7950, 7800, 7550], "tonal", "H0"))
    t += 0.85
    rk_al_ev.append(_make_note_event(t, 0.46, [7700, 7950, 7900, 7750, 7500], "tonal", "H0"))
    w_rk_a, m_rk_a = _render_bird_phrase(rk_al_ev, fs=fs)
    p_rk_a = out_dir / "rotkehlchen_alarm_tic_vs_tseee.wav"
    sf.write(str(p_rk_a), w_rk_a, fs, subtype="PCM_16")
    receipts["rotkehlchen_alarm_tic_vs_tseee.wav"] = {
        "path": str(p_rk_a),
        "species": "eurrob1",
        "meaning": "alarm_danger",
        "description": "Erithacus rubecula (Rotkehlchen) ground 'tic-tic' alarm followed by ~7.8 kHz hawk 'tseee' alarm. Listening/decoder demo only.",
        "safe_for_gentle_playback": False,
        "dur_s": m_rk_a["dur_s"],
        "n_notes": m_rk_a["n_events"],
        "sample_tokens": m_rk_a["tokens_v2"][:6],
    }

    # 6. Amsel (Turdus merula) — Fluty Song vs Cat "tix-tix" & Aerial "sriee" Alarm
    am_ev: List[Dict[str, Any]] = []
    # Rich low-mid fluty song (2.0 - 3.6 kHz)
    am_ev.append(_make_note_event(0.00, 0.24, [2150, 2450, 2650, 2500], "tonal", "H1"))
    am_ev.append(_make_note_event(0.30, 0.22, [2700, 3150, 2950, 2600], "tonal", "H1"))
    am_ev.append(_make_note_event(0.58, 0.28, [2300, 2050, 2400, 2850], "tonal", "H1"))
    am_ev.append(_make_note_event(0.95, 0.26, [3100, 3550, 3200, 2750], "tonal", "H1"))
    # Pause -> Cat/ground "tix-tix" alarm rattle
    t = 2.05
    for k in range(6):
        am_ev.append(_make_note_event(t, 0.045, [4400, 3600, 2800], "periodic_pulse", "H3", f_rep_hz=180.0))
        t += 0.13
    # Pause -> Aerial "sriee" alarm (~6.8 kHz thin descending)
    t = 3.60
    am_ev.append(_make_note_event(t, 0.42, [6950, 7100, 6850, 6500], "tonal", "H0"))
    w_am, m_am = _render_bird_phrase(am_ev, fs=fs)
    p_am = out_dir / "amsel_song_vs_alarm.wav"
    sf.write(str(p_am), w_am, fs, subtype="PCM_16")
    receipts["amsel_song_vs_alarm.wav"] = {
        "path": str(p_am),
        "species": "eurbla",
        "meaning": "song",
        "description": "Turdus merula (Amsel) mellow 2.1-3.5 kHz fluty song -> 'tix-tix' cat alarm -> 'sriee' aerial alarm.",
        "safe_for_gentle_playback": False,
        "dur_s": m_am["dur_s"],
        "n_notes": m_am["n_events"],
        "sample_tokens": m_am["tokens_v2"][:6],
    }

    # 7. Haussperling (Passer domesticus) — Feeder Food-Recruitment Chirp ("chirrup")
    hs_ev: List[Dict[str, Any]] = []
    t = 0.0
    for k in range(7):
        f_base = 3100 + (k % 2) * 220
        hs_ev.append(
            _make_note_event(
                t,
                0.095,
                [f_base, f_base + 900, f_base + 550, f_base - 250],
                "tonal",
                "H2",
            )
        )
        t += 0.34 + (k % 3) * 0.06
    w_hs, m_hs = _render_bird_phrase(hs_ev, fs=fs)
    p_hs = out_dir / "haussperling_feeder_recruitment.wav"
    sf.write(str(p_hs), w_hs, fs, subtype="PCM_16")
    receipts["haussperling_feeder_recruitment.wav"] = {
        "path": str(p_hs),
        "species": "houspa",
        "meaning": "contact_food",
        "description": "Passer domesticus (Haussperling) harmonic feeder food-recruitment 'chirrup' contact calls.",
        "safe_for_gentle_playback": True,
        "dur_s": m_hs["dur_s"],
        "n_notes": m_hs["n_events"],
        "sample_tokens": m_hs["tokens_v2"][:6],
    }

    return receipts


# ---------------------------------------------------------------------------
# 6. Main Real-Data Audit, Gate 1 Invariance Check & Training Pipeline
# ---------------------------------------------------------------------------

def run_full_audit(
    out_dir: Path,
    clips_per_cell: int = 16,
    max_workers: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("GERMAN WINTER BIRDS (WAVE-Token v2) — REAL BIRDSET / XENO-CANTO AUDIT")
    print("=" * 78)
    print(WILDLIFE_CARE_NOTE)
    print("-" * 78, flush=True)

    # Step 1: Load BirdSet XCM metadata & select balanced recordings
    meta_cache = out_dir / "xcm_metadata_cache.parquet"
    df = load_birdset_metadata(meta_cache)
    candidates = select_balanced_recordings(df, clips_per_cell=clips_per_cell, seed=seed)
    print(f"[step 1] Selected {len(candidates)} candidate recordings across 5 species x 3 call meanings.", flush=True)

    # Stream & decode in parallel, keeping up to `clips_per_cell` successful clips per (species, meaning)
    cell_counts: Counter[Tuple[str, str]] = Counter()
    clip_results: List[Dict[str, Any]] = []
    event_rows: List[Dict[str, Any]] = []
    fetch_failures = 0
    empty_audit_skips = 0

    def _fetch_one(rec: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Tuple[np.ndarray, float, float]]]:
        return rec, stream_xc_clip_in_ram(rec, win_s=4.5)

    # Process in small waves so we stop fetching a cell once it reaches `clips_per_cell`
    by_cell: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in candidates:
        by_cell[(rec["species"], rec["meaning"])].append(rec)

    ordered_queue: List[Dict[str, Any]] = []
    max_len = max(len(v) for v in by_cell.values())
    for i in range(max_len):
        for sp in SPECIES_ORDER:
            for mn in MEANING_ORDER:
                lst = by_cell[(sp, mn)]
                if i < len(lst):
                    ordered_queue.append(lst[i])

    # Stream audio in parallel batches and run WAVE-AUDIT + WAVE-Token v2
    batch_size = 18
    idx = 0
    while idx < len(ordered_queue):
        batch = []
        while idx < len(ordered_queue) and len(batch) < batch_size:
            rec = ordered_queue[idx]
            idx += 1
            if cell_counts[(rec["species"], rec["meaning"])] < clips_per_cell:
                batch.append(rec)
        if not batch:
            break

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            fetched = list(ex.map(_fetch_one, batch))

        for rec, audio_tup in fetched:
            key = (rec["species"], rec["meaning"])
            if cell_counts[key] >= clips_per_cell:
                continue
            if audio_tup is None:
                fetch_failures += 1
                continue
            seg, fs, t_off = audio_tup
            ext = extract_clip_wave_tokens(seg, fs=fs, compute_pcen=True)
            if ext is None or ext["n_events"] < 1 or ext["clip_pcen_vec"] is None:
                empty_audit_skips += 1
                continue

            cell_counts[key] += 1
            clip_entry = {
                **{k: v for k, v in rec.items() if k not in ("detected_events", "peaks")},
                "fs_hz": float(fs),
                "window_offset_s": round(float(t_off), 3),
                "n_events": ext["n_events"],
                "f_median_hz": ext["f_median_hz"],
                "dur_median_s": ext["dur_median_s"],
                "energy_explained_frac": ext["energy_explained_frac"],
                "n_clicks_peeled": ext["n_clicks_peeled"],
                "sample_tokens": ext["sample_tokens"],
                "clip_v2_vec": ext["clip_v2_vec"],
                "clip_v2_13_mean": ext["clip_v2_13_mean"],
                "clip_pcen_vec": ext["clip_pcen_vec"],
            }
            clip_results.append(clip_entry)

            for ev in ext["events"]:
                if ev["pcen_vec64"] is None:
                    continue
                event_rows.append({
                    "xc_id": rec["xc_id"],
                    "species": rec["species"],
                    "meaning": rec["meaning"],
                    "recordist": rec["recordist"],
                    "geo_zone": rec["geo_zone"],
                    "is_de_dach": rec["is_de_dach"],
                    "token_v2": ev["token_v2"],
                    "v2_vec13": ev["v2_vec13"],
                    "v2_ext": ev["v2_ext"],
                    "pcen_vec64": ev["pcen_vec64"],
                })

        done_cells = sum(1 for v in cell_counts.values() if v >= clips_per_cell)
        print(
            f"[step 2] Processed {len(clip_results)} clips ({len(event_rows)} verified events) | "
            f"full cells: {done_cells}/15 | fetch_fail={fetch_failures}",
            flush=True,
        )
        if done_cells >= 15:
            break

    if len(clip_results) < 30:
        raise RuntimeError(f"Too few real clips extracted ({len(clip_results)}); aborting.")

    # Step 3: Build matrices for Clip-Level & Event-Level Classification + Gate 1 Invariance
    X_clip_v2 = np.stack([c["clip_v2_vec"] for c in clip_results], axis=0)
    X_clip_v2_13 = np.stack([c["clip_v2_13_mean"] for c in clip_results], axis=0)
    X_clip_pcen = np.stack([c["clip_pcen_vec"] for c in clip_results], axis=0)
    y_clip_sp = [c["species"] for c in clip_results]
    y_clip_mn = [c["meaning"] for c in clip_results]
    g_clip_rec = [c["recordist"] for c in clip_results]

    X_ev_v2_13 = np.stack([e["v2_vec13"] for e in event_rows], axis=0)
    X_ev_v2_ext = np.stack([e["v2_ext"] for e in event_rows], axis=0)
    X_ev_pcen = np.stack([e["pcen_vec64"] for e in event_rows], axis=0)
    y_ev_sp = [e["species"] for e in event_rows]
    y_ev_mn = [e["meaning"] for e in event_rows]
    g_ev_xc = [e["xc_id"] for e in event_rows]

    print("[step 3] Running recording-grouped & recordist-grouped cross-validation...", flush=True)
    # (a) Species Classification
    sp_clip_v2 = evaluate_grouped_probes(X_clip_v2, y_clip_sp, groups=g_clip_rec, n_splits=5, seed=seed)
    sp_clip_pcen = evaluate_grouped_probes(X_clip_pcen, y_clip_sp, groups=g_clip_rec, n_splits=5, seed=seed)
    sp_ev_v2 = evaluate_grouped_probes(X_ev_v2_ext, y_ev_sp, groups=g_ev_xc, n_splits=5, seed=seed)
    sp_ev_pcen = evaluate_grouped_probes(X_ev_pcen, y_ev_sp, groups=g_ev_xc, n_splits=5, seed=seed)

    # (b) Call Meaning Classification (Contact/Food vs Alarm/Danger vs Song)
    mn_clip_v2 = evaluate_grouped_probes(X_clip_v2, y_clip_mn, groups=g_clip_rec, n_splits=5, seed=seed)
    mn_clip_pcen = evaluate_grouped_probes(X_clip_pcen, y_clip_mn, groups=g_clip_rec, n_splits=5, seed=seed)
    mn_ev_v2 = evaluate_grouped_probes(X_ev_v2_ext, y_ev_mn, groups=g_ev_xc, n_splits=5, seed=seed)
    mn_ev_pcen = evaluate_grouped_probes(X_ev_pcen, y_ev_mn, groups=g_ev_xc, n_splits=5, seed=seed)

    # Within-species Call Meaning (e.g. Kohlmeise contact vs alarm vs song!)
    per_species_meaning: Dict[str, Any] = {}
    for sp in SPECIES_ORDER:
        idxs = [i for i, c in enumerate(clip_results) if c["species"] == sp]
        if len(idxs) >= 12:
            per_species_meaning[sp] = {
                "german": SPECIES_META[sp]["german"],
                "scientific": SPECIES_META[sp]["scientific"],
                "wave_token_v2": evaluate_grouped_probes(
                    X_clip_v2[idxs], [y_clip_mn[i] for i in idxs], groups=[g_clip_rec[i] for i in idxs],
                    n_splits=5, seed=seed,
                ),
                "raw_pcen": evaluate_grouped_probes(
                    X_clip_pcen[idxs], [y_clip_mn[i] for i in idxs], groups=[g_clip_rec[i] for i in idxs],
                    n_splits=5, seed=seed,
                ),
            }

    # (c) Gate 1 Recording-Location & Recordist Invariance Check (WAVE-Token v2 vs Raw PCEN)
    # 1) Within-species Geo-Zone (Recording Location) probe on event-level & clip-level
    # 2) Within-species Recordist probe on event-level (recordists with >= 2 clips / >= 12 events)
    print("[step 3b] Running Gate 1 recording-location / recordist invariance check...", flush=True)
    gate1_location_by_sp: Dict[str, Any] = {}
    gate1_recordist_by_sp: Dict[str, Any] = {}
    v2_loc_excess_list: List[float] = []
    pcen_loc_excess_list: List[float] = []
    v2_rec_excess_list: List[float] = []
    pcen_rec_excess_list: List[float] = []

    for sp in SPECIES_ORDER:
        # Geo-zone probe (Germany DE_North vs DE_South vs neighbor EU) on clips
        sp_ev_idxs = [i for i, e in enumerate(event_rows) if e["species"] == sp and e["geo_zone"] != "unknown"]
        zones = [event_rows[i]["geo_zone"] for i in sp_ev_idxs]
        # Keep zones with >= 2 distinct recordings (xc_id)
        zone_xcs: Dict[str, set[int]] = defaultdict(set)
        for i in sp_ev_idxs:
            zone_xcs[event_rows[i]["geo_zone"]].add(event_rows[i]["xc_id"])
        valid_zones = {z for z, s in zone_xcs.items() if len(s) >= 2}
        filt_loc = [i for i in sp_ev_idxs if event_rows[i]["geo_zone"] in valid_zones]
        if len(valid_zones) >= 2 and len(filt_loc) >= 20:
            loc_y = [event_rows[i]["geo_zone"] for i in filt_loc]
            loc_g = [event_rows[i]["xc_id"] for i in filt_loc]
            r_v2 = evaluate_grouped_probes(X_ev_v2_13[filt_loc], loc_y, groups=loc_g, n_splits=4, seed=seed)
            r_pc = evaluate_grouped_probes(X_ev_pcen[filt_loc], loc_y, groups=loc_g, n_splits=4, seed=seed)
            gate1_location_by_sp[sp] = {"wave_token_v2_13d": r_v2, "raw_pcen_64d": r_pc}
            if r_v2["linear_acc"] is not None and r_pc["linear_acc"] is not None:
                v2_loc_excess_list.append(r_v2["linear_acc"] - r_v2["chance_acc"])
                pcen_loc_excess_list.append(r_pc["linear_acc"] - r_pc["chance_acc"])

        # Recordist probe (within-species, recordists with >= 2 distinct clips)
        rec_xcs: Dict[str, set[int]] = defaultdict(set)
        for i in sp_ev_idxs:
            rec_xcs[event_rows[i]["recordist"]].add(event_rows[i]["xc_id"])
        valid_recs = {r for r, s in rec_xcs.items() if len(s) >= 2}
        filt_rec = [i for i in sp_ev_idxs if event_rows[i]["recordist"] in valid_recs]
        if len(valid_recs) >= 2 and len(filt_rec) >= 16:
            rec_y = [event_rows[i]["recordist"] for i in filt_rec]
            rec_g = [event_rows[i]["xc_id"] for i in filt_rec]
            r_v2 = evaluate_grouped_probes(X_ev_v2_13[filt_rec], rec_y, groups=rec_g, n_splits=3, seed=seed)
            r_pc = evaluate_grouped_probes(X_ev_pcen[filt_rec], rec_y, groups=rec_g, n_splits=3, seed=seed)
            gate1_recordist_by_sp[sp] = {"wave_token_v2_13d": r_v2, "raw_pcen_64d": r_pc}
            if r_v2["linear_acc"] is not None and r_pc["linear_acc"] is not None:
                v2_rec_excess_list.append(r_v2["linear_acc"] - r_v2["chance_acc"])
                pcen_rec_excess_list.append(r_pc["linear_acc"] - r_pc["chance_acc"])

    # Pooled Germany/DACH vs Non-DACH Europe recording-location probe (recording-grouped!)
    y_ev_dach = ["DE_DACH" if e["is_de_dach"] else "Other_EU" for e in event_rows]
    gate1_pooled_loc_v2 = evaluate_grouped_probes(X_ev_v2_13, y_ev_dach, groups=g_ev_xc, n_splits=5, seed=seed)
    gate1_pooled_loc_pcen = evaluate_grouped_probes(X_ev_pcen, y_ev_dach, groups=g_ev_xc, n_splits=5, seed=seed)

    # Pooled top-recordists probe (recordists with >= 3 distinct clips across dataset)
    rec_all_xcs: Dict[str, set[int]] = defaultdict(set)
    for e in event_rows:
        rec_all_xcs[e["recordist"]].add(e["xc_id"])
    top_recs = {r for r, s in rec_all_xcs.items() if len(s) >= 3}
    top_rec_idxs = [i for i, e in enumerate(event_rows) if e["recordist"] in top_recs]
    gate1_pooled_rec_v2 = None
    gate1_pooled_rec_pcen = None
    if len(top_recs) >= 3 and len(top_rec_idxs) >= 40:
        gate1_pooled_rec_v2 = evaluate_grouped_probes(
            X_ev_v2_13[top_rec_idxs],
            [event_rows[i]["recordist"] for i in top_rec_idxs],
            groups=[event_rows[i]["xc_id"] for i in top_rec_idxs],
            n_splits=4,
            seed=seed,
        )
        gate1_pooled_rec_pcen = evaluate_grouped_probes(
            X_ev_pcen[top_rec_idxs],
            [event_rows[i]["recordist"] for i in top_rec_idxs],
            groups=[event_rows[i]["xc_id"] for i in top_rec_idxs],
            n_splits=4,
            seed=seed,
        )

    # Fit portable JSON decoder models (for --demo, --decode, --listen)
    species_model = fit_portable_logreg(X_clip_v2, y_clip_sp, seed=seed)
    meaning_model = fit_portable_logreg(X_clip_v2, y_clip_mn, seed=seed)
    decoder_bundle = {
        "version": "wave_token_v2_german_winter_birds_v1",
        "feature_dim": int(X_clip_v2.shape[1]),
        "species_model": species_model,
        "meaning_model": meaning_model,
        "species_meta": SPECIES_META,
        "meaning_display": MEANING_DISPLAY,
        "wildlife_care_note": WILDLIFE_CARE_NOTE,
    }
    decoder_path = out_dir / "german_winter_birds_decoder.json"
    decoder_path.write_text(json.dumps(decoder_bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 4: Synthesize clean 48 kHz WAV physics templates & self-verify with decoder
    print("[step 4] Synthesizing clean 48 kHz German winter bird physics WAV templates...", flush=True)
    synth_receipts = synthesize_german_winter_bird_templates(out_dir=out_dir, fs=48000)

    # Self-decode each synthesized WAV to verify round-trip physics fidelity
    for fname, info in synth_receipts.items():
        w_syn, fs_syn = sf.read(info["path"], dtype="float64")
        ext_syn = extract_clip_wave_tokens(w_syn, fs=float(fs_syn), compute_pcen=False)
        if ext_syn is not None:
            pred_sp, sp_probs = predict_portable_logreg(species_model, ext_syn["clip_v2_vec"])
            pred_mn, mn_probs = predict_portable_logreg(meaning_model, ext_syn["clip_v2_vec"])
            info["roundtrip_decode"] = {
                "n_events_detected": ext_syn["n_events"],
                "predicted_species": pred_sp,
                "predicted_species_german": SPECIES_META[pred_sp]["german"],
                "species_confidence": sp_probs.get(pred_sp, 0.0),
                "predicted_meaning": pred_mn,
                "meaning_confidence": mn_probs.get(pred_mn, 0.0),
            }

    # Dataset summary
    cell_table = {
        sp: {mn: int(cell_counts[(sp, mn)]) for mn in MEANING_ORDER}
        for sp in SPECIES_ORDER
    }
    n_de_dach = sum(1 for c in clip_results if c["is_de_dach"])
    n_unique_recordists = len({c["recordist"] for c in clip_results})
    license_counts = dict(Counter(c["license"] for c in clip_results))

    v2_loc_excess_mean = round(float(np.mean(v2_loc_excess_list)), 4) if v2_loc_excess_list else None
    pcen_loc_excess_mean = round(float(np.mean(pcen_loc_excess_list)), 4) if pcen_loc_excess_list else None
    v2_rec_excess_mean = round(float(np.mean(v2_rec_excess_list)), 4) if v2_rec_excess_list else None
    pcen_rec_excess_mean = round(float(np.mean(pcen_rec_excess_list)), 4) if pcen_rec_excess_list else None

    receipt: Dict[str, Any] = {
        "project": "German Winter Birds (WAVE-Token v2) Call-Meaning Decoder & Clean Physics Synth",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_s": round(time.time() - t_start, 2),
        "wildlife_care_note": WILDLIFE_CARE_NOTE,
        "dataset": {
            "source": "Hugging Face DBD-research-group/BirdSet (XCM_metadata.parquet) + Xeno-canto open audio streams",
            "n_clips_total": len(clip_results),
            "n_verified_events_total": len(event_rows),
            "n_clips_de_dach": n_de_dach,
            "n_unique_recordists": n_unique_recordists,
            "clips_per_species_x_meaning": cell_table,
            "licenses": license_counts,
            "fetch_failures": fetch_failures,
            "empty_audit_skips": empty_audit_skips,
            "sample_provenance": [
                {
                    "xc_id": c["xc_id"],
                    "species": c["species"],
                    "german": c["german"],
                    "meaning": c["meaning"],
                    "call_type_raw": c["call_type_raw"],
                    "recordist": c["recordist"],
                    "geo_zone": c["geo_zone"],
                    "license": c["license"],
                    "n_events": c["n_events"],
                    "f_median_hz": c["f_median_hz"],
                    "sample_tokens": c["sample_tokens"][:3],
                }
                for c in clip_results[:25]
            ],
        },
        "classification_results": {
            "species_5class_clip_recordist_grouped": {
                "wave_token_v2_47d": sp_clip_v2,
                "raw_pcen_64d": sp_clip_pcen,
            },
            "species_5class_event_recording_grouped": {
                "wave_token_v2_20d": sp_ev_v2,
                "raw_pcen_64d": sp_ev_pcen,
            },
            "call_meaning_3class_clip_recordist_grouped": {
                "wave_token_v2_47d": mn_clip_v2,
                "raw_pcen_64d": mn_clip_pcen,
            },
            "call_meaning_3class_event_recording_grouped": {
                "wave_token_v2_20d": mn_ev_v2,
                "raw_pcen_64d": mn_ev_pcen,
            },
            "per_species_call_meaning_clip": per_species_meaning,
        },
        "gate1_invariance_check": {
            "description": (
                "Gate 1 tests whether frozen representations leak recording-location / recordist "
                "background (German winter wind, traffic, mic response). Lower excess-above-chance "
                "on location/recordist probes = stronger background invariance!"
            ),
            "within_species_location_excess_above_chance": {
                "wave_token_v2_13d_mean": v2_loc_excess_mean,
                "raw_pcen_64d_mean": pcen_loc_excess_mean,
            },
            "within_species_recordist_excess_above_chance": {
                "wave_token_v2_13d_mean": v2_rec_excess_mean,
                "raw_pcen_64d_mean": pcen_rec_excess_mean,
            },
            "pooled_de_dach_vs_other_eu_event_probe": {
                "wave_token_v2_13d": gate1_pooled_loc_v2,
                "raw_pcen_64d": gate1_pooled_loc_pcen,
            },
            "pooled_top_recordists_event_probe": {
                "n_recordists": len(top_recs),
                "wave_token_v2_13d": gate1_pooled_rec_v2,
                "raw_pcen_64d": gate1_pooled_rec_pcen,
            },
            "within_species_location_detail": gate1_location_by_sp,
            "within_species_recordist_detail": gate1_recordist_by_sp,
        },
        "synthesized_wavs": synth_receipts,
        "decoder_model_path": str(decoder_path),
    }

    receipt_path = out_dir / "german_winter_birds_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise summary printout
    print("\n" + "=" * 78)
    print(f"DONE in {receipt['runtime_s']:.1f}s | Clips: {len(clip_results)} ({n_de_dach} DE/DACH) | Events: {len(event_rows)}")
    print(f"  Species 5-class (clip, recordist-grouped):  WAVE-Token v2 Lin={sp_clip_v2['linear_acc']} MLP={sp_clip_v2['mlp_acc']} | PCEN Lin={sp_clip_pcen['linear_acc']} MLP={sp_clip_pcen['mlp_acc']}")
    print(f"  Meaning 3-class (clip, recordist-grouped):  WAVE-Token v2 Lin={mn_clip_v2['linear_acc']} MLP={mn_clip_v2['mlp_acc']} | PCEN Lin={mn_clip_pcen['linear_acc']} MLP={mn_clip_pcen['mlp_acc']}")
    print(f"  Gate 1 Pooled Location (DE vs EU, chance={gate1_pooled_loc_v2['chance_acc']}): WAVE-Token v2 Lin={gate1_pooled_loc_v2['linear_acc']} MLP={gate1_pooled_loc_v2['mlp_acc']} | PCEN Lin={gate1_pooled_loc_pcen['linear_acc']} MLP={gate1_pooled_loc_pcen['mlp_acc']}")
    if gate1_pooled_rec_v2 and gate1_pooled_rec_pcen:
        print(f"  Gate 1 Pooled Recordist ({len(top_recs)} recs, chance={gate1_pooled_rec_v2['chance_acc']}): WAVE-Token v2 Lin={gate1_pooled_rec_v2['linear_acc']} MLP={gate1_pooled_rec_v2['mlp_acc']} | PCEN Lin={gate1_pooled_rec_pcen['linear_acc']} MLP={gate1_pooled_rec_pcen['mlp_acc']}")
    print(f"  Receipt saved -> {receipt_path}")
    print("=" * 78, flush=True)
    return receipt


# ---------------------------------------------------------------------------
# 7. Lightweight CLI / Live-Mic Detector Mode (--demo / --decode / --listen)
# ---------------------------------------------------------------------------

def _load_decoder_bundle(out_dir: Path) -> Dict[str, Any]:
    path = out_dir / "german_winter_birds_decoder.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Decoder model not found at {path}. Run without flags (or --run-audit) first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def decode_audio_array(
    seg: np.ndarray,
    fs: float,
    bundle: Dict[str, Any],
    label: str = "audio",
) -> Optional[Dict[str, Any]]:
    ext = extract_clip_wave_tokens(seg, fs=fs, compute_pcen=False)
    if ext is None:
        print(f"  [{label}] No tonal/pulsed bird calls detected above background noise.")
        return None
    pred_sp, sp_probs = predict_portable_logreg(bundle["species_model"], ext["clip_v2_vec"])
    pred_mn, mn_probs = predict_portable_logreg(bundle["meaning_model"], ext["clip_v2_vec"])
    sp_info = SPECIES_META.get(pred_sp, {"german": pred_sp, "scientific": pred_sp, "english": pred_sp})
    mn_disp = MEANING_DISPLAY.get(pred_mn, pred_mn)

    # Extra physics-based aerial hawk alarm detector (high >= 6.4 kHz pure tonal whistle)
    aerial_alert = any(
        e["physics_class"] == "tonal" and e["f_median_hz"] >= 6400.0 and e["dur_s"] >= 0.22
        for e in ext["events"]
    )
    print(f"\n  [{label}]")
    print(f"    Species : {sp_info['german']} ({sp_info['scientific']} / {sp_info['english']})  [conf={sp_probs[pred_sp]:.2%}]")
    print(f"    Meaning : {mn_disp}  [conf={mn_probs[pred_mn]:.2%}]")
    if aerial_alert:
        print("    Physics : HIGH-PITCHED AERIAL ALARM ('seet'/'tseee'/'sriee' >= 6.4 kHz) detected!")
    print(f"    Events  : {ext['n_events']} calls | median f0={ext['f_median_hz']:.0f} Hz | median dur={ext['dur_median_s']*1000:.0f} ms")
    print(f"    Tokens  : {' '.join(ext['sample_tokens'][:5])}")
    return {
        "label": label,
        "species": pred_sp,
        "species_probs": sp_probs,
        "meaning": pred_mn,
        "meaning_probs": mn_probs,
        "aerial_alarm_cue": aerial_alert,
        "n_events": ext["n_events"],
        "sample_tokens": ext["sample_tokens"][:6],
    }


def run_demo_mode(out_dir: Path) -> None:
    print("=" * 78)
    print("GERMAN WINTER BIRDS — WAVE-Token v2 DECODER DEMO MODE")
    print("=" * 78)
    print(WILDLIFE_CARE_NOTE)
    print("-" * 78)
    bundle = _load_decoder_bundle(out_dir)
    wavs = sorted(out_dir.glob("*.wav"))
    if not wavs:
        print("No synthesized WAVs found; synthesizing clean 48 kHz templates now...")
        synthesize_german_winter_bird_templates(out_dir=out_dir, fs=48000)
        wavs = sorted(out_dir.glob("*.wav"))
    for wpath in wavs:
        data, fs = sf.read(str(wpath), dtype="float64")
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        decode_audio_array(data, fs=float(fs), bundle=bundle, label=wpath.name)


def run_listen_mode(out_dir: Path, seconds: float = 5.0, fs: int = 48000, loops: int = 3) -> None:
    print("=" * 78)
    print("GERMAN WINTER BIRDS — LIVE MICROPHONE WAVE-Token v2 DETECTOR")
    print("=" * 78)
    print(WILDLIFE_CARE_NOTE)
    print("-" * 78)
    bundle = _load_decoder_bundle(out_dir)
    try:
        import sounddevice as sd  # type: ignore
    except ImportError:
        print(
            "[listen] `sounddevice` is not installed in this Python environment.\n"
            "  Install with: pip install sounddevice\n"
            "  Or decode any recorded WAV/MP3/OGG right now with: --decode path/to/recording.wav\n"
            "  Falling back to --demo on synthesized German winter bird WAVs...\n"
        )
        run_demo_mode(out_dir)
        return

    print(f"[listen] Recording {loops} windows of {seconds:.1f} s at {fs} Hz (Ctrl+C to stop)...")
    try:
        for i in range(1, loops + 1):
            print(f"\n[listen] Window {i}/{loops} — listening for {seconds:.1f} s...", flush=True)
            rec = sd.rec(int(round(seconds * fs)), samplerate=fs, channels=1, dtype="float64")
            sd.wait()
            decode_audio_array(rec[:, 0], fs=float(fs), bundle=bundle, label=f"mic_window_{i}")
    except KeyboardInterrupt:
        print("\n[listen] Stopped by user.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="German Winter Birds (WAVE-Token v2) Call-Meaning Decoder & Clean Physics Synth"
    )
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR), help="Output directory")
    parser.add_argument("--clips-per-cell", type=int, default=16, help="Real clips per species x meaning")
    parser.add_argument("--demo", action="store_true", help="Run offline decoder demo on synthesized WAVs")
    parser.add_argument("--decode", type=str, default=None, help="Decode a local WAV/MP3/OGG bird recording")
    parser.add_argument("--listen", action="store_true", help="Live microphone German winter bird detector")
    parser.add_argument("--seconds", type=float, default=5.0, help="Window length (s) for --listen")
    parser.add_argument("--loops", type=int, default=3, help="Number of windows for --listen")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.demo:
        run_demo_mode(out_dir)
    elif args.decode:
        bundle = _load_decoder_bundle(out_dir)
        data, fs = sf.read(args.decode, dtype="float64")
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        print(WILDLIFE_CARE_NOTE)
        decode_audio_array(data, fs=float(fs), bundle=bundle, label=Path(args.decode).name)
    elif args.listen:
        run_listen_mode(out_dir, seconds=args.seconds, loops=args.loops)
    else:
        run_full_audit(out_dir=out_dir, clips_per_cell=args.clips_per_cell, seed=args.seed)


if __name__ == "__main__":
    main()
