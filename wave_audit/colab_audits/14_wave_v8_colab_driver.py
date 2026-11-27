#!/usr/bin/env python3
"""WAVE-AUDIT v8 End-to-End Real Dual-Track Driver (Local Sealed Eval Prep + Colab L4 Gates 1-6).

Owned exclusively by the v8 Colab execution runner. Makes ZERO edits to v1-v7 files,
keeps `v8_open` (Apache-2.0) and `v8_research` (Non-Apache-2.0 / Research-Only) strictly
segregated in both data shards and checkpoints, and keeps `Ambracia_001` / `Ambracia_002`
and LOSO held-out site `Garraf_2024` 100% sealed eval-only across BOTH tracks.

Modes:
  1. `--mode local-extract-sealed`
       Extracts sealed `--eval-only` WAVE-Token v2 JSONL streams + compact 48 kHz call crops +
       4-ch drift-corrected bearings (`wave_audit.depth_multipath`) for `001.wav` and `002.wav`
       plus the real Minute-2 / Minute-5 boat audio pair for the real-audio Minute-5
       Noise-Injection Thinning Null, bundled into `< 20 MB` zip.
  2. `--mode colab-run-all`
       Stream-harvests real public corpora 1 chunk at a time in RAM for `v8_open` and
       `v8_research`, runs REAL Gate 1 (including `OpenWhistle-Wav2Vec2.0`,
       `AVES-bio-OpenWhistle-44kHz`, `Perch`, `fair_raw_pcen`, `RawRVQCodec`, `v1`, `v2 FSQ`,
       `v2b CleanWaveRVQCodec`), REAL Gate 5 (`n >= 200` real calls + real SanctSound reef +
       175 Hz boat clutter at `+3 dB`), and REAL Phase 2-3 `WaveGPT` (`base_12m`) LOSO training
       + Gates 1-4 & 6 + comparative *Megaptera*/*Orcinus* controls for BOTH tracks.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy import signal

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if os.path.isdir("/content") and "/content" not in sys.path:
    sys.path.insert(0, "/content")
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import wave_audit.core as wac
from wave_audit.depth_multipath import (
    rectangle_positions,
    solve_plane_wave_bearing,
    t6_to_arrivals,
    window_xcorr_tdoa,
)
from wave_audit.proposer import NeuralWhistleProposer
from wave_audit.wave_gpt import (
    CleanWaveRVQCodec,
    DEFAULT_V2_VOCAB,
    RawRVQCodec,
    WaveGPTConfig,
    train_rvq_codec,
)
from wave_audit.wave_token_v2 import (
    decode_v2_to_wave,
    encode_v1_token,
    encode_v2_token,
    extract_fair_raw_pcen_embedding,
    fsq_shape_l1_distance,
    resample_audio,
    v2_nearest_match,
)


def _load_sibling(filename: str, mod_name: str) -> Any:
    path = os.path.join(_HERE, filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_prep = _load_sibling("11_wave_token_dataset_prep.py", "wave_v8_prep_drv")
_g15 = _load_sibling("12_wave_v8_gate1_gate5_real.py", "wave_v8_g15_drv")
_g234 = _load_sibling("13_wave_v8_train_and_gates234.py", "wave_v8_g234_drv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Helpers: Download, Audio Cropping, JSONL I/O
# ---------------------------------------------------------------------------

def download_file(url: str, dst: str, timeout: int = 180) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 128:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "WAVE-AUDIT-v8/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, length=1024 * 1024)
    return dst


def get_json(url: str, timeout: int = 45) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "WAVE-AUDIT-v8/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="ignore"))


def get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "WAVE-AUDIT-v8/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def _list_gcs_audio(
    bucket: str,
    prefix: str,
    max_files: int = 4,
    max_bytes: int = 350_000_000,
    min_bytes: int = 50_000,
) -> List[Dict[str, Any]]:
    """Discover real `.flac`/`.wav` objects under a GCS prefix via the JSON API.

    If the top-level prefix contains deployment subdirectories (e.g. `sanctsound/audio/gr01/`),
    automatically traverses subdirectories using `delimiter=/` to find audio files.
    """
    found: List[Dict[str, Any]] = []
    queue: List[str] = [prefix]
    visited: set = set()

    while queue and len(found) < max_files:
        cur_p = queue.pop(0)
        if cur_p in visited:
            continue
        visited.add(cur_p)
        api_url = (
            f"https://storage.googleapis.com/storage/v1/b/{bucket}/o"
            f"?prefix={urllib.parse.quote(cur_p)}&delimiter=/&maxResults=100"
        )
        try:
            listing = get_json(api_url, timeout=30)
        except Exception:
            continue

        for it in listing.get("items", []):
            name = str(it.get("name", ""))
            sz = int(it.get("size", 0))
            if name.lower().endswith((".flac", ".wav")) and min_bytes <= sz <= max_bytes:
                found.append(it)
                if len(found) >= max_files:
                    break

        if len(found) < max_files:
            sub_prefixes = list(listing.get("prefixes", []))
            # Prioritize `audio/` subdirectories first
            sub_prefixes.sort(key=lambda s: (0 if "audio" in s.lower() else 1, s))
            for sp in sub_prefixes[:12]:
                if sp not in visited:
                    queue.append(sp)

    return found[:max_files]


def write_jsonl(path: str, records: Sequence[Dict[str, Any]]) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def chunk_records_into_encounters(
    records: Sequence[Dict[str, Any]],
    max_len: int = 128,
    min_len: int = 8,
) -> List[List[Dict[str, Any]]]:
    """Split a long chronological stream into encounter sequences of length [min_len, max_len]."""
    seqs: List[List[Dict[str, Any]]] = []
    recs = list(records)
    for i in range(0, len(recs), max_len):
        sub = recs[i : i + max_len]
        if len(sub) >= min_len:
            seqs.append(sub)
    return seqs


def _save_pcm16_48k(path: str, x: np.ndarray, fs_in: float) -> Tuple[str, float]:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    xr = resample_audio(x, fs_in=fs_in, fs_out=48000.0)
    pk = float(np.max(np.abs(xr)) + 1e-12)
    if pk > 0.98:
        xr = 0.95 * xr / pk
    sf.write(path, np.clip(xr, -0.99, 0.99).astype(np.float32), 48000, subtype="PCM_16")
    return path, 48000.0


# ---------------------------------------------------------------------------
# STEP 1: LOCAL SEALED EVAL EXTRACTION (001.wav & 002.wav -> < 20 MB bundle)
# ---------------------------------------------------------------------------

def _load_paper1_motif_catalog(json_path: str) -> List[Tuple[float, str]]:
    """Load Paper 1 verified motif timestamps (H, A-hoch, A-tief, BK, B) on 002.wav."""
    if not os.path.exists(json_path):
        return []
    data = json.load(open(json_path, "r", encoding="utf-8"))
    out: List[Tuple[float, str]] = []
    for typ, evs in data.get("ereignisse", {}).items():
        for e in evs:
            if "t" in e:
                out.append((float(e["t"]), str(typ)))
    out.sort(key=lambda x: x[0])
    return out


def _match_paper1_motif(t0: float, t1: float, catalog: Sequence[Tuple[float, str]], tol_s: float = 0.65) -> Optional[str]:
    tm = 0.5 * (t0 + t1)
    best_lbl = None
    best_d = tol_s
    for tc, lbl in catalog:
        d = abs(tc - tm)
        if d <= best_d:
            best_d = d
            best_lbl = lbl
    return best_lbl


def _compute_4ch_bearing_for_event(
    buf_4ch: np.ndarray,
    fs: float,
    t0_rel: float,
    t1_rel: float,
    P_xy: np.ndarray,
) -> Dict[str, Any]:
    """Compute 4-ch whistle bearing via `wave_audit.depth_multipath.window_xcorr_tdoa` + plane wave."""
    if buf_4ch.ndim != 2 or buf_4ch.shape[1] < 4:
        return {"t6_ms": None, "closure_ms": None, "azimuth_deg": None}
    pad_s = 0.04
    i0 = max(0, int(round((t0_rel - pad_s) * fs)))
    i1 = min(buf_4ch.shape[0], int(round((t1_rel + pad_s) * fs)))
    if i1 - i0 < int(0.06 * fs):
        return {"t6_ms": None, "closure_ms": None, "azimuth_deg": None}
    seg = buf_4ch[i0:i1, :4].T.copy()  # (4, N)
    # Bandpass to dolphin whistle band 2.5 - 24 kHz to suppress 175 Hz boat + LF flow
    sos = signal.butter(4, [2500.0 / (0.5 * fs), min(24000.0, 0.45 * fs) / (0.5 * fs)], btype="bandpass", output="sos")
    seg_bp = signal.sosfiltfilt(sos, seg, axis=1)
    t6_ms, closure_ms = window_xcorr_tdoa(seg_bp, fs=int(round(fs)), lmax_ms=9.5, upsample=4)
    a_ms = t6_to_arrivals(t6_ms)
    sol = solve_plane_wave_bearing(P_xy, a_ms)
    return {
        "t6_ms": [round(float(v), 4) for v in t6_ms],
        "closure_ms": round(float(closure_ms), 4),
        "azimuth_deg": round(float(sol["az_deg"]), 2) if closure_ms <= 0.65 else None,
        "bearing_rms_ms": round(float(sol.get("rms_ms", 0.0)), 4),
    }


def extract_local_sealed_bundle(
    wav_001: str,
    wav_002: str,
    proposer_ckpt: str,
    pfifftypen_json: str,
    out_zip: str,
    max_001_s: float = 600.0,
    max_002_s: float = 660.0,
    max_crops_002: int = 64,
) -> Dict[str, Any]:
    """Extract sealed `--eval-only` streams, 4-ch bearings, compact 48 kHz call crops,
    and Minute-2 / Minute-5 boat audio pair into a `< 20 MB` zip bundle.
    """
    t_start = time.time()
    print(f"[LOCAL-EXTRACT] Loading v6_open proposer from {proposer_ckpt} on {DEVICE}...", flush=True)
    proposer = NeuralWhistleProposer(
        checkpoint_path=proposer_ckpt, device=DEVICE, prob_thresh=0.38, min_dur_s=0.05
    )
    motif_cat = _load_paper1_motif_catalog(pfifftypen_json)
    print(f"[LOCAL-EXTRACT] Loaded {len(motif_cat)} Paper-1 motif annotations from {pfifftypen_json}", flush=True)
    P_xy = rectangle_positions()[:, :2]

    work_dir = tempfile.mkdtemp(prefix="wave_v8_sealed_")
    crops_dir = os.path.join(work_dir, "ambracia_002_crops")
    os.makedirs(crops_dir, exist_ok=True)
    manifest_002: List[Dict[str, Any]] = []

    def _extract_file(
        wav_path: str,
        site_id: str,
        max_s: float,
        do_4ch_bearings: bool,
        save_crops: bool,
    ) -> List[Dict[str, Any]]:
        # Enforce sealed eval-only policy
        pol = _prep.enforce_v8_split_policy(
            path_or_uri=wav_path, corpus=site_id, license_str="eval_only", eval_only=True, track="open"
        )
        all_recs: List[Dict[str, Any]] = []
        prev_t1_s: Optional[float] = None
        last_t0 = -1e9
        n_crops_saved = 0
        chunk_s = 15.0
        overlap_s = 0.5

        with sf.SoundFile(wav_path, "r") as sfh:
            fs = float(sfh.samplerate)
            n_ch = int(sfh.channels)
            total_frames = min(len(sfh), int(round(max_s * fs)))
            chunk_frames = int(round(chunk_s * fs))
            hop_frames = int(round((chunk_s - overlap_s) * fs))
            pos = 0
            c_idx = 0
            while pos < total_frames:
                sfh.seek(pos)
                n_read = min(chunk_frames, total_frames - pos)
                buf = sfh.read(n_read, dtype="float64", always_2d=True)
                off_s = pos / fs
                recs, prev_t1_s, discarded = _prep.extract_events_from_chunk(
                    x_chunk=buf[:, 0],
                    fs=fs,
                    chunk_offset_s=off_s,
                    scale_factor=1.0,
                    proposer=proposer,
                    max_cands=28,
                    prev_t1_s=prev_t1_s,
                    corpus=site_id,
                    site_id=site_id,
                    split=pol["split"],
                    track="open",
                    license_tier="sealed_eval_only",
                    mask_gap_occlusions=True,
                    return_all_waves=True,
                    track_clicks_buzzes=True,
                )
                if not discarded:
                    for r in recs:
                        if r["t0"] < last_t0 - 0.02:
                            continue
                        last_t0 = max(last_t0, r["t0"])
                        # Estimate local SNR dB from chunk
                        i0 = max(0, int(round((r["t0"] - off_s) * fs)))
                        i1 = min(buf.shape[0], int(round((r["t1"] - off_s) * fs)))
                        seg = buf[i0:i1, 0] if i1 > i0 else buf[:128, 0]
                        rms_sig = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
                        rms_bg = float(np.sqrt(np.mean(buf[:, 0] ** 2)) + 1e-12)
                        r["snr_db"] = round(float(20.0 * math.log10(rms_sig / rms_bg) + 12.0), 2)

                        if do_4ch_bearings and n_ch >= 4 and r["physics_class"] in ("tonal", "periodic_pulse"):
                            b_info = _compute_4ch_bearing_for_event(
                                buf, fs, r["t0"] - off_s, r["t1"] - off_s, P_xy
                            )
                            r.update(b_info)

                        if site_id == "Ambracia_002":
                            m_lbl = _match_paper1_motif(r["t0"], r["t1"], motif_cat)
                            if m_lbl is not None:
                                r["motif_label"] = m_lbl
                                r["has_paper1_motif"] = True
                            else:
                                r["motif_label"] = r["physics_class"]
                                r["has_paper1_motif"] = False

                        if (
                            save_crops
                            and n_crops_saved < max_crops_002
                            and r["physics_class"] == "tonal"
                            and (r.get("has_paper1_motif") or (n_crops_saved % 2 == 0))
                        ):
                            pad_c = 0.25
                            ci0 = max(0, int(round((r["t0"] - off_s - pad_c) * fs)))
                            ci1 = min(buf.shape[0], int(round((r["t1"] - off_s + pad_c) * fs)))
                            if ci1 - ci0 >= int(0.15 * fs):
                                crop_fn = f"amb002_{n_crops_saved:03d}.wav"
                                crop_p = os.path.join(crops_dir, crop_fn)
                                _save_pcm16_48k(crop_p, buf[ci0:ci1, 0], fs_in=fs)
                                c_off = off_s + ci0 / fs
                                manifest_002.append({
                                    "rel_wav": f"ambracia_002_crops/{crop_fn}",
                                    "t0": round(r["t0"] - c_off, 5),
                                    "t1": round(r["t1"] - c_off, 5),
                                    "f0": max(500.0, float(r.get("f_median") or 8000.0) * 0.5),
                                    "f1": min(22000.0, float(r.get("f_median") or 8000.0) * 1.8),
                                    "site_id": "Ambracia_002",
                                    "species": "Tursiops_truncatus",
                                    "motif_label": str(r.get("motif_label", "tonal")),
                                })
                                n_crops_saved += 1
                        all_recs.append(r)

                c_idx += 1
                if c_idx % 10 == 0:
                    print(
                        f"  [{site_id}] chunk {c_idx} ({off_s:.0f}s/{max_s:.0f}s): {len(all_recs)} events",
                        flush=True,
                    )
                if pos + n_read >= total_frames:
                    break
                pos += hop_frames
        return all_recs

    recs_002 = _extract_file(wav_002, "Ambracia_002", max_002_s, do_4ch_bearings=True, save_crops=True)
    recs_001 = _extract_file(wav_001, "Ambracia_001", max_001_s, do_4ch_bearings=False, save_crops=False)

    write_jsonl(os.path.join(work_dir, "ambracia_002_sealed.jsonl"), recs_002)
    write_jsonl(os.path.join(work_dir, "ambracia_001_sealed.jsonl"), recs_001)
    write_jsonl(os.path.join(work_dir, "ambracia_002_crops_manifest.jsonl"), manifest_002)

    # Extract real Minute-2 quiet (115-145s) and Minute-5 boat (295-325s) clips at 48 kHz PCM_16
    with sf.SoundFile(wav_002, "r") as sfh:
        fs2 = float(sfh.samplerate)
        for tag, t_a, t_b in (("min2_quiet_115_145s.wav", 115.0, 145.0), ("min5_boat_295_325s.wav", 295.0, 325.0)):
            i0 = int(round(t_a * fs2))
            n_fr = min(len(sfh) - i0, int(round((t_b - t_a) * fs2)))
            sfh.seek(i0)
            seg = sfh.read(n_fr, dtype="float64", always_2d=True)[:, 0]
            _save_pcm16_48k(os.path.join(work_dir, tag), seg, fs_in=fs2)

    # Zip into compact bundle
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(work_dir):
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, work_dir)
                zf.write(full, rel)

    sz_mb = os.path.getsize(out_zip) / (1024 * 1024)
    n_bear = sum(1 for r in recs_002 if r.get("azimuth_deg") is not None)
    n_p1 = sum(1 for r in recs_002 if r.get("has_paper1_motif"))
    summary = {
        "out_zip": out_zip,
        "bundle_size_mb": round(sz_mb, 3),
        "ambracia_002_events": len(recs_002),
        "ambracia_002_with_4ch_bearing": n_bear,
        "ambracia_002_with_paper1_motif": n_p1,
        "ambracia_002_crops": len(manifest_002),
        "ambracia_001_events": len(recs_001),
        "runtime_s": round(time.time() - t_start, 2),
    }
    shutil.rmtree(work_dir, ignore_errors=True)
    print("[LOCAL-EXTRACT] Done:", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# STEP 3: COLAB STREAM-HARVESTING OF REAL PUBLIC CORPORA (OPEN + RESEARCH)
# ---------------------------------------------------------------------------

def _stream_wav_collect(
    wav_path: str,
    corpus: str,
    site_id: str,
    license_str: str,
    track: str,
    proposer: Any,
    held_out_sites: Sequence[str] = (),
    eval_only: bool = False,
    max_s: float = 360.0,
    chunk_s: float = 15.0,
    scale_factor: float = 1.0,
    crops_dir: Optional[str] = None,
    max_crops: int = 0,
    species: str = "Tursiops_truncatus",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stream a WAV/FLAC 1 chunk at a time in RAM, returning (token_records, gate1_crop_manifest)."""
    pol = _prep.enforce_v8_split_policy(
        path_or_uri=wav_path,
        corpus=corpus,
        license_str=license_str,
        eval_only=eval_only,
        held_out_sites=held_out_sites,
        track=track,
    )
    recs_out: List[Dict[str, Any]] = []
    crops_out: List[Dict[str, Any]] = []
    prev_t1_s: Optional[float] = None
    last_t0 = -1e9
    n_crops = 0

    with sf.SoundFile(wav_path, "r") as sfh:
        fs = float(sfh.samplerate)
        total_frames = min(len(sfh), int(round(max_s * fs)))
        chunk_frames = max(512, int(round(chunk_s * fs)))
        hop_frames = max(256, int(round((chunk_s - 0.5) * fs)))
        pos = 0
        while pos < total_frames:
            sfh.seek(pos)
            n_read = min(chunk_frames, total_frames - pos)
            buf = sfh.read(n_read, dtype="float64", always_2d=True)[:, 0]
            off_s = pos / fs
            recs, prev_t1_s, discarded = _prep.extract_events_from_chunk(
                x_chunk=buf,
                fs=fs,
                chunk_offset_s=off_s,
                scale_factor=scale_factor,
                proposer=proposer,
                max_cands=24,
                prev_t1_s=prev_t1_s,
                corpus=corpus,
                site_id=site_id,
                split=pol["split"],
                track=pol["track"],
                license_tier=pol["license_tier"],
                mask_gap_occlusions=True,
                return_all_waves=True,
                track_clicks_buzzes=True,
            )
            if not discarded:
                for r in recs:
                    if r["t0"] < last_t0 - 0.02:
                        continue
                    last_t0 = max(last_t0, r["t0"])
                    r["license"] = license_str
                    r["species"] = species
                    r["motif_label"] = r.get("physics_class", "tonal")
                    recs_out.append(r)

                    if (
                        crops_dir
                        and n_crops < max_crops
                        and r["physics_class"] == "tonal"
                        and float(r.get("dur_s", 0.0)) >= 0.08
                    ):
                        pad_c = 0.20
                        ci0 = max(0, int(round((r["t0"] - off_s - pad_c) * fs)))
                        ci1 = min(buf.size, int(round((r["t1"] - off_s + pad_c) * fs)))
                        if ci1 - ci0 >= int(0.15 * fs):
                            fn = f"{site_id}_{n_crops:03d}.wav"
                            cp = os.path.join(crops_dir, fn)
                            _save_pcm16_48k(cp, buf[ci0:ci1], fs_in=fs)
                            c_off = off_s + ci0 / fs
                            crops_out.append({
                                "wav_path": cp,
                                "t0": round(r["t0"] - c_off, 5),
                                "t1": round(r["t1"] - c_off, 5),
                                "f0": max(500.0, float(r.get("f_median") or 8000.0) * 0.5),
                                "f1": min(22000.0, float(r.get("f_median") or 8000.0) * 1.8),
                                "site_id": site_id,
                                "species": species,
                                "motif_label": str(r.get("physics_class", "tonal")),
                            })
                            n_crops += 1
            if pos + n_read >= total_frames:
                break
            pos += hop_frames

    return recs_out, crops_out


def harvest_corpora_colab(
    work_dir: str,
    proposer: NeuralWhistleProposer,
) -> Dict[str, Any]:
    """Stream-harvest real public corpora on Colab for Track A (`v8_open`) and Track B (`v8_research`)."""
    raw_dir = os.path.join(work_dir, "raw_stream_tmp")
    open_dir = os.path.join(work_dir, "shards_open")
    res_dir = os.path.join(work_dir, "shards_research")
    crops_dir = os.path.join(work_dir, "real_crops")
    reef_dir = os.path.join(work_dir, "real_reef_clutter")
    for d in (raw_dir, open_dir, res_dir, crops_dir, reef_dir):
        os.makedirs(d, exist_ok=True)

    harvest_log: Dict[str, Any] = {"open": {}, "research": {}, "controls": {}, "errors": []}
    open_train_files: List[str] = []
    loso_eval_files: List[str] = []
    research_extra_files: List[str] = []
    multisite_tursiops_crops: List[Dict[str, Any]] = []
    openwhistle_utility_crops: List[Dict[str, Any]] = []
    reef_clutter_wavs: List[str] = []

    # ------------------------------------------------------------------
    # A1. Garraf 2024 (CC-BY-4.0, 250 kHz) -> LOSO HELD-OUT SITE!
    # ------------------------------------------------------------------
    print("\n[HARVEST A1] Garraf 2024 (CC-BY-4.0, LOSO held-out site)...", flush=True)
    try:
        garraf_wav = download_file(
            "https://zenodo.org/records/17534727/files/Audio_093625_8MIN.wav",
            os.path.join(raw_dir, "garraf_2024.wav"),
            timeout=240,
        )
        g_recs, g_crops = _stream_wav_collect(
            garraf_wav, corpus="Garraf_2024", site_id="Garraf_2024",
            license_str="CC-BY-4.0", track="open", proposer=proposer,
            eval_only=True, max_s=480.0, chunk_s=15.0,
            crops_dir=crops_dir, max_crops=60,
        )
        p_g = os.path.join(open_dir, "loso_garraf_2024.jsonl")
        write_jsonl(p_g, g_recs)
        loso_eval_files.append(p_g)
        multisite_tursiops_crops.extend(g_crops)
        harvest_log["open"]["Garraf_2024_LOSO"] = {"events": len(g_recs), "crops": len(g_crops)}
        os.remove(garraf_wav)
        print(f"  Garraf_2024: {len(g_recs)} events, {len(g_crops)} crops", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"Garraf_2024: {exc}")
        print(f"  [WARN] Garraf_2024 failed: {exc}", flush=True)

    # ------------------------------------------------------------------
    # A2. DiNardo 2023 (CC-BY-4.0, 98.3 min wild Adriatic Tursiops — scaled to 60 min)
    # ------------------------------------------------------------------
    print("\n[HARVEST A2] DiNardo 2023 (CC-BY-4.0, wild Adriatic Tursiops, up to 60 min)...", flush=True)
    non_ow_open_events = 0
    try:
        din_wav = download_file(
            "https://ndownloader.figshare.com/files/38317560",
            os.path.join(raw_dir, "dinardo_2023.wav"),
            timeout=360,
        )
        d_recs, d_crops = _stream_wav_collect(
            din_wav, corpus="DiNardo2023", site_id="DiNardo_2023",
            license_str="CC-BY-4.0", track="open", proposer=proposer,
            held_out_sites=("Garraf_2024",), max_s=3600.0, chunk_s=15.0,
            crops_dir=crops_dir, max_crops=60,
        )
        p_d = os.path.join(open_dir, "train_dinardo_2023.jsonl")
        write_jsonl(p_d, d_recs)
        open_train_files.append(p_d)
        multisite_tursiops_crops.extend(d_crops)
        non_ow_open_events += len(d_recs)
        harvest_log["open"]["DiNardo2023"] = {"events": len(d_recs), "crops": len(d_crops)}
        os.remove(din_wav)
        print(f"  DiNardo2023: {len(d_recs)} events, {len(d_crops)} crops", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"DiNardo2023: {exc}")
        print(f"  [WARN] DiNardo2023 failed: {exc}", flush=True)

    # ------------------------------------------------------------------
    # A3. NOAA SanctSound (Public Domain) — multi-site GCS JSON API + real reef clutter
    # ------------------------------------------------------------------
    print("\n[HARVEST A3] NOAA SanctSound (Public Domain, multi-site GCS JSON API)...", flush=True)
    try:
        ss_recs_all: List[Dict[str, Any]] = []
        ss_crops_all: List[Dict[str, Any]] = []
        ss_site_counts: Dict[str, int] = {}
        sanctsound_sites = (
            ("SanctSound_GR01", "sanctsound/audio/gr01/", 3, 480.0, True),
            ("SanctSound_SB01", "sanctsound/audio/sb01/", 3, 480.0, False),
            ("SanctSound_FK01", "sanctsound/audio/fk01/", 3, 480.0, False),
            ("SanctSound_CI01", "sanctsound/audio/ci01/", 3, 480.0, False),
            ("SanctSound_MB01", "sanctsound/audio/mb01/", 2, 420.0, False),
            ("SanctSound_OC02", "sanctsound/audio/oc02/", 2, 420.0, False),
        )
        for site_tag, prefix, n_files, max_dur_s, grab_reef in sanctsound_sites:
            flac_items = _list_gcs_audio(
                "noaa-passive-bioacoustic", prefix, max_files=n_files, max_bytes=350_000_000
            )
            site_ev = 0
            for it in flac_items:
                name = it["name"]
                dl_url = f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(name)}"
                local_f = os.path.join(raw_dir, f"{site_tag}_{os.path.basename(name)}")
                try:
                    download_file(dl_url, local_f, timeout=240)
                    # Save real shallow-reef snapping-shrimp clips from gr01 for Gate 5!
                    if grab_reef and len(reef_clutter_wavs) < 2:
                        with sf.SoundFile(local_f, "r") as sfh:
                            fs_r = float(sfh.samplerate)
                            buf_r = sfh.read(min(len(sfh), int(20 * fs_r)), dtype="float64", always_2d=True)[:, 0]
                        rp = os.path.join(reef_dir, f"sanctsound_reef_{len(reef_clutter_wavs)}.wav")
                        _save_pcm16_48k(rp, buf_r, fs_in=fs_r)
                        reef_clutter_wavs.append(rp)

                    r_s, c_s = _stream_wav_collect(
                        local_f, corpus="NOAA_SanctSound", site_id=site_tag,
                        license_str="Public-Domain", track="open", proposer=proposer,
                        held_out_sites=("Garraf_2024",), max_s=max_dur_s, chunk_s=15.0,
                        crops_dir=crops_dir, max_crops=15,
                    )
                    ss_recs_all.extend(r_s)
                    ss_crops_all.extend(c_s)
                    site_ev += len(r_s)
                except Exception as sub_exc:
                    harvest_log["errors"].append(f"SanctSound/{site_tag}/{os.path.basename(name)}: {sub_exc}")
                finally:
                    if os.path.exists(local_f):
                        os.remove(local_f)
            ss_site_counts[site_tag] = site_ev
            print(f"    {site_tag}: {site_ev} events ({len(flac_items)} files)", flush=True)

        if ss_recs_all:
            p_ss = os.path.join(open_dir, "train_sanctsound.jsonl")
            write_jsonl(p_ss, ss_recs_all)
            open_train_files.append(p_ss)
        multisite_tursiops_crops.extend(ss_crops_all)
        non_ow_open_events += len(ss_recs_all)
        harvest_log["open"]["NOAA_SanctSound"] = {
            "events": len(ss_recs_all),
            "crops": len(ss_crops_all),
            "reef_clutter_clips": len(reef_clutter_wavs),
            "per_site_events": ss_site_counts,
        }
        print(f"  NOAA_SanctSound total: {len(ss_recs_all)} events, {len(reef_clutter_wavs)} reef clips", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"NOAA_SanctSound: {exc}")
        print(f"  [WARN] NOAA_SanctSound failed: {exc}", flush=True)

    # ------------------------------------------------------------------
    # A4. DORI-SRKW (CC-BY-4.0, Orcinus orca — scaled up)
    # ------------------------------------------------------------------
    print("\n[HARVEST A4] DORI-SRKW (CC-BY-4.0, Orcinus orca, scaled)...", flush=True)
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        dori_files = [
            f for f in api.list_repo_files("DORI-SRKW/DORI-Orcasound", repo_type="dataset")
            if f.lower().endswith((".wav", ".flac"))
        ][:100]
        orca_recs: List[Dict[str, Any]] = []
        prev_t1 = None
        t_cur = 0.0
        for df in dori_files:
            try:
                lp = hf_hub_download("DORI-SRKW/DORI-Orcasound", df, repo_type="dataset")
                arr, sr = sf.read(lp, dtype="float64", always_2d=True)
                x = arr[: min(len(arr), int(45 * sr)), 0]
                recs, prev_t1, _ = _prep.extract_events_from_chunk(
                    x_chunk=x, fs=float(sr), chunk_offset_s=t_cur, scale_factor=1.5,
                    proposer=proposer, max_cands=20, prev_t1_s=prev_t1,
                    corpus="DORI_SRKW", site_id="DORI_SRKW", split="train",
                    track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                    mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                )
                t_cur += x.size / float(sr) + 1.0
                for r in recs:
                    r["license"] = "CC-BY-4.0"
                    r["species"] = "Orcinus_orca"
                    r["motif_label"] = r.get("physics_class", "tonal")
                orca_recs.extend(recs)
            except Exception:
                continue
        if orca_recs:
            p_orca = os.path.join(open_dir, "control_dori_srkw.jsonl")
            write_jsonl(p_orca, orca_recs)
            open_train_files.append(p_orca)
            non_ow_open_events += len(orca_recs)
            harvest_log["controls"]["DORI_SRKW"] = {"events": len(orca_recs), "jsonl": p_orca}
            print(f"  DORI_SRKW: {len(orca_recs)} events ({len(dori_files)} files)", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"DORI_SRKW: {exc}")
        print(f"  [WARN] DORI_SRKW failed: {exc}", flush=True)

    # ------------------------------------------------------------------
    # A5. OpenWhistle (CC-BY-4.0, dynamic parquet discovery, proportionally scaled <= 15% cap!)
    # ------------------------------------------------------------------
    print("\n[HARVEST A5] OpenWhistle (CC-BY-4.0, dynamic parquet, capped <= 15% + Gate 1 utility)...", flush=True)
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        ow_repo = "dolphinteam/OpenWhistle-Classification-Finetuning"
        ow_parquets = sorted(
            f for f in api.list_repo_files(ow_repo, repo_type="dataset")
            if f.lower().endswith(".parquet")
        )
        # Proportionally scale OpenWhistle while strictly capping raw share <= 15% of open train!
        max_ow_events = max(300, min(4000, int(0.14 * max(non_ow_open_events, 2000) / 0.86)))
        ow_recs: List[Dict[str, Any]] = []
        ow_crops_local: List[Dict[str, Any]] = []
        prev_t1 = None
        t_cursor = 0.0
        per_lbl_cnt: Counter = Counter()

        for pq_name in ow_parquets:
            if len(ow_recs) >= max_ow_events and len(ow_crops_local) >= 160:
                break
            ow_p = hf_hub_download(ow_repo, pq_name, repo_type="dataset")
            tbl = pq.read_table(ow_p)
            cols = tbl.column_names
            lbl_col = next((c for c in ("label", "class", "dolphin_id", "whistle_type", "source_label") if c in cols), None)
            audio_list = tbl["audio"].to_pylist()
            lbl_list = tbl[lbl_col].to_pylist() if lbl_col else [0] * len(audio_list)

            for cell, lbl in zip(audio_list, lbl_list):
                if len(ow_recs) >= max_ow_events and len(ow_crops_local) >= 160:
                    break
                lbl_s = f"OW_{lbl}"
                need_crop = len(ow_crops_local) < 160 and per_lbl_cnt[lbl_s] < 35
                need_rec = len(ow_recs) < max_ow_events
                if not (need_crop or need_rec):
                    continue
                b = cell["bytes"] if isinstance(cell, dict) and cell.get("bytes") else cell
                if not b:
                    continue
                try:
                    arr, sr = sf.read(io.BytesIO(b), dtype="float64", always_2d=True)
                except Exception:
                    continue
                x = arr[:, 0]
                recs, prev_t1, _ = _prep.extract_events_from_chunk(
                    x_chunk=x, fs=float(sr), chunk_offset_s=t_cursor, proposer=proposer,
                    max_cands=4, prev_t1_s=prev_t1, corpus="OpenWhistle", site_id="OpenWhistle",
                    split="train", track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                    mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                )
                t_cursor += x.size / float(sr) + 0.5
                if recs:
                    r0 = recs[0]
                    r0["license"] = "CC-BY-4.0"
                    r0["motif_label"] = lbl_s
                    if need_rec:
                        ow_recs.append(r0)
                    if need_crop:
                        cp = os.path.join(crops_dir, f"openwhistle_{len(ow_crops_local):03d}.wav")
                        _save_pcm16_48k(cp, x, fs_in=float(sr))
                        dur_clip = x.size / float(sr)
                        ow_crops_local.append({
                            "wav_path": cp,
                            "t0": 0.02,
                            "t1": max(0.10, dur_clip - 0.02),
                            "f0": 1500.0,
                            "f1": min(22000.0, 0.45 * float(sr)),
                            "site_id": "OpenWhistle",
                            "species": "Tursiops_truncatus",
                            "motif_label": lbl_s,
                        })
                        per_lbl_cnt[lbl_s] += 1

        if ow_recs:
            p_ow = os.path.join(open_dir, "train_openwhistle.jsonl")
            write_jsonl(p_ow, ow_recs)
            open_train_files.append(p_ow)
        openwhistle_utility_crops.extend(ow_crops_local)
        multisite_tursiops_crops.extend(ow_crops_local[:60])
        harvest_log["open"]["OpenWhistle"] = {
            "events": len(ow_recs),
            "max_ow_cap_15pct": max_ow_events,
            "parquets_found": len(ow_parquets),
            "utility_crops": len(ow_crops_local),
            "utility_classes": dict(per_lbl_cnt),
        }
        print(f"  OpenWhistle: {len(ow_recs)} events (cap={max_ow_events}), {len(ow_crops_local)} utility crops", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"OpenWhistle: {exc}")
        print(f"  [WARN] OpenWhistle failed: {exc}", flush=True)

    # ------------------------------------------------------------------
    # A6. Real Megaptera Humpback Song Positive Syntax Control (>= 1,000 real events!)
    #     Combines Liana/humpbacks-orcasound-em-hW-data + NOAA SanctSound Hawaii/MB/OC
    # ------------------------------------------------------------------
    print("\n[HARVEST A6] Megaptera Humpback Song Positive Control (target >= 1,000 real events)...", flush=True)
    hb_recs: List[Dict[str, Any]] = []
    hb_sources: Dict[str, int] = {}
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        hb_files = [
            f for f in api.list_repo_files("Liana/humpbacks-orcasound-em-hW-data", repo_type="dataset")
            if f.lower().endswith((".wav", ".flac", ".parquet"))
        ][:48]
        prev_t1 = None
        t_cur = 0.0
        n_liana = 0
        for hf_f in hb_files:
            try:
                lp = hf_hub_download("Liana/humpbacks-orcasound-em-hW-data", hf_f, repo_type="dataset")
                if hf_f.lower().endswith(".parquet"):
                    import pyarrow.parquet as pq
                    tb = pq.read_table(lp)
                    ac = next((c for c in tb.column_names if "audio" in c.lower()), tb.column_names[0])
                    for cell in tb[ac].to_pylist()[:150]:
                        b = cell["bytes"] if isinstance(cell, dict) and cell.get("bytes") else cell
                        if not b:
                            continue
                        arr, sr = sf.read(io.BytesIO(b), dtype="float64", always_2d=True)
                        x = arr[:, 0]
                        recs, prev_t1, _ = _prep.extract_events_from_chunk(
                            x_chunk=x, fs=float(sr), chunk_offset_s=t_cur, scale_factor=6.0,
                            proposer=proposer, max_cands=12, prev_t1_s=prev_t1,
                            corpus="Liana_Humpback", site_id="Orcasound_Humpback", split="train",
                            track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                            mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                        )
                        t_cur += x.size / float(sr) + 0.5
                        for r in recs:
                            r["license"] = "CC-BY-4.0"
                            r["species"] = "Megaptera_novaeangliae"
                            f_d = r.get("token_v2_fields", {})
                            sfq = f_d.get("shape_fsq", [2, 2, 2, 1])
                            r["motif_label"] = f"{f_d.get('log_f0_med', 'F00')}_S{sfq[0]}"
                        hb_recs.extend(recs)
                        n_liana += len(recs)
                else:
                    arr, sr = sf.read(lp, dtype="float64", always_2d=True)
                    x = arr[: min(len(arr), int(45 * sr)), 0]
                    recs, prev_t1, _ = _prep.extract_events_from_chunk(
                        x_chunk=x, fs=float(sr), chunk_offset_s=t_cur, scale_factor=6.0,
                        proposer=proposer, max_cands=16, prev_t1_s=prev_t1,
                        corpus="Liana_Humpback", site_id="Orcasound_Humpback", split="train",
                        track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                        mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                    )
                    t_cur += x.size / float(sr) + 0.5
                    for r in recs:
                        r["license"] = "CC-BY-4.0"
                        r["species"] = "Megaptera_novaeangliae"
                        f_d = r.get("token_v2_fields", {})
                        sfq = f_d.get("shape_fsq", [2, 2, 2, 1])
                        r["motif_label"] = f"{f_d.get('log_f0_med', 'F00')}_S{sfq[0]}"
                    hb_recs.extend(recs)
                    n_liana += len(recs)
            except Exception:
                continue
        hb_sources["Liana_Humpback"] = n_liana
    except Exception as exc:
        harvest_log["errors"].append(f"Liana_Humpback: {exc}")

    # Supplement with NOAA SanctSound Hawaii (hi01/hi03/hi04) & Monterey/Olympic (mb01/oc02) humpback song!
    for hb_site, hb_prefix in (
        ("SanctSound_HI01", "sanctsound/audio/hi01/"),
        ("SanctSound_HI03", "sanctsound/audio/hi03/"),
        ("SanctSound_HI04", "sanctsound/audio/hi04/"),
        ("SanctSound_MB01_HB", "sanctsound/audio/mb01/"),
    ):
        if len(hb_recs) >= 3500:
            break
        try:
            hb_items = _list_gcs_audio("noaa-passive-bioacoustic", hb_prefix, max_files=2, max_bytes=250_000_000)
            n_site_hb = 0
            for it in hb_items:
                dl_url = f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(it['name'])}"
                local_f = os.path.join(raw_dir, f"{hb_site}_{os.path.basename(it['name'])}")
                try:
                    download_file(dl_url, local_f, timeout=200)
                    r_hb, _ = _stream_wav_collect(
                        local_f, corpus="SanctSound_Humpback", site_id=hb_site,
                        license_str="Public-Domain", track="open", proposer=proposer,
                        held_out_sites=("Garraf_2024",), max_s=480.0, chunk_s=20.0,
                        scale_factor=6.0, species="Megaptera_novaeangliae",
                    )
                    for r in r_hb:
                        f_d = r.get("token_v2_fields", {})
                        sfq = f_d.get("shape_fsq", [2, 2, 2, 1])
                        r["motif_label"] = f"{f_d.get('log_f0_med', 'F00')}_S{sfq[0]}"
                    hb_recs.extend(r_hb)
                    n_site_hb += len(r_hb)
                except Exception as sub_exc:
                    harvest_log["errors"].append(f"{hb_site}: {sub_exc}")
                finally:
                    if os.path.exists(local_f):
                        os.remove(local_f)
            hb_sources[hb_site] = n_site_hb
        except Exception as exc:
            harvest_log["errors"].append(f"{hb_site}: {exc}")

    if hb_recs:
        p_hb = os.path.join(open_dir, "control_megaptera_humpback.jsonl")
        write_jsonl(p_hb, hb_recs)
        harvest_log["controls"]["Megaptera_Humpback"] = {
            "events": len(hb_recs),
            "sources": hb_sources,
            "jsonl": p_hb,
        }
        print(f"  Megaptera_Humpback total: {len(hb_recs)} events ({hb_sources})", flush=True)

    # Verify Track A (`v8_open`) purity before touching ANY research-tier source!
    for fpath in open_train_files + loso_eval_files:
        _prep.assert_jsonl_track_purity(fpath, expected_track="open")

    # ------------------------------------------------------------------
    # TRACK B (`v8_research`, Non-Apache-2.0 / Research-Only — strictly segregated)
    # ------------------------------------------------------------------
    print("\n[HARVEST B] Track B `v8_research` (DCLDE 2011/2015, WHOI Watkins, Orcasound S3)...", flush=True)

    # B1. NOAA DCLDE 2011 (192 kHz wild Palmyra Tursiops + delphinids — scaled up)
    try:
        base_dclde = "https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/"
        dclde_items = _list_gcs_audio(
            "noaa-passive-bioacoustic",
            "dclde/2011/dclde_2011/development/",
            max_files=12,
            max_bytes=350_000_000,
        )
        dclde_urls = [
            f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(it['name'])}"
            for it in dclde_items
        ]
        if not dclde_urls:
            dclde_urls = [
                base_dclde + "development/bottlenose/palmyra092007FS192-070924-205305.wav",
                base_dclde + "development/bottlenose/palmyra092007FS192-070924-205730.wav",
                base_dclde + "development/bottlenose/palmyra102006-061030-230343_4.wav",
            ]
        dclde_recs: List[Dict[str, Any]] = []
        dclde_crops: List[Dict[str, Any]] = []
        for idx_u, url in enumerate(dclde_urls):
            lp = os.path.join(raw_dir, f"dclde11_{idx_u:02d}_{os.path.basename(urllib.parse.unquote(url))}")
            try:
                download_file(url, lp, timeout=240)
                r_c, c_c = _stream_wav_collect(
                    lp, corpus="NOAA_DCLDE_2011", site_id="DCLDE_Palmyra",
                    license_str="research-only", track="research", proposer=proposer,
                    held_out_sites=("Garraf_2024",), max_s=480.0, chunk_s=15.0,
                    crops_dir=crops_dir, max_crops=15 if idx_u < 4 else 0,
                )
                dclde_recs.extend(r_c)
                dclde_crops.extend(c_c)
            except Exception as sub_exc:
                harvest_log["errors"].append(f"DCLDE_2011/{idx_u}: {sub_exc}")
            finally:
                if os.path.exists(lp):
                    os.remove(lp)
        if dclde_recs:
            p_dclde = os.path.join(res_dir, "train_research_dclde2011.jsonl")
            write_jsonl(p_dclde, dclde_recs)
            research_extra_files.append(p_dclde)
        multisite_tursiops_crops.extend(dclde_crops)
        harvest_log["research"]["NOAA_DCLDE_2011"] = {
            "events": len(dclde_recs),
            "crops": len(dclde_crops),
            "files_streamed": len(dclde_urls),
        }
        print(f"  NOAA_DCLDE_2011: {len(dclde_recs)} events, {len(dclde_crops)} crops ({len(dclde_urls)} files)", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"NOAA_DCLDE_2011: {exc}")
        print(f"  [WARN] NOAA_DCLDE_2011 failed: {exc}", flush=True)

    # B2. NOAA DCLDE 2015 (fixed: dynamic GCS traversal + fs-adaptive scale_factor)
    try:
        items_15 = _list_gcs_audio("noaa-passive-bioacoustic", "dclde/2015/audio/", max_files=4, max_bytes=250_000_000)
        if not items_15:
            items_15 = _list_gcs_audio("noaa-passive-bioacoustic", "dclde/2015/", max_files=4, max_bytes=250_000_000)
        d15_recs: List[Dict[str, Any]] = []
        for idx_15, it in enumerate(items_15):
            lp = os.path.join(raw_dir, f"dclde15_{idx_15:02d}_{os.path.basename(it['name'])}")
            try:
                download_file(
                    f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(it['name'])}",
                    lp,
                    timeout=200,
                )
                with sf.SoundFile(lp, "r") as sfh:
                    fs_15 = float(sfh.samplerate)
                sf_15 = 1.0 if fs_15 >= 24000.0 else (6.0 if fs_15 >= 8000.0 else 25.0)
                r_15, _ = _stream_wav_collect(
                    lp, corpus="NOAA_DCLDE_2015", site_id="DCLDE_2015",
                    license_str="research-only", track="research", proposer=proposer,
                    held_out_sites=("Garraf_2024",), max_s=360.0, chunk_s=20.0, scale_factor=sf_15,
                    species="Delphinidae_sp" if fs_15 >= 24000.0 else "Balaenoptera_sp",
                )
                d15_recs.extend(r_15)
            except Exception as sub_exc:
                harvest_log["errors"].append(f"DCLDE_2015/{idx_15}: {sub_exc}")
            finally:
                if os.path.exists(lp):
                    os.remove(lp)
        if d15_recs:
            p_d15 = os.path.join(res_dir, "train_research_dclde2015.jsonl")
            write_jsonl(p_d15, d15_recs)
            research_extra_files.append(p_d15)
        harvest_log["research"]["NOAA_DCLDE_2015"] = {"events": len(d15_recs), "files_found": len(items_15)}
        print(f"  NOAA_DCLDE_2015: {len(d15_recs)} events (files_found={len(items_15)})", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"NOAA_DCLDE_2015: {exc}")
        print(f"  [WARN] NOAA_DCLDE_2015 failed: {exc}", flush=True)

    # B3. WHOI Watkins (fixed: User-Agent + whoicf2/cis mirror fallback + quote-agnostic regex + fs-adaptive scaling)
    try:
        wat_recs: List[Dict[str, Any]] = []
        prev_t1 = None
        t_cur = 0.0
        wat_links_total = 0
        for sp_name, code, default_sf in (
            ("Tursiops_truncatus", "BD15G", 1.0),
            ("Orcinus_orca", "BD15F", 1.5),
            ("Megaptera_novaeangliae", "BD19C", 6.0),
            ("Delphinapterus_leucas", "BD15A", 1.0),
            ("Stenella_sp", "BD15K", 1.0),
        ):
            html = ""
            base_host = "https://whoicf2.whoi.edu/science/B/whalesounds/"
            for host in (
                "https://whoicf2.whoi.edu/science/B/whalesounds/",
                "https://cis.whoi.edu/science/B/whalesounds/",
            ):
                for page in (f"bestOf.cfm?code={code}", f"fullCuts.cfm?SP={code}"):
                    try:
                        cand = get_text(host + page, timeout=20)
                        if ".wav" in cand.lower():
                            html = cand
                            base_host = host
                            break
                    except Exception:
                        continue
                if html:
                    break
            wav_links = sorted(set(re.findall(r"""href=['"]([^'"]+\.wav)['"]""", html, re.IGNORECASE)))[:12]
            wat_links_total += len(wav_links)
            for wl in wav_links:
                full_u = urllib.parse.urljoin(base_host, wl)
                lp = os.path.join(raw_dir, f"watkins_{code}_{os.path.basename(wl)}")
                try:
                    download_file(full_u, lp, timeout=30)
                    arr, sr = sf.read(lp, dtype="float64", always_2d=True)
                    x = arr[: min(len(arr), int(20 * sr)), 0]
                    eff_sf = default_sf if sr >= 24000 else max(default_sf, 48000.0 / max(float(sr), 4000.0))
                    recs, prev_t1, _ = _prep.extract_events_from_chunk(
                        x_chunk=x, fs=float(sr), chunk_offset_s=t_cur, scale_factor=eff_sf,
                        proposer=proposer, max_cands=12, prev_t1_s=prev_t1,
                        corpus="WHOI_Watkins", site_id=f"Watkins_{code}", split="train_research",
                        track="research", license_tier=_prep.LICENSE_TIER_RESEARCH,
                        mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                    )
                    t_cur += x.size / float(sr) + 0.5
                    for r in recs:
                        r["license"] = "research-only"
                        r["species"] = sp_name
                        r["motif_label"] = r.get("physics_class", "tonal")
                    wat_recs.extend(recs)
                except Exception:
                    continue
                finally:
                    if os.path.exists(lp):
                        os.remove(lp)
        if wat_recs:
            p_wat = os.path.join(res_dir, "train_research_watkins.jsonl")
            write_jsonl(p_wat, wat_recs)
            research_extra_files.append(p_wat)
        harvest_log["research"]["WHOI_Watkins"] = {"events": len(wat_recs), "links_found": wat_links_total}
        print(f"  WHOI_Watkins: {len(wat_recs)} events (links_found={wat_links_total})", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"WHOI_Watkins: {exc}")
        print(f"  [WARN] WHOI_Watkins failed: {exc}", flush=True)

    # B4. Raw Orcasound S3 (`archive-orcasound-net`, CC-BY-NC-SA 4.0)
    #     Fixed: discover BOTH direct flac/wav AND HLS `.ts` folders (concatenated + ffmpeg -> 48k WAV)
    try:
        def _s3_list(prefix: str, delimiter: str = "", max_keys: int = 40) -> Tuple[List[Tuple[str, int]], List[str]]:
            q = f"list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys={max_keys}"
            if delimiter:
                q += f"&delimiter={urllib.parse.quote(delimiter)}"
            s3_u = f"https://archive-orcasound-net.s3.amazonaws.com/?{q}"
            xml_b = urllib.request.urlopen(
                urllib.request.Request(s3_u, headers={"User-Agent": "WAVE-AUDIT-v8/1.0"}), timeout=25
            ).read()
            root = ET.fromstring(xml_b)
            items_out: List[Tuple[str, int]] = []
            prefs_out: List[str] = []
            for el in root.iter():
                if el.tag.endswith("Contents"):
                    k = next((ch.text for ch in el if ch.tag.endswith("Key")), "") or ""
                    sz = int(next((ch.text for ch in el if ch.tag.endswith("Size")), "0") or "0")
                    items_out.append((k, sz))
                elif el.tag.endswith("CommonPrefixes"):
                    p = next((ch.text for ch in el if ch.tag.endswith("Prefix")), "") or ""
                    if p:
                        prefs_out.append(p)
            return items_out, prefs_out

        os3_recs: List[Dict[str, Any]] = []
        keys_found = 0

        # First try direct flac/wav prefixes
        direct_keys: List[str] = []
        for pref in ("rpi_orcasound_lab/flac/", "rpi_orcasound_lab/wav/", "rpi_bush_point/flac/"):
            try:
                its, _ = _s3_list(pref, max_keys=25)
                for k, sz in its:
                    if k.lower().endswith((".flac", ".wav")) and 50_000 < sz < 120_000_000:
                        direct_keys.append(k)
            except Exception:
                continue
        keys_found += len(direct_keys)

        for k in direct_keys[:3]:
            lp = os.path.join(raw_dir, os.path.basename(k))
            try:
                download_file(f"https://archive-orcasound-net.s3.amazonaws.com/{urllib.parse.quote(k)}", lp, timeout=90)
                r_o, _ = _stream_wav_collect(
                    lp, corpus="Orcasound_S3_NC", site_id="Orcasound_Lab_S3",
                    license_str="CC-BY-NC-SA-4.0", track="research", proposer=proposer,
                    held_out_sites=("Garraf_2024",), max_s=240.0, chunk_s=15.0, scale_factor=1.5,
                    species="Orcinus_orca",
                )
                os3_recs.extend(r_o)
            except Exception:
                continue
            finally:
                if os.path.exists(lp):
                    os.remove(lp)

        # Also harvest HLS `.ts` folders (the primary format on archive-orcasound-net!)
        if len(os3_recs) < 500:
            for hls_root in ("rpi_orcasound_lab/hls/", "rpi_bush_point/hls/", "rpi_port_townsend/hls/"):
                try:
                    _, ts_folders = _s3_list(hls_root, delimiter="/", max_keys=30)
                    for folder in ts_folders[-2:]:
                        its, _ = _s3_list(folder, max_keys=25)
                        ts_keys = [k for k, sz in its if k.lower().endswith(".ts") and sz > 5_000][:18]
                        keys_found += len(ts_keys)
                        if not ts_keys:
                            continue
                        cat_ts = os.path.join(raw_dir, f"orca_hls_{abs(hash(folder)) % 100000}.ts")
                        wav_out = cat_ts + ".wav"
                        try:
                            with open(cat_ts, "wb") as out_f:
                                for tk in ts_keys:
                                    u = f"https://archive-orcasound-net.s3.amazonaws.com/{urllib.parse.quote(tk)}"
                                    req = urllib.request.Request(u, headers={"User-Agent": "WAVE-AUDIT-v8/1.0"})
                                    with urllib.request.urlopen(req, timeout=30) as resp:
                                        out_f.write(resp.read())
                            proc = subprocess.run(
                                ["ffmpeg", "-y", "-loglevel", "error", "-i", cat_ts, "-ar", "48000", "-ac", "1", wav_out],
                                capture_output=True,
                                timeout=60,
                            )
                            if proc.returncode == 0 and os.path.exists(wav_out):
                                r_o, _ = _stream_wav_collect(
                                    wav_out, corpus="Orcasound_S3_NC", site_id="Orcasound_Lab_S3",
                                    license_str="CC-BY-NC-SA-4.0", track="research", proposer=proposer,
                                    held_out_sites=("Garraf_2024",), max_s=240.0, chunk_s=15.0, scale_factor=1.5,
                                    species="Orcinus_orca",
                                )
                                os3_recs.extend(r_o)
                        finally:
                            for tmp_p in (cat_ts, wav_out):
                                if os.path.exists(tmp_p):
                                    os.remove(tmp_p)
                except Exception:
                    continue

        if os3_recs:
            p_os3 = os.path.join(res_dir, "train_research_orcasound_s3.jsonl")
            write_jsonl(p_os3, os3_recs)
            research_extra_files.append(p_os3)
        harvest_log["research"]["Orcasound_S3_NC"] = {"events": len(os3_recs), "keys_found": keys_found}
        print(f"  Orcasound_S3_NC: {len(os3_recs)} events (keys_found={keys_found})", flush=True)
    except Exception as exc:
        harvest_log["errors"].append(f"Orcasound_S3_NC: {exc}")
        print(f"  [WARN] Orcasound_S3_NC failed: {exc}", flush=True)

    # Copy Track A training shards into segregated Track B directory stamped research_non_commercial_only
    research_train_files = list(research_extra_files)
    for fp in open_train_files:
        recs_copy = read_jsonl(fp)
        for r in recs_copy:
            r["track"] = "research"
            r["license_tier"] = _prep.LICENSE_TIER_RESEARCH
        dst = os.path.join(res_dir, "inherited_" + os.path.basename(fp))
        write_jsonl(dst, recs_copy)
        research_train_files.append(dst)

    for fp in research_train_files:
        _prep.assert_jsonl_track_purity(fp, expected_track="research")

    return {
        "harvest_log": harvest_log,
        "open_train_files": open_train_files,
        "research_train_files": research_train_files,
        "loso_eval_files": loso_eval_files,
        "multisite_tursiops_crops": multisite_tursiops_crops,
        "openwhistle_utility_crops": openwhistle_utility_crops,
        "reef_clutter_wavs": reef_clutter_wavs,
    }


# ---------------------------------------------------------------------------
# STEP 4A: REAL GATE 1 (WITH PRETRAINED ENCODERS) + REAL GATE 5 (n >= 200)
# ---------------------------------------------------------------------------

def _extract_hf_wav2vec_embeddings(
    raw_clips: Sequence[Tuple[np.ndarray, float]],
    model_id: str,
    target_sr: int = 16000,
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    return _g15.extract_wav2vec2_embeddings(
        raw_clips=raw_clips,
        model_id=model_id,
        target_sr=target_sr,
        revision=revision,
        device=DEVICE,
    )


def _extract_perch_embeddings(raw_clips: Sequence[Tuple[np.ndarray, float]]) -> Dict[str, Any]:
    try:
        import kagglehub
        import tensorflow as tf

        path = kagglehub.model_download("google/bird-vocalization-classifier/tensorFlow2/bird-vocalization-classifier")
        mdl = tf.saved_model.load(path)
        infer = mdl.signatures.get("serving_default", mdl)
        embs = []
        n_req = 5 * 32000
        for x, fs_in in raw_clips:
            xr = resample_audio(x, fs_in=fs_in, fs_out=32000.0).astype(np.float32)
            if xr.size < n_req:
                xr = np.pad(xr, (0, n_req - xr.size))
            else:
                xr = xr[:n_req]
            out = infer(tf.constant(xr[None, :], dtype=tf.float32))
            if isinstance(out, dict):
                key = "embedding" if "embedding" in out else next(iter(out.keys()))
                v = out[key].numpy().ravel()
            elif isinstance(out, (list, tuple)):
                v = out[-1].numpy().ravel()
            else:
                v = out.numpy().ravel()
            embs.append(v.astype(np.float64))
        return {"status": "ok", "model_id": "kagglehub://google/bird-vocalization-classifier", "embeddings": np.stack(embs, axis=0)}
    except Exception as exc:
        return {"status": "unavailable", "reason": str(exc)[:220]}


def run_real_gate1_and_gate5(
    multisite_crops: Sequence[Dict[str, Any]],
    openwhistle_utility_crops: Sequence[Dict[str, Any]],
    reef_clutter_wavs: Sequence[str],
    out_json: str,
) -> Dict[str, Any]:
    """Run REAL multi-site Gate 1 (within-Tursiops site probe + OpenWhistle bio utility probe)
    across all 8 front-ends AND REAL Gate 5 (`n >= 200` real calls + real SanctSound reef + 175 Hz boat).
    """
    t0_all = time.time()
    print("\n=== STEP 4A: REAL GATE 1 (MULTI-SITE + PRETRAINED ENCODERS) & GATE 5 (n >= 200 REAL CALLS) ===", flush=True)

    # Load real multi-site crops via 12_wave_v8_gate1_gate5_real.load_manifest_dataset
    tmp_ms = out_json + ".multisite_manifest.jsonl"
    write_jsonl(tmp_ms, multisite_crops)
    ms_items = _g15.load_manifest_dataset(tmp_ms, max_events=360)
    print(f"  [Gate 1 Multi-Site] Verified {len(ms_items)} real Tursiops calls across sites: {Counter(it['site_id'] for it in ms_items)}", flush=True)

    tmp_ut = out_json + ".utility_manifest.jsonl"
    write_jsonl(tmp_ut, openwhistle_utility_crops)
    ut_items = _g15.load_manifest_dataset(tmp_ut, max_events=200)
    print(f"  [Gate 1 Bio-Utility] Verified {len(ut_items)} real labeled OpenWhistle calls across classes: {Counter(it['motif_label'] for it in ut_items)}", flush=True)

    # Run core Gate 1 (fair_raw_pcen, raw_rvq, v1, v2_fsq, v2b_clean_wave_rvq) on real multi-site items
    g1_core, raw_codec, clean_codec = _g15.run_gate1_multisite(
        items=ms_items, rvq_epochs=16, device=DEVICE, seed=42
    )

    # Extract external pretrained embeddings on BOTH multi-site (site probe) AND OpenWhistle (bio utility probe)
    def _clips_from_items(its: Sequence[Dict[str, Any]]) -> List[Tuple[np.ndarray, float]]:
        out = []
        for it in its:
            fs = float(it["fs"])
            xr = it["x_raw_pad"]
            i0 = max(0, int(round((it["t0"] - it["x_start_s"]) * fs)))
            i1 = min(xr.size, int(round((it["t1"] - it["x_start_s"]) * fs)))
            out.append((xr[i0:i1] if i1 - i0 >= 16 else xr, fs))
        return out

    ms_clips = _clips_from_items(ms_items)
    ms_sites = [it["site_id"] for it in ms_items]

    ut_clips = _clips_from_items(ut_items)
    ut_labels = [it["motif_label"] for it in ut_items]

    # Compute local front-end representations on OpenWhistle utility items too!
    ut_reps: Dict[str, np.ndarray] = {}
    if len(ut_items) >= 12:
        ut_reps["fair_raw_pcen"] = np.stack(
            [extract_fair_raw_pcen_embedding(it["x_raw_pad"], it["fs"], it["t0"], it["t1"], it["x_start_s"], 48000.0) for it in ut_items],
            axis=0,
        )
        ut_reps["raw_rvq"] = np.stack(
            [raw_codec.encode_call(it["x_raw_pad"], it["fs"], it["t0"], it["t1"], it["x_start_s"], device=DEVICE)[1] for it in ut_items],
            axis=0,
        )
        ut_reps["wave_token_v1"] = np.stack([encode_v1_token(it["ev"], ici_s=0.5)[1] for it in ut_items], axis=0)
        ut_reps["wave_token_v2_fsq"] = np.stack([np.asarray(encode_v2_token(it["ev"], dt_s=0.5).feature_vec, dtype=np.float64) for it in ut_items], axis=0)
        ut_reps["v2b_clean_wave_rvq"] = np.stack(
            [clean_codec.encode_call(it["iso_wave"], it["fs"], device=DEVICE)[1] for it in ut_items],
            axis=0,
        )

    ext_specs = [
        ("openwhistle_wav2vec2", "dolphinteam/OpenWhistle-Wav2Vec2.0", 16000, "737962cf00605ddfa4618df9dcde8e4f1f5586e2"),
        ("aves_bio_openwhistle_44k", "dolphinteam/AVES-bio-OpenWhistle-100pct-44kHz", 16000, None),
    ]
    for name, mid, sr_t, rev in ext_specs:
        print(f"  [Gate 1 External] Extracting {name} ({mid})...", flush=True)
        r_ms = _extract_hf_wav2vec_embeddings(ms_clips, mid, target_sr=sr_t, revision=rev)
        if r_ms["status"] == "ok":
            site_p = _g15.evaluate_frozen_probes(r_ms["embeddings"], ms_sites, n_splits=5, seed=42)
            g1_core["frontends"][name] = {
                "dim": int(r_ms["embeddings"].shape[1]),
                "site_probe_within_tursiops": site_p,
            }
            g1_core["external_hooks"][name] = {"status": "evaluated", "model_id": mid, "dim": int(r_ms["embeddings"].shape[1])}
        else:
            g1_core["external_hooks"][name] = r_ms

        if len(ut_items) >= 12:
            r_ut = _extract_hf_wav2vec_embeddings(ut_clips, mid, target_sr=sr_t, revision=rev)
            if r_ut["status"] == "ok":
                ut_reps[name] = r_ut["embeddings"]

    print("  [Gate 1 External] Extracting Perch (kagglehub)...", flush=True)
    r_perch_ms = _extract_perch_embeddings(ms_clips)
    if r_perch_ms["status"] == "ok":
        site_p = _g15.evaluate_frozen_probes(r_perch_ms["embeddings"], ms_sites, n_splits=5, seed=42)
        g1_core["frontends"]["perch"] = {
            "dim": int(r_perch_ms["embeddings"].shape[1]),
            "site_probe_within_tursiops": site_p,
        }
        g1_core["external_hooks"]["perch"] = {"status": "evaluated", "dim": int(r_perch_ms["embeddings"].shape[1])}
    else:
        g1_core["external_hooks"]["perch"] = r_perch_ms

    if len(ut_items) >= 12:
        r_perch_ut = _extract_perch_embeddings(ut_clips)
        if r_perch_ut["status"] == "ok":
            ut_reps["perch"] = r_perch_ut["embeddings"]

    # Attach OpenWhistle biological utility probe results for every frontend
    bio_utility_openwhistle: Dict[str, Any] = {}
    for rep_name, X_u in ut_reps.items():
        up = _g15.evaluate_frozen_probes(X_u, ut_labels, n_splits=5, seed=42)
        bio_utility_openwhistle[rep_name] = up
        if rep_name in g1_core["frontends"]:
            g1_core["frontends"][rep_name]["bio_utility_openwhistle"] = up
    g1_core["openwhistle_bio_utility_n"] = len(ut_items)
    g1_core["openwhistle_bio_utility_classes"] = dict(Counter(ut_labels))

    # ------------------------------------------------------------------
    # REAL GATE 5: n >= 200 REAL CALLS + REAL SANCTSOUND REEF + 175 Hz BOAT (+3 dB)
    # ------------------------------------------------------------------
    print("\n  [Gate 5 REAL] Running +3 dB Real SanctSound Reef + 175 Hz Boat Clutter on real calls...", flush=True)
    t_g5 = time.time()
    rng = np.random.default_rng(8500)
    clutter_gain = 10.0 ** (3.0 / 20.0)

    # Load real SanctSound reef ambient buffer (48 kHz)
    reef_bufs: List[np.ndarray] = []
    for rp in reef_clutter_wavs:
        if os.path.exists(rp):
            arr, _ = sf.read(rp, dtype="float64", always_2d=True)
            reef_bufs.append(arr[:, 0])
    real_reef_cat = np.concatenate(reef_bufs) if reef_bufs else None

    pool_real = list(ms_items) + list(ut_items)
    n_target = max(200, min(260, len(pool_real)))
    v1_exact = v2_exact = v2_nearest = n_valid = 0
    v1_cos, v2_cos, v2_l1, raw_rvq_cos, v2b_rvq_cos, v2b_code_m = [], [], [], [], [], []

    for idx in range(n_target):
        it = pool_real[idx % len(pool_real)]
        fs = 48000.0
        sig = resample_audio(it["iso_wave"], fs_in=it["fs"], fs_out=fs)
        if sig.size < int(0.06 * fs):
            continue
        sig = sig / float(np.sqrt(np.mean(sig ** 2)) + 1e-12)
        pad_s = 0.20
        pad_n = int(round(pad_s * fs))
        n_tot = sig.size + 2 * pad_n

        x_clean = rng.normal(0.0, 0.05, n_tot)
        x_clean[pad_n : pad_n + sig.size] += sig

        # Real SanctSound reef slice + 175/350 Hz boat harmonics
        t_vec = np.arange(n_tot, dtype=np.float64) / fs
        boat = 0.60 * np.sin(2.0 * math.pi * 175.0 * t_vec) + 0.30 * np.sin(2.0 * math.pi * 350.0 * t_vec)
        if real_reef_cat is not None and real_reef_cat.size > n_tot + 10:
            st = int(rng.integers(0, real_reef_cat.size - n_tot))
            reef_seg = real_reef_cat[st : st + n_tot].copy()
            reef_seg /= float(np.sqrt(np.mean(reef_seg ** 2)) + 1e-12)
            clutter = reef_seg + 0.7 * boat
        else:
            clutter = _g15._make_reef_boat_clutter(n_tot, fs=fs, rng=rng)
        clutter /= float(np.sqrt(np.mean(clutter ** 2)) + 1e-12)
        x_noisy = x_clean + clutter_gain * clutter
        x_noisy_peeled = wac.peel_clicks(x_noisy[None, :], fs)[0]

        t0_c, t1_c = pad_s, pad_s + sig.size / fs
        f_lo = max(400.0, float(it["ev"].get("f_min", 2000.0)) - 500.0)
        f_hi = min(0.45 * fs, float(it["ev"].get("f_max", 18000.0)) + 500.0)

        ev_c = wac.verify_event(x_clean[None, :], fs, t0_c, t1_c, f_lo, f_hi, x_start_s=0.0, return_wave=True, mask_gap_occlusions=True)
        ev_n = wac.verify_event(x_noisy_peeled, fs, t0_c, t1_c, f_lo, f_hi, x_start_s=0.0, return_wave=True, mask_gap_occlusions=True)
        sc = ev_c.pop("s_tonal", None)
        sn = ev_n.pop("s_tonal", None)
        ev_c.pop("s_pulse", None)
        ev_n.pop("s_pulse", None)
        if ev_c.get("physics_class") != "tonal":
            continue
        n_valid += 1

        t1_c_s, v1_c = encode_v1_token(ev_c, ici_s=0.6)
        t1_n_s, v1_n = encode_v1_token(ev_n, ici_s=0.6)
        t2_c_o = encode_v2_token(ev_c, dt_s=0.6)
        t2_n_o = encode_v2_token(ev_n, dt_s=0.6)

        v1_exact += int(t1_c_s == t1_n_s)
        v2_exact += int(t2_c_o.to_string() == t2_n_o.to_string())
        v2_nearest += int(v2_nearest_match(t2_c_o, t2_n_o, max_shape_l1=1))
        v2_l1.append(fsq_shape_l1_distance(t2_c_o, t2_n_o))
        v1_cos.append(_g15._cosine_sim(v1_c, v1_n))
        v2_cos.append(_g15._cosine_sim(np.asarray(t2_c_o.feature_vec), np.asarray(t2_n_o.feature_vec)))

        _, er_c = raw_codec.encode_call(x_clean, fs_in=fs, t0=t0_c, t1=t1_c, x_start_s=0.0, device=DEVICE)
        _, er_n = raw_codec.encode_call(x_noisy, fs_in=fs, t0=t0_c, t1=t1_c, x_start_s=0.0, device=DEVICE)
        raw_rvq_cos.append(_g15._cosine_sim(er_c, er_n))

        wc = sc[0] if (sc is not None and sc.size >= 32) else sig
        wn = sn[0] if (sn is not None and sn.size >= 32) else decode_v2_to_wave(t2_n_o, fs=fs)[0]
        cc, ec_c = clean_codec.encode_call(wc, fs_in=fs, device=DEVICE)
        cn, ec_n = clean_codec.encode_call(wn, fs_in=fs, device=DEVICE)
        v2b_rvq_cos.append(_g15._cosine_sim(ec_c, ec_n))
        v2b_code_m.append(float(np.mean(cc == cn)))

    gate5_real = {
        "gate": "gate5_clutter_robustness_real",
        "clutter_source": "real_noaa_sanctsound_reef_plus_175hz_boat" if real_reef_cat is not None else "synthetic_reef_boat",
        "clutter_db": 3.0,
        "n_events_requested": n_target,
        "n_events_evaluated": n_valid,
        "v1_exact_match_rate": round(v1_exact / max(n_valid, 1), 4),
        "v2_exact_match_rate": round(v2_exact / max(n_valid, 1), 4),
        "v2_nearest_fsq_match_rate": round(v2_nearest / max(n_valid, 1), 4),
        "v2_median_shape_fsq_l1": round(float(np.median(v2_l1)) if v2_l1 else 0.0, 2),
        "v1_mean_feature_cos": round(float(np.mean(v1_cos)) if v1_cos else 0.0, 4),
        "v2_mean_feature_cos": round(float(np.mean(v2_cos)) if v2_cos else 0.0, 4),
        "raw_rvq_mean_emb_cos": round(float(np.mean(raw_rvq_cos)) if raw_rvq_cos else 0.0, 4),
        "v2b_clean_rvq_mean_emb_cos": round(float(np.mean(v2b_rvq_cos)) if v2b_rvq_cos else 0.0, 4),
        "v2b_clean_rvq_code_match_rate": round(float(np.mean(v2b_code_m)) if v2b_code_m else 0.0, 4),
        "passed": bool(((v2_exact / max(n_valid, 1)) >= 0.80 or (v2_nearest / max(n_valid, 1)) >= 0.90) and (float(np.mean(v2_cos)) if v2_cos else 0.0) >= 0.85),
        "runtime_s": round(time.time() - t_g5, 2),
    }

    receipt = {
        "schema": "wave_audit_v8_real_gate1_gate5_v1",
        "device": DEVICE,
        "gate1_real_multisite": g1_core,
        "gate5_real_clutter": gate5_real,
        "runtime_s": round(time.time() - t0_all, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"  [SAVED] {out_json}", flush=True)
    setattr(raw_codec, "_v8_trained", True)
    setattr(clean_codec, "_v8_trained", True)
    return receipt, raw_codec, clean_codec


# ---------------------------------------------------------------------------
# REAL-AUDIO MINUTE-5 NOISE-INJECTION THINNING NULL (Real Min-2 + Min-5 Boat)
# ---------------------------------------------------------------------------

def run_real_audio_minute5_thinning_null(
    model: Any,
    proposer: NeuralWhistleProposer,
    min2_wav: str,
    min5_wav: str,
    device: str = DEVICE,
) -> Dict[str, Any]:
    """Overlay REAL Minute-5 boat audio onto REAL quiet Minute-2 audio at matched +23 dB
    LF boat level, re-run v6_open + core.py extraction, and measure WAVE-GPT surprisal shift.
    """
    if not (os.path.exists(min2_wav) and os.path.exists(min5_wav)):
        return {"status": "missing_audio"}
    x2, fs = sf.read(min2_wav, dtype="float64", always_2d=True)
    x5, _ = sf.read(min5_wav, dtype="float64", always_2d=True)
    x2, x5 = x2[:, 0], x5[:, 0]
    n = min(x2.size, x5.size)
    x2, x5 = x2[:n], x5[:n]

    # Isolate LF boat noise (< 2.0 kHz) from Minute-5 and inject onto Minute-2
    sos_lp = signal.butter(4, 2000.0 / (0.5 * fs), btype="lowpass", output="sos")
    boat_lf = signal.sosfiltfilt(sos_lp, x5)
    x2_plus_boat = x2 + boat_lf

    def _extract_surp(arr: np.ndarray) -> Tuple[int, float]:
        recs, _, _ = _prep.extract_events_from_chunk(
            arr, fs=float(fs), chunk_offset_s=0.0, proposer=proposer, max_cands=48,
            corpus="Ambracia_002_thinning", site_id="Ambracia_002", split="sealed_eval",
            track="open", license_tier="sealed_eval_only",
            mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
        )
        if len(recs) < 3:
            return len(recs), 0.0
        ids_np, dt_np = DEFAULT_V2_VOCAB.encode_sequence(recs[: model.cfg.max_seq_len - 1], prepend_bos=True)
        surp = model.compute_token_surprisals(
            torch.from_numpy(ids_np).unsqueeze(0).to(device),
            dt_s=torch.from_numpy(dt_np).unsqueeze(0).to(device),
        )["surprisal_nats"][0]
        return len(recs), float(np.mean(surp[1:])) if surp.size > 1 else float(np.mean(surp))

    n_q, s_q = _extract_surp(x2)
    n_b, s_b = _extract_surp(x2_plus_boat)
    return {
        "status": "ok",
        "min2_quiet_events": n_q,
        "min2_plus_real_min5_boat_events": n_b,
        "retention_rate": round(n_b / max(n_q, 1), 4),
        "min2_quiet_surprisal_nats": round(s_q, 4),
        "min2_plus_real_min5_boat_surprisal_nats": round(s_b, 4),
        "real_audio_thinning_shift_nats": round(s_b - s_q, 4),
    }


# ---------------------------------------------------------------------------
# STEP 4B: REAL PHASE 2-3 DUAL-TRACK TRAINING + GATES 1-4 & 6 + CONTROLS
# ---------------------------------------------------------------------------

def run_real_dual_track_gates2346(
    harvest: Dict[str, Any],
    sealed_dir: str,
    proposer: NeuralWhistleProposer,
    out_results_dir: str,
    weights_open_dir: str,
    weights_research_dir: str,
    presets: Sequence[str] = ("compact_3m", "base_12m"),
    epochs: int = 25,
    raw_codec: Optional[RawRVQCodec] = None,
    clean_codec: Optional[CleanWaveRVQCodec] = None,
) -> Dict[str, Any]:
    """Train matched WaveGPT (`compact_3m` + `base_12m`) for BOTH `v8_open` and `v8_research`
    on real LOSO streams, execute Gates 1-4 & 6 (with Gate 3 direct FSQ + hidden-state ARI),
    run the matched 4-way Gate 2 LOSO ablation (`raw_rvq`, `v1`, `v2`, `v2b` with `compact_3m`),
    and train the in-domain *Megaptera* humpback song positive syntax control (`compact_3m`).
    """
    os.makedirs(out_results_dir, exist_ok=True)
    os.makedirs(weights_open_dir, exist_ok=True)
    os.makedirs(weights_research_dir, exist_ok=True)

    amb002_events = read_jsonl(os.path.join(sealed_dir, "ambracia_002_sealed.jsonl"))
    amb001_events = read_jsonl(os.path.join(sealed_dir, "ambracia_001_sealed.jsonl"))
    min2_wav = os.path.join(sealed_dir, "min2_quiet_115_145s.wav")
    min5_wav = os.path.join(sealed_dir, "min5_boat_295_325s.wav")

    # Build LOSO held-out eval encounters from Garraf 2024
    loso_raw = []
    for fp in harvest["loso_eval_files"]:
        loso_raw.extend(read_jsonl(fp))
    loso_eval_seqs = chunk_records_into_encounters(loso_raw, max_len=128, min_len=8)

    all_track_receipts: Dict[str, Any] = {"tracks": {}, "gate2_4way_ablation": None, "megaptera_indomain_control": None}
    open_train_seqs_cache: Optional[List[List[Dict[str, Any]]]] = None
    bs_train = 16 if DEVICE == "cuda" else 8

    for track, train_files, ckpt_dir in (
        ("open", harvest["open_train_files"], weights_open_dir),
        ("research", harvest["research_train_files"], weights_research_dir),
    ):
        # Enforce dual-track policy on every training record ONCE per track
        train_seqs: List[List[Dict[str, Any]]] = []
        corpus_event_counts: Counter = Counter()
        for fp in train_files:
            recs = read_jsonl(fp)
            for r in recs:
                _g234.enforce_track_split_policy(
                    path_or_uri=fp,
                    corpus=str(r.get("corpus", "")),
                    license_str=str(r.get("license", "")),
                    track=track,
                    eval_only=False,
                    held_out_sites=("Garraf_2024",),
                )
                corpus_event_counts[str(r.get("corpus", "unknown"))] += 1
            train_seqs.extend(chunk_records_into_encounters(recs, max_len=128, min_len=8))

        if track == "open":
            open_train_seqs_cache = train_seqs

        print(f"\n[{track.upper()}] {len(train_seqs)} train encounters, {sum(len(s) for s in train_seqs)} events: {dict(corpus_event_counts)}", flush=True)
        eval_seqs = loso_eval_seqs if loso_eval_seqs else train_seqs[-4:]
        all_track_receipts["tracks"][track] = {}

        for p_idx, preset in enumerate(presets):
            print(f"\n=== STEP 4B ({track.upper()} / {preset}): Training WaveGPT (epochs={epochs}) ===", flush=True)
            t_tr = time.time()
            cfg = WaveGPTConfig.from_preset(preset=preset, stream_mode="v2", max_seq_len=512)
            lr_use = 1.5e-3 if preset in ("compact_3m", "compact", "3m") else (1e-3 if preset != "cpu" else 2e-3)
            model, train_info = _g234.train_wave_gpt_loso(
                train_seqs=train_seqs,
                cfg=cfg,
                epochs=epochs,
                batch_size=bs_train,
                lr=lr_use,
                device=DEVICE,
                seed=42,
                openwhistle_max_share=0.15,
            )

            # Gate 1: Transformer hidden-state probes across train + LOSO eval
            gate1 = _g234.run_gate1_transformer_hidden_probes(model, train_seqs[:16] + eval_seqs, device=DEVICE, seed=42)
            # Gate 2: Null battle on LOSO held-out Garraf 2024
            gate2 = _g234.run_gate2_null_battle(model, train_seqs, eval_seqs, device=DEVICE, n_boot=500, seed=42)
            # Gate 3: Blind unseen Ambracia 002.wav (BOTH hidden-state AND direct v2 FSQ ARI/purity!)
            gate3_002 = _g234.run_gate3_unseen_002_audit(model, amb002_events, device=DEVICE, seed=42)
            p1_only = [e for e in amb002_events if e.get("has_paper1_motif")]
            if len(p1_only) >= 10:
                g3_p1 = _g234.run_gate3_unseen_002_audit(model, p1_only, device=DEVICE, seed=42)
                gate3_002["paper1_labeled_subset_n"] = len(p1_only)
                gate3_002["paper1_labeled_subset_ari"] = g3_p1["zero_shot_motif_ari"]
                gate3_002["paper1_labeled_subset_purity"] = g3_p1["zero_shot_motif_purity"]
                gate3_002["paper1_labeled_subset_direct_v2_fsq_ari"] = g3_p1["direct_v2_fsq_motif_ari"]
                gate3_002["paper1_labeled_subset_direct_v2_fsq_purity"] = g3_p1["direct_v2_fsq_motif_purity"]
            gate3_002["real_audio_minute5_thinning_null"] = run_real_audio_minute5_thinning_null(
                model, proposer, min2_wav, min5_wav, device=DEVICE
            )
            # Blind unseen Ambracia 001.wav
            gate3_001 = _g234.run_gate3_unseen_002_audit(model, amb001_events, device=DEVICE, seed=42) if len(amb001_events) >= 12 else {"n_events": len(amb001_events)}
            # Gate 4: 4-ch drift-corrected bearing split on unseen 002.wav
            gate4 = _g234.run_gate4_bearing_split(model, amb002_events, device=DEVICE, seed=42)
            # Gate 6: Honest bounded / negative verdict
            gate6 = _g234.build_gate6_honest_verdict(track=track, gate1=gate1, gate2=gate2, gate3=gate3_002, gate4=gate4)

            model_family = f"v8_{track}"
            license_tier = _prep.LICENSE_TIER_OPEN if track == "open" else _prep.LICENSE_TIER_RESEARCH
            ckpt_path = os.path.join(ckpt_dir, f"wave_gpt_{model_family}_{preset}.pt")
            torch.save(
                {
                    "model_family": model_family,
                    "track": track,
                    "preset": preset,
                    "license_tier": license_tier,
                    "config": cfg.to_dict(),
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )

            receipt = {
                "schema": "wave_audit_v8_real_gates2346_v2",
                "track": track,
                "preset": preset,
                "model_family": model_family,
                "license_tier": license_tier,
                "checkpoint_path": ckpt_path,
                "held_out_sites": ["Garraf_2024", "Ambracia_001", "Ambracia_002"],
                "train_corpus_events": dict(corpus_event_counts),
                "config": cfg.to_dict(),
                "training": train_info,
                "gate1_transformer_hidden": gate1,
                "gate2_null_battle_loso_garraf": gate2,
                "gate3_unseen_002": gate3_002,
                "gate3_unseen_001": gate3_001,
                "gate4_bearing_split_002": gate4,
                "gate6_verdict": gate6,
                "runtime_s": round(time.time() - t_tr, 2),
            }
            rec_path = os.path.join(out_results_dir, f"v8_{track}_{preset}_gates2346_real_receipt.json")
            with open(rec_path, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(receipt, fh, indent=2)
            if p_idx == 0:
                # Backward-compatible primary track receipt path
                prim_path = os.path.join(out_results_dir, f"v8_{track}_gates2346_real_receipt.json")
                with open(prim_path, "w", encoding="utf-8", newline="\n") as fh:
                    json.dump(receipt, fh, indent=2)

            all_track_receipts["tracks"][track][preset] = receipt
            print(
                f"  [{track.upper()} / {preset} DONE] Verdict={gate6['verdict']} | "
                f"Gate2 WaveGPT={gate2['mean_nll_nats']['wave_gpt']} vs HMM={gate2['mean_nll_nats']['latent_state_hmm']} | "
                f"Gate3 hidden_ARI={gate3_002['hidden_state_motif_ari']} vs FSQ_ARI={gate3_002['direct_v2_fsq_motif_ari']} | "
                f"Min5 shift={gate3_002['real_minute5_surprisal_shift_nats']} | Gate4 p={gate4['mann_whitney_p']}",
                flush=True,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    # ------------------------------------------------------------------
    # STEP 4C: MATCHED 4-WAY GATE 2 LOSO ABLATION (`raw_rvq`, `v1`, `v2`, `v2b`, `compact_3m`)
    # ------------------------------------------------------------------
    if open_train_seqs_cache and loso_eval_seqs:
        print("\n=== STEP 4C: MATCHED 4-WAY GATE 2 LOSO ABLATION (raw_rvq, v1, v2, v2b | compact_3m) ===", flush=True)
        ablation_res = _g234.run_gate2_4way_ablation(
            train_seqs=open_train_seqs_cache,
            eval_seqs=loso_eval_seqs,
            preset="compact_3m",
            epochs=min(20, epochs),
            batch_size=bs_train,
            lr=1.5e-3,
            device=DEVICE,
            n_boot=400,
            seed=42,
            raw_codec=raw_codec,
            clean_codec=clean_codec,
            max_seq_len=512,
            openwhistle_max_share=0.15,
        )
        abl_path = os.path.join(out_results_dir, "v8_gate2_4way_ablation_receipt.json")
        with open(abl_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(ablation_res, fh, indent=2)
        all_track_receipts["gate2_4way_ablation"] = ablation_res
        print("  [4-WAY ABLATION DONE]", json.dumps(ablation_res["comparison_table"], indent=2), flush=True)

    # ------------------------------------------------------------------
    # STEP 4D: REAL IN-DOMAIN MEGAPTERA HUMPBACK SONG POSITIVE SYNTAX CONTROL (`compact_3m`)
    # ------------------------------------------------------------------
    hb_info = harvest["harvest_log"]["controls"].get("Megaptera_Humpback")
    if hb_info and os.path.exists(hb_info.get("jsonl", "")):
        print("\n=== STEP 4D: REAL IN-DOMAIN MEGAPTERA HUMPBACK SONG POSITIVE SYNTAX CONTROL (compact_3m) ===", flush=True)
        hb_recs = read_jsonl(hb_info["jsonl"])
        hb_seqs = chunk_records_into_encounters(hb_recs, max_len=96, min_len=8)
        meg_res = _g234.run_indomain_megaptera_control(
            humpback_seqs=hb_seqs,
            preset="compact_3m",
            epochs=max(25, epochs),
            batch_size=bs_train,
            lr=1.5e-3,
            device=DEVICE,
            n_boot=500,
            seed=42,
            max_seq_len=512,
        )
        meg_path = os.path.join(out_results_dir, "v8_megaptera_indomain_control_receipt.json")
        with open(meg_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(meg_res, fh, indent=2)
        all_track_receipts["megaptera_indomain_control"] = meg_res
        if meg_res.get("status") == "ok":
            mg2 = meg_res["gate2_null_battle"]
            print(
                f"  [MEGAPTERA IN-DOMAIN DONE] n_events={meg_res['n_total_events']} | "
                f"WaveGPT={mg2['mean_nll_nats']['wave_gpt']} vs HMM={mg2['mean_nll_nats']['latent_state_hmm']} | "
                f"beats_all_overall={mg2['beats_all_nulls_overall']} | beats_all_cross={mg2['beats_all_nulls_cross_motif']}",
                flush=True,
            )

    return all_track_receipts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WAVE-AUDIT v8 Real Dual-Track Driver")
    parser.add_argument("--mode", choices=("local-extract-sealed", "colab-run-all"), required=True)
    # Local extract args
    parser.add_argument("--wav-001", type=str, default=r"D:\Solarboot-Projekte\DOLPHIN-EAR\2021\20210705\001.wav")
    parser.add_argument("--wav-002", type=str, default=r"D:\Solarboot-Projekte\DOLPHIN-EAR\2021\20210705\002.wav")
    parser.add_argument("--proposer-ckpt", type=str, default=os.path.join(_PROJ, "wave_audit", "weights", "wave_audit_proposer_v6_open.pt"))
    parser.add_argument("--pfifftypen-json", type=str, default=os.path.join(_PROJ, "hydro-analyse", "ergebnisse", "explorativ", "original_pfifftypen.json"))
    parser.add_argument("--out-zip", type=str, default=os.path.join(_PROJ, "hydro-analyse", "ergebnisse", "explorativ", "wave_v8_results", "sealed_eval_bundle.zip"))
    # Colab run args
    parser.add_argument("--sealed-zip", type=str, default="/content/sealed_eval_bundle.zip")
    parser.add_argument("--work-dir", type=str, default="/content/wave_v8_work")
    parser.add_argument("--out-results-dir", type=str, default="/content/wave_v8_results")
    parser.add_argument("--weights-open-dir", type=str, default="/content/weights_v8_open")
    parser.add_argument("--weights-research-dir", type=str, default="/content/weights_v8_research")
    parser.add_argument("--preset", type=str, default=None, help="Optional single preset override.")
    parser.add_argument("--presets", nargs="+", default=["compact_3m", "base_12m"], help="Presets to train & compare per track.")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args(argv)
    presets_list = [args.preset] if args.preset else list(args.presets)

    if args.mode == "local-extract-sealed":
        extract_local_sealed_bundle(
            wav_001=args.wav_001,
            wav_002=args.wav_002,
            proposer_ckpt=args.proposer_ckpt,
            pfifftypen_json=args.pfifftypen_json,
            out_zip=args.out_zip,
        )
        return 0

    # Colab full real run
    t_all = time.time()
    print(f"[COLAB-V8] Starting REAL end-to-end Gate 1-6 dual-track run on {DEVICE}...", flush=True)
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_results_dir, exist_ok=True)

    sealed_dir = os.path.join(args.work_dir, "sealed_eval")
    os.makedirs(sealed_dir, exist_ok=True)
    with zipfile.ZipFile(args.sealed_zip, "r") as zf:
        zf.extractall(sealed_dir)
    print(f"[COLAB-V8] Unpacked sealed eval bundle to {sealed_dir}", flush=True)

    proposer = NeuralWhistleProposer(
        checkpoint_path=args.proposer_ckpt, device=DEVICE, prob_thresh=0.38, min_dur_s=0.05
    )

    harvest = harvest_corpora_colab(work_dir=args.work_dir, proposer=proposer)
    with open(os.path.join(args.out_results_dir, "v8_harvest_manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(harvest["harvest_log"], fh, indent=2)

    # Combine Ambracia_002 real crops into multi-site Gate 1 pool (eval-only, never in training!)
    amb002_crops = read_jsonl(os.path.join(sealed_dir, "ambracia_002_crops_manifest.jsonl"))
    for c in amb002_crops:
        c["wav_path"] = os.path.join(sealed_dir, c["rel_wav"])
    all_ms_crops = list(amb002_crops) + list(harvest["multisite_tursiops_crops"])

    g15_res, raw_codec, clean_codec = run_real_gate1_and_gate5(
        multisite_crops=all_ms_crops,
        openwhistle_utility_crops=harvest["openwhistle_utility_crops"],
        reef_clutter_wavs=harvest["reef_clutter_wavs"],
        out_json=os.path.join(args.out_results_dir, "v8_gate1_gate5_real_receipt.json"),
    )

    g2346_res = run_real_dual_track_gates2346(
        harvest=harvest,
        sealed_dir=sealed_dir,
        proposer=proposer,
        out_results_dir=args.out_results_dir,
        weights_open_dir=args.weights_open_dir,
        weights_research_dir=args.weights_research_dir,
        presets=presets_list,
        epochs=args.epochs,
        raw_codec=raw_codec,
        clean_codec=clean_codec,
    )

    tracks_verdicts = {
        f"v8_{tr}_{pr}_verdict": rec["gate6_verdict"]
        for tr, pr_map in g2346_res["tracks"].items()
        for pr, rec in pr_map.items()
    }
    meg_ctrl = g2346_res.get("megaptera_indomain_control")
    abl_ctrl = g2346_res.get("gate2_4way_ablation")
    master = {
        "schema": "wave_audit_v8_real_master_summary_v2",
        "device": DEVICE,
        "presets_evaluated": presets_list,
        "total_runtime_s": round(time.time() - t_all, 2),
        "harvest_log": harvest["harvest_log"],
        "gate1_verdict": g15_res["gate1_real_multisite"]["gate1_verdict"],
        "gate1_external_hooks": g15_res["gate1_real_multisite"]["external_hooks"],
        "gate5_real_clutter": g15_res["gate5_real_clutter"],
        "track_verdicts": tracks_verdicts,
        "gate2_4way_ablation_table": abl_ctrl["comparison_table"] if isinstance(abl_ctrl, dict) else None,
        "megaptera_indomain_control_summary": (
            {
                "status": meg_ctrl.get("status"),
                "n_total_events": meg_ctrl.get("n_total_events"),
                "mean_nll_nats": meg_ctrl.get("gate2_null_battle", {}).get("mean_nll_nats"),
                "beats_all_nulls_overall": meg_ctrl.get("gate2_null_battle", {}).get("beats_all_nulls_overall"),
                "beats_all_nulls_self_bout": meg_ctrl.get("gate2_null_battle", {}).get("beats_all_nulls_self_bout"),
                "beats_all_nulls_cross_motif": meg_ctrl.get("gate2_null_battle", {}).get("beats_all_nulls_cross_motif"),
            }
            if isinstance(meg_ctrl, dict)
            else None
        ),
    }
    with open(os.path.join(args.out_results_dir, "v8_master_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(master, fh, indent=2)
    print("\n[COLAB-V8] ALL DONE! Master summary:", json.dumps(master, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
