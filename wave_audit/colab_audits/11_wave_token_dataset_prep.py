#!/usr/bin/env python3
"""WAVE-AUDIT v8 Phase 0: Reproducible Streaming WAVE-Token v2 Dataset Prep & CPU Gate 5 Smoke Test.

Key guarantees:
  1. Strict `enforce_v8_split_policy()`:
       Apache-2.0 pretraining NEVER ingests Ambracia_001/002, NOAA DCLDE non-commercial,
       Watkins Marine Mammal Sound Database, or raw `archive-orcasound-net` CC-BY-NC-SA.
       Sealed evaluation corpora are allowed ONLY when `--eval-only` is explicitly set.
  2. Memory-bounded streaming extraction:
       Reads audio 1 chunk at a time via `soundfile.SoundFile`, runs a fast `v6_open`
       (or lightweight spectral) pre-gate to discard empty ocean chunks immediately,
       and invokes `wave_audit.core.verify_event` ONLY on active windows with sequential
       2-pass subtraction before encoding to JSONL `WAVE-Token v2` event streams.
  3. OpenWhistle downweighting & stratification hooks:
       Prevents 5 semi-captive dolphins in `OpenWhistle` (~180k whistles) from dominating
       wild cross-ocean `WAVE-GPT` pretraining priors.
  4. `--local-smoke` mode (CPU, zero downloads):
       Runs a self-contained Gate 5 (+3 dB reef + 175 Hz boat clutter) stress test comparing
       `WAVE-Token v1` hard bins vs `WAVE-Token v2` FSQ tokens through real `core.py`
       verification, plus Gate 1 resampled PCEN sample-rate invariance verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import wave_audit.core as wac
from wave_audit.wave_token_v2 import (
    WaveTokenV2,
    decode_v2_to_wave,
    encode_v1_token,
    encode_v2_token,
    extract_fair_raw_pcen_embedding,
    fsq_shape_l1_distance,
    track_click_trains_and_buzzes,
    v2_nearest_match,
)


# ---------------------------------------------------------------------------
# Strict v8 Split & License Policy Enforcement
# ---------------------------------------------------------------------------

class SplitPolicyViolation(ValueError):
    """Raised when an audio path, corpus, or license violates v8 zero-leakage / Apache-2.0 policy."""


# Own field recordings — ALWAYS sealed eval-only, NEVER pretraining!
AMBRACIA_SEALED_SUBSTRINGS: Tuple[str, ...] = (
    "ambracia_001",
    "ambracia_002",
    "aufnahme_2021-07-05",
    "/dolphin-ear/",
    "dolphin_ear",
)
# Exact basenames for own recordings (prevents false-blocking e.g. openwhistle/w001.wav)
AMBRACIA_SEALED_BASENAMES: Tuple[str, ...] = (
    "001.wav",
    "002.wav",
    "002 a.wav",
    "002_01.wav",
)

# Non-commercial / restricted corpora blocked from Apache-2.0 pretraining
NONCOMMERCIAL_OR_RESTRICTED_PATTERNS: Tuple[str, ...] = (
    # NOAA DCLDE non-commercial research datasets
    "dclde",
    "palmyra092007",
    "palmyra102006",
    "qx-tt-sci",
    "cc0704-ta15",
    # Watkins Marine Mammal Sound Database (non-commercial / WHOI terms)
    "watkins",
    "wmmsd",
    "whoi_watkins",
    # Raw Orcasound S3 archive (CC-BY-NC-SA 4.0 — strictly non-commercial!)
    "archive-orcasound-net",
    "archive.orcasound.net",
    "orcasound_nc",
)

RESTRICTED_LICENSE_TOKENS: Tuple[str, ...] = (
    "cc-by-nc",
    "by-nc",
    "nc-sa",
    "non-commercial",
    "noncommercial",
    "all-rights-reserved",
    "proprietary",
    "research-only",
)


VALID_TRACKS: Tuple[str, ...] = ("open", "research")
LICENSE_TIER_OPEN: str = "apache2_open"
LICENSE_TIER_RESEARCH: str = "research_non_commercial_only"


def enforce_v8_split_policy(
    path_or_uri: str,
    corpus: str = "",
    license_str: str = "",
    eval_only: bool = False,
    held_out_sites: Sequence[str] = (),
    track: str = "open",
) -> Dict[str, Any]:
    """Enforce v8 Dual-Track provenance & sealed-vault zero-leakage policy.

    Tracks:
      - `track="open"` (Apache-2.0 strict):
          Blocks Ambracia_001/002, NOAA DCLDE non-commercial, Watkins, raw
          `archive-orcasound-net` CC-BY-NC-SA, any non-commercial license, and LOSO
          `held_out_sites`. Stamps `license_tier = "apache2_open"`.
      - `track="research"` (Non-Apache-2.0 / Research-Only):
          Unlocks raw Orcasound S3 CC-BY-NC-SA, Watkins academic, and DCLDE research-tier
          delphinids, while STILL hard-blocking Ambracia_001/002 and LOSO `held_out_sites`
          when `eval_only=False`. Stamps `license_tier = "research_non_commercial_only"`
          on every record and manifest so it can NEVER mix into `v8_open`.

    When `eval_only=True`, returns split metadata tagged `"sealed_eval"` so callers
    can run blind evaluation without ever mixing outputs into training shards.
    """
    norm_track = str(track).strip().lower()
    if norm_track not in VALID_TRACKS:
        raise SplitPolicyViolation(f"Invalid track {track!r}; expected one of {VALID_TRACKS}")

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

    license_tier = LICENSE_TIER_OPEN if norm_track == "open" else LICENSE_TIER_RESEARCH

    if not eval_only:
        # BOTH tracks ALWAYS hard-block Ambracia_001/002 and LOSO held-out test sites!
        if is_ambracia:
            raise SplitPolicyViolation(
                f"BLOCKED (Ambracia sealed vault, track={norm_track}): {path_or_uri!r} cannot enter "
                f"v8 pretraining; use --eval-only for blind evaluation."
            )
        if matched_loso:
            raise SplitPolicyViolation(
                f"BLOCKED (LOSO held-out site {matched_loso}, track={norm_track}): {path_or_uri!r} "
                f"is reserved for Leave-One-Site-Out evaluation."
            )
        # Only track="open" blocks non-commercial research corpora (DCLDE / Watkins / archive-orcasound-net)
        if norm_track == "open":
            if is_restricted_src:
                raise SplitPolicyViolation(
                    f"BLOCKED (non-commercial / restricted corpus in open track): {path_or_uri!r} "
                    f"(corpus={corpus!r}) is excluded from Apache-2.0 pretraining "
                    f"(DCLDE / Watkins / archive-orcasound-net); use --track research."
                )
            if is_restricted_lic:
                raise SplitPolicyViolation(
                    f"BLOCKED (non-commercial license {license_str!r} in open track): {path_or_uri!r} "
                    f"cannot enter Apache-2.0 pretraining; use --track research."
                )
            return {
                "allowed": True,
                "track": "open",
                "license_tier": LICENSE_TIER_OPEN,
                "split": "train",
                "apache2_clean": True,
                "corpus": corpus or "unknown",
                "license": license_str or "unspecified",
            }

        # track == "research": non-commercial corpora unlocked, stamped strictly research_non_commercial_only
        return {
            "allowed": True,
            "track": "research",
            "license_tier": LICENSE_TIER_RESEARCH,
            "split": "train_research",
            "apache2_clean": False,
            "corpus": corpus or "unknown",
            "license": license_str or "research_non_commercial_only",
        }

    # Explicit --eval-only mode: permitted strictly for sealed evaluation
    return {
        "allowed": True,
        "track": norm_track,
        "license_tier": license_tier if norm_track == "research" else (
            LICENSE_TIER_OPEN if not (is_ambracia or is_restricted_src or is_restricted_lic) else LICENSE_TIER_RESEARCH
        ),
        "split": "sealed_eval",
        "apache2_clean": not (is_ambracia or is_restricted_src or is_restricted_lic),
        "corpus": corpus or "sealed_eval",
        "license": license_str or "eval_only",
    }


def assert_jsonl_track_purity(jsonl_path: str, expected_track: str = "open") -> Dict[str, Any]:
    """Audit a JSONL shard to guarantee zero cross-contamination between `open` and `research` tracks."""
    norm_track = str(expected_track).strip().lower()
    if norm_track not in VALID_TRACKS:
        raise SplitPolicyViolation(f"Invalid expected_track: {expected_track!r}")
    n_rows = 0
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            n_rows += 1
            tier = str(rec.get("license_tier", ""))
            r_track = str(rec.get("track", ""))
            if norm_track == "open":
                if tier == LICENSE_TIER_RESEARCH or r_track == "research":
                    raise SplitPolicyViolation(
                        f"TRACK CONTAMINATION at {jsonl_path}:{line_no}: research_non_commercial_only "
                        f"record found inside Apache-2.0 open shard!"
                    )
            else:
                if tier != LICENSE_TIER_RESEARCH:
                    raise SplitPolicyViolation(
                        f"MISSING RESEARCH STAMP at {jsonl_path}:{line_no}: expected "
                        f"license_tier={LICENSE_TIER_RESEARCH!r}, got {tier!r}"
                    )
    return {"jsonl_path": jsonl_path, "expected_track": norm_track, "n_rows_verified": n_rows, "pure": True}


# ---------------------------------------------------------------------------
# OpenWhistle Downweighting & Corpus Stratification Hooks
# ---------------------------------------------------------------------------

def compute_corpus_sampling_weights(
    corpus_counts: Dict[str, int],
    temperature: float = 0.5,
    openwhistle_max_share: float = 0.15,
) -> Dict[str, float]:
    """Compute temperature-scaled corpus sampling probabilities with a hard cap on
    `OpenWhistle` (5 semi-captive dolphins) so captive enclosure priors never dominate
    wild cross-ocean `WAVE-GPT` pretraining.
    """
    pos = {k: max(0, int(v)) for k, v in corpus_counts.items() if int(v) > 0}
    if not pos:
        return {}
    if len(pos) == 1:
        only_k = next(iter(pos))
        return {only_k: 1.0}

    alpha = float(np.clip(temperature, 0.05, 1.0))
    raw = {k: float(v) ** alpha for k, v in pos.items()}
    tot = sum(raw.values())
    weights = {k: w / tot for k, w in raw.items()}

    # Enforce hard cap on any OpenWhistle corpus key
    ow_keys = [k for k in weights if "openwhistle" in k.lower()]
    other_keys = [k for k in weights if k not in ow_keys]
    if ow_keys and other_keys:
        ow_sum = sum(weights[k] for k in ow_keys)
        if ow_sum > openwhistle_max_share:
            scale_ow = openwhistle_max_share / max(ow_sum, 1e-12)
            for k in ow_keys:
                weights[k] *= scale_ow
            rem_target = 1.0 - sum(weights[k] for k in ow_keys)
            other_sum = sum(weights[k] for k in other_keys)
            for k in other_keys:
                weights[k] = weights[k] / max(other_sum, 1e-12) * rem_target

    # Final exact normalization
    s_all = sum(weights.values())
    return {k: w / max(s_all, 1e-12) for k, w in weights.items()}


def attach_stratified_weights(
    records: List[Dict[str, Any]],
    temperature: float = 0.5,
    openwhistle_max_share: float = 0.15,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Attach per-record `sample_weight` based on corpus stratification + OpenWhistle cap."""
    counts = Counter(str(r.get("corpus", "unknown")) for r in records)
    corpus_w = compute_corpus_sampling_weights(
        dict(counts), temperature=temperature, openwhistle_max_share=openwhistle_max_share
    )
    out: List[Dict[str, Any]] = []
    for r in records:
        c = str(r.get("corpus", "unknown"))
        n_c = max(1, counts[c])
        rec = dict(r)
        rec["sample_weight"] = round(float(corpus_w.get(c, 0.0) / n_c), 8)
        out.append(rec)
    return out, corpus_w


# ---------------------------------------------------------------------------
# Fast Pre-Gate & Streaming Chunk Extractor (1 Chunk in RAM at a Time)
# ---------------------------------------------------------------------------

def _fast_spectral_pregate(
    x_chunk: np.ndarray,
    fs: float,
    min_prominence_db: float = 7.5,
    fmin: float = 400.0,
    fmax: Optional[float] = None,
) -> bool:
    """Ultra-fast O(N log N) CPU pre-gate to discard empty ocean/silence chunks
    when neural proposer `v6_open` is not loaded.
    """
    arr = np.asarray(x_chunk, dtype=np.float64).ravel()
    if arr.size < 256:
        return False
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 1e-7:
        return False
    nperseg = min(512, max(128, arr.size // 4))
    f, _, Z = signal.stft(arr, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    fmax_eff = min(fmax if fmax is not None else 42000.0, 0.45 * fs)
    sel = (f >= fmin) & (f <= fmax_eff)
    if not np.any(sel):
        return False
    P = np.abs(Z[sel]) ** 2 + 1e-24
    P_db = 10.0 * np.log10(P)
    # Local frequency-axis background floor
    bg = np.median(P_db, axis=1, keepdims=True)
    excess = P_db - bg
    # Subtract broadband column median so pure clicks/shrimp don't pass tonal pre-gate alone
    col_med = np.maximum(np.median(excess, axis=0, keepdims=True), 0.0)
    tonal_excess = excess - col_med
    return bool(float(np.percentile(tonal_excess, 99.5)) >= min_prominence_db)


def extract_events_from_chunk(
    x_chunk: np.ndarray,
    fs: float,
    chunk_offset_s: float = 0.0,
    scale_factor: float = 1.0,
    proposer: Any = None,
    max_cands: int = 32,
    prev_t1_s: Optional[float] = None,
    corpus: str = "unknown",
    site_id: str = "unknown",
    split: str = "train",
    track: str = "open",
    license_tier: str = LICENSE_TIER_OPEN,
    mask_gap_occlusions: bool = True,
    return_all_waves: bool = True,
    track_clicks_buzzes: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[float], bool]:
    """Process a single audio chunk in RAM:
      1. Fast pre-gate (discard silent/empty ocean chunks immediately).
      2. On active chunks -> `notch_stationary_lines` + high-rate `peel_clicks`
         (refractory_ms=1.0, max_clicks_per_s=800.0 so ICI < 15 ms terminal buzzes
         are never clipped!) + click-train / terminal-buzz tracking.
      3. Sequential 2-pass `core.verify_event(..., mask_gap_occlusions=True, return_all_waves=True)`
         subtracting verified `s_tonal` / `s_pulse` / `s_impulse` waves between calls.
      4. Merge whistles + burst pulses + click trains + terminal buzzes chronologically,
         encode into `WAVE-Token v2`, and stamp `track` + `license_tier`.
    """
    arr = np.asarray(x_chunk, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, 0] if arr.shape[0] > arr.shape[1] else arr[0]
    arr = arr.ravel()
    if arr.size < 256:
        return [], prev_t1_s, True

    # Ultra-fast silence guard before any DSP
    rms_all = float(np.sqrt(np.mean(arr ** 2)))
    if rms_all < 1e-7:
        return [], prev_t1_s, True

    fs_v = float(fs) * float(scale_factor)
    xm = arr[None, :].copy()

    # Step 1: Fast tonal pre-gate + high-rate click peeling for click-train/buzz tracking
    tonal_active = True if proposer is not None else _fast_spectral_pregate(arr, fs_v)
    clk_events: List[Dict[str, Any]] = []
    click_buzz_events: List[Dict[str, Any]] = []

    if track_clicks_buzzes and fs_v >= 28000.0:
        x_clk_peeled, _, clk_events = wac.peel_clicks(
            xm, fs_v, refractory_ms=1.0, max_clicks_per_s=800.0
        )
        click_buzz_events = track_click_trains_and_buzzes(
            clk_events,
            chunk_offset_s=chunk_offset_s,
            scale_factor=scale_factor,
            buzz_ici_ms=15.0,
            default_f_peak_hz=min(32000.0, 0.35 * fs),
        )
    else:
        x_clk_peeled = xm

    if not tonal_active and not click_buzz_events:
        return [], prev_t1_s, True

    # Step 2: Background line notching & proposal on active chunks
    cands: List[Dict[str, Any]] = []
    x_res = x_clk_peeled.copy()
    if tonal_active:
        x_notec, _, _ = wac.notch_stationary_lines(
            x_clk_peeled, fs_v, fmin=250.0, fmax=min(45000.0, 0.46 * fs_v)
        )
        x_res = x_notec.copy()
        if proposer is not None:
            cands = proposer.propose_contours(x_res, fs_v, t_offset_s=0.0)
        else:
            cands = wac.propose_tonal_candidates(
                x_res, fs_v, t_offset_s=0.0,
                fmin=300.0, fmax=min(42000.0, 0.45 * fs_v),
                min_dur_s=0.04, snr_seed_db=7.5,
            )

    if not cands and not click_buzz_events:
        return [], prev_t1_s, True

    # Step 3: Sequential 2-pass core.py verification (with opt-in gap masking + all waves!)
    cands_sorted = sorted(cands[:max_cands], key=lambda c: float(c.get("t0", 0.0)))
    verified_phys_events: List[Dict[str, Any]] = []
    dur_chunk_v = arr.size / fs_v

    for c in cands_sorted:
        c_t0 = float(c["t0"])
        c_t1 = float(c["t1"])
        ctx_a = max(0.0, c_t0 - 0.30)
        ctx_b = min(dur_chunk_v, c_t1 + 0.30)
        ia = int(round(ctx_a * fs_v))
        ib = min(arr.size, int(round(ctx_b * fs_v)))
        if ib - ia < 128:
            continue

        ev = wac.verify_event(
            x_res[:, ia:ib],
            fs=fs_v,
            t0=c_t0,
            t1=c_t1,
            f0=float(c.get("f0", 1000.0)),
            f1=float(c.get("f1", 20000.0)),
            x_start_s=ctx_a,
            contour_t=c.get("contour_t"),
            contour_f=c.get("contour_f"),
            return_wave=True,
            return_all_waves=bool(return_all_waves),
            mask_gap_occlusions=bool(mask_gap_occlusions),
        )

        # Pop all waveform arrays (JSON-safety) and subtract matched clean wave sequentially
        sw_t = ev.pop("s_tonal", None)
        sw_p = ev.pop("s_pulse", None)
        sw_i = ev.pop("s_impulse", None)
        pcls = str(ev.get("physics_class", "noise"))

        sw_use = None
        clean_wave_kind = None
        if pcls == "tonal" and sw_t is not None and sw_t.size > 0:
            sw_use, clean_wave_kind = sw_t, "s_tonal"
        elif pcls == "periodic_pulse" and sw_p is not None and sw_p.size > 0:
            sw_use, clean_wave_kind = sw_p, "s_pulse"
        elif pcls == "impulse" and sw_i is not None and sw_i.size > 0:
            sw_use, clean_wave_kind = sw_i, "s_impulse"

        if sw_use is not None:
            j0 = int(round(c_t0 * fs_v))
            j1 = min(arr.size, j0 + sw_use.shape[1])
            if 0 <= j0 < j1:
                x_res[:, j0:j1] -= sw_use[:, :j1 - j0]

        if pcls not in ("tonal", "periodic_pulse", "impulse"):
            continue

        ev_phys = dict(ev)
        ev_phys["t0"] = round(chunk_offset_s + c_t0 * scale_factor, 5)
        ev_phys["t1"] = round(chunk_offset_s + c_t1 * scale_factor, 5)
        ev_phys["dur_s"] = round(float(ev.get("dur_s", c_t1 - c_t0)) * scale_factor, 5)
        for kf in ("f_min", "f_max", "f_median", "secondary_voice_hz", "f_rep_hz"):
            if ev_phys.get(kf) is not None:
                ev_phys[kf] = round(float(ev_phys[kf]) / scale_factor, 3)
        if ev.get("contour_t") and ev.get("contour_f"):
            ev_phys["contour_t"] = [round(chunk_offset_s + float(v) * scale_factor, 5) for v in ev["contour_t"]]
            ev_phys["contour_f"] = [round(float(v) / scale_factor, 2) for v in ev["contour_f"]]
        ev_phys["_clean_wave_kind"] = clean_wave_kind
        verified_phys_events.append(ev_phys)

    # Step 4: Merge tonal/pulse/impulse + click_train/terminal_buzz chronologically
    all_phys_events = verified_phys_events + click_buzz_events
    all_phys_events.sort(key=lambda e: float(e["t0"]))

    records: List[Dict[str, Any]] = []
    cur_prev_t1 = prev_t1_s

    for ev_phys in all_phys_events:
        dt_s = (ev_phys["t0"] - cur_prev_t1) if cur_prev_t1 is not None else None
        tok_v2 = encode_v2_token(ev_phys, dt_s=dt_s)
        cur_prev_t1 = max(cur_prev_t1, ev_phys["t1"]) if cur_prev_t1 is not None else ev_phys["t1"]

        rec: Dict[str, Any] = {
            "track": track,
            "license_tier": license_tier,
            "corpus": corpus,
            "site_id": site_id,
            "split": split,
            "t0": ev_phys["t0"],
            "t1": ev_phys["t1"],
            "dur_s": ev_phys["dur_s"],
            "dt_s": round(float(dt_s), 5) if dt_s is not None else None,
            "physics_class": ev_phys["physics_class"],
            "f_median": ev_phys.get("f_median"),
            "delta_bic_tonal": ev_phys.get("delta_bic_tonal"),
            "delta_bic_pulse_train": ev_phys.get("delta_bic_pulse_train"),
            "clean_wave_kind": ev_phys.get("_clean_wave_kind"),
            "token_v2": tok_v2.to_string(),
            "token_v2_fields": tok_v2.to_dict(),
        }
        if ev_phys["physics_class"] in ("click_train", "terminal_buzz"):
            rec["n_clicks"] = ev_phys.get("n_clicks")
            rec["median_ici_ms"] = ev_phys.get("median_ici_ms")
            rec["f_rep_hz"] = ev_phys.get("f_rep_hz")
        records.append(rec)

    return records, cur_prev_t1, False


def stream_extract_wav_to_jsonl(
    wav_path: str,
    out_jsonl_path: str,
    corpus: str = "local",
    site_id: str = "local",
    license_str: str = "CC-BY-4.0",
    eval_only: bool = False,
    held_out_sites: Sequence[str] = (),
    track: str = "open",
    chunk_s: float = 15.0,
    overlap_s: float = 0.5,
    scale_factor: float = 1.0,
    proposer: Any = None,
    mask_gap_occlusions: bool = True,
    return_all_waves: bool = True,
    track_clicks_buzzes: bool = True,
) -> Dict[str, Any]:
    """Stream an audio file 1 chunk at a time into a JSONL WAVE-Token v2 event stream.

    Enforces `enforce_v8_split_policy(..., track=track)` BEFORE touching a single sample
    and stamps `track` and `license_tier` on every JSONL record and manifest summary.
    """
    policy = enforce_v8_split_policy(
        path_or_uri=wav_path,
        corpus=corpus,
        license_str=license_str,
        eval_only=eval_only,
        held_out_sites=held_out_sites,
        track=track,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl_path)), exist_ok=True)

    chunks_total = 0
    chunks_discarded = 0
    events_written = 0
    prev_t1_s: Optional[float] = None
    last_emitted_t0 = -1e9

    with sf.SoundFile(wav_path, "r") as sfh, open(out_jsonl_path, "w", encoding="utf-8", newline="\n") as out_f:
        fs = float(sfh.samplerate)
        total_frames = len(sfh)
        chunk_frames = max(512, int(round(chunk_s * fs)))
        hop_frames = max(256, int(round(max(0.5, chunk_s - overlap_s) * fs)))

        pos = 0
        while pos < total_frames:
            sfh.seek(pos)
            n_read = min(chunk_frames, total_frames - pos)
            buf = sfh.read(n_read, dtype="float64", always_2d=True)
            chunk_offset_s = pos / fs
            chunks_total += 1

            recs, prev_t1_s, discarded = extract_events_from_chunk(
                x_chunk=buf[:, 0],
                fs=fs,
                chunk_offset_s=chunk_offset_s,
                scale_factor=scale_factor,
                proposer=proposer,
                prev_t1_s=prev_t1_s,
                corpus=corpus,
                site_id=site_id,
                split=policy["split"],
                track=policy["track"],
                license_tier=policy["license_tier"],
                mask_gap_occlusions=mask_gap_occlusions,
                return_all_waves=return_all_waves,
                track_clicks_buzzes=track_clicks_buzzes,
            )
            if discarded:
                chunks_discarded += 1
            else:
                for rec in recs:
                    # Deduplicate overlap boundary events (allow simultaneous different physics classes)
                    if rec["t0"] < last_emitted_t0 - 0.02:
                        continue
                    last_emitted_t0 = max(last_emitted_t0, rec["t0"])
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    events_written += 1
                out_f.flush()

            if pos + n_read >= total_frames:
                break
            pos += hop_frames

    return {
        "wav_path": wav_path,
        "out_jsonl": out_jsonl_path,
        "track": policy["track"],
        "license_tier": policy["license_tier"],
        "split": policy["split"],
        "apache2_clean": policy["apache2_clean"],
        "chunks_total": chunks_total,
        "chunks_discarded_by_pregate": chunks_discarded,
        "events_written": events_written,
    }


# ---------------------------------------------------------------------------
# CPU Local Smoke Test: Gate 5 (+3 dB Reef + 175 Hz Boat Clutter) v1 vs v2
# ---------------------------------------------------------------------------

def _synth_test_call(
    rng: np.random.Generator,
    kind: int,
    fs: float = 96000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Synthesize a realistic dolphin/cetacean tonal contour (wave, contour_t, contour_f, dur_s)."""
    dur_s = float(rng.uniform(0.18, 0.65))
    n = int(round(dur_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)

    if kind == 0:  # Upsweep
        f_lo = float(rng.uniform(5500.0, 11000.0))
        f_hi = f_lo * float(rng.uniform(1.35, 2.0))
        f0 = f_lo + (f_hi - f_lo) * (u ** 1.15)
    elif kind == 1:  # Arch-box
        f_base = float(rng.uniform(6000.0, 13000.0))
        df = f_base * float(rng.uniform(0.30, 0.55))
        f0 = f_base + df * np.sin(math.pi * u)
    elif kind == 2:  # Sigmoidal S-curve
        f_base = float(rng.uniform(5000.0, 14000.0))
        df = f_base * float(rng.uniform(0.25, 0.45)) * rng.choice([-1.0, 1.0])
        f0 = f_base + df * np.tanh(3.2 * (u - 0.5))
    else:  # Multi-inflection hump-spike (Family A style)
        f_base = float(rng.uniform(6500.0, 13500.0))
        f0 = f_base + 0.30 * f_base * np.sin(2.0 * math.pi * u) + 0.15 * f_base * np.cos(3.0 * math.pi * u)

    f0 = np.clip(f0, 1200.0, 0.42 * fs)
    ph = 2.0 * math.pi * np.cumsum(f0) / fs
    env = signal.windows.tukey(n, alpha=0.16)
    sig = env * (np.sin(ph) + 0.25 * np.sin(2.0 * ph))
    sig /= float(np.sqrt(np.mean(sig ** 2)) + 1e-12)

    step = max(1, int(round(0.010 * fs)))
    return sig, t[::step], f0[::step], dur_s


def _make_reef_and_boat_clutter(
    n_samples: int,
    fs: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize shallow reef snapping-shrimp impulses + colored sea noise + 175/350 Hz boat hum."""
    # Pink-ish ambient noise
    w = rng.normal(0.0, 1.0, n_samples)
    sos_lp = signal.butter(2, min(14000.0, 0.40 * fs) / (0.5 * fs), btype="lowpass", output="sos")
    ambient = signal.sosfilt(sos_lp, w)

    # Snapping-shrimp broadband impulses (~35 clicks/s)
    shrimp = np.zeros(n_samples, dtype=np.float64)
    n_clicks = max(2, int(round(35.0 * n_samples / fs)))
    idx = rng.integers(16, max(17, n_samples - 16), size=n_clicks)
    amps = rng.uniform(3.0, 9.0, size=n_clicks) * rng.choice([-1.0, 1.0], size=n_clicks)
    shrimp[idx] = amps
    sos_hp = signal.butter(3, min(3500.0, 0.30 * fs) / (0.5 * fs), btype="highpass", output="sos")
    shrimp = signal.sosfilt(sos_hp, shrimp)

    # 175 Hz + 350 Hz boat engine harmonics
    t = np.arange(n_samples, dtype=np.float64) / fs
    boat = 0.65 * np.sin(2.0 * math.pi * 175.0 * t) + 0.35 * np.sin(2.0 * math.pi * 350.0 * t)

    clutter = ambient + 0.6 * shrimp + boat
    clutter /= float(np.sqrt(np.mean(clutter ** 2)) + 1e-12)
    return clutter


def run_local_smoke_gate5(n_events: int = 36, seed: int = 8080) -> Dict[str, Any]:
    """Run CPU Gate 5 (+3 dB reef + 175 Hz boat clutter) comparing WAVE-Token v1 vs v2
    through real `wave_audit.core.verify_event`, plus Gate 1 resampled PCEN invariance check.
    """
    t_start = time.time()
    rng = np.random.default_rng(seed)
    fs = 96000.0
    pad_s = 0.25
    pad_n = int(round(pad_s * fs))

    # +3 dB clutter-to-signal RMS ratio (matches 09_v7 +3 dB clutter stress test; 10^(3/20) ~= 1.4125)
    clutter_gain = 10.0 ** (3.0 / 20.0)

    v1_exact = 0
    v2_exact = 0
    v2_nearest = 0
    v1_cos_list: List[float] = []
    v2_cos_list: List[float] = []
    v2_shape_l1_list: List[int] = []
    rt_f0_corrs: List[float] = []
    n_valid = 0

    for i in range(n_events):
        sig, ct_rel, cf, dur_s = _synth_test_call(rng, kind=i % 4, fs=fs)
        n_tot = sig.size + 2 * pad_n

        # Clean baseline (light ambient floor, high SNR)
        x_clean = rng.normal(0.0, 0.08, n_tot)
        x_clean[pad_n:pad_n + sig.size] += sig

        # +3 dB reef snapping-shrimp + 175 Hz boat clutter injection
        clutter = _make_reef_and_boat_clutter(n_tot, fs=fs, rng=rng)
        x_noisy = x_clean + clutter_gain * clutter

        # Peel clicks on noisy stream (as in real Stage 1 pipeline)
        x_noisy_peeled = wac.peel_clicks(x_noisy[None, :], fs)[0]

        t0 = pad_s
        t1 = pad_s + dur_s
        ct_abs = (pad_s + ct_rel).tolist()
        cf_list = cf.tolist()
        f_lo = max(300.0, float(np.min(cf)) - 400.0)
        f_hi = min(0.45 * fs, float(np.max(cf)) + 400.0)

        # Blind ridge tracking (contour_t=None, contour_f=None) with opt-in gap occlusion
        # masking so core.py genuinely re-tracks f0(t) under +3 dB clutter!
        ev_c = wac.verify_event(
            x_clean[None, :], fs, t0, t1, f_lo, f_hi,
            x_start_s=0.0,
            mask_gap_occlusions=True,
        )
        ev_n = wac.verify_event(
            x_noisy_peeled, fs, t0, t1, f_lo, f_hi,
            x_start_s=0.0,
            mask_gap_occlusions=True,
        )
        if ev_c.get("physics_class") != "tonal":
            continue
        n_valid += 1

        # Tokenize with v1 vs v2
        t1_c, v1_c = encode_v1_token(ev_c, ici_s=0.6)
        t1_n, v1_n = encode_v1_token(ev_n, ici_s=0.6)
        t2_c = encode_v2_token(ev_c, dt_s=0.6)
        t2_n = encode_v2_token(ev_n, dt_s=0.6)

        v1_exact += int(t1_c == t1_n)
        v2_exact += int(t2_c.to_string() == t2_n.to_string())
        v2_nearest += int(v2_nearest_match(t2_c, t2_n, max_shape_l1=1))
        v2_shape_l1_list.append(fsq_shape_l1_distance(t2_c, t2_n))

        c1 = float(np.dot(v1_c, v1_n) / ((np.linalg.norm(v1_c) * np.linalg.norm(v1_n)) + 1e-9))
        a2 = np.asarray(t2_c.feature_vec, dtype=np.float64)
        b2 = np.asarray(t2_n.feature_vec, dtype=np.float64)
        c2 = float(np.dot(a2, b2) / ((np.linalg.norm(a2) * np.linalg.norm(b2)) + 1e-9))
        v1_cos_list.append(c1)
        v2_cos_list.append(c2)

        # Round-trip deterministic C^2 spline synthesis contour correlation
        _, rt_meta = decode_v2_to_wave(t2_c, fs=fs, override_f_med_hz=ev_c["f_median"], override_dur_s=dur_s)
        f0_orig_rs = np.interp(np.linspace(0, 1, 64), np.linspace(0, 1, cf.size), cf)
        f0_rt_rs = np.interp(np.linspace(0, 1, 64), np.linspace(0, 1, rt_meta["f0_t"].size), rt_meta["f0_t"])
        if np.std(f0_orig_rs) > 1e-6 and np.std(f0_rt_rs) > 1e-6:
            rt_f0_corrs.append(float(np.corrcoef(f0_orig_rs, f0_rt_rs)[0, 1]))

    # Gate 1 sanity check: resampled PCEN embedding invariance across 48 kHz vs 192 kHz vs 250 kHz
    pcen_embs = {}
    for fs_test in (48000.0, 192000.0, 250000.0):
        dur_p = 0.35
        n_p = int(round(dur_p * fs_test))
        t_p = np.arange(n_p, dtype=np.float64) / fs_test
        f_p = 6000.0 + 4500.0 * np.sin(math.pi * t_p / dur_p)
        sig_p = signal.windows.tukey(n_p, 0.15) * np.sin(2.0 * math.pi * np.cumsum(f_p) / fs_test)
        # Add DIFFERENT ambient padding outside [0.25, 0.25 + dur_p] to prove strict cropping!
        pad_p = int(round(0.25 * fs_test))
        x_pad = np.zeros(n_p + 2 * pad_p, dtype=np.float64)
        x_pad[:pad_p] = 2.0 * np.sin(2.0 * math.pi * (300.0 if fs_test == 48000.0 else 900.0) * np.arange(pad_p) / fs_test)
        x_pad[pad_p:pad_p + n_p] = sig_p
        pcen_embs[int(fs_test)] = extract_fair_raw_pcen_embedding(
            x_pad, fs_in=fs_test, t0=0.25, t1=0.25 + dur_p, x_start_s=0.0, target_fs=48000.0
        )

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return round(float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9)), 4)

    summary = {
        "mode": "local_smoke_gate5",
        "n_events_evaluated": n_valid,
        "clutter_db": 3.0,
        "v1_exact_match_rate": round(v1_exact / max(n_valid, 1), 4),
        "v2_exact_match_rate": round(v2_exact / max(n_valid, 1), 4),
        "v2_nearest_fsq_match_rate": round(v2_nearest / max(n_valid, 1), 4),
        "v1_mean_feature_cos": round(float(np.mean(v1_cos_list)) if v1_cos_list else 0.0, 4),
        "v2_mean_feature_cos": round(float(np.mean(v2_cos_list)) if v2_cos_list else 0.0, 4),
        "v2_median_shape_fsq_l1": round(float(np.median(v2_shape_l1_list)) if v2_shape_l1_list else 0.0, 2),
        "v2_roundtrip_contour_corr_median": round(float(np.median(rt_f0_corrs)) if rt_f0_corrs else 0.0, 4),
        "gate1_fair_pcen_cos_48k_vs_192k": _cos(pcen_embs[48000], pcen_embs[192000]),
        "gate1_fair_pcen_cos_48k_vs_250k": _cos(pcen_embs[48000], pcen_embs[250000]),
        "runtime_s": round(time.time() - t_start, 2),
    }
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WAVE-AUDIT v8 Streaming WAVE-Token v2 Dataset Prep & CPU Gate 5 Smoke Test"
    )
    parser.add_argument("--local-smoke", action="store_true", help="Run CPU Gate 5 (+3 dB clutter) v1 vs v2 smoke test.")
    parser.add_argument("--n-smoke", type=int, default=36, help="Number of synthetic events for --local-smoke.")
    parser.add_argument("--input-wav", type=str, default=None, help="Path to local WAV/FLAC file to stream-extract.")
    parser.add_argument("--out-jsonl", type=str, default=None, help="Output JSONL path for extracted WAVE-Token v2 events.")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON summary output path.")
    parser.add_argument("--corpus", type=str, default="local", help="Corpus name for provenance & OpenWhistle weighting.")
    parser.add_argument("--site-id", type=str, default="local", help="Recording site identifier.")
    parser.add_argument("--license", type=str, default="CC-BY-4.0", help="Declared license string.")
    parser.add_argument(
        "--track",
        type=str,
        choices=("open", "research"),
        default="open",
        help="Release track: 'open' (Apache-2.0 strict) or 'research' (non-commercial research-only).",
    )
    parser.add_argument("--eval-only", action="store_true", help="Explicitly allow sealed evaluation corpora (Ambracia/DCLDE).")
    parser.add_argument("--chunk-s", type=float, default=15.0, help="Streaming chunk duration in seconds.")
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Dimensionless time/frequency scale factor.")
    args = parser.parse_args(argv)

    if args.local_smoke:
        res = run_local_smoke_gate5(n_events=args.n_smoke)
        print(json.dumps(res, indent=2), flush=True)
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(res, fh, indent=2)
        return 0

    if args.input_wav:
        out_p = args.out_jsonl or (os.path.splitext(args.input_wav)[0] + f".{args.track}.wave_v2.jsonl")
        stats = stream_extract_wav_to_jsonl(
            wav_path=args.input_wav,
            out_jsonl_path=out_p,
            corpus=args.corpus,
            site_id=args.site_id,
            license_str=args.license,
            eval_only=args.eval_only,
            track=args.track,
            chunk_s=args.chunk_s,
            scale_factor=args.scale_factor,
        )
        print(json.dumps(stats, indent=2), flush=True)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
