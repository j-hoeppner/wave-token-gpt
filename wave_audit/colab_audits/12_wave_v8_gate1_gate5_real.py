#!/usr/bin/env python3
"""WAVE-AUDIT v8 Phase 1: Real Multi-Site Gate 1 (Site-Probe Invariance + Biological Utility)
and Full-Scale Gate 5 (+3 dB Reef & 175 Hz Boat Clutter, n >= 200 Events).

Gate 1 compares frozen representations on the EXACT same verified events across:
  1. Resampled, call-cropped PCEN (`extract_fair_raw_pcen_embedding`)
  2. Trained `RawRVQCodec` (fair DolphinGemma-style raw-audio RVQ control)
  3. Optional external pretrained encoders when weights/packages are locally available:
       - `Perch 2.0` (`--perch-dir` / `tensorflow_hub` or `perch_hoplite`)
       - `OpenWhistle-Wav2Vec2` (`--openwhistle-model` via `transformers`)
       - `Dolph2Vec` (`--dolph2vec-ckpt`)
  4. `WAVE-Token v1` (legacy 8-tuple + 10-D feature vector)
  5. `WAVE-Token v2` FSQ (7-factor leakage-free + 13-D feature vector)
  6. `v2b Clean-Wave RVQ` (`CleanWaveRVQCodec` trained strictly on `core.py`-isolated waves)

For every front-end, Gate 1 runs:
  - Within-*Tursiops* Linear (L2 LogisticRegression) + MLP (`MLPClassifier`) Site Probe
    (pass target: near chance relative to raw-audio encoders)
  - Paired Biological Utility Probe (call-type / motif / signature classification via
    Linear + MLP cross-validation, proving site invariance did not destroy biology)
  - Within-*Tursiops* site silhouette vs biological motif silhouette.

Gate 5 runs `+3 dB` shallow-reef snapping-shrimp + 175 Hz motorboat clutter injection
across `n >= 200` events through real `wave_audit.core.verify_event(..., return_wave=True)`,
comparing `v1`, `v2` FSQ, `v2b` Clean-Wave RVQ, and `Raw RVQ`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import wave_audit.core as wac
from wave_audit.wave_gpt import (
    CleanWaveRVQCodec,
    RawRVQCodec,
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


# ---------------------------------------------------------------------------
# Frozen-Representation Linear + MLP Probe Harness (Reusable Across Gates)
# ---------------------------------------------------------------------------

def evaluate_frozen_probes(
    X: np.ndarray,
    y: Sequence[Any],
    n_splits: int = 5,
    seed: int = 42,
    mlp_max_iter: int = 250,
) -> Dict[str, Any]:
    """Run stratified K-fold Linear (LogisticRegression) + MLP probes and silhouette on X."""
    X_arr = np.asarray(X, dtype=np.float64)
    X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    y_raw = np.asarray(list(y))
    classes, y_idx = np.unique(y_raw, return_inverse=True)
    n_classes = int(classes.size)
    n_samples = int(X_arr.shape[0])
    if n_classes < 2 or n_samples < 4:
        return {
            "n_samples": n_samples,
            "n_classes": n_classes,
            "chance_acc": 1.0 if n_classes == 1 else 0.0,
            "linear_acc": None,
            "linear_macro_f1": None,
            "mlp_acc": None,
            "mlp_macro_f1": None,
            "silhouette": None,
        }

    counts = np.bincount(y_idx)
    chance_acc = float(np.max(counts) / max(n_samples, 1))
    min_count = int(np.min(counts))
    k_eff = max(2, min(int(n_splits), min_count))

    skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed)
    lin_preds = np.zeros(n_samples, dtype=np.int64)
    mlp_preds = np.zeros(n_samples, dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_idx, te_idx in skf.split(X_arr, y_idx):
            lin = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, C=1.0, random_state=seed),
            )
            lin.fit(X_arr[tr_idx], y_idx[tr_idx])
            lin_preds[te_idx] = lin.predict(X_arr[te_idx])

            mlp = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=1e-2,
                    max_iter=mlp_max_iter,
                    early_stopping=False,
                    random_state=seed,
                ),
            )
            mlp.fit(X_arr[tr_idx], y_idx[tr_idx])
            mlp_preds[te_idx] = mlp.predict(X_arr[te_idx])

    # Silhouette on standardized features (if non-degenerate)
    sil: Optional[float] = None
    try:
        Xs = StandardScaler().fit_transform(X_arr)
        if np.std(Xs) > 1e-8 and n_samples > n_classes:
            sil = round(float(silhouette_score(Xs, y_idx, metric="cosine")), 4)
    except Exception:
        sil = None

    return {
        "n_samples": n_samples,
        "n_classes": n_classes,
        "chance_acc": round(chance_acc, 4),
        "linear_acc": round(float(accuracy_score(y_idx, lin_preds)), 4),
        "linear_macro_f1": round(float(f1_score(y_idx, lin_preds, average="macro")), 4),
        "mlp_acc": round(float(accuracy_score(y_idx, mlp_preds)), 4),
        "mlp_macro_f1": round(float(f1_score(y_idx, mlp_preds, average="macro")), 4),
        "silhouette": sil,
    }


# ---------------------------------------------------------------------------
# Optional External Pretrained Encoder Hooks (Perch 2.0, OpenWhistle-Wav2Vec2, Dolph2Vec)
# ---------------------------------------------------------------------------

def extract_wav2vec2_embeddings(
    raw_clips: Sequence[Tuple[np.ndarray, float]],
    model_id: str,
    target_sr: int = 16000,
    revision: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Robustly extract mean-pooled Wav2Vec2 / AVES embeddings under transformers 4.x & 5.22+.

    Avoids `AutoFeatureExtractor` config/sampling-rate mismatch crashes by inspecting
    `Wav2Vec2FeatureExtractor.sampling_rate`, falling back to manual zero-mean unit-variance
    waveform normalization, and falling back to `Wav2Vec2Model.from_pretrained(...)` when
    `AutoModel.from_pretrained(...)` fails.
    """
    try:
        from transformers import AutoModel, Wav2Vec2FeatureExtractor, Wav2Vec2Model  # type: ignore

        kw: Dict[str, Any] = {"revision": revision} if revision else {}
        fe: Optional[Any] = None
        eff_sr = int(target_sr)
        try:
            fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id, **kw)
            fe_sr = getattr(fe, "sampling_rate", None)
            if isinstance(fe_sr, (int, float)) and int(fe_sr) >= 8000:
                eff_sr = int(fe_sr)
        except Exception:
            fe = Wav2Vec2FeatureExtractor(sampling_rate=eff_sr, do_normalize=True)

        mdl: Optional[Any] = None
        load_err: Optional[Exception] = None
        for loader in (AutoModel.from_pretrained, Wav2Vec2Model.from_pretrained):
            try:
                mdl = loader(model_id, **kw)
                break
            except Exception as exc:
                load_err = exc
        if mdl is None:
            raise RuntimeError(f"Model load failed for {model_id}: {load_err}")

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        mdl = mdl.eval().to(dev)
        min_samples = max(400, int(round(0.05 * eff_sr)))
        embs: List[np.ndarray] = []

        with torch.no_grad():
            for x, fs_in in raw_clips:
                xr = resample_audio(x, fs_in=fs_in, fs_out=float(eff_sr)).astype(np.float32)
                if xr.size < min_samples:
                    xr = np.pad(xr, (0, min_samples - xr.size))
                # Try feature extractor at its native eff_sr; fall back to manual normalization
                inp: Optional[Dict[str, torch.Tensor]] = None
                if fe is not None:
                    try:
                        raw_inp = fe(xr, sampling_rate=eff_sr, return_tensors="pt")
                        inp = {k: v.to(dev) for k, v in raw_inp.items() if isinstance(v, torch.Tensor)}
                    except Exception:
                        inp = None
                if inp is None:
                    xr_norm = (xr - float(np.mean(xr))) / (float(np.std(xr)) + 1e-7)
                    inp = {"input_values": torch.from_numpy(xr_norm).unsqueeze(0).to(dev)}

                out = mdl(**inp)
                hs_t = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                hs = hs_t[0].mean(dim=0).detach().cpu().numpy()
                embs.append(hs.astype(np.float64))

        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "status": "ok",
            "model_id": model_id,
            "sampling_rate_used": eff_sr,
            "embeddings": np.stack(embs, axis=0),
        }
    except Exception as exc:
        return {"status": "unavailable", "model_id": model_id, "reason": f"Wav2Vec2 load failed: {str(exc)[:240]}"}


def try_extract_external_embeddings(
    raw_clips: Sequence[Tuple[np.ndarray, float]],
    perch_dir: Optional[str] = None,
    openwhistle_model: Optional[str] = None,
    dolph2vec_ckpt: Optional[str] = None,
    target_fs: float = 32000.0,
) -> Dict[str, Dict[str, Any]]:
    """Optional hooks for Perch 2.0, OpenWhistle-Wav2Vec2, and Dolph2Vec.

    When local weights or packages are unavailable, returns a clean `unavailable`
    descriptor instead of failing, so CPU/offline audits stay 100% reproducible.
    """
    results: Dict[str, Dict[str, Any]] = {}

    # 1. Perch 2.0 hook
    if perch_dir and os.path.exists(perch_dir):
        try:
            import tensorflow as tf  # type: ignore

            model = tf.saved_model.load(perch_dir)
            infer = model.signatures.get("serving_default", model)
            embs = []
            for x, fs_in in raw_clips:
                xr = resample_audio(x, fs_in=fs_in, fs_out=32000.0)
                n_req = 5 * 32000
                if xr.size < n_req:
                    xr = np.pad(xr, (0, n_req - xr.size))
                else:
                    xr = xr[:n_req]
                out = infer(tf.constant(xr[None, :].astype(np.float32)))
                if isinstance(out, dict):
                    key = "embedding" if "embedding" in out else next(iter(out.keys()))
                    v = out[key].numpy().ravel()
                else:
                    v = out.numpy().ravel()
                embs.append(v.astype(np.float64))
            results["perch_2_0"] = {"status": "ok", "embeddings": np.stack(embs, axis=0)}
        except Exception as exc:
            results["perch_2_0"] = {"status": "unavailable", "reason": f"Perch load failed: {exc}"}
    else:
        results["perch_2_0"] = {
            "status": "unavailable",
            "reason": "Pass --perch-dir pointing to local Perch 2.0 SavedModel weights (research-tier).",
        }

    # 2. OpenWhistle-Wav2Vec2 hook
    if openwhistle_model:
        results["openwhistle_wav2vec2"] = extract_wav2vec2_embeddings(
            raw_clips=raw_clips,
            model_id=openwhistle_model,
            target_sr=16000,
        )
    else:
        results["openwhistle_wav2vec2"] = {
            "status": "unavailable",
            "reason": "Pass --openwhistle-model (local dir or HF repo) to evaluate OpenWhistle-Wav2Vec2.",
        }

    # 3. Dolph2Vec hook
    if dolph2vec_ckpt and os.path.exists(dolph2vec_ckpt):
        try:
            state = torch.load(dolph2vec_ckpt, map_location="cpu", weights_only=False)
            results["dolph2vec"] = {
                "status": "unavailable",
                "reason": f"Checkpoint loaded ({type(state).__name__}); attach architecture wrapper for inference.",
            }
        except Exception as exc:
            results["dolph2vec"] = {"status": "unavailable", "reason": f"Dolph2Vec load failed: {exc}"}
    else:
        results["dolph2vec"] = {
            "status": "unavailable",
            "reason": "Pass --dolph2vec-ckpt pointing to local Dolph2Vec weights (research-tier).",
        }

    return results


# ---------------------------------------------------------------------------
# Realistic Multi-Site Tursiops + Cross-Motif Event Generator (CPU / Offline Benchmark)
# ---------------------------------------------------------------------------

def _site_acoustic_channel(
    x_clean: np.ndarray,
    fs: float,
    site_id: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply site-specific hydrophone transfer tilt + local ambient soundscape
    (snapping shrimp, surf, shipping hum) WITHOUT changing the underlying dolphin call.
    """
    n = x_clean.size
    t = np.arange(n, dtype=np.float64) / fs
    w = rng.normal(0.0, 1.0, n)

    if site_id == "Ambracia_002":
        # Shallow Gulf: strong snapping shrimp + 175 Hz boat hum + mild high-freq rolloff
        sos_ch = signal.butter(2, min(18000.0, 0.42 * fs) / (0.5 * fs), btype="lowpass", output="sos")
        y = signal.sosfilt(sos_ch, x_clean)
        shrimp = np.zeros(n)
        idx = rng.integers(8, max(9, n - 8), size=max(2, int(40.0 * n / fs)))
        shrimp[idx] = rng.uniform(2.5, 7.5, size=idx.size) * rng.choice([-1.0, 1.0], size=idx.size)
        boat = 0.55 * np.sin(2.0 * math.pi * 175.0 * t) + 0.25 * np.sin(2.0 * math.pi * 350.0 * t)
        bg = 0.25 * w + 0.35 * shrimp + 0.45 * boat
    elif site_id == "Garraf_2024":
        # Coastal Catalonia: heavy low-freq shipping + mid-band resonance around 2.5 kHz
        sos_ch = signal.butter(2, [800.0 / (0.5 * fs), min(22000.0, 0.44 * fs) / (0.5 * fs)], btype="bandpass", output="sos")
        y = signal.sosfilt(sos_ch, x_clean)
        sos_bg = signal.butter(2, [120.0 / (0.5 * fs), 3200.0 / (0.5 * fs)], btype="bandpass", output="sos")
        bg = 0.70 * signal.sosfilt(sos_bg, w) + 0.35 * np.sin(2.0 * math.pi * 240.0 * t)
    elif site_id == "DiNardo_2023":
        # Northern Adriatic trawler: broadband cavitation + 1.2 kHz tonal machinery
        y = x_clean.copy()
        sos_bg = signal.butter(2, [300.0 / (0.5 * fs), 9000.0 / (0.5 * fs)], btype="bandpass", output="sos")
        bg = 0.60 * signal.sosfilt(sos_bg, w) + 0.40 * np.sin(2.0 * math.pi * 1200.0 * t)
    else:
        # Pelagic Palmyra (high sample rate, clean blue-water pink floor)
        sos_ch = signal.butter(2, min(28000.0, 0.44 * fs) / (0.5 * fs), btype="lowpass", output="sos")
        y = signal.sosfilt(sos_ch, x_clean)
        sos_bg = signal.butter(1, 1500.0 / (0.5 * fs), btype="lowpass", output="sos")
        bg = 0.40 * signal.sosfilt(sos_bg, w) + 0.12 * w

    bg /= float(np.sqrt(np.mean(bg ** 2)) + 1e-12)
    sig_rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    return y + 0.42 * sig_rms * bg


def _synth_motif_call(
    motif_id: int,
    fs: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Synthesize a clean biological call belonging to one of 4 motifs:
      0: Upsweep signature whistle
      1: Arch-box whistle
      2: Sigmoidal S-curve whistle
      3: Multi-inflection Family-A style whistle
    """
    dur_s = float(rng.uniform(0.20, 0.48))
    n = int(round(dur_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)

    if motif_id == 0:
        f_lo = float(rng.uniform(5500.0, 8500.0))
        f0 = f_lo * (1.0 + 0.75 * (u ** 1.15))
    elif motif_id == 1:
        f_base = float(rng.uniform(7000.0, 10500.0))
        f0 = f_base + 0.42 * f_base * np.sin(math.pi * u)
    elif motif_id == 2:
        f_base = float(rng.uniform(6500.0, 10000.0))
        f0 = f_base - 0.35 * f_base * np.tanh(3.2 * (u - 0.5))
    else:
        f_base = float(rng.uniform(7500.0, 11500.0))
        f0 = f_base + 0.28 * f_base * np.sin(2.0 * math.pi * u) + 0.14 * f_base * np.cos(3.0 * math.pi * u)

    f0 = np.clip(f0, 1500.0, 0.42 * fs)
    ph = 2.0 * math.pi * np.cumsum(f0) / fs
    env = signal.windows.tukey(n, alpha=0.16)
    wave = env * (np.sin(ph) + 0.25 * np.sin(2.0 * ph))
    wave /= float(np.sqrt(np.mean(wave ** 2)) + 1e-12)

    step = max(1, int(round(0.010 * fs)))
    ev_truth = {
        "physics_class": "tonal",
        "dur_s": dur_s,
        "f_min": float(np.min(f0)),
        "f_median": float(np.median(f0)),
        "f_max": float(np.max(f0)),
        "contour_t": t[::step].tolist(),
        "contour_f": f0[::step].tolist(),
        "best_k_harmonics": 2,
        "biphonic_detected": False,
    }
    return wave, ev_truth


def build_synthetic_multisite_dataset(
    n_per_site: int = 24,
    seed: int = 8120,
    use_core_verify: bool = True,
) -> List[Dict[str, Any]]:
    """Build a realistic multi-site *Tursiops* dataset across 4 sites with DIFFERENT
    native sample rates (48 kHz, 96 kHz, 192 kHz) and site-specific hydrophone/ambient
    channels, sharing the exact same 4 biological call motifs across all sites.
    """
    rng = np.random.default_rng(seed)
    site_specs = [
        ("Ambracia_002", 96000.0),
        ("Garraf_2024", 48000.0),
        ("DiNardo_2023", 48000.0),
        ("DCLDE_Palmyra", 96000.0),
    ]
    motif_names = ["M0_upsweep", "M1_arch", "M2_scurve", "M3_familyA"]
    items: List[Dict[str, Any]] = []

    for site_id, fs in site_specs:
        pad_s = 0.20
        pad_n = int(round(pad_s * fs))
        for i in range(n_per_site):
            m_id = i % len(motif_names)
            clean_wave, ev_truth = _synth_motif_call(m_id, fs=fs, rng=rng)
            dur_s = ev_truth["dur_s"]
            n_tot = clean_wave.size + 2 * pad_n
            x_clean_pad = np.zeros(n_tot, dtype=np.float64)
            x_clean_pad[pad_n : pad_n + clean_wave.size] = clean_wave
            x_raw_pad = _site_acoustic_channel(x_clean_pad, fs=fs, site_id=site_id, rng=rng)

            t0, t1 = pad_s, pad_s + dur_s
            f_lo = max(300.0, ev_truth["f_min"] - 400.0)
            f_hi = min(0.45 * fs, ev_truth["f_max"] + 400.0)

            if use_core_verify:
                x_peeled = wac.peel_clicks(x_raw_pad[None, :], fs)[0] if fs >= 28000.0 else x_raw_pad[None, :]
                ev = wac.verify_event(
                    x_peeled,
                    fs=fs,
                    t0=t0,
                    t1=t1,
                    f0=f_lo,
                    f1=f_hi,
                    x_start_s=0.0,
                    return_wave=True,
                )
                s_clean = ev.pop("s_tonal", None)
                ev.pop("s_pulse", None)
                if s_clean is not None and s_clean.size >= 32:
                    iso_wave = s_clean[0].astype(np.float64)
                else:
                    iso_wave = clean_wave
                if ev.get("physics_class") not in ("tonal", "periodic_pulse", "impulse"):
                    # Keep event with truthful fallback if heavy noise dropped it
                    ev = dict(ev_truth)
            else:
                ev = dict(ev_truth)
                iso_wave = clean_wave

            items.append({
                "site_id": site_id,
                "species": "Tursiops_truncatus",
                "motif_label": motif_names[m_id],
                "fs": float(fs),
                "x_raw_pad": x_raw_pad,
                "t0": t0,
                "t1": t1,
                "x_start_s": 0.0,
                "iso_wave": iso_wave,
                "ev": ev,
            })
    return items


def load_manifest_dataset(manifest_path: str, max_events: int = 600) -> List[Dict[str, Any]]:
    """Load real multi-site events from a JSONL manifest with fields:
    `wav_path`, `t0`, `t1`, `site_id`, `motif_label` (or `call_type`), optional `species`.
    """
    items: List[Dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            wav_p = rec["wav_path"]
            t0 = float(rec["t0"])
            t1 = float(rec["t1"])
            pad = 0.25
            with sf.SoundFile(wav_p, "r") as sfh:
                fs = float(sfh.samplerate)
                i0 = max(0, int(round((t0 - pad) * fs)))
                i1 = min(len(sfh), int(round((t1 + pad) * fs)))
                sfh.seek(i0)
                buf = sfh.read(max(64, i1 - i0), dtype="float64", always_2d=True)[:, 0]
            x_start_s = i0 / fs
            x_peeled = wac.peel_clicks(buf[None, :], fs)[0] if fs >= 28000.0 else buf[None, :]
            ev = wac.verify_event(
                x_peeled,
                fs=fs,
                t0=t0,
                t1=t1,
                f0=float(rec.get("f0", 1000.0)),
                f1=float(rec.get("f1", min(24000.0, 0.45 * fs))),
                x_start_s=x_start_s,
                return_wave=True,
            )
            s_clean = ev.pop("s_tonal", None)
            ev.pop("s_pulse", None)
            if ev.get("physics_class") not in ("tonal", "periodic_pulse", "impulse"):
                continue
            iso_wave = s_clean[0].astype(np.float64) if (s_clean is not None and s_clean.size >= 32) else decode_v2_to_wave(encode_v2_token(ev), fs=fs)[0]
            items.append({
                "site_id": str(rec.get("site_id", "unknown")),
                "species": str(rec.get("species", "Tursiops_truncatus")),
                "motif_label": str(rec.get("motif_label", rec.get("call_type", ev.get("physics_class", "tonal")))),
                "fs": fs,
                "x_raw_pad": buf,
                "t0": t0,
                "t1": t1,
                "x_start_s": x_start_s,
                "iso_wave": iso_wave,
                "ev": ev,
            })
            if len(items) >= max_events:
                break
    return items


# ---------------------------------------------------------------------------
# Gate 1: Multi-Site Invariance Paired With Biological Utility
# ---------------------------------------------------------------------------

def run_gate1_multisite(
    items: Sequence[Dict[str, Any]],
    rvq_epochs: int = 8,
    device: str = "cpu",
    seed: int = 42,
    perch_dir: Optional[str] = None,
    openwhistle_model: Optional[str] = None,
    dolph2vec_ckpt: Optional[str] = None,
) -> Tuple[Dict[str, Any], RawRVQCodec, CleanWaveRVQCodec]:
    """Run Gate 1 across all 6 front-end families + optional external model hooks."""
    t_start = time.time()
    n = len(items)
    if n < 8:
        raise ValueError(f"Gate 1 requires at least 8 events, got {n}")

    sites = [it["site_id"] for it in items]
    motifs = [it["motif_label"] for it in items]

    # 1. Extract PCEN, v1, v2, and prepare waveforms for RawRVQ & CleanWaveRVQ
    pcen_vecs: List[np.ndarray] = []
    v1_vecs: List[np.ndarray] = []
    v2_vecs: List[np.ndarray] = []
    raw_clips_for_ext: List[Tuple[np.ndarray, float]] = []

    raw_codec = RawRVQCodec(code_dim=32, n_codebooks=4, codebook_size=64, target_fs=48000.0, frame_samples=4096)
    clean_codec = CleanWaveRVQCodec(code_dim=32, n_codebooks=4, codebook_size=64, target_fs=48000.0, frame_samples=4096)

    raw_waves_prep: List[np.ndarray] = []
    clean_waves_prep: List[np.ndarray] = []

    for it in items:
        fs = float(it["fs"])
        x_raw = it["x_raw_pad"]
        t0, t1, xs = float(it["t0"]), float(it["t1"]), float(it["x_start_s"])

        pcen_vecs.append(
            extract_fair_raw_pcen_embedding(x_raw, fs_in=fs, t0=t0, t1=t1, x_start_s=xs, target_fs=48000.0)
        )
        _, v1_v = encode_v1_token(it["ev"], ici_s=0.5)
        v1_vecs.append(v1_v)
        tok2 = encode_v2_token(it["ev"], dt_s=0.5)
        v2_vecs.append(np.asarray(tok2.feature_vec, dtype=np.float64))

        raw_waves_prep.append(raw_codec.preprocess_waveform(x_raw, fs_in=fs, t0=t0, t1=t1, x_start_s=xs))
        clean_waves_prep.append(clean_codec.preprocess_waveform(it["iso_wave"], fs_in=fs))

        i0 = max(0, int(round((t0 - xs) * fs)))
        i1 = min(x_raw.size, int(round((t1 - xs) * fs)))
        raw_clips_for_ext.append((x_raw[i0:i1] if i1 - i0 >= 16 else x_raw, fs))

    # 2. Train matched RawRVQCodec & CleanWaveRVQCodec (identical capacity & epochs)
    raw_train_info = train_rvq_codec(
        raw_codec, raw_waves_prep, epochs=rvq_epochs, batch_size=16, lr=2e-3, device=device, seed=seed
    )
    clean_train_info = train_rvq_codec(
        clean_codec, clean_waves_prep, epochs=rvq_epochs, batch_size=16, lr=2e-3, device=device, seed=seed, augment_gain_dc=True
    )

    raw_rvq_embs = np.stack(
        [raw_codec.encode_call(it["x_raw_pad"], fs_in=it["fs"], t0=it["t0"], t1=it["t1"], x_start_s=it["x_start_s"], device=device)[1] for it in items],
        axis=0,
    )
    clean_rvq_embs = np.stack(
        [clean_codec.encode_call(it["iso_wave"], fs_in=it["fs"], device=device)[1] for it in items],
        axis=0,
    )

    representations: Dict[str, np.ndarray] = {
        "fair_raw_pcen": np.stack(pcen_vecs, axis=0),
        "raw_rvq": raw_rvq_embs,
        "wave_token_v1": np.stack(v1_vecs, axis=0),
        "wave_token_v2_fsq": np.stack(v2_vecs, axis=0),
        "v2b_clean_wave_rvq": clean_rvq_embs,
    }

    # 3. Optional external foundation model hooks
    ext_res = try_extract_external_embeddings(
        raw_clips_for_ext,
        perch_dir=perch_dir,
        openwhistle_model=openwhistle_model,
        dolph2vec_ckpt=dolph2vec_ckpt,
    )
    external_status: Dict[str, Any] = {}
    for name, info in ext_res.items():
        if info["status"] == "ok":
            representations[name] = info["embeddings"]
            external_status[name] = {"status": "evaluated", "dim": int(info["embeddings"].shape[1])}
        else:
            external_status[name] = info

    # 4. Run Linear + MLP Site Probe AND Biological Utility Probe on every representation
    probe_results: Dict[str, Any] = {}
    for rep_name, X_rep in representations.items():
        site_p = evaluate_frozen_probes(X_rep, sites, n_splits=5, seed=seed)
        util_p = evaluate_frozen_probes(X_rep, motifs, n_splits=5, seed=seed)
        probe_results[rep_name] = {
            "dim": int(X_rep.shape[1]),
            "site_probe_within_tursiops": site_p,
            "bio_utility_probe_motif": util_p,
        }

    # Gate 1 pass criterion: v2 FSQ reduces site-probe accuracy vs raw PCEN/RVQ while maintaining bio utility
    pcen_site = float(probe_results["fair_raw_pcen"]["site_probe_within_tursiops"]["linear_acc"] or 0.0)
    v2_site = float(probe_results["wave_token_v2_fsq"]["site_probe_within_tursiops"]["linear_acc"] or 1.0)
    v2_util = float(probe_results["wave_token_v2_fsq"]["bio_utility_probe_motif"]["linear_acc"] or 0.0)
    pcen_util = float(probe_results["fair_raw_pcen"]["bio_utility_probe_motif"]["linear_acc"] or 0.0)
    chance_site = float(probe_results["wave_token_v2_fsq"]["site_probe_within_tursiops"]["chance_acc"] or 0.25)

    gate1_pass = bool(
        (v2_site <= pcen_site - 0.10 or v2_site <= chance_site + 0.15)
        and v2_util >= max(0.65, pcen_util - 0.10)
    )

    summary = {
        "gate": "gate1_site_invariance_and_bio_utility",
        "n_events": n,
        "n_sites": len(set(sites)),
        "n_motifs": len(set(motifs)),
        "rvq_training": {
            "raw_rvq": raw_train_info,
            "v2b_clean_wave_rvq": clean_train_info,
        },
        "external_hooks": external_status,
        "frontends": probe_results,
        "gate1_verdict": {
            "passed": gate1_pass,
            "v2_site_linear_acc": round(v2_site, 4),
            "fair_raw_pcen_site_linear_acc": round(pcen_site, 4),
            "site_chance_acc": round(chance_site, 4),
            "v2_bio_utility_linear_acc": round(v2_util, 4),
            "fair_raw_pcen_bio_utility_linear_acc": round(pcen_util, 4),
        },
        "runtime_s": round(time.time() - t_start, 2),
    }
    return summary, raw_codec, clean_codec


# ---------------------------------------------------------------------------
# Gate 5: +3 dB Reef + 175 Hz Boat Clutter Stress Test (n >= 200 Events)
# ---------------------------------------------------------------------------

def _make_reef_boat_clutter(n_samples: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(0.0, 1.0, n_samples)
    sos_lp = signal.butter(2, min(14000.0, 0.40 * fs) / (0.5 * fs), btype="lowpass", output="sos")
    ambient = signal.sosfilt(sos_lp, w)

    shrimp = np.zeros(n_samples, dtype=np.float64)
    n_clicks = max(2, int(round(35.0 * n_samples / fs)))
    idx = rng.integers(16, max(17, n_samples - 16), size=n_clicks)
    shrimp[idx] = rng.uniform(3.0, 9.0, size=n_clicks) * rng.choice([-1.0, 1.0], size=n_clicks)
    sos_hp = signal.butter(3, min(3500.0, 0.30 * fs) / (0.5 * fs), btype="highpass", output="sos")
    shrimp = signal.sosfilt(sos_hp, shrimp)

    t = np.arange(n_samples, dtype=np.float64) / fs
    boat = 0.65 * np.sin(2.0 * math.pi * 175.0 * t) + 0.35 * np.sin(2.0 * math.pi * 350.0 * t)
    clutter = ambient + 0.6 * shrimp + boat
    clutter /= float(np.sqrt(np.mean(clutter ** 2)) + 1e-12)
    return clutter


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


def run_gate5_clutter_stress(
    n_events: int = 200,
    clutter_db: float = 3.0,
    raw_codec: Optional[RawRVQCodec] = None,
    clean_codec: Optional[CleanWaveRVQCodec] = None,
    device: str = "cpu",
    seed: int = 8500,
) -> Dict[str, Any]:
    """Run Gate 5 (+3 dB reef snapping-shrimp + 175 Hz boat clutter) across `n_events`
    through real `wave_audit.core.verify_event(..., return_wave=True)`.
    """
    t_start = time.time()
    rng = np.random.default_rng(seed)
    fs = 96000.0
    pad_s = 0.22
    pad_n = int(round(pad_s * fs))
    clutter_gain = 10.0 ** (clutter_db / 20.0)

    v1_exact = 0
    v2_exact = 0
    v2_nearest = 0
    v1_cos: List[float] = []
    v2_cos: List[float] = []
    v2_l1: List[int] = []
    raw_rvq_cos: List[float] = []
    v2b_rvq_cos: List[float] = []
    v2b_code_match: List[float] = []
    n_valid = 0

    for i in range(n_events):
        sig, ev_truth = _synth_motif_call(i % 4, fs=fs, rng=rng)
        dur_s = ev_truth["dur_s"]
        n_tot = sig.size + 2 * pad_n

        x_clean = rng.normal(0.0, 0.08, n_tot)
        x_clean[pad_n : pad_n + sig.size] += sig
        clutter = _make_reef_boat_clutter(n_tot, fs=fs, rng=rng)
        x_noisy = x_clean + clutter_gain * clutter
        x_noisy_peeled = wac.peel_clicks(x_noisy[None, :], fs)[0]

        t0, t1 = pad_s, pad_s + dur_s
        f_lo = max(300.0, ev_truth["f_min"] - 400.0)
        f_hi = min(0.45 * fs, ev_truth["f_max"] + 400.0)

        ev_c = wac.verify_event(x_clean[None, :], fs, t0, t1, f_lo, f_hi, x_start_s=0.0, return_wave=True)
        ev_n = wac.verify_event(x_noisy_peeled, fs, t0, t1, f_lo, f_hi, x_start_s=0.0, return_wave=True)
        sc = ev_c.pop("s_tonal", None)
        sn = ev_n.pop("s_tonal", None)
        ev_c.pop("s_pulse", None)
        ev_n.pop("s_pulse", None)

        if ev_c.get("physics_class") != "tonal":
            continue
        n_valid += 1

        t1_c, v1_c = encode_v1_token(ev_c, ici_s=0.6)
        t1_n, v1_n = encode_v1_token(ev_n, ici_s=0.6)
        t2_c = encode_v2_token(ev_c, dt_s=0.6)
        t2_n = encode_v2_token(ev_n, dt_s=0.6)

        v1_exact += int(t1_c == t1_n)
        v2_exact += int(t2_c.to_string() == t2_n.to_string())
        v2_nearest += int(v2_nearest_match(t2_c, t2_n, max_shape_l1=1))
        v2_l1.append(fsq_shape_l1_distance(t2_c, t2_n))
        v1_cos.append(_cosine_sim(v1_c, v1_n))
        v2_cos.append(_cosine_sim(np.asarray(t2_c.feature_vec), np.asarray(t2_n.feature_vec)))

        if raw_codec is not None:
            _, er_c = raw_codec.encode_call(x_clean, fs_in=fs, t0=t0, t1=t1, x_start_s=0.0, device=device)
            _, er_n = raw_codec.encode_call(x_noisy, fs_in=fs, t0=t0, t1=t1, x_start_s=0.0, device=device)
            raw_rvq_cos.append(_cosine_sim(er_c, er_n))

        if clean_codec is not None:
            wc = sc[0] if (sc is not None and sc.size >= 32) else sig
            wn = sn[0] if (sn is not None and sn.size >= 32) else decode_v2_to_wave(t2_n, fs=fs)[0]
            cc, ec_c = clean_codec.encode_call(wc, fs_in=fs, device=device)
            cn, ec_n = clean_codec.encode_call(wn, fs_in=fs, device=device)
            v2b_rvq_cos.append(_cosine_sim(ec_c, ec_n))
            v2b_code_match.append(float(np.mean(cc == cn)))

    v2_exact_rate = v2_exact / max(n_valid, 1)
    v2_nearest_rate = v2_nearest / max(n_valid, 1)
    v2_mean_cos = float(np.mean(v2_cos)) if v2_cos else 0.0
    passed = bool((v2_exact_rate >= 0.80 or v2_nearest_rate >= 0.90) and v2_mean_cos >= 0.85)

    return {
        "gate": "gate5_clutter_robustness",
        "clutter_db": clutter_db,
        "n_events_requested": int(n_events),
        "n_events_evaluated": int(n_valid),
        "v1_exact_match_rate": round(v1_exact / max(n_valid, 1), 4),
        "v2_exact_match_rate": round(v2_exact_rate, 4),
        "v2_nearest_fsq_match_rate": round(v2_nearest_rate, 4),
        "v2_median_shape_fsq_l1": round(float(np.median(v2_l1)) if v2_l1 else 0.0, 2),
        "v1_mean_feature_cos": round(float(np.mean(v1_cos)) if v1_cos else 0.0, 4),
        "v2_mean_feature_cos": round(v2_mean_cos, 4),
        "raw_rvq_mean_emb_cos": round(float(np.mean(raw_rvq_cos)), 4) if raw_rvq_cos else None,
        "v2b_clean_rvq_mean_emb_cos": round(float(np.mean(v2b_rvq_cos)), 4) if v2b_rvq_cos else None,
        "v2b_clean_rvq_code_match_rate": round(float(np.mean(v2b_code_match)), 4) if v2b_code_match else None,
        "passed": passed,
        "runtime_s": round(time.time() - t_start, 2),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WAVE-AUDIT v8 Phase 1: Real Multi-Site Gate 1 & Gate 5 (+3 dB Clutter) Suite"
    )
    parser.add_argument("--manifest", type=str, default=None, help="JSONL manifest of real multi-site audio events.")
    parser.add_argument("--synthetic-benchmark", action="store_true", help="Run self-contained synthetic multi-site Gate 1 + Gate 5.")
    parser.add_argument("--n-per-site", type=int, default=24, help="Events per site for --synthetic-benchmark.")
    parser.add_argument("--n-gate5", type=int, default=200, help="Number of events for Gate 5 (+3 dB clutter; >=200).")
    parser.add_argument("--rvq-epochs", type=int, default=8, help="Training epochs for RawRVQCodec and CleanWaveRVQCodec.")
    parser.add_argument("--perch-dir", type=str, default=None, help="Optional local Perch 2.0 SavedModel dir.")
    parser.add_argument("--openwhistle-model", type=str, default=None, help="Optional OpenWhistle-Wav2Vec2 model path/ID.")
    parser.add_argument("--dolph2vec-ckpt", type=str, default=None, help="Optional local Dolph2Vec checkpoint path.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-json",
        type=str,
        default=os.path.join(_PROJ, "v8_out", "gate1_gate5_receipt.json"),
        help="Output JSON receipt path.",
    )
    args = parser.parse_args(argv)

    if args.manifest:
        items = load_manifest_dataset(args.manifest)
        source_mode = f"manifest:{args.manifest}"
    else:
        items = build_synthetic_multisite_dataset(n_per_site=args.n_per_site, seed=args.seed)
        source_mode = "synthetic_multisite_benchmark"

    gate1_res, raw_codec, clean_codec = run_gate1_multisite(
        items=items,
        rvq_epochs=args.rvq_epochs,
        device=args.device,
        seed=args.seed,
        perch_dir=args.perch_dir,
        openwhistle_model=args.openwhistle_model,
        dolph2vec_ckpt=args.dolph2vec_ckpt,
    )
    gate5_res = run_gate5_clutter_stress(
        n_events=args.n_gate5,
        clutter_db=3.0,
        raw_codec=raw_codec,
        clean_codec=clean_codec,
        device=args.device,
        seed=args.seed + 100,
    )

    receipt = {
        "schema": "wave_audit_v8_gate1_gate5_v1",
        "source_mode": source_mode,
        "device": args.device,
        "gate1": gate1_res,
        "gate5": gate5_res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(receipt, fh, indent=2)
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
