#!/usr/bin/env python3
"""WAVE-AUDIT v8 Local Audio Demo Generator ("Dolphin Music").

Generates 3 clean, audible 48 kHz WAV compositions directly from the trained
segregated `WaveGPT` (`compact_3m`) checkpoints via deterministic `decode_v2_to_wave`
C^2 spline synthesis:
  1. `01_wavegpt_v8_open_freeform.wav` (~22 s free-form `v8_open`)
  2. `02_wavegpt_v8_research_ambracia_continuation.wav` (6 real `002.wav` seed tokens -> 0.8 s gap -> ~20 s `v8_research`)
  3. `03_wavegpt_v8_open_vs_research_duet.wav` (same 6-token seed -> 12 s `v8_open` -> 1.0 s gap -> 12 s `v8_research`)

Saves `audio_demos_manifest.json` with exact durations, event class counts,
frequency ranges, and peak/RMS levels. Makes ZERO edits to existing files.
"""
from __future__ import annotations

import json
import math
import os
import sys
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

from wave_audit.wave_gpt import DEFAULT_V2_VOCAB, WaveGPT, WaveGPTConfig
from wave_audit.wave_token_v2 import (
    decode_v2_to_wave,
    dequantize_dur_bin,
    dequantize_log_f0_med,
    parse_v2_token,
)

FS_OUT = 48000.0
TARGET_PEAK = 10.0 ** (-3.0 / 20.0)  # -3 dBFS (~0.7079)


def load_wavegpt_checkpoint(ckpt_path: str, device: str) -> Tuple[WaveGPT, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(ckpt["config"])
    cfg_d["factor_vocab_sizes"] = tuple(int(v) for v in cfg_d["factor_vocab_sizes"])
    cfg = WaveGPTConfig(**cfg_d)
    model = WaveGPT(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _top_p_sample(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> int:
    # Mask <PAD>=0, <BOS>=1, <UNK>=2 so every generated token is physically valid
    l = logits.clone().float()
    l[:3] = -1e9
    l = l / max(temperature, 1e-3)
    probs = torch.softmax(l, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    mask = cum > top_p
    mask[0] = False
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / torch.clamp(sorted_probs.sum(), min=1e-12)
    pick = int(torch.multinomial(sorted_probs, 1, generator=gen).item())
    return int(sorted_idx[pick].item())


def _sample_continuation(
    model: WaveGPT,
    seed_tokens: Sequence[Dict[str, Any]],
    target_dur_s: float,
    temperature: float = 0.9,
    top_p: float = 0.92,
    seed: int = 2026,
    device: str = "cpu",
    max_steps: int = 160,
) -> List[Tuple[str, float]]:
    """Autoregressively sample `(token_v2_str, dt_s)` events until cumulative timeline reaches `target_dur_s`."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if seed_tokens:
        ids_np, dts_np = DEFAULT_V2_VOCAB.encode_sequence(seed_tokens, prepend_bos=True)
    else:
        ids_np = np.asarray([DEFAULT_V2_VOCAB.bos_ids()], dtype=np.int64)
        dts_np = np.asarray([0.0], dtype=np.float32)

    ids_list = ids_np.tolist()
    dts_list = dts_np.tolist()
    generated: List[Tuple[str, float]] = []
    elapsed_s = 0.0
    tau0 = float(model.cfg.dt_tau0_s)

    with torch.no_grad():
        for _ in range(max_steps):
            if elapsed_s >= target_dur_s:
                break
            ctx_ids = ids_list[-(model.cfg.max_seq_len - 1) :]
            ctx_dts = dts_list[-(model.cfg.max_seq_len - 1) :]
            ids_t = torch.tensor([ctx_ids], dtype=torch.long, device=device)
            dt_t = torch.tensor([ctx_dts], dtype=torch.float32, device=device)
            out = model(ids_t, dt_s=dt_t, return_hidden=False)

            next_ids = [
                _top_p_sample(out["factor_logits"][f][0, -1], temperature=temperature, top_p=top_p, gen=gen)
                for f in range(model.n_factors)
            ]
            tok_str = DEFAULT_V2_VOCAB.decode_ids(next_ids)
            parsed = parse_v2_token(tok_str)

            # Predict continuous inter-call gap dt_s from dt_head, respecting OVL flag
            dt_mu = float(out["dt_params"][0, -1, 0].item())
            dt_pred = tau0 * (math.exp(float(np.clip(dt_mu, 0.0, 3.6))) - 1.0)
            if parsed["timing_bin"] == "OVL" or parsed["overlap_flag"] == "OV1":
                dt_use = -0.05
            else:
                dt_use = float(np.clip(dt_pred, 0.06, 0.85))

            dur_est = dequantize_dur_bin(parsed["dur_bin"])
            generated.append((tok_str, dt_use))
            ids_list.append(next_ids)
            dts_list.append(dt_use)
            elapsed_s += max(0.05, dur_est + max(0.0, dt_use))

    return generated


def _render_events(
    events: Sequence[Tuple[str, float]],
    fs: float = FS_OUT,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render a list of `(token_v2_str, dt_s)` events into a clean 48 kHz waveform."""
    clips: List[Tuple[int, np.ndarray]] = []
    cls_counts: Counter = Counter()
    f_vals: List[float] = []
    cursor_s = 0.05

    for idx, (tok_str, dt_s) in enumerate(events):
        parsed = parse_v2_token(tok_str)
        cls_p = parsed["cls_phys"]
        f_med = dequantize_log_f0_med(parsed["log_f0_med"])
        # Clamp ultrasonic frequencies gently below 48 kHz Nyquist (20 kHz) so clicks/whistles stay audible
        override_f = min(f_med, 19500.0) if f_med > 19500.0 else None
        w, meta = decode_v2_to_wave(tok_str, fs=fs, amplitude=0.85, override_f_med_hz=override_f)
        # Apply smooth 5 ms edge fades to guarantee click-free playback
        fade_n = min(w.size // 4, int(round(0.005 * fs)))
        if fade_n > 2:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n)))
            w[:fade_n] *= ramp
            w[-fade_n:] *= ramp[::-1]

        if idx > 0:
            cursor_s = max(0.02, cursor_s + dt_s)
        start_i = int(round(cursor_s * fs))
        clips.append((start_i, w))
        cursor_s = (start_i + w.size) / fs

        cls_counts[cls_p] += 1
        f0_arr = meta.get("f0_t")
        if f0_arr is not None and len(f0_arr) > 0:
            f_vals.extend([float(np.min(f0_arr)), float(np.max(f0_arr))])
        else:
            f_vals.append(float(override_f or f_med))

    total_n = max((s + w.size for s, w in clips), default=int(fs)) + int(0.10 * fs)
    buf = np.zeros(total_n, dtype=np.float64)
    for s, w in clips:
        buf[s : s + w.size] += w

    stats = {
        "n_events": len(events),
        "class_counts": dict(cls_counts),
        "f_min_hz": round(float(min(f_vals)), 1) if f_vals else 0.0,
        "f_max_hz": round(float(max(f_vals)), 1) if f_vals else 0.0,
    }
    return buf, stats


def _finalize_and_save(wav_path: str, buf: np.ndarray, fs: float = FS_OUT) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    x = np.asarray(buf, dtype=np.float64).copy()
    x -= float(np.mean(x))
    pk = float(np.max(np.abs(x)) + 1e-12)
    x = x * (TARGET_PEAK / pk)
    # 5 ms global fade in/out
    fade_n = min(x.size // 10, int(round(0.005 * fs)))
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n)))
        x[:fade_n] *= ramp
        x[-fade_n:] *= ramp[::-1]

    sf.write(wav_path, x.astype(np.float32), int(fs), subtype="PCM_16")
    pk_out = float(np.max(np.abs(x)))
    rms_out = float(np.sqrt(np.mean(x ** 2)))
    return {
        "path": wav_path,
        "sample_rate_hz": int(fs),
        "duration_s": round(x.size / fs, 3),
        "peak_linear": round(pk_out, 4),
        "peak_dbfs": round(20.0 * math.log10(max(pk_out, 1e-12)), 2),
        "rms_linear": round(rms_out, 4),
        "rms_dbfs": round(20.0 * math.log10(max(rms_out, 1e-12)), 2),
    }


def load_ambracia_002_seed_tokens(sealed_zip: str, n_seed: int = 6) -> List[Dict[str, Any]]:
    """Read-only extraction of 6 real audible tonal/whistle tokens from 002.wav inside sealed_eval_bundle.zip."""
    with zipfile.ZipFile(sealed_zip, "r") as zf:
        raw = zf.read("ambracia_002_sealed.jsonl").decode("utf-8")
    recs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    # Pick 6 consecutive/nearby clear audible tonal whistles (4-16 kHz, dur >= 0.15 s)
    tonals = [
        r for r in recs
        if r.get("physics_class") == "tonal"
        and 4000.0 <= float(r.get("f_median") or 0.0) <= 16000.0
        and float(r.get("dur_s") or 0.0) >= 0.15
    ]
    return tonals[10 : 10 + n_seed] if len(tonals) >= 10 + n_seed else tonals[:n_seed]


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(_PROJ, "hydro-analyse", "ergebnisse", "explorativ", "wave_v8_results", "audio_demos")
    os.makedirs(out_dir, exist_ok=True)

    ckpt_open = os.path.join(_PROJ, "wave_audit", "weights_v8_open", "wave_gpt_v8_open_compact_3m.pt")
    ckpt_res = os.path.join(_PROJ, "wave_audit", "weights_v8_research", "wave_gpt_v8_research_compact_3m.pt")
    sealed_zip = os.path.join(_PROJ, "hydro-analyse", "ergebnisse", "explorativ", "wave_v8_results", "sealed_eval_bundle.zip")

    print(f"[DOLPHIN-MUSIC] Loading checkpoints on {device}...", flush=True)
    m_open, meta_open = load_wavegpt_checkpoint(ckpt_open, device)
    m_res, meta_res = load_wavegpt_checkpoint(ckpt_res, device)

    seed_recs = load_ambracia_002_seed_tokens(sealed_zip, n_seed=6)
    seed_pairs = [(r["token_v2"], float(np.clip(r.get("dt_s") or 0.18, 0.08, 0.45))) for r in seed_recs]
    seed_wave, seed_stats = _render_events(seed_pairs, fs=FS_OUT)

    # 1. 01_wavegpt_v8_open_freeform.wav (~22 s free-form from v8_open)
    ev1 = _sample_continuation(m_open, seed_tokens=[], target_dur_s=22.0, temperature=0.9, top_p=0.92, seed=8001, device=device)
    w1, st1 = _render_events(ev1, fs=FS_OUT)
    f1 = _finalize_and_save(os.path.join(out_dir, "01_wavegpt_v8_open_freeform.wav"), w1, fs=FS_OUT)
    f1.update({"model": "v8_open_compact_3m", "license_tier": meta_open.get("license_tier"), **st1})

    # 2. 02_wavegpt_v8_research_ambracia_continuation.wav (6-token 002.wav seed -> 0.8 s gap -> ~20 s v8_research)
    ev2 = _sample_continuation(m_res, seed_tokens=seed_recs, target_dur_s=20.0, temperature=0.9, top_p=0.92, seed=8002, device=device)
    w2_cont, st2_cont = _render_events(ev2, fs=FS_OUT)
    gap_08 = np.zeros(int(round(0.8 * FS_OUT)), dtype=np.float64)
    w2 = np.concatenate([seed_wave, gap_08, w2_cont])
    c2 = Counter(seed_stats["class_counts"]) + Counter(st2_cont["class_counts"])
    f2 = _finalize_and_save(os.path.join(out_dir, "02_wavegpt_v8_research_ambracia_continuation.wav"), w2, fs=FS_OUT)
    f2.update({
        "model": "v8_research_compact_3m",
        "license_tier": meta_res.get("license_tier"),
        "seed_events": len(seed_pairs),
        "continuation_events": st2_cont["n_events"],
        "n_events": len(seed_pairs) + st2_cont["n_events"],
        "class_counts": dict(c2),
        "f_min_hz": min(seed_stats["f_min_hz"], st2_cont["f_min_hz"]),
        "f_max_hz": max(seed_stats["f_max_hz"], st2_cont["f_max_hz"]),
    })

    # 3. 03_wavegpt_v8_open_vs_research_duet.wav (same 6-token seed -> 12 s v8_open -> 1.0 s gap -> 12 s v8_research)
    ev3_open = _sample_continuation(m_open, seed_tokens=seed_recs, target_dur_s=12.0, temperature=0.9, top_p=0.92, seed=8003, device=device)
    ev3_res = _sample_continuation(m_res, seed_tokens=seed_recs, target_dur_s=12.0, temperature=0.9, top_p=0.92, seed=8004, device=device)
    w3_open, st3_open = _render_events(ev3_open, fs=FS_OUT)
    w3_res, st3_res = _render_events(ev3_res, fs=FS_OUT)
    gap_05 = np.zeros(int(round(0.5 * FS_OUT)), dtype=np.float64)
    gap_10 = np.zeros(int(round(1.0 * FS_OUT)), dtype=np.float64)
    w3 = np.concatenate([seed_wave, gap_05, w3_open, gap_10, w3_res])
    c3 = Counter(seed_stats["class_counts"]) + Counter(st3_open["class_counts"]) + Counter(st3_res["class_counts"])
    f3 = _finalize_and_save(os.path.join(out_dir, "03_wavegpt_v8_open_vs_research_duet.wav"), w3, fs=FS_OUT)
    f3.update({
        "models": ["v8_open_compact_3m", "v8_research_compact_3m"],
        "seed_events": len(seed_pairs),
        "open_continuation_events": st3_open["n_events"],
        "research_continuation_events": st3_res["n_events"],
        "n_events": len(seed_pairs) + st3_open["n_events"] + st3_res["n_events"],
        "class_counts": dict(c3),
        "f_min_hz": min(seed_stats["f_min_hz"], st3_open["f_min_hz"], st3_res["f_min_hz"]),
        "f_max_hz": max(seed_stats["f_max_hz"], st3_open["f_max_hz"], st3_res["f_max_hz"]),
    })

    manifest = {
        "schema": "wave_audit_v8_audio_demos_v1",
        "sample_rate_hz": int(FS_OUT),
        "synthesis": "deterministic_decode_v2_to_wave_c2_spline",
        "sampling": {"temperature": 0.9, "top_p": 0.92},
        "ambracia_002_seed_tokens": [p[0] for p in seed_pairs],
        "demos": [f1, f2, f3],
    }
    m_path = os.path.join(out_dir, "audio_demos_manifest.json")
    with open(m_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
