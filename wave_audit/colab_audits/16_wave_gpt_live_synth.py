#!/usr/bin/env python3
"""16_wave_gpt_live_synth.py — Local Real-Time Interactive WAVE-GPT Dolphin Music Synthesizer,
Live Sheet-Music Player, Microphone Whistle Listener, Spectrogram/Oscilloscope & Ocean Soundscape.

Standalone pure-stdlib HTTP server + PyTorch WAVE-GPT (v8_open & v8_research compact_3m,
with automatic v2_poly upgrade when Pass 4 checkpoints are present) + deterministic C^2 spline
48 kHz WAV synthesizer + dark-ocean HTML5/WebAudio/Canvas UI.

Usage:
    python wave_audit/colab_audits/16_wave_gpt_live_synth.py --port 8765
    python wave_audit/colab_audits/16_wave_gpt_live_synth.py --self-test
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal
import torch
import torch.nn.functional as F

# Ensure project root (projects/ambracia-dolphin-acoustics) is importable regardless of CWD
_SCRIPT_PATH = Path(__file__).resolve()
_PROJECT_ROOT = _SCRIPT_PATH.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from wave_audit.wave_gpt import (  # noqa: E402
    DEFAULT_V2_POLY_VOCAB,
    DEFAULT_V2_VOCAB,
    WaveGPT,
    WaveGPTConfig,
    load_wave_gpt_checkpoint,
)
from wave_audit.wave_token_v2 import (  # noqa: E402
    OVERLAP_MS_LABELS,
    decode_v2_to_wave,
    dequantize_log_f0_med,
    encode_v2_token,
    parse_v2_token,
    render_polyphonic_sequence,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

OPEN_CKPT_CANDIDATES = (
    _PROJECT_ROOT / "wave_audit" / "weights_v8_open" / "wave_gpt_v8_open_poly_compact_3m.pt",
    _PROJECT_ROOT / "wave_audit" / "weights_v8_open" / "wave_gpt_v8_open_compact_3m.pt",
)
RESEARCH_CKPT_CANDIDATES = (
    _PROJECT_ROOT / "wave_audit" / "weights_v8_research" / "wave_gpt_v8_research_poly_compact_3m.pt",
    _PROJECT_ROOT / "wave_audit" / "weights_v8_research" / "wave_gpt_v8_research_compact_3m.pt",
)
SEALED_BUNDLE_PATH = (
    _PROJECT_ROOT
    / "hydro-analyse"
    / "ergebnisse"
    / "explorativ"
    / "wave_v8_results"
    / "sealed_eval_bundle.zip"
)
_WORKSPACE_PROJECTS = _PROJECT_ROOT.parent
OCEAN_RESID_CANDIDATES = (
    _WORKSPACE_PROJECTS / "wave-audit-site" / "assets" / "audio" / "whistle_hsbk_resid.wav",
    _WORKSPACE_PROJECTS / "wave-audit-site" / "assets" / "audio_cross" / "sanctsound_reef_resid.wav",
    _WORKSPACE_PROJECTS / "wave-audit-site" / "assets" / "audio" / "type_b_resid.wav",
    _WORKSPACE_PROJECTS / "wave-audit-site" / "assets" / "audio_cross" / "orca_srkw_resid.wav",
)
CHORUS_DEMO_WAV_PATH = (
    _PROJECT_ROOT
    / "hydro-analyse"
    / "ergebnisse"
    / "explorativ"
    / "wave_v8_results"
    / "audio_demos"
    / "04_wavegpt_v8_polyphonic_chorus.wav"
)

OVERLAP_BIN_TO_MS: Dict[str, float] = {
    "OM0": 0.0,
    "OM1": 30.0,
    "OM2": 90.0,
    "OM3": 220.0,
    "OM4": 450.0,
}

SYNTH_FS: float = 48000.0
CONTOUR_POINTS: int = 48
MAX_CONTEXT_EVENTS: int = 64
DEFAULT_TIME_SCALE: float = 0.33  # True bioacoustic 3x time-expansion (0.33x speed + pitch)

# Built-in fallback if sealed_eval_bundle.zip is unavailable
FALLBACK_GREECE_SEED: List[Dict[str, Any]] = [
    {"token_str": "<TON|T_INIT|F09|D4|S3-2-2-1|R0_H2_B0|OV0>", "dt_s": 0.0},
    {"token_str": "<TON|T1|F10|D4|S4-1-2-1|R0_H2_B0|OV0>", "dt_s": 0.22},
    {"token_str": "<TON|T2|F09|D3|S2-4-2-1|R0_H1_B0|OV0>", "dt_s": 0.45},
    {"token_str": "<BZZ|T1|F06|D2|S2-2-2-1|R_HI_BZZ_B0|OV0>", "dt_s": 0.14},
    {"token_str": "<TON|T1|F10|D4|S3-3-1-1|R0_H2_B0|OV0>", "dt_s": 0.28},
    {"token_str": "<TON|T2|F09|D4|S1-3-2-1|R0_H2_B0|OV0>", "dt_s": 0.52},
]


# ---------------------------------------------------------------------------
# Audio & Token Helpers
# ---------------------------------------------------------------------------

def build_real_ocean_loop_wav(
    candidates: Sequence[Path] = OCEAN_RESID_CANDIDATES,
    crossfade_s: float = 1.5,
    lowpass_hz: float = 4500.0,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Load a real quiet underwater residual WAV, apply a warm 4.5 kHz low-pass filter
    and an equal-power 1.5 s loop crossfade, and return (wav_bytes, source_name).
    """
    for path in candidates:
        if not path.exists():
            continue
        try:
            with wave.open(str(path), "rb") as wf:
                n_ch = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                fs = float(wf.getframerate())
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)

            if sampwidth == 2:
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
            else:
                continue

            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            arr = arr - float(np.mean(arr))
            if arr.size < int(fs * 1.0):
                continue

            # Gentle warm low-pass at 4.5 kHz so residual sounds like warm Mediterranean water
            nyq = 0.5 * fs
            cutoff = min(lowpass_hz, 0.45 * fs)
            if cutoff < nyq * 0.98:
                sos = sp_signal.butter(4, cutoff / nyq, btype="low", output="sos")
                arr = sp_signal.sosfiltfilt(sos, arr)

            # Equal-power 1.5 s loop crossfade (sin^2 + cos^2 = 1 -> zero click, zero energy dip)
            fade_n = min(int(round(crossfade_s * fs)), int(0.42 * arr.size))
            if fade_n >= 64:
                theta = np.linspace(0.0, 0.5 * math.pi, fade_n, dtype=np.float64)
                fade_in = np.sin(theta)
                fade_out = np.cos(theta)
                head = arr[:fade_n]
                tail = arr[-fade_n:]
                looped = arr[:-fade_n].copy()
                looped[:fade_n] = head * fade_in + tail * fade_out
            else:
                looped = arr

            peak = float(np.max(np.abs(looped)))
            if peak > 1e-12:
                looped = (looped / peak) * 0.55

            pcm16 = (np.clip(looped, -1.0, 1.0) * 32767.0).astype("<i2")
            buf = io.BytesIO()
            with wave.open(buf, "wb") as out_wf:
                out_wf.setnchannels(1)
                out_wf.setsampwidth(2)
                out_wf.setframerate(int(round(fs)))
                out_wf.writeframes(pcm16.tobytes())
            return buf.getvalue(), path.name
        except Exception:
            continue
    return None, None


def float_wave_to_pcm16_wav_b64(wave_f64: np.ndarray, fs: float = SYNTH_FS) -> Tuple[str, float]:
    """Convert float waveform in [-1, 1] to mono 16-bit PCM WAV bytes encoded as base64."""
    arr = np.asarray(wave_f64, dtype=np.float64).ravel()
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(round(fs)))
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii"), peak


def _balance_rms_loudness(wave_f64: np.ndarray, cls_phys: str, target_peak: float = 0.88) -> np.ndarray:
    """Balance perceived RMS loudness across TON, PUL, CLK, BZZ, and IMP without oversteering.

    Clicks and foraging buzzes are gently lifted out of deep silence but held ~4 dB below
    tonal whistles so they punctuate melodies organically without overwhelming the speakers.
    """
    arr = np.asarray(wave_f64, dtype=np.float64)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr * arr)) + 1e-12)
    if cls_phys in ("CLK", "BZZ", "BUZ", "IMP", "PUL"):
        # ~4 dB gentler than TON whistles (0.63x amplitude) for organic, non-oversteering mix
        target_rms = 0.16 if cls_phys in ("CLK", "IMP") else 0.19
        boost = float(np.clip(target_rms / rms, 1.0, 3.0))
        arr = np.tanh(arr * boost)
        eff_peak = target_peak * 0.63  # -4 dB relative to TON peak
    else:
        eff_peak = target_peak
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-12:
        arr = (arr / peak) * eff_peak
    return arr


def synthesize_token_payload(
    token_str: str,
    dt_s: float,
    fs: float = SYNTH_FS,
    source: str = "wave_gpt",
    time_scale: float = DEFAULT_TIME_SCALE,
    voice_slot: Optional[int] = None,
    harm_bin: Optional[str] = None,
    overlap_ms_bin: Optional[str] = None,
    add_ocean_reverb: bool = False,
) -> Dict[str, Any]:
    """Decode a canonical WAVE-Token v2 / v2_poly string into a true-physics 48 kHz PCM16 WAV.

    True bioacoustic time-expansion (`time_scale`, e.g. 0.33 = 3x slower + 3x lower pitch)
    is applied in WebAudio via `source.playbackRate.value = time_scale` so clicks, buzzes,
    and whistles remain 100% physically intact!
    """
    parsed = parse_v2_token(token_str)
    cls_phys = str(parsed["cls_phys"])

    # Map BUZ -> BZZ for synthesis so terminal buzzes render with crisp buzz clicks
    synth_dict = dict(parsed)
    if synth_dict["cls_phys"] == "BUZ":
        synth_dict["cls_phys"] = "BZZ"

    resolved_harm = harm_bin or parsed.get("harm_bin") or "H0"
    resolved_voice = int(voice_slot) if voice_slot is not None else int(parsed.get("voice_slot", 0))
    resolved_voice = int(np.clip(resolved_voice, 0, 3))
    resolved_om = overlap_ms_bin or parsed.get("overlap_ms_bin") or "OM0"
    overlap_ms = float(OVERLAP_BIN_TO_MS.get(resolved_om, 0.0))
    if overlap_ms == 0.0 and parsed.get("overlap_flag") == "OV1":
        overlap_ms = 90.0

    t_scale = float(np.clip(time_scale, 0.15, 2.0))
    true_f_med = float(dequantize_log_f0_med(synth_dict["log_f0_med"]))

    # Render true physics waveform with multi-harmonic brightness (H0..H3) & optional underwater reverb
    wave_f64, meta = decode_v2_to_wave(
        synth_dict,
        fs=fs,
        amplitude=0.88,
        override_f_med_hz=None,
        harm_bin=resolved_harm,
        add_ocean_reverb=bool(add_ocean_reverb),
    )
    wave_f64 = _balance_rms_loudness(wave_f64, cls_phys=cls_phys, target_peak=0.88)
    wav_b64, peak_abs = float_wave_to_pcm16_wav_b64(wave_f64, fs=fs)
    rms_val = float(np.sqrt(np.mean(wave_f64 * wave_f64))) if wave_f64.size else 0.0

    f0_t_true = np.asarray(meta["f0_t"], dtype=np.float64)
    if f0_t_true.size >= 2:
        idx = np.linspace(0, f0_t_true.size - 1, CONTOUR_POINTS)
        contour_hz = [round(float(v), 1) for v in np.interp(idx, np.arange(f0_t_true.size), f0_t_true)]
    else:
        contour_hz = [round(true_f_med, 1)] * CONTOUR_POINTS

    return {
        "token_str": token_str,
        "cls_phys": cls_phys,
        "f0_hz": round(true_f_med, 1),
        "audible_f0_hz": round(true_f_med * t_scale, 1),
        "time_scale": round(t_scale, 3),
        "f_min_hz": round(float(np.min(f0_t_true)) if f0_t_true.size else true_f_med, 1),
        "f_max_hz": round(float(np.max(f0_t_true)) if f0_t_true.size else true_f_med, 1),
        "dur_s": round(float(meta["dur_s"]), 4),
        "dt_s": round(float(max(0.0, dt_s)), 4),
        "contour_hz": contour_hz,
        "wav_b64": wav_b64,
        "peak_abs": round(peak_abs, 4),
        "rms": round(rms_val, 4),
        "source": source,
        "voice_slot": resolved_voice,
        "harm_bin": str(meta.get("harm_bin", resolved_harm)),
        "overlap_ms_bin": resolved_om,
        "overlap_ms": overlap_ms,
        "overlap_flag": str(parsed.get("overlap_flag", "OV0")),
    }


def encode_user_injected_call(inject: Dict[str, Any]) -> Tuple[str, float]:
    """Convert a user-injected whistle/buzz (or live mic contour) into a canonical WAVE-Token v2."""
    shape = str(inject.get("shape", "rising")).strip().lower()
    raw_contour = inject.get("contour_hz")
    f_start = float(inject.get("f0_start_hz", 5000.0))
    f_end = float(inject.get("f0_end_hz", 11000.0))
    f_start = float(np.clip(f_start, 500.0, 21000.0))
    f_end = float(np.clip(f_end, 500.0, 21000.0))

    if isinstance(raw_contour, list) and len(raw_contour) >= 4 and shape not in ("buzz", "foraging_buzz", "bzz"):
        cf = np.clip(np.asarray(raw_contour, dtype=np.float64), 500.0, 22000.0)
        u = np.linspace(0.0, 1.0, cf.size, dtype=np.float64)
        ev = {
            "physics_class": "tonal",
            "contour_t": u,
            "contour_f": cf,
            "f_median": float(np.median(cf)),
            "dur_s": float(np.clip(float(inject.get("dur_s", 0.45)), 0.08, 2.5)),
            "best_k_harmonics": 2,
            "biphonic_detected": False,
        }
        dt_s = float(inject.get("dt_s", 0.14))
        tok = encode_v2_token(ev, dt_s=dt_s)
        return tok.to_string(), dt_s

    u = np.linspace(0.0, 1.0, 32, dtype=np.float64)
    if shape in ("buzz", "foraging_buzz", "bzz"):
        f_mid = 0.5 * (f_start + f_end)
        contour_f = np.full_like(u, f_mid)
        ev = {
            "physics_class": "terminal_buzz",
            "contour_t": u,
            "contour_f": contour_f,
            "f_median": f_mid,
            "dur_s": float(inject.get("dur_s", 0.26)),
            "f_rep_hz": 300.0,
            "best_k_harmonics": 1,
            "biphonic_detected": False,
        }
        dt_s = float(inject.get("dt_s", 0.12))
    elif shape in ("arch", "hill", "convex"):
        f_peak = max(f_start, f_end)
        f_base = min(f_start, f_end)
        if abs(f_peak - f_base) < 500.0:
            f_peak = min(20000.0, f_base * 1.85)
        contour_f = f_base + (f_peak - f_base) * np.sin(math.pi * u)
        ev = {
            "physics_class": "tonal",
            "contour_t": u,
            "contour_f": contour_f,
            "f_median": float(np.median(contour_f)),
            "dur_s": float(inject.get("dur_s", 0.48)),
            "best_k_harmonics": 2,
            "biphonic_detected": False,
        }
        dt_s = float(inject.get("dt_s", 0.16))
    elif shape in ("falling", "down", "downsweep"):
        lo, hi = min(f_start, f_end), max(f_start, f_end)
        contour_f = np.linspace(hi, lo, u.size)
        ev = {
            "physics_class": "tonal",
            "contour_t": u,
            "contour_f": contour_f,
            "f_median": float(np.median(contour_f)),
            "dur_s": float(inject.get("dur_s", 0.42)),
            "best_k_harmonics": 2,
            "biphonic_detected": False,
        }
        dt_s = float(inject.get("dt_s", 0.16))
    elif shape in ("flat", "level"):
        f_mid = 0.5 * (f_start + f_end)
        contour_f = np.full_like(u, f_mid)
        ev = {
            "physics_class": "tonal",
            "contour_t": u,
            "contour_f": contour_f,
            "f_median": f_mid,
            "dur_s": float(inject.get("dur_s", 0.40)),
            "best_k_harmonics": 2,
            "biphonic_detected": False,
        }
        dt_s = float(inject.get("dt_s", 0.16))
    else:
        lo, hi = min(f_start, f_end), max(f_start, f_end)
        if abs(hi - lo) < 400.0:
            hi = min(20000.0, lo * 2.0)
        contour_f = np.linspace(lo, hi, u.size)
        ev = {
            "physics_class": "tonal",
            "contour_t": u,
            "contour_f": contour_f,
            "f_median": float(np.median(contour_f)),
            "dur_s": float(inject.get("dur_s", 0.45)),
            "best_k_harmonics": 2,
            "biphonic_detected": False,
        }
        dt_s = float(inject.get("dt_s", 0.16))

    tok = encode_v2_token(ev, dt_s=dt_s)
    return tok.to_string(), dt_s


def load_greece_002_seed(zip_path: Path = SEALED_BUNDLE_PATH, n_tokens: int = 6) -> List[Dict[str, Any]]:
    """Read-only extraction of a melodic 6-token real Ambracia Gulf `002.wav` seed."""
    if not zip_path.exists():
        return list(FALLBACK_GREECE_SEED[:n_tokens])

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if "ambracia_002_sealed.jsonl" not in zf.namelist():
                return list(FALLBACK_GREECE_SEED[:n_tokens])
            raw_lines = zf.read("ambracia_002_sealed.jsonl").decode("utf-8").splitlines()

        records: List[Dict[str, Any]] = []
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            tok_s = obj.get("token_v2")
            if not isinstance(tok_s, str):
                continue
            dt_val = obj.get("dt_s")
            dt_f = float(dt_val) if (dt_val is not None and math.isfinite(float(dt_val))) else 0.2
            records.append({"token_str": tok_s, "dt_s": max(0.0, dt_f)})

        if len(records) < n_tokens:
            return list(FALLBACK_GREECE_SEED[:n_tokens])

        best_start = 0
        best_ton_count = -1
        for i in range(0, len(records) - n_tokens + 1):
            window = records[i : i + n_tokens]
            ton_cnt = sum(1 for r in window if r["token_str"].startswith("<TON|"))
            if ton_cnt > best_ton_count:
                best_ton_count = ton_cnt
                best_start = i
                if ton_cnt >= 4:
                    break

        chosen = records[best_start : best_start + n_tokens]
        return [
            {"token_str": rec["token_str"], "dt_s": 0.0 if idx == 0 else rec["dt_s"]}
            for idx, rec in enumerate(chosen)
        ]
    except Exception:
        return list(FALLBACK_GREECE_SEED[:n_tokens])


# ---------------------------------------------------------------------------
# WAVE-GPT Real-Time Inference Engine (v2 + seamless v2_poly auto-upgrade)
# ---------------------------------------------------------------------------

class WaveGPTSynthEngine:
    """Loads `v8_open` and `v8_research` compact_3m checkpoints (auto-upgrading to `v2_poly`
    whenever Pass 4 checkpoints exist) for <50 ms live dolphin call generation."""

    def __init__(self, device: str = "auto") -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.vocab = DEFAULT_V2_VOCAB
        self.poly_vocab = DEFAULT_V2_POLY_VOCAB
        self.models: Dict[str, WaveGPT] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

        self._load_best_checkpoint("open", OPEN_CKPT_CANDIDATES)
        self._load_best_checkpoint("research", RESEARCH_CKPT_CANDIDATES)

        if not self.models:
            raise FileNotFoundError(
                f"No WAVE-GPT checkpoints found in {OPEN_CKPT_CANDIDATES} or {RESEARCH_CKPT_CANDIDATES}"
            )

        self.greece_seed_raw = load_greece_002_seed()
        self.ocean_loop_wav, self.ocean_loop_source = build_real_ocean_loop_wav()
        self._warmup()

    def _load_best_checkpoint(self, name: str, candidates: Sequence[Path]) -> None:
        for path in candidates:
            if not path.exists():
                continue
            try:
                model, ckpt = load_wave_gpt_checkpoint(str(path), map_location="cpu")
                model.to(self.device)
                model.eval()
                self.models[name] = model
                self.meta[name] = {
                    "path": str(path),
                    "params": model.count_parameters(),
                    "preset": ckpt.get("preset", "compact_3m"),
                    "stream_mode": model.cfg.stream_mode,
                    "n_factors": len(model.cfg.factor_vocab_sizes),
                    "track": ckpt.get("track", name),
                    "license_tier": ckpt.get("license_tier", ""),
                }
                return
            except Exception as exc:
                print(f"[WARN] Failed loading {path} for '{name}': {exc}", file=sys.stderr)

    def _warmup(self) -> None:
        for name in list(self.models.keys()):
            _ = self.step(context=[], model_name=name, temperature=0.95, time_scale=DEFAULT_TIME_SCALE)

    def _resolve_model_name(self, model_name: Optional[str]) -> str:
        key = (model_name or "open").strip().lower()
        if key in ("v8_open", "open"):
            key = "open"
        elif key in ("v8_research", "research"):
            key = "research"
        if key in self.models:
            return key
        return next(iter(self.models.keys()))

    def get_greece_seed(self, time_scale: float = DEFAULT_TIME_SCALE) -> List[Dict[str, Any]]:
        return [
            synthesize_token_payload(
                item["token_str"],
                item["dt_s"],
                fs=SYNTH_FS,
                source="greece_002",
                time_scale=time_scale,
            )
            for item in self.greece_seed_raw
        ]

    def _encode_context(self, context: Sequence[Any], n_factors: int) -> Tuple[torch.Tensor, torch.Tensor]:
        use_poly = n_factors >= 13
        active_vocab = self.poly_vocab if use_poly else self.vocab

        rows: List[List[int]] = [[1] * n_factors]  # BOS across all factors
        dts: List[float] = [0.0]

        trimmed = list(context)[-MAX_CONTEXT_EVENTS:]
        for item in trimmed:
            if isinstance(item, str):
                tok_str = item
                dt_val = 0.25
            elif isinstance(item, dict):
                tok_str = str(item.get("token_str") or item.get("token_v2_poly") or item.get("token_v2") or item.get("token") or "")
                raw_dt = item.get("dt_s", 0.25)
                dt_val = float(raw_dt) if (raw_dt is not None and math.isfinite(float(raw_dt))) else 0.25
            else:
                continue
            if not tok_str:
                continue
            try:
                ids = active_vocab.encode_event(tok_str)
                if len(ids) > n_factors:
                    ids = ids[:n_factors]
                elif len(ids) < n_factors:
                    ids = ids + [3] * (n_factors - len(ids))
                rows.append(ids)
                dts.append(max(0.0, dt_val))
            except Exception:
                continue

        ids_t = torch.tensor([rows], dtype=torch.long, device=self.device)
        dts_t = torch.tensor([dts], dtype=torch.float32, device=self.device)
        return ids_t, dts_t

    @torch.no_grad()
    def step(
        self,
        context: Sequence[Any],
        model_name: str = "open",
        temperature: float = 0.95,
        time_scale: float = DEFAULT_TIME_SCALE,
        inject: Optional[Dict[str, Any]] = None,
        natural_sampling: bool = False,
    ) -> Dict[str, Any]:
        """Run 1 autoregressive WAVE-GPT step (+ optional user call injection) and synthesize WAV."""
        t0 = time.perf_counter()
        resolved = self._resolve_model_name(model_name)
        model = self.models[resolved]
        temp = float(np.clip(temperature, 0.1, 2.0))
        t_scale = float(np.clip(time_scale, 0.15, 2.0))

        working_ctx = list(context)
        injected_payload: Optional[Dict[str, Any]] = None
        if isinstance(inject, dict) and inject:
            inj_tok, inj_dt = encode_user_injected_call(inject)
            injected_payload = synthesize_token_payload(
                inj_tok,
                inj_dt,
                fs=SYNTH_FS,
                source="user",
                time_scale=t_scale,
            )
            working_ctx.append({"token_str": inj_tok, "dt_s": inj_dt})

        ids_t, dts_t = self._encode_context(working_ctx, n_factors=model.n_factors)

        # Extract recent factor IDs (last 6 events, excluding BOS at index 0) for anti-loop guard
        recent_rows = ids_t[0, 1:, :].tolist()[-6:]
        non_tonal_ids = {
            self.vocab.tok2id["cls_phys"].get(c)
            for c in ("BZZ", "BUZ", "CLK", "IMP", "PUL")
            if c in self.vocab.tok2id["cls_phys"]
        }
        bzz_ids = {
            self.vocab.tok2id["cls_phys"].get(c)
            for c in ("BZZ", "BUZ")
            if c in self.vocab.tok2id["cls_phys"]
        }
        ton_id = self.vocab.tok2id["cls_phys"].get("TON", 3)

        with self._lock:
            out = model.forward(ids_t, dt_s=dts_t, return_hidden=False)
            next_ids: List[int] = []
            for f_idx, logits in enumerate(out["factor_logits"]):
                step_logits = logits[0, -1, :].float().clone()

                # 1. Repetition penalty (1.35) on cls_phys (0) and shape_fsq_0..3 (4..7) over last 6 steps
                if (not natural_sampling) and f_idx in (0, 4, 5, 6, 7) and recent_rows:
                    seen_ids = {row[f_idx] for row in recent_rows if f_idx < len(row) and row[f_idx] >= 3}
                    for sid in seen_ids:
                        if step_logits[sid] > 0:
                            step_logits[sid] = step_logits[sid] / 1.35
                        else:
                            step_logits[sid] = step_logits[sid] * 1.35

                # 2. Anti-loop guard on cls_phys: if last 2 calls are non-tonal, gently steer back to whistles
                if (not natural_sampling) and f_idx == 0 and len(recent_rows) >= 2:
                    c1, c2 = recent_rows[-2][0], recent_rows[-1][0]
                    if c1 in non_tonal_ids and c2 in non_tonal_ids:
                        step_logits[c2] = step_logits[c2] - 3.0
                        if c1 == c2:
                            step_logits[c1] = step_logits[c1] - 3.0
                        # Strictly prevent >2 consecutive BZZ/BUZ loops
                        if c1 in bzz_ids and c2 in bzz_ids:
                            for bid in bzz_ids:
                                step_logits[bid] = float("-inf")
                            step_logits[ton_id] = step_logits[ton_id] + 1.2

                step_logits = step_logits / temp
                # Mask <PAD>=0, <BOS>=1, <UNK>=2 so every generated factor is a valid physical token
                if step_logits.numel() > 3:
                    step_logits[:3] = float("-inf")
                probs = F.softmax(step_logits, dim=-1)
                tok_id = int(torch.multinomial(probs, num_samples=1).item())
                next_ids.append(tok_id)

            dt_mu = float(out["dt_params"][0, -1, 0].item())
            dt_clamped = max(0.0, min(6.0, dt_mu))
            next_dt_s = float(min(30.0, max(0.0, math.expm1(dt_clamped) * model.cfg.dt_tau0_s)))

        if model.n_factors >= 13:
            token_str = self.poly_vocab.decode_ids(next_ids[:13])
            parsed_poly = parse_v2_token(token_str)
            harm_bin = str(parsed_poly.get("harm_bin", "H0"))
            voice_slot = int(parsed_poly.get("voice_slot", 0))
            overlap_ms_bin = str(parsed_poly.get("overlap_ms_bin", "OM0"))
        else:
            token_str = self.vocab.decode_ids(next_ids[:10])
            harm_bin = None
            voice_slot = (len(working_ctx)) % 4
            overlap_ms_bin = "OM0"
        t_infer_ms = (time.perf_counter() - t0) * 1000.0

        payload = synthesize_token_payload(
            token_str,
            next_dt_s,
            fs=SYNTH_FS,
            source=f"wave_gpt_{resolved}",
            time_scale=t_scale,
            voice_slot=voice_slot,
            harm_bin=harm_bin,
            overlap_ms_bin=overlap_ms_bin,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        payload["model"] = resolved
        payload["stream_mode"] = model.cfg.stream_mode
        payload["temperature"] = round(temp, 3)
        payload["natural_sampling"] = bool(natural_sampling)
        payload["infer_ms"] = round(t_infer_ms, 2)
        payload["latency_ms"] = round(total_ms, 2)
        payload["context_len"] = len(working_ctx) + 1
        if injected_payload is not None:
            payload["injected_call"] = injected_payload
        return payload


# ---------------------------------------------------------------------------
# Dark-Ocean Single-Page HTML5 + WebAudio + Canvas UI
# ---------------------------------------------------------------------------

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>WAVE-GPT Live Dolphin Music Synthesizer</title>
<style>
  :root {
    --bg-deep: #030914;
    --bg-mid: #07172e;
    --panel: rgba(9, 25, 48, 0.84);
    --border: rgba(74, 212, 255, 0.22);
    --cyan: #38f2ff;
    --mint: #4dffb8;
    --gold: #ffd84d;
    --amber: #ffb84d;
    --coral: #ff5e9c;
    --pearl: #c7e6ff;
    --text: #eaf6ff;
    --muted: #8cb2d1;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    color: var(--text);
    background: radial-gradient(circle at 20% 0%, #0d2b52 0%, var(--bg-mid) 45%, var(--bg-deep) 100%);
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 16px 14px 28px;
  }
  .shell {
    width: 100%;
    max-width: 1180px;
    display: flex;
    flex-direction: column;
    gap: 13px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 13px 18px;
    border-radius: 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.45);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .dolphin-badge {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: linear-gradient(135deg, #12b8ff, #2cf5c6);
    display: grid;
    place-items: center;
    font-size: 24px;
    box-shadow: 0 0 22px rgba(56, 242, 255, 0.4);
  }
  h1 {
    margin: 0;
    font-size: 1.24rem;
    letter-spacing: 0.02em;
  }
  .subtitle {
    margin: 2px 0 0;
    font-size: 0.83rem;
    color: var(--muted);
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(56, 242, 255, 0.1);
    border: 1px solid rgba(56, 242, 255, 0.3);
    font-size: 0.83rem;
    color: var(--cyan);
  }
  .dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #53708a;
    transition: background 0.2s, box-shadow 0.2s;
  }
  .dot.live {
    background: var(--mint);
    box-shadow: 0 0 10px var(--mint);
  }
  .dot.mic {
    background: var(--gold);
    box-shadow: 0 0 12px var(--gold);
  }

  .stage-card {
    position: relative;
    border-radius: 20px;
    overflow: hidden;
    background: linear-gradient(180deg, #041022 0%, #030a17 100%);
    border: 1px solid var(--border);
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.55);
  }
  canvas#sheetCanvas {
    display: block;
    width: 100%;
    height: 310px;
  }
  .viz-strip {
    display: grid;
    grid-template-columns: 2.1fr 1fr;
    border-top: 1px solid rgba(74, 212, 255, 0.18);
    background: #020814;
  }
  @media (max-width: 720px) {
    .viz-strip { grid-template-columns: 1fr; }
  }
  .viz-pane {
    position: relative;
    height: 122px;
  }
  .viz-pane + .viz-pane {
    border-left: 1px solid rgba(74, 212, 255, 0.18);
  }
  .viz-pane canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  .viz-label {
    position: absolute;
    top: 6px;
    left: 10px;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(180, 224, 255, 0.75);
    background: rgba(2, 10, 22, 0.65);
    padding: 2px 7px;
    border-radius: 6px;
    pointer-events: none;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    padding: 9px 16px;
    background: rgba(3, 12, 26, 0.9);
    border-top: 1px solid rgba(74, 212, 255, 0.14);
    font-size: 0.78rem;
    color: var(--muted);
    align-items: center;
    justify-content: space-between;
  }
  .legend-items {
    display: flex;
    flex-wrap: wrap;
    gap: 13px;
  }
  .leg {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .swatch {
    width: 11px;
    height: 11px;
    border-radius: 999px;
  }

  .controls-grid {
    display: grid;
    grid-template-columns: 1.28fr 1fr;
    gap: 13px;
  }
  @media (max-width: 860px) {
    .controls-grid { grid-template-columns: 1fr; }
  }
  .card {
    padding: 15px 17px;
    border-radius: 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    display: flex;
    flex-direction: column;
    gap: 13px;
  }
  .card-title {
    margin: 0;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  button {
    cursor: pointer;
    border: none;
    font-family: inherit;
    font-weight: 600;
    border-radius: 12px;
    transition: transform 0.12s ease, box-shadow 0.18s ease, background 0.18s ease;
  }
  button:active { transform: scale(0.97); }
  .btn-play {
    padding: 11px 22px;
    font-size: 0.98rem;
    color: #021420;
    background: linear-gradient(135deg, var(--cyan), var(--mint));
    box-shadow: 0 0 20px rgba(56, 242, 255, 0.35);
    min-width: 144px;
  }
  .btn-play.playing {
    background: linear-gradient(135deg, #ffb84d, #ff6b8b);
    box-shadow: 0 0 20px rgba(255, 110, 140, 0.35);
  }
  .btn-seed {
    padding: 10px 14px;
    font-size: 0.86rem;
    color: var(--text);
    background: rgba(56, 242, 255, 0.12);
    border: 1px solid rgba(56, 242, 255, 0.38);
  }
  .btn-seed:hover { background: rgba(56, 242, 255, 0.22); }

  .btn-ocean {
    padding: 9px 13px;
    font-size: 0.84rem;
    color: var(--muted);
    background: rgba(2, 10, 22, 0.72);
    border: 1px solid rgba(74, 212, 255, 0.24);
  }
  .btn-ocean.active {
    color: var(--mint);
    background: rgba(77, 255, 184, 0.15);
    border-color: rgba(77, 255, 184, 0.5);
    box-shadow: 0 0 14px rgba(77, 255, 184, 0.22);
  }

  .btn-mic {
    padding: 11px 16px;
    font-size: 0.9rem;
    color: var(--text);
    background: rgba(255, 216, 77, 0.12);
    border: 1px solid rgba(255, 216, 77, 0.45);
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  .btn-mic:hover { background: rgba(255, 216, 77, 0.22); }
  .btn-mic.listening {
    color: #1c1300;
    background: linear-gradient(135deg, #ffe26a, #ffae34);
    box-shadow: 0 0 22px rgba(255, 216, 77, 0.45);
  }

  .segmented {
    display: inline-flex;
    padding: 3px;
    border-radius: 11px;
    background: rgba(2, 10, 22, 0.72);
    border: 1px solid rgba(74, 212, 255, 0.22);
  }
  .segmented button {
    padding: 7px 11px;
    font-size: 0.81rem;
    border-radius: 8px;
    background: transparent;
    color: var(--muted);
  }
  .segmented button.active {
    background: rgba(56, 242, 255, 0.22);
    color: var(--cyan);
    box-shadow: inset 0 0 0 1px rgba(56, 242, 255, 0.45);
  }

  .ctrl-label {
    font-size: 0.75rem;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .slider-wrap {
    flex: 1;
    min-width: 155px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .slider-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .slider-head strong { color: var(--cyan); }
  input[type="range"] {
    width: 100%;
    accent-color: var(--cyan);
    cursor: pointer;
  }

  .call-buttons {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 9px;
  }
  @media (max-width: 560px) {
    .call-buttons { grid-template-columns: 1fr; }
  }
  .btn-call {
    padding: 12px 10px;
    color: var(--text);
    background: rgba(15, 38, 70, 0.88);
    border: 1px solid rgba(77, 255, 184, 0.35);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    text-align: center;
  }
  .btn-call:hover {
    background: rgba(22, 56, 98, 0.96);
    box-shadow: 0 0 18px rgba(77, 255, 184, 0.3);
  }
  .btn-call .icon { font-size: 1.35rem; }
  .btn-call .label { font-size: 0.88rem; }
  .btn-call .hint { font-size: 0.72rem; color: var(--muted); font-weight: 400; }

  .check-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 12px;
    border-radius: 11px;
    background: rgba(2, 10, 22, 0.72);
    border: 1px solid rgba(74, 212, 255, 0.24);
    font-size: 0.8rem;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  .check-pill input {
    accent-color: var(--cyan);
    cursor: pointer;
  }
  .mic-meter {
    font-size: 0.8rem;
    color: var(--gold);
    font-family: ui-monospace, Consolas, monospace;
    min-height: 18px;
  }
  .mic-level-wrap {
    flex: 1;
    min-width: 110px;
    height: 10px;
    border-radius: 999px;
    background: rgba(2, 10, 22, 0.85);
    border: 1px solid rgba(255, 216, 77, 0.3);
    overflow: hidden;
  }
  .mic-level-bar {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #4dffb8, #ffd84d, #ff6b8b);
    transition: width 0.05s linear;
  }

  .telemetry {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 10px;
    padding: 11px 15px;
    border-radius: 16px;
    background: rgba(5, 16, 33, 0.78);
    border: 1px solid rgba(74, 212, 255, 0.16);
    font-size: 0.8rem;
  }
  .metric .k { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; }
  .metric .v { font-family: ui-monospace, Consolas, monospace; font-size: 0.9rem; color: var(--text); margin-top: 3px; word-break: break-all; }
</style>
</head>
<body>
  <div class="shell">
    <header>
      <div class="brand">
        <div class="dolphin-badge">&#128044;</div>
        <div>
          <h1>WAVE-GPT Live Dolphin Synthesizer</h1>
          <p class="subtitle">Real-time neural dolphin melodies, mic whistle replies, spectrogram &amp; ocean soundscape</p>
        </div>
      </div>
      <div class="status-pill">
        <span class="dot" id="liveDot"></span>
        <span id="statusText">Ready &mdash; Press Play or Call the Dolphin</span>
      </div>
    </header>

    <div class="stage-card">
      <canvas id="sheetCanvas"></canvas>
      <div class="viz-strip">
        <div class="viz-pane">
          <canvas id="specCanvas"></canvas>
          <span class="viz-label">Live Scrolling Spectrogram (0 &ndash; 20 kHz)</span>
        </div>
        <div class="viz-pane">
          <canvas id="scopeCanvas"></canvas>
          <span class="viz-label">Real-Time Waveform Oscilloscope</span>
        </div>
      </div>
      <div class="legend">
        <div class="legend-items">
          <span class="leg"><span class="swatch" style="background:#38f2ff;box-shadow:0 0 8px #38f2ff"></span>Dolphin 1 (V0)</span>
          <span class="leg"><span class="swatch" style="background:#a88bff;box-shadow:0 0 8px #a88bff"></span>Dolphin 2 (V1)</span>
          <span class="leg"><span class="swatch" style="background:#ff6ec7;box-shadow:0 0 8px #ff6ec7"></span>Dolphin 3 (V2)</span>
          <span class="leg"><span class="swatch" style="background:#ffb84d;box-shadow:0 0 8px #ffb84d"></span>Dolphin 4 (V3)</span>
          <span class="leg"><span class="swatch" style="background:#4dffb8;box-shadow:0 0 8px #4dffb8"></span>Button Call</span>
          <span class="leg"><span class="swatch" style="background:#ffd84d;box-shadow:0 0 8px #ffd84d"></span>Your Mic Whistle</span>
        </div>
        <span id="clockReadout" style="font-family: ui-monospace, Consolas, monospace;">t = 0.0 s</span>
      </div>
    </div>

    <div class="controls-grid">
      <div class="card">
        <h2 class="card-title">Ocean Stream &amp; Human-Ear Tuning</h2>
        <div class="row">
          <button id="playBtn" class="btn-play">&#9654; Play Stream</button>
          <button id="seedBtn" class="btn-seed">&#127468;&#127479; Seed from Greece (002.wav)</button>
        </div>
        <div class="row">
          <div>
            <div class="ctrl-label">Bioacoustic Time-Expansion (Speed + Pitch, true physics wave)</div>
            <div class="segmented" id="speedSwitch">
              <button data-scale="1.0">1.0&times; Real</button>
              <button data-scale="0.5">0.5&times;</button>
              <button data-scale="0.33" class="active">0.33&times; (3&times; Slow)</button>
              <button data-scale="0.25">0.25&times; (Whale)</button>
            </div>
          </div>
          <div>
            <div class="ctrl-label">Model Checkpoint</div>
            <div class="segmented" id="modelSwitch">
              <button data-model="open" class="active">v8_open</button>
              <button data-model="research">v8_research</button>
            </div>
          </div>
        </div>
        <div class="row">
          <div class="slider-wrap">
            <div class="slider-head">
              <span>Creativity (Temperature)</span>
              <strong id="tempVal">0.95</strong>
            </div>
            <input id="tempSlider" type="range" min="0.35" max="1.60" step="0.05" value="0.95" />
          </div>
          <button id="oceanBtn" class="btn-ocean active">&#127754; Ocean Ambience: ON</button>
          <div class="slider-wrap" style="min-width:130px;max-width:190px;">
            <div class="slider-head">
              <span>Ocean Vol</span>
              <strong id="oceanVolVal">-18 dB</strong>
            </div>
            <input id="oceanVolSlider" type="range" min="0" max="100" step="5" value="35" />
          </div>
          <label class="check-pill" title="Allow 2-4 dolphins (V0..V3) to overlap simultaneously in stereo">
            <input id="polyChorusChk" type="checkbox" checked />
            <span>&#128044; Poly Chorus (4 Voices)</span>
          </label>
          <label class="check-pill" title="Toggle warm underwater multipath reverb on dolphin voices">
            <input id="reverbChk" type="checkbox" checked />
            <span>&#127754; Reverb</span>
          </label>
          <label class="check-pill" title="Disable repetition penalty &amp; anti-loop guard to hear raw unguarded WAVE-GPT">
            <input id="naturalSamplingChk" type="checkbox" />
            <span>Natural Sampling (No Guard)</span>
          </label>
        </div>
      </div>

      <div class="card">
        <h2 class="card-title">Talk to the Dolphin (Instant AI Reply)</h2>
        <div class="row" style="align-items:center;gap:10px;">
          <button id="micBtn" class="btn-mic">&#127908; Whistle Mode: OFF</button>
          <div class="mic-level-wrap" title="Live Microphone Input Level">
            <div id="micLevelBar" class="mic-level-bar"></div>
          </div>
        </div>
        <div id="micMeter" class="mic-meter">Click Whistle Mode &amp; whistle into your mic!</div>
        <div class="call-buttons">
          <button class="btn-call" data-shape="rising" data-f0="4500" data-f1="11500">
            <span class="icon">&#127754;</span>
            <span class="label">Rising Whistle</span>
            <span class="hint">4.5 &rarr; 11.5 kHz</span>
          </button>
          <button class="btn-call" data-shape="arch" data-f0="5800" data-f1="12200">
            <span class="icon">&#127752;</span>
            <span class="label">Arch Whistle</span>
            <span class="hint">5.8 &rarr; 12.2 &rarr; 5.8 kHz</span>
          </button>
          <button class="btn-call" data-shape="buzz" data-f0="7200" data-f1="7200">
            <span class="icon">&#9889;</span>
            <span class="label">Foraging Buzz</span>
            <span class="hint">Fast click burst</span>
          </button>
        </div>
      </div>
    </div>

    <div class="telemetry">
      <div class="metric" style="grid-column: span 2;">
        <div class="k">Current WAVE-Token v2</div>
        <div class="v" id="tokVal">&mdash;</div>
      </div>
      <div class="metric">
        <div class="k">Call Type</div>
        <div class="v" id="clsVal">&mdash;</div>
      </div>
      <div class="metric">
        <div class="k">True / Audible Pitch</div>
        <div class="v" id="f0Val">&mdash;</div>
      </div>
      <div class="metric">
        <div class="k">Duration / Gap</div>
        <div class="v" id="durVal">&mdash;</div>
      </div>
      <div class="metric">
        <div class="k">AI Latency</div>
        <div class="v" id="latVal">&mdash;</div>
      </div>
    </div>
  </div>

<script>
(() => {
  const sheetCanvas = document.getElementById("sheetCanvas");
  const sheetCtx = sheetCanvas.getContext("2d");
  const specCanvas = document.getElementById("specCanvas");
  const specCtx = specCanvas.getContext("2d");
  const scopeCanvas = document.getElementById("scopeCanvas");
  const scopeCtx = scopeCanvas.getContext("2d");

  const playBtn = document.getElementById("playBtn");
  const seedBtn = document.getElementById("seedBtn");
  const oceanBtn = document.getElementById("oceanBtn");
  const oceanVolSlider = document.getElementById("oceanVolSlider");
  const oceanVolVal = document.getElementById("oceanVolVal");
  const polyChorusChk = document.getElementById("polyChorusChk");
  const reverbChk = document.getElementById("reverbChk");
  const naturalSamplingChk = document.getElementById("naturalSamplingChk");
  const micBtn = document.getElementById("micBtn");
  const micMeter = document.getElementById("micMeter");
  const micLevelBar = document.getElementById("micLevelBar");
  const tempSlider = document.getElementById("tempSlider");
  const tempVal = document.getElementById("tempVal");
  const liveDot = document.getElementById("liveDot");
  const statusText = document.getElementById("statusText");
  const clockReadout = document.getElementById("clockReadout");
  const tokVal = document.getElementById("tokVal");
  const clsVal = document.getElementById("clsVal");
  const f0Val = document.getElementById("f0Val");
  const durVal = document.getElementById("durVal");
  const latVal = document.getElementById("latVal");

  // Audio graph
  let audioCtx = null;
  let synthBus = null;
  let reverbWetGain = null;
  let analyser = null;
  let specFreqBins = null;
  let scopeTimeData = null;

  // Polyphonic 4-voice scheduler state (Dolphin 1..4)
  const VOICE_COLORS = ["#38f2ff", "#a88bff", "#ff6ec7", "#ffb84d"];
  const VOICE_PANS = [-0.45, 0.45, -0.18, 0.18];
  let voiceEndTimes = [0, 0, 0, 0];
  let lastScheduledStartT = 0;
  let lastScheduledVoice = -1;

  // Generative Ocean Soundscape nodes (separate from clean dry synthBus!)
  let oceanEnabled = true;
  let oceanGain = null;
  let oceanInitialized = false;
  let bubbleTimer = null;

  // Stream state
  let isPlaying = false;
  let activeModel = "open";
  let timeScale = 0.33; // Default: 0.33x true bioacoustic 3x time-expansion (speed + pitch)
  let temperature = 0.95;
  let rollingContext = [];
  const notes = [];
  let nextPlayTime = 0;
  let bgInFlight = false;
  let streamTimer = null;
  let startWallTime = 0;

  // Microphone Whistle Listener state
  let micActive = false;
  let micStream = null;
  let micSource = null;
  let micAnalyser = null;
  let micBuf = null;
  let micFreqDb = null;
  let activeMicNote = null;
  let micSilenceMs = 0;
  let lastMicFrameMs = 0;
  let micCooldownUntilMs = 0;

  // Background ocean bubbles for canvas
  const bubbles = Array.from({ length: 24 }, () => ({
    x: Math.random(),
    y: Math.random(),
    r: 1.2 + Math.random() * 2.6,
    vy: 0.015 + Math.random() * 0.032,
    alpha: 0.08 + Math.random() * 0.16,
  }));

  function oceanSliderToGain(val) {
    const pct = Math.max(0, Math.min(100, Number(val))) / 100;
    // At default 35%, gain ~= 0.125 (-18 dB)
    return pct * 0.36;
  }

  function updateOceanGain() {
    const pct = Number(oceanVolSlider.value);
    const g = oceanEnabled ? oceanSliderToGain(pct) : 0.0;
    if (pct === 0 || !oceanEnabled) {
      oceanVolVal.textContent = "Muted";
    } else {
      const db = Math.round(20 * Math.log10(Math.max(1e-4, g)));
      oceanVolVal.textContent = `${db} dB`;
    }
    if (oceanGain && audioCtx) {
      oceanGain.gain.setTargetAtTime(g, audioCtx.currentTime, 0.08);
    }
  }

  function initProceduralOceanFallback() {
    const sr = audioCtx.sampleRate;
    const len = sr * 4;
    const noiseBuf = audioCtx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const d = noiseBuf.getChannelData(ch);
      let b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < len; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + white * 0.029;
        b1 = 0.985 * b1 + white * 0.032;
        b2 = 0.950 * b2 + white * 0.048;
        d[i] = (b0 + b1 + b2) * 0.55;
      }
    }
    const swellSrc = audioCtx.createBufferSource();
    swellSrc.buffer = noiseBuf;
    swellSrc.loop = true;
    const swellFilter = audioCtx.createBiquadFilter();
    swellFilter.type = "lowpass";
    swellFilter.frequency.value = 230;
    swellFilter.Q.value = 0.7;
    swellSrc.connect(swellFilter);
    swellFilter.connect(oceanGain);
    swellSrc.start();
  }

  function initOceanSoundscape() {
    if (oceanInitialized || !audioCtx) return;
    oceanInitialized = true;
    oceanGain = audioCtx.createGain();
    oceanGain.gain.value = oceanEnabled ? oceanSliderToGain(oceanVolSlider.value) : 0.0;
    oceanGain.connect(audioCtx.destination);

    // Load real crossfaded underwater hydrophone residual loop from /api/ocean_loop
    fetch("/api/ocean_loop")
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.arrayBuffer();
      })
      .then((buf) => audioCtx.decodeAudioData(buf))
      .then((audioBuf) => {
        const loopSrc = audioCtx.createBufferSource();
        loopSrc.buffer = audioBuf;
        loopSrc.loop = true;
        loopSrc.connect(oceanGain);
        loopSrc.start();
      })
      .catch(() => {
        initProceduralOceanFallback();
      });
  }

  function createUnderwaterReverbIR(ctx, durationSec = 0.55) {
    const sr = ctx.sampleRate;
    const len = Math.floor(sr * durationSec);
    const ir = ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = ir.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const decay = Math.exp((-4.8 * i) / len);
        const white = (Math.random() * 2 - 1) * decay;
        // Gentle underwater low-pass absorption in the reverb tail
        lp = lp * 0.72 + white * 0.28;
        data[i] = lp * (ch === 0 ? 1.0 : 0.96);
      }
    }
    return ir;
  }

  function ensureAudio() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      synthBus = audioCtx.createGain();
      synthBus.gain.value = 0.85;

      // Warm organic underwater flute shaping (no harsh piercing lab beeps)
      const warmLP = audioCtx.createBiquadFilter();
      warmLP.type = "lowpass";
      warmLP.frequency.value = 6800;
      warmLP.Q.value = 0.7;

      const warmBody = audioCtx.createBiquadFilter();
      warmBody.type = "peaking";
      warmBody.frequency.value = 950;
      warmBody.Q.value = 0.8;
      warmBody.gain.value = 2.4;

      const dryGain = audioCtx.createGain();
      dryGain.gain.value = 0.86;

      const convolver = audioCtx.createConvolver();
      convolver.buffer = createUnderwaterReverbIR(audioCtx, 0.55);
      reverbWetGain = audioCtx.createGain();
      reverbWetGain.gain.value = (reverbChk && !reverbChk.checked) ? 0.0 : 0.24;

      const postMix = audioCtx.createGain();
      postMix.gain.value = 1.0;

      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.25;
      specFreqBins = new Uint8Array(analyser.frequencyBinCount);
      scopeTimeData = new Uint8Array(analyser.fftSize);

      synthBus.connect(warmLP);
      warmLP.connect(warmBody);
      warmBody.connect(dryGain);
      warmBody.connect(convolver);
      convolver.connect(reverbWetGain);
      dryGain.connect(postMix);
      reverbWetGain.connect(postMix);
      postMix.connect(analyser);
      analyser.connect(audioCtx.destination);

      startWallTime = audioCtx.currentTime;
      initOceanSoundscape();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
    updateOceanGain();
  }

  function b64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  function colorForNote(note) {
    if (note.source === "mic_user") return "#ffd84d";
    if (note.source === "user") return "#4dffb8";
    const v = Math.max(0, Math.min(3, Number(note.voice_slot || 0)));
    return VOICE_COLORS[v] || "#38f2ff";
  }

  function updateTelemetry(note) {
    tokVal.textContent = note.token_str || "—";
    const vTag = (note.source !== "user" && note.source !== "mic_user") ? ` [D${(note.voice_slot || 0) + 1}·${note.harm_bin || "H0"}]` : "";
    const srcTag =
      note.source === "mic_user" ? " (MIC)" :
      note.source === "user" ? " (YOU)" :
      note.source === "greece_002" ? " (Greece 002)" : vTag;
    clsVal.textContent = (note.cls_phys || "—") + srcTag;
    if (note.f0_hz) {
      const trueK = (note.f0_hz / 1000).toFixed(2);
      const audK = ((note.f0_hz * timeScale) / 1000).toFixed(2);
      f0Val.textContent = `${trueK} kHz → ${audK} kHz (${timeScale}x)`;
    } else {
      f0Val.textContent = "—";
    }
    durVal.textContent = `${Math.round(((note.dur_s || 0) / timeScale) * 1000)} ms / ${(note.dt_s || 0).toFixed(2)} s`;
    if (note.latency_ms !== undefined) {
      latVal.textContent = `${note.latency_ms.toFixed(1)} ms`;
    }
  }

  async function scheduleNote(payload, forcedGap = null, immediateStartT = null) {
    ensureAudio();
    const arrBuf = b64ToArrayBuffer(payload.wav_b64);
    const audioBuf = await audioCtx.decodeAudioData(arrBuf);
    const now = audioCtx.currentTime;
    const rate = Math.max(0.15, Math.min(2.0, timeScale));
    const expandedDur = audioBuf.duration / rate;
    const vSlot = Math.max(0, Math.min(3, Number(payload.voice_slot || 0)));
    const polyOn = Boolean(!polyChorusChk || polyChorusChk.checked);
    const wantsOverlap = polyOn && (
      payload.overlap_flag === "OV1" ||
      (payload.overlap_ms && payload.overlap_ms > 0) ||
      (lastScheduledVoice >= 0 && vSlot !== lastScheduledVoice)
    );

    let startT;
    if (immediateStartT !== null) {
      startT = Math.max(now + 0.02, immediateStartT);
    } else if (wantsOverlap && lastScheduledStartT > now - 1.5) {
      // True overlapping polyphonic dolphin chorus on an independent voice track!
      const ovlOffset = Math.max(0.12, ((payload.overlap_ms || 120) / 1000.0) / Math.pow(rate, 0.5));
      startT = Math.max(now + 0.04, voiceEndTimes[vSlot] + 0.06, lastScheduledStartT + ovlOffset);
    } else {
      const baseGap = forcedGap !== null ? forcedGap : (payload.dt_s || 0.22);
      const gap = Math.min(1.55, Math.max(0.08, baseGap / Math.pow(rate, 0.45)));
      startT = Math.max(now + 0.04, nextPlayTime + gap);
    }

    const src = audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.playbackRate.value = rate;
    if (typeof audioCtx.createStereoPanner === "function") {
      const panner = audioCtx.createStereoPanner();
      panner.pan.value = VOICE_PANS[vSlot] || 0;
      src.connect(panner);
      panner.connect(synthBus);
    } else {
      src.connect(synthBus);
    }
    src.start(startT);

    const noteObj = {
      ...payload,
      voice_slot: vSlot,
      startT,
      endT: startT + expandedDur,
      color: colorForNote(payload),
    };
    notes.push(noteObj);
    if (notes.length > 90) notes.shift();

    voiceEndTimes[vSlot] = Math.max(voiceEndTimes[vSlot], noteObj.endT);
    lastScheduledStartT = startT;
    lastScheduledVoice = vSlot;
    nextPlayTime = Math.max(nextPlayTime, noteObj.endT);
    updateTelemetry(noteObj);
    return noteObj;
  }

  async function fetchBackgroundStep() {
    if (bgInFlight) return;
    bgInFlight = true;
    try {
      const resp = await fetch("/api/next_call", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          context: rollingContext.slice(-48),
          model: activeModel,
          temperature,
          time_scale: timeScale,
          natural_sampling: Boolean(naturalSamplingChk && naturalSamplingChk.checked),
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      rollingContext.push({ token_str: data.token_str, dt_s: data.dt_s });
      if (rollingContext.length > 64) rollingContext = rollingContext.slice(-64);
      await scheduleNote(data);
    } catch (err) {
      statusText.textContent = "Stream error: " + err.message;
    } finally {
      bgInFlight = false;
    }
  }

  async function sendInteractiveCall(injectSpec, playInjectedAudio = true, labelText = "your call") {
    ensureAudio();
    try {
      const resp = await fetch("/api/next_call", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          context: rollingContext.slice(-48),
          model: activeModel,
          temperature,
          time_scale: timeScale,
          natural_sampling: Boolean(naturalSamplingChk && naturalSamplingChk.checked),
          inject: injectSpec,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      const now = audioCtx.currentTime;
      let replyStartT = now + 0.05;

      if (data.injected_call) {
        rollingContext.push({
          token_str: data.injected_call.token_str,
          dt_s: data.injected_call.dt_s,
        });
        if (playInjectedAudio) {
          const injNote = await scheduleNote(data.injected_call, null, now + 0.025);
          replyStartT = injNote.endT + 0.14;
        }
      }

      rollingContext.push({ token_str: data.token_str, dt_s: data.dt_s });
      if (rollingContext.length > 64) rollingContext = rollingContext.slice(-64);
      await scheduleNote(data, null, replyStartT);
      statusText.textContent = `Dolphin replied to ${labelText}! (${data.latency_ms.toFixed(0)} ms)`;
    } catch (err) {
      statusText.textContent = "Reply error: " + err.message;
    }
  }

  function pumpStream() {
    if (!isPlaying || !audioCtx) return;
    const lookahead = nextPlayTime - audioCtx.currentTime;
    if (lookahead < 1.1 && !bgInFlight) {
      fetchBackgroundStep();
    }
  }

  function setPlaying(state) {
    isPlaying = state;
    if (isPlaying) {
      ensureAudio();
      nextPlayTime = Math.max(nextPlayTime, audioCtx.currentTime);
      playBtn.innerHTML = "&#9208; Pause Stream";
      playBtn.classList.add("playing");
      liveDot.classList.add("live");
      statusText.textContent = `Streaming live (${activeModel === "open" ? "v8_open" : "v8_research"}, ${timeScale}x time-expansion)`;
      pumpStream();
      if (!streamTimer) streamTimer = setInterval(pumpStream, 180);
    } else {
      playBtn.innerHTML = "&#9654; Play Stream";
      playBtn.classList.remove("playing");
      liveDot.classList.remove("live");
      statusText.textContent = "Paused";
      if (streamTimer) {
        clearInterval(streamTimer);
        streamTimer = null;
      }
      if (audioCtx && audioCtx.state === "running" && !micActive) {
        audioCtx.suspend();
      }
    }
  }

  playBtn.addEventListener("click", () => setPlaying(!isPlaying));

  document.querySelectorAll("#speedSwitch button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#speedSwitch button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      timeScale = parseFloat(btn.dataset.scale);
      statusText.textContent = `Bioacoustic Time-Expansion set to ${btn.textContent}`;
    });
  });

  document.querySelectorAll("#modelSwitch button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modelSwitch button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeModel = btn.dataset.model;
      if (isPlaying) {
        statusText.textContent = `Streaming live (${activeModel === "open" ? "v8_open" : "v8_research"})`;
      }
    });
  });

  tempSlider.addEventListener("input", () => {
    temperature = parseFloat(tempSlider.value);
    tempVal.textContent = temperature.toFixed(2);
  });

  oceanBtn.addEventListener("click", () => {
    oceanEnabled = !oceanEnabled;
    oceanBtn.classList.toggle("active", oceanEnabled);
    oceanBtn.innerHTML = oceanEnabled ? "&#127754; Ocean Ambience: ON" : "&#127754; Ocean Ambience: OFF";
    updateOceanGain();
  });

  oceanVolSlider.addEventListener("input", () => updateOceanGain());

  if (reverbChk) {
    reverbChk.addEventListener("change", () => {
      if (reverbWetGain && audioCtx) {
        reverbWetGain.gain.setTargetAtTime(reverbChk.checked ? 0.24 : 0.0, audioCtx.currentTime, 0.06);
      }
    });
  }

  seedBtn.addEventListener("click", async () => {
    ensureAudio();
    statusText.textContent = "Loading real Ambracia Gulf 002.wav seed...";
    try {
      const resp = await fetch(`/api/seed?time_scale=${encodeURIComponent(timeScale)}`);
      const data = await resp.json();
      rollingContext = data.seed.map((s) => ({ token_str: s.token_str, dt_s: s.dt_s }));
      nextPlayTime = audioCtx.currentTime + 0.04;
      for (let i = 0; i < data.seed.length; i++) {
        await scheduleNote(data.seed[i], i === 0 ? 0.04 : Math.min(0.42, Math.max(0.08, data.seed[i].dt_s)));
      }
      if (!isPlaying) setPlaying(true);
      statusText.textContent = "Seeded from Greece (002.wav) — WAVE-GPT continuing!";
    } catch (err) {
      statusText.textContent = "Seed error: " + err.message;
    }
  });

  document.querySelectorAll(".btn-call").forEach((btn) => {
    btn.addEventListener("click", async () => {
      ensureAudio();
      const label = btn.querySelector(".label").textContent;
      statusText.textContent = `Calling dolphin (${label})...`;
      await sendInteractiveCall({
        shape: btn.dataset.shape,
        f0_start_hz: parseFloat(btn.dataset.f0),
        f0_end_hz: parseFloat(btn.dataset.f1),
      }, true, label);
    });
  });

  // -------------------------------------------------------------------------
  // Live Microphone Whistle Listener (FFT Spectral-Peak + Tonality Detector)
  // -------------------------------------------------------------------------
  function detectWhistleFFT(timeBuf, freqDb, sampleRate) {
    let sumSq = 0;
    for (let i = 0; i < timeBuf.length; i++) sumSq += timeBuf[i] * timeBuf[i];
    const rms = Math.sqrt(sumSq / timeBuf.length);

    // Update live mic level bar (scaled so soft whistles visibly move the bar)
    const levelPct = Math.min(100, Math.round(Math.sqrt(rms * 14) * 100));
    if (micLevelBar) micLevelBar.style.width = `${levelPct}%`;

    if (rms < 0.008) return { hz: null, rms, snrDb: 0 };

    const fftSize = timeBuf.length;
    const binHz = sampleRate / fftSize;
    const loBin = Math.max(2, Math.floor(400 / binHz));
    const hiBin = Math.min(freqDb.length - 2, Math.ceil(4000 / binHz));

    let peakBin = -1;
    let peakDb = -Infinity;
    const vals = [];
    for (let b = loBin; b <= hiBin; b++) {
      const v = freqDb[b];
      if (!Number.isFinite(v)) continue;
      vals.push(v);
      if (v > peakDb) {
        peakDb = v;
        peakBin = b;
      }
    }
    if (peakBin < 0 || vals.length < 5) return { hz: null, rms, snrDb: 0 };

    vals.sort((a, b) => a - b);
    const medDb = vals[Math.floor(vals.length * 0.5)];
    const snrDb = peakDb - medDb;

    // Gentle threshold: peak > 12 dB above band median and audible level
    if (snrDb < 12.0 || peakDb < -72.0) return { hz: null, rms, snrDb };

    // Parabolic interpolation around peakBin for smooth pitch curve
    const yL = freqDb[peakBin - 1];
    const yC = freqDb[peakBin];
    const yR = freqDb[peakBin + 1];
    const denom = (yL - 2 * yC + yR);
    const delta = Math.abs(denom) > 1e-6 ? 0.5 * (yL - yR) / denom : 0;
    const hz = (peakBin + Math.max(-0.5, Math.min(0.5, delta))) * binHz;
    return { hz, rms, snrDb };
  }

  function classifyContourShape(contour) {
    if (contour.length < 3) return "rising";
    const f0 = contour[0];
    const f1 = contour[contour.length - 1];
    const fMid = contour[Math.floor(contour.length / 2)];
    const fMax = Math.max(...contour);
    const fMin = Math.min(...contour);
    const span = fMax - fMin;
    if (span < 600) return "flat";
    if (fMid > Math.max(f0, f1) + 0.25 * span) return "arch";
    if (f1 > f0 + 0.2 * span) return "rising";
    if (f0 > f1 + 0.2 * span) return "falling";
    return "rising";
  }

  function finalizeMicWhistle(nowMs = performance.now()) {
    if (!activeMicNote) return;
    const finished = activeMicNote;
    activeMicNote = null;
    const durS = finished.endT - finished.startT;
    if (durS < 0.12 || finished.contour_hz.length < 4) return;

    micCooldownUntilMs = nowMs + 450;
    const c = finished.contour_hz;
    const shape = classifyContourShape(c);
    micMeter.textContent = `Sending to WAVE-GPT... (${shape}, ${Math.round(finished.lastHumanHz || 1200)} Hz)`;
    sendInteractiveCall({
      shape,
      f0_start_hz: c[0],
      f0_end_hz: c[c.length - 1],
      dur_s: Math.min(1.6, Math.max(0.18, durS)),
      contour_hz: c,
    }, false, "your mic whistle").then(() => {
      if (micActive) micMeter.textContent = "Listening... (whistle again!)";
    });
  }

  function pollMicrophone(nowMs) {
    if (!micActive || !micAnalyser || !audioCtx) return;
    const dtMs = lastMicFrameMs ? (nowMs - lastMicFrameMs) : 16;
    lastMicFrameMs = nowMs;
    micAnalyser.getFloatTimeDomainData(micBuf);
    micAnalyser.getFloatFrequencyData(micFreqDb);

    const det = detectWhistleFFT(micBuf, micFreqDb, audioCtx.sampleRate);
    const nowT = audioCtx.currentTime;

    if (nowMs < micCooldownUntilMs) return;

    if (det.hz !== null) {
      micSilenceMs = 0;
      const dolphinHz = Math.max(2200, Math.min(18500, det.hz * 4.0));
      micMeter.textContent = `Whistle detected: ${Math.round(det.hz)} Hz! (+${det.snrDb.toFixed(0)} dB → ${(dolphinHz/1000).toFixed(1)} kHz dolphin)`;

      if (!activeMicNote) {
        activeMicNote = {
          token_str: "<MIC_WHISTLE>",
          cls_phys: "TON",
          f0_hz: dolphinHz,
          lastHumanHz: det.hz,
          dur_s: 0.05,
          dt_s: 0.1,
          contour_hz: [dolphinHz],
          startT: nowT,
          endT: nowT + 0.05,
          source: "mic_user",
          color: "#ffd84d",
        };
        notes.push(activeMicNote);
        if (notes.length > 90) notes.shift();
      } else {
        activeMicNote.contour_hz.push(dolphinHz);
        activeMicNote.lastHumanHz = det.hz;
        activeMicNote.endT = nowT;
        activeMicNote.dur_s = nowT - activeMicNote.startT;
        // Trigger immediately after 0.65 s of sustained whistle so response feels instant!
        if (activeMicNote.dur_s >= 0.65) {
          finalizeMicWhistle(nowMs);
        }
      }
    } else if (activeMicNote) {
      micSilenceMs += dtMs;
      if (micSilenceMs >= 160) {
        finalizeMicWhistle(nowMs);
      }
    }
  }

  micBtn.addEventListener("click", async () => {
    ensureAudio();
    if (audioCtx && audioCtx.state === "suspended") {
      await audioCtx.resume();
    }
    if (!micActive) {
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error("Browser getUserMedia unavailable (use http://127.0.0.1 or localhost)");
        }
        // CRITICAL: disable echoCancellation & noiseSuppression so browsers do NOT mute pure whistles!
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          },
        });
        micSource = audioCtx.createMediaStreamSource(micStream);
        micAnalyser = audioCtx.createAnalyser();
        micAnalyser.fftSize = 2048;
        micAnalyser.smoothingTimeConstant = 0.2;
        micBuf = new Float32Array(micAnalyser.fftSize);
        micFreqDb = new Float32Array(micAnalyser.frequencyBinCount);
        micSource.connect(micAnalyser);

        micActive = true;
        micBtn.classList.add("listening");
        micBtn.innerHTML = "&#127908; Whistle Mode: LISTENING";
        liveDot.classList.add("mic");
        micMeter.textContent = "Listening... whistle any note (400–4000 Hz)!";
        statusText.textContent = "Mic Whistle Mode active — whistle to talk to WAVE-GPT!";
      } catch (err) {
        micMeter.textContent = `Mic permission/device error: ${err.name || "Error"} — ${err.message}`;
        statusText.textContent = "Mic error: " + err.message;
      }
    } else {
      micActive = false;
      finalizeMicWhistle();
      if (micStream) {
        micStream.getTracks().forEach((t) => t.stop());
        micStream = null;
      }
      if (micLevelBar) micLevelBar.style.width = "0%";
      micBtn.classList.remove("listening");
      micBtn.innerHTML = "&#127908; Whistle Mode: OFF";
      liveDot.classList.remove("mic");
      micMeter.textContent = "Click Whistle Mode & whistle into your mic!";
    }
  });

  // -------------------------------------------------------------------------
  // Canvases: Sheet Music + Live Scrolling Spectrogram + Real-Time Oscilloscope
  // -------------------------------------------------------------------------
  const STAFF_FREQS = [500, 1000, 2000, 4000, 8000, 16000, 22000];
  const F_MIN_LOG = Math.log2(350);
  const F_MAX_LOG = Math.log2(24000);
  const PX_PER_SEC = 155;

  function resizeAllCanvases() {
    const dpr = window.devicePixelRatio || 1;
    for (const [c, cx] of [[sheetCanvas, sheetCtx], [scopeCanvas, scopeCtx]]) {
      const rect = c.getBoundingClientRect();
      c.width = Math.max(1, Math.round(rect.width * dpr));
      c.height = Math.max(1, Math.round(rect.height * dpr));
      cx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    // Keep specCanvas in 1:1 pixel coords for ultra-fast scrolling blit
    const sRect = specCanvas.getBoundingClientRect();
    specCanvas.width = Math.max(1, Math.round(sRect.width));
    specCanvas.height = Math.max(1, Math.round(sRect.height));
    specCtx.fillStyle = "#020814";
    specCtx.fillRect(0, 0, specCanvas.width, specCanvas.height);
  }
  window.addEventListener("resize", resizeAllCanvases);
  resizeAllCanvases();

  function freqToY(fHz, h) {
    const padTop = 24;
    const padBot = 24;
    const lf = Math.log2(Math.max(350, Math.min(24000, fHz)));
    const u = (lf - F_MIN_LOG) / (F_MAX_LOG - F_MIN_LOG);
    return (h - padBot) - u * (h - padTop - padBot);
  }

  function specColor(v) {
    // Deep ocean bioluminescent colormap: navy -> electric cyan -> warm gold -> white
    if (v < 40) return `rgb(${2 + v * 0.1}, ${8 + v * 0.4}, ${20 + v * 1.1})`;
    if (v < 130) {
      const t = (v - 40) / 90;
      return `rgb(${Math.round(6 + t * 35)}, ${Math.round(24 + t * 185)}, ${Math.round(64 + t * 185)})`;
    }
    const t = (v - 130) / 125;
    return `rgb(${Math.round(41 + t * 214)}, ${Math.round(209 + t * 40)}, ${Math.round(249 - t * 110)})`;
  }

  function drawSpectrogramAndScope() {
    const sw = specCanvas.width;
    const sh = specCanvas.height;
    if (analyser && specFreqBins && audioCtx && audioCtx.state === "running") {
      analyser.getByteFrequencyData(specFreqBins);
      // Scroll spectrogram left by 2 pixels
      specCtx.drawImage(specCanvas, -2, 0);
      const nyq = audioCtx.sampleRate / 2;
      const maxBin = Math.min(specFreqBins.length - 1, Math.floor((20000 / nyq) * specFreqBins.length));
      for (let y = 0; y < sh; y++) {
        const frac = 1 - y / Math.max(1, sh - 1);
        const bin = Math.min(maxBin, Math.floor(frac * maxBin));
        const val = specFreqBins[bin];
        specCtx.fillStyle = specColor(val);
        specCtx.fillRect(sw - 2, y, 2, 1);
      }
    }

    // Oscilloscope
    const ow = scopeCanvas.getBoundingClientRect().width;
    const oh = scopeCanvas.getBoundingClientRect().height;
    scopeCtx.fillStyle = "#030b19";
    scopeCtx.fillRect(0, 0, ow, oh);
    scopeCtx.strokeStyle = "rgba(74, 212, 255, 0.14)";
    scopeCtx.lineWidth = 1;
    scopeCtx.beginPath();
    scopeCtx.moveTo(0, oh / 2);
    scopeCtx.lineTo(ow, oh / 2);
    scopeCtx.stroke();

    if (analyser && scopeTimeData && audioCtx && audioCtx.state === "running") {
      analyser.getByteTimeDomainData(scopeTimeData);
      // Zero-crossing trigger for stable waveform
      let trigger = 0;
      for (let i = 1; i < 512; i++) {
        if (scopeTimeData[i - 1] < 128 && scopeTimeData[i] >= 128) {
          trigger = i;
          break;
        }
      }
      const nPts = Math.min(512, scopeTimeData.length - trigger);
      scopeCtx.strokeStyle = "#38f2ff";
      scopeCtx.shadowColor = "#38f2ff";
      scopeCtx.shadowBlur = 8;
      scopeCtx.lineWidth = 2;
      scopeCtx.beginPath();
      for (let i = 0; i < nPts; i++) {
        const x = (i / (nPts - 1)) * ow;
        const v = (scopeTimeData[trigger + i] - 128) / 128;
        const y = oh * 0.5 - v * (oh * 0.42);
        if (i === 0) scopeCtx.moveTo(x, y);
        else scopeCtx.lineTo(x, y);
      }
      scopeCtx.stroke();
      scopeCtx.shadowBlur = 0;
    }
  }

  function drawFrame(nowMs) {
    pollMicrophone(nowMs);

    const w = sheetCanvas.getBoundingClientRect().width;
    const h = sheetCanvas.getBoundingClientRect().height;
    const nowT = audioCtx ? audioCtx.currentTime : performance.now() / 1000;
    const playheadX = w * 0.72;

    if (audioCtx && (isPlaying || micActive)) {
      clockReadout.textContent = `t = ${(nowT - startWallTime).toFixed(1)} s`;
    }

    const grad = sheetCtx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#05142b");
    grad.addColorStop(0.55, "#040d1d");
    grad.addColorStop(1, "#020712");
    sheetCtx.fillStyle = grad;
    sheetCtx.fillRect(0, 0, w, h);

    for (const b of bubbles) {
      b.y -= b.vy * 0.016;
      if (b.y < -0.05) { b.y = 1.05; b.x = Math.random(); }
      sheetCtx.beginPath();
      sheetCtx.arc(b.x * w, b.y * h, b.r, 0, Math.PI * 2);
      sheetCtx.fillStyle = `rgba(110, 225, 255, ${b.alpha})`;
      sheetCtx.fill();
    }

    sheetCtx.lineWidth = 1;
    sheetCtx.font = "11px ui-monospace, Consolas, monospace";
    for (const f of STAFF_FREQS) {
      const y = freqToY(f, h);
      sheetCtx.strokeStyle = "rgba(95, 175, 235, 0.14)";
      sheetCtx.beginPath();
      sheetCtx.moveTo(56, y);
      sheetCtx.lineTo(w, y);
      sheetCtx.stroke();
      sheetCtx.fillStyle = "rgba(155, 200, 235, 0.68)";
      sheetCtx.fillText(f >= 1000 ? `${f / 1000} kHz` : `${f} Hz`, 8, y + 4);
    }

    const phGrad = sheetCtx.createLinearGradient(playheadX, 0, playheadX, h);
    phGrad.addColorStop(0, "rgba(56, 242, 255, 0.05)");
    phGrad.addColorStop(0.5, "rgba(56, 242, 255, 0.55)");
    phGrad.addColorStop(1, "rgba(56, 242, 255, 0.05)");
    sheetCtx.strokeStyle = phGrad;
    sheetCtx.lineWidth = 2;
    sheetCtx.beginPath();
    sheetCtx.moveTo(playheadX, 0);
    sheetCtx.lineTo(playheadX, h);
    sheetCtx.stroke();

    for (const n of notes) {
      const x0 = playheadX + (n.startT - nowT) * PX_PER_SEC;
      const x1 = playheadX + (n.endT - nowT) * PX_PER_SEC;
      if (x1 < -40 || x0 > w + 40) continue;

      const isActive = nowT >= n.startT && nowT <= n.endT;
      const contour = n.contour_hz || [n.f0_hz || 8000];
      const durPx = Math.max(14, x1 - x0);

      sheetCtx.save();
      sheetCtx.strokeStyle = n.color;
      sheetCtx.fillStyle = n.color;
      sheetCtx.shadowColor = n.color;
      sheetCtx.shadowBlur = isActive ? 22 : 10;

      if (n.cls_phys === "BZZ" || n.cls_phys === "BUZ" || n.cls_phys === "CLK" || n.cls_phys === "IMP") {
        const yMid = freqToY(n.f0_hz || 8000, h);
        const count = n.cls_phys === "IMP" ? 1 : (n.cls_phys === "CLK" ? 5 : 9);
        for (let k = 0; k < count; k++) {
          const u = count === 1 ? 0.5 : k / (count - 1);
          const cx = x0 + u * durPx;
          const cy = yMid + Math.sin(k * 2.1) * (n.cls_phys === "BZZ" ? 7 : 3);
          sheetCtx.beginPath();
          sheetCtx.arc(cx, cy, isActive ? 4.2 : 3.0, 0, Math.PI * 2);
          sheetCtx.fill();
        }
        sheetCtx.shadowBlur = 0;
        sheetCtx.font = "bold 11px sans-serif";
        sheetCtx.fillText(n.cls_phys === "CLK" || n.cls_phys === "IMP" ? "✦ CLK" : "⚡ BUZZ", x0, yMid - 12);
      } else {
        sheetCtx.lineWidth = isActive ? 5.2 : 3.2;
        sheetCtx.lineCap = "round";
        sheetCtx.lineJoin = "round";
        sheetCtx.beginPath();
        for (let i = 0; i < contour.length; i++) {
          const u = i / Math.max(1, contour.length - 1);
          const px = x0 + u * durPx;
          const py = freqToY(contour[i], h);
          if (i === 0) sheetCtx.moveTo(px, py);
          else sheetCtx.lineTo(px, py);
        }
        sheetCtx.stroke();

        if (n.cls_phys === "PUL") {
          for (let i = 0; i < contour.length; i += 6) {
            const u = i / Math.max(1, contour.length - 1);
            const px = x0 + u * durPx;
            const py = freqToY(contour[i], h);
            sheetCtx.beginPath();
            sheetCtx.moveTo(px, py - 7);
            sheetCtx.lineTo(px, py + 7);
            sheetCtx.lineWidth = 1.6;
            sheetCtx.stroke();
          }
        }

        if (isActive) {
          const prog = Math.max(0, Math.min(1, (nowT - n.startT) / Math.max(0.01, n.endT - n.startT)));
          const idx = Math.min(contour.length - 1, Math.floor(prog * (contour.length - 1)));
          const py = freqToY(contour[idx], h);
          sheetCtx.beginPath();
          sheetCtx.arc(playheadX, py, 7.5, 0, Math.PI * 2);
          sheetCtx.fillStyle = "#ffffff";
          sheetCtx.fill();
        }
      }

      if (n.source === "mic_user") {
        const y0 = freqToY(contour[0] || n.f0_hz || 7000, h);
        sheetCtx.shadowBlur = 0;
        sheetCtx.fillStyle = "#ffd84d";
        sheetCtx.font = "bold 11px sans-serif";
        sheetCtx.fillText("🎤 YOU", x0, Math.max(16, y0 - 14));
      } else if (n.source === "user") {
        const y0 = freqToY(contour[0] || n.f0_hz || 7000, h);
        sheetCtx.shadowBlur = 0;
        sheetCtx.fillStyle = "#4dffb8";
        sheetCtx.font = "bold 11px sans-serif";
        sheetCtx.fillText("YOU", x0, Math.max(16, y0 - 14));
      } else if (n.source === "greece_002") {
        const y0 = freqToY(contour[0] || n.f0_hz || 7000, h);
        sheetCtx.shadowBlur = 0;
        sheetCtx.fillStyle = "#a5d8ff";
        sheetCtx.font = "10px sans-serif";
        sheetCtx.fillText("GR-002", x0, Math.max(16, y0 - 12));
      } else {
        const y0 = freqToY(contour[0] || n.f0_hz || 7000, h);
        sheetCtx.shadowBlur = 0;
        sheetCtx.fillStyle = n.color;
        sheetCtx.font = "bold 10px ui-monospace, Consolas, monospace";
        const vNum = (n.voice_slot || 0) + 1;
        const hTag = n.harm_bin ? `·${n.harm_bin}` : "";
        sheetCtx.fillText(`D${vNum}${hTag}`, x0, Math.max(16, y0 - 11));
      }
      sheetCtx.restore();
    }

    drawSpectrogramAndScope();
    requestAnimationFrame(drawFrame);
  }
  requestAnimationFrame(drawFrame);
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Pure-Stdlib HTTP Server
# ---------------------------------------------------------------------------

def make_handler_class(engine: WaveGPTSynthEngine):
    class WaveGPTHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_html(HTML_UI)
                return

            if path == "/api/health":
                self._send_json({
                    "status": "ok",
                    "device": str(engine.device),
                    "models": engine.meta,
                    "default_time_scale": DEFAULT_TIME_SCALE,
                    "ocean_loop_source": engine.ocean_loop_source,
                })
                return

            if path == "/api/ocean_loop":
                if engine.ocean_loop_wav is None:
                    self._send_json({"error": "No local ocean residual WAV available"}, status=HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(engine.ocean_loop_wav)))
                self.send_header("X-Ocean-Source", str(engine.ocean_loop_source or "unknown"))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(engine.ocean_loop_wav)
                return

            if path == "/api/seed":
                try:
                    t_scale = float(qs.get("time_scale", qs.get("pitch_scale", [str(DEFAULT_TIME_SCALE)]))[0])
                except ValueError:
                    t_scale = DEFAULT_TIME_SCALE
                self._send_json({
                    "source": "ambracia_002_sealed.jsonl",
                    "time_scale": t_scale,
                    "seed": engine.get_greece_seed(time_scale=t_scale),
                })
                return

            if path in ("/api/step", "/api/next_call"):
                model_name = qs.get("model", ["open"])[0]
                try:
                    temp = float(qs.get("temperature", ["0.95"])[0])
                except ValueError:
                    temp = 0.95
                try:
                    t_scale = float(qs.get("time_scale", qs.get("pitch_scale", [str(DEFAULT_TIME_SCALE)]))[0])
                except ValueError:
                    t_scale = DEFAULT_TIME_SCALE
                nat_raw = qs.get("natural_sampling", ["false"])[0].strip().lower()
                natural_sampling = nat_raw in ("1", "true", "yes", "on")
                ctx_raw = qs.get("context", [None])[0]
                context: List[Any] = []
                if ctx_raw:
                    try:
                        context = json.loads(ctx_raw)
                    except Exception:
                        context = []
                inject = None
                if "shape" in qs or "f0_start_hz" in qs:
                    inject = {
                        "shape": qs.get("shape", ["rising"])[0],
                        "f0_start_hz": float(qs.get("f0_start_hz", ["5000"])[0]),
                        "f0_end_hz": float(qs.get("f0_end_hz", ["11000"])[0]),
                    }
                res = engine.step(
                    context=context,
                    model_name=model_name,
                    temperature=temp,
                    time_scale=t_scale,
                    inject=inject,
                    natural_sampling=natural_sampling,
                )
                self._send_json(res)
                return

            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path not in ("/api/next_call", "/api/step"):
                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            context = body.get("context", [])
            if not isinstance(context, list):
                context = []
            model_name = str(body.get("model", "open"))
            try:
                temp = float(body.get("temperature", 0.95))
            except (TypeError, ValueError):
                temp = 0.95
            try:
                t_scale = float(body.get("time_scale", body.get("pitch_scale", DEFAULT_TIME_SCALE)))
            except (TypeError, ValueError):
                t_scale = DEFAULT_TIME_SCALE
            natural_sampling = bool(body.get("natural_sampling", False))
            inject = body.get("inject")
            if inject is None and ("f0_start_hz" in body or "shape" in body):
                inject = {
                    "f0_start_hz": body.get("f0_start_hz", 5000.0),
                    "f0_end_hz": body.get("f0_end_hz", 11000.0),
                    "shape": body.get("shape", "rising"),
                }

            res = engine.step(
                context=context,
                model_name=model_name,
                temperature=temp,
                time_scale=t_scale,
                inject=inject,
                natural_sampling=natural_sampling,
            )
            self._send_json(res)

    return WaveGPTHandler


# ---------------------------------------------------------------------------
# Polyphonic Chorus WAV Demo Renderer (`04_wavegpt_v8_polyphonic_chorus.wav`)
# ---------------------------------------------------------------------------

def render_polyphonic_chorus_demo(
    engine: WaveGPTSynthEngine,
    out_path: Path = CHORUS_DEMO_WAV_PATH,
    n_events: int = 44,
    seed: int = 202604,
) -> Dict[str, Any]:
    """Generate a ~20-26 s 4-voice polyphonic + multi-harmonic `v2_poly` dolphin chorus WAV."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    ctx: List[Dict[str, Any]] = [
        {"token_str": s["token_str"], "dt_s": s["dt_s"]} for s in engine.greece_seed_raw
    ]
    chorus_events: List[Dict[str, Any]] = []
    voice_free_t = [0.0, 0.0, 0.0, 0.0]
    cursor_t = 0.0

    for idx in range(n_events):
        m_name = "open" if (idx % 2 == 0) else "research"
        if m_name not in engine.models:
            m_name = next(iter(engine.models.keys()))
        step = engine.step(context=ctx[-48:], model_name=m_name, temperature=0.95, time_scale=1.0)
        tok_str = step["token_str"]
        ctx.append({"token_str": tok_str, "dt_s": step["dt_s"]})

        parsed = parse_v2_token(tok_str)
        v_slot = int(step.get("voice_slot", idx % 4)) % 4
        dur_s = float(np.clip(step["dur_s"], 0.14, 1.35))
        harm_b = step.get("harm_bin", "H1")
        if harm_b == "H0" and idx % 3 != 0:
            harm_b = ("H1", "H2", "H3")[idx % 3]

        # Build authentic overlapping chorus timing: allow 2-4 dolphins to overlap on distinct tracks
        ovl_ms = float(step.get("overlap_ms", 0.0))
        if idx > 0 and (step.get("overlap_flag") == "OV1" or ovl_ms > 0.0 or idx % 3 in (1, 2)):
            # Pick a free or earliest-free voice slot different from the previous voice
            alt_slot = int(np.argmin(voice_free_t))
            v_slot = alt_slot
            t0 = max(voice_free_t[v_slot] + 0.05, cursor_t + 0.14)
        else:
            t0 = max(voice_free_t[v_slot] + 0.08, cursor_t + min(0.55, max(0.12, step["dt_s"])))

        voice_free_t[v_slot] = t0 + dur_s
        cursor_t = t0

        ev_dict = dict(parsed)
        ev_dict["t0"] = round(t0, 4)
        ev_dict["dur_s"] = round(dur_s, 4)
        ev_dict["voice_slot"] = v_slot
        ev_dict["harm_bin"] = harm_b
        ev_dict["has_poly_fields"] = True
        if ev_dict["cls_phys"] == "BUZ":
            ev_dict["cls_phys"] = "BZZ"
        chorus_events.append(ev_dict)

    mix_f64, meta = render_polyphonic_sequence(
        chorus_events,
        fs=SYNTH_FS,
        add_ocean_reverb=True,
        target_peak=0.88,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(mix_f64, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(SYNTH_FS))
        wf.writeframes(pcm16.tobytes())

    rms_val = float(np.sqrt(np.mean(mix_f64 * mix_f64))) if mix_f64.size else 0.0
    peak_val = float(np.max(np.abs(mix_f64))) if mix_f64.size else 0.0
    summary = {
        "path": str(out_path),
        "fs": int(SYNTH_FS),
        "dur_s": round(float(meta["dur_s"]), 3),
        "n_events": int(meta["n_events"]),
        "max_simultaneous_voices": int(meta["max_simultaneous_voices"]),
        "voice_slots_used": list(meta["voice_slots_used"]),
        "peak_abs": round(peak_val, 4),
        "rms": round(rms_val, 4),
        "add_ocean_reverb": True,
    }
    print(
        f"[CHORUS DEMO] Saved {out_path.name}: {summary['dur_s']} s @ {summary['fs']} Hz | "
        f"events={summary['n_events']} | max_voices={summary['max_simultaneous_voices']} | "
        f"slots={summary['voice_slots_used']} | peak={summary['peak_abs']} | rms={summary['rms']}"
    )
    return summary


# ---------------------------------------------------------------------------
# Self-Test Runner
# ---------------------------------------------------------------------------

def run_self_test(engine: WaveGPTSynthEngine, host: str = "127.0.0.1") -> int:
    """Start live server on ephemeral port, verify UI + pitch shift + mic/button injection + latency."""
    handler_cls = make_handler_class(engine)
    server = ThreadingHTTPServer((host, 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://{host}:{port}"

    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200, f"GET / returned {r.status}"
            for marker in ("sheetCanvas", "specCanvas", "scopeCanvas", "speedSwitch", "micBtn", "micLevelBar", "oceanBtn", "polyChorusChk", "reverbChk", "naturalSamplingChk", "/api/ocean_loop", "playbackRate", "echoCancellation: false", "detectWhistleFFT"):
                assert marker in html, f"Missing UI element: {marker}"
            print(f"[PASS] GET / -> HTTP 200 ({len(html)} bytes UI: sheet+spec+scope+4-voice-poly+reverb+mic+real-ocean)")

        # 1b. GET /api/ocean_loop (real crossfaded underwater residual WAV)
        with urllib.request.urlopen(f"{base}/api/ocean_loop", timeout=5) as r:
            ocean_bytes = r.read()
            assert r.status == 200, f"GET /api/ocean_loop returned {r.status}"
            assert "audio/wav" in r.headers.get("Content-Type", "")
            with wave.open(io.BytesIO(ocean_bytes), "rb") as wf:
                ocean_fs = wf.getframerate()
                ocean_dur = wf.getnframes() / float(ocean_fs)
                ocean_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            ocean_peak = int(np.max(np.abs(ocean_pcm))) if ocean_pcm.size else 0
            assert ocean_peak > 500, f"Ocean loop WAV is silent (peak={ocean_peak})"
            assert ocean_dur >= 1.0, f"Ocean loop WAV too short ({ocean_dur:.2f} s)"
            print(f"[PASS] GET /api/ocean_loop -> HTTP 200 ({engine.ocean_loop_source}, {ocean_dur:.2f} s @ {ocean_fs} Hz, pcm_peak={ocean_peak})")

        # 2. Direct RMS-balanced synthesis check for TON, CLK, and BZZ (-4 dB gentler clicks/buzzes)
        synth_check: Dict[str, Dict[str, Any]] = {}
        for cls_name, tok in [
            ("TON", "<TON|T1|F10|D4|S3-2-2-1|R0_H2_B0|OV0>"),
            ("CLK", "<CLK|T1|F10|D3|S2-2-2-1|R_CLK_MED_B0|OV0>"),
            ("BZZ", "<BZZ|T1|F10|D3|S2-2-2-1|R_BZZ_HI_B0|OV0>"),
        ]:
            p = synthesize_token_payload(tok, dt_s=0.15, time_scale=0.33, source="self_test")
            _verify_audio_payload(p, label=f"SYNTH {cls_name}", wall_ms=0.0)
            assert p["rms"] >= 0.05, f"{cls_name} RMS too low ({p['rms']})"
            synth_check[cls_name] = p
        assert synth_check["BZZ"]["peak_abs"] < synth_check["TON"]["peak_abs"], "BZZ should sit ~4 dB below TON"
        assert synth_check["CLK"]["peak_abs"] < synth_check["TON"]["peak_abs"], "CLK should sit ~4 dB below TON"

        # 3. GET /api/seed (default 0.33x time-expansion)
        with urllib.request.urlopen(f"{base}/api/seed?time_scale=0.33", timeout=5) as r:
            seed_data = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and len(seed_data["seed"]) == 6
            assert abs(seed_data["seed"][0]["time_scale"] - 0.33) < 1e-6
            print(f"[PASS] GET /api/seed -> {len(seed_data['seed'])} Greece 002.wav tokens (time_scale=0.33)")

        # 4. GET /api/step
        t0 = time.perf_counter()
        with urllib.request.urlopen(f"{base}/api/step?model=open&temperature=0.9&time_scale=0.33", timeout=5) as r:
            step_data = json.loads(r.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        _verify_audio_payload(step_data, label="GET /api/step (open, 0.33x)", wall_ms=wall_ms)

        # 5. POST /api/next_call across open + research + time-expansion + 3 call buttons + mic contour
        ctx = [{"token_str": s["token_str"], "dt_s": s["dt_s"]} for s in seed_data["seed"]]
        latencies: List[float] = [wall_ms]
        cases = [
            ("open", 0.33, None),
            ("research", 0.25, None),
            ("open", 0.33, {"f0_start_hz": 4500, "f0_end_hz": 11500, "shape": "rising"}),
            ("research", 0.5, {"f0_start_hz": 6000, "f0_end_hz": 12000, "shape": "arch"}),
            ("open", 0.33, {"f0_start_hz": 7200, "f0_end_hz": 7200, "shape": "buzz"}),
            ("open", 0.33, {"shape": "rising", "f0_start_hz": 5200, "f0_end_hz": 10800, "dur_s": 0.42, "contour_hz": [5200, 6400, 8100, 9600, 10800]}),
        ]
        for idx, (m_name, t_scale, inj) in enumerate(cases):
            req_body = json.dumps({
                "context": ctx,
                "model": m_name,
                "temperature": 0.95,
                "time_scale": t_scale,
                "inject": inj,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/next_call",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t1 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=5) as r:
                out = json.loads(r.read().decode("utf-8"))
            ms = (time.perf_counter() - t1) * 1000.0
            latencies.append(ms)
            tag = f"POST /api/next_call #{idx+1} ({m_name}, {t_scale}x{' +inj:' + inj['shape'] if inj else ''})"
            _verify_audio_payload(out, label=tag, wall_ms=ms)
            if inj is not None:
                assert "injected_call" in out, "Missing injected_call in response"
                _verify_audio_payload(out["injected_call"], label="  -> injected_call", wall_ms=0.0)
            ctx.append({"token_str": out["token_str"], "dt_s": out["dt_s"]})

        # 6. Anti-loop check: 15 consecutive steps must NEVER lock into > 2 consecutive BZZ/BUZ calls
        roll_ctx = list(ctx)
        consec_bzz = 0
        max_consec_bzz = 0
        cls_hist: List[str] = []
        for s_idx in range(15):
            req_body = json.dumps({
                "context": roll_ctx[-48:],
                "model": "open" if s_idx % 2 == 0 else "research",
                "temperature": 0.95,
                "time_scale": 0.33,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/next_call",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t_s = time.perf_counter()
            with urllib.request.urlopen(req, timeout=5) as r:
                out = json.loads(r.read().decode("utf-8"))
            latencies.append((time.perf_counter() - t_s) * 1000.0)
            c = out["cls_phys"]
            cls_hist.append(c)
            if c in ("BZZ", "BUZ"):
                consec_bzz += 1
                max_consec_bzz = max(max_consec_bzz, consec_bzz)
            else:
                consec_bzz = 0
            roll_ctx.append({"token_str": out["token_str"], "dt_s": out["dt_s"]})
        assert max_consec_bzz <= 2, f"Buzz loop detected! max_consec_bzz={max_consec_bzz}, seq={cls_hist}"
        print(f"[PASS] Anti-loop 15-step stream: max_consec_bzz={max_consec_bzz} (<=2) | seq={cls_hist}")

        mean_ms = sum(latencies) / len(latencies)
        max_ms = max(latencies)
        print(
            f"[SUMMARY] Device={engine.device} | Models={ {k: v['stream_mode'] for k, v in engine.meta.items()} } | "
            f"HTTP round-trip mean={mean_ms:.1f} ms, max={max_ms:.1f} ms"
        )
        assert max_ms < 100.0, f"Max step latency {max_ms:.1f} ms exceeded 100 ms budget"
        print("[ALL SELF-TESTS PASSED]")
        return 0
    finally:
        server.shutdown()
        server.server_close()


def _verify_audio_payload(payload: Dict[str, Any], label: str, wall_ms: float) -> None:
    for key in ("token_str", "cls_phys", "f0_hz", "audible_f0_hz", "dur_s", "dt_s", "contour_hz", "wav_b64"):
        assert key in payload, f"{label}: missing key {key}"
    wav_bytes = base64.b64decode(payload["wav_b64"])
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == int(SYNTH_FS), f"Expected 48000 Hz, got {wf.getframerate()}"
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype="<i2")
    peak = int(np.max(np.abs(pcm))) if pcm.size > 0 else 0
    assert peak > 1000, f"{label}: WAV is silent (peak={peak})"
    assert len(payload["contour_hz"]) == CONTOUR_POINTS
    ms_info = f" | wall={wall_ms:.1f} ms (infer={payload.get('infer_ms', 0):.1f} ms)" if wall_ms > 0 else ""
    print(
        f"[PASS] {label}: {payload['token_str']} | true={payload['f0_hz']} Hz "
        f"(hear={payload['audible_f0_hz']} Hz) | pcm_peak={peak}{ms_info}"
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="WAVE-GPT Real-Time Dolphin Music Synthesizer")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="PyTorch device")
    parser.add_argument("--self-test", action="store_true", help="Run automated HTTP + latency self-test and exit")
    parser.add_argument("--render-chorus-demo", action="store_true", help="Render 04_wavegpt_v8_polyphonic_chorus.wav and exit")
    args = parser.parse_args()

    engine = WaveGPTSynthEngine(device=args.device)

    if args.render_chorus_demo:
        summary = render_polyphonic_chorus_demo(engine)
        assert summary["max_simultaneous_voices"] >= 2, "Expected >=2 simultaneous voices"
        assert summary["peak_abs"] > 0.2 and summary["peak_abs"] <= 1.0
        if not args.self_test:
            sys.exit(0)

    if args.self_test:
        sys.exit(run_self_test(engine, host=args.host))

    handler_cls = make_handler_class(engine)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"WAVE-GPT Live Dolphin Synthesizer running at http://{args.host}:{args.port}/")
    print(f"  Device : {engine.device}")
    for k, m in engine.meta.items():
        print(f"  Model  : {k:<8} ({m['params']:,} params, {m['stream_mode']}) <- {m['path']}")
    print("  Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down WAVE-GPT Live Dolphin Synthesizer.")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
