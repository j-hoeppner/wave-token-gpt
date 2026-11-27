"""WAVE-GPT (v8): Causal RoPE Sequence Transformer over Factored WAVE-Token Streams
and Matched Lightweight 1D Convolutional RVQ Audio Codecs (Raw RVQ & v2b Clean-Wave RVQ).

Components:
  1. `WaveGPTConfig` & `WaveGPT`:
       - Decoder-only causal Transformer with Rotary Position Embeddings (RoPE),
         RMSNorm, SwiGLU FFN, and continuous `log(dt)` inter-call gap bias (both
         input gap conditioning and causal relative-time attention bias).
       - Supports presets:
           * `"cpu"` / `"tiny"`   (~0.2M params, fast unit tests & CPU audits)
           * `"compact_3m"`       (~2.7M-3.5M params, data-matched preset for 30k-80k events)
           * `"base_12m"`         (~14.6M params, 10M-30M full preset for L4/A100)
           * `"large_28m"`        (~27.9M params, 10M-30M full preset for A100)
       - Supports four token stream modes on the exact same architecture:
           * `"v2"`      : Factored WAVE-Token v2 (10 discrete factor heads)
           * `"v1"`      : Legacy WAVE-Token v1 discrete token IDs
           * `"v2b"`     : Clean-Wave RVQ multi-codebook codes
           * `"raw_rvq"` : Raw-Audio RVQ multi-codebook codes (DolphinGemma control)
  2. `WaveTokenV2Vocab`:
       - Deterministic bijection between `WaveTokenV2` / JSONL records and integer
         factor tensors `(B, T, 10)`, resilient to click-train/buzz extensions.
  3. `RawRVQCodec` & `CleanWaveRVQCodec`:
       - Identical-capacity lightweight 1D convolutional encoder + Residual Vector
         Quantizer (RVQ) + 1D transposed-conv decoder.
       - `RawRVQCodec`: strict `[t0, t1]` crop + resample to `target_fs` + RMS/PCEN
         normalization on raw audio.
       - `CleanWaveRVQCodec` (`v2b`): trained strictly on `core.py`-isolated clean
         waves (`s_tonal`, `s_pulse`, `s_impulse`) with random gain/DC invariance.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wave_audit.wave_token_v2 import (
    HARM_BIN_LABELS,
    OVERLAP_MS_LABELS,
    VOICE_SLOT_LABELS,
    WaveTokenV2,
    parse_v2_token,
    resample_audio,
)


# ---------------------------------------------------------------------------
# Factored WAVE-Token v2 & v2_poly Vocabulary & Tensorizer
# ---------------------------------------------------------------------------

PAD_ID: int = 0
BOS_ID: int = 1
UNK_ID: int = 2

V2_FACTOR_NAMES: Tuple[str, ...] = (
    "cls_phys",
    "timing_bin",
    "log_f0_med",
    "dur_bin",
    "shape_fsq_0",
    "shape_fsq_1",
    "shape_fsq_2",
    "shape_fsq_3",
    "timbre_pulse",
    "overlap_flag",
)

V2_POLY_EXTRA_FACTOR_NAMES: Tuple[str, ...] = (
    "harm_bin",
    "voice_slot",
    "overlap_ms_bin",
)
V2_POLY_FACTOR_NAMES: Tuple[str, ...] = V2_FACTOR_NAMES + V2_POLY_EXTRA_FACTOR_NAMES

_CLS_PHYS_TOKENS: Tuple[str, ...] = ("TON", "PUL", "IMP", "CLK", "BZZ", "BUZ", "OTH")
_TIMING_TOKENS: Tuple[str, ...] = ("T_INIT", "OVL", "T0", "T1", "T2", "T3", "T4", "T5")
_LOG_F0_TOKENS: Tuple[str, ...] = tuple(f"F{i:02d}" for i in range(16))
_DUR_TOKENS: Tuple[str, ...] = tuple(f"D{i}" for i in range(8))
_FSQ0_TOKENS: Tuple[str, ...] = tuple(str(i) for i in range(5))
_FSQ1_TOKENS: Tuple[str, ...] = tuple(str(i) for i in range(5))
_FSQ2_TOKENS: Tuple[str, ...] = tuple(str(i) for i in range(5))
_FSQ3_TOKENS: Tuple[str, ...] = tuple(str(i) for i in range(3))
_TIMBRE_TOKENS: Tuple[str, ...] = (
    "R0_H1_B0", "R0_H2_B0", "R0_H3P_B0",
    "R0_H1_B1", "R0_H2_B1", "R0_H3P_B1",
    "R0_P_B0", "R_LO_P_B0", "R_MID_P_B0", "R_HI_P_B0",
    "R0_P_B1", "R_LO_P_B1", "R_MID_P_B1", "R_HI_P_B1",
    "R0_IMP_B0", "R0_IMP_B1",
    "R0_CLK_B0", "R_LO_CLK_B0", "R_MID_CLK_B0", "R_HI_CLK_B0",
    "R_HI_BZZ_B0", "R_BZZ_B0", "R_HI_BUZ_B0", "R_BUZ_B0",
    "R0_OTH_B0", "R0_OTH_B1",
)
_OVERLAP_TOKENS: Tuple[str, ...] = ("OV0", "OV1")
_HARM_BIN_TOKENS: Tuple[str, ...] = HARM_BIN_LABELS
_VOICE_SLOT_TOKENS: Tuple[str, ...] = VOICE_SLOT_LABELS
_OVERLAP_MS_TOKENS: Tuple[str, ...] = OVERLAP_MS_LABELS


class WaveTokenV2Vocab:
    """Deterministic factored vocabulary for WAVE-Token v2 streams."""

    def __init__(self) -> None:
        raw_lists: Dict[str, Tuple[str, ...]] = {
            "cls_phys": _CLS_PHYS_TOKENS,
            "timing_bin": _TIMING_TOKENS,
            "log_f0_med": _LOG_F0_TOKENS,
            "dur_bin": _DUR_TOKENS,
            "shape_fsq_0": _FSQ0_TOKENS,
            "shape_fsq_1": _FSQ1_TOKENS,
            "shape_fsq_2": _FSQ2_TOKENS,
            "shape_fsq_3": _FSQ3_TOKENS,
            "timbre_pulse": _TIMBRE_TOKENS,
            "overlap_flag": _OVERLAP_TOKENS,
        }
        self.tok2id: Dict[str, Dict[str, int]] = {}
        self.id2tok: Dict[str, List[str]] = {}
        self.factor_sizes: Tuple[int, ...] = tuple(
            3 + len(raw_lists[name]) for name in V2_FACTOR_NAMES
        )
        for name in V2_FACTOR_NAMES:
            items = ["<PAD>", "<BOS>", "<UNK>"] + list(raw_lists[name])
            self.id2tok[name] = items
            self.tok2id[name] = {t: i for i, t in enumerate(items)}

    def bos_ids(self) -> List[int]:
        return [BOS_ID] * len(V2_FACTOR_NAMES)

    def pad_ids(self) -> List[int]:
        return [PAD_ID] * len(V2_FACTOR_NAMES)

    def encode_event(self, item: Union[WaveTokenV2, str, Dict[str, Any]]) -> List[int]:
        """Encode a WaveTokenV2, canonical token string, or JSONL event record to 10 factor IDs."""
        if isinstance(item, WaveTokenV2):
            d = {
                "cls_phys": item.cls_phys,
                "timing_bin": item.timing_bin,
                "log_f0_med": item.log_f0_med,
                "dur_bin": item.dur_bin,
                "shape_fsq": item.shape_fsq,
                "timbre_pulse": item.timbre_pulse,
                "overlap_flag": item.overlap_flag,
            }
        elif isinstance(item, str):
            d = parse_v2_token(item)
        elif isinstance(item, dict):
            if "token_v2_fields" in item and isinstance(item["token_v2_fields"], dict):
                d = item["token_v2_fields"]
            elif "token_v2" in item and isinstance(item["token_v2"], str):
                d = parse_v2_token(item["token_v2"])
            elif "cls_phys" in item and "shape_fsq" in item:
                d = item
            else:
                raise ValueError(f"Cannot extract v2 fields from dict keys={list(item.keys())}")
        else:
            raise TypeError(f"Unsupported v2 item type: {type(item)}")

        sf = d["shape_fsq"]
        vals = {
            "cls_phys": str(d["cls_phys"]),
            "timing_bin": str(d["timing_bin"]),
            "log_f0_med": str(d["log_f0_med"]),
            "dur_bin": str(d["dur_bin"]),
            "shape_fsq_0": str(int(sf[0])),
            "shape_fsq_1": str(int(sf[1])),
            "shape_fsq_2": str(int(sf[2])),
            "shape_fsq_3": str(int(sf[3])),
            "timbre_pulse": str(d["timbre_pulse"]),
            "overlap_flag": str(d["overlap_flag"]),
        }
        return [self.tok2id[name].get(vals[name], UNK_ID) for name in V2_FACTOR_NAMES]

    def decode_ids(self, ids: Sequence[int]) -> str:
        """Decode 10 factor IDs back to canonical WAVE-Token v2 string."""
        toks = []
        for idx, name in enumerate(V2_FACTOR_NAMES):
            v = int(ids[idx]) if idx < len(ids) else UNK_ID
            lst = self.id2tok[name]
            toks.append(lst[v] if 0 <= v < len(lst) else "<UNK>")
        shape_s = "S" + "-".join(toks[4:8])
        return f"<{toks[0]}|{toks[1]}|{toks[2]}|{toks[3]}|{shape_s}|{toks[8]}|{toks[9]}>"

    def encode_sequence(
        self,
        events: Sequence[Union[WaveTokenV2, str, Dict[str, Any]]],
        prepend_bos: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (factor_ids [L, 10] int64, dt_s [L] float32)."""
        rows: List[List[int]] = []
        dts: List[float] = []
        if prepend_bos:
            rows.append(self.bos_ids())
            dts.append(0.0)
        for ev in events:
            rows.append(self.encode_event(ev))
            dt_val = 0.0
            if isinstance(ev, dict) and ev.get("dt_s") is not None:
                dt_val = float(ev["dt_s"])
            dts.append(dt_val)
        return np.asarray(rows, dtype=np.int64), np.asarray(dts, dtype=np.float32)


class WaveTokenV2PolyVocab:
    """Deterministic 13-factor vocabulary for Pass 4 polyphonic + harmonic `v2_poly` streams.

    Preserves the exact 10 `v2` factors in indices `0..9`, followed by:
      - 10: `harm_bin` (`H0`, `H1`, `H2`, `H3` — 4 bins)
      - 11: `voice_slot` (`V0`, `V1`, `V2`, `V3` — 4 tracks)
      - 12: `overlap_ms_bin` (`OM0`, `OM1`, `OM2`, `OM3`, `OM4` — 5 bins)
    """

    def __init__(self) -> None:
        raw_lists: Dict[str, Tuple[str, ...]] = {
            "cls_phys": _CLS_PHYS_TOKENS,
            "timing_bin": _TIMING_TOKENS,
            "log_f0_med": _LOG_F0_TOKENS,
            "dur_bin": _DUR_TOKENS,
            "shape_fsq_0": _FSQ0_TOKENS,
            "shape_fsq_1": _FSQ1_TOKENS,
            "shape_fsq_2": _FSQ2_TOKENS,
            "shape_fsq_3": _FSQ3_TOKENS,
            "timbre_pulse": _TIMBRE_TOKENS,
            "overlap_flag": _OVERLAP_TOKENS,
            "harm_bin": _HARM_BIN_TOKENS,
            "voice_slot": _VOICE_SLOT_TOKENS,
            "overlap_ms_bin": _OVERLAP_MS_TOKENS,
        }
        self.tok2id: Dict[str, Dict[str, int]] = {}
        self.id2tok: Dict[str, List[str]] = {}
        self.factor_sizes: Tuple[int, ...] = tuple(
            3 + len(raw_lists[name]) for name in V2_POLY_FACTOR_NAMES
        )
        for name in V2_POLY_FACTOR_NAMES:
            items = ["<PAD>", "<BOS>", "<UNK>"] + list(raw_lists[name])
            self.id2tok[name] = items
            self.tok2id[name] = {t: i for i, t in enumerate(items)}

    def bos_ids(self) -> List[int]:
        return [BOS_ID] * len(V2_POLY_FACTOR_NAMES)

    def pad_ids(self) -> List[int]:
        return [PAD_ID] * len(V2_POLY_FACTOR_NAMES)

    @staticmethod
    def _norm_voice_tok(val: Any) -> str:
        if isinstance(val, str):
            s = val.strip().upper()
            if s in _VOICE_SLOT_TOKENS:
                return s
            if s.startswith("V") and s[1:].isdigit():
                idx = int(np.clip(int(s[1:]), 0, len(_VOICE_SLOT_TOKENS) - 1))
                return _VOICE_SLOT_TOKENS[idx]
            if s.isdigit():
                idx = int(np.clip(int(s), 0, len(_VOICE_SLOT_TOKENS) - 1))
                return _VOICE_SLOT_TOKENS[idx]
            return "V0"
        if val is None:
            return "V0"
        idx = int(np.clip(int(val), 0, len(_VOICE_SLOT_TOKENS) - 1))
        return _VOICE_SLOT_TOKENS[idx]

    def encode_event(self, item: Union[WaveTokenV2, str, Dict[str, Any]]) -> List[int]:
        """Encode a WaveTokenV2, v2/v2_poly string, or JSONL event record to 13 factor IDs."""
        extra_src: Dict[str, Any] = {}
        if isinstance(item, WaveTokenV2):
            d = {
                "cls_phys": item.cls_phys,
                "timing_bin": item.timing_bin,
                "log_f0_med": item.log_f0_med,
                "dur_bin": item.dur_bin,
                "shape_fsq": item.shape_fsq,
                "timbre_pulse": item.timbre_pulse,
                "overlap_flag": item.overlap_flag,
                "harm_bin": item.harm_bin,
                "voice_slot": item.voice_slot,
                "overlap_ms_bin": item.overlap_ms_bin,
            }
        elif isinstance(item, str):
            d = parse_v2_token(item)
        elif isinstance(item, dict):
            extra_src = item
            if "token_v2_poly" in item and isinstance(item["token_v2_poly"], str):
                d = parse_v2_token(item["token_v2_poly"])
            elif "token_v2_fields" in item and isinstance(item["token_v2_fields"], dict):
                d = item["token_v2_fields"]
            elif "token_v2" in item and isinstance(item["token_v2"], str):
                d = parse_v2_token(item["token_v2"])
            elif "cls_phys" in item and "shape_fsq" in item:
                d = item
            else:
                raise ValueError(f"Cannot extract v2_poly fields from dict keys={list(item.keys())}")
        else:
            raise TypeError(f"Unsupported v2_poly item type: {type(item)}")

        sf = d["shape_fsq"]
        harm_val = str(extra_src.get("harm_bin", d.get("harm_bin", "H0")) or "H0").strip().upper()
        voice_raw = extra_src.get(
            "voice_slot_tok",
            extra_src.get("voice_slot", d.get("voice_slot", 0)),
        )
        voice_val = self._norm_voice_tok(voice_raw)
        om_val = str(extra_src.get("overlap_ms_bin", d.get("overlap_ms_bin", "OM0")) or "OM0").strip().upper()

        vals = {
            "cls_phys": str(d["cls_phys"]),
            "timing_bin": str(d["timing_bin"]),
            "log_f0_med": str(d["log_f0_med"]),
            "dur_bin": str(d["dur_bin"]),
            "shape_fsq_0": str(int(sf[0])),
            "shape_fsq_1": str(int(sf[1])),
            "shape_fsq_2": str(int(sf[2])),
            "shape_fsq_3": str(int(sf[3])),
            "timbre_pulse": str(d["timbre_pulse"]),
            "overlap_flag": str(d["overlap_flag"]),
            "harm_bin": harm_val if harm_val in _HARM_BIN_TOKENS else "H0",
            "voice_slot": voice_val,
            "overlap_ms_bin": om_val if om_val in _OVERLAP_MS_TOKENS else "OM0",
        }
        return [self.tok2id[name].get(vals[name], UNK_ID) for name in V2_POLY_FACTOR_NAMES]

    def decode_ids(self, ids: Sequence[int]) -> str:
        """Decode 13 factor IDs back to canonical 10-field WAVE-Token `v2_poly` string."""
        toks = []
        for idx, name in enumerate(V2_POLY_FACTOR_NAMES):
            v = int(ids[idx]) if idx < len(ids) else UNK_ID
            lst = self.id2tok[name]
            toks.append(lst[v] if 0 <= v < len(lst) else "<UNK>")
        shape_s = "S" + "-".join(toks[4:8])
        return (
            f"<{toks[0]}|{toks[1]}|{toks[2]}|{toks[3]}|{shape_s}|"
            f"{toks[8]}|{toks[9]}|{toks[10]}|{toks[11]}|{toks[12]}>"
        )

    def decode_ids_to_dict(self, ids: Sequence[int]) -> Dict[str, Any]:
        """Decode 13 factor IDs into a structured field dictionary."""
        toks = []
        for idx, name in enumerate(V2_POLY_FACTOR_NAMES):
            v = int(ids[idx]) if idx < len(ids) else UNK_ID
            lst = self.id2tok[name]
            toks.append(lst[v] if 0 <= v < len(lst) else "<UNK>")
        shape_fsq = tuple(int(x) if x.isdigit() else 2 for x in toks[4:8])
        v_str = toks[11]
        v_idx = int(v_str[1:]) if (v_str.startswith("V") and v_str[1:].isdigit()) else 0
        return {
            "cls_phys": toks[0],
            "timing_bin": toks[1],
            "log_f0_med": toks[2],
            "dur_bin": toks[3],
            "shape_fsq": shape_fsq,
            "timbre_pulse": toks[8],
            "overlap_flag": toks[9],
            "harm_bin": toks[10] if toks[10] in _HARM_BIN_TOKENS else "H0",
            "voice_slot": v_idx,
            "voice_slot_tok": v_str if v_str in _VOICE_SLOT_TOKENS else "V0",
            "overlap_ms_bin": toks[12] if toks[12] in _OVERLAP_MS_TOKENS else "OM0",
        }

    def encode_sequence(
        self,
        events: Sequence[Union[WaveTokenV2, str, Dict[str, Any]]],
        prepend_bos: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (factor_ids [L, 13] int64, dt_s [L] float32)."""
        rows: List[List[int]] = []
        dts: List[float] = []
        if prepend_bos:
            rows.append(self.bos_ids())
            dts.append(0.0)
        for ev in events:
            rows.append(self.encode_event(ev))
            dt_val = 0.0
            if isinstance(ev, dict) and ev.get("dt_s") is not None:
                dt_val = float(ev["dt_s"])
            dts.append(dt_val)
        return np.asarray(rows, dtype=np.int64), np.asarray(dts, dtype=np.float32)


DEFAULT_V2_VOCAB = WaveTokenV2Vocab()
DEFAULT_V2_POLY_VOCAB = WaveTokenV2PolyVocab()


# ---------------------------------------------------------------------------
# WAVE-GPT Configuration & Presets
# ---------------------------------------------------------------------------

@dataclass
class WaveGPTConfig:
    stream_mode: str = "v2"  # "v2" | "v2_poly" | "v1" | "v2b" | "raw_rvq"
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1536
    max_seq_len: int = 1024
    dropout: float = 0.1
    rope_theta: float = 10000.0
    dt_tau0_s: float = 0.05
    # Factor sizes:
    #   - v2: 10 factor sizes from WaveTokenV2Vocab
    #   - v2_poly: 13 factor sizes from WaveTokenV2PolyVocab (+harm_bin, voice_slot, overlap_ms_bin)
    #   - v1: single vocab size (e.g. (2048,))
    #   - v2b / raw_rvq: n_codebooks copies of (codebook_size + 3,)
    factor_vocab_sizes: Tuple[int, ...] = DEFAULT_V2_VOCAB.factor_sizes
    use_dt_attn_bias: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["factor_vocab_sizes"] = list(self.factor_vocab_sizes)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WaveGPTConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in d.items() if k in valid_fields}
        if "factor_vocab_sizes" in kwargs and kwargs["factor_vocab_sizes"] is not None:
            kwargs["factor_vocab_sizes"] = tuple(int(x) for x in kwargs["factor_vocab_sizes"])
        return cls(**kwargs)

    @classmethod
    def from_preset(
        cls,
        preset: str = "cpu",
        stream_mode: str = "v2",
        v1_vocab_size: int = 2048,
        rvq_n_codebooks: int = 4,
        rvq_codebook_size: int = 64,
        max_seq_len: Optional[int] = None,
    ) -> "WaveGPTConfig":
        p = preset.strip().lower()
        sm = stream_mode.strip().lower()
        if sm == "v2":
            f_sizes = DEFAULT_V2_VOCAB.factor_sizes
        elif sm == "v2_poly":
            f_sizes = DEFAULT_V2_POLY_VOCAB.factor_sizes
        elif sm == "v1":
            f_sizes = (int(v1_vocab_size),)
        elif sm in ("v2b", "raw_rvq"):
            f_sizes = tuple([int(rvq_codebook_size) + 3] * int(rvq_n_codebooks))
        else:
            raise ValueError(f"Unknown stream_mode: {stream_mode!r}")

        if p in ("cpu", "tiny", "smoke"):
            cfg = cls(
                stream_mode=sm,
                d_model=64,
                n_layers=2,
                n_heads=4,
                d_ff=192,
                max_seq_len=max_seq_len or 256,
                dropout=0.05,
                factor_vocab_sizes=f_sizes,
            )
        elif p in ("compact", "compact_3m", "3m"):
            cfg = cls(
                stream_mode=sm,
                d_model=192,
                n_layers=4,
                n_heads=6,
                d_ff=896,
                max_seq_len=max_seq_len or 512,
                dropout=0.15,
                factor_vocab_sizes=f_sizes,
            )
        elif p in ("small", "medium"):
            cfg = cls(
                stream_mode=sm,
                d_model=256,
                n_layers=6,
                n_heads=4,
                d_ff=768,
                max_seq_len=max_seq_len or 512,
                dropout=0.1,
                factor_vocab_sizes=f_sizes,
            )
        elif p in ("base", "base_12m", "full_10m", "10m", "15m"):
            cfg = cls(
                stream_mode=sm,
                d_model=384,
                n_layers=6,
                n_heads=6,
                d_ff=1536,
                max_seq_len=max_seq_len or 1024,
                dropout=0.1,
                factor_vocab_sizes=f_sizes,
            )
        elif p in ("large", "large_28m", "full_30m", "30m"):
            cfg = cls(
                stream_mode=sm,
                d_model=512,
                n_layers=8,
                n_heads=8,
                d_ff=1536,
                max_seq_len=max_seq_len or 2048,
                dropout=0.1,
                factor_vocab_sizes=f_sizes,
            )
        else:
            raise ValueError(f"Unknown WAVE-GPT preset: {preset!r}")
        return cfg


# ---------------------------------------------------------------------------
# RoPE, RMSNorm, SwiGLU & Continuous log(dt) Causal Attention
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = torch.cos(freqs).to(dtype)
    sin = torch.sin(freqs).to(dtype)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (B, H, T, D)."""
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half : 2 * d_half]
    c = cos[None, None, : x.shape[2], :]
    s = sin[None, None, : x.shape[2], :]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    if x.shape[-1] > 2 * d_half:
        return torch.cat([y1, y2, x[..., 2 * d_half :]], dim=-1)
    return torch.cat([y1, y2], dim=-1)


class CausalRoPEAttention(nn.Module):
    def __init__(self, cfg: WaveGPTConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model={cfg.d_model} must be divisible by n_heads={cfg.n_heads}")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_dt_attn_bias = cfg.use_dt_attn_bias

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        if self.use_dt_attn_bias:
            # Per-head learned nonnegative temporal decay slopes (ALiBi-like over continuous log-time)
            init_slopes = torch.linspace(-2.5, -0.3, cfg.n_heads)
            self.dt_log_slopes = nn.Parameter(init_slopes)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rel_log_dt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, T, T)

        if self.use_dt_attn_bias and rel_log_dt is not None:
            # rel_log_dt: (B, T, T) >= 0 for j <= i
            slopes = F.softplus(self.dt_log_slopes).view(1, self.n_heads, 1, 1)
            att = att - slopes * rel_log_dt.unsqueeze(1)

        causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
        probs = F.softmax(att, dim=-1)
        probs = self.attn_drop(probs)

        y = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class WaveGPTBlock(nn.Module):
    def __init__(self, cfg: WaveGPTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalRoPEAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rel_log_dt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, rel_log_dt=rel_log_dt)
        x = x + self.ffn(self.norm2(x))
        return x


class WaveGPT(nn.Module):
    """Causal RoPE Transformer over factored WAVE-Token (v2, v1, v2b, Raw RVQ) streams
    with continuous `log(dt)` inter-call gap bias.
    """

    def __init__(self, cfg: WaveGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_factors = len(cfg.factor_vocab_sizes)
        self.factor_embeddings = nn.ModuleList(
            [nn.Embedding(v_sz, cfg.d_model, padding_idx=PAD_ID) for v_sz in cfg.factor_vocab_sizes]
        )
        # Continuous inter-call gap encoder: [log1p(max(0, dt)/tau0), is_overlap, is_init] -> d_model
        self.dt_proj = nn.Sequential(
            nn.Linear(3, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([WaveGPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.factor_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, v_sz, bias=False) for v_sz in cfg.factor_vocab_sizes]
        )
        # Optional continuous log-dt prediction head (mean, log_std) for inter-call timing
        self.dt_head = nn.Linear(cfg.d_model, 2)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def _build_dt_features(
        self,
        dt_s: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if dt_s is None:
            dt_t = torch.zeros((batch_size, seq_len), device=device, dtype=dtype)
        else:
            dt_t = dt_s.to(device=device, dtype=dtype)

        pos_dt = torch.clamp(dt_t, min=0.0)
        log_dt = torch.log1p(pos_dt / max(self.cfg.dt_tau0_s, 1e-4))
        is_ovl = (dt_t < 0.0).to(dtype)
        is_init = torch.zeros_like(is_ovl)
        is_init[:, 0] = 1.0
        dt_feats = torch.stack([log_dt, is_ovl, is_init], dim=-1)  # (B, T, 3)

        rel_log_dt: Optional[torch.Tensor] = None
        if self.cfg.use_dt_attn_bias:
            # Cumulative positive elapsed time: t_cum[i] - t_cum[j] for causal j <= i
            t_cum = torch.cumsum(pos_dt, dim=1)  # (B, T)
            rel_dt = torch.clamp(t_cum.unsqueeze(2) - t_cum.unsqueeze(1), min=0.0)  # (B, T, T)
            rel_log_dt = torch.log1p(rel_dt / max(self.cfg.dt_tau0_s, 1e-4))
        return dt_feats, rel_log_dt

    def _normalize_input_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim == 2:
            if self.n_factors != 1:
                raise ValueError(
                    f"Expected 3D factored token_ids (B, T, {self.n_factors}), got 2D {tuple(token_ids.shape)}"
                )
            return token_ids.unsqueeze(-1)
        if token_ids.ndim == 3 and token_ids.shape[-1] == self.n_factors:
            return token_ids
        raise ValueError(
            f"Expected token_ids shape (B, T, {self.n_factors}), got {tuple(token_ids.shape)}"
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        dt_s: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Dict[str, Any]:
        """Forward pass returning per-factor logits and optional last-layer hidden states.

        Parameters
        ----------
        token_ids : LongTensor of shape (B, T, n_factors) or (B, T) for v1.
        dt_s : Optional FloatTensor of shape (B, T) inter-call gaps in seconds.
        return_hidden : If True, include `"hidden"` of shape (B, T, d_model).
        """
        ids = self._normalize_input_ids(token_ids)
        B, T, _ = ids.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len={self.cfg.max_seq_len}")

        x = torch.zeros((B, T, self.cfg.d_model), device=ids.device, dtype=self.norm_f.weight.dtype)
        for f_idx, emb in enumerate(self.factor_embeddings):
            x = x + emb(ids[:, :, f_idx])

        dt_feats, rel_log_dt = self._build_dt_features(dt_s, B, T, ids.device, x.dtype)
        x = self.emb_drop(x + self.dt_proj(dt_feats))

        cos, sin = _build_rope_cache(
            T, self.cfg.d_model // self.cfg.n_heads, theta=self.cfg.rope_theta, device=ids.device, dtype=x.dtype
        )
        for blk in self.blocks:
            x = blk(x, cos, sin, rel_log_dt=rel_log_dt)
        h = self.norm_f(x)

        factor_logits = [head(h) for head in self.factor_heads]
        dt_params = self.dt_head(h)

        out: Dict[str, Any] = {
            "factor_logits": factor_logits,
            "dt_params": dt_params,
        }
        if return_hidden:
            out["hidden"] = h
        return out

    def compute_loss(
        self,
        token_ids: torch.Tensor,
        dt_s: Optional[torch.Tensor] = None,
        dt_loss_weight: float = 0.0,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Autoregressive next-event NLL loss (nats/event) across all factors."""
        ids = self._normalize_input_ids(token_ids)
        inp = ids[:, :-1, :]
        tgt = ids[:, 1:, :]
        dt_in = dt_s[:, :-1] if dt_s is not None else None
        dt_tgt = dt_s[:, 1:] if dt_s is not None else None

        out = self.forward(inp, dt_s=dt_in, return_hidden=False)
        logits_list: List[torch.Tensor] = out["factor_logits"]

        B, Tm1, _ = tgt.shape
        valid_mask = (tgt[:, :, 0] != PAD_ID).to(logits_list[0].dtype)  # (B, T-1)

        per_pos_nll = torch.zeros((B, Tm1), device=ids.device, dtype=logits_list[0].dtype)
        factor_nlls: Dict[str, float] = {}
        for f_idx, logits in enumerate(logits_list):
            f_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt[:, :, f_idx].reshape(-1),
                ignore_index=PAD_ID,
                reduction="none",
            ).view(B, Tm1)
            per_pos_nll = per_pos_nll + f_loss * valid_mask
            denom_f = torch.clamp(valid_mask.sum(), min=1.0)
            factor_nlls[f"f{f_idx}_nll"] = float((f_loss * valid_mask).sum().detach() / denom_f)

        if dt_loss_weight > 0.0 and dt_tgt is not None:
            dt_mu = out["dt_params"][:, :, 0]
            dt_log_std = torch.clamp(out["dt_params"][:, :, 1], min=-3.0, max=2.5)
            dt_std = torch.exp(dt_log_std)
            y_dt = torch.log1p(torch.clamp(dt_tgt.to(dt_mu.dtype), min=0.0) / max(self.cfg.dt_tau0_s, 1e-4))
            dt_nll = 0.5 * (((y_dt - dt_mu) / dt_std) ** 2 + 2.0 * dt_log_std + math.log(2.0 * math.pi))
            per_pos_nll = per_pos_nll + dt_loss_weight * dt_nll * valid_mask

        if sample_weights is not None:
            w = sample_weights.to(per_pos_nll.dtype).view(B, 1) * valid_mask
            total_loss = (per_pos_nll * w).sum() / torch.clamp(w.sum(), min=1e-8)
        else:
            total_loss = per_pos_nll.sum() / torch.clamp(valid_mask.sum(), min=1.0)

        metrics = {
            "nll_nats": float(total_loss.detach()),
            "nll_bits": float(total_loss.detach()) / math.log(2.0),
            **factor_nlls,
        }
        if self.cfg.stream_mode == "v2_poly" and len(logits_list) >= len(V2_FACTOR_NAMES):
            core_nll = sum(factor_nlls[f"f{i}_nll"] for i in range(len(V2_FACTOR_NAMES)))
            metrics["v2_core_nll_nats"] = float(core_nll)
        return total_loss, metrics

    @torch.no_grad()
    def compute_token_surprisals(
        self,
        token_ids: torch.Tensor,
        dt_s: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Dict[str, Any]:
        """Compute per-event next-token surprisal (nats) for positions 1..T-1."""
        self.eval()
        ids = self._normalize_input_ids(token_ids)
        inp = ids[:, :-1, :]
        tgt = ids[:, 1:, :]
        dt_in = dt_s[:, :-1] if dt_s is not None else None

        out = self.forward(inp, dt_s=dt_in, return_hidden=return_hidden)
        B, Tm1, _ = tgt.shape
        valid_mask = (tgt[:, :, 0] != PAD_ID).to(torch.float32)
        surp = torch.zeros((B, Tm1), device=ids.device, dtype=torch.float32)
        core_surp = torch.zeros((B, Tm1), device=ids.device, dtype=torch.float32)
        n_v2_core = len(V2_FACTOR_NAMES)
        for f_idx, logits in enumerate(out["factor_logits"]):
            f_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt[:, :, f_idx].reshape(-1),
                ignore_index=PAD_ID,
                reduction="none",
            ).view(B, Tm1).to(torch.float32)
            masked_f = f_loss * valid_mask
            surp = surp + masked_f
            if f_idx < n_v2_core:
                core_surp = core_surp + masked_f

        res: Dict[str, Any] = {
            "surprisal_nats": surp.cpu().numpy(),
            "surprisal_bits": (surp / math.log(2.0)).cpu().numpy(),
            "valid_mask": valid_mask.cpu().numpy().astype(bool),
        }
        if self.cfg.stream_mode == "v2_poly":
            res["v2_core_surprisal_nats"] = core_surp.cpu().numpy()
        if return_hidden:
            res["hidden"] = out["hidden"].cpu().numpy()
        return res

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_or_path: Union[str, Dict[str, Any]],
        map_location: Union[str, torch.device] = "cpu",
    ) -> "WaveGPT":
        """Load a Pass 3 `v2` or Pass 4 `v2_poly` WaveGPT checkpoint cleanly."""
        model, _ = load_wave_gpt_checkpoint(ckpt_or_path, map_location=map_location)
        return model

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        prefix_dt_s: Optional[torch.Tensor] = None,
        max_new_events: int = 16,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively sample `max_new_events` factored tokens + predicted inter-call gaps."""
        self.eval()
        ids = self._normalize_input_ids(prefix_ids).clone()
        B, T, _ = ids.shape
        if prefix_dt_s is None:
            dts = torch.zeros((B, T), device=ids.device, dtype=torch.float32)
        else:
            dts = prefix_dt_s.clone().to(device=ids.device, dtype=torch.float32)

        temp = max(float(temperature), 1e-4)
        for _ in range(max_new_events):
            ctx_ids = ids[:, -self.cfg.max_seq_len :, :]
            ctx_dts = dts[:, -self.cfg.max_seq_len :]
            out = self.forward(ctx_ids, dt_s=ctx_dts, return_hidden=False)
            next_factors = []
            for logits in out["factor_logits"]:
                step_logits = logits[:, -1, :] / temp
                if step_logits.shape[-1] > 3:
                    # Never sample special tokens (<PAD>=0, <BOS>=1, <UNK>=2) during generation
                    step_logits[:, :3] = float("-inf")
                else:
                    step_logits[:, PAD_ID] = float("-inf")
                probs = F.softmax(step_logits, dim=-1)
                tok = torch.multinomial(probs, num_samples=1)  # (B, 1)
                next_factors.append(tok)
            next_ev = torch.stack(next_factors, dim=-1)  # (B, 1, n_factors)
            dt_mu = out["dt_params"][:, -1, 0]
            next_dt = torch.clamp(torch.expm1(torch.clamp(dt_mu, min=0.0, max=6.0)) * self.cfg.dt_tau0_s, min=0.0, max=30.0)
            ids = torch.cat([ids, next_ev], dim=1)
            dts = torch.cat([dts, next_dt.unsqueeze(1)], dim=1)
        return ids, dts


def load_wave_gpt_checkpoint(
    ckpt_or_path: Union[str, Dict[str, Any]],
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[WaveGPT, Dict[str, Any]]:
    """Load a Pass 3 (`v2`) or Pass 4 (`v2_poly`) `WaveGPT` checkpoint with full
    backward compatibility.

    Returns `(model_in_eval_mode, metadata_dict)`.
    """
    if isinstance(ckpt_or_path, dict):
        ckpt = ckpt_or_path
    else:
        ckpt = torch.load(str(ckpt_or_path), map_location=map_location, weights_only=False)

    cfg_raw = ckpt.get("config") or ckpt.get("cfg")
    if isinstance(cfg_raw, WaveGPTConfig):
        cfg = cfg_raw
    elif isinstance(cfg_raw, dict):
        cfg = WaveGPTConfig.from_dict(cfg_raw)
    else:
        raise ValueError(f"Checkpoint missing 'config'/'cfg' dict; keys={list(ckpt.keys())}")

    state_dict = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if state_dict is None:
        raise ValueError(f"Checkpoint missing 'state_dict'/'model_state_dict'; keys={list(ckpt.keys())}")

    model = WaveGPT(cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(map_location)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("state_dict", "model_state_dict")}
    return model, meta


# ---------------------------------------------------------------------------
# Matched Lightweight 1D Convolutional RVQ Audio Codecs (Raw RVQ & v2b Clean-Wave RVQ)
# ---------------------------------------------------------------------------

class ResidualVectorQuantizer(nn.Module):
    """Multi-codebook Residual Vector Quantizer (straight-through estimator + commitment loss)."""

    def __init__(
        self,
        dim: int = 64,
        n_codebooks: int = 4,
        codebook_size: int = 64,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.commitment_weight = commitment_weight
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, dim) for _ in range(n_codebooks)]
        )
        for cb in self.codebooks:
            nn.init.uniform_(cb.weight, -1.0 / math.sqrt(dim), 1.0 / math.sqrt(dim))

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize z_e of shape (B, D, T).

        Returns:
          - z_q_st : (B, D, T) quantized tensor with straight-through gradient
          - codes  : (B, n_codebooks, T) LongTensor of codebook indices in [0, codebook_size-1]
          - vq_loss: scalar codebook + commitment loss
        """
        B, D, T = z_e.shape
        residual = z_e.transpose(1, 2).contiguous()  # (B, T, D)
        quantized_sum = torch.zeros_like(residual)
        all_codes: List[torch.Tensor] = []
        vq_loss = z_e.new_tensor(0.0)

        for cb in self.codebooks:
            flat = residual.reshape(-1, D)  # (B*T, D)
            w = cb.weight  # (K, D)
            # Squared Euclidean distance: ||x||^2 + ||w||^2 - 2 x w^T
            dists = (
                flat.pow(2).sum(dim=1, keepdim=True)
                + w.pow(2).sum(dim=1).unsqueeze(0)
                - 2.0 * torch.matmul(flat, w.t())
            )
            idx = torch.argmin(dists, dim=1)  # (B*T,)
            q = cb(idx).view(B, T, D)
            # Codebook loss + commitment loss
            vq_loss = vq_loss + F.mse_loss(q, residual.detach()) + self.commitment_weight * F.mse_loss(residual, q.detach())
            # Straight-through residual update
            q_st = residual + (q - residual).detach()
            quantized_sum = quantized_sum + q_st
            residual = residual - q.detach()
            all_codes.append(idx.view(B, T))

        codes = torch.stack(all_codes, dim=1)  # (B, n_codebooks, T)
        return quantized_sum.transpose(1, 2).contiguous(), codes, vq_loss


class BaseWaveRVQCodec(nn.Module):
    """Lightweight 1D convolutional SoundStream-style RVQ codec for call waveforms.

    Downsamples by 64x (strides 4, 4, 4) into a compact latent sequence, quantizes
    via `ResidualVectorQuantizer`, and reconstructs the 1D waveform.
    """

    def __init__(
        self,
        code_dim: int = 64,
        n_codebooks: int = 4,
        codebook_size: int = 64,
        target_fs: float = 48000.0,
        frame_samples: int = 4096,
    ) -> None:
        super().__init__()
        self.code_dim = code_dim
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.target_fs = float(target_fs)
        self.frame_samples = int(frame_samples)

        c1 = max(16, code_dim // 2)
        c2 = code_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(c2, code_dim, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(code_dim, code_dim, kernel_size=3, stride=1, padding=1),
        )
        self.rvq = ResidualVectorQuantizer(
            dim=code_dim,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(code_dim, c2, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.ConvTranspose1d(c2, c1, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.ConvTranspose1d(c1, 1, kernel_size=8, stride=4, padding=2),
            nn.Tanh(),
        )

    def preprocess_waveform(
        self,
        x: np.ndarray,
        fs_in: float,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        x_start_s: float = 0.0,
        augment_gain_dc: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Crop strictly to [t0, t1], resample to `target_fs`, normalize, and pad/crop to `frame_samples`."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[0] if arr.shape[0] <= arr.shape[1] else arr[:, 0]
        arr = arr.ravel()
        if t0 is not None and t1 is not None:
            i0 = max(0, int(round((float(t0) - float(x_start_s)) * fs_in)))
            i1 = min(arr.size, int(round((float(t1) - float(x_start_s)) * fs_in)))
            if i1 - i0 >= 16:
                arr = arr[i0:i1]
        arr = resample_audio(arr, fs_in=fs_in, fs_out=self.target_fs)
        # Always remove DC and normalize RMS
        arr = arr - float(np.mean(arr))
        rms = float(np.sqrt(np.mean(arr ** 2)) + 1e-12)
        arr = arr / (3.0 * rms)
        arr = np.clip(arr, -1.0, 1.0)

        if augment_gain_dc and rng is not None:
            gain = float(rng.uniform(0.7, 1.0))
            arr = np.clip(arr * gain, -1.0, 1.0)

        # Center-crop or zero-pad to fixed `frame_samples`
        n = self.frame_samples
        if arr.size > n:
            start = (arr.size - n) // 2
            arr = arr[start : start + n]
        elif arr.size < n:
            pad_l = (n - arr.size) // 2
            pad_r = n - arr.size - pad_l
            arr = np.pad(arr, (pad_l, pad_r), mode="constant")
        return arr.astype(np.float32)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass on x of shape (B, 1, L) or (B, L)."""
        if x.ndim == 2:
            x = x.unsqueeze(1)
        z_e = self.encoder(x)
        z_q, codes, vq_loss = self.rvq(z_e)
        x_hat = self.decoder(z_q)
        # Match input length exactly
        L = x.shape[-1]
        if x_hat.shape[-1] > L:
            x_hat = x_hat[..., :L]
        elif x_hat.shape[-1] < L:
            x_hat = F.pad(x_hat, (0, L - x_hat.shape[-1]))

        recon_loss = F.l1_loss(x_hat, x) + 0.5 * F.mse_loss(x_hat, x)
        # Multi-scale spectral magnitude loss (prevents DC-only collapse)
        X_stft = torch.abs(torch.fft.rfft(x.squeeze(1), dim=-1))
        Xh_stft = torch.abs(torch.fft.rfft(x_hat.squeeze(1), dim=-1))
        spec_loss = F.l1_loss(torch.log1p(Xh_stft), torch.log1p(X_stft))
        total_loss = recon_loss + 0.25 * spec_loss + vq_loss

        # Event-level pooled representation (mean + std of z_q over time)
        emb = torch.cat([z_q.mean(dim=-1), z_q.std(dim=-1, unbiased=False)], dim=-1)  # (B, 2*code_dim)
        # Event-level dominant code per codebook (mode along time axis, offset by +3 for PAD/BOS/UNK)
        event_codes = torch.mode(codes, dim=-1).values + 3  # (B, n_codebooks)

        return {
            "x_hat": x_hat,
            "z_e": z_e,
            "z_q": z_q,
            "codes": codes,
            "event_codes": event_codes,
            "embedding": emb,
            "recon_loss": recon_loss,
            "spec_loss": spec_loss,
            "vq_loss": vq_loss,
            "total_loss": total_loss,
        }

    @torch.no_grad()
    def encode_call(
        self,
        x: np.ndarray,
        fs_in: float,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        x_start_s: float = 0.0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (event_codes [n_codebooks] int64, embedding [2*code_dim] float64)."""
        self.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        arr = self.preprocess_waveform(x, fs_in=fs_in, t0=t0, t1=t1, x_start_s=x_start_s)
        xt = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(dev)
        out = self.forward(xt)
        emb = out["embedding"][0].cpu().numpy().astype(np.float64)
        codes = out["event_codes"][0].cpu().numpy().astype(np.int64)
        return codes, emb


class RawRVQCodec(BaseWaveRVQCodec):
    """Fair DolphinGemma-style Raw-Audio RVQ Control (strictly call-cropped & resampled)."""

    codec_kind: str = "raw_rvq"


class CleanWaveRVQCodec(BaseWaveRVQCodec):
    """v2b Clean-Wave RVQ Codec trained strictly on `core.py`-isolated waves (s_tonal/s_pulse/s_impulse)."""

    codec_kind: str = "clean_wave_v2b"


def train_rvq_codec(
    codec: BaseWaveRVQCodec,
    waveforms: Sequence[np.ndarray],
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 2e-3,
    device: str = "cpu",
    seed: int = 42,
    augment_gain_dc: bool = False,
) -> Dict[str, Any]:
    """Train a `RawRVQCodec` or `CleanWaveRVQCodec` on preprocessed `(frame_samples,)` waveforms."""
    if len(waveforms) == 0:
        return {"epochs": 0, "loss_history": []}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    codec.to(dev)
    codec.train()

    X = np.stack([np.asarray(w, dtype=np.float32).ravel() for w in waveforms], axis=0)
    n = X.shape[0]
    opt = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=1e-4)
    loss_hist: List[float] = []

    for _ in range(epochs):
        perm = rng.permutation(n)
        ep_losses: List[float] = []
        for i in range(0, n, batch_size):
            batch_np = X[perm[i : i + batch_size]].copy()
            if augment_gain_dc:
                gains = rng.uniform(0.7, 1.0, size=(batch_np.shape[0], 1)).astype(np.float32)
                batch_np = batch_np * gains
            xb = torch.from_numpy(batch_np).unsqueeze(1).to(dev)
            opt.zero_grad(set_to_none=True)
            out = codec(xb)
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.detach().cpu()))
        loss_hist.append(float(np.mean(ep_losses)))

    codec.eval()
    return {
        "codec_kind": getattr(codec, "codec_kind", "rvq"),
        "n_waveforms": int(n),
        "epochs": int(epochs),
        "initial_loss": round(loss_hist[0], 5),
        "final_loss": round(loss_hist[-1], 5),
        "loss_history": [round(v, 5) for v in loss_hist],
    }
