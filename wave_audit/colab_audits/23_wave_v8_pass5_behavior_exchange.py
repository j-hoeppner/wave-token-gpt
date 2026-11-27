#!/usr/bin/env python3
"""WAVE-AUDIT v8 Pass 5: Behavior- & Turn-Taking-Conditioned WaveGPT (`v8_open_grounded`).

100% Apache-2.0-safe (CC-BY 4.0 datasets only: DOLPHINFREE Zenodo 15681697 + OpenWhistle).
Loads Pass 4's `wave_gpt_v8_open_poly_compact_3m.pt` (falling back to Pass 3
`wave_gpt_v8_open_compact_3m.pt` for `--smoke` or when Pass 4 weights are not yet present),
and adds:
  - Learned behavior-prefix (`<BEH:foraging|socialising|travelling|attracted>`) and
    turn-taking-prefix (`<TURN:same|switch>`) conditioning tokens.
  - Per-event 3D TDOA bearing-delta encoder for M=4 TETRA hydrophone arrays.
  - Task A (Wild Behavior Inference & Conditioning on all 81 DOLPHINFREE M=4 TETRA
    recordings): Encounter/file-grouped 5-fold CV comparing `v2_poly` features vs.
    `v2_poly + 3D TDOA` vs. fine-tuned `WaveGPT v2_poly` (with 3D TDOA bearing delta
    features) predicting 4 wild behavior states (`foraging`, `socialising`, `travelling`,
    `attracted`), reporting Balanced Acc, Macro-F1, Macro OVR-AUC, and permutation p-value.
  - Task B (Known-Individual Turn-Taking on OpenWhistle 7 named dolphins, session-grouped
    5-fold CV): Fine-tune/probe `WaveGPT` to classify `same-dolphin solo` vs.
    `cross-dolphin exchange` (overall + rapid `dt <= 2.0 s`), comparing against Pass 3
    zero-shot (`AUC=0.6200`) and within-session shuffled null.
  - Task C (Behavior-Conditioned Synthesis): Generate 3 clean 48 kHz `.wav` bouts
    conditioned on `foraging`, `socialising`, and `travelling` using polyphonic + harmonic
    `render_polyphonic_sequence` synthesis.

Usage:
    # Fast local verification (< 30 s, offline synthetic smoke test):
    python wave_audit/colab_audits/23_wave_v8_pass5_behavior_exchange.py --smoke

    # Full Colab L4 run (all 81 DOLPHINFREE M=4 TETRA WAVs + all 8,354 OpenWhistle whistles):
    python wave_audit/colab_audits/23_wave_v8_pass5_behavior_exchange.py \
        --ckpt /content/weights_v8_open/wave_gpt_v8_open_poly_compact_3m.pt \
        --proposer-ckpt /content/wave_audit_proposer_v6_open.pt \
        --out-dir /content/wave_v8_results_pass5 \
        --max-tetra-wavs 81 --tetra-slice-s 30.0
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import io
import json
import math
import os
import sys
import time
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import signal as sp_signal
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_PROJ = _HERE.parents[1]
if os.path.isdir("/content") and "/content" not in sys.path:
    sys.path.insert(0, "/content")
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

from wave_audit.proposer import NeuralWhistleProposer
from wave_audit.wave_gpt import (
    BOS_ID,
    DEFAULT_V2_POLY_VOCAB,
    DEFAULT_V2_VOCAB,
    PAD_ID,
    V2_FACTOR_NAMES,
    V2_POLY_FACTOR_NAMES,
    WaveGPT,
    WaveGPTConfig,
    _build_rope_cache,
    load_wave_gpt_checkpoint,
)
from wave_audit.wave_token_v2 import (
    assign_polyphonic_voice_slots,
    dequantize_log_f0_med,
    encode_v2_token,
    extract_harmonic_bin,
    render_polyphonic_sequence,
    resample_audio,
)


def _load_sibling(filename: str, mod_name: str) -> Any:
    path = _HERE / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_g19 = _load_sibling("19_grounded_exchange_dolphins.py", "wave_p5_g19")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Canonical conditioning vocabularies
BEHAVIOR_CLASSES: Tuple[str, ...] = ("foraging", "socialising", "travelling", "attracted")
BEH_TO_ID: Dict[str, int] = {
    "<BEH:none>": 0,
    "foraging": 1,
    "socialising": 2,
    "travelling": 3,
    "attracted": 4,
}
ID_TO_BEH: Dict[int, str] = {v: k for k, v in BEH_TO_ID.items()}

TURN_TO_ID: Dict[str, int] = {
    "<TURN:none>": 0,
    "same": 1,
    "switch": 2,
}
ID_TO_TURN: Dict[int, str] = {v: k for k, v in TURN_TO_ID.items()}

PASS3_ZEROSHOT_OPENWHISTLE_AUC = 0.6200
TDOA_FEAT_DIM = 6  # [sin(az), cos(az), el/90, d_az/180, d_el/90, gcc_quality]

DEFAULT_CKPT_CANDIDATES: Tuple[Path, ...] = (
    Path("/content/weights_v8_open/wave_gpt_v8_open_poly_compact_3m.pt"),
    _PROJ / "wave_audit" / "weights_v8_open" / "wave_gpt_v8_open_poly_compact_3m.pt",
    Path("/content/weights_v8_open/wave_gpt_v8_open_compact_3m.pt"),
    _PROJ / "wave_audit" / "weights_v8_open" / "wave_gpt_v8_open_compact_3m.pt",
)

DEFAULT_PROPOSER_CANDIDATES: Tuple[Path, ...] = (
    Path("/content/wave_audit_proposer_v6_open.pt"),
    _PROJ / "wave_audit" / "weights" / "wave_audit_proposer_v6_open.pt",
)


def resolve_existing_path(explicit: Optional[str], candidates: Sequence[Path]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    for c in candidates:
        if c.exists():
            return c
    return None


def set_all_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_pcm16_wav(path: Path, audio: np.ndarray, fs: int = 48000) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float64).ravel()
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0
    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm16.tobytes())
    return {
        "path": str(path),
        "fs": int(fs),
        "dur_s": round(float(arr.size / float(fs)), 3),
        "peak_abs": round(peak, 4),
        "rms": round(rms, 4),
    }


# ---------------------------------------------------------------------------
# Behavior- & Turn-Taking-Conditioned WaveGPT (`v8_open_grounded`)
# ---------------------------------------------------------------------------

class BehaviorExchangeWaveGPT(nn.Module):
    """Wraps a pretrained Pass 4 `v2_poly` (or Pass 3 `v2`) `WaveGPT` backbone with:
      1. Prefix conditioning tokens `<BEH:foraging|socialising|travelling|attracted>` and
         `<TURN:same|switch>` prepended at sequence index 0 so every causal event attends
         to the active ecological/conversational state.
      2. Continuous 3D TDOA bearing-delta encoder (`[sin_az, cos_az, el, d_az, d_el, q]`)
         injected via a learnable gated residual into token embeddings.
      3. Task A head: attention-pooled wild behavior classifier (4 classes).
      4. Task B head: transition-level turn-taking classifier (`same-dolphin solo` vs.
         `cross-dolphin exchange`) fusing `[h_{t-1}, h_t, |h_t - h_{t-1}|, surp_feats, dt]`.
    """

    def __init__(
        self,
        backbone: WaveGPT,
        n_behavior_classes: int = 4,
        tdoa_dim: int = TDOA_FEAT_DIM,
        turn_extra_dim: int = 7,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = backbone.cfg
        self.d_model = int(backbone.cfg.d_model)
        self.n_behavior_classes = int(n_behavior_classes)
        self.tdoa_dim = int(tdoa_dim)
        self.turn_extra_dim = int(turn_extra_dim)

        # Prefix conditioning embeddings
        self.beh_prefix_emb = nn.Embedding(len(BEH_TO_ID), self.d_model)
        self.turn_prefix_emb = nn.Embedding(len(TURN_TO_ID), self.d_model)
        nn.init.normal_(self.beh_prefix_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.turn_prefix_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.beh_prefix_emb.weight[0].zero_()
            self.turn_prefix_emb.weight[0].zero_()

        # Per-event 3D TDOA bearing-delta encoder + learnable gate
        self.tdoa_proj = nn.Sequential(
            nn.Linear(self.tdoa_dim, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, self.d_model),
        )
        self.tdoa_gate = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        # Task A: Attention-pooled wild behavior classifier (+ optional global summary)
        self.beh_pool_attn = nn.Linear(self.d_model, 1)
        self.beh_global_proj = nn.Sequential(
            nn.Linear(self.tdoa_dim + 4, self.d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.behavior_head = nn.Sequential(
            nn.LayerNorm(self.d_model + self.d_model // 2),
            nn.Dropout(dropout),
            nn.Linear(self.d_model + self.d_model // 2, self.d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model // 2, self.n_behavior_classes),
        )

        # Task B: Transition-level turn-taking head
        # Input: [h_prev, h_cur, |h_cur - h_prev|, extra_surp_dt_feats]
        turn_in_dim = 3 * self.d_model + self.turn_extra_dim
        self.turn_head = nn.Sequential(
            nn.LayerNorm(turn_in_dim),
            nn.Dropout(dropout),
            nn.Linear(turn_in_dim, self.d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model // 2, 1),
        )

    @property
    def stream_mode(self) -> str:
        return str(self.cfg.stream_mode)

    def encode_backbone(
        self,
        token_ids: torch.Tensor,
        dt_s: Optional[torch.Tensor] = None,
        beh_id: Optional[torch.Tensor] = None,
        turn_id: Optional[torch.Tensor] = None,
        tdoa_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run causal transformer with optional `<BEH:...><TURN:...>` prefix and 3D TDOA deltas.

        When `beh_id` or `turn_id` is provided, a conditioning prefix token is prepended at
        position 0 before `token_ids`, and the returned `hidden`, `factor_logits`, `dt_params`
        are sliced back to align 1-to-1 with `token_ids` (shape `(B, T, ...)`).
        """
        ids = self.backbone._normalize_input_ids(token_ids)
        B, T, _ = ids.shape
        device = ids.device
        dtype = self.backbone.norm_f.weight.dtype

        x = torch.zeros((B, T, self.d_model), device=device, dtype=dtype)
        for f_idx, emb in enumerate(self.backbone.factor_embeddings):
            x = x + emb(ids[:, :, f_idx])

        dt_feats, rel_log_dt = self.backbone._build_dt_features(dt_s, B, T, device, dtype)
        x = x + self.backbone.dt_proj(dt_feats)

        if tdoa_feats is not None:
            td = tdoa_feats.to(device=device, dtype=dtype)
            x = x + torch.tanh(self.tdoa_gate) * self.tdoa_proj(td)

        use_prefix = (beh_id is not None) or (turn_id is not None)
        if use_prefix:
            b_idx = (
                beh_id.to(device=device, dtype=torch.long)
                if beh_id is not None
                else torch.zeros((B,), device=device, dtype=torch.long)
            )
            t_idx = (
                turn_id.to(device=device, dtype=torch.long)
                if turn_id is not None
                else torch.zeros((B,), device=device, dtype=torch.long)
            )
            prefix_tok = (self.beh_prefix_emb(b_idx) + self.turn_prefix_emb(t_idx)).unsqueeze(1).to(dtype)
            x = torch.cat([prefix_tok, x], dim=1)  # (B, T+1, d_model)
            if rel_log_dt is not None:
                rel_pad = torch.zeros((B, T + 1, T + 1), device=device, dtype=dtype)
                rel_pad[:, 1:, 1:] = rel_log_dt
                rel_log_dt = rel_pad

        x = self.backbone.emb_drop(x)
        T_eff = x.shape[1]
        if T_eff > self.cfg.max_seq_len:
            x = x[:, -self.cfg.max_seq_len :, :]
            if rel_log_dt is not None:
                rel_log_dt = rel_log_dt[:, -self.cfg.max_seq_len :, -self.cfg.max_seq_len :]
            T_eff = x.shape[1]

        cos, sin = _build_rope_cache(
            T_eff,
            self.cfg.d_model // self.cfg.n_heads,
            theta=self.cfg.rope_theta,
            device=device,
            dtype=dtype,
        )
        for blk in self.backbone.blocks:
            x = blk(x, cos, sin, rel_log_dt=rel_log_dt)
        h_all = self.backbone.norm_f(x)

        h = h_all[:, 1:, :] if use_prefix else h_all
        factor_logits = [head(h) for head in self.backbone.factor_heads]
        dt_params = self.backbone.dt_head(h)
        return {
            "hidden": h,
            "factor_logits": factor_logits,
            "dt_params": dt_params,
        }

    def forward_behavior(
        self,
        token_ids: torch.Tensor,
        dt_s: torch.Tensor,
        tdoa_feats: torch.Tensor,
        global_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        beh_cond_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Forward pass for Task A (wild behavior classification + optional conditioned LM)."""
        out = self.encode_backbone(
            token_ids=token_ids,
            dt_s=dt_s,
            beh_id=beh_cond_id,
            turn_id=None,
            tdoa_feats=tdoa_feats,
        )
        h = out["hidden"]  # (B, T, d_model)
        attn_scores = self.beh_pool_attn(h).squeeze(-1)  # (B, T)
        attn_scores = attn_scores.masked_fill(~valid_mask, float("-inf"))
        attn_w = F.softmax(attn_scores, dim=-1)
        attn_w = torch.nan_to_num(attn_w, nan=0.0)
        pooled = torch.sum(h * attn_w.unsqueeze(-1), dim=1)  # (B, d_model)
        g_emb = self.beh_global_proj(global_feats.to(device=h.device, dtype=h.dtype))
        beh_logits = self.behavior_head(torch.cat([pooled, g_emb], dim=-1))
        out["behavior_logits"] = beh_logits
        out["pooled_hidden"] = pooled
        return out

    def compute_conditioned_lm_loss(
        self,
        token_ids: torch.Tensor,
        dt_s: Optional[torch.Tensor] = None,
        beh_id: Optional[torch.Tensor] = None,
        turn_id: Optional[torch.Tensor] = None,
        tdoa_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressive next-event NLL conditioned on `<BEH:...>` / `<TURN:...>` prefix."""
        ids = self.backbone._normalize_input_ids(token_ids)
        inp = ids[:, :-1, :]
        tgt = ids[:, 1:, :]
        dt_in = dt_s[:, :-1] if dt_s is not None else None
        td_in = tdoa_feats[:, :-1, :] if tdoa_feats is not None else None

        out = self.encode_backbone(inp, dt_s=dt_in, beh_id=beh_id, turn_id=turn_id, tdoa_feats=td_in)
        logits_list = out["factor_logits"]
        B, Tm1, _ = tgt.shape
        valid_mask = (tgt[:, :, 0] != PAD_ID).to(logits_list[0].dtype)
        per_pos = torch.zeros((B, Tm1), device=ids.device, dtype=logits_list[0].dtype)
        for f_idx, logits in enumerate(logits_list):
            f_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt[:, :, f_idx].reshape(-1),
                ignore_index=PAD_ID,
                reduction="none",
            ).view(B, Tm1)
            per_pos = per_pos + f_loss * valid_mask
        return per_pos.sum() / torch.clamp(valid_mask.sum(), min=1.0)

    def forward_turn_transitions(
        self,
        token_ids: torch.Tensor,
        dt_s: torch.Tensor,
    ) -> Dict[str, Any]:
        """Score every transition t-1 -> t in a batch of sessions for Task B turn-taking.

        Returns `turn_logits` of shape `(B, T-2)` aligned to transitions between event `i-1`
        and event `i` (where `token_ids[:, 0]` is `<BOS>`, `token_ids[:, 1]` is event 0,
        and `token_ids[:, 2:]` are events 1..N-1), plus per-transition surprisal features.
        """
        ids = self.backbone._normalize_input_ids(token_ids)
        B, T, _ = ids.shape
        if T < 3:
            return {
                "turn_logits": torch.zeros((B, 0), device=ids.device),
                "surp_feats": torch.zeros((B, 0, self.turn_extra_dim), device=ids.device),
            }

        # Run backbone on full sequence [BOS, ev_0, ..., ev_{N-1}] so h[:, i] encodes ev_{i-1}
        # and h[:, i+1] encodes ev_i, while factor_logits[:, :-1] still causally predicts tgt=ids[:, 1:].
        out = self.encode_backbone(ids, dt_s=dt_s, beh_id=None, turn_id=None, tdoa_feats=None)
        h_full = out["hidden"]  # (B, T, d_model)
        tgt = ids[:, 1:, :]
        Tm1 = T - 1

        # Compute causal per-factor NLLs for each target event k = 1..Tm1-1 (events 1..N-1)
        f_losses: List[torch.Tensor] = []
        for f_idx, lg in enumerate(out["factor_logits"]):
            lg_pred = lg[:, :-1, :]
            fl = F.cross_entropy(
                lg_pred.reshape(-1, lg_pred.shape[-1]),
                tgt[:, :, f_idx].reshape(-1),
                ignore_index=PAD_ID,
                reduction="none",
            ).view(B, Tm1)
            f_losses.append(fl)

        # Indices in V2_FACTOR_NAMES: 0=cls, 1=timing, 2=f0, 3=dur, 4..7=shape_fsq
        cls_nll = f_losses[0][:, 1:]
        timing_nll = f_losses[1][:, 1:]
        f0_nll = f_losses[2][:, 1:]
        dur_nll = f_losses[3][:, 1:]
        shape_nll = (f_losses[4] + f_losses[5] + f_losses[6] + f_losses[7])[:, 1:]
        total_nll = sum(f_losses[: min(10, len(f_losses))])[:, 1:]
        log_dt = torch.log1p(torch.clamp(dt_s[:, 2:], min=0.0) / 0.1)

        surp_feats = torch.stack(
            [total_nll, shape_nll, f0_nll, dur_nll, timing_nll, cls_nll, log_dt],
            dim=-1,
        )  # (B, T-2, 7)

        h_prev = h_full[:, 1:-1, :]  # causal state after observing ev_{i-1}
        h_cur = h_full[:, 2:, :]     # causal state after observing ev_i
        feat_cat = torch.cat(
            [h_prev, h_cur, torch.abs(h_cur - h_prev), surp_feats.to(h_full.dtype)],
            dim=-1,
        )
        turn_logits = self.turn_head(feat_cat).squeeze(-1)  # (B, T-2)
        return {
            "turn_logits": turn_logits,
            "surp_feats": surp_feats,
            "factor_logits": out["factor_logits"],
        }

    @torch.no_grad()
    def generate_behavior_conditioned(
        self,
        prefix_ids: torch.Tensor,
        prefix_dt_s: torch.Tensor,
        beh_name: str,
        turn_name: str = "<TURN:none>",
        max_new_events: int = 16,
        temperature: float = 0.85,
        top_p: float = 0.92,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively sample `max_new_events` conditioned on `<BEH:beh_name>`."""
        self.eval()
        ids = self.backbone._normalize_input_ids(prefix_ids).clone()
        B, T, _ = ids.shape
        dts = prefix_dt_s.clone().to(device=ids.device, dtype=torch.float32)
        beh_t = torch.full((B,), int(BEH_TO_ID.get(beh_name, 0)), device=ids.device, dtype=torch.long)
        turn_t = torch.full((B,), int(TURN_TO_ID.get(turn_name, 0)), device=ids.device, dtype=torch.long)
        temp = max(float(temperature), 1e-4)

        for _ in range(max_new_events):
            ctx_ids = ids[:, -(self.cfg.max_seq_len - 2) :, :]
            ctx_dts = dts[:, -(self.cfg.max_seq_len - 2) :]
            out = self.encode_backbone(ctx_ids, dt_s=ctx_dts, beh_id=beh_t, turn_id=turn_t)
            next_factors = []
            for logits in out["factor_logits"]:
                step_logits = logits[:, -1, :] / temp
                if step_logits.shape[-1] > 3:
                    step_logits[:, :3] = float("-inf")
                else:
                    step_logits[:, PAD_ID] = float("-inf")
                probs = F.softmax(step_logits, dim=-1)
                # Nucleus (top-p) filtering for clean biological contours
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    remove = cum_p > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_p = sorted_p.masked_fill(remove, 0.0)
                    sorted_p = sorted_p / torch.clamp(sorted_p.sum(dim=-1, keepdim=True), min=1e-8)
                    sampled_sorted = torch.multinomial(sorted_p, num_samples=1)
                    tok = torch.gather(sorted_idx, -1, sampled_sorted)
                else:
                    tok = torch.multinomial(probs, num_samples=1)
                next_factors.append(tok)
            next_ev = torch.stack(next_factors, dim=-1)
            dt_mu = out["dt_params"][:, -1, 0]
            next_dt = torch.clamp(
                torch.expm1(torch.clamp(dt_mu, min=0.0, max=5.0)) * self.cfg.dt_tau0_s,
                min=0.03,
                max=4.0,
            )
            ids = torch.cat([ids, next_ev], dim=1)
            dts = torch.cat([dts, next_dt.unsqueeze(1)], dim=1)
        return ids, dts


def _vocab_for_model(model: WaveGPT):
    return DEFAULT_V2_POLY_VOCAB if model.cfg.stream_mode == "v2_poly" else DEFAULT_V2_VOCAB


def _encode_event_for_model(ev: Dict[str, Any], model: WaveGPT) -> List[int]:
    vocab = _vocab_for_model(model)
    fids = vocab.encode_event(ev)
    n_f = model.n_factors
    if len(fids) < n_f:
        fids = fids + [3] * (n_f - len(fids))
    elif len(fids) > n_f:
        fids = fids[:n_f]
    return fids


def _decode_ids_for_model(ids_row: Sequence[int], model: WaveGPT) -> str:
    vocab = _vocab_for_model(model)
    return vocab.decode_ids(ids_row)


# ---------------------------------------------------------------------------
# Data Builders (Real HTTP-Range Streamers + Fast Offline --smoke Generators)
# ---------------------------------------------------------------------------

def _wrap_angle_diff_deg(a: float, b: float) -> float:
    return float(((a - b) + 180.0) % 360.0 - 180.0)


def _compute_per_event_tdoa_vectors(
    events: Sequence[Dict[str, Any]],
    arr_4ch: Optional[np.ndarray] = None,
    fs: float = 256000.0,
    coords: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Return per-event 6D TDOA bearing-delta features `(N, 6)` + valid bearing dicts."""
    bearings_all: List[Dict[str, float]] = []
    per_ev_b: List[Optional[Dict[str, float]]] = []

    for ev in events:
        if "az_deg" in ev and "el_deg" in ev:
            b = {
                "az_deg": float(ev["az_deg"]),
                "el_deg": float(ev["el_deg"]),
                "gcc_peak_mean": float(ev.get("gcc_peak_mean", 0.35)),
                "closure_ms": float(ev.get("closure_ms", 0.05)),
            }
            per_ev_b.append(b)
            bearings_all.append(b)
        elif arr_4ch is not None and coords is not None:
            i0 = max(0, int(round((float(ev.get("t0_s", 0.0)) - 0.01) * fs)))
            i1 = min(arr_4ch.shape[0], int(round((float(ev.get("t1_s", 0.1)) + 0.01) * fs)))
            b = None
            if i1 - i0 >= int(0.02 * fs):
                b = _g19._compute_tetra_3d_bearing(arr_4ch[i0:i1], fs=float(fs), coords_4x3=coords)
                if b is not None and b["closure_ms"] <= 0.25:
                    bearings_all.append(b)
                else:
                    b = None
            per_ev_b.append(b)
        else:
            per_ev_b.append(None)

    # Also sample 0.25s active windows for broadband click TDOA coverage when raw 4-ch is given
    if arr_4ch is not None and coords is not None:
        step = int(0.25 * fs)
        for s0 in range(0, arr_4ch.shape[0] - step, step):
            b = _g19._compute_tetra_3d_bearing(arr_4ch[s0 : s0 + step], fs=float(fs), coords_4x3=coords)
            if b is not None and b["closure_ms"] <= 0.20 and b["gcc_peak_mean"] > 0.08:
                bearings_all.append(b)

    N = len(events)
    feats = np.zeros((N, TDOA_FEAT_DIM), dtype=np.float32)
    prev_az: Optional[float] = None
    prev_el: Optional[float] = None
    for i, b in enumerate(per_ev_b):
        if b is None:
            continue
        az = float(b["az_deg"])
        el = float(b["el_deg"])
        d_az = 0.0 if prev_az is None else _wrap_angle_diff_deg(az, prev_az)
        d_el = 0.0 if prev_el is None else (el - prev_el)
        prev_az, prev_el = az, el
        feats[i] = [
            math.sin(math.radians(az)),
            math.cos(math.radians(az)),
            float(np.clip(el / 90.0, -1.0, 1.0)),
            float(np.clip(d_az / 180.0, -1.0, 1.0)),
            float(np.clip(d_el / 90.0, -1.0, 1.0)),
            float(np.clip(b.get("gcc_peak_mean", 0.0), 0.0, 1.0)),
        ]
    return feats, bearings_all


def _summarize_tetra_recording(
    entry: Dict[str, Any],
    recs: Sequence[Dict[str, Any]],
    tdoa_ev_feats: np.ndarray,
    bearings: Sequence[Dict[str, float]],
    dur_actual_s: float,
    hi_crest: float,
) -> Dict[str, Any]:
    cls_counts = Counter(str(r.get("token_v2_fields", {}).get("cls_phys", "OTH")) for r in recs)
    harm_counts = Counter(str(r.get("harm_bin", "H0")) for r in recs)
    vslot_counts = Counter(str(r.get("voice_slot", "V0")) for r in recs)
    f0_vals = [
        float(dequantize_log_f0_med(r.get("token_v2_fields", {}).get("log_f0_med", "F08")))
        for r in recs
        if r.get("token_v2_fields", {}).get("log_f0_med")
    ]
    dur_vals = [float(r.get("dur_s", 0.0)) for r in recs if float(r.get("dur_s", 0.0)) > 0]
    ovl_cnt = sum(1 for r in recs if str(r.get("overlap_ms_bin", "OM0")) != "OM0")

    if bearings:
        az_rad = np.deg2rad([b["az_deg"] for b in bearings])
        el_arr = np.asarray([b["el_deg"] for b in bearings], dtype=np.float64)
        R_az = float(math.hypot(float(np.mean(np.cos(az_rad))), float(np.mean(np.sin(az_rad)))))
        az_circ_std = float(math.sqrt(max(0.0, -2.0 * math.log(max(R_az, 1e-6)))))
        el_std = float(np.std(el_arr))
        gcc_mean = float(np.mean([b["gcc_peak_mean"] for b in bearings]))
        closure_med = float(np.median([b["closure_ms"] for b in bearings]))
    else:
        R_az, az_circ_std, el_std, gcc_mean, closure_med = 0.0, 0.0, 0.0, 0.0, 0.5

    d_az_abs = float(np.mean(np.abs(tdoa_ev_feats[:, 3]))) if tdoa_ev_feats.shape[0] > 0 else 0.0
    n_ev = max(1, len(recs))
    return {
        "audio_file": entry["audio_file"],
        "year": entry["year"],
        "group_id": entry["group_id"],
        "dominant_behavior": entry["dominant_behavior"],
        "dur_actual_s": round(float(dur_actual_s), 3),
        "n_events": int(len(recs)),
        "events": list(recs),
        "tdoa_ev_feats": tdoa_ev_feats,
        "summary_feats": {
            "event_rate_hz": len(recs) / max(dur_actual_s, 0.1),
            "ton_rate_hz": cls_counts.get("TON", 0) / max(dur_actual_s, 0.1),
            "clk_bzz_rate_hz": (
                cls_counts.get("CLK", 0)
                + cls_counts.get("BZZ", 0)
                + cls_counts.get("BUZ", 0)
                + cls_counts.get("PUL", 0)
            ) / max(dur_actual_s, 0.1),
            "ton_frac": cls_counts.get("TON", 0) / n_ev,
            "poly_multi_voice_frac": (len(recs) - vslot_counts.get("V0", 0)) / n_ev,
            "overlap_frac": ovl_cnt / n_ev,
            "harm_rich_frac": (harm_counts.get("H2", 0) + harm_counts.get("H3", 0)) / n_ev,
            "f0_med_khz": float(np.median(f0_vals)) / 1000.0 if f0_vals else 0.0,
            "f0_iqr_khz": float(np.percentile(f0_vals, 75) - np.percentile(f0_vals, 25)) / 1000.0
            if len(f0_vals) >= 2
            else 0.0,
            "dur_med_s": float(np.median(dur_vals)) if dur_vals else 0.0,
            "ultrasonic_crest": float(hi_crest),
            "n_valid_bearings": float(len(bearings)),
            "tdoa_az_circ_std": az_circ_std,
            "tdoa_az_R": R_az,
            "tdoa_el_std": el_std,
            "tdoa_gcc_peak": gcc_mean,
            "tdoa_closure_med_ms": closure_med,
            "tdoa_mean_abs_daz": d_az_abs,
        },
    }


def load_dolphinfree_dataset(
    max_tetra_wavs: int = 81,
    tetra_slice_s: float = 30.0,
    proposer_ckpt: Optional[Path] = None,
    smoke: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream all 81 behavior-labeled M=4 TETRA WAVs via HTTP Range (or synthesize in `--smoke`)."""
    t0 = time.time()
    if smoke:
        rng = np.random.default_rng(seed)
        records: List[Dict[str, Any]] = []
        # Generate 40 synthetic M=4 TETRA encounters (10 per behavior across 20 distinct groups)
        beh_specs = {
            "foraging":    {"cls": ("BZZ", "CLK", "TON"), "p": (0.45, 0.35, 0.20), "f0": (7500, 1200), "dur": 0.22, "dt": 0.14, "az_jit": 55.0, "crest": 14.0, "ovl": 0.15},
            "socialising": {"cls": ("TON", "PUL", "BZZ"), "p": (0.72, 0.18, 0.10), "f0": (11500, 2600), "dur": 0.48, "dt": 0.06, "az_jit": 42.0, "crest": 7.5,  "ovl": 0.48},
            "travelling":  {"cls": ("TON", "CLK", "TON"), "p": (0.80, 0.15, 0.05), "f0": (8800, 900),   "dur": 0.36, "dt": 0.55, "az_jit": 9.0,  "crest": 5.5,  "ovl": 0.05},
            "attracted":   {"cls": ("TON", "BZZ", "PUL"), "p": (0.55, 0.25, 0.20), "f0": (10200, 1800), "dur": 0.30, "dt": 0.20, "az_jit": 22.0, "crest": 10.0, "ovl": 0.28},
        }
        for b_idx, beh in enumerate(BEHAVIOR_CLASSES):
            sp = beh_specs[beh]
            for k in range(10):
                n_ev = int(rng.integers(14, 26))
                base_az = float(rng.uniform(-150.0, 150.0))
                t_cur = 0.2
                evs: List[Dict[str, Any]] = []
                for j in range(n_ev):
                    cls_c = str(rng.choice(sp["cls"], p=sp["p"]))
                    f_med = float(np.clip(rng.normal(sp["f0"][0], sp["f0"][1]), 2500.0, 20000.0))
                    dur = float(np.clip(rng.normal(sp["dur"], 0.08), 0.06, 1.2))
                    dt = float(np.clip(rng.exponential(sp["dt"]), 0.02, 2.5))
                    if rng.random() < sp["ovl"] and j > 0:
                        dt = -float(rng.uniform(0.03, min(0.15, dur * 0.5)))
                    u = np.linspace(0.0, 1.0, 16)
                    slope = rng.uniform(-0.35, 0.45) if beh == "socialising" else rng.uniform(-0.15, 0.15)
                    cf = np.clip(f_med * (1.0 + slope * (u - 0.5)), 1500.0, 22000.0)
                    pcls = "terminal_buzz" if cls_c == "BZZ" else ("click_train" if cls_c == "CLK" else ("periodic_pulse" if cls_c == "PUL" else "tonal"))
                    ev_d = {
                        "physics_class": pcls,
                        "contour_t": u * dur,
                        "contour_f": cf,
                        "f_median": f_med,
                        "dur_s": dur,
                        "t0_s": t_cur,
                        "t1_s": t_cur + dur,
                        "t0": t_cur,
                        "t1": t_cur + dur,
                        "dt_s": 0.0 if j == 0 else dt,
                        "best_k_harmonics": 2 if beh in ("socialising", "attracted") else 1,
                        "biphonic_detected": bool(beh == "socialising" and rng.random() < 0.25),
                    }
                    tok = encode_v2_token(ev_d, dt_s=None if j == 0 else dt)
                    ev_d["token_v2"] = tok.to_string()
                    ev_d["token_v2_fields"] = tok.to_dict()
                    ev_d["az_deg"] = float(((base_az + rng.normal(0.0, sp["az_jit"])) + 180.0) % 360.0 - 180.0)
                    ev_d["el_deg"] = float(np.clip(rng.normal(-12.0 if beh == "foraging" else -3.0, 6.0), -60.0, 45.0))
                    ev_d["gcc_peak_mean"] = float(np.clip(rng.normal(0.38, 0.08), 0.1, 0.9))
                    ev_d["closure_ms"] = 0.04
                    evs.append(ev_d)
                    t_cur = max(0.05, t_cur + dur + dt)
                evs = _g19._enrich_v2_poly(evs, max_voices=4)
                tdoa_f, b_list = _compute_per_event_tdoa_vectors(evs)
                entry = {
                    "year": "2021" if k < 5 else "2022",
                    "audio_file": f"smoke_{beh}_{k:02d}.wav",
                    "group_id": f"G_{beh}_{k // 2}",
                    "dominant_behavior": beh,
                }
                records.append(
                    _summarize_tetra_recording(
                        entry, evs, tdoa_f, b_list, dur_actual_s=max(5.0, t_cur), hi_crest=float(rng.normal(sp["crest"], 1.5))
                    )
                )
        return records, {
            "mode": "smoke_synthetic",
            "n_recordings": len(records),
            "class_counts": dict(Counter(r["dominant_behavior"] for r in records)),
            "bytes_streamed_mb": 0.0,
            "runtime_s": round(time.time() - t0, 2),
        }

    # Real HTTP-Range streaming of all 81 behavior-labeled M=4 TETRA WAVs from Zenodo 15681697
    _prep = _load_sibling("11_wave_token_dataset_prep.py", "wave_p5_prep")
    if proposer_ckpt is None or not proposer_ckpt.exists():
        raise FileNotFoundError(f"NeuralWhistleProposer checkpoint not found: {proposer_ckpt}")
    proposer = NeuralWhistleProposer(
        checkpoint_path=str(proposer_ckpt), device=DEVICE, prob_thresh=0.35, min_dur_s=0.04
    )

    hrf = _g19.HTTPRangeFile(_g19.DOLPHINFREE_ZIP_URL)
    bf = io.BufferedReader(hrf, buffer_size=524288)
    beh_cols = [
        "percent_travelling",
        "percent_foraging",
        "percent_socialising",
        "percent_milling",
        "percent_attracted",
    ]
    records = []
    total_v2_events = 0
    total_valid_bearings = 0

    with zipfile.ZipFile(bf, "r") as zf:
        coords_by_yr = {
            "2021": _g19._parse_tetra_coords_csv(
                zf.read("DOLPHINFREE_public/Tetra/Hydro_coordinates/coords-tetra-2021.csv").decode("utf-8")
            ),
            "2022": _g19._parse_tetra_coords_csv(
                zf.read("DOLPHINFREE_public/Tetra/Hydro_coordinates/coords-tetra-2022.csv").decode("utf-8")
            ),
        }
        wav_lookup = {
            n.split("/")[-1]: n
            for n in zf.namelist()
            if n.startswith("DOLPHINFREE_public/Tetra/Audio_data/") and n.endswith(".wav")
        }

        labeled_entries: List[Dict[str, Any]] = []
        for yr in ("2021", "2022"):
            rows = _g19.parse_xlsx_rows(
                zf.read(f"DOLPHINFREE_public/Tetra/Visual_observation/{yr}_observations.xlsx")
            )
            hdr = rows[0]
            for r in rows[1:]:
                d = dict(zip(hdr, r))
                af = d.get("audio_file", "").strip()
                if af not in wav_lookup:
                    continue
                vals = {}
                for bc in beh_cols:
                    try:
                        vals[bc.replace("percent_", "")] = float(d.get(bc, "NA"))
                    except Exception:
                        vals[bc.replace("percent_", "")] = -1.0
                if max(vals.values()) <= 0:
                    continue
                dom = max(vals, key=lambda k: vals[k])
                if dom not in BEHAVIOR_CLASSES:
                    continue
                labeled_entries.append(
                    {
                        "year": yr,
                        "audio_file": af,
                        "zip_path": wav_lookup[af],
                        "dominant_behavior": dom,
                        "group_id": f"{yr}_G{d.get('ID_group', af)}",
                    }
                )

        # Balance if max_tetra_wavs < total, otherwise take ALL 81
        if max_tetra_wavs < len(labeled_entries):
            by_beh: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for e in labeled_entries:
                by_beh[e["dominant_behavior"]].append(e)
            selected: List[Dict[str, Any]] = []
            for b in ("attracted", "socialising", "foraging"):
                selected.extend(by_beh[b])
            rem = max(0, max_tetra_wavs - len(selected))
            trav = by_beh["travelling"]
            if rem > 0 and trav:
                idxs = np.linspace(0, len(trav) - 1, min(rem, len(trav)), dtype=int)
                selected.extend([trav[int(i)] for i in idxs])
            selected = selected[:max_tetra_wavs]
        else:
            selected = labeled_entries

        print(
            f"[TASK A] Streaming {len(selected)}/{len(labeled_entries)} DOLPHINFREE M=4 TETRA WAVs "
            f"({tetra_slice_s:.1f}s slices)...",
            flush=True,
        )
        target_uncomp_bytes = int(tetra_slice_s * 256000 * 12) + 4096

        for idx_s, entry in enumerate(selected):
            try:
                with zf.open(entry["zip_path"], "r") as fwav:
                    raw = fwav.read(target_uncomp_bytes)
                arr, fs, _nch, _bps = _g19.decode_partial_wav_bytes(raw)
                dur_actual_s = arr.shape[0] / float(fs)
                x48 = resample_audio(arr[:, 0], fs_in=float(fs), fs_out=48000.0)
                # Extract events in 10s chunks so proposer captures full slice density
                recs_all: List[Dict[str, Any]] = []
                prev_t1: Optional[float] = None
                chunk_n = int(10.0 * 48000.0)
                for c0 in range(0, x48.size, chunk_n):
                    xc = x48[c0 : c0 + chunk_n]
                    if xc.size < int(0.5 * 48000.0):
                        continue
                    r_c, prev_t1, _ = _prep.extract_events_from_chunk(
                        x_chunk=xc,
                        fs=48000.0,
                        chunk_offset_s=c0 / 48000.0,
                        scale_factor=1.0,
                        proposer=proposer,
                        max_cands=32,
                        prev_t1_s=prev_t1,
                        corpus="DOLPHINFREE",
                        site_id=f"TETRA_{entry['year']}",
                        split="eval",
                        track="open",
                    )
                    recs_all.extend(r_c)
                recs_all = _g19._enrich_v2_poly(recs_all, max_voices=4)
                total_v2_events += len(recs_all)

                coords = coords_by_yr[entry["year"]]
                tdoa_f, bearings = _compute_per_event_tdoa_vectors(
                    recs_all, arr_4ch=arr, fs=float(fs), coords=coords
                )
                total_valid_bearings += len(bearings)

                sos_hi = sp_signal.butter(4, 25000.0 / (0.5 * fs), btype="highpass", output="sos")
                hi_sig = sp_signal.sosfiltfilt(sos_hi, arr[:, 0])
                hi_rms = float(np.sqrt(np.mean(hi_sig * hi_sig)) + 1e-12)
                hi_crest = float(np.percentile(np.abs(hi_sig), 99.9) / hi_rms)

                records.append(
                    _summarize_tetra_recording(
                        entry, recs_all, tdoa_f, bearings, dur_actual_s=dur_actual_s, hi_crest=hi_crest
                    )
                )
                if (idx_s + 1) % 10 == 0 or idx_s == len(selected) - 1:
                    print(
                        f"  [{idx_s + 1}/{len(selected)}] {entry['audio_file']} "
                        f"({entry['dominant_behavior']}): {len(recs_all)} events, {len(bearings)} bearings",
                        flush=True,
                    )
                del arr, x48, hi_sig
            except Exception as exc:
                print(f"  [WARN] Skipped {entry['audio_file']}: {exc}", flush=True)

    meta = {
        "mode": "real_http_range",
        "dataset": "DOLPHINFREE (Zenodo 15681697, M=4 TETRA 256 kHz, CC-BY-4.0)",
        "n_recordings": len(records),
        "slice_s": float(tetra_slice_s),
        "class_counts": dict(Counter(r["dominant_behavior"] for r in records)),
        "total_v2_poly_events": int(total_v2_events),
        "total_valid_3d_bearings": int(total_valid_bearings),
        "bytes_streamed_mb": round(hrf.bytes_fetched / 1e6, 2),
        "runtime_s": round(time.time() - t0, 2),
    }
    return records, meta


def load_openwhistle_sessions(
    smoke: bool = False,
    seed: int = 42,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Stream all 10 OpenWhistle unbalanced parquet shards via HTTP Range (or synthesize in `--smoke`)."""
    t0 = time.time()
    if smoke:
        rng = np.random.default_rng(seed + 101)
        callers = sorted(_g19.OPENWHISTLE_INDIVIDUALS)
        # Assign each named individual a distinct signature-whistle contour family
        caller_f0 = {c: 5500.0 + 1800.0 * i for i, c in enumerate(callers)}
        caller_slope = {c: -0.35 + 0.12 * i for i, c in enumerate(callers)}
        sessions: Dict[str, List[Dict[str, Any]]] = {}
        n_total = 0
        for s_idx in range(25):
            sname = f"smoke_sess_{s_idx:03d}"
            split = "test" if s_idx >= 20 else "train"
            pair = rng.choice(callers, size=3, replace=False).tolist()
            n_ev = int(rng.integers(14, 24))
            cur_c = pair[0]
            evs: List[Dict[str, Any]] = []
            t_cur = 0.0
            for j in range(n_ev):
                if j > 0:
                    # 35% chance of cross-dolphin switch, 65% same-dolphin bout
                    if rng.random() < 0.35:
                        cur_c = str(rng.choice([c for c in pair if c != cur_c]))
                        dt_s = float(rng.uniform(0.15, 2.2))
                    else:
                        dt_s = float(rng.uniform(0.35, 3.8))
                else:
                    dt_s = 0.0
                f_med = float(np.clip(rng.normal(caller_f0[cur_c], 450.0), 2000.0, 22000.0))
                dur = float(np.clip(rng.normal(0.42, 0.08), 0.12, 1.2))
                u = np.linspace(0.0, 1.0, 16)
                cf = np.clip(f_med * (1.0 + caller_slope[cur_c] * (u - 0.5)), 1500.0, 22000.0)
                ev_d = {
                    "physics_class": "tonal",
                    "contour_t": u * dur,
                    "contour_f": cf,
                    "f_median": f_med,
                    "dur_s": dur,
                    "best_k_harmonics": 1,
                    "biphonic_detected": False,
                }
                tok = encode_v2_token(ev_d, dt_s=None if j == 0 else dt_s)
                evs.append(
                    {
                        "session": sname,
                        "split": split,
                        "caller": cur_c,
                        "onset": t_cur,
                        "offset": t_cur + dur,
                        "dur_s": dur,
                        "dt_s": dt_s,
                        "token_v2": tok.to_string(),
                        "token_v2_fields": tok.to_dict(),
                        "harm_bin": "H1",
                        "voice_slot": "V0",
                        "overlap_ms_bin": "OM0",
                    }
                )
                t_cur += dur + dt_s
                n_total += 1
            sessions[sname] = evs
        return sessions, {
            "mode": "smoke_synthetic",
            "multi_call_sessions": len(sessions),
            "encoded_whistles": n_total,
            "bytes_streamed_mb": 0.0,
            "runtime_s": round(time.time() - t0, 2),
        }

    print("[TASK B] Streaming OpenWhistle (10 unbalanced Parquet shards via HTTP Range)...", flush=True)
    base_url = "https://huggingface.co/datasets/dolphinteam/OpenWhistle-Classification-Finetuning/resolve/main"
    want_cols = ["label", "name", "onset", "offset", "duration", "f0_time", "f0_hz", "f0_ok", "snr_db"]
    dfs = []
    bytes_streamed = 0
    for split, rel_path in _g19.OPENWHISTLE_UNBALANCED_SHARDS:
        url = f"{base_url}/{rel_path}"
        hrf = _g19.HTTPRangeFile(url)
        bf = io.BufferedReader(hrf, buffer_size=262144)
        pf = pq.ParquetFile(bf)
        cols = [c for c in want_cols if c in pf.schema_arrow.names]
        d = pf.read(columns=cols).to_pandas()
        d["split"] = split
        dfs.append(d)
        bytes_streamed += hrf.bytes_fetched

    full_df = pd.concat(dfs, ignore_index=True)
    full_df["caller"] = full_df["label"].map(_g19.OPENWHISTLE_LABEL_NAMES)

    sessions = defaultdict(list)
    n_valid = 0
    n_skipped = 0
    for sess_name, g in full_df.groupby("name", sort=False):
        g_sorted = g.sort_values("onset", kind="mergesort")
        prev_offset: Optional[float] = None
        for row in g_sorted.itertuples(index=False):
            f0_t = np.asarray(row.f0_time, dtype=np.float64) if row.f0_time is not None else np.array([])
            f0_hz = np.asarray(row.f0_hz, dtype=np.float64) if row.f0_hz is not None else np.array([])
            mask = np.isfinite(f0_hz) & (f0_hz > 200.0) & (f0_hz < 45000.0)
            if mask.sum() < 4:
                n_skipped += 1
                prev_offset = float(row.offset)
                continue
            ct = f0_t[mask] - f0_t[mask][0]
            cf = f0_hz[mask]
            dur_s = float(max(0.03, float(row.duration)))
            dt_s = 0.0 if prev_offset is None else float(float(row.onset) - prev_offset)
            ev_dict = {
                "physics_class": "tonal",
                "contour_t": ct,
                "contour_f": cf,
                "f_median": float(np.median(cf)),
                "dur_s": dur_s,
                "best_k_harmonics": 1,
                "biphonic_detected": False,
            }
            tok = encode_v2_token(ev_dict, dt_s=None if prev_offset is None else dt_s)
            prev_offset = float(row.offset)
            n_valid += 1
            sessions[str(sess_name)].append(
                {
                    "session": str(sess_name),
                    "split": str(row.split),
                    "caller": str(row.caller),
                    "onset": float(row.onset),
                    "offset": float(row.offset),
                    "dur_s": dur_s,
                    "dt_s": max(-0.5, min(60.0, dt_s)),
                    "token_v2": tok.to_string(),
                    "token_v2_fields": tok.to_dict(),
                    "harm_bin": "H1",
                    "voice_slot": "V0",
                    "overlap_ms_bin": "OM0",
                }
            )

    multi_sessions = {k: v for k, v in sessions.items() if len(v) >= 2}
    print(
        f"  Loaded {len(multi_sessions)} multi-call sessions ({n_valid} whistles, "
        f"{bytes_streamed / 1e6:.2f} MB streamed).",
        flush=True,
    )
    return multi_sessions, {
        "mode": "real_http_range",
        "dataset": "dolphinteam/OpenWhistle-Classification-Finetuning (CC-BY-4.0)",
        "multi_call_sessions": len(multi_sessions),
        "encoded_whistles": int(n_valid),
        "skipped_bad_f0": int(n_skipped),
        "bytes_streamed_mb": round(bytes_streamed / 1e6, 2),
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Task A: Wild Behavior Inference & Conditioning (Encounter/File-Grouped 5-Fold CV)
# ---------------------------------------------------------------------------

V2_POLY_SUMMARY_COLS: Tuple[str, ...] = (
    "event_rate_hz",
    "ton_rate_hz",
    "clk_bzz_rate_hz",
    "ton_frac",
    "poly_multi_voice_frac",
    "overlap_frac",
    "harm_rich_frac",
    "f0_med_khz",
    "f0_iqr_khz",
    "dur_med_s",
    "ultrasonic_crest",
)
TDOA_SUMMARY_COLS: Tuple[str, ...] = (
    "n_valid_bearings",
    "tdoa_az_circ_std",
    "tdoa_az_R",
    "tdoa_el_std",
    "tdoa_gcc_peak",
    "tdoa_closure_med_ms",
    "tdoa_mean_abs_daz",
)


def _prepare_tetra_tensors(
    records: Sequence[Dict[str, Any]],
    base_backbone: WaveGPT,
    max_events: int = 96,
) -> List[Dict[str, Any]]:
    """Pre-encode each TETRA recording into `(ids, dt, tdoa, global_feats, label)`."""
    n_f = base_backbone.n_factors
    items: List[Dict[str, Any]] = []
    for rec in records:
        evs = rec["events"][: max_events - 1]
        tdoa_raw = rec["tdoa_ev_feats"][: max_events - 1]
        seq_ids = [[BOS_ID] * n_f]
        seq_dts = [0.0]
        seq_td = [np.zeros(TDOA_FEAT_DIM, dtype=np.float32)]
        for i, ev in enumerate(evs):
            seq_ids.append(_encode_event_for_model(ev, base_backbone))
            seq_dts.append(float(ev.get("dt_s", 0.0) or 0.0))
            seq_td.append(tdoa_raw[i] if i < tdoa_raw.shape[0] else np.zeros(TDOA_FEAT_DIM, dtype=np.float32))
        sf = rec["summary_feats"]
        g_vec = np.array(
            [
                sf["tdoa_az_circ_std"],
                sf["tdoa_az_R"],
                sf["tdoa_el_std"] / 45.0,
                sf["tdoa_gcc_peak"],
                sf["tdoa_closure_med_ms"],
                sf["tdoa_mean_abs_daz"],
                math.log1p(max(0.0, sf["event_rate_hz"])),
                sf["ton_frac"],
                sf["poly_multi_voice_frac"],
                sf["ultrasonic_crest"] / 20.0,
            ],
            dtype=np.float32,
        )
        items.append(
            {
                "ids": np.asarray(seq_ids, dtype=np.int64),
                "dts": np.asarray(seq_dts, dtype=np.float32),
                "tdoa": np.asarray(seq_td, dtype=np.float32),
                "global_feats": np.nan_to_num(g_vec, nan=0.0, posinf=0.0, neginf=0.0),
                "y": BEHAVIOR_CLASSES.index(rec["dominant_behavior"]),
                "group_id": rec["group_id"],
                "audio_file": rec["audio_file"],
            }
        )
    return items


def _collate_tetra_batch(batch: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_l = max(it["ids"].shape[0] for it in batch)
    n_f = batch[0]["ids"].shape[1]
    ids = np.full((B, max_l, n_f), PAD_ID, dtype=np.int64)
    dts = np.zeros((B, max_l), dtype=np.float32)
    tdoa = np.zeros((B, max_l, TDOA_FEAT_DIM), dtype=np.float32)
    vmask = np.zeros((B, max_l), dtype=bool)
    gfeats = np.stack([it["global_feats"] for it in batch], axis=0)
    ys = np.array([it["y"] for it in batch], dtype=np.int64)
    for i, it in enumerate(batch):
        L = it["ids"].shape[0]
        ids[i, :L, :] = it["ids"]
        dts[i, :L] = it["dts"]
        tdoa[i, :L, :] = it["tdoa"]
        vmask[i, :L] = True
    return {
        "ids": torch.from_numpy(ids).to(device),
        "dts": torch.from_numpy(dts).to(device),
        "tdoa": torch.from_numpy(tdoa).to(device),
        "vmask": torch.from_numpy(vmask).to(device),
        "global_feats": torch.from_numpy(gfeats).to(device),
        "y": torch.from_numpy(ys).to(device),
    }


def _compute_multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, pred))
    macro_f1 = float(f1_score(y_true, pred, average="macro", zero_division=0))
    try:
        ovr_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        ovr_auc = 0.5

    rng = np.random.default_rng(seed)
    perm_aucs = []
    for _ in range(n_perm):
        yp = rng.permutation(y_true)
        try:
            perm_aucs.append(float(roc_auc_score(yp, probs, multi_class="ovr", average="macro")))
        except Exception:
            perm_aucs.append(0.5)
    perm_p = float((1 + sum(1 for a in perm_aucs if a >= ovr_auc)) / (len(perm_aucs) + 1))
    return {
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_ovr_auc": round(ovr_auc, 4),
        "permutation_p_auc": round(perm_p, 4),
        "chance_balanced_accuracy": round(1.0 / probs.shape[1], 4),
    }


def run_task_a_behavior_cv(
    records: Sequence[Dict[str, Any]],
    base_backbone: WaveGPT,
    epochs: int = 12,
    batch_size: int = 8,
    lr_head: float = 1.5e-3,
    lr_backbone: float = 1.5e-4,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Task A: Encounter/file-grouped 5-fold CV on DOLPHINFREE M=4 TETRA recordings."""
    print(f"\n[TASK A] Wild Behavior Inference CV (n={len(records)} recordings, 4 classes)...", flush=True)
    t0 = time.time()
    dev = torch.device(DEVICE)

    df = pd.DataFrame([{"group_id": r["group_id"], "dominant_behavior": r["dominant_behavior"], **r["summary_feats"]} for r in records])
    y = np.array([BEHAVIOR_CLASSES.index(r["dominant_behavior"]) for r in records], dtype=int)
    groups = np.array([r["group_id"] for r in records])

    # Encounter-grouped 5-fold CV (StratifiedGroupKFold if enough groups per class, else StratifiedKFold)
    n_splits = 5
    cv_kind = "StratifiedGroupKFold(group=encounter_id)"
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(sgkf.split(np.zeros(len(y)), y, groups))
        # Verify every fold's train set has all 4 classes
        if any(len(np.unique(y[tr])) < len(BEHAVIOR_CLASSES) for tr, _ in splits):
            raise ValueError("Insufficient groups per class for StratifiedGroupKFold")
    except Exception:
        cv_kind = "StratifiedKFold(file_level)"
        skf = StratifiedKFold(n_splits=min(n_splits, int(min(Counter(y).values()))), shuffle=True, random_state=seed)
        splits = list(skf.split(np.zeros(len(y)), y))

    # 1. Linear baselines (`v2_poly_only` vs `v2_poly_plus_tdoa`)
    results: Dict[str, Any] = {
        "cv_strategy": cv_kind,
        "n_folds": len(splits),
        "n_recordings": int(len(records)),
        "classes": list(BEHAVIOR_CLASSES),
        "class_counts": {c: int(np.sum(y == i)) for i, c in enumerate(BEHAVIOR_CLASSES)},
    }

    linear_oofs: Dict[str, np.ndarray] = {}
    for tag, cols in (
        ("v2_poly_only", list(V2_POLY_SUMMARY_COLS)),
        ("v2_poly_plus_tdoa_linear", list(V2_POLY_SUMMARY_COLS) + list(TDOA_SUMMARY_COLS)),
    ):
        X = np.nan_to_num(df[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        oof_prob = np.zeros((len(y), len(BEHAVIOR_CLASSES)), dtype=np.float64)
        for tr, te in splits:
            clf = Pipeline(
                [
                    ("sc", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")),
                ]
            )
            clf.fit(X[tr], y[tr])
            oof_prob[te] = clf.predict_proba(X[te])
        linear_oofs[tag] = oof_prob
        results[tag] = _compute_multiclass_metrics(y, oof_prob, n_perm=n_perm, seed=seed)
        print(
            f"  [{tag}] bal_acc={results[tag]['balanced_accuracy']:.4f}, "
            f"macro_f1={results[tag]['macro_f1']:.4f}, "
            f"ovr_auc={results[tag]['macro_ovr_auc']:.4f} (p={results[tag]['permutation_p_auc']:.4f})",
            flush=True,
        )

    # 2. Fine-tuned WaveGPT v2_poly (with 3D TDOA bearing delta features)
    items = _prepare_tetra_tensors(records, base_backbone, max_events=96)
    oof_wgpt = np.zeros((len(y), len(BEHAVIOR_CLASSES)), dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Class weights for imbalanced wild behavior counts
    cls_counts = np.bincount(y, minlength=len(BEHAVIOR_CLASSES)).astype(np.float32)
    cls_w = len(y) / (len(BEHAVIOR_CLASSES) * np.maximum(cls_counts, 1.0))
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=dev)

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        set_all_seeds(seed + fold_i)
        fold_model = BehaviorExchangeWaveGPT(copy.deepcopy(base_backbone)).to(dev)
        # Standardize global_feats strictly on train fold
        tr_g = np.stack([items[i]["global_feats"] for i in tr_idx], axis=0)
        g_mu = tr_g.mean(axis=0, keepdims=True)
        g_sd = tr_g.std(axis=0, keepdims=True) + 1e-6

        tr_items = []
        for i in tr_idx:
            d = dict(items[i])
            d["global_feats"] = ((d["global_feats"] - g_mu[0]) / g_sd[0]).astype(np.float32)
            tr_items.append(d)
        te_items = []
        for i in te_idx:
            d = dict(items[i])
            d["global_feats"] = ((d["global_feats"] - g_mu[0]) / g_sd[0]).astype(np.float32)
            te_items.append(d)

        head_params = [
            p for n, p in fold_model.named_parameters() if not n.startswith("backbone.")
        ]
        bb_params = list(fold_model.backbone.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": head_params, "lr": lr_head, "weight_decay": 1e-2},
                {"params": bb_params, "lr": lr_backbone, "weight_decay": 1e-2},
            ]
        )

        fold_model.train()
        for _ep in range(epochs):
            perm = rng.permutation(len(tr_items))
            for i0 in range(0, len(tr_items), batch_size):
                b_list = [tr_items[int(j)] for j in perm[i0 : i0 + batch_size]]
                b = _collate_tetra_batch(b_list, dev)
                opt.zero_grad(set_to_none=True)
                out = fold_model.forward_behavior(
                    b["ids"], b["dts"], b["tdoa"], b["global_feats"], b["vmask"], beh_cond_id=None
                )
                loss_cls = F.cross_entropy(out["behavior_logits"], b["y"], weight=cls_w_t)
                # Auxiliary behavior-prefix conditioned causal LM loss (teaches <BEH:...> prefix)
                loss_lm = fold_model.compute_conditioned_lm_loss(
                    b["ids"], dt_s=b["dts"], beh_id=b["y"] + 1, tdoa_feats=b["tdoa"]
                )
                loss = loss_cls + 0.10 * loss_lm
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 1.0)
                opt.step()

        fold_model.eval()
        with torch.no_grad():
            b_te = _collate_tetra_batch(te_items, dev)
            out_te = fold_model.forward_behavior(
                b_te["ids"], b_te["dts"], b_te["tdoa"], b_te["global_feats"], b_te["vmask"], beh_cond_id=None
            )
            probs_te = F.softmax(out_te["behavior_logits"], dim=-1).cpu().numpy()
            oof_wgpt[te_idx] = probs_te

        del fold_model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["wavegpt_v2_poly_tdoa_finetuned"] = _compute_multiclass_metrics(y, oof_wgpt, n_perm=n_perm, seed=seed)
    # Also evaluate 50/50 probability fusion of fine-tuned WaveGPT + v2_poly_plus_tdoa linear
    oof_ens = 0.5 * oof_wgpt + 0.5 * linear_oofs["v2_poly_plus_tdoa_linear"]
    results["ensemble_wavegpt_plus_v2_poly_tdoa"] = _compute_multiclass_metrics(y, oof_ens, n_perm=n_perm, seed=seed)
    results["delta_auc_wavegpt_vs_v2_poly_only"] = round(
        results["wavegpt_v2_poly_tdoa_finetuned"]["macro_ovr_auc"]
        - results["v2_poly_only"]["macro_ovr_auc"],
        4,
    )
    results["runtime_s"] = round(time.time() - t0, 2)
    print(
        f"  [wavegpt_v2_poly_tdoa_finetuned] bal_acc={results['wavegpt_v2_poly_tdoa_finetuned']['balanced_accuracy']:.4f}, "
        f"macro_f1={results['wavegpt_v2_poly_tdoa_finetuned']['macro_f1']:.4f}, "
        f"ovr_auc={results['wavegpt_v2_poly_tdoa_finetuned']['macro_ovr_auc']:.4f} "
        f"(p={results['wavegpt_v2_poly_tdoa_finetuned']['permutation_p_auc']:.4f})",
        flush=True,
    )
    return results


# ---------------------------------------------------------------------------
# Task B: Known-Individual Turn-Taking on OpenWhistle (Session-Grouped 5-Fold CV)
# ---------------------------------------------------------------------------

def _encode_openwhistle_sessions(
    sessions: Dict[str, List[Dict[str, Any]]],
    base_backbone: WaveGPT,
    max_len: int = 128,
) -> List[Dict[str, Any]]:
    """Encode multi-call OpenWhistle sessions into padded-ready sequence chunks with ground-truth
    `same (0)` vs. `switch (1)` transition labels for named individuals."""
    n_f = base_backbone.n_factors
    chunks: List[Dict[str, Any]] = []
    for sname, evs in sessions.items():
        if len(evs) < 2:
            continue
        # Slice long sessions into non-overlapping chunks up to max_len - 1
        step = max(2, max_len - 2)
        for st in range(0, len(evs), step):
            sub = evs[st : st + step]
            if len(sub) < 2:
                continue
            seq_ids = [[BOS_ID] * n_f]
            seq_dts = [0.0]
            for i, ev in enumerate(sub):
                seq_ids.append(_encode_event_for_model(ev, base_backbone))
                seq_dts.append(0.0 if i == 0 else float(ev["dt_s"]))
            # Transition labels for indices 1..len(sub)-1 (length len(sub)-1)
            y_turn = []
            valid_mask = []
            dt_trans = []
            for i in range(1, len(sub)):
                c_prev = sub[i - 1]["caller"]
                c_cur = sub[i]["caller"]
                is_named = (c_prev in _g19.OPENWHISTLE_INDIVIDUALS) and (c_cur in _g19.OPENWHISTLE_INDIVIDUALS)
                y_turn.append(1 if (is_named and c_prev != c_cur) else 0)
                valid_mask.append(bool(is_named))
                dt_trans.append(float(sub[i]["dt_s"]))
            if not any(valid_mask):
                continue
            chunks.append(
                {
                    "session": sname,
                    "ids": np.asarray(seq_ids, dtype=np.int64),
                    "dts": np.asarray(seq_dts, dtype=np.float32),
                    "y_turn": np.asarray(y_turn, dtype=np.float32),
                    "valid_mask": np.asarray(valid_mask, dtype=bool),
                    "dt_trans": np.asarray(dt_trans, dtype=np.float32),
                }
            )
    return chunks


def _collate_turn_batch(batch: Sequence[Dict[str, Any]], device: torch.device) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_l = max(it["ids"].shape[0] for it in batch)
    n_f = batch[0]["ids"].shape[1]
    ids = np.full((B, max_l, n_f), PAD_ID, dtype=np.int64)
    dts = np.zeros((B, max_l), dtype=np.float32)
    y_turn = np.zeros((B, max(1, max_l - 2)), dtype=np.float32)
    vmask = np.zeros((B, max(1, max_l - 2)), dtype=bool)
    dt_trans = np.zeros((B, max(1, max_l - 2)), dtype=np.float32)
    for i, it in enumerate(batch):
        L = it["ids"].shape[0]
        ids[i, :L, :] = it["ids"]
        dts[i, :L] = it["dts"]
        nt = it["y_turn"].shape[0]
        y_turn[i, :nt] = it["y_turn"]
        vmask[i, :nt] = it["valid_mask"]
        dt_trans[i, :nt] = it["dt_trans"]
    return {
        "ids": torch.from_numpy(ids).to(device),
        "dts": torch.from_numpy(dts).to(device),
        "y_turn": torch.from_numpy(y_turn).to(device),
        "vmask": torch.from_numpy(vmask).to(device),
        "dt_trans": torch.from_numpy(dt_trans).to(device),
    }


def _eval_turn_predictions(y_true: np.ndarray, probs: np.ndarray, dts: np.ndarray) -> Dict[str, Any]:
    def _sub(mask: np.ndarray, name: str) -> Dict[str, Any]:
        yt = y_true[mask]
        pr = probs[mask]
        if yt.size < 10 or len(np.unique(yt)) < 2:
            return {"subset": name, "n_transitions": int(yt.size), "note": "insufficient"}
        auc = float(roc_auc_score(yt, pr))
        pred = (pr >= 0.5).astype(int)
        return {
            "subset": name,
            "n_transitions": int(yt.size),
            "n_same": int(np.sum(yt == 0)),
            "n_switch": int(np.sum(yt == 1)),
            "roc_auc": round(auc, 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(yt, pred)), 4),
            "macro_f1": round(float(f1_score(yt, pred, average="macro", zero_division=0)), 4),
        }

    all_m = _sub(np.ones(y_true.size, dtype=bool), "overall")
    rap_m = _sub(dts <= 2.0, "rapid_dt_le_2s")
    return {"overall": all_m, "rapid_le_2s": rap_m}


def run_task_b_turn_taking_cv(
    sessions: Dict[str, List[Dict[str, Any]]],
    base_backbone: WaveGPT,
    epochs: int = 8,
    batch_size: int = 12,
    lr_head: float = 1.5e-3,
    lr_backbone: float = 1.0e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Task B: Session-grouped 5-fold CV on OpenWhistle 7 named dolphins."""
    print(f"\n[TASK B] Known-Individual Turn-Taking CV ({len(sessions)} sessions)...", flush=True)
    t0 = time.time()
    dev = torch.device(DEVICE)
    rng = np.random.default_rng(seed)

    # Build within-session shuffled null (preserves timing grid, shuffles caller/contour order)
    shuffled_sessions: Dict[str, List[Dict[str, Any]]] = {}
    for sname, evs in sessions.items():
        perm = rng.permutation(len(evs))
        sh = []
        for idx_p, orig_i in enumerate(perm):
            ec = dict(evs[int(orig_i)])
            ec["dt_s"] = evs[idx_p]["dt_s"]
            sh.append(ec)
        shuffled_sessions[sname] = sh

    chunks = _encode_openwhistle_sessions(sessions, base_backbone, max_len=128)
    shuf_chunks = _encode_openwhistle_sessions(shuffled_sessions, base_backbone, max_len=128)
    shuf_by_sess: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sc in shuf_chunks:
        shuf_by_sess[sc["session"]].append(sc)

    chunk_sessions = np.array([c["session"] for c in chunks])
    uniq_sess = np.unique(chunk_sessions)
    n_splits = min(5, len(uniq_sess))
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(np.zeros(len(chunks)), groups=chunk_sessions))

    # 1. Zero-shot WaveGPT surprisal baseline (total_nll)
    zs_y, zs_surp, zs_dt = [], [], []
    zs_model = BehaviorExchangeWaveGPT(copy.deepcopy(base_backbone)).to(dev)
    zs_model.eval()
    with torch.no_grad():
        for i0 in range(0, len(chunks), batch_size):
            b = _collate_turn_batch(chunks[i0 : i0 + batch_size], dev)
            out = zs_model.forward_turn_transitions(b["ids"], b["dts"])
            m = b["vmask"]
            if m.any():
                zs_y.append(b["y_turn"][m].cpu().numpy())
                zs_surp.append(out["surp_feats"][..., 0][m].cpu().numpy())  # total_nll
                zs_dt.append(b["dt_trans"][m].cpu().numpy())
    del zs_model
    zs_y_arr = np.concatenate(zs_y)
    zs_surp_arr = np.concatenate(zs_surp)
    zs_dt_arr = np.concatenate(zs_dt)
    zs_auc_all = float(roc_auc_score(zs_y_arr, zs_surp_arr)) if len(np.unique(zs_y_arr)) == 2 else 0.5
    rap_mask_zs = zs_dt_arr <= 2.0
    zs_auc_rap = (
        float(roc_auc_score(zs_y_arr[rap_mask_zs], zs_surp_arr[rap_mask_zs]))
        if np.sum(rap_mask_zs) >= 10 and len(np.unique(zs_y_arr[rap_mask_zs])) == 2
        else 0.5
    )
    print(
        f"  [zero_shot_total_nll] n={zs_y_arr.size} | overall AUC={zs_auc_all:.4f}, rapid<=2s AUC={zs_auc_rap:.4f} "
        f"(Pass 3 ref={PASS3_ZEROSHOT_OPENWHISTLE_AUC:.4f})",
        flush=True,
    )

    # 2. Fine-tuned WaveGPT + Turn-Taking Head (session-grouped 5-fold CV)
    oof_y_list, oof_p_list, oof_dt_list = [], [], []
    shuf_y_list, shuf_p_list, shuf_dt_list = [], [], []

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        set_all_seeds(seed + 200 + fold_i)
        fold_model = BehaviorExchangeWaveGPT(copy.deepcopy(base_backbone)).to(dev)
        tr_chunks = [chunks[int(i)] for i in tr_idx]
        te_chunks = [chunks[int(i)] for i in te_idx]
        te_sess_set = set(c["session"] for c in te_chunks)
        te_shuf_chunks = [c for s in te_sess_set for c in shuf_by_sess.get(s, [])]

        # Compute pos_weight for balanced BCE on training fold
        tr_pos = sum(float(np.sum(c["y_turn"][c["valid_mask"]])) for c in tr_chunks)
        tr_tot = sum(float(np.sum(c["valid_mask"])) for c in tr_chunks)
        tr_neg = max(1.0, tr_tot - tr_pos)
        pos_w = torch.tensor([tr_neg / max(1.0, tr_pos)], dtype=torch.float32, device=dev)

        head_params = [p for n, p in fold_model.named_parameters() if not n.startswith("backbone.")]
        bb_params = list(fold_model.backbone.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": head_params, "lr": lr_head, "weight_decay": 1e-2},
                {"params": bb_params, "lr": lr_backbone, "weight_decay": 1e-2},
            ]
        )

        fold_model.train()
        for _ep in range(epochs):
            perm = rng.permutation(len(tr_chunks))
            for i0 in range(0, len(tr_chunks), batch_size):
                b = _collate_turn_batch([tr_chunks[int(j)] for j in perm[i0 : i0 + batch_size]], dev)
                opt.zero_grad(set_to_none=True)
                out = fold_model.forward_turn_transitions(b["ids"], b["dts"])
                m = b["vmask"]
                if not m.any():
                    continue
                loss_turn = F.binary_cross_entropy_with_logits(out["turn_logits"][m], b["y_turn"][m], pos_weight=pos_w)
                # Auxiliary <TURN:same|switch> prefix-conditioned LM loss (dominant turn label per chunk)
                dom_turn = (b["y_turn"].mean(dim=1) >= 0.35).long() + 1  # 1=same, 2=switch
                loss_lm = fold_model.compute_conditioned_lm_loss(b["ids"], dt_s=b["dts"], turn_id=dom_turn)
                loss = loss_turn + 0.05 * loss_lm
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 1.0)
                opt.step()

        fold_model.eval()
        with torch.no_grad():
            for i0 in range(0, len(te_chunks), batch_size):
                b = _collate_turn_batch(te_chunks[i0 : i0 + batch_size], dev)
                out = fold_model.forward_turn_transitions(b["ids"], b["dts"])
                m = b["vmask"]
                if m.any():
                    oof_y_list.append(b["y_turn"][m].cpu().numpy())
                    oof_p_list.append(torch.sigmoid(out["turn_logits"][m]).cpu().numpy())
                    oof_dt_list.append(b["dt_trans"][m].cpu().numpy())
            for i0 in range(0, len(te_shuf_chunks), batch_size):
                b = _collate_turn_batch(te_shuf_chunks[i0 : i0 + batch_size], dev)
                out = fold_model.forward_turn_transitions(b["ids"], b["dts"])
                m = b["vmask"]
                if m.any():
                    shuf_y_list.append(b["y_turn"][m].cpu().numpy())
                    shuf_p_list.append(torch.sigmoid(out["turn_logits"][m]).cpu().numpy())
                    shuf_dt_list.append(b["dt_trans"][m].cpu().numpy())

        del fold_model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_y = np.concatenate(oof_y_list)
    oof_p = np.concatenate(oof_p_list)
    oof_dt = np.concatenate(oof_dt_list)
    shuf_y = np.concatenate(shuf_y_list)
    shuf_p = np.concatenate(shuf_p_list)
    shuf_dt = np.concatenate(shuf_dt_list)

    real_eval = _eval_turn_predictions(oof_y, oof_p, oof_dt)
    shuf_eval = _eval_turn_predictions(shuf_y, shuf_p, shuf_dt)

    # Mann-Whitney U on predicted switch probability (same vs switch)
    p_same = oof_p[oof_y == 0]
    p_sw = oof_p[oof_y == 1]
    mw_p = float(sp_stats.mannwhitneyu(p_same, p_sw, alternative="two-sided")[1]) if p_same.size >= 5 and p_sw.size >= 5 else 1.0

    ft_auc = real_eval["overall"].get("roc_auc", 0.5)
    sh_auc = shuf_eval["overall"].get("roc_auc", 0.5)
    print(
        f"  [wavegpt_turn_finetuned] overall AUC={ft_auc:.4f} (vs Pass 3 zero-shot {PASS3_ZEROSHOT_OPENWHISTLE_AUC:.4f}, "
        f"delta={ft_auc - PASS3_ZEROSHOT_OPENWHISTLE_AUC:+.4f}), "
        f"rapid<=2s AUC={real_eval['rapid_le_2s'].get('roc_auc', 0.5):.4f}, "
        f"shuffled_null AUC={sh_auc:.4f}",
        flush=True,
    )

    return {
        "cv_strategy": f"GroupKFold(n_splits={n_splits}, group=session)",
        "n_sessions": int(len(uniq_sess)),
        "n_chunks": int(len(chunks)),
        "pass3_zeroshot_reference_auc": PASS3_ZEROSHOT_OPENWHISTLE_AUC,
        "current_ckpt_zeroshot_total_nll": {
            "n_transitions": int(zs_y_arr.size),
            "overall_roc_auc": round(zs_auc_all, 4),
            "rapid_le_2s_roc_auc": round(zs_auc_rap, 4),
        },
        "wavegpt_turn_finetuned": real_eval,
        "within_session_shuffled_null": shuf_eval,
        "delta_auc_vs_pass3_zeroshot": round(ft_auc - PASS3_ZEROSHOT_OPENWHISTLE_AUC, 4),
        "delta_auc_vs_shuffled_null": round(ft_auc - sh_auc, 4),
        "mannwhitney_p_same_vs_switch": float(f"{mw_p:.3e}"),
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Final Multi-Task Grounded Model Training + Task C Behavior-Conditioned Synthesis
# ---------------------------------------------------------------------------

def train_final_grounded_model(
    base_backbone: WaveGPT,
    tetra_records: Sequence[Dict[str, Any]],
    ow_sessions: Dict[str, List[Dict[str, Any]]],
    epochs: int = 12,
    batch_size: int = 8,
    lr_head: float = 1.5e-3,
    lr_backbone: float = 1.5e-4,
    seed: int = 42,
) -> Tuple[BehaviorExchangeWaveGPT, Dict[str, Any]]:
    """Train the deployable Pass 5 `v8_open_grounded` model jointly on DOLPHINFREE `<BEH:...>`
    and OpenWhistle `<TURN:...>` so both conditioning prefixes and heads are calibrated."""
    print("\n[FINAL MODEL] Training joint Behavior- & Turn-Taking-Conditioned WaveGPT (`v8_open_grounded`)...", flush=True)
    t0 = time.time()
    set_all_seeds(seed)
    dev = torch.device(DEVICE)
    rng = np.random.default_rng(seed)

    model = BehaviorExchangeWaveGPT(copy.deepcopy(base_backbone)).to(dev)
    tetra_items = _prepare_tetra_tensors(tetra_records, base_backbone, max_events=96)
    g_all = np.stack([it["global_feats"] for it in tetra_items], axis=0)
    g_mu = g_all.mean(axis=0)
    g_sd = g_all.std(axis=0) + 1e-6
    for it in tetra_items:
        it["global_feats"] = ((it["global_feats"] - g_mu) / g_sd).astype(np.float32)

    ow_chunks = _encode_openwhistle_sessions(ow_sessions, base_backbone, max_len=128)
    y_beh = np.array([it["y"] for it in tetra_items], dtype=int)
    cls_counts = np.bincount(y_beh, minlength=len(BEHAVIOR_CLASSES)).astype(np.float32)
    cls_w_t = torch.tensor(len(y_beh) / (len(BEHAVIOR_CLASSES) * np.maximum(cls_counts, 1.0)), dtype=torch.float32, device=dev)

    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    bb_params = list(model.backbone.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_head, "weight_decay": 1e-2},
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 1e-2},
        ]
    )

    model.train()
    loss_hist: List[float] = []
    for _ep in range(epochs):
        ep_losses: List[float] = []
        # Step 1: DOLPHINFREE behavior-conditioned LM + behavior classification
        perm_a = rng.permutation(len(tetra_items))
        for i0 in range(0, len(tetra_items), batch_size):
            b = _collate_tetra_batch([tetra_items[int(j)] for j in perm_a[i0 : i0 + batch_size]], dev)
            opt.zero_grad(set_to_none=True)
            out = model.forward_behavior(b["ids"], b["dts"], b["tdoa"], b["global_feats"], b["vmask"])
            l_cls = F.cross_entropy(out["behavior_logits"], b["y"], weight=cls_w_t)
            l_lm = model.compute_conditioned_lm_loss(b["ids"], dt_s=b["dts"], beh_id=b["y"] + 1, tdoa_feats=b["tdoa"])
            loss = l_cls + 0.35 * l_lm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.detach().cpu()))

        # Step 2: OpenWhistle turn-taking + <TURN:same|switch> conditioned LM (capped batches/epoch for balance)
        perm_b = rng.permutation(len(ow_chunks))[: max(len(tetra_items) * 2, 48)]
        for i0 in range(0, len(perm_b), batch_size):
            b = _collate_turn_batch([ow_chunks[int(j)] for j in perm_b[i0 : i0 + batch_size]], dev)
            opt.zero_grad(set_to_none=True)
            out = model.forward_turn_transitions(b["ids"], b["dts"])
            m = b["vmask"]
            if not m.any():
                continue
            l_turn = F.binary_cross_entropy_with_logits(out["turn_logits"][m], b["y_turn"][m])
            dom_turn = (b["y_turn"].mean(dim=1) >= 0.35).long() + 1
            l_lm = model.compute_conditioned_lm_loss(b["ids"], dt_s=b["dts"], turn_id=dom_turn)
            loss = l_turn + 0.10 * l_lm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.detach().cpu()))
        loss_hist.append(float(np.mean(ep_losses)))

    model.eval()
    return model, {
        "n_params_total": int(sum(p.numel() for p in model.parameters())),
        "n_params_backbone": int(model.backbone.count_parameters()),
        "epochs": int(epochs),
        "initial_loss": round(loss_hist[0], 4) if loss_hist else None,
        "final_loss": round(loss_hist[-1], 4) if loss_hist else None,
        "runtime_s": round(time.time() - t0, 2),
    }


def run_task_c_behavior_synthesis(
    model: BehaviorExchangeWaveGPT,
    tetra_records: Sequence[Dict[str, Any]],
    out_dir: Path,
    n_gen_events: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Task C: Generate 3 clean 48 kHz `.wav` bouts conditioned on `foraging`, `socialising`,
    and `travelling` using polyphonic + harmonic synthesis."""
    print("\n[TASK C] Behavior-Conditioned 48 kHz Polyphonic Synthesis (foraging / socialising / travelling)...", flush=True)
    t0 = time.time()
    set_all_seeds(seed + 500)
    dev = torch.device(DEVICE)
    synth_dir = out_dir / "synth_bouts"
    synth_dir.mkdir(parents=True, exist_ok=True)

    target_behaviors = ("foraging", "socialising", "travelling")
    by_beh: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in tetra_records:
        if len(r["events"]) >= 3:
            by_beh[r["dominant_behavior"]].append(r)

    bouts_meta: Dict[str, Any] = {}
    n_f = model.backbone.n_factors

    for beh in target_behaviors:
        # Use 2 real events from the target behavior as a natural acoustic prompt + <BEH:beh> prefix
        seed_evs = by_beh[beh][0]["events"][:2] if by_beh[beh] else []
        pref_ids = [[BOS_ID] * n_f]
        pref_dts = [0.0]
        for i, ev in enumerate(seed_evs):
            pref_ids.append(_encode_event_for_model(ev, model.backbone))
            pref_dts.append(0.0 if i == 0 else float(ev.get("dt_s", 0.15) or 0.15))

        ids_t = torch.tensor([pref_ids], dtype=torch.long, device=dev)
        dts_t = torch.tensor([pref_dts], dtype=torch.float32, device=dev)
        turn_hint = "switch" if beh == "socialising" else "same"
        gen_ids, gen_dts = model.generate_behavior_conditioned(
            ids_t,
            dts_t,
            beh_name=beh,
            turn_name=turn_hint,
            max_new_events=n_gen_events,
            temperature=0.85,
            top_p=0.92,
        )

        # Decode generated tokens (skipping BOS at index 0)
        seq_ids_np = gen_ids[0, 1:].cpu().numpy()
        seq_dts_np = gen_dts[0, 1:].cpu().numpy()
        decoded_events: List[Dict[str, Any]] = []
        cls_counts: Counter = Counter()
        f0_list: List[float] = []

        for step_i in range(seq_ids_np.shape[0]):
            tok_str = _decode_ids_for_model(seq_ids_np[step_i], model.backbone)
            if "<PAD>" in tok_str or "<BOS>" in tok_str or "<UNK>" in tok_str:
                continue
            dt_val = float(seq_dts_np[step_i])
            # Slight overlap for socialising multi-voice bouts when model emits OV1/V1..V3
            if beh == "socialising" and ("|OV1|" in tok_str or "|V1|" in tok_str or "|V2|" in tok_str):
                dt_val = -0.08
            elif beh == "travelling":
                dt_val = max(0.25, dt_val)
            ev_dict = {
                "token_v2_poly" if model.stream_mode == "v2_poly" else "token_v2": tok_str,
                "dt_s": 0.0 if step_i == 0 else dt_val,
            }
            decoded_events.append(ev_dict)
            parts = tok_str.strip("<>").split("|")
            if len(parts) >= 3:
                cls_counts[parts[0]] += 1
                try:
                    f0_list.append(float(dequantize_log_f0_med(parts[2])))
                except Exception:
                    pass

        mix, rmeta = render_polyphonic_sequence(
            decoded_events,
            fs=48000.0,
            add_ocean_reverb=True,
            target_peak=0.90,
        )
        wav_path = synth_dir / f"pass5_synth_{beh}_48k.wav"
        wav_info = save_pcm16_wav(wav_path, mix, fs=48000)

        n_dec = max(1, len(decoded_events))
        bouts_meta[beh] = {
            **wav_info,
            "condition_prefix": f"<BEH:{beh}> <TURN:{turn_hint}>",
            "n_events": int(len(decoded_events)),
            "max_simultaneous_voices": int(rmeta["max_simultaneous_voices"]),
            "voice_slots_used": rmeta["voice_slots_used"],
            "cls_counts": dict(cls_counts),
            "ton_frac": round(cls_counts.get("TON", 0) / n_dec, 3),
            "clk_bzz_frac": round(
                (cls_counts.get("CLK", 0) + cls_counts.get("BZZ", 0) + cls_counts.get("BUZ", 0)) / n_dec, 3
            ),
            "mean_f0_hz": round(float(np.mean(f0_list)), 1) if f0_list else 0.0,
            "sample_tokens": [
                e.get("token_v2_poly", e.get("token_v2", "")) for e in decoded_events[:5]
            ],
        }
        print(
            f"  [{beh}] saved {wav_path.name} ({wav_info['dur_s']}s, {len(decoded_events)} events, "
            f"voices={rmeta['max_simultaneous_voices']}, mean_f0={bouts_meta[beh]['mean_f0_hz']} Hz, "
            f"cls={dict(cls_counts)})",
            flush=True,
        )

    return {
        "fs": 48000,
        "add_ocean_reverb": True,
        "bouts": bouts_meta,
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Main CLI Driver
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="WAVE-AUDIT v8 Pass 5: Behavior- & Turn-Taking-Conditioned WaveGPT (`v8_open_grounded`)"
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Path to Pass 4 v2_poly (or Pass 3 v2) WaveGPT checkpoint")
    parser.add_argument("--proposer-ckpt", type=str, default=None, help="Path to wave_audit_proposer_v6_open.pt")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for receipt, weights & WAVs")
    parser.add_argument("--max-tetra-wavs", type=int, default=81, help="Number of DOLPHINFREE M=4 TETRA WAVs (default: all 81)")
    parser.add_argument("--tetra-slice-s", type=float, default=30.0, help="Seconds per DOLPHINFREE M=4 TETRA WAV slice")
    parser.add_argument("--epochs-beh", type=int, default=14, help="Epochs per fold for Task A behavior fine-tuning")
    parser.add_argument("--epochs-turn", type=int, default=8, help="Epochs per fold for Task B turn-taking fine-tuning")
    parser.add_argument("--epochs-final", type=int, default=14, help="Epochs for final joint Pass 5 checkpoint")
    parser.add_argument("--n-perm", type=int, default=200, help="Permutation iterations for Task A p-value")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Fast offline local smoke test (< 30 s)")
    args = parser.parse_args()

    t_all = time.time()
    set_all_seeds(args.seed)

    # Resolve output directory
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.smoke:
        out_dir = _PROJ / "hydro-analyse" / "ergebnisse" / "explorativ" / "wave_v8_results" / "pass5_smoke"
    elif os.path.isdir("/content"):
        out_dir = Path("/content/wave_v8_results_pass5")
    else:
        out_dir = _PROJ / "hydro-analyse" / "ergebnisse" / "explorativ" / "wave_v8_results" / "pass5_behavior_exchange"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load pretrained WaveGPT checkpoint (Pass 4 v2_poly preferred, fallback to Pass 3 v2)
    ckpt_path = resolve_existing_path(args.ckpt, DEFAULT_CKPT_CANDIDATES)
    if ckpt_path is not None:
        base_backbone, ckpt_meta = load_wave_gpt_checkpoint(str(ckpt_path), map_location="cpu")
        ckpt_source = str(ckpt_path)
    elif args.smoke:
        # Fallback to fresh tiny v2_poly model if no checkpoint exists on disk
        cfg_tiny = WaveGPTConfig.from_preset("cpu", stream_mode="v2_poly", max_seq_len=256)
        base_backbone = WaveGPT(cfg_tiny)
        ckpt_meta = {"preset": "cpu_smoke_init", "track": "open"}
        ckpt_source = "fresh_tiny_v2_poly_smoke"
    else:
        raise FileNotFoundError(
            f"No WaveGPT checkpoint found. Pass --ckpt or place weights in {DEFAULT_CKPT_CANDIDATES[0]}"
        )

    print(
        f"[INIT] Loaded backbone={ckpt_source} | stream_mode={base_backbone.cfg.stream_mode} | "
        f"params={base_backbone.count_parameters():,} | device={DEVICE} | smoke={args.smoke}",
        flush=True,
    )

    epochs_beh = 3 if args.smoke else args.epochs_beh
    epochs_turn = 2 if args.smoke else args.epochs_turn
    epochs_final = 3 if args.smoke else args.epochs_final
    n_perm = 50 if args.smoke else args.n_perm

    proposer_path = resolve_existing_path(args.proposer_ckpt, DEFAULT_PROPOSER_CANDIDATES)

    # 1. Load datasets (HTTP Range streaming in full mode, fast synthetic in --smoke)
    tetra_records, tetra_meta = load_dolphinfree_dataset(
        max_tetra_wavs=args.max_tetra_wavs,
        tetra_slice_s=args.tetra_slice_s,
        proposer_ckpt=proposer_path,
        smoke=args.smoke,
        seed=args.seed,
    )
    ow_sessions, ow_meta = load_openwhistle_sessions(smoke=args.smoke, seed=args.seed)

    # 2. Task A: Wild Behavior Inference CV
    task_a_res = run_task_a_behavior_cv(
        tetra_records,
        base_backbone,
        epochs=epochs_beh,
        batch_size=8,
        n_perm=n_perm,
        seed=args.seed,
    )

    # 3. Task B: Known-Individual Turn-Taking CV
    task_b_res = run_task_b_turn_taking_cv(
        ow_sessions,
        base_backbone,
        epochs=epochs_turn,
        batch_size=12,
        seed=args.seed,
    )

    # 4. Train final joint Pass 5 `v8_open_grounded` checkpoint
    final_model, final_tr_info = train_final_grounded_model(
        base_backbone,
        tetra_records,
        ow_sessions,
        epochs=epochs_final,
        batch_size=8,
        seed=args.seed,
    )
    final_ckpt_path = out_dir / "wave_gpt_v8_open_poly_behavior_compact_3m.pt"
    torch.save(
        {
            "model_family": "v8_open_grounded_pass5",
            "track": "open",
            "license_tier": "apache2_safe_cc_by_4_0",
            "parent_checkpoint": ckpt_source,
            "config": final_model.backbone.cfg.to_dict(),
            "behavior_classes": list(BEHAVIOR_CLASSES),
            "beh_to_id": BEH_TO_ID,
            "turn_to_id": TURN_TO_ID,
            "state_dict": {k: v.cpu() for k, v in final_model.state_dict().items()},
        },
        str(final_ckpt_path),
    )

    # 5. Task C: Behavior-Conditioned 48 kHz Synthesis
    task_c_res = run_task_c_behavior_synthesis(
        final_model,
        tetra_records,
        out_dir=out_dir,
        n_gen_events=10 if args.smoke else 18,
        seed=args.seed,
    )

    receipt: Dict[str, Any] = {
        "schema": "wave_audit_v8_pass5_behavior_exchange_v1",
        "model_family": "v8_open_grounded",
        "license_compliance": "100% Apache-2.0-safe (DOLPHINFREE CC-BY-4.0 + OpenWhistle CC-BY-4.0)",
        "smoke_mode": bool(args.smoke),
        "device": DEVICE,
        "parent_checkpoint": {
            "path": ckpt_source,
            "stream_mode": base_backbone.cfg.stream_mode,
            "n_factors": base_backbone.n_factors,
            "n_params": base_backbone.count_parameters(),
            "preset": ckpt_meta.get("preset", "unknown"),
        },
        "data_summary": {
            "dolphinfree": tetra_meta,
            "openwhistle": ow_meta,
        },
        "task_a_dolphinfree_wild_behavior_cv": task_a_res,
        "task_b_openwhistle_turn_taking_cv": task_b_res,
        "final_grounded_checkpoint": {
            "path": str(final_ckpt_path),
            **final_tr_info,
        },
        "task_c_behavior_conditioned_synthesis": task_c_res,
        "total_runtime_s": round(time.time() - t_all, 2),
    }

    receipt_path = out_dir / "v8_pass5_behavior_exchange_receipt.json"
    with open(receipt_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(receipt, fh, indent=2, ensure_ascii=False)

    print(
        f"\n[PASS 5 DONE] Saved receipt={receipt_path} & ckpt={final_ckpt_path} "
        f"in {receipt['total_runtime_s']:.1f}s",
        flush=True,
    )
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
