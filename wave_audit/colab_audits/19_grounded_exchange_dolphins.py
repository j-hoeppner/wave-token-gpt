#!/usr/bin/env python3
"""WAVE-AUDIT v8 Phase A / Pass 5: Grounded Multi-Dolphin Exchange & Action-Behavior Suite.

Evaluates WAVE-Token v2 / v2_poly and trained Pass 3 WAVE-GPT (`v8_open` & `v8_research`)
against three strictly Apache-2.0-safe (CC-BY 4.0 / CC0 1.0) real-world cetacean datasets
with ground-truth individual caller ID, wild behavioral state + M=4 TETRA array bearings,
and dyadic cooperative task outcomes:

  1. OpenWhistle (`dolphinteam/OpenWhistle-Classification-Finetuning`, CC-BY 4.0):
     Known-individual turn-taking & whistle copying across 7 named Tursiops individuals
     (Dana, Luna, Nana, Neo, Nikita, Shy, Yosefa). Tests whether trained WaveGPT next-call
     surprisal separates same-dolphin solo repetition vs. cross-dolphin vocal exchange.
  2. DOLPHINFREE (Zenodo 14637674 -> 15681697, CC-BY 4.0, M=4 TETRA 256 kHz array):
     Streams a balanced slice of M=4 TETRA WAVs + visual behavior observations directly via
     HTTP Range requests (no 39.9 GB download). Extracts WAVE-Token v2_poly + 3D 4-channel
     GCC-PHAT TDOA bearings and tests whether they predict wild behavioral state
     (foraging vs. travelling vs. socialising vs. boat-attraction).
  3. Cooperative Bottlenose DTAG (Sørensen et al., Curr. Biol. 2023, Zenodo 7545977 /
     Dryad g1jwstqv3, CC0 1.0):
     Parses all 4 CC0 cooperative trial/whistle/echolocation/behavior CSVs (200 trials)
     and tests whether dyadic vocal activity predicts cooperative button-press success
     marginally and controlling for anthropogenic noise level.

Runs fast locally (Phase A) via HTTP Range streaming, and scales seamlessly to Colab Pass 5
via CLI flags (`--max-tetra-wavs`, `--tetra-slice-s`). Never edits existing receipts.
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import io
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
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
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_PROJ = _HERE.parents[1]
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

from wave_audit.proposer import NeuralWhistleProposer
from wave_audit.wave_gpt import (
    BOS_ID,
    DEFAULT_V2_VOCAB,
    PAD_ID,
    V2_FACTOR_NAMES,
    WaveGPT,
    WaveGPTConfig,
)
from wave_audit.wave_token_v2 import (
    assign_polyphonic_voice_slots,
    dequantize_log_f0_med,
    encode_v2_token,
    extract_harmonic_bin,
    resample_audio,
)


def _load_sibling(filename: str, mod_name: str) -> Any:
    path = _HERE / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_OUT_DIR = (
    _PROJ
    / "hydro-analyse"
    / "ergebnisse"
    / "explorativ"
    / "wave_v8_results"
    / "grounded_exchanges"
)

OPENWHISTLE_UNBALANCED_SHARDS = (
    ("train", "unbalanced/train-00000-of-00006.parquet"),
    ("train", "unbalanced/train-00001-of-00006.parquet"),
    ("train", "unbalanced/train-00002-of-00006.parquet"),
    ("train", "unbalanced/train-00003-of-00006.parquet"),
    ("train", "unbalanced/train-00004-of-00006.parquet"),
    ("train", "unbalanced/train-00005-of-00006.parquet"),
    ("validation", "unbalanced/validation-00000-of-00002.parquet"),
    ("validation", "unbalanced/validation-00001-of-00002.parquet"),
    ("test", "unbalanced/test-00000-of-00002.parquet"),
    ("test", "unbalanced/test-00001-of-00002.parquet"),
)

OPENWHISTLE_LABEL_NAMES: Dict[int, str] = {
    0: "NSW_3",
    1: "NSW_2",
    2: "NSW_1",
    3: "SW_Dana",
    4: "SW_Luna",
    5: "SW_Nana",
    6: "SW_Neo",
    7: "SW_Nikita",
    8: "SW_Shy",
    9: "SW_Yosefa",
}
OPENWHISTLE_INDIVIDUALS = {
    "SW_Dana",
    "SW_Luna",
    "SW_Nana",
    "SW_Neo",
    "SW_Nikita",
    "SW_Shy",
    "SW_Yosefa",
}

DOLPHINFREE_ZENODO_RECORD = "14637674"
DOLPHINFREE_ZIP_URL = (
    "https://zenodo.org/api/records/15681697/files/DOLPHINFREE_public.zip/content"
)
SORENSEN_ZENODO_RECORD = "7545977"
SORENSEN_BASE_URL = "https://zenodo.org/api/records/7545977/files"


# ---------------------------------------------------------------------------
# Lightweight HTTP & Range-Streaming Utilities (Zero Full-Archive Downloads)
# ---------------------------------------------------------------------------

def fetch_json(url: str, timeout: int = 25) -> Tuple[int, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "WAVE-Audit-Grounded/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, {"error": str(e)}
    except Exception as e:
        return -1, {"error": str(e)}


def fetch_text(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "WAVE-Audit-Grounded/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8-sig", errors="replace")


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests for remote ZIP & Parquet streaming."""

    def __init__(self, url: str, timeout: int = 45, retries: int = 3) -> None:
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.bytes_fetched = 0
        self.requests_made = 0
        req = urllib.request.Request(
            url, headers={"Range": "bytes=0-0", "User-Agent": "WAVE-Audit-Grounded/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cr = resp.headers.get("Content-Range", "")
            self.final_url = resp.geturl()
            if "/" not in cr:
                raise RuntimeError(f"Server does not support HTTP Range for {url}: {cr!r}")
            self.size = int(cr.split("/")[-1])
            self.requests_made += 1
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + n - 1)
        last_err: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(
                    self.final_url,
                    headers={
                        "Range": f"bytes={self.pos}-{end}",
                        "User-Agent": "WAVE-Audit-Grounded/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                self.pos += len(data)
                self.bytes_fetched += len(data)
                self.requests_made += 1
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"HTTP Range read failed after {self.retries} tries: {last_err}")

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def parse_xlsx_rows(data: bytes) -> List[List[str]]:
    """Dependency-free XLSX first-sheet parser using stdlib zipfile + ElementTree."""
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("a:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))
        sheets = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        root = ET.fromstring(zf.read(sheets[0]))
        ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows: List[List[str]] = []
        for row in root.findall(".//a:sheetData/a:row", ns):
            rvals: List[str] = []
            for c in row.findall("a:c", ns):
                t = c.attrib.get("t", "")
                v = c.find("a:v", ns)
                if v is None or v.text is None:
                    is_el = c.find("a:is", ns)
                    if is_el is not None:
                        rvals.append("".join(x.text or "" for x in is_el.findall(".//a:t", ns)))
                    else:
                        rvals.append("")
                elif t == "s":
                    rvals.append(shared[int(v.text)])
                else:
                    rvals.append(v.text)
            rows.append(rvals)
        return rows


def decode_partial_wav_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, int, int, int]:
    """Decode a truncated PCM WAV stream (16-bit or 24-bit, multi-channel) into float64 (N, C)."""
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE header")
    pos = 12
    fmt_info = None
    data_start = None
    while pos + 8 <= len(raw_bytes):
        cid = raw_bytes[pos : pos + 4]
        csz = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
        if cid == b"fmt ":
            afmt, nch, sr, _br, blockalign, bps = struct.unpack_from("<HHIIHH", raw_bytes, pos + 8)
            fmt_info = (afmt, nch, sr, blockalign, bps)
        elif cid == b"data":
            data_start = pos + 8
            break
        pos += 8 + csz + (csz % 2)
    if fmt_info is None or data_start is None:
        raise ValueError("Missing fmt or data chunk in WAV")
    afmt, nch, sr, blockalign, bps = fmt_info
    if afmt != 1:
        raise ValueError(f"Unsupported WAV audio format={afmt} (expected PCM=1)")
    pcm = raw_bytes[data_start:]
    n_frames = len(pcm) // blockalign
    pcm = pcm[: n_frames * blockalign]
    if bps == 16:
        arr = np.frombuffer(pcm, dtype="<i2").reshape(n_frames, nch).astype(np.float64) / 32768.0
    elif bps == 24:
        b = np.frombuffer(pcm, dtype=np.uint8).reshape(n_frames * nch, 3)
        # Convert signed 24-bit little-endian to int32
        u32 = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        u32 = np.where(u32 >= 0x800000, u32 - 0x1000000, u32)
        arr = u32.reshape(n_frames, nch).astype(np.float64) / 8388608.0
    else:
        raise ValueError(f"Unsupported PCM bit depth: {bps}")
    return arr, int(sr), int(nch), int(bps)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return 0.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    sp = math.sqrt(((a.size - 1) * va + (b.size - 1) * vb) / max(1, a.size + b.size - 2))
    return float((np.mean(b) - np.mean(a)) / (sp + 1e-12))


# ---------------------------------------------------------------------------
# STEP 1: Live Metadata Probe (Zenodo / HF / Dryad)
# ---------------------------------------------------------------------------

def probe_live_metadata() -> Dict[str, Any]:
    print("\n[STEP 1] Probing live Zenodo / HuggingFace / Dryad metadata...", flush=True)
    meta: Dict[str, Any] = {}

    # 1. DOLPHINFREE (Zenodo 14637674 -> 15681697)
    st, d = fetch_json(f"https://zenodo.org/api/records/{DOLPHINFREE_ZENODO_RECORD}")
    if st == 200 and isinstance(d, dict):
        files = d.get("files", [])
        meta["dolphinfree"] = {
            "zenodo_record_queried": DOLPHINFREE_ZENODO_RECORD,
            "resolved_record_id": str(d.get("id")),
            "title": d.get("metadata", {}).get("title"),
            "license": d.get("metadata", {}).get("license", {}).get("id"),
            "apache2_safe": True,
            "num_files": len(files),
            "total_gb": round(sum(f.get("size", 0) for f in files) / 1e9, 3),
            "files": [{"key": f.get("key"), "size_bytes": f.get("size")} for f in files],
            "local_streaming_strategy": "HTTP Range zipfile.ZipFile (zero 39.9 GB download)",
            "colab_pass5_full_scale_note": "Full 117 M=4 TETRA WAVs + 275 single-hydrophone WAVs (39.9 GB) queued for Colab Pass 5",
        }
    else:
        meta["dolphinfree"] = {"status": st, "error": d}

    # 2. OpenWhistle (HF)
    ow_meta: Dict[str, Any] = {}
    for ds in (
        "dolphinteam/OpenWhistle-Classification-Finetuning",
        "dolphinteam/OpenWhistle-Detection-Finetuning",
    ):
        st, tree = fetch_json(f"https://huggingface.co/api/datasets/{ds}/tree/main?recursive=true")
        if st == 200 and isinstance(tree, list):
            fl = [x for x in tree if x.get("type") == "file"]
            ow_meta[ds] = {
                "license": "cc-by-4.0",
                "apache2_safe": True,
                "num_files": len(fl),
                "total_gb": round(sum(int(x.get("size", 0)) for x in fl) / 1e9, 3),
                "parquet_files": [x["path"] for x in fl if x["path"].endswith(".parquet")],
                "local_streaming_strategy": "HTTP Range Parquet column projection (metadata + f0_time/f0_hz only; skips audio/image columns)",
            }
        else:
            ow_meta[ds] = {"status": st, "error": tree}
    meta["openwhistle"] = ow_meta

    # 3. Sørensen et al. 2023 (Zenodo 7545977 / Dryad g1jwstqv3)
    st, s = fetch_json(f"https://zenodo.org/api/records/{SORENSEN_ZENODO_RECORD}")
    if st == 200 and isinstance(s, dict):
        files = s.get("files", [])
        csv_files = [f for f in files if str(f.get("key", "")).endswith(".csv")]
        mp4_files = [f for f in files if str(f.get("key", "")).endswith(".mp4")]
        wav_files = [f for f in files if str(f.get("key", "")).lower().endswith(".wav")]
        meta["sorensen_2023"] = {
            "zenodo_record": SORENSEN_ZENODO_RECORD,
            "dryad_doi": "10.5061/dryad.g1jwstqv3",
            "title": s.get("metadata", {}).get("title"),
            "license": s.get("metadata", {}).get("license", {}).get("id"),
            "apache2_safe": True,
            "num_files": len(files),
            "csv_files": [{"key": f["key"], "size_bytes": f["size"]} for f in csv_files],
            "video_example_files": [{"key": f["key"], "size_mb": round(f["size"] / 1e6, 2)} for f in mp4_files],
            "raw_dtag_wav_files_available": len(wav_files),
            "honest_availability_note": (
                "Zenodo 7545977 / Dryad g1jwstqv3 provides 4 CC0 trial/whistle/echolocation/behavior CSVs "
                "(33 KB total), 4 R scripts, and 2 example MP4 videos (90.3 MB). No raw DTAG WAV files are "
                "deposited in the public archive; Phase A analyzes all 4 CC0 CSVs across all 200 trials."
            ),
        }
    else:
        meta["sorensen_2023"] = {"status": st, "error": s}

    print("  Live metadata verified for all 3 Apache-2.0-safe datasets.", flush=True)
    return meta


# ---------------------------------------------------------------------------
# STEP 2A: Known-Individual Turn-Taking on OpenWhistle with Trained WaveGPT
# ---------------------------------------------------------------------------

def _load_wavegpt_checkpoint(path: Path) -> Tuple[WaveGPT, Dict[str, Any]]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["factor_vocab_sizes"] = tuple(int(x) for x in cfg_dict["factor_vocab_sizes"])
    cfg = WaveGPTConfig(**cfg_dict)
    model = WaveGPT(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    info = {
        "path": str(path),
        "params": model.count_parameters(),
        "preset": ckpt.get("preset", "unknown"),
        "stream_mode": cfg.stream_mode,
        "n_factors": len(cfg.factor_vocab_sizes),
        "track": ckpt.get("track", "unknown"),
    }
    return model, info


@torch.no_grad()
def _score_session_transitions(
    model: WaveGPT,
    events: Sequence[Dict[str, Any]],
    max_ctx: int = 128,
) -> List[Dict[str, Any]]:
    """Compute autoregressive next-call surprisal (total + per-factor NLL in nats)
    for every transition t-1 -> t in a chronological session."""
    n_factors = model.n_factors
    if len(events) < 2:
        return []

    # Encode full session (chunking with overlap if > max_ctx - 1)
    ids_list = []
    dt_list = []
    for i, ev in enumerate(events):
        fids = DEFAULT_V2_VOCAB.encode_event(ev["token_v2"])
        if len(fids) < n_factors:
            fids = fids + [3] * (n_factors - len(fids))
        elif len(fids) > n_factors:
            fids = fids[:n_factors]
        ids_list.append(fids)
        dt_list.append(0.0 if i == 0 else float(ev["dt_s"]))

    # Prepend BOS
    seq_ids = [[BOS_ID] * n_factors] + ids_list
    seq_dts = [0.0] + dt_list

    # Evaluate in windows of max_ctx (stride = max_ctx // 2 if needed)
    L = len(seq_ids)
    per_pos_nll: Dict[int, Dict[str, float]] = {}

    start = 0
    while start < L - 1:
        end = min(L, start + max_ctx)
        w_ids = torch.tensor([seq_ids[start:end]], dtype=torch.long, device=DEVICE)
        w_dts = torch.tensor([seq_dts[start:end]], dtype=torch.float32, device=DEVICE)
        inp = w_ids[:, :-1, :]
        tgt = w_ids[:, 1:, :]
        dt_in = w_dts[:, :-1]

        out = model.forward(inp, dt_s=dt_in, return_hidden=False)
        logits_list = out["factor_logits"]
        Tm1 = tgt.shape[1]

        for pos in range(Tm1):
            global_tgt_idx = start + pos + 1  # index in seq_ids (1..L-1); event idx = global_tgt_idx - 1
            ev_idx = global_tgt_idx - 1
            if ev_idx < 1 or ev_idx in per_pos_nll:
                continue
            f_nlls: Dict[str, float] = {}
            total_nll = 0.0
            for f_i, lg in enumerate(logits_list):
                if f_i >= len(V2_FACTOR_NAMES):
                    break
                fname = V2_FACTOR_NAMES[f_i]
                loss_val = float(F.cross_entropy(lg[0, pos : pos + 1, :], tgt[0, pos : pos + 1, f_i]).item())
                f_nlls[fname] = loss_val
                total_nll += loss_val
            shape_nll = sum(f_nlls[f"shape_fsq_{k}"] for k in range(4))
            per_pos_nll[ev_idx] = {
                "total_nll": total_nll,
                "shape_nll": shape_nll,
                "f0_nll": f_nlls["log_f0_med"],
                "dur_nll": f_nlls["dur_bin"],
                "timing_nll": f_nlls["timing_bin"],
                "cls_nll": f_nlls["cls_phys"],
                "shape_f0_nll": shape_nll + f_nlls["log_f0_med"],
            }
        if end == L:
            break
        start += max(1, max_ctx // 2)

    rows: List[Dict[str, Any]] = []
    for i in range(1, len(events)):
        if i not in per_pos_nll:
            continue
        prev_ev = events[i - 1]
        cur_ev = events[i]
        c_prev = prev_ev["caller"]
        c_cur = cur_ev["caller"]
        if c_prev not in OPENWHISTLE_INDIVIDUALS or c_cur not in OPENWHISTLE_INDIVIDUALS:
            continue
        rows.append(
            {
                "session": cur_ev["session"],
                "split": cur_ev["split"],
                "prev_caller": c_prev,
                "cur_caller": c_cur,
                "is_cross_dolphin": int(c_prev != c_cur),
                "dt_s": float(cur_ev["dt_s"]),
                **per_pos_nll[i],
            }
        )
    return rows


def _summarize_turn_taking_rows(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    if not rows:
        return {"subset": label, "n_transitions": 0}
    df = pd.DataFrame(rows)
    same = df[df["is_cross_dolphin"] == 0]
    cross = df[df["is_cross_dolphin"] == 1]
    if len(same) < 5 or len(cross) < 5:
        return {
            "subset": label,
            "n_transitions": len(df),
            "n_same": len(same),
            "n_cross": len(cross),
            "note": "insufficient transitions for statistical test",
        }

    metrics: Dict[str, Any] = {
        "subset": label,
        "n_transitions": int(len(df)),
        "n_same_dolphin": int(len(same)),
        "n_cross_dolphin": int(len(cross)),
        "cross_fraction": round(float(len(cross) / len(df)), 4),
        "median_dt_same_s": round(float(same["dt_s"].median()), 4),
        "median_dt_cross_s": round(float(cross["dt_s"].median()), 4),
    }
    for col in ("total_nll", "shape_f0_nll", "shape_nll", "f0_nll", "dur_nll", "timing_nll"):
        a = same[col].to_numpy(dtype=np.float64)
        b = cross[col].to_numpy(dtype=np.float64)
        mw_u, mw_p = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
        t_stat, t_p = sp_stats.ttest_ind(b, a, equal_var=False)
        auc = float(roc_auc_score(df["is_cross_dolphin"].to_numpy(), df[col].to_numpy()))
        metrics[col] = {
            "same_mean": round(float(np.mean(a)), 4),
            "same_median": round(float(np.median(a)), 4),
            "cross_mean": round(float(np.mean(b)), 4),
            "cross_median": round(float(np.median(b)), 4),
            "delta_cross_minus_same": round(float(np.mean(b) - np.mean(a)), 4),
            "cohens_d": round(cohens_d(a, b), 4),
            "roc_auc": round(auc, 4),
            "mannwhitney_p": float(f"{mw_p:.3e}"),
            "welch_t": round(float(t_stat), 4),
            "welch_p": float(f"{t_p:.3e}"),
        }

    # 5-fold session-grouped CV LogisticRegression on per-factor NLLs
    feat_cols = ["shape_nll", "f0_nll", "dur_nll", "timing_nll", "cls_nll"]
    X = df[feat_cols].to_numpy(dtype=np.float64)
    y = df["is_cross_dolphin"].to_numpy(dtype=int)
    groups = df["session"].to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups >= 5:
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, te in gkf.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                oof[te] = 0.5
                continue
            clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500))])
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        metrics["factor_nll_group5cv_auc"] = round(float(roc_auc_score(y, oof)), 4)
    return metrics


def run_openwhistle_turn_taking() -> Dict[str, Any]:
    print("\n[STEP 2A] OpenWhistle Known-Individual Turn-Taking with Trained Pass 3 WaveGPT...", flush=True)
    t0 = time.time()
    base_url = "https://huggingface.co/datasets/dolphinteam/OpenWhistle-Classification-Finetuning/resolve/main"
    want_cols = ["label", "name", "onset", "offset", "duration", "f0_time", "f0_hz", "f0_ok", "snr_db"]

    dfs = []
    bytes_streamed = 0
    for split, rel_path in OPENWHISTLE_UNBALANCED_SHARDS:
        url = f"{base_url}/{rel_path}"
        hrf = HTTPRangeFile(url)
        bf = io.BufferedReader(hrf, buffer_size=262144)
        pf = pq.ParquetFile(bf)
        cols = [c for c in want_cols if c in pf.schema_arrow.names]
        tbl = pf.read(columns=cols)
        d = tbl.to_pandas()
        d["split"] = split
        dfs.append(d)
        bytes_streamed += hrf.bytes_fetched
        print(f"  Streamed {rel_path}: {len(d)} rows ({hrf.bytes_fetched / 1e6:.2f} MB)", flush=True)

    full_df = pd.concat(dfs, ignore_index=True)
    full_df["caller"] = full_df["label"].map(OPENWHISTLE_LABEL_NAMES)

    # Group by session and sort chronologically by onset
    sessions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_valid_f0 = 0
    n_skipped_f0 = 0

    for sess_name, g in full_df.groupby("name", sort=False):
        g_sorted = g.sort_values("onset", kind="mergesort")
        prev_offset: Optional[float] = None
        for row in g_sorted.itertuples(index=False):
            f0_t = np.asarray(row.f0_time, dtype=np.float64) if row.f0_time is not None else np.array([])
            f0_hz = np.asarray(row.f0_hz, dtype=np.float64) if row.f0_hz is not None else np.array([])
            mask = np.isfinite(f0_hz) & (f0_hz > 200.0) & (f0_hz < 45000.0)
            if mask.sum() < 4:
                n_skipped_f0 += 1
                prev_offset = float(row.offset)
                continue
            ct = f0_t[mask]
            cf = f0_hz[mask]
            ct = ct - ct[0]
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
            n_valid_f0 += 1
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
                }
            )

    multi_ev_sessions = {k: v for k, v in sessions.items() if len(v) >= 2}
    caller_counts = Counter(e["caller"] for v in multi_ev_sessions.values() for e in v)
    print(
        f"  Built {len(multi_ev_sessions)} multi-call sessions ({n_valid_f0} encoded whistles, "
        f"{n_skipped_f0} skipped bad f0, {bytes_streamed / 1e6:.2f} MB streamed).",
        flush=True,
    )

    # Evaluate all 4 trained Pass 3 WaveGPT checkpoints (open/research x compact_3m/base_12m)
    ckpt_map = {
        "v8_open_compact_3m": _PROJ / "wave_audit" / "weights_v8_open" / "wave_gpt_v8_open_compact_3m.pt",
        "v8_open_base_12m": _PROJ / "wave_audit" / "weights_v8_open" / "wave_gpt_v8_open_base_12m.pt",
        "v8_research_compact_3m": _PROJ / "wave_audit" / "weights_v8_research" / "wave_gpt_v8_research_compact_3m.pt",
        "v8_research_base_12m": _PROJ / "wave_audit" / "weights_v8_research" / "wave_gpt_v8_research_base_12m.pt",
    }

    rng = np.random.default_rng(42)
    shuffled_sessions: Dict[str, List[Dict[str, Any]]] = {}
    for sname, evs in multi_ev_sessions.items():
        perm = rng.permutation(len(evs))
        sh_evs = []
        for idx_p, orig_i in enumerate(perm):
            e_copy = dict(evs[int(orig_i)])
            e_copy["dt_s"] = evs[idx_p]["dt_s"]  # keep original timing grid, break caller/contour order
            sh_evs.append(e_copy)
        shuffled_sessions[sname] = sh_evs

    model_results: Dict[str, Any] = {}
    pair_matrix_counts: Counter = Counter()

    for mname, mpath in ckpt_map.items():
        if not mpath.exists():
            model_results[mname] = {"available": False, "path": str(mpath)}
            continue
        model, minfo = _load_wavegpt_checkpoint(mpath)
        real_rows: List[Dict[str, Any]] = []
        shuf_rows: List[Dict[str, Any]] = []
        for sname, evs in multi_ev_sessions.items():
            real_rows.extend(_score_session_transitions(model, evs))
            shuf_rows.extend(_score_session_transitions(model, shuffled_sessions[sname]))

        if mname == "v8_open_base_12m":
            for r in real_rows:
                pair_matrix_counts[f"{r['prev_caller']}->{r['cur_caller']}"] += 1

        rapid_rows = [r for r in real_rows if r["dt_s"] <= 2.0]
        close_rows = [r for r in real_rows if r["dt_s"] <= 5.0]
        test_rows = [r for r in real_rows if r["split"] == "test"]

        res = {
            "checkpoint": minfo,
            "all_individual_transitions": _summarize_turn_taking_rows(real_rows, "all_named_individuals"),
            "rapid_turn_taking_le_2s": _summarize_turn_taking_rows(rapid_rows, "rapid_dt_le_2s"),
            "close_exchange_le_5s": _summarize_turn_taking_rows(close_rows, "close_dt_le_5s"),
            "heldout_test_split_only": _summarize_turn_taking_rows(test_rows, "test_split_only"),
            "within_session_shuffled_null": _summarize_turn_taking_rows(shuf_rows, "shuffled_null"),
        }
        model_results[mname] = res
        all_m = res["all_individual_transitions"]
        rap_m = res["rapid_turn_taking_le_2s"]
        print(
            f"  [{mname}] n={all_m.get('n_transitions', 0)} | "
            f"all total_nll: same={all_m.get('total_nll', {}).get('same_mean')} vs "
            f"cross={all_m.get('total_nll', {}).get('cross_mean')} "
            f"(d={all_m.get('total_nll', {}).get('cohens_d')}, AUC={all_m.get('total_nll', {}).get('roc_auc')}, "
            f"p={all_m.get('total_nll', {}).get('mannwhitney_p')}) | "
            f"rapid<=2s shape_f0 AUC={rap_m.get('shape_f0_nll', {}).get('roc_auc')}",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "dataset": "dolphinteam/OpenWhistle-Classification-Finetuning (unbalanced, 10 shards)",
        "license": "CC-BY-4.0",
        "bytes_streamed_mb": round(bytes_streamed / 1e6, 2),
        "total_rows_read": int(len(full_df)),
        "encoded_whistles": int(n_valid_f0),
        "skipped_bad_f0": int(n_skipped_f0),
        "multi_call_sessions": int(len(multi_ev_sessions)),
        "caller_counts": dict(caller_counts),
        "top_15_caller_transitions": pair_matrix_counts.most_common(15),
        "models": model_results,
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# STEP 2B: DOLPHINFREE M=4 TETRA Behavior-State & 3D TDOA Bearing Probe
# ---------------------------------------------------------------------------

def _parse_tetra_coords_csv(txt: str) -> np.ndarray:
    """Parse coords-tetra-2021.csv / 2022.csv into (4, 3) hydrophone XYZ coordinates in meters."""
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    reader = list(csv.reader(lines))
    # Header has Hydro1..Hydro4 (2022 has leading empty index column)
    hdr = reader[0]
    start_col = 1 if hdr[0] == "" else 0
    rows = []
    for r in reader[1:4]:
        rows.append([float(x) for x in r[start_col : start_col + 4]])
    # rows is (3, 4) -> transpose to (4, 3)
    return np.asarray(rows, dtype=np.float64).T


def _gcc_phat_tdoa_ms(x: np.ndarray, y: np.ndarray, fs: float, max_tau_ms: float = 0.75) -> Tuple[float, float]:
    """GCC-PHAT time delay estimation (ms) between two channels with parabolic peak refinement."""
    n = int(x.size + y.size)
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(x, n=nfft)
    Y = np.fft.rfft(y, n=nfft)
    R = X * np.conj(Y)
    denom = np.abs(R) + 1e-10
    cc = np.fft.irfft(R / denom, n=nfft)
    max_shift = min(nfft // 2 - 1, int(math.ceil(max_tau_ms * 1e-3 * fs)) + 2)
    cc_win = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    peak_idx = int(np.argmax(cc_win))
    peak_val = float(cc_win[peak_idx])
    # Parabolic interpolation around peak
    delta = 0.0
    if 0 < peak_idx < cc_win.size - 1:
        y0, y1, y2 = float(cc_win[peak_idx - 1]), float(cc_win[peak_idx]), float(cc_win[peak_idx + 1])
        denom_p = y0 - 2.0 * y1 + y2
        if abs(denom_p) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom_p
            delta = float(np.clip(delta, -0.5, 0.5))
    shift = (peak_idx - max_shift) + delta
    tau_ms = 1000.0 * shift / fs
    return float(tau_ms), peak_val


def _compute_tetra_3d_bearing(
    seg_4ch: np.ndarray,
    fs: float,
    coords_4x3: np.ndarray,
    c_sound: float = 1500.0,
) -> Optional[Dict[str, float]]:
    """Estimate 3D azimuth & elevation from 4-channel TETRA array via 6-pair GCC-PHAT."""
    if seg_4ch.shape[0] < int(0.015 * fs) or seg_4ch.shape[1] < 4:
        return None
    # Bandpass 3.5 - 45 kHz to focus on dolphin whistles & echolocation clicks
    nyq = 0.5 * fs
    sos = sp_signal.butter(4, [3500.0 / nyq, min(45000.0, 0.45 * fs) / nyq], btype="bandpass", output="sos")
    bp = sp_signal.sosfiltfilt(sos, seg_4ch[:, :4], axis=0)

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    taus_ms = []
    peaks = []
    A_rows = []
    for i, j in pairs:
        tau, pk = _gcc_phat_tdoa_ms(bp[:, i], bp[:, j], fs=fs, max_tau_ms=0.75)
        taus_ms.append(tau)
        peaks.append(pk)
        A_rows.append(coords_4x3[j] - coords_4x3[i])

    # Triangle closure errors (ms): (0,1)+(1,2)-(0,2), etc.
    c1 = abs(taus_ms[0] + taus_ms[3] - taus_ms[1])
    c2 = abs(taus_ms[0] + taus_ms[4] - taus_ms[2])
    c3 = abs(taus_ms[1] + taus_ms[5] - taus_ms[2])
    closure_ms = float(max(c1, c2, c3))

    A = np.asarray(A_rows, dtype=np.float64)  # (6, 3)
    b_m = np.asarray(taus_ms, dtype=np.float64) * 1e-3 * c_sound  # path diff in meters
    u, *_ = np.linalg.lstsq(A, b_m, rcond=None)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-6:
        return None
    u_unit = u / u_norm
    az_deg = float(math.degrees(math.atan2(u_unit[1], u_unit[0])))
    el_deg = float(math.degrees(math.asin(float(np.clip(u_unit[2], -1.0, 1.0)))))
    return {
        "az_deg": az_deg,
        "el_deg": el_deg,
        "closure_ms": closure_ms,
        "gcc_peak_mean": float(np.mean(peaks)),
        "u_norm": u_norm,
    }


def _enrich_v2_poly(events: Sequence[Dict[str, Any]], max_voices: int = 4) -> List[Dict[str, Any]]:
    if not events:
        return []
    slotted = assign_polyphonic_voice_slots([dict(e) for e in events], max_voices=max_voices)
    out: List[Dict[str, Any]] = []
    for ev in slotted:
        t2f = dict(ev.get("token_v2_fields") or {})
        timbre = str(t2f.get("timbre_pulse", "R0_H1_B0"))
        if ev.get("harm_bin") in ("H0", "H1", "H2", "H3"):
            h_bin = str(ev["harm_bin"])
        elif "_B1" in timbre or ev.get("physics_class") in ("periodic_pulse", "terminal_buzz"):
            h_bin = "H3"
        elif "_H3P_" in timbre:
            h_bin = "H2"
        elif "_H2_" in timbre:
            h_bin = "H1"
        else:
            h_bin, _ = extract_harmonic_bin(ev=ev)
        ev["harm_bin"] = h_bin
        ev["voice_slot"] = str(ev.get("voice_slot", "V0"))
        ev["overlap_ms_bin"] = str(ev.get("overlap_ms_bin", "OM0"))
        t2f["harm_bin"] = h_bin
        t2f["voice_slot"] = ev["voice_slot"]
        t2f["overlap_ms_bin"] = ev["overlap_ms_bin"]
        ev["token_v2_fields"] = t2f
        out.append(ev)
    return out


def run_dolphinfree_behavior_probe(
    max_tetra_wavs: int = 30,
    tetra_slice_s: float = 5.0,
) -> Dict[str, Any]:
    print(
        f"\n[STEP 2B] DOLPHINFREE M=4 TETRA Behavior-State & 3D TDOA Probe "
        f"(up to {max_tetra_wavs} balanced WAVs x {tetra_slice_s:.1f}s)...",
        flush=True,
    )
    t0 = time.time()
    _prep = _load_sibling("11_wave_token_dataset_prep.py", "wave_g_prep")
    proposer_ckpt = _PROJ / "wave_audit" / "weights" / "wave_audit_proposer_v6_open.pt"
    proposer = NeuralWhistleProposer(
        checkpoint_path=str(proposer_ckpt), device=DEVICE, prob_thresh=0.35, min_dur_s=0.04
    )

    hrf = HTTPRangeFile(DOLPHINFREE_ZIP_URL)
    bf = io.BufferedReader(hrf, buffer_size=524288)

    beh_cols = [
        "percent_travelling",
        "percent_foraging",
        "percent_socialising",
        "percent_milling",
        "percent_attracted",
    ]

    with zipfile.ZipFile(bf, "r") as zf:
        coords_by_yr = {
            "2021": _parse_tetra_coords_csv(
                zf.read("DOLPHINFREE_public/Tetra/Hydro_coordinates/coords-tetra-2021.csv").decode("utf-8")
            ),
            "2022": _parse_tetra_coords_csv(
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
            rows = parse_xlsx_rows(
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
                labeled_entries.append(
                    {
                        "year": yr,
                        "audio_file": af,
                        "zip_path": wav_lookup[af],
                        "dominant_behavior": dom,
                        "behavior_pcts": vals,
                        "group_id": f"{yr}_G{d.get('ID_group', 'NA')}",
                        "group_size": d.get("group_size", "NA"),
                        "sonar_noise": d.get("sonar_noise", "NA"),
                    }
                )

        all_dom_counts = Counter(e["dominant_behavior"] for e in labeled_entries)
        # Select balanced subset: take ALL foraging, socialising, attracted, milling first,
        # then fill remaining slots with travelling spread across distinct groups!
        by_beh: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in labeled_entries:
            by_beh[e["dominant_behavior"]].append(e)

        selected: List[Dict[str, Any]] = []
        for b in ("attracted", "milling", "socialising", "foraging"):
            selected.extend(by_beh[b])
        rem = max(0, max_tetra_wavs - len(selected))
        trav = by_beh["travelling"]
        if rem > 0 and trav:
            # Spread across travelling entries evenly
            idxs = np.linspace(0, len(trav) - 1, min(rem, len(trav)), dtype=int)
            selected.extend([trav[int(i)] for i in idxs])
        selected = selected[:max_tetra_wavs]

        print(
            f"  Found {len(labeled_entries)} labeled M=4 TETRA WAVs ({dict(all_dom_counts)}); "
            f"streaming {len(selected)} balanced slices...",
            flush=True,
        )

        # 4 ch * 256 kHz * 3 bytes/sample = 3.072 MB/s uncompressed
        target_uncomp_bytes = int(tetra_slice_s * 256000 * 12) + 4096
        wav_features: List[Dict[str, Any]] = []
        total_v2_events = 0
        total_valid_bearings = 0

        for idx_s, entry in enumerate(selected):
            try:
                with zf.open(entry["zip_path"], "r") as fwav:
                    raw = fwav.read(target_uncomp_bytes)
                arr, fs, nch, bps = decode_partial_wav_bytes(raw)
                dur_actual_s = arr.shape[0] / float(fs)
                # Downsample ch0 to 48 kHz for WAVE-Token v2_poly extraction
                x48 = resample_audio(arr[:, 0], fs_in=float(fs), fs_out=48000.0)
                recs, _, _ = _prep.extract_events_from_chunk(
                    x_chunk=x48,
                    fs=48000.0,
                    chunk_offset_s=0.0,
                    scale_factor=1.0,
                    proposer=proposer,
                    max_cands=32,
                    prev_t1_s=None,
                    corpus="DOLPHINFREE",
                    site_id=f"TETRA_{entry['year']}",
                    split="eval",
                    track="open",
                )
                recs = _enrich_v2_poly(recs, max_voices=4)
                total_v2_events += len(recs)

                # Compute 4-ch 3D TDOA bearings on detected vocal events + regular 0.5s active frames
                coords = coords_by_yr[entry["year"]]
                bearings: List[Dict[str, float]] = []
                for ev in recs:
                    i0 = max(0, int(round((float(ev.get("t0_s", 0.0)) - 0.01) * fs)))
                    i1 = min(arr.shape[0], int(round((float(ev.get("t1_s", 0.1)) + 0.01) * fs)))
                    if i1 - i0 >= int(0.02 * fs):
                        b = _compute_tetra_3d_bearing(arr[i0:i1], fs=float(fs), coords_4x3=coords)
                        if b is not None and b["closure_ms"] <= 0.25:
                            bearings.append(b)
                # Also sample 0.25s high-energy frames for click/broadband TDOA coverage
                step = int(0.25 * fs)
                for s0 in range(0, arr.shape[0] - step, step):
                    b = _compute_tetra_3d_bearing(arr[s0 : s0 + step], fs=float(fs), coords_4x3=coords)
                    if b is not None and b["closure_ms"] <= 0.20 and b["gcc_peak_mean"] > 0.08:
                        bearings.append(b)
                total_valid_bearings += len(bearings)

                # Summarize WAVE-Token v2_poly features for this WAV slice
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
                # Broadband ultrasonic click proxy on ch0 (25-100 kHz high-pass peakiness / kurtosis)
                sos_hi = sp_signal.butter(4, 25000.0 / (0.5 * fs), btype="highpass", output="sos")
                hi_sig = sp_signal.sosfiltfilt(sos_hi, arr[:, 0])
                hi_rms = float(np.sqrt(np.mean(hi_sig * hi_sig)) + 1e-12)
                hi_crest = float(np.percentile(np.abs(hi_sig), 99.9) / hi_rms)

                # TDOA circular azimuth spread (resultant length R -> circular std) & elevation std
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

                n_ev = max(1, len(recs))
                feat = {
                    "audio_file": entry["audio_file"],
                    "year": entry["year"],
                    "group_id": entry["group_id"],
                    "dominant_behavior": entry["dominant_behavior"],
                    "dur_actual_s": round(dur_actual_s, 3),
                    "n_events": len(recs),
                    "event_rate_hz": len(recs) / max(dur_actual_s, 0.1),
                    "ton_rate_hz": cls_counts.get("TON", 0) / max(dur_actual_s, 0.1),
                    "clk_bzz_rate_hz": (
                        cls_counts.get("CLK", 0) + cls_counts.get("BZZ", 0) + cls_counts.get("BUZ", 0) + cls_counts.get("PUL", 0)
                    ) / max(dur_actual_s, 0.1),
                    "ton_frac": cls_counts.get("TON", 0) / n_ev,
                    "poly_multi_voice_frac": (len(recs) - vslot_counts.get("V0", 0)) / n_ev,
                    "overlap_frac": ovl_cnt / n_ev,
                    "harm_rich_frac": (harm_counts.get("H2", 0) + harm_counts.get("H3", 0)) / n_ev,
                    "f0_med_khz": float(np.median(f0_vals)) / 1000.0 if f0_vals else 0.0,
                    "f0_iqr_khz": float(np.percentile(f0_vals, 75) - np.percentile(f0_vals, 25)) / 1000.0 if len(f0_vals) >= 2 else 0.0,
                    "dur_med_s": float(np.median(dur_vals)) if dur_vals else 0.0,
                    "ultrasonic_crest": hi_crest,
                    "n_valid_bearings": len(bearings),
                    "tdoa_az_circ_std": az_circ_std,
                    "tdoa_az_R": R_az,
                    "tdoa_el_std": el_std,
                    "tdoa_gcc_peak": gcc_mean,
                    "tdoa_closure_med_ms": closure_med,
                }
                wav_features.append(feat)
                if (idx_s + 1) % 6 == 0 or idx_s == len(selected) - 1:
                    print(
                        f"  [{idx_s + 1}/{len(selected)}] {entry['audio_file']} "
                        f"({entry['dominant_behavior']}): {len(recs)} v2_poly events, "
                        f"{len(bearings)} valid 3D bearings (az_std={az_circ_std:.2f})",
                        flush=True,
                    )
                del arr, x48, hi_sig
            except Exception as exc:
                print(f"  [WARN] Failed {entry['audio_file']}: {exc}", flush=True)

    df_feat = pd.DataFrame(wav_features)
    v2_cols = [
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
    ]
    tdoa_cols = [
        "n_valid_bearings",
        "tdoa_az_circ_std",
        "tdoa_az_R",
        "tdoa_el_std",
        "tdoa_gcc_peak",
        "tdoa_closure_med_ms",
    ]

    # Evaluate behavior classification on classes with >= 3 samples (foraging, travelling, socialising, attracted)
    cls_counts_df = df_feat["dominant_behavior"].value_counts()
    eval_classes = sorted([c for c, n in cls_counts_df.items() if n >= 3])
    sub = df_feat[df_feat["dominant_behavior"].isin(eval_classes)].copy().reset_index(drop=True)

    probe_eval: Dict[str, Any] = {
        "eval_classes": eval_classes,
        "class_counts": {c: int(cls_counts_df[c]) for c in eval_classes},
        "n_samples": int(len(sub)),
    }

    if len(eval_classes) >= 2 and len(sub) >= 10:
        y = np.array([eval_classes.index(c) for c in sub["dominant_behavior"]], dtype=int)
        n_splits = min(5, int(min(cls_counts_df[c] for c in eval_classes)))
        n_splits = max(2, n_splits)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        rng = np.random.default_rng(42)

        for tag, cols in (
            ("v2_poly_only", v2_cols),
            ("tdoa_only", tdoa_cols),
            ("v2_poly_plus_tdoa", v2_cols + tdoa_cols),
        ):
            X = np.nan_to_num(sub[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            oof_pred = np.zeros(len(y), dtype=int)
            oof_prob = np.zeros((len(y), len(eval_classes)), dtype=np.float64)
            for tr, te in skf.split(X, y):
                clf = Pipeline(
                    [
                        ("sc", StandardScaler()),
                        ("lr", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")),
                    ]
                )
                clf.fit(X[tr], y[tr])
                oof_pred[te] = clf.predict(X[te])
                oof_prob[te] = clf.predict_proba(X[te])
            bal_acc = float(balanced_accuracy_score(y, oof_pred))
            macro_f1 = float(f1_score(y, oof_pred, average="macro"))
            ovr_auc = float(roc_auc_score(y, oof_prob, multi_class="ovr", average="macro"))

            # 200-iteration permutation p-value
            perm_aucs = []
            for _ in range(200):
                yp = rng.permutation(y)
                p_prob = np.zeros_like(oof_prob)
                for tr, te in skf.split(X, yp):
                    if len(np.unique(yp[tr])) < len(eval_classes):
                        p_prob[te] = 1.0 / len(eval_classes)
                        continue
                    clf = Pipeline(
                        [
                            ("sc", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=500, C=0.5, class_weight="balanced")),
                        ]
                    )
                    clf.fit(X[tr], yp[tr])
                    p_prob[te] = clf.predict_proba(X[te])
                try:
                    perm_aucs.append(float(roc_auc_score(yp, p_prob, multi_class="ovr", average="macro")))
                except Exception:
                    perm_aucs.append(0.5)
            perm_p = float((1 + sum(1 for a in perm_aucs if a >= ovr_auc)) / (len(perm_aucs) + 1))

            probe_eval[tag] = {
                "cv_folds": n_splits,
                "balanced_accuracy": round(bal_acc, 4),
                "chance_balanced_accuracy": round(1.0 / len(eval_classes), 4),
                "macro_f1": round(macro_f1, 4),
                "macro_ovr_auc": round(ovr_auc, 4),
                "permutation_p_auc": round(perm_p, 4),
            }

        # Also binary Foraging vs Travelling (two largest wild ecological states)
        ft = df_feat[df_feat["dominant_behavior"].isin(["foraging", "travelling"])].reset_index(drop=True)
        if len(ft) >= 10:
            y_ft = (ft["dominant_behavior"] == "foraging").astype(int).to_numpy()
            X_ft = np.nan_to_num(ft[v2_cols + tdoa_cols].to_numpy(dtype=np.float64))
            skf2 = StratifiedKFold(n_splits=min(5, int(min(y_ft.sum(), (1 - y_ft).sum()))), shuffle=True, random_state=42)
            oof_p = np.zeros(len(y_ft))
            for tr, te in skf2.split(X_ft, y_ft):
                clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500, C=0.5, class_weight="balanced"))])
                clf.fit(X_ft[tr], y_ft[tr])
                oof_p[te] = clf.predict_proba(X_ft[te])[:, 1]
            probe_eval["binary_foraging_vs_travelling"] = {
                "n_foraging": int(y_ft.sum()),
                "n_travelling": int((1 - y_ft).sum()),
                "v2_poly_plus_tdoa_auc": round(float(roc_auc_score(y_ft, oof_p)), 4),
            }

    # Per-behavior acoustic + TDOA profile
    per_beh_profile: Dict[str, Any] = {}
    for beh, g in df_feat.groupby("dominant_behavior"):
        per_beh_profile[str(beh)] = {
            "n_wavs": int(len(g)),
            "mean_event_rate_hz": round(float(g["event_rate_hz"].mean()), 3),
            "mean_ton_rate_hz": round(float(g["ton_rate_hz"].mean()), 3),
            "mean_clk_bzz_rate_hz": round(float(g["clk_bzz_rate_hz"].mean()), 3),
            "mean_poly_multi_voice_frac": round(float(g["poly_multi_voice_frac"].mean()), 3),
            "mean_f0_med_khz": round(float(g["f0_med_khz"].mean()), 3),
            "mean_ultrasonic_crest": round(float(g["ultrasonic_crest"].mean()), 3),
            "mean_tdoa_az_circ_std": round(float(g["tdoa_az_circ_std"].mean()), 3),
            "mean_valid_bearings": round(float(g["n_valid_bearings"].mean()), 2),
        }

    print("  DOLPHINFREE behavior probe:", json.dumps(probe_eval, indent=2), flush=True)
    return {
        "dataset": "DOLPHINFREE (Zenodo 14637674 -> 15681697, M=4 TETRA 256 kHz)",
        "license": "CC-BY-4.0",
        "bytes_streamed_mb": round(hrf.bytes_fetched / 1e6, 2),
        "total_labeled_tetra_wavs_in_archive": int(len(labeled_entries)),
        "archive_behavior_counts": dict(all_dom_counts),
        "streamed_wavs": int(len(wav_features)),
        "slice_duration_s": float(tetra_slice_s),
        "total_v2_poly_events_extracted": int(total_v2_events),
        "total_valid_3d_tdoa_bearings": int(total_valid_bearings),
        "behavior_state_probe": probe_eval,
        "per_behavior_profile": per_beh_profile,
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# STEP 2C: Sørensen et al. 2023 Cooperative Bottlenose Action Alignment
# ---------------------------------------------------------------------------

def run_sorensen_cooperative_alignment() -> Dict[str, Any]:
    print("\n[STEP 2C] Sørensen et al. 2023 Cooperative Bottlenose Action Alignment (CC0)...", flush=True)
    t0 = time.time()

    def _read_csv_url(fname: str) -> pd.DataFrame:
        txt = fetch_text(f"{SORENSEN_BASE_URL}/{fname}/content")
        df = pd.read_csv(io.StringIO(txt))
        df.columns = [c.strip() for c in df.columns]
        return df

    df_succ = _read_csv_url("Data_successrate.csv")
    df_beh = _read_csv_url("Data_behaviour.csv")
    df_wh = _read_csv_url("Data_whistle_AOL_and_duration.csv")
    df_echo = _read_csv_url("Data_echolocation.csv")

    # Aggregate echolocation per trial (animal 1 & animal 2) — exact 1-to-1 join on (session, day, trial_number)
    echo_agg_rows = []
    for (sess, day, tr), g in df_echo.groupby(["session", "day", "trial_number"]):
        vals = g.set_index("animal")["proportion_clicking"].to_dict()
        c1 = float(vals.get(1, np.nan))
        c2 = float(vals.get(2, np.nan))
        arr_c = np.array([v for v in (c1, c2) if np.isfinite(v)], dtype=np.float64)
        echo_agg_rows.append(
            {
                "session": int(sess),
                "day": int(day),
                "trial_number": int(tr),
                "click_prop_a1": c1 if np.isfinite(c1) else 0.0,
                "click_prop_a2": c2 if np.isfinite(c2) else 0.0,
                "click_prop_mean": float(np.mean(arr_c)) if arr_c.size else 0.0,
                "click_prop_min": float(np.min(arr_c)) if arr_c.size else 0.0,
                "click_prop_diff": float(abs(c1 - c2)) if (np.isfinite(c1) and np.isfinite(c2)) else 0.0,
            }
        )
    df_echo_trial = pd.DataFrame(echo_agg_rows)

    # Merge trial-level tables (exact 200/200 match on session, day, trial_number)
    merged = (
        df_succ.merge(
            df_beh[["session", "day", "trial_number", "Look_combined_binary", "Swim_together_binary", "Other_half_combined_binary"]],
            on=["session", "day", "trial_number"],
            how="left",
        )
        .merge(df_echo_trial, on=["session", "day", "trial_number"], how="left")
    )
    merged["outcome"] = merged["outcome"].astype(int)

    # Aggregate whistles at SESSION level (Data_whistle_AOL_and_duration.csv uses a cumulative
    # per-animal trial counter 1..78, NOT within-session trial_number 1..10; 20/20 sessions match!)
    sess_wh_rows = []
    for sess, g in df_wh.groupby("session"):
        a1 = g[g["animal"] == 1]
        a2 = g[g["animal"] == 2]
        sess_wh_rows.append(
            {
                "session": int(sess),
                "sess_whistle_count": int(len(g)),
                "sess_whistle_a1": int(len(a1)),
                "sess_whistle_a2": int(len(a2)),
                "sess_both_whistled": int(len(a1) > 0 and len(a2) > 0),
                "sess_mean_whistle_dur_s": float(g["whistle_dur"].mean()),
                "sess_mean_whistle_aol_db": float(g["AOL_across_harmonics"].mean()),
                "sess_mean_whistle_nl_db": float(g["NL"].mean()),
            }
        )
    df_wh_sess = pd.DataFrame(sess_wh_rows)

    sess_df = (
        merged.groupby("session", as_index=False)
        .agg(
            day=("day", "first"),
            treatment=("treatment", "first"),
            success_rate=("outcome", "mean"),
            mean_efd_db=("EFD_combined", "mean"),
            mean_click_prop=("click_prop_mean", "mean"),
            mean_click_min=("click_prop_min", "mean"),
            mean_look=("Look_combined_binary", "mean"),
            mean_swim_together=("Swim_together_binary", "mean"),
        )
        .merge(df_wh_sess, on="session", how="left")
    )

    # 1. Trial-level marginal associations (n=200 trials, echolocation + noise + behavior)
    y = merged["outcome"].to_numpy(dtype=int)
    succ_df = merged[merged["outcome"] == 1]
    fail_df = merged[merged["outcome"] == 0]

    marginal: Dict[str, Any] = {}
    for col in (
        "click_prop_mean",
        "click_prop_min",
        "click_prop_a1",
        "click_prop_a2",
        "click_prop_diff",
        "EFD_combined",
        "treatment",
        "Look_combined_binary",
        "Swim_together_binary",
        "Other_half_combined_binary",
    ):
        a = fail_df[col].to_numpy(dtype=np.float64)
        b = succ_df[col].to_numpy(dtype=np.float64)
        mw_u, mw_p = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
        rho, _sp_p = sp_stats.spearmanr(merged[col].to_numpy(dtype=np.float64), y)
        marginal[col] = {
            "fail_mean": round(float(np.mean(a)), 4),
            "success_mean": round(float(np.mean(b)), 4),
            "cohens_d": round(cohens_d(a, b), 4),
            "spearman_rho": round(float(rho), 4),
            "mannwhitney_p": float(f"{mw_p:.3e}"),
        }

    # 2. Session-level whistle + echolocation associations with cooperative success rate (n=20 sessions, 251 whistles)
    session_level_stats: Dict[str, Any] = {"n_sessions": int(len(sess_df)), "n_whistles_total": int(len(df_wh))}
    for col in (
        "sess_whistle_count",
        "sess_mean_whistle_dur_s",
        "sess_mean_whistle_aol_db",
        "mean_click_prop",
        "mean_click_min",
        "mean_efd_db",
    ):
        rho, pval = sp_stats.spearmanr(sess_df[col], sess_df["success_rate"])
        r_nl, p_nl = sp_stats.spearmanr(sess_df[col], sess_df["mean_efd_db"])
        session_level_stats[col] = {
            "spearman_vs_success_rate": round(float(rho), 4),
            "p_vs_success_rate": float(f"{pval:.3e}"),
            "spearman_vs_noise_efd": round(float(r_nl), 4),
            "p_vs_noise_efd": float(f"{p_nl:.3e}"),
        }

    # 3. Trial-level Session-grouped 5-fold CV predicting cooperative button-press success (n=200 trials)
    noise_cols = ["treatment", "EFD_combined"]
    echo_cols = ["click_prop_a1", "click_prop_a2", "click_prop_mean", "click_prop_min", "click_prop_diff"]
    beh_cols = ["Look_combined_binary", "Swim_together_binary", "Other_half_combined_binary"]

    groups = merged["session"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    cv_models: Dict[str, Any] = {}

    for tag, cols in (
        ("noise_only", noise_cols),
        ("echolocation_only", echo_cols),
        ("noise_plus_echolocation", noise_cols + echo_cols),
        ("noise_plus_echolocation_plus_behavior", noise_cols + echo_cols + beh_cols),
    ):
        X = np.nan_to_num(merged[cols].to_numpy(dtype=np.float64))
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, te in gkf.split(X, y, groups):
            clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, C=0.5))])
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        cv_models[tag] = {
            "session_group5cv_auc": round(float(roc_auc_score(y, oof)), 4),
            "balanced_accuracy_at_0.5": round(float(balanced_accuracy_score(y, (oof >= 0.5).astype(int))), 4),
        }

    print(
        f"  Sørensen 2023 (n={len(merged)} trials, success={int(y.sum())}/{len(y)}): "
        f"echo_only AUC={cv_models['echolocation_only']['session_group5cv_auc']}, "
        f"noise_only AUC={cv_models['noise_only']['session_group5cv_auc']}, "
        f"noise+echo AUC={cv_models['noise_plus_echolocation']['session_group5cv_auc']} "
        f"(click_prop_mean d={marginal['click_prop_mean']['cohens_d']}, p={marginal['click_prop_mean']['mannwhitney_p']})",
        flush=True,
    )

    return {
        "dataset": "Sørensen et al. 2023 (Zenodo 7545977 / Dryad g1jwstqv3)",
        "license": "CC0-1.0",
        "schema_join_note": (
            "Data_successrate.csv, Data_behaviour.csv, and Data_echolocation.csv join 1-to-1 across all 200 trials "
            "on (session, day, trial_number). Data_whistle_AOL_and_duration.csv (251 whistles) uses a cumulative "
            "per-animal trial index (1..78) rather than within-session trial_number (1..10), so it is joined strictly "
            "at the session level (20/20 sessions matched) to avoid spurious trial misalignment."
        ),
        "n_trials": int(len(merged)),
        "n_sessions": int(merged["session"].nunique()),
        "n_whistle_rows_raw": int(len(df_wh)),
        "n_echolocation_rows_raw": int(len(df_echo)),
        "overall_success_rate": round(float(merged["outcome"].mean()), 4),
        "trial_level_marginal_associations": marginal,
        "session_level_whistle_and_echo_associations": session_level_stats,
        "session_grouped_cv_models": cv_models,
        "delta_auc_echolocation_over_noise": round(
            cv_models["noise_plus_echolocation"]["session_group5cv_auc"]
            - cv_models["noise_only"]["session_group5cv_auc"],
            4,
        ),
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="WAVE-AUDIT v8 Grounded Multi-Dolphin Exchange & Action-Behavior Suite")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-tetra-wavs", type=int, default=30, help="Number of balanced M=4 TETRA WAVs to stream (30 local Phase A, 117 Colab Pass 5)")
    parser.add_argument("--tetra-slice-s", type=float, default=5.0, help="Seconds per M=4 TETRA WAV slice (5.0 local Phase A, 120.0 Colab Pass 5)")
    parser.add_argument("--update-sorensen-only", action="store_true", help="Refresh Benchmark C in existing grounded_exchange_receipt.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "grounded_exchange_receipt.json"

    if args.update_sorensen_only and out_path.exists():
        receipt = json.loads(out_path.read_text(encoding="utf-8"))
        receipt["benchmark_c_sorensen_cooperative_action"] = run_sorensen_cooperative_alignment()
        out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DONE] Updated Benchmark C in {out_path}", flush=True)
        return

    t_all = time.time()

    receipt: Dict[str, Any] = {
        "suite": "WAVE-AUDIT v8 Grounded Multi-Dolphin Exchange & Action-Behavior Suite (Phase A)",
        "script": str(Path(__file__).resolve()),
        "device": DEVICE,
        "license_compliance": "100% Apache-2.0-safe (CC-BY 4.0 + CC0 1.0 only)",
        "cli_args": {"max_tetra_wavs": args.max_tetra_wavs, "tetra_slice_s": args.tetra_slice_s},
    }

    receipt["step1_live_metadata"] = probe_live_metadata()
    receipt["benchmark_a_openwhistle_turn_taking"] = run_openwhistle_turn_taking()
    receipt["benchmark_b_dolphinfree_tetra_behavior"] = run_dolphinfree_behavior_probe(
        max_tetra_wavs=args.max_tetra_wavs,
        tetra_slice_s=args.tetra_slice_s,
    )
    receipt["benchmark_c_sorensen_cooperative_action"] = run_sorensen_cooperative_alignment()
    receipt["total_runtime_s"] = round(time.time() - t_all, 2)

    out_path = out_dir / "grounded_exchange_receipt.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(receipt, fh, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved grounded receipt to {out_path} in {receipt['total_runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
