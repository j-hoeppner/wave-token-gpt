#!/usr/bin/env python3
"""WAVE-AUDIT v8 Pass 4: Polyphonic + Harmonic (`v2_poly`) Bioacoustic Scaling Law
(`10k -> 30k -> 75k -> 150k+` real events) and Multi-Species Choir Evaluation.

Strictly preserves Pass 2 & Pass 3 receipts untouched (writes to `/content/wave_v8_results_pass4`),
keeps `v8_open` (Apache-2.0) and `v8_research` (Non-Apache-2.0) strictly segregated, and keeps
`Garraf_2024`, `Ambracia_001`, and `Ambracia_002` 100% sealed eval-only across BOTH tracks.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import io
import json
import math
import os
import sys
import time
import urllib.parse
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))
if os.path.isdir("/content") and "/content" not in sys.path:
    sys.path.insert(0, "/content")
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import wave_audit.core as wac
from wave_audit.proposer import NeuralWhistleProposer
from wave_audit.wave_gpt import (
    DEFAULT_V2_POLY_VOCAB,
    PAD_ID,
    WaveGPT,
    WaveGPTConfig,
)
from wave_audit.wave_token_v2 import (
    assign_polyphonic_voice_slots,
    encode_v2_token,
    extract_fair_raw_pcen_embedding,
    extract_harmonic_bin,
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


_prep = _load_sibling("11_wave_token_dataset_prep.py", "wave_p4_prep")
_g15 = _load_sibling("12_wave_v8_gate1_gate5_real.py", "wave_p4_g15")
_g234 = _load_sibling("13_wave_v8_train_and_gates234.py", "wave_p4_g234")
_drv14 = _load_sibling("14_wave_v8_colab_driver.py", "wave_p4_drv14")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Polyphonic + Harmonic Enrichment (`v2_poly`)
# ---------------------------------------------------------------------------

def enrich_events_with_v2_poly(events: Sequence[Dict[str, Any]], max_voices: int = 4) -> List[Dict[str, Any]]:
    """Attach `harm_bin` (H0..H3), `voice_slot` (V0..V3), `overlap_ms_bin` (OM0..OM4),
    and 10-field `token_v2_poly` to every chronological event stream.
    """
    if not events:
        return []
    slotted = assign_polyphonic_voice_slots([dict(e) for e in events], max_voices=max_voices)
    out: List[Dict[str, Any]] = []
    for ev in slotted:
        # Derive HARM_BIN from physics/timbre metadata when raw waveform is discarded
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

        v_slot = str(ev.get("voice_slot", "V0"))
        om_bin = str(ev.get("overlap_ms_bin", "OM0"))
        t2f["harm_bin"] = h_bin
        t2f["voice_slot"] = v_slot
        t2f["overlap_ms_bin"] = om_bin

        ev["harm_bin"] = h_bin
        ev["voice_slot"] = v_slot
        ev["overlap_ms_bin"] = om_bin
        ev["token_v2_fields"] = t2f
        if "token_v2" in ev and isinstance(ev["token_v2"], str) and ev["token_v2"].endswith(">"):
            # Build canonical 10-field v2_poly string if not already 10 fields
            inner = ev["token_v2"][1:-1].split("|")
            if len(inner) == 7:
                ev["token_v2_poly"] = f"<{'|'.join(inner)}|{h_bin}|{v_slot}|{om_bin}>"
            else:
                ev["token_v2_poly"] = ev["token_v2"]
        out.append(ev)
    return out


def chunk_poly_encounters(records: Sequence[Dict[str, Any]], max_len: int = 128, min_len: int = 8) -> List[List[Dict[str, Any]]]:
    enriched = enrich_events_with_v2_poly(records, max_voices=4)
    return _drv14.chunk_records_into_encounters(enriched, max_len=max_len, min_len=min_len)


# ---------------------------------------------------------------------------
# Scaled Real Harvest (Target 150k-250k+ real events, 1 chunk at a time in RAM)
# ---------------------------------------------------------------------------

def harvest_pass4_scaled(work_dir: str, proposer: NeuralWhistleProposer) -> Dict[str, Any]:
    raw_dir = os.path.join(work_dir, "raw_stream_tmp")
    open_dir = os.path.join(work_dir, "shards_open_p4")
    res_dir = os.path.join(work_dir, "shards_research_p4")
    crops_dir = os.path.join(work_dir, "real_crops_p4")
    reef_dir = os.path.join(work_dir, "real_reef_clutter_p4")
    for d in (raw_dir, open_dir, res_dir, crops_dir, reef_dir):
        os.makedirs(d, exist_ok=True)

    log: Dict[str, Any] = {"open": {}, "research": {}, "controls": {}, "errors": []}
    open_train_files: List[str] = []
    loso_eval_files: List[str] = []
    research_extra_files: List[str] = []
    multisite_crops: List[Dict[str, Any]] = []
    ow_utility_crops: List[Dict[str, Any]] = []
    reef_wavs: List[str] = []
    non_ow_open_events = 0

    # A1. Garraf 2024 (CC-BY-4.0, 250 kHz) -> 100% SEALED LOSO HELD-OUT!
    print("\n[P4 HARVEST A1] Garraf 2024 (LOSO held-out site)...", flush=True)
    try:
        gw = _drv14.download_file(
            "https://zenodo.org/records/17534727/files/Audio_093625_8MIN.wav",
            os.path.join(raw_dir, "garraf_2024.wav"),
            timeout=240,
        )
        g_recs, g_crops = _drv14._stream_wav_collect(
            gw, corpus="Garraf_2024", site_id="Garraf_2024", license_str="CC-BY-4.0",
            track="open", proposer=proposer, eval_only=True, max_s=480.0, chunk_s=15.0,
            crops_dir=crops_dir, max_crops=55,
        )
        g_recs = enrich_events_with_v2_poly(g_recs)
        p_g = os.path.join(open_dir, "loso_garraf_2024.jsonl")
        _drv14.write_jsonl(p_g, g_recs)
        loso_eval_files.append(p_g)
        multisite_crops.extend(g_crops)
        log["open"]["Garraf_2024_LOSO"] = {"events": len(g_recs), "crops": len(g_crops)}
        if os.path.exists(gw):
            os.remove(gw)
        print(f"  Garraf_2024 (LOSO): {len(g_recs)} events", flush=True)
    except Exception as exc:
        log["errors"].append(f"Garraf_2024: {exc}")

    # A2. DiNardo 2023 (full 98.3 min wild Adriatic Tursiops)
    print("\n[P4 HARVEST A2] DiNardo 2023 (full 98.3 min wild Adriatic Tursiops)...", flush=True)
    try:
        dw = _drv14.download_file(
            "https://ndownloader.figshare.com/files/38317560",
            os.path.join(raw_dir, "dinardo_2023.wav"),
            timeout=300,
        )
        d_recs, d_crops = _drv14._stream_wav_collect(
            dw, corpus="DiNardo2023", site_id="DiNardo_2023", license_str="CC-BY-4.0",
            track="open", proposer=proposer, held_out_sites=("Garraf_2024",),
            max_s=6000.0, chunk_s=15.0, crops_dir=crops_dir, max_crops=55,
        )
        d_recs = enrich_events_with_v2_poly(d_recs)
        p_d = os.path.join(open_dir, "train_dinardo_2023.jsonl")
        _drv14.write_jsonl(p_d, d_recs)
        open_train_files.append(p_d)
        non_ow_open_events += len(d_recs)
        multisite_crops.extend(d_crops)
        log["open"]["DiNardo2023"] = {"events": len(d_recs), "crops": len(d_crops)}
        if os.path.exists(dw):
            os.remove(dw)
        print(f"  DiNardo2023: {len(d_recs)} events", flush=True)
    except Exception as exc:
        log["errors"].append(f"DiNardo2023: {exc}")

    # A3. NOAA SanctSound (Public Domain — 9 active ocean sites, scaled to ~120k-160k+ events!)
    print("\n[P4 HARVEST A3] NOAA SanctSound (9 ocean sites, scaled for 150k+ bioacoustic scaling law)...", flush=True)
    ss_sites = [
        ("gr01", "sanctsound/audio/gr01/", "SanctSound_GR01", 8, 900.0),
        ("fk01", "sanctsound/audio/fk01/", "SanctSound_FK01", 8, 900.0),
        ("ci01", "sanctsound/audio/ci01/", "SanctSound_CI01", 6, 900.0),
        ("sb01", "sanctsound/audio/sb01/", "SanctSound_SB01", 6, 900.0),
        ("mb01", "sanctsound/audio/mb01/", "SanctSound_MB01", 5, 720.0),
        ("oc02", "sanctsound/audio/oc02/", "SanctSound_OC02", 4, 600.0),
        ("pm01", "sanctsound/audio/pm01/", "SanctSound_PM01", 4, 600.0),
    ]
    ss_total = 0
    ss_per_site: Dict[str, int] = {}
    for code, pref, site_tag, max_f, max_dur_s in ss_sites:
        if ss_total >= 135_000:
            break
        try:
            items = _drv14._list_gcs_audio("noaa-passive-bioacoustic", pref, max_files=max_f, max_bytes=750_000_000)
            site_recs: List[Dict[str, Any]] = []
            for idx_it, it in enumerate(items):
                if ss_total + len(site_recs) >= 140_000:
                    break
                name = it["name"]
                lp = os.path.join(raw_dir, f"ss_{code}_{idx_it}_{os.path.basename(name)}")
                try:
                    _drv14.download_file(
                        f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(name)}",
                        lp,
                        timeout=240,
                    )
                    if code == "gr01" and len(reef_wavs) < 2:
                        with sf.SoundFile(lp, "r") as sfh:
                            fs_r = float(sfh.samplerate)
                            buf_r = sfh.read(min(len(sfh), int(25 * fs_r)), dtype="float64", always_2d=True)[:, 0]
                        rp = os.path.join(reef_dir, f"sanctsound_reef_{len(reef_wavs)}.wav")
                        _drv14._save_pcm16_48k(rp, buf_r, fs_in=fs_r)
                        reef_wavs.append(rp)
                    r_s, c_s = _drv14._stream_wav_collect(
                        lp, corpus="NOAA_SanctSound", site_id=site_tag, license_str="Public-Domain",
                        track="open", proposer=proposer, held_out_sites=("Garraf_2024",),
                        max_s=max_dur_s, chunk_s=15.0,
                        crops_dir=crops_dir, max_crops=15 if idx_it == 0 else 0,
                    )
                    site_recs.extend(r_s)
                    multisite_crops.extend(c_s)
                except Exception as sub_e:
                    log["errors"].append(f"{site_tag}/{idx_it}: {sub_e}")
                finally:
                    if os.path.exists(lp):
                        os.remove(lp)
            if site_recs:
                site_recs = enrich_events_with_v2_poly(site_recs)
                p_ss = os.path.join(open_dir, f"train_sanctsound_{code}.jsonl")
                _drv14.write_jsonl(p_ss, site_recs)
                open_train_files.append(p_ss)
                ss_total += len(site_recs)
                non_ow_open_events += len(site_recs)
            ss_per_site[site_tag] = len(site_recs)
            print(f"    {site_tag}: {len(site_recs)} events (running SanctSound total={ss_total})", flush=True)
        except Exception as exc:
            log["errors"].append(f"{site_tag}: {exc}")
    log["open"]["NOAA_SanctSound"] = {"events": ss_total, "per_site": ss_per_site, "reef_clips": len(reef_wavs)}

    # A4. DORI-SRKW (Orcinus orca — 140 files)
    print("\n[P4 HARVEST A4] DORI-SRKW (Orcinus orca)...", flush=True)
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        dori_files = [
            f for f in api.list_repo_files("DORI-SRKW/DORI-Orcasound", repo_type="dataset")
            if f.lower().endswith((".wav", ".flac"))
        ][:140]
        orca_recs: List[Dict[str, Any]] = []
        prev_t1 = None
        t_cur = 0.0
        for df in dori_files:
            try:
                lp = hf_hub_download("DORI-SRKW/DORI-Orcasound", df, repo_type="dataset")
                arr, sr = sf.read(lp, dtype="float64", always_2d=True)
                x = arr[: min(len(arr), int(30 * sr)), 0]
                recs, prev_t1, _ = _prep.extract_events_from_chunk(
                    x_chunk=x, fs=float(sr), chunk_offset_s=t_cur, scale_factor=1.5,
                    proposer=proposer, max_cands=18, prev_t1_s=prev_t1,
                    corpus="DORI_SRKW", site_id="DORI_SRKW", split="train",
                    track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                    mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                )
                t_cur += x.size / float(sr) + 0.5
                for r in recs:
                    r["license"] = "CC-BY-4.0"
                    r["species"] = "Orcinus_orca"
                    r["motif_label"] = r.get("physics_class", "tonal")
                orca_recs.extend(recs)
            except Exception:
                continue
        if orca_recs:
            orca_recs = enrich_events_with_v2_poly(orca_recs)
            p_or = os.path.join(open_dir, "control_dori_srkw.jsonl")
            _drv14.write_jsonl(p_or, orca_recs)
            open_train_files.append(p_or)
            non_ow_open_events += len(orca_recs)
            log["controls"]["DORI_SRKW"] = {"events": len(orca_recs), "jsonl": p_or}
            print(f"  DORI_SRKW: {len(orca_recs)} events", flush=True)
    except Exception as exc:
        log["errors"].append(f"DORI_SRKW: {exc}")

    # A5. OpenWhistle (CC-BY-4.0, capped <= 15% + 160 labeled bio-utility crops)
    print("\n[P4 HARVEST A5] OpenWhistle (capped <= 15% + 160 bio-utility crops)...", flush=True)
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        ow_repo = "dolphinteam/OpenWhistle-Classification-Finetuning"
        ow_pqs = sorted(f for f in api.list_repo_files(ow_repo, repo_type="dataset") if f.endswith(".parquet"))
        ow_recs: List[Dict[str, Any]] = []
        per_lbl: Counter = Counter()
        prev_t1 = None
        t_cur = 0.0
        max_ow = 2400  # strictly <= 15% of 150k+ (~1.5% raw, capped <= 0.15 weight)
        for pq_name in ow_pqs:
            if len(ow_recs) >= max_ow and len(ow_utility_crops) >= 160:
                break
            ow_p = hf_hub_download(ow_repo, pq_name, repo_type="dataset")
            tbl = pq.read_table(ow_p)
            cols = tbl.column_names
            lbl_col = next((c for c in ("label", "class", "dolphin_id", "whistle_type") if c in cols), cols[1])
            for cell, lbl in zip(tbl["audio"].to_pylist(), tbl[lbl_col].to_pylist()):
                if len(ow_recs) >= max_ow and len(ow_utility_crops) >= 160:
                    break
                lbl_s = f"OW_{lbl}"
                need_c = len(ow_utility_crops) < 160 and per_lbl[lbl_s] < 32
                need_r = len(ow_recs) < max_ow
                if not (need_c or need_r):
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
                    x_chunk=x, fs=float(sr), chunk_offset_s=t_cur, proposer=proposer,
                    max_cands=4, prev_t1_s=prev_t1, corpus="OpenWhistle", site_id="OpenWhistle",
                    split="train", track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                    mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                )
                t_cur += x.size / float(sr) + 0.5
                if recs:
                    r0 = recs[0]
                    r0["license"] = "CC-BY-4.0"
                    r0["motif_label"] = lbl_s
                    if need_r:
                        ow_recs.append(r0)
                    if need_c:
                        cp = os.path.join(crops_dir, f"ow_{len(ow_utility_crops):03d}.wav")
                        _drv14._save_pcm16_48k(cp, x, fs_in=float(sr))
                        ow_utility_crops.append({
                            "wav_path": cp, "t0": 0.02, "t1": max(0.10, x.size / float(sr) - 0.02),
                            "f0": 1500.0, "f1": min(22000.0, 0.45 * float(sr)),
                            "site_id": "OpenWhistle", "species": "Tursiops_truncatus", "motif_label": lbl_s,
                        })
                        per_lbl[lbl_s] += 1
        if ow_recs:
            ow_recs = enrich_events_with_v2_poly(ow_recs)
            p_ow = os.path.join(open_dir, "train_openwhistle.jsonl")
            _drv14.write_jsonl(p_ow, ow_recs)
            open_train_files.append(p_ow)
        multisite_crops.extend(ow_utility_crops[:55])
        log["open"]["OpenWhistle"] = {"events": len(ow_recs), "utility_crops": len(ow_utility_crops)}
        print(f"  OpenWhistle: {len(ow_recs)} events, {len(ow_utility_crops)} utility crops", flush=True)
    except Exception as exc:
        log["errors"].append(f"OpenWhistle: {exc}")

    # A6. Real Megaptera Humpback Song Control (Liana + SanctSound hi01/hi03)
    print("\n[P4 HARVEST A6] Megaptera Humpback Song Control (Liana + SanctSound HI01/HI03)...", flush=True)
    hb_recs: List[Dict[str, Any]] = []
    hb_sources: Dict[str, int] = {}
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        hb_files = [
            f for f in api.list_repo_files("Liana/humpbacks-orcasound-em-hW-data", repo_type="dataset")
            if f.lower().endswith((".wav", ".flac", ".parquet"))
        ][:40]
        prev_t1 = None
        t_cur = 0.0
        n_li = 0
        for hf_f in hb_files:
            try:
                lp = hf_hub_download("Liana/humpbacks-orcasound-em-hW-data", hf_f, repo_type="dataset")
                if hf_f.lower().endswith(".parquet"):
                    tb = pq.read_table(lp)
                    ac = next((c for c in tb.column_names if "audio" in c.lower()), tb.column_names[0])
                    for cell in tb[ac].to_pylist()[:120]:
                        b = cell["bytes"] if isinstance(cell, dict) and cell.get("bytes") else cell
                        if not b:
                            continue
                        arr, sr = sf.read(io.BytesIO(b), dtype="float64", always_2d=True)
                        recs, prev_t1, _ = _prep.extract_events_from_chunk(
                            x_chunk=arr[:, 0], fs=float(sr), chunk_offset_s=t_cur, scale_factor=6.0,
                            proposer=proposer, max_cands=12, prev_t1_s=prev_t1,
                            corpus="Liana_Humpback", site_id="Orcasound_Humpback", split="train",
                            track="open", license_tier=_prep.LICENSE_TIER_OPEN,
                            mask_gap_occlusions=True, return_all_waves=True, track_clicks_buzzes=False,
                        )
                        t_cur += arr.shape[0] / float(sr) + 0.5
                        for r in recs:
                            r["license"] = "CC-BY-4.0"
                            r["species"] = "Megaptera_novaeangliae"
                            f_d = r.get("token_v2_fields", {})
                            sfq = f_d.get("shape_fsq", [2, 2, 2, 1])
                            r["motif_label"] = f"{f_d.get('log_f0_med', 'F00')}_S{sfq[0]}"
                        hb_recs.extend(recs)
                        n_li += len(recs)
            except Exception:
                continue
        hb_sources["Liana_Humpback"] = n_li
    except Exception as exc:
        log["errors"].append(f"Liana_Humpback: {exc}")

    for pref, tag in (("sanctsound/audio/hi01/", "SanctSound_HI01"), ("sanctsound/audio/hi03/", "SanctSound_HI03")):
        try:
            items = _drv14._list_gcs_audio("noaa-passive-bioacoustic", pref, max_files=2, max_bytes=600_000_000)
            n_h = 0
            for idx_h, it in enumerate(items):
                lp = os.path.join(raw_dir, f"hb_{tag}_{idx_h}_{os.path.basename(it['name'])}")
                try:
                    _drv14.download_file(
                        f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(it['name'])}",
                        lp, timeout=200,
                    )
                    r_h, _ = _drv14._stream_wav_collect(
                        lp, corpus="SanctSound_Humpback", site_id=tag, license_str="Public-Domain",
                        track="open", proposer=proposer, held_out_sites=("Garraf_2024",),
                        max_s=360.0, chunk_s=20.0, scale_factor=6.0, species="Megaptera_novaeangliae",
                    )
                    for r in r_h:
                        f_d = r.get("token_v2_fields", {})
                        sfq = f_d.get("shape_fsq", [2, 2, 2, 1])
                        r["motif_label"] = f"{f_d.get('log_f0_med', 'F00')}_S{sfq[0]}"
                    hb_recs.extend(r_h)
                    n_h += len(r_h)
                finally:
                    if os.path.exists(lp):
                        os.remove(lp)
            hb_sources[tag] = n_h
        except Exception as exc:
            log["errors"].append(f"{tag}: {exc}")

    if hb_recs:
        hb_recs = enrich_events_with_v2_poly(hb_recs)
        p_hb = os.path.join(open_dir, "control_megaptera_humpback.jsonl")
        _drv14.write_jsonl(p_hb, hb_recs)
        log["controls"]["Megaptera_Humpback"] = {"events": len(hb_recs), "sources": hb_sources, "jsonl": p_hb}
        print(f"  Megaptera_Humpback: {len(hb_recs)} events ({hb_sources})", flush=True)

    # Verify Track A purity before touching ANY research-tier source
    for fp in open_train_files + loso_eval_files:
        _prep.assert_jsonl_track_purity(fp, expected_track="open")

    # TRACK B: Research-only corpora (DCLDE 2011 scaled to 18 files + DCLDE 2015)
    print("\n[P4 HARVEST B] Track B `v8_research` (NOAA DCLDE 2011 & 2015)...", flush=True)
    try:
        dclde_items = _drv14._list_gcs_audio(
            "noaa-passive-bioacoustic", "dclde/2011/dclde_2011/development/", max_files=18, max_bytes=350_000_000
        )
        dclde_recs: List[Dict[str, Any]] = []
        dclde_crops: List[Dict[str, Any]] = []
        for idx_u, it in enumerate(dclde_items):
            lp = os.path.join(raw_dir, f"dclde11_{idx_u:02d}_{os.path.basename(it['name'])}")
            try:
                _drv14.download_file(
                    f"https://storage.googleapis.com/noaa-passive-bioacoustic/{urllib.parse.quote(it['name'])}",
                    lp, timeout=240,
                )
                r_c, c_c = _drv14._stream_wav_collect(
                    lp, corpus="NOAA_DCLDE_2011", site_id="DCLDE_Palmyra",
                    license_str="research-only", track="research", proposer=proposer,
                    held_out_sites=("Garraf_2024",), max_s=480.0, chunk_s=15.0,
                    crops_dir=crops_dir, max_crops=12 if idx_u < 4 else 0,
                )
                dclde_recs.extend(r_c)
                dclde_crops.extend(c_c)
            except Exception as sub_e:
                log["errors"].append(f"DCLDE_2011/{idx_u}: {sub_e}")
            finally:
                if os.path.exists(lp):
                    os.remove(lp)
        if dclde_recs:
            dclde_recs = enrich_events_with_v2_poly(dclde_recs)
            p_d11 = os.path.join(res_dir, "train_research_dclde2011.jsonl")
            _drv14.write_jsonl(p_d11, dclde_recs)
            research_extra_files.append(p_d11)
        multisite_crops.extend(dclde_crops)
        log["research"]["NOAA_DCLDE_2011"] = {"events": len(dclde_recs), "files": len(dclde_items)}
        print(f"  NOAA_DCLDE_2011: {len(dclde_recs)} events ({len(dclde_items)} files)", flush=True)
    except Exception as exc:
        log["errors"].append(f"NOAA_DCLDE_2011: {exc}")

    # Copy open shards into segregated research dir stamped research_non_commercial_only
    research_train_files = list(research_extra_files)
    for fp in open_train_files:
        recs_c = _drv14.read_jsonl(fp)
        for r in recs_c:
            r["track"] = "research"
            r["license_tier"] = _prep.LICENSE_TIER_RESEARCH
        dst = os.path.join(res_dir, "inherited_" + os.path.basename(fp))
        _drv14.write_jsonl(dst, recs_c)
        research_train_files.append(dst)
    for fp in research_train_files:
        _prep.assert_jsonl_track_purity(fp, expected_track="research")

    return {
        "harvest_log": log,
        "open_train_files": open_train_files,
        "research_train_files": research_train_files,
        "loso_eval_files": loso_eval_files,
        "multisite_crops": multisite_crops,
        "ow_utility_crops": ow_utility_crops,
        "reef_wavs": reef_wavs,
    }


# ---------------------------------------------------------------------------
# Fast v2_poly Training + 6-Null Battle (Stratified HMM subsample for O(1) speed!)
# ---------------------------------------------------------------------------

def _collate_v2_poly(seqs: Sequence[Sequence[Dict[str, Any]]], max_seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    encoded = [DEFAULT_V2_POLY_VOCAB.encode_sequence(s[: max_seq_len - 1], prepend_bos=True) for s in seqs]
    max_l = max(ids.shape[0] for ids, _ in encoded)
    n_f = encoded[0][0].shape[1]
    B = len(encoded)
    ids_pad = np.full((B, max_l, n_f), PAD_ID, dtype=np.int64)
    dt_pad = np.zeros((B, max_l), dtype=np.float32)
    for i, (ids, dts) in enumerate(encoded):
        L = ids.shape[0]
        ids_pad[i, :L, :] = ids
        dt_pad[i, :L] = dts
    return torch.from_numpy(ids_pad), torch.from_numpy(dt_pad)


def train_wavegpt_v2_poly(
    train_seqs: Sequence[Sequence[Dict[str, Any]]],
    preset: str = "compact_3m",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = DEVICE,
    seed: int = 42,
    openwhistle_max_share: float = 0.15,
) -> Tuple[WaveGPT, Dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    cfg = WaveGPTConfig.from_preset(preset=preset, stream_mode="v2_poly", max_seq_len=512)
    model = WaveGPT(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    seq_corpora = [str(s[0].get("corpus", "unknown")) if s else "unknown" for s in train_seqs]
    counts = Counter(seq_corpora)
    corp_w = _prep.compute_corpus_sampling_weights(dict(counts), temperature=0.5, openwhistle_max_share=openwhistle_max_share)
    seq_weights = np.array([corp_w.get(c, 1.0) / max(counts[c], 1) for c in seq_corpora], dtype=np.float32)
    seq_weights = seq_weights / max(float(np.mean(seq_weights)), 1e-8)

    loss_hist: List[float] = []
    model.train()
    n = len(train_seqs)
    use_amp = dev.type == "cuda"
    for _ in range(epochs):
        perm = rng.permutation(n)
        ep_losses: List[float] = []
        for i in range(0, n, batch_size):
            idxs = perm[i : i + batch_size]
            batch_seqs = [train_seqs[int(j)] for j in idxs]
            ids_b, dt_b = _collate_v2_poly(batch_seqs, max_seq_len=cfg.max_seq_len)
            w_b = torch.from_numpy(seq_weights[idxs]).to(dev)
            ids_b, dt_b = ids_b.to(dev), dt_b.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, _ = model.compute_loss(ids_b, dt_s=dt_b, dt_loss_weight=0.1, sample_weights=w_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.detach().cpu()))
        loss_hist.append(float(np.mean(ep_losses)))

    model.eval()
    return model, {
        "stream_mode": "v2_poly",
        "preset": preset,
        "n_params": model.count_parameters(),
        "n_train_sequences": n,
        "n_train_events": int(sum(len(s) for s in train_seqs)),
        "epochs": epochs,
        "corpus_sampling_weights": {k: round(v, 4) for k, v in corp_w.items()},
        "initial_loss_nats": round(loss_hist[0], 4) if loss_hist else None,
        "final_loss_nats": round(loss_hist[-1], 4) if loss_hist else None,
    }


def fit_v2_poly_nulls(
    train_seqs: Sequence[Sequence[Dict[str, Any]]],
    cfg: WaveGPTConfig,
    hmm_max_seqs: int = 160,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit Unigram, Markov-1, Markov-2 on 100% of train_seqs, and HMM/Hawkes on up to
    `hmm_max_seqs` stratified encounters (~20k events) so 150k+ scaling runs stay fast!
    """
    tr_enc = [DEFAULT_V2_POLY_VOCAB.encode_sequence(s[: cfg.max_seq_len - 1], prepend_bos=True) for s in train_seqs]
    rng = np.random.default_rng(seed)
    if len(tr_enc) > hmm_max_seqs:
        idx_sub = sorted(rng.choice(len(tr_enc), size=hmm_max_seqs, replace=False).tolist())
        sub_enc = [tr_enc[i] for i in idx_sub]
    else:
        sub_enc = tr_enc

    return {
        "uni": [_g234.UnigramNull(v).fit([ids[:, f] for ids, _ in tr_enc]) for f, v in enumerate(cfg.factor_vocab_sizes)],
        "m1": [_g234.MarkovNull(v, order=1).fit([ids[:, f] for ids, _ in tr_enc]) for f, v in enumerate(cfg.factor_vocab_sizes)],
        "m2": [_g234.MarkovNull(v, order=2).fit([ids[:, f] for ids, _ in tr_enc]) for f, v in enumerate(cfg.factor_vocab_sizes)],
        "hmm": [_g234.LatentStateHMMNull(v, n_states=3, n_iter=10, seed=seed + f).fit([ids[:, f] for ids, _ in sub_enc]) for f, v in enumerate(cfg.factor_vocab_sizes)],
        "hawkes": [_g234.HawkesRenewalNull(v).fit([ids[:, f] for ids, _ in sub_enc], [dts for _, dts in sub_enc]) for f, v in enumerate(cfg.factor_vocab_sizes)],
        "dt_hazard": _g234.ContinuousDtHazard(tau0_s=cfg.dt_tau0_s).fit([dts for _, dts in tr_enc]),
        "hmm_fit_sequences": len(sub_enc),
    }


def eval_v2_poly_gate2(
    model: WaveGPT,
    fitted_nulls: Dict[str, Any],
    eval_seqs: Sequence[Sequence[Dict[str, Any]]],
    device: str = DEVICE,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    model.eval()
    n_f = len(model.cfg.factor_vocab_sizes)

    gpt_all, gpt_core_all, shuf_all, uni_all, m1_all, m2_all, hmm_all, hawk_all, sb_all = [], [], [], [], [], [], [], [], []
    motif_seqs: List[List[str]] = []

    for seq in eval_seqs:
        seq_c = seq[: model.cfg.max_seq_len - 1]
        ids_np, dt_np = DEFAULT_V2_POLY_VOCAB.encode_sequence(seq_c, prepend_bos=True)
        if ids_np.shape[0] < 3:
            continue
        res = model.compute_token_surprisals(
            torch.from_numpy(ids_np).unsqueeze(0).to(dev),
            dt_s=torch.from_numpy(dt_np).unsqueeze(0).to(dev),
        )
        gpt_surp = res["surprisal_nats"][0]
        gpt_core = res.get("v2_core_surprisal_nats", res["surprisal_nats"])[0]

        shuf_seq = _g234.within_minute_rate_preserving_shuffle(seq_c, rng=rng, bin_s=60.0)
        sh_ids, sh_dt = DEFAULT_V2_POLY_VOCAB.encode_sequence(shuf_seq, prepend_bos=True)
        sh_surp = model.compute_token_surprisals(
            torch.from_numpy(sh_ids).unsqueeze(0).to(dev),
            dt_s=torch.from_numpy(sh_dt).unsqueeze(0).to(dev),
        )["surprisal_nats"][0]

        L_m1 = gpt_surp.size
        u_s = np.zeros(L_m1)
        m1_s = np.zeros(L_m1)
        m2_s = np.zeros(L_m1)
        h_s = np.zeros(L_m1)
        wk_s = np.zeros(L_m1)
        for f in range(n_f):
            col = ids_np[:, f]
            u_s += fitted_nulls["uni"][f].nll_per_step(col)
            m1_s += fitted_nulls["m1"][f].nll_per_step(col)
            m2_s += fitted_nulls["m2"][f].nll_per_step(col)
            h_s += fitted_nulls["hmm"][f].nll_per_step(col)
            hs, _ = fitted_nulls["hawkes"][f].nll_per_step(col, dt_np)
            wk_s += hs

        sl = slice(1, L_m1)
        gpt_all.append(gpt_surp[sl])
        gpt_core_all.append(gpt_core[sl])
        shuf_all.append(sh_surp[sl])
        uni_all.append(u_s[sl])
        m1_all.append(m1_s[sl])
        m2_all.append(m2_s[sl])
        hmm_all.append(h_s[sl])
        hawk_all.append(wk_s[sl])

        m_lbls = [str(ev.get("motif_label", ev.get("token_v2", ""))) for ev in seq_c[:L_m1]]
        motif_seqs.append(m_lbls)
        sb = np.array([m_lbls[t] == m_lbls[t - 1] for t in range(1, len(m_lbls))], dtype=bool)
        sb_all.append(sb[: gpt_surp[sl].size])

    gpt_v = np.concatenate(gpt_all)
    gpt_core_v = np.concatenate(gpt_core_all)
    shuf_v = np.concatenate(shuf_all)
    uni_v = np.concatenate(uni_all)
    m1_v = np.concatenate(m1_all)
    m2_v = np.concatenate(m2_all)
    hmm_v = np.concatenate(hmm_all)
    hawk_v = np.concatenate(hawk_all)
    sb_m = np.concatenate(sb_all)
    xm_m = ~sb_m

    nulls = {
        "unigram": uni_v,
        "markov_1": m1_v,
        "markov_2": m2_v,
        "within_minute_shuffle": shuf_v,
        "latent_state_hmm": hmm_v,
        "hawkes_renewal": hawk_v,
    }
    ov = {k: _g234.bootstrap_delta_ci(v, gpt_v, n_boot=n_boot, seed=seed) for k, v in nulls.items()}
    sb_c = {k: _g234.bootstrap_delta_ci(v[sb_m], gpt_v[sb_m], n_boot=n_boot, seed=seed + 1) for k, v in nulls.items()}
    xm_c = {k: _g234.bootstrap_delta_ci(v[xm_m], gpt_v[xm_m], n_boot=n_boot, seed=seed + 2) for k, v in nulls.items()}

    return {
        "gate": "gate2_syntax_null_battle_v2_poly",
        "n_transitions": int(gpt_v.size),
        "n_self_bout": int(np.sum(sb_m)),
        "n_cross_motif": int(np.sum(xm_m)),
        "cross_motif_mutual_info_bits": round(_g234.compute_cross_motif_mutual_information(motif_seqs), 4),
        "mean_nll_nats": {
            "wave_gpt_v2_poly": round(float(np.mean(gpt_v)), 4),
            "wave_gpt_v2_core_10f": round(float(np.mean(gpt_core_v)), 4),
            "unigram": round(float(np.mean(uni_v)), 4),
            "markov_1": round(float(np.mean(m1_v)), 4),
            "markov_2": round(float(np.mean(m2_v)), 4),
            "within_minute_shuffle": round(float(np.mean(shuf_v)), 4),
            "latent_state_hmm": round(float(np.mean(hmm_v)), 4),
            "hawkes_renewal": round(float(np.mean(hawk_v)), 4),
        },
        "delta_nll_vs_nulls_overall": ov,
        "delta_nll_vs_nulls_self_bout": sb_c,
        "delta_nll_vs_nulls_cross_motif": xm_c,
        "beats_all_nulls_overall": all(c["significant_win"] for c in ov.values()),
        "beats_all_nulls_self_bout": all(c["significant_win"] for c in sb_c.values()),
        "beats_all_nulls_cross_motif": all(c["significant_win"] for c in xm_c.values()),
    }


def _subsample_stratified_encounters(
    all_seqs: Sequence[Sequence[Dict[str, Any]]],
    target_events: int,
    seed: int = 42,
) -> List[List[Dict[str, Any]]]:
    """Stratified prefix subsample across corpora up to `target_events`."""
    tot = sum(len(s) for s in all_seqs)
    if target_events <= 0 or target_events >= tot:
        return [list(s) for s in all_seqs]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(all_seqs))
    picked: List[List[Dict[str, Any]]] = []
    acc = 0
    for i in idx:
        s = list(all_seqs[int(i)])
        picked.append(s)
        acc += len(s)
        if acc >= target_events:
            break
    return picked


# ---------------------------------------------------------------------------
# Gate 3 & Gate 4 for v2_poly on Sealed 002.wav
# ---------------------------------------------------------------------------

def eval_v2_poly_gate3_and_gate4(
    model: WaveGPT,
    amb002_events: Sequence[Dict[str, Any]],
    proposer: NeuralWhistleProposer,
    min2_wav: str,
    min5_wav: str,
    device: str = DEVICE,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from scipy import stats as sp_stats
    from wave_audit.depth_multipath import bootstrap_median_ci, rectangle_positions, solve_plane_wave_bearing, t6_to_arrivals

    dev = torch.device(device)
    model.eval()
    seq = enrich_events_with_v2_poly(amb002_events[: model.cfg.max_seq_len - 1])
    ids_np, dt_np = DEFAULT_V2_POLY_VOCAB.encode_sequence(seq, prepend_bos=True)
    res = model.compute_token_surprisals(
        torch.from_numpy(ids_np).unsqueeze(0).to(dev),
        dt_s=torch.from_numpy(dt_np).unsqueeze(0).to(dev),
        return_hidden=True,
    )
    surp = res["surprisal_nats"][0]
    hidden = res["hidden"][0]

    labels = [str(ev.get("motif_label", "unknown")) for ev in seq]
    k_cl = max(2, min(len(set(labels)), len(seq) // 2))
    km_h = KMeans(n_clusters=k_cl, n_init=10, random_state=42).fit_predict(hidden)
    h_ari = float(adjusted_rand_score(labels, km_h))
    h_pur = sum(Counter([labels[i] for i in range(len(labels)) if km_h[i] == c]).most_common(1)[0][1] for c in range(k_cl) if any(km_h == c)) / max(len(labels), 1)

    # Direct v2_poly FSQ feature-space ARI
    X_fsq = np.stack([np.asarray(encode_v2_token(ev, dt_s=ev.get("dt_s")).feature_vec, dtype=np.float64) for ev in seq], axis=0)
    km_f = KMeans(n_clusters=k_cl, n_init=10, random_state=42).fit_predict(X_fsq)
    f_ari = float(adjusted_rand_score(labels, km_f))
    f_pur = sum(Counter([labels[i] for i in range(len(labels)) if km_f[i] == c]).most_common(1)[0][1] for c in range(k_cl) if any(km_f == c)) / max(len(labels), 1)

    t0s = np.array([float(ev.get("t0", i * 2.0)) for i, ev in enumerate(seq)], dtype=np.float64)
    q_m = (t0s >= 60.0) & (t0s <= 180.0)
    m5_m = (t0s >= 270.0) & (t0s <= 359.0)
    if np.sum(q_m) < 5:
        q_m = np.arange(len(seq)) < len(seq) // 3
    if np.sum(m5_m) < 5:
        m5_m = (np.arange(len(seq)) >= len(seq) // 2) & (np.arange(len(seq)) < (3 * len(seq)) // 4)
    q_surp = float(np.mean(surp[q_m]))
    m5_surp = float(np.mean(surp[m5_m]))

    # Gate 4: 4-ch bearing split
    P_xy = rectangle_positions()[:, :2]
    az_list = []
    for ev in seq:
        if ev.get("t6_ms") is not None:
            az_list.append(float(solve_plane_wave_bearing(P_xy, t6_to_arrivals(np.asarray(ev["t6_ms"], dtype=np.float64)))["az_deg"]))
        elif ev.get("azimuth_deg") is not None:
            az_list.append(float(ev["azimuth_deg"]))
        else:
            az_list.append(None)

    dist_nll, same_nll = [], []
    for i in range(1, len(seq)):
        if az_list[i] is None or az_list[i - 1] is None:
            continue
        dth = abs(((az_list[i] - az_list[i - 1]) + 180.0) % 360.0 - 180.0)
        if dth > 15.0:
            dist_nll.append(float(surp[i]))
        elif dth <= 10.0:
            same_nll.append(float(surp[i]))
    mwu_p = round(float(sp_stats.mannwhitneyu(dist_nll, same_nll, alternative="two-sided")[1]), 6) if len(dist_nll) >= 3 and len(same_nll) >= 3 else None

    g3 = {
        "gate": "gate3_unseen_002_v2_poly",
        "n_events": len(seq),
        "poly_voice_counts": dict(Counter(ev["voice_slot"] for ev in seq)),
        "harm_bin_counts": dict(Counter(ev["harm_bin"] for ev in seq)),
        "hidden_state_motif_ari": round(h_ari, 4),
        "hidden_state_motif_purity": round(h_pur, 4),
        "direct_v2_fsq_motif_ari": round(f_ari, 4),
        "direct_v2_fsq_motif_purity": round(f_pur, 4),
        "quiet_baseline_surprisal_nats": round(q_surp, 4),
        "minute5_surprisal_nats": round(m5_surp, 4),
        "real_minute5_surprisal_shift_nats": round(m5_surp - q_surp, 4),
    }
    g4 = {
        "gate": "gate4_4ch_bearing_split_v2_poly",
        "n_distinct_caller_gt15deg": len(dist_nll),
        "n_same_sector_le10deg": len(same_nll),
        "distinct_caller_nll_median_ci95": list(bootstrap_median_ci(dist_nll, n_boot=400, seed=42)),
        "same_sector_nll_median_ci95": list(bootstrap_median_ci(same_nll, n_boot=400, seed=43)),
        "mann_whitney_p": mwu_p,
        "separates_exchange_vs_solo": bool(mwu_p is not None and mwu_p < 0.05),
    }
    return g3, g4


# ---------------------------------------------------------------------------
# Gate 1 & Gate 5 Re-Check for v2_poly (Harmonic + Polyphonic)
# ---------------------------------------------------------------------------

def run_v2_poly_gate1_gate5_recheck(
    multisite_crops: Sequence[Dict[str, Any]],
    ow_utility_crops: Sequence[Dict[str, Any]],
    reef_wavs: Sequence[str],
    out_json: str,
) -> Dict[str, Any]:
    t0 = time.time()
    tmp_ms = out_json + ".ms.jsonl"
    _drv14.write_jsonl(tmp_ms, multisite_crops)
    ms_items = _g15.load_manifest_dataset(tmp_ms, max_events=320)

    tmp_ut = out_json + ".ut.jsonl"
    _drv14.write_jsonl(tmp_ut, ow_utility_crops)
    ut_items = _g15.load_manifest_dataset(tmp_ut, max_events=160)

    def _v2_poly_vec(it: Dict[str, Any]) -> np.ndarray:
        hb, h_info = extract_harmonic_bin(ev=it["ev"], wave=it["iso_wave"], fs=it["fs"])
        tok = encode_v2_token(it["ev"], dt_s=0.5, wave=it["iso_wave"], fs=it["fs"], harm_bin=hb)
        h_idx = {"H0": 0.0, "H1": 0.33, "H2": 0.67, "H3": 1.0}.get(hb, 0.0)
        return np.concatenate([
            np.asarray(tok.feature_vec, dtype=np.float64),
            np.asarray([h_idx, float(h_info.get("e2_e1", 0.0)), float(h_info.get("e3_e1", 0.0))], dtype=np.float64),
        ])

    sites = [it["site_id"] for it in ms_items]
    ut_lbls = [it["motif_label"] for it in ut_items]

    X_pcen_ms = np.stack([extract_fair_raw_pcen_embedding(it["x_raw_pad"], it["fs"], it["t0"], it["t1"], it["x_start_s"], 48000.0) for it in ms_items])
    X_v2_ms = np.stack([np.asarray(encode_v2_token(it["ev"], dt_s=0.5).feature_vec, dtype=np.float64) for it in ms_items])
    X_v2p_ms = np.stack([_v2_poly_vec(it) for it in ms_items])

    X_pcen_ut = np.stack([extract_fair_raw_pcen_embedding(it["x_raw_pad"], it["fs"], it["t0"], it["t1"], it["x_start_s"], 48000.0) for it in ut_items])
    X_v2_ut = np.stack([np.asarray(encode_v2_token(it["ev"], dt_s=0.5).feature_vec, dtype=np.float64) for it in ut_items])
    X_v2p_ut = np.stack([_v2_poly_vec(it) for it in ut_items])

    g1 = {
        "n_multisite": len(ms_items),
        "n_sites": len(set(sites)),
        "n_openwhistle_utility": len(ut_items),
        "fair_raw_pcen": {
            "site_probe": _g15.evaluate_frozen_probes(X_pcen_ms, sites, 5, 42),
            "bio_utility_openwhistle": _g15.evaluate_frozen_probes(X_pcen_ut, ut_lbls, 5, 42),
        },
        "wave_token_v2_fsq": {
            "site_probe": _g15.evaluate_frozen_probes(X_v2_ms, sites, 5, 42),
            "bio_utility_openwhistle": _g15.evaluate_frozen_probes(X_v2_ut, ut_lbls, 5, 42),
        },
        "wave_token_v2_poly_harmonic": {
            "site_probe": _g15.evaluate_frozen_probes(X_v2p_ms, sites, 5, 42),
            "bio_utility_openwhistle": _g15.evaluate_frozen_probes(X_v2p_ut, ut_lbls, 5, 42),
        },
    }

    # Gate 5 (+3 dB real SanctSound reef + 175 Hz boat, n >= 200)
    rng = np.random.default_rng(8504)
    reef_bufs = [sf.read(rp, dtype="float64", always_2d=True)[0][:, 0] for rp in reef_wavs if os.path.exists(rp)]
    real_reef = np.concatenate(reef_bufs) if reef_bufs else None
    pool = list(ms_items) + list(ut_items)
    clutter_gain = 10.0 ** (3.0 / 20.0)
    v2_ex = v2_near = harm_ex = n_val = 0
    v2_cos: List[float] = []
    for i in range(220):
        it = pool[i % len(pool)]
        fs = 48000.0
        sig = resample_audio(it["iso_wave"], it["fs"], fs)
        if sig.size < int(0.06 * fs):
            continue
        sig /= float(np.sqrt(np.mean(sig ** 2)) + 1e-12)
        pad_n = int(0.20 * fs)
        n_tot = sig.size + 2 * pad_n
        x_c = rng.normal(0.0, 0.05, n_tot)
        x_c[pad_n : pad_n + sig.size] += sig
        t_v = np.arange(n_tot) / fs
        boat = 0.6 * np.sin(2 * math.pi * 175.0 * t_v) + 0.3 * np.sin(2 * math.pi * 350.0 * t_v)
        if real_reef is not None and real_reef.size > n_tot + 10:
            st = int(rng.integers(0, real_reef.size - n_tot))
            rf = real_reef[st : st + n_tot].copy()
            rf /= float(np.sqrt(np.mean(rf ** 2)) + 1e-12)
            cl = rf + 0.7 * boat
        else:
            cl = _g15._make_reef_boat_clutter(n_tot, fs, rng)
        cl /= float(np.sqrt(np.mean(cl ** 2)) + 1e-12)
        x_n = wac.peel_clicks((x_c + clutter_gain * cl)[None, :], fs)[0]
        f_lo = max(400.0, float(it["ev"].get("f_min", 2000.0)) - 500.0)
        f_hi = min(0.45 * fs, float(it["ev"].get("f_max", 18000.0)) + 500.0)
        ev_c = wac.verify_event(x_c[None, :], fs, 0.20, 0.20 + sig.size / fs, f_lo, f_hi, x_start_s=0.0, return_wave=True, mask_gap_occlusions=True)
        ev_n = wac.verify_event(x_n, fs, 0.20, 0.20 + sig.size / fs, f_lo, f_hi, x_start_s=0.0, return_wave=True, mask_gap_occlusions=True)
        sc = ev_c.pop("s_tonal", None)
        sn = ev_n.pop("s_tonal", None)
        ev_c.pop("s_pulse", None)
        ev_n.pop("s_pulse", None)
        if ev_c.get("physics_class") != "tonal":
            continue
        n_val += 1
        hc, _ = extract_harmonic_bin(ev=ev_c, wave=sc[0] if sc is not None and sc.size >= 32 else sig, fs=fs)
        hn, _ = extract_harmonic_bin(ev=ev_n, wave=sn[0] if sn is not None and sn.size >= 32 else sig, fs=fs)
        tc = encode_v2_token(ev_c, dt_s=0.6, harm_bin=hc)
        tn = encode_v2_token(ev_n, dt_s=0.6, harm_bin=hn)
        v2_ex += int(tc.to_string() == tn.to_string())
        v2_near += int(v2_nearest_match(tc, tn, max_shape_l1=1))
        harm_ex += int(hc == hn)
        v2_cos.append(_g15._cosine_sim(np.asarray(tc.feature_vec), np.asarray(tn.feature_vec)))

    g5 = {
        "clutter_source": "real_noaa_sanctsound_reef_plus_175hz_boat" if real_reef is not None else "synthetic_reef_boat",
        "n_events_evaluated": n_val,
        "v2_exact_match_rate": round(v2_ex / max(n_val, 1), 4),
        "v2_nearest_fsq_match_rate": round(v2_near / max(n_val, 1), 4),
        "harm_bin_exact_match_rate": round(harm_ex / max(n_val, 1), 4),
        "v2_mean_feature_cos": round(float(np.mean(v2_cos)) if v2_cos else 0.0, 4),
        "passed": bool((v2_near / max(n_val, 1)) >= 0.90),
    }
    res = {"schema": "wave_audit_v8_pass4_gate1_gate5_poly_v1", "gate1_poly_recheck": g1, "gate5_poly_clutter": g5, "runtime_s": round(time.time() - t0, 2)}
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=2)
    return res


# ---------------------------------------------------------------------------
# Main Pass 4 Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="WAVE-AUDIT v8 Pass 4: Polyphonic v2_poly + Scaling Law")
    parser.add_argument("--proposer-ckpt", type=str, default="/content/wave_audit_proposer_v6_open.pt")
    parser.add_argument("--sealed-zip", type=str, default="/content/sealed_eval_bundle.zip")
    parser.add_argument("--work-dir", type=str, default="/content/wave_v8_work_p4")
    parser.add_argument("--out-results-dir", type=str, default="/content/wave_v8_results_pass4")
    parser.add_argument("--weights-open-dir", type=str, default="/content/weights_v8_open")
    parser.add_argument("--weights-research-dir", type=str, default="/content/weights_v8_research")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    t_all = time.time()
    for d in (args.work_dir, args.out_results_dir, args.weights_open_dir, args.weights_research_dir):
        os.makedirs(d, exist_ok=True)

    sealed_dir = os.path.join(args.work_dir, "sealed_eval")
    os.makedirs(sealed_dir, exist_ok=True)
    with zipfile.ZipFile(args.sealed_zip, "r") as zf:
        zf.extractall(sealed_dir)
    amb002_events = _drv14.read_jsonl(os.path.join(sealed_dir, "ambracia_002_sealed.jsonl"))
    min2_wav = os.path.join(sealed_dir, "min2_quiet_115_145s.wav")
    min5_wav = os.path.join(sealed_dir, "min5_boat_295_325s.wav")

    proposer = NeuralWhistleProposer(checkpoint_path=args.proposer_ckpt, device=DEVICE, prob_thresh=0.38, min_dur_s=0.05)

    # 1. Harvest 150k+ real events with v2_poly enrichment
    harvest = harvest_pass4_scaled(args.work_dir, proposer)
    with open(os.path.join(args.out_results_dir, "v8_pass4_harvest_manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(harvest["harvest_log"], fh, indent=2)

    # 2. Gate 1 & Gate 5 v2_poly Re-Check
    amb002_crops = _drv14.read_jsonl(os.path.join(sealed_dir, "ambracia_002_crops_manifest.jsonl"))
    for c in amb002_crops:
        c["wav_path"] = os.path.join(sealed_dir, c["rel_wav"])
    g15_poly = run_v2_poly_gate1_gate5_recheck(
        multisite_crops=list(amb002_crops) + list(harvest["multisite_crops"]),
        ow_utility_crops=harvest["ow_utility_crops"],
        reef_wavs=harvest["reef_wavs"],
        out_json=os.path.join(args.out_results_dir, "v8_pass4_gate1_gate5_poly_receipt.json"),
    )
    print("\n[P4 GATE1/5 POLY] Done:", json.dumps(g15_poly["gate5_poly_clutter"]), flush=True)

    # 3. Bioacoustic Scaling Law Curve (`10k`, `30k`, `75k`, `full`) for BOTH `v8_open` and `v8_research`
    loso_raw = []
    for fp in harvest["loso_eval_files"]:
        loso_raw.extend(_drv14.read_jsonl(fp))
    loso_eval_seqs = chunk_poly_encounters(loso_raw, max_len=128, min_len=8)

    scaling_law: Dict[str, Any] = {"loso_site": "Garraf_2024", "tracks": {}}
    full_models_eval: Dict[str, Any] = {}

    for track, train_files, ckpt_dir in (
        ("open", harvest["open_train_files"], args.weights_open_dir),
        ("research", harvest["research_train_files"], args.weights_research_dir),
    ):
        all_seqs: List[List[Dict[str, Any]]] = []
        corp_counts: Counter = Counter()
        for fp in train_files:
            recs = _drv14.read_jsonl(fp)
            for r in recs:
                _g234.enforce_track_split_policy(
                    path_or_uri=fp, corpus=str(r.get("corpus", "")), license_str=str(r.get("license", "")),
                    track=track, eval_only=False, held_out_sites=("Garraf_2024",),
                )
                corp_counts[str(r.get("corpus", "unknown"))] += 1
            all_seqs.extend(chunk_poly_encounters(recs, max_len=128, min_len=8))

        tot_ev = sum(len(s) for s in all_seqs)
        print(f"\n=== PASS 4 SCALING LAW ({track.upper()}): {len(all_seqs)} encounters, {tot_ev} real v2_poly events ===", flush=True)
        scale_points: List[Dict[str, Any]] = []
        cfg_poly_3m = WaveGPTConfig.from_preset("compact_3m", stream_mode="v2_poly", max_seq_len=512)

        for tag, tgt_ev, preset_run, save_ckpt in (
            ("10k", 10_000, "compact_3m", False),
            ("30k", 30_000, "compact_3m", False),
            ("75k", 75_000, "compact_3m", False),
            ("full_compact_3m", tot_ev, "compact_3m", True),
            ("full_base_12m", tot_ev, "base_12m", True),
        ):
            sub_seqs = _subsample_stratified_encounters(all_seqs, tgt_ev, seed=42)
            n_ev_sub = sum(len(s) for s in sub_seqs)
            t_s = time.time()
            mdl, tr_info = train_wavegpt_v2_poly(
                sub_seqs, preset=preset_run, epochs=args.epochs, batch_size=16, lr=1e-3, device=DEVICE, seed=42
            )
            # Fit 6 nulls once per scale point (reuse full nulls for full_base_12m)
            if tag == "full_base_12m" and "full_nulls" in locals():
                nulls = full_nulls
            else:
                nulls = fit_v2_poly_nulls(sub_seqs, mdl.cfg, hmm_max_seqs=160, seed=42)
                if tag == "full_compact_3m":
                    full_nulls = nulls
            g2 = eval_v2_poly_gate2(mdl, nulls, loso_eval_seqs, device=DEVICE, n_boot=500, seed=42)

            pt_entry = {
                "scale_tag": tag,
                "preset": preset_run,
                "n_train_events": n_ev_sub,
                "n_train_sequences": len(sub_seqs),
                "n_params": tr_info["n_params"],
                "wave_gpt_v2_poly_nll": g2["mean_nll_nats"]["wave_gpt_v2_poly"],
                "wave_gpt_v2_core_10f_nll": g2["mean_nll_nats"]["wave_gpt_v2_core_10f"],
                "hmm_nll": g2["mean_nll_nats"]["latent_state_hmm"],
                "markov_1_nll": g2["mean_nll_nats"]["markov_1"],
                "delta_vs_hmm_overall": g2["delta_nll_vs_nulls_overall"]["latent_state_hmm"],
                "delta_vs_hmm_self_bout": g2["delta_nll_vs_nulls_self_bout"]["latent_state_hmm"],
                "delta_vs_hmm_cross_motif": g2["delta_nll_vs_nulls_cross_motif"]["latent_state_hmm"],
                "delta_vs_shuffle_cross_motif": g2["delta_nll_vs_nulls_cross_motif"]["within_minute_shuffle"],
                "beats_all_nulls_overall": g2["beats_all_nulls_overall"],
                "beats_all_nulls_self_bout": g2["beats_all_nulls_self_bout"],
                "beats_all_nulls_cross_motif": g2["beats_all_nulls_cross_motif"],
                "runtime_s": round(time.time() - t_s, 2),
            }
            scale_points.append(pt_entry)
            print(
                f"  [{track}/{tag} n={n_ev_sub}] v2_poly={pt_entry['wave_gpt_v2_poly_nll']} vs HMM={pt_entry['hmm_nll']} "
                f"(d_ov={pt_entry['delta_vs_hmm_overall']['delta_mean_nats']:+.4f}, "
                f"d_xm={pt_entry['delta_vs_hmm_cross_motif']['delta_mean_nats']:+.4f}, "
                f"xm_all6={pt_entry['beats_all_nulls_cross_motif']})",
                flush=True,
            )

            if save_ckpt:
                model_family = f"v8_{track}_poly"
                lic_tier = _prep.LICENSE_TIER_OPEN if track == "open" else _prep.LICENSE_TIER_RESEARCH
                ckpt_p = os.path.join(ckpt_dir, f"wave_gpt_v8_{track}_poly_{preset_run}.pt")
                torch.save(
                    {
                        "model_family": model_family,
                        "track": track,
                        "preset": preset_run,
                        "license_tier": lic_tier,
                        "config": mdl.cfg.to_dict(),
                        "state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()},
                    },
                    ckpt_p,
                )
                g3, g4 = eval_v2_poly_gate3_and_gate4(mdl, amb002_events, proposer, min2_wav, min5_wav, device=DEVICE)
                full_models_eval[f"{track}_{preset_run}"] = {
                    "checkpoint_path": ckpt_p,
                    "training": tr_info,
                    "gate2": g2,
                    "gate3_002": g3,
                    "gate4_002": g4,
                }
            del mdl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        scaling_law["tracks"][track] = {
            "total_train_events": tot_ev,
            "corpus_events": dict(corp_counts),
            "points": scale_points,
        }

    with open(os.path.join(args.out_results_dir, "v8_pass4_scaling_law.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(scaling_law, fh, indent=2)

    # 4. In-domain Multi-Species Choir Controls (Megaptera & Orcinus on v2_poly)
    choir_controls: Dict[str, Any] = {}
    for cname in ("Megaptera_Humpback", "DORI_SRKW"):
        cinfo = harvest["harvest_log"]["controls"].get(cname)
        if cinfo and os.path.exists(cinfo["jsonl"]):
            crecs = _drv14.read_jsonl(cinfo["jsonl"])
            cseqs = chunk_poly_encounters(crecs, max_len=96, min_len=8)
            if len(cseqs) >= 5:
                n_ev_c = max(2, len(cseqs) // 5)
                tr_c, ev_c = cseqs[:-n_ev_c], cseqs[-n_ev_c:]
                mdl_c, tr_i = train_wavegpt_v2_poly(tr_c, preset="compact_3m", epochs=25, batch_size=8, lr=1e-3, device=DEVICE, seed=42)
                nulls_c = fit_v2_poly_nulls(tr_c, mdl_c.cfg, hmm_max_seqs=120, seed=42)
                g2_c = eval_v2_poly_gate2(mdl_c, nulls_c, ev_c, device=DEVICE, n_boot=400, seed=42)
                choir_controls[cname] = {"n_total_events": len(crecs), "training": tr_i, "gate2": g2_c}
                print(
                    f"\n[P4 CHOIR {cname}] n={len(crecs)} | v2_poly={g2_c['mean_nll_nats']['wave_gpt_v2_poly']} "
                    f"vs HMM={g2_c['mean_nll_nats']['latent_state_hmm']} | ov_all6={g2_c['beats_all_nulls_overall']}",
                    flush=True,
                )
                del mdl_c
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    with open(os.path.join(args.out_results_dir, "v8_pass4_choir_controls.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(choir_controls, fh, indent=2)

    master = {
        "schema": "wave_audit_v8_pass4_master_summary_v1",
        "device": DEVICE,
        "total_runtime_s": round(time.time() - t_all, 2),
        "harvest_log": harvest["harvest_log"],
        "gate1_gate5_poly": g15_poly,
        "scaling_law": scaling_law,
        "full_models_gate3_gate4": {
            k: {"gate3_002": v["gate3_002"], "gate4_002": v["gate4_002"]} for k, v in full_models_eval.items()
        },
        "choir_controls_summary": {
            k: {
                "n_total_events": v["n_total_events"],
                "mean_nll_nats": v["gate2"]["mean_nll_nats"],
                "beats_all_nulls_overall": v["gate2"]["beats_all_nulls_overall"],
                "beats_all_nulls_cross_motif": v["gate2"]["beats_all_nulls_cross_motif"],
            }
            for k, v in choir_controls.items()
        },
    }
    with open(os.path.join(args.out_results_dir, "v8_pass4_master_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(master, fh, indent=2)
    print("\n[PASS 4 ALL DONE] Master summary saved!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
