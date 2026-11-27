"""Unit & integration tests for WAVE-Token v2, Gate 1 resampled PCEN baseline,
v8 split/license policy enforcement, streaming JSONL extraction, and Gate 5 clutter stability.

Compatible with both `python -m unittest` and `pytest`.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
from scipy import signal

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from wave_audit.wave_token_v2 import (
    HARM_BIN_LABELS,
    OVERLAP_MS_LABELS,
    VOICE_SLOT_LABELS,
    WaveTokenV2,
    assign_polyphonic_voice_slots,
    decode_v2_to_wave,
    dequantize_overlap_ms,
    encode_v1_token,
    encode_v2_token,
    extract_fair_raw_pcen_embedding,
    extract_harmonic_bin,
    fsq_shape_l1_distance,
    parse_v2_token,
    quantize_overlap_ms,
    render_polyphonic_sequence,
    track_click_trains_and_buzzes,
    v2_nearest_match,
)

# Load 11_wave_token_dataset_prep.py dynamically (filename starts with digit)
_PREP_PATH = os.path.join(_PROJ_ROOT, "wave_audit", "colab_audits", "11_wave_token_dataset_prep.py")
_SPEC = importlib.util.spec_from_file_location("wave_token_dataset_prep_v8", _PREP_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prep_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prep_mod)


class TestWaveTokenV2SchemaAndInvariances(unittest.TestCase):
    def test_fsq_shift_invariance_across_octaves(self) -> None:
        """Scaling contour frequency f0(t) -> c * f0(t) must preserve SHAPE_FSQ_1..4
        identically while shifting only LOG_F0_MED.
        """
        t = np.linspace(0.0, 0.45, 45)
        u = t / 0.45
        f_base = 6000.0 + 2400.0 * np.sin(math.pi * u) + 900.0 * np.cos(2.0 * math.pi * u)

        tokens = []
        for mult in (0.5, 1.0, 1.75, 2.5):
            f_scaled = f_base * mult
            ev = {
                "physics_class": "tonal",
                "dur_s": 0.45,
                "f_min": float(np.min(f_scaled)),
                "f_median": float(np.median(f_scaled)),
                "f_max": float(np.max(f_scaled)),
                "contour_t": t.tolist(),
                "contour_f": f_scaled.tolist(),
                "best_k_harmonics": 2,
                "biphonic_detected": False,
            }
            tokens.append(encode_v2_token(ev, dt_s=0.4))

        ref_shape = tokens[0].shape_fsq
        for tok in tokens[1:]:
            self.assertEqual(tok.shape_fsq, ref_shape, "SHAPE_FSQ must be strictly shift-invariant")
        # Absolute pitch register must differ across 0.5x vs 2.5x
        self.assertNotEqual(tokens[0].log_f0_med, tokens[-1].log_f0_med)

    def test_tonal_f_rep_masked_to_r0_and_no_guild_token(self) -> None:
        """Fix for v7 Ambracia_002 bug: tonal whistles with spurious f_rep_hz=985.0 MUST
        mask f_rep to R0 and NEVER include GUILD/SONGBI/DELPHI in the token string.
        """
        t = np.linspace(0.0, 0.20, 20)
        f = np.linspace(4000.0, 7200.0, 20)
        ev_tonal_spurious = {
            "physics_class": "tonal",
            "dur_s": 0.20,
            "f_min": 4000.0,
            "f_median": 5600.0,
            "f_max": 7200.0,
            "f_rep_hz": 985.0,  # Spurious background shrimp/click autocorrelation!
            "contour_t": t.tolist(),
            "contour_f": f.tolist(),
            "best_k_harmonics": 2,
            "biphonic_detected": False,
        }
        tok = encode_v2_token(ev_tonal_spurious, dt_s=0.5)
        s = tok.to_string()
        parts = s.strip("<>").split("|")
        self.assertEqual(len(parts), 7)
        self.assertTrue(tok.timbre_pulse.startswith("R0_"), f"Expected R0 masking on tonal, got {tok.timbre_pulse}")
        # Continuous vector slot 9 is effective f_rep -> must be 0.0 for tonal!
        self.assertEqual(tok.feature_vec[9], 0.0)
        for forbidden in ("SONGBI", "DELPHI", "GUILD", "R_HI"):
            self.assertNotIn(forbidden, s)

        # Conversely, periodic_pulse MUST preserve f_rep!
        ev_pulse = dict(ev_tonal_spurious, physics_class="periodic_pulse", f_rep_hz=520.0)
        tok_p = encode_v2_token(ev_pulse, dt_s=0.5)
        self.assertEqual(tok_p.cls_phys, "PUL")
        self.assertTrue(tok_p.timbre_pulse.startswith("R_HI_"))
        self.assertGreater(tok_p.feature_vec[9], 0.5)

    def test_overlap_flag_and_parse_roundtrip(self) -> None:
        ev = {"physics_class": "tonal", "dur_s": 0.3, "f_median": 9000.0, "f_min": 7500.0, "f_max": 11500.0}
        tok_ov = encode_v2_token(ev, dt_s=-0.12)
        self.assertEqual(tok_ov.timing_bin, "OVL")
        self.assertEqual(tok_ov.overlap_flag, "OV1")
        parsed = parse_v2_token(tok_ov.to_string())
        self.assertEqual(parsed["cls_phys"], "TON")
        self.assertEqual(parsed["overlap_flag"], "OV1")
        self.assertEqual(parsed["shape_fsq"], tok_ov.shape_fsq)


class TestWaveTokenV2SynthesisAndGate1Baseline(unittest.TestCase):
    def test_decode_v2_to_wave_deterministic_and_high_contour_corr(self) -> None:
        """Deterministic C^2 spline synthesis must be bit-identical across calls and
        faithfully reproduce the input contour shape (r > 0.85) across tonal, pulse, and impulse.
        """
        t = np.linspace(0.0, 0.40, 40)
        u = t / 0.40
        f_orig = 8000.0 + 3200.0 * np.sin(math.pi * u) + 1200.0 * (u - 0.5)
        ev = {
            "physics_class": "tonal",
            "dur_s": 0.40,
            "f_min": float(np.min(f_orig)),
            "f_median": float(np.median(f_orig)),
            "f_max": float(np.max(f_orig)),
            "contour_t": t.tolist(),
            "contour_f": f_orig.tolist(),
            "best_k_harmonics": 2,
        }
        tok = encode_v2_token(ev, dt_s=0.3)
        w1, meta1 = decode_v2_to_wave(tok, fs=96000.0, override_f_med_hz=ev["f_median"], override_dur_s=0.40)
        w2, _ = decode_v2_to_wave(tok.to_string(), fs=96000.0, override_f_med_hz=ev["f_median"], override_dur_s=0.40)

        self.assertTrue(np.allclose(w1, w2, atol=0.0), "decode_v2_to_wave must be strictly deterministic")
        self.assertTrue(np.all(np.isfinite(w1)))
        self.assertGreater(float(np.max(np.abs(w1))), 0.5)

        f_orig_64 = np.interp(np.linspace(0, 1, 64), u, f_orig)
        f_rec_64 = np.interp(np.linspace(0, 1, 64), np.linspace(0, 1, meta1["f0_t"].size), meta1["f0_t"])
        corr = float(np.corrcoef(f_orig_64, f_rec_64)[0, 1])
        self.assertGreater(corr, 0.88, f"Expected high C^2 spline round-trip contour correlation, got {corr:.4f}")

        # Verify periodic_pulse and impulse synthesis also succeed cleanly
        for pcls, frep in (("periodic_pulse", 220.0), ("impulse", None)):
            ev_other = dict(ev, physics_class=pcls, f_rep_hz=frep)
            tok_o = encode_v2_token(ev_other, dt_s=0.2)
            wo, _ = decode_v2_to_wave(tok_o, fs=96000.0)
            self.assertTrue(np.all(np.isfinite(wo)))
            self.assertGreater(wo.size, 32)

    def test_fair_gate1_pcen_invariant_across_sample_rates_and_padding(self) -> None:
        """Identical physical whistle at 48 kHz, 192 kHz, and 250 kHz with totally different
        ambient padding outside [t0, t1] must yield near-identical resampled PCEN embeddings!
        """
        embs = {}
        dur = 0.32
        t0_pad = 0.25
        for fs_in, pad_freq in ((48000.0, 220.0), (192000.0, 1400.0), (250000.0, 3100.0)):
            n_call = int(round(dur * fs_in))
            t_c = np.arange(n_call, dtype=np.float64) / fs_in
            f_c = 7000.0 + 3500.0 * np.sin(math.pi * t_c / dur)
            call = signal.windows.tukey(n_call, 0.15) * np.sin(2.0 * math.pi * np.cumsum(f_c) / fs_in)

            n_pad = int(round(t0_pad * fs_in))
            x = np.zeros(n_call + 2 * n_pad, dtype=np.float64)
            # Inject loud site-specific noise ONLY in the ambient padding outside [t0, t1]
            t_pad = np.arange(n_pad, dtype=np.float64) / fs_in
            x[:n_pad] = 3.0 * np.sin(2.0 * math.pi * pad_freq * t_pad)
            x[n_pad + n_call:] = 3.0 * np.cos(2.0 * math.pi * (pad_freq * 1.5) * t_pad)
            x[n_pad:n_pad + n_call] = call

            embs[int(fs_in)] = extract_fair_raw_pcen_embedding(
                x, fs_in=fs_in, t0=t0_pad, t1=t0_pad + dur, x_start_s=0.0, target_fs=48000.0
            )
            self.assertEqual(embs[int(fs_in)].shape, (64,))

        def cos(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))

        c_48_192 = cos(embs[48000], embs[192000])
        c_48_250 = cos(embs[48000], embs[250000])
        c_192_250 = cos(embs[192000], embs[250000])
        self.assertGreater(c_48_192, 0.96, f"48k vs 192k PCEN cosine too low: {c_48_192:.4f}")
        self.assertGreater(c_48_250, 0.96, f"48k vs 250k PCEN cosine too low: {c_48_250:.4f}")
        self.assertGreater(c_192_250, 0.98, f"192k vs 250k PCEN cosine too low: {c_192_250:.4f}")


class TestV8SplitPolicyAndStreaming(unittest.TestCase):
    def test_enforce_v8_split_policy_blocks_restricted_and_sealed_sources(self) -> None:
        blocked_cases = [
            ("/data/Ambracia_001/001.wav", "ambracia", "private"),
            ("/data/Ambracia_002/002.wav", "ambracia", "private"),
            ("gs://noaa-passive-bioacoustic/dclde/2011/palmyra092007fs192-070924-205305.wav", "dclde_2011", "research-only"),
            ("/corpora/watkins/tursiops_01.wav", "watkins", "non-commercial"),
            ("s3://archive-orcasound-net/rpi_orcasound_lab/hls/1234.ts", "orcasound_raw", "CC-BY-NC-SA-4.0"),
            ("/corpora/custom/clip.wav", "custom", "CC-BY-NC-4.0"),
        ]
        for path, corpus, lic in blocked_cases:
            with self.assertRaises(prep_mod.SplitPolicyViolation, msg=f"Should block {path}"):
                prep_mod.enforce_v8_split_policy(path, corpus=corpus, license_str=lic, eval_only=False)

        # Explicit --eval-only must permit sealed eval sources and mark split='sealed_eval'
        ev_meta = prep_mod.enforce_v8_split_policy(
            "/data/Ambracia_002/002.wav", corpus="ambracia", license_str="private", eval_only=True
        )
        self.assertEqual(ev_meta["split"], "sealed_eval")
        self.assertFalse(ev_meta["apache2_clean"])

        # Permissive Apache-2.0-compatible corpora must pass pretraining check
        allowed_cases = [
            ("gs://noaa-passive-bioacoustic/sanctsound/audio/gr01/file.flac", "sanctsound", "Public Domain"),
            ("/data/garraf_2024/clip01.wav", "garraf_2024", "CC-BY-4.0"),
            ("/data/dinardo2023/clip01.wav", "dinardo2023", "CC-BY-4.0"),
            ("/data/openwhistle/w001.wav", "openwhistle", "CC-BY-4.0"),
        ]
        for path, corpus, lic in allowed_cases:
            res = prep_mod.enforce_v8_split_policy(path, corpus=corpus, license_str=lic, eval_only=False)
            self.assertEqual(res["split"], "train")
            self.assertTrue(res["apache2_clean"])

        # LOSO held-out site block
        with self.assertRaises(prep_mod.SplitPolicyViolation):
            prep_mod.enforce_v8_split_policy(
                "/data/garraf_2024/clip01.wav",
                corpus="garraf_2024",
                license_str="CC-BY-4.0",
                eval_only=False,
                held_out_sites=("garraf",),
            )

    def test_openwhistle_downweighting_cap(self) -> None:
        counts = {
            "openwhistle": 180_000,
            "sanctsound": 25_000,
            "garraf_2024": 8_000,
            "dinardo2023": 12_000,
        }
        w = prep_mod.compute_corpus_sampling_weights(counts, temperature=0.5, openwhistle_max_share=0.15)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        self.assertLessEqual(w["openwhistle"], 0.150001)
        self.assertGreater(w["sanctsound"], w["openwhistle"])

    def test_streaming_jsonl_extractor_discards_empty_chunks_and_emits_v2(self) -> None:
        """Stream a 2-chunk WAV (chunk 1 = pure silence, chunk 2 = synthetic dolphin whistle)
        and verify empty chunk is discarded by pre-gate while active chunk yields valid JSONL.
        """
        fs = 48000.0
        n_sil = int(round(3.0 * fs))
        n_act = int(round(3.0 * fs))
        rng = np.random.default_rng(123)
        x = np.zeros(n_sil + n_act, dtype=np.float64)
        # Active chunk: 0.35 s clear FM sweep whistle at t = 4.0 s
        dur = 0.35
        n_w = int(round(dur * fs))
        t_w = np.arange(n_w, dtype=np.float64) / fs
        f_w = 6000.0 + 4000.0 * np.sin(math.pi * t_w / dur)
        whistle = 0.7 * signal.windows.tukey(n_w, 0.15) * np.sin(2.0 * math.pi * np.cumsum(f_w) / fs)
        x[n_sil:] = rng.normal(0.0, 0.015, n_act)
        i0 = n_sil + int(round(1.0 * fs))
        x[i0:i0 + n_w] += whistle

        with tempfile.TemporaryDirectory() as tmpd:
            wav_p = os.path.join(tmpd, "synthetic_stream.wav")
            jsonl_p = os.path.join(tmpd, "out.jsonl")
            sf.write(wav_p, x.astype(np.float32), int(fs))

            stats = prep_mod.stream_extract_wav_to_jsonl(
                wav_path=wav_p,
                out_jsonl_path=jsonl_p,
                corpus="sanctsound",
                site_id="gr01_sim",
                license_str="Public Domain",
                eval_only=False,
                chunk_s=3.0,
                overlap_s=0.0,
            )
            self.assertEqual(stats["chunks_total"], 2)
            self.assertGreaterEqual(stats["chunks_discarded_by_pregate"], 1)
            self.assertGreaterEqual(stats["events_written"], 1)

            with open(jsonl_p, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertGreaterEqual(len(rows), 1)
            tonal_rows = [parse_v2_token(r["token_v2"]) for r in rows if parse_v2_token(r["token_v2"])["cls_phys"] == "TON"]
            self.assertGreaterEqual(len(tonal_rows), 1, f"Expected >=1 TON token, got: {[r['token_v2'] for r in rows]}")
            self.assertTrue(tonal_rows[0]["timbre_pulse"].startswith("R0_"))
            # Open track purity & stamping
            self.assertEqual(rows[0]["track"], "open")
            self.assertEqual(rows[0]["license_tier"], "apache2_open")
            purity = prep_mod.assert_jsonl_track_purity(jsonl_p, expected_track="open")
            self.assertTrue(purity["pure"])

    def test_dual_track_open_vs_research_segregation(self) -> None:
        """Verify track='research' unlocks DCLDE, Watkins, and raw archive-orcasound-net
        with license_tier='research_non_commercial_only', while STILL hard-blocking
        Ambracia_001/002 and LOSO holdouts unless eval_only=True.
        """
        research_only_sources = [
            ("s3://archive-orcasound-net/rpi_orcasound_lab/hls/1234.ts", "orcasound_raw", "CC-BY-NC-SA-4.0"),
            ("/corpora/watkins/tursiops_01.wav", "watkins", "non-commercial"),
            ("gs://noaa-passive-bioacoustic/dclde/2011/palmyra092007fs192-070924-205305.wav", "dclde_2011", "research-only"),
        ]
        for path, corpus, lic in research_only_sources:
            # Must FAIL in open track
            with self.assertRaises(prep_mod.SplitPolicyViolation):
                prep_mod.enforce_v8_split_policy(path, corpus=corpus, license_str=lic, eval_only=False, track="open")
            # Must PASS in research track with strict non-commercial stamp
            res = prep_mod.enforce_v8_split_policy(path, corpus=corpus, license_str=lic, eval_only=False, track="research")
            self.assertEqual(res["track"], "research")
            self.assertEqual(res["license_tier"], "research_non_commercial_only")
            self.assertFalse(res["apache2_clean"])

        # Ambracia_001/002 and LOSO holdouts MUST remain hard-blocked even in track='research'!
        for sealed in ("/data/Ambracia_001/001.wav", "/data/Ambracia_002/002.wav"):
            with self.assertRaises(prep_mod.SplitPolicyViolation):
                prep_mod.enforce_v8_split_policy(sealed, corpus="ambracia", license_str="private", eval_only=False, track="research")
        with self.assertRaises(prep_mod.SplitPolicyViolation):
            prep_mod.enforce_v8_split_policy(
                "/corpora/watkins/site_loso/clip.wav",
                corpus="watkins",
                license_str="non-commercial",
                eval_only=False,
                held_out_sites=("site_loso",),
                track="research",
            )

        # Track purity checker MUST catch research contamination inside an open shard
        with tempfile.TemporaryDirectory() as tmpd:
            mixed_p = os.path.join(tmpd, "mixed.jsonl")
            with open(mixed_p, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"track": "open", "license_tier": "apache2_open", "token_v2": "<TON|T_INIT|F09|D4|S2-2-2-1|R0_H1_B0|OV0>"}) + "\n")
                fh.write(json.dumps({"track": "research", "license_tier": "research_non_commercial_only", "token_v2": "<TON|T1|F09|D4|S2-2-2-1|R0_H1_B0|OV0>"}) + "\n")
            with self.assertRaises(prep_mod.SplitPolicyViolation):
                prep_mod.assert_jsonl_track_purity(mixed_p, expected_track="open")

    def test_click_train_and_terminal_buzz_tracking_and_streaming(self) -> None:
        """Verify search click train (ICI >= 15 ms -> CLK) accelerating into a terminal
        foraging buzz (ICI < 15 ms -> BZZ) is segmented, tokenized, synthesized, and streamed.
        """
        # 1. Pure tracker test: 8 search clicks (ICI = 40 ms) -> 12 buzz clicks (ICI = 6 ms)
        t_search = [0.20 + k * 0.040 for k in range(8)]
        t_buzz = [t_search[-1] + 0.006 * (k + 1) for k in range(12)]
        clicks = [{"t_s": round(t, 6), "snr_mad": 12.0} for t in (t_search + t_buzz)]

        tracked = track_click_trains_and_buzzes(clicks, chunk_offset_s=0.0, buzz_ici_ms=15.0)
        classes = [e["physics_class"] for e in tracked]
        self.assertEqual(classes, ["click_train", "terminal_buzz"], f"Unexpected classes: {tracked}")
        self.assertGreaterEqual(tracked[0]["median_ici_ms"], 15.0)
        self.assertLess(tracked[1]["median_ici_ms"], 15.0)

        tok_clk = encode_v2_token(tracked[0], dt_s=None)
        tok_bzz = encode_v2_token(tracked[1], dt_s=tracked[1]["t0"] - tracked[0]["t1"])
        self.assertEqual(tok_clk.cls_phys, "CLK")
        self.assertEqual(tok_bzz.cls_phys, "BZZ")
        self.assertTrue(tok_clk.timbre_pulse.startswith("R_CLK_"))
        self.assertTrue(tok_bzz.timbre_pulse.startswith("R_BZZ_"))

        # Deterministic synthesis for CLK and BZZ
        w_clk, _ = decode_v2_to_wave(tok_clk, fs=96000.0)
        w_bzz, _ = decode_v2_to_wave(tok_bzz, fs=96000.0)
        self.assertTrue(np.all(np.isfinite(w_clk)) and float(np.max(np.abs(w_clk))) > 0.5)
        self.assertTrue(np.all(np.isfinite(w_bzz)) and float(np.max(np.abs(w_bzz))) > 0.5)

        # 2. End-to-end streaming WAV with whistle + click train + terminal buzz on research track
        fs = 96000.0
        n_tot = int(round(3.0 * fs))
        rng = np.random.default_rng(77)
        x = rng.normal(0.0, 0.01, n_tot)
        # Whistle at 0.30..0.65 s
        dur_w = 0.35
        n_w = int(round(dur_w * fs))
        t_w = np.arange(n_w, dtype=np.float64) / fs
        f_w = 7000.0 + 3500.0 * np.sin(math.pi * t_w / dur_w)
        i_w = int(round(0.30 * fs))
        x[i_w:i_w + n_w] += 0.65 * signal.windows.tukey(n_w, 0.15) * np.sin(2.0 * math.pi * np.cumsum(f_w) / fs)

        # Broadband 25 kHz echolocation clicks: search train (1.20..1.52 s, ICI=40 ms) -> buzz (1.526..1.62 s, ICI=6 ms)
        def _inject_click(buf: np.ndarray, t_c: float, amp: float = 0.9) -> None:
            ic = int(round(t_c * fs))
            hw = int(round(0.0005 * fs))
            a, b = max(0, ic - hw), min(buf.size, ic + hw + 1)
            dt_l = (np.arange(a, b, dtype=np.float64) / fs) - t_c
            buf[a:b] += amp * np.exp(-0.5 * (dt_l / 0.00012) ** 2) * np.cos(2.0 * math.pi * 26000.0 * dt_l)

        for tc in [1.20 + k * 0.040 for k in range(8)]:
            _inject_click(x, tc)
        for tc in [1.48 + 0.006 * (k + 1) for k in range(14)]:
            _inject_click(x, tc)

        with tempfile.TemporaryDirectory() as tmpd:
            wav_p = os.path.join(tmpd, "watkins_foraging_sim.wav")
            jsonl_p = os.path.join(tmpd, "research_out.jsonl")
            sf.write(wav_p, np.clip(x, -0.99, 0.99).astype(np.float32), int(fs))

            stats = prep_mod.stream_extract_wav_to_jsonl(
                wav_path=wav_p,
                out_jsonl_path=jsonl_p,
                corpus="watkins",
                site_id="watkins_sim",
                license_str="non-commercial",
                eval_only=False,
                track="research",
                chunk_s=3.0,
                overlap_s=0.0,
            )
            self.assertEqual(stats["track"], "research")
            self.assertEqual(stats["license_tier"], "research_non_commercial_only")
            purity = prep_mod.assert_jsonl_track_purity(jsonl_p, expected_track="research")
            self.assertTrue(purity["pure"])

            with open(jsonl_p, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            cls_set = {parse_v2_token(r["token_v2"])["cls_phys"] for r in rows}
            self.assertIn("TON", cls_set, f"Missing TON in {cls_set}")
            self.assertIn("CLK", cls_set, f"Missing CLK in {cls_set}")
            self.assertIn("BZZ", cls_set, f"Missing BZZ in {cls_set}")


class TestGate5ClutterStability(unittest.TestCase):
    def test_gate5_plus3db_clutter_v2_beats_v1(self) -> None:
        """Run CPU Gate 5 (+3 dB reef + 175 Hz boat clutter) smoke benchmark and verify
        WAVE-Token v2 achieves strong FSQ stability and outperforms v1 hard bins.
        """
        res = prep_mod.run_local_smoke_gate5(n_events=24, seed=4242)
        self.assertGreaterEqual(res["n_events_evaluated"], 18)
        self.assertGreaterEqual(
            res["v2_nearest_fsq_match_rate"], 0.85,
            f"v2 nearest-FSQ match under +3 dB clutter too low: {res}",
        )
        self.assertGreaterEqual(
            res["v2_mean_feature_cos"], 0.90,
            f"v2 continuous feature cosine under +3 dB clutter too low: {res}",
        )
        self.assertGreaterEqual(
            res["v2_exact_match_rate"], res["v1_exact_match_rate"],
            f"Expected v2 exact match >= v1 exact match: {res}",
        )
        self.assertGreater(res["v2_roundtrip_contour_corr_median"], 0.88)
        self.assertGreater(res["gate1_fair_pcen_cos_48k_vs_192k"], 0.96)
        self.assertGreater(res["gate1_fair_pcen_cos_48k_vs_250k"], 0.96)


class TestPass4HarmonicAndPolyphonic(unittest.TestCase):
    def test_harmonic_bin_extraction_and_multiharmonic_synthesis(self) -> None:
        """Verify H0..H3 harmonic brightness extraction from waves + absent-data H0 default,
        and verify decode_v2_to_wave synthesizes monotonic harmonic richness + optional ocean reverb.
        """
        # Absent wave/harmonics must default cleanly to H0
        hb_empty, stats_empty = extract_harmonic_bin({})
        self.assertEqual(hb_empty, "H0")
        self.assertEqual(stats_empty["e2_e1"], 0.0)
        hb_none, _ = extract_harmonic_bin(None)
        self.assertEqual(hb_none, "H0")

        # Synthesize 4 whistles with increasing harmonic richness at 48 kHz
        fs = 48000.0
        dur = 0.30
        n = int(round(dur * fs))
        t = np.arange(n, dtype=np.float64) / fs
        f0_t = 4500.0 + 1200.0 * np.sin(math.pi * t / dur)
        ph = 2.0 * math.pi * np.cumsum(f0_t) / fs
        env = signal.windows.tukey(n, 0.2)
        ev_base = {
            "physics_class": "tonal",
            "dur_s": dur,
            "f_min": float(np.min(f0_t)),
            "f_median": float(np.median(f0_t)),
            "f_max": float(np.max(f0_t)),
            "contour_t": t[::64].tolist(),
            "contour_f": f0_t[::64].tolist(),
        }

        w_h0 = env * np.sin(ph)
        w_h1 = env * (np.sin(ph) + 0.30 * np.sin(2.0 * ph))
        w_h2 = env * (np.sin(ph) + 0.42 * np.sin(2.0 * ph) + 0.22 * np.sin(3.0 * ph))
        w_h3 = env * (np.sin(ph) + 0.55 * np.sin(2.0 * ph) + 0.38 * np.sin(3.0 * ph))

        b0, r0 = extract_harmonic_bin(ev_base, wave=w_h0, fs=fs)
        b1, r1 = extract_harmonic_bin(ev_base, wave=w_h1, fs=fs)
        b2, r2 = extract_harmonic_bin(ev_base, wave=w_h2, fs=fs)
        b3, r3 = extract_harmonic_bin(ev_base, wave=w_h3, fs=fs)

        self.assertEqual(b0, "H0", f"Expected H0 for pure sine, got {b0} ({r0})")
        self.assertEqual(b1, "H1", f"Expected H1 for mild 2nd harmonic, got {b1} ({r1})")
        self.assertEqual(b2, "H2", f"Expected H2 for bright multi-harmonic, got {b2} ({r2})")
        self.assertEqual(b3, "H3", f"Expected H3 for rich multi-harmonic, got {b3} ({r3})")
        self.assertLess(r0["e2_e1"], r1["e2_e1"])
        self.assertLess(r1["e2_e1"], r2["e2_e1"])
        self.assertLess(r2["e3_e1"], r3["e3_e1"])

        # Biphonic metadata forces H3 even without wave
        b_biph, _ = extract_harmonic_bin({"physics_class": "tonal", "biphonic_detected": True})
        self.assertEqual(b_biph, "H3")

        # Decode synthesis check across H0..H3 (dry default vs add_ocean_reverb=True)
        tok = encode_v2_token(ev_base, dt_s=0.3, wave=w_h2, fs=fs)
        self.assertEqual(tok.harm_bin, "H2")
        # Canonical v2 string MUST remain 7 fields; poly string has 10 fields
        self.assertEqual(len(tok.to_string().strip("<>").split("|")), 7)
        self.assertEqual(len(tok.to_poly_string().strip("<>").split("|")), 10)
        parsed_poly = parse_v2_token(tok.to_poly_string())
        self.assertEqual(parsed_poly["harm_bin"], "H2")
        self.assertTrue(parsed_poly["has_poly_fields"])

        e2_by_bin = {}
        e3_by_bin = {}
        for hb in HARM_BIN_LABELS:
            w_syn, m_syn = decode_v2_to_wave(
                tok, fs=fs, override_f_med_hz=4500.0, override_dur_s=0.30, harm_bin=hb, add_ocean_reverb=False
            )
            self.assertEqual(m_syn["harm_bin"], hb)
            self.assertFalse(m_syn["add_ocean_reverb"])
            # Smooth biological attack/decay edges
            self.assertLess(abs(float(w_syn[0])), 1e-3)
            self.assertLess(abs(float(w_syn[-1])), 1e-3)
            _, ratios = extract_harmonic_bin(ev_base, wave=w_syn, fs=fs, contour_f=m_syn["f0_t"][::64], contour_t=m_syn["t"][::64])
            e2_by_bin[hb] = ratios["e2_e1"]
            e3_by_bin[hb] = ratios["e3_e1"]

        self.assertLess(e2_by_bin["H0"], 0.02)
        self.assertGreater(e2_by_bin["H1"], e2_by_bin["H0"] + 0.03)
        self.assertGreater(e2_by_bin["H2"], e2_by_bin["H1"])
        self.assertGreater(e3_by_bin["H3"], e3_by_bin["H2"])

        # Optional ocean reverb flag adds deterministic underwater tail without clipping
        w_dry, _ = decode_v2_to_wave(tok, fs=fs, override_f_med_hz=4500.0, override_dur_s=0.30, harm_bin="H2", add_ocean_reverb=False)
        w_rev1, m_rev = decode_v2_to_wave(tok, fs=fs, override_f_med_hz=4500.0, override_dur_s=0.30, harm_bin="H2", add_ocean_reverb=True)
        w_rev2, _ = decode_v2_to_wave(tok, fs=fs, override_f_med_hz=4500.0, override_dur_s=0.30, harm_bin="H2", add_ocean_reverb=True)
        self.assertTrue(m_rev["add_ocean_reverb"])
        self.assertGreater(w_rev1.size, w_dry.size)
        self.assertTrue(np.allclose(w_rev1, w_rev2, atol=0.0))
        self.assertLessEqual(float(np.max(np.abs(w_rev1))), 0.90)

    def test_assign_polyphonic_voice_slots_4_voices_and_overlap_bins(self) -> None:
        """4 simultaneously overlapping calls must be assigned non-colliding tracks 0..3,
        quantized overlap bins OM0..OM4, and reuse freed tracks once calls end.
        """
        events = [
            {"id": 0, "t0": 0.00, "t1": 0.60, "dur_s": 0.60, "physics_class": "tonal", "f_median": 5000.0},
            {"id": 1, "t0": 0.10, "t1": 0.55, "dur_s": 0.45, "physics_class": "tonal", "f_median": 7500.0},  # 500 ms ovl -> OM4
            {"id": 2, "t0": 0.25, "t1": 0.70, "dur_s": 0.45, "physics_class": "tonal", "f_median": 10000.0}, # 350 ms ovl -> OM3
            {"id": 3, "t0": 0.58, "t1": 0.95, "dur_s": 0.37, "physics_class": "tonal", "f_median": 12500.0}, # 120 ms ovl -> OM2
            {"id": 4, "t0": 0.62, "t1": 0.90, "dur_s": 0.28, "physics_class": "tonal", "f_median": 6500.0},  # slot 0 freed at 0.60!
            {"id": 5, "t0": 1.20, "t1": 1.50, "dur_s": 0.30, "physics_class": "tonal", "f_median": 8000.0},  # sequential -> OM0, V0
        ]
        assigned = assign_polyphonic_voice_slots(events, max_voices=4)
        self.assertEqual(len(assigned), 6)

        # First 4 events overlap at t=0.58..0.60? Wait: event 1 ends at 0.55, so let's check non-collision strictly!
        for i in range(len(assigned)):
            for j in range(i + 1, len(assigned)):
                a, b = assigned[i], assigned[j]
                if b["t0"] < a["t1"] - 1e-9:
                    self.assertNotEqual(
                        a["voice_slot"],
                        b["voice_slot"],
                        f"Overlapping events {a['id']} and {b['id']} collided on slot {a['voice_slot']}",
                    )

        # Explicit 4-way simultaneous overlap test
        quad = [
            {"id": k, "t0": 0.05 * k, "t1": 0.50 + 0.05 * k, "dur_s": 0.50, "physics_class": "tonal", "f_median": 5000.0 + 2000.0 * k}
            for k in range(4)
        ]
        quad_assigned = assign_polyphonic_voice_slots(quad, max_voices=4)
        self.assertEqual([e["voice_slot"] for e in quad_assigned], [0, 1, 2, 3])
        self.assertEqual(quad_assigned[0]["overlap_ms_bin"], "OM0")
        for e in quad_assigned[1:]:
            self.assertIn(e["overlap_ms_bin"], OVERLAP_MS_LABELS[1:])
            self.assertGreater(e["overlap_ms"], 0.0)

        # Sequential final call must reset cleanly to slot 0 and OM0
        self.assertEqual(assigned[-1]["voice_slot"], 0)
        self.assertEqual(assigned[-1]["overlap_ms_bin"], "OM0")
        self.assertEqual(quantize_overlap_ms(0.0)[0], "OM0")
        self.assertEqual(quantize_overlap_ms(25.0)[0], "OM1")
        self.assertEqual(quantize_overlap_ms(100.0)[0], "OM2")
        self.assertEqual(quantize_overlap_ms(250.0)[0], "OM3")
        self.assertEqual(quantize_overlap_ms(500.0)[0], "OM4")
        self.assertGreater(dequantize_overlap_ms("OM4"), dequantize_overlap_ms("OM1"))

    def test_render_polyphonic_sequence_overlapping_mix_no_clipping(self) -> None:
        """Render 4 simultaneously whistling dolphins and verify true 4-voice spectral overlap
        without digital clipping, both dry and with ocean reverb, plus token-string rendering.
        """
        fs = 48000.0
        freqs_hz = [4500.0, 7000.0, 9500.0, 12000.0]
        events = []
        for k, f0 in enumerate(freqs_hz):
            events.append({
                "physics_class": "tonal",
                "t0": 0.05 * k,
                "t1": 0.45 + 0.05 * k,
                "dur_s": 0.45,
                "f_min": f0,
                "f_median": f0,
                "f_max": f0,
                "harm_bin": HARM_BIN_LABELS[k],
            })
        assigned = assign_polyphonic_voice_slots(events, max_voices=4)

        mix_dry, meta_dry = render_polyphonic_sequence(assigned, fs=fs, add_ocean_reverb=False)
        self.assertTrue(np.all(np.isfinite(mix_dry)))
        self.assertEqual(meta_dry["max_simultaneous_voices"], 4)
        self.assertEqual(meta_dry["voice_slots_used"], [0, 1, 2, 3])
        self.assertLessEqual(float(np.max(np.abs(mix_dry))), 0.901)
        self.assertGreater(float(np.max(np.abs(mix_dry))), 0.5)

        # Inspect spectrum inside the 4-voice overlap window [0.20 s, 0.40 s]: all 4 fundamentals present!
        seg = mix_dry[int(0.20 * fs): int(0.40 * fs)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        fft_f = np.fft.rfftfreq(seg.size, d=1.0 / fs)
        noise_floor = float(np.median(spec)) + 1e-9
        for f0 in freqs_hz:
            band = (fft_f >= f0 - 300.0) & (fft_f <= f0 + 300.0)
            self.assertGreater(float(np.max(spec[band])), 20.0 * noise_floor, f"Missing voice peak near {f0} Hz")

        # Reverb mix also non-clipping and slightly longer
        mix_rev, meta_rev = render_polyphonic_sequence(assigned, fs=fs, add_ocean_reverb=True)
        self.assertTrue(meta_rev["add_ocean_reverb"])
        self.assertGreater(mix_rev.size, mix_dry.size)
        self.assertLessEqual(float(np.max(np.abs(mix_rev))), 0.901)

        # Render directly from v2_poly token strings (without explicit t0) with OV1/OM3 overlap
        poly_toks = [
            "<TON|T_INIT|F08|D4|S2-2-2-1|R0_H1_B0|OV0|H1|V0|OM0>",
            "<TON|OVL|F09|D4|S3-2-2-1|R0_H2_B0|OV1|H2|V1|OM3>",
            "<TON|OVL|F10|D4|S1-3-2-1|R0_H2_B0|OV1|H3|V2|OM2>",
        ]
        mix_tok, meta_tok = render_polyphonic_sequence(poly_toks, fs=fs, add_ocean_reverb=False)
        self.assertGreaterEqual(meta_tok["max_simultaneous_voices"], 2)
        self.assertEqual(meta_tok["voice_slots_used"], [0, 1, 2])
        self.assertLessEqual(float(np.max(np.abs(mix_tok))), 0.901)


if __name__ == "__main__":
    unittest.main(verbosity=2)
