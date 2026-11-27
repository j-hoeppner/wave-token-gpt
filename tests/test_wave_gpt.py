"""Unit & end-to-end CPU tests for WAVE-AUDIT v8:
  - `wave_audit/wave_gpt.py` (RoPE Transformer, continuous log(dt) bias, RawRVQCodec & CleanWaveRVQCodec)
  - `wave_audit/colab_audits/12_wave_v8_gate1_gate5_real.py` (Multi-site Gate 1 & Gate 5)
  - `wave_audit/colab_audits/13_wave_v8_train_and_gates234.py` (Dual-track policy, HMM/Hawkes/Markov/shuffle
    nulls, Minute-5 Noise-Injection Thinning Null, 4-ch bearing split, and end-to-end Gates 1-4 & 6 on CPU)

Compatible with `python -m unittest` and `pytest`.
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
import torch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from wave_audit.wave_gpt import (
    CleanWaveRVQCodec,
    DEFAULT_V2_POLY_VOCAB,
    DEFAULT_V2_VOCAB,
    RawRVQCodec,
    V2_POLY_FACTOR_NAMES,
    WaveGPT,
    WaveGPTConfig,
    load_wave_gpt_checkpoint,
    train_rvq_codec,
)
from wave_audit.wave_token_v2 import encode_v2_token, parse_v2_token


def _load_script(rel_path: str, mod_name: str):
    full_p = os.path.join(_PROJ_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(mod_name, full_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g15_mod = _load_script(os.path.join("wave_audit", "colab_audits", "12_wave_v8_gate1_gate5_real.py"), "v8_g15_test")
g234_mod = _load_script(os.path.join("wave_audit", "colab_audits", "13_wave_v8_train_and_gates234.py"), "v8_g234_test")


class TestWaveGPTArchitecture(unittest.TestCase):
    def test_presets_parameter_counts_and_stream_modes(self) -> None:
        cfg_cpu = WaveGPTConfig.from_preset("cpu", stream_mode="v2")
        m_cpu = WaveGPT(cfg_cpu)
        self.assertLess(m_cpu.count_parameters(), 1_000_000)

        # Pass 3: compact_3m data-matched preset (~2.5M-3.5M params, d_model=192, n_layers=4, n_heads=6, dropout=0.15)
        for mode in ("v2", "v1", "v2b", "raw_rvq"):
            cfg_3m = WaveGPTConfig.from_preset("compact_3m", stream_mode=mode)
            self.assertEqual(cfg_3m.d_model, 192)
            self.assertEqual(cfg_3m.n_layers, 4)
            self.assertEqual(cfg_3m.n_heads, 6)
            self.assertAlmostEqual(cfg_3m.dropout, 0.15)
            n3m = WaveGPT(cfg_3m).count_parameters()
            self.assertGreaterEqual(n3m, 2_500_000, f"compact_3m ({mode}) expected >=2.5M, got {n3m}")
            self.assertLessEqual(n3m, 3_500_000, f"compact_3m ({mode}) expected <=3.5M, got {n3m}")

        cfg_12m = WaveGPTConfig.from_preset("base_12m", stream_mode="v2")
        m_12m = WaveGPT(cfg_12m)
        n12 = m_12m.count_parameters()
        self.assertGreaterEqual(n12, 10_000_000, f"Expected >=10M params, got {n12}")
        self.assertLessEqual(n12, 30_000_000, f"Expected <=30M params, got {n12}")

        cfg_28m = WaveGPTConfig.from_preset("large_28m", stream_mode="v2")
        m_28m = WaveGPT(cfg_28m)
        n28 = m_28m.count_parameters()
        self.assertGreaterEqual(n28, 10_000_000, f"Expected >=10M params, got {n28}")
        self.assertLessEqual(n28, 30_000_000, f"Expected <=30M params, got {n28}")

        # Verify all 4 stream modes run forward + loss cleanly
        for mode in ("v2", "v1", "v2b", "raw_rvq"):
            cfg = WaveGPTConfig.from_preset("cpu", stream_mode=mode)
            mdl = WaveGPT(cfg)
            n_f = len(cfg.factor_vocab_sizes)
            ids = torch.stack(
                [torch.randint(3, max(4, v), (2, 12)) for v in cfg.factor_vocab_sizes], dim=-1
            )
            dts = torch.rand(2, 12) * 2.0
            out = mdl(ids, dt_s=dts, return_hidden=True)
            self.assertEqual(len(out["factor_logits"]), n_f)
            self.assertEqual(tuple(out["hidden"].shape), (2, 12, cfg.d_model))
            loss, metrics = mdl.compute_loss(ids, dt_s=dts, dt_loss_weight=0.1)
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(metrics["nll_nats"], 0.0)

    def test_causal_masking_and_continuous_log_dt_bias(self) -> None:
        torch.manual_seed(7)
        cfg = WaveGPTConfig.from_preset("cpu", stream_mode="v2")
        cfg.dropout = 0.0
        mdl = WaveGPT(cfg).eval()

        ids = torch.stack(
            [torch.randint(3, max(4, v), (1, 10)) for v in cfg.factor_vocab_sizes], dim=-1
        )
        dts = torch.linspace(0.1, 3.0, 10).unsqueeze(0)

        with torch.no_grad():
            out_a = mdl(ids, dt_s=dts, return_hidden=True)
            # Mutate future tokens (t >= 5) -> past logits (t < 5) MUST remain identical!
            ids_mut = ids.clone()
            ids_mut[:, 5:, 0] = 3
            ids_mut[:, 5:, 2] = 4
            out_b = mdl(ids_mut, dt_s=dts, return_hidden=True)
            for la, lb in zip(out_a["factor_logits"], out_b["factor_logits"]):
                max_diff = float(torch.max(torch.abs(la[:, :5, :] - lb[:, :5, :])))
                self.assertLess(max_diff, 1e-5, f"Causal leakage detected: max_diff={max_diff}")

            # Changing inter-call gap dt_s must change hidden states & logits
            dts_far = dts.clone() * 20.0
            out_c = mdl(ids, dt_s=dts_far, return_hidden=True)
            dt_diff = float(torch.mean(torch.abs(out_a["hidden"] - out_c["hidden"])))
            self.assertGreater(dt_diff, 1e-4, "Continuous log(dt) bias had no effect!")

        # Autoregressive generation
        gen_ids, gen_dts = mdl.generate(ids[:, :4, :], prefix_dt_s=dts[:, :4], max_new_events=5)
        self.assertEqual(tuple(gen_ids.shape), (1, 9, len(cfg.factor_vocab_sizes)))
        self.assertEqual(tuple(gen_dts.shape), (1, 9))


class TestRVQCodecs(unittest.TestCase):
    def test_raw_and_clean_rvq_codecs_train_and_encode(self) -> None:
        rng = np.random.default_rng(123)
        fs = 48000.0
        n_samp = 2048
        t = np.arange(n_samp, dtype=np.float64) / fs
        waves = []
        for k in range(16):
            f0 = 4000.0 + 1500.0 * (k % 4)
            w = np.sin(2.0 * math.pi * f0 * t)
            waves.append(w.astype(np.float32))

        for cls in (RawRVQCodec, CleanWaveRVQCodec):
            codec = cls(code_dim=16, n_codebooks=4, codebook_size=32, target_fs=fs, frame_samples=n_samp)
            hist = train_rvq_codec(codec, waves, epochs=4, batch_size=8, lr=3e-3, device="cpu", seed=11)
            self.assertEqual(hist["epochs"], 4)
            self.assertLess(hist["final_loss"], hist["initial_loss"] + 0.05)

            codes, emb = codec.encode_call(waves[0], fs_in=fs, device="cpu")
            self.assertEqual(codes.shape, (4,))
            self.assertEqual(emb.shape, (32,))
            self.assertTrue(np.all(np.isfinite(emb)))


class TestGate2NullModelsAndDecomposition(unittest.TestCase):
    def test_unigram_markov_hmm_hawkes_and_shuffle_nulls(self) -> None:
        rng = np.random.default_rng(99)
        # Deterministic cyclic sequence (0->1->2->0...) with bursty timestamps
        seqs = []
        dt_seqs = []
        for _ in range(8):
            s = np.array([(i % 3) for i in range(45)], dtype=np.int64)
            # Bursty inter-event gaps: 0.08 s inside burst, 2.5 s between bursts
            dts = np.array([0.08 if (i % 5) != 0 else 2.5 for i in range(45)], dtype=np.float64)
            seqs.append(s)
            dt_seqs.append(dts)

        uni = g234_mod.UnigramNull(vocab_size=4).fit(seqs[:6])
        m1 = g234_mod.MarkovNull(vocab_size=4, order=1).fit(seqs[:6])
        m2 = g234_mod.MarkovNull(vocab_size=4, order=2).fit(seqs[:6])
        hmm = g234_mod.LatentStateHMMNull(vocab_size=4, n_states=3, n_iter=15, seed=7).fit(seqs[:6])
        hawk = g234_mod.HawkesRenewalNull(vocab_size=4).fit(seqs[:6], dt_seqs[:6])
        dt_haz = g234_mod.ContinuousDtHazard(tau0_s=0.05).fit(dt_seqs[:6])

        u_nll = float(np.mean(uni.nll_per_step(seqs[6])))
        m1_nll = float(np.mean(m1.nll_per_step(seqs[6])))
        m2_nll = float(np.mean(m2.nll_per_step(seqs[6])))
        hmm_nll = float(np.mean(hmm.nll_per_step(seqs[6])))
        hawk_sym, hawk_tim = hawk.nll_per_step(seqs[6], dt_seqs[6])
        haz_nll = dt_haz.nll_per_event(dt_seqs[6])

        self.assertLess(m1_nll, u_nll)
        self.assertLess(m2_nll, u_nll)
        self.assertLess(hmm_nll, u_nll)
        self.assertGreater(len(hmm.ll_history), 0)
        self.assertGreaterEqual(hmm.ll_history[-1], hmm.ll_history[0] - 1e-4)
        self.assertTrue(np.all(np.isfinite(hawk_sym)))
        self.assertTrue(np.all(np.isfinite(hawk_tim)))
        self.assertTrue(np.all(np.isfinite(haz_nll)))

        # Within-minute rate-preserving shuffle preserves timestamps & multiset
        events = [{"t0": float(i * 2.0), "dt_s": 2.0, "token_v2": f"T{i % 4}"} for i in range(40)]
        shuf = g234_mod.within_minute_rate_preserving_shuffle(events, rng=rng, bin_s=60.0)
        self.assertEqual([e["t0"] for e in shuf], [e["t0"] for e in events])
        self.assertEqual(sorted(e["token_v2"] for e in shuf), sorted(e["token_v2"] for e in events))

        # Bootstrap CI helper
        ci = g234_mod.bootstrap_delta_ci(np.full(30, 2.0), np.full(30, 1.0), n_boot=200, seed=5)
        self.assertTrue(ci["significant_win"])
        self.assertAlmostEqual(ci["delta_mean_nats"], 1.0, places=4)


class TestDualTrackPolicyAndSegregation(unittest.TestCase):
    def test_open_vs_research_track_enforcement(self) -> None:
        # Open track: allows CC-BY-4.0 SanctSound/DiNardo, blocks DCLDE/Watkins/Orcasound-NC/Ambracia/LOSO
        ok_open = g234_mod.enforce_track_split_policy(
            "sanctsound/SB01_01.wav", corpus="NOAA_SanctSound", license_str="Public Domain", track="open"
        )
        self.assertEqual(ok_open["license_tier"], "apache2_open")
        self.assertEqual(ok_open["model_family"], "v8_open")

        for bad_path, corp, lic in (
            ("DOLPHIN-EAR/20210705/002.wav", "Ambracia", "private"),
            ("dclde_2011/palmyra092007.wav", "DCLDE", "non-commercial"),
            ("watkins/tursiops_01.wav", "Watkins", "academic"),
            ("s3://archive-orcasound-net/rpi_orcasound_lab/01.ts", "Orcasound", "CC-BY-NC-SA-4.0"),
        ):
            with self.assertRaises(g234_mod.SplitPolicyViolation):
                g234_mod.enforce_track_split_policy(bad_path, corpus=corp, license_str=lic, track="open")

        # Research track: unlocks DCLDE / Watkins / Orcasound-NC with research_non_commercial_only stamp
        ok_res = g234_mod.enforce_track_split_policy(
            "s3://archive-orcasound-net/rpi_orcasound_lab/01.ts",
            corpus="Orcasound",
            license_str="CC-BY-NC-SA-4.0",
            track="research",
        )
        self.assertEqual(ok_res["license_tier"], "research_non_commercial_only")
        self.assertEqual(ok_res["model_family"], "v8_research")

        # Research track MUST STILL hard-block Ambracia_001/002 and LOSO held-out sites!
        with self.assertRaises(g234_mod.SplitPolicyViolation):
            g234_mod.enforce_track_split_policy("DOLPHIN-EAR/002.wav", corpus="Ambracia", track="research")
        with self.assertRaises(g234_mod.SplitPolicyViolation):
            g234_mod.enforce_track_split_policy(
                "garraf_2024/clip_01.wav", corpus="Garraf_2024", track="research", held_out_sites=("Garraf_2024",)
            )

        with tempfile.TemporaryDirectory() as td:
            d_open = g234_mod.resolve_track_output_dir(td, "open")
            d_res = g234_mod.resolve_track_output_dir(td, "research")
            self.assertNotEqual(d_open, d_res)
            self.assertTrue(d_open.endswith("v8_open"))
            self.assertTrue(d_res.endswith("v8_research"))


class TestSyntheticEndToEndGates1234(unittest.TestCase):
    def test_gate1_multisite_and_rvq_on_cpu(self) -> None:
        # Fast synthetic multi-site Gate 1 (without heavy core.py loop for speed in unit test)
        items = g15_mod.build_synthetic_multisite_dataset(n_per_site=12, seed=42, use_core_verify=False)
        summary, raw_c, clean_c = g15_mod.run_gate1_multisite(items, rvq_epochs=3, device="cpu", seed=42)
        self.assertEqual(summary["n_sites"], 4)
        self.assertEqual(summary["n_motifs"], 4)
        for key in ("fair_raw_pcen", "raw_rvq", "wave_token_v1", "wave_token_v2_fsq", "v2b_clean_wave_rvq"):
            self.assertIn(key, summary["frontends"])
            self.assertIsNotNone(summary["frontends"][key]["site_probe_within_tursiops"]["linear_acc"])
            self.assertIsNotNone(summary["frontends"][key]["bio_utility_probe_motif"]["linear_acc"])
        # External hooks cleanly report unavailable when weights aren't passed
        self.assertEqual(summary["external_hooks"]["perch_2_0"]["status"], "unavailable")
        self.assertIsInstance(raw_c, RawRVQCodec)
        self.assertIsInstance(clean_c, CleanWaveRVQCodec)

    def test_full_v8_gates12346_end_to_end_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            receipt = g234_mod.run_full_v8_pipeline(
                track="open",
                preset="cpu",
                stream_mode="v2",
                out_dir=td,
                epochs=8,
                n_boot=100,
                device="cpu",
                seed=42,
            )
            self.assertEqual(receipt["track"], "open")
            self.assertEqual(receipt["license_tier"], "apache2_open")
            self.assertTrue(os.path.isfile(receipt["receipt_path"]))
            self.assertTrue(os.path.isfile(receipt["checkpoint_path"]))

            # Gate 1 hidden probes
            g1 = receipt["gate1_transformer_hidden"]
            self.assertGreater(g1["n_events"], 20)
            self.assertIsNotNone(g1["bio_utility_probe"]["linear_acc"])

            # Gate 2 null battle + self-bout vs cross-motif decomposition
            g2 = receipt["gate2_null_battle"]
            self.assertGreater(g2["n_transitions"], 20)
            self.assertGreater(g2["n_self_bout"], 0)
            self.assertGreater(g2["n_cross_motif"], 0)
            for null_k in ("unigram", "markov_1", "markov_2", "within_minute_shuffle", "latent_state_hmm", "hawkes_renewal"):
                self.assertIn(null_k, g2["delta_nll_vs_nulls_overall"])
                self.assertIn(null_k, g2["delta_nll_vs_nulls_self_bout"])
                self.assertIn(null_k, g2["delta_nll_vs_nulls_cross_motif"])

            # Gate 3 unseen 002 + Minute-5 Noise-Injection Thinning Null + BOTH hidden & direct v2 FSQ ARI
            g3 = receipt["gate3_unseen_002"]
            self.assertIn("minute5_noise_injection_thinning_null", g3)
            self.assertGreater(g3["minute5_noise_injection_thinning_null"]["n_trials"], 0)
            self.assertLessEqual(g3["minute5_noise_injection_thinning_null"]["mean_retention_rate"], 1.0)
            self.assertIn("hidden_state_motif_ari", g3)
            self.assertIn("hidden_state_motif_purity", g3)
            self.assertIn("direct_v2_fsq_motif_ari", g3)
            self.assertIn("direct_v2_fsq_motif_purity", g3)

            # Gate 4 4-ch bearing split
            g4 = receipt["gate4_bearing_split"]
            self.assertGreater(g4["n_distinct_caller_gt15deg"], 0)
            self.assertGreater(g4["n_same_sector_le10deg"], 0)

            # Gate 6 honest verdict JSON
            g6 = receipt["gate6_verdict"]
            self.assertIn(
                g6["verdict"],
                ("PASS_CROSS_MOTIF_STRUCTURE", "BOUNDED_SELF_BOUT_ONLY", "NULL_MARKOV_HMM_SUFFICIENT"),
            )

    def test_pass3_4way_gate2_ablation_and_megaptera_control_and_wav2vec_hook(self) -> None:
        # 1. Matched 4-way Gate 2 LOSO ablation (raw_rvq, v1, v2, v2b) on CPU
        train_seqs, eval_seqs, _ = g234_mod.build_synthetic_loso_encounters(
            n_train_encounters=6, seq_len=24, seed=77
        )
        abl = g234_mod.run_gate2_4way_ablation(
            train_seqs=train_seqs,
            eval_seqs=eval_seqs,
            preset="cpu",
            epochs=3,
            batch_size=4,
            device="cpu",
            n_boot=40,
            seed=77,
        )
        self.assertEqual(abl["gate"], "gate2_4way_ablation_loso")
        for mode in ("raw_rvq", "v1", "v2", "v2b"):
            self.assertIn(mode, abl["comparison_table"])
            self.assertIn(mode, abl["modes"])
            row = abl["comparison_table"][mode]
            self.assertIsNotNone(row["wave_gpt_nll"])
            self.assertIsNotNone(row["latent_state_hmm_nll"])
            self.assertIn("delta_mean_nats", row["delta_vs_hmm_overall"])

        # 2. In-domain Megaptera humpback song positive syntax control
        meg = g234_mod.run_indomain_megaptera_control(
            humpback_seqs=train_seqs,
            preset="cpu",
            epochs=4,
            batch_size=4,
            device="cpu",
            n_boot=40,
            seed=88,
        )
        self.assertEqual(meg["status"], "ok")
        self.assertGreater(meg["n_train_encounters"], 0)
        self.assertGreater(meg["n_eval_encounters"], 0)
        mg2 = meg["gate2_null_battle"]
        for null_k in ("unigram", "markov_1", "markov_2", "within_minute_shuffle", "latent_state_hmm", "hawkes_renewal"):
            self.assertIn(null_k, mg2["delta_nll_vs_nulls_overall"])
            self.assertIn(null_k, mg2["delta_nll_vs_nulls_self_bout"])
            self.assertIn(null_k, mg2["delta_nll_vs_nulls_cross_motif"])

        # 3. Wav2Vec2 helper cleanly handles unavailable/missing model without crashing
        res_bad = g15_mod.extract_wav2vec2_embeddings(
            [(np.zeros(4096, dtype=np.float32), 48000.0)],
            model_id="nonexistent-local-model-dir-xyz",
            device="cpu",
        )
        self.assertEqual(res_bad["status"], "unavailable")


class TestPass4PolyphonicWaveGPT(unittest.TestCase):
    def test_v2_poly_vocab_and_wave_gpt_forward_loss_surprisal_generate(self) -> None:
        """Verify stream_mode='v2_poly' adds HARM_BIN (4), VOICE_SLOT (4), OVERLAP_MS_BIN (5)
        heads alongside all 10 v2 heads and supports forward, compute_loss, compute_token_surprisals,
        causal masking, and autoregressive generate.
        """
        self.assertEqual(len(V2_POLY_FACTOR_NAMES), 13)
        self.assertEqual(DEFAULT_V2_POLY_VOCAB.factor_sizes[:10], DEFAULT_V2_VOCAB.factor_sizes)
        # 3 special tokens (PAD/BOS/UNK) + 4 harm, 4 voice, 5 overlap_ms
        self.assertEqual(DEFAULT_V2_POLY_VOCAB.factor_sizes[10:], (7, 7, 8))

        # Round-trip encoding/decoding across WaveTokenV2, v2_poly str, legacy 7-field v2 str, and dict
        ev = {
            "physics_class": "tonal",
            "dur_s": 0.35,
            "f_min": 6000.0,
            "f_median": 8000.0,
            "f_max": 10000.0,
            "harm_bin": "H2",
            "voice_slot": 2,
            "overlap_ms_bin": "OM3",
        }
        tok = encode_v2_token(ev, dt_s=-0.20)
        ids_from_obj = DEFAULT_V2_POLY_VOCAB.encode_event(tok)
        ids_from_poly_str = DEFAULT_V2_POLY_VOCAB.encode_event(tok.to_poly_string())
        self.assertEqual(ids_from_obj, ids_from_poly_str)
        decoded_str = DEFAULT_V2_POLY_VOCAB.decode_ids(ids_from_obj)
        self.assertEqual(decoded_str, tok.to_poly_string())
        decoded_dict = DEFAULT_V2_POLY_VOCAB.decode_ids_to_dict(ids_from_obj)
        self.assertEqual(decoded_dict["harm_bin"], "H2")
        self.assertEqual(decoded_dict["voice_slot"], 2)
        self.assertEqual(decoded_dict["overlap_ms_bin"], "OM3")

        # Legacy 7-field v2 string defaults cleanly to H0 / V0 / OM0
        legacy_ids = DEFAULT_V2_POLY_VOCAB.encode_event("<TON|T1|F09|D4|S2-2-2-1|R0_H1_B0|OV0>")
        legacy_dec = DEFAULT_V2_POLY_VOCAB.decode_ids_to_dict(legacy_ids)
        self.assertEqual(legacy_dec["harm_bin"], "H0")
        self.assertEqual(legacy_dec["voice_slot"], 0)
        self.assertEqual(legacy_dec["overlap_ms_bin"], "OM0")

        # Presets parameter counts for v2_poly
        cfg_3m = WaveGPTConfig.from_preset("compact_3m", stream_mode="v2_poly")
        n3m = WaveGPT(cfg_3m).count_parameters()
        self.assertGreaterEqual(n3m, 2_500_000)
        self.assertLessEqual(n3m, 3_500_000)

        cfg_12m = WaveGPTConfig.from_preset("base_12m", stream_mode="v2_poly")
        n12m = WaveGPT(cfg_12m).count_parameters()
        self.assertGreaterEqual(n12m, 10_000_000)
        self.assertLessEqual(n12m, 30_000_000)

        # Forward, loss, surprisal, causal masking, and generate on CPU preset
        torch.manual_seed(17)
        cfg = WaveGPTConfig.from_preset("cpu", stream_mode="v2_poly")
        cfg.dropout = 0.0
        mdl = WaveGPT(cfg).eval()
        self.assertEqual(mdl.n_factors, 13)

        ids = torch.stack(
            [torch.randint(3, v, (2, 10)) for v in cfg.factor_vocab_sizes], dim=-1
        )
        dts = torch.rand(2, 10) * 1.5
        out = mdl(ids, dt_s=dts, return_hidden=True)
        self.assertEqual(len(out["factor_logits"]), 13)
        self.assertEqual(out["factor_logits"][10].shape[-1], 7)
        self.assertEqual(out["factor_logits"][11].shape[-1], 7)
        self.assertEqual(out["factor_logits"][12].shape[-1], 8)

        loss, metrics = mdl.compute_loss(ids, dt_s=dts, dt_loss_weight=0.1)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("v2_core_nll_nats", metrics)
        self.assertGreater(metrics["nll_nats"], metrics["v2_core_nll_nats"])

        surp = mdl.compute_token_surprisals(ids, dt_s=dts, return_hidden=True)
        self.assertEqual(surp["surprisal_nats"].shape, (2, 9))
        self.assertEqual(surp["v2_core_surprisal_nats"].shape, (2, 9))
        self.assertTrue(np.all(np.isfinite(surp["surprisal_nats"])))

        # Causal masking check on v2_poly
        with torch.no_grad():
            ids_mut = ids.clone()
            ids_mut[:, 5:, 10] = 3
            ids_mut[:, 5:, 11] = 4
            out_mut = mdl(ids_mut, dt_s=dts)
            for la, lb in zip(out["factor_logits"], out_mut["factor_logits"]):
                self.assertLess(float(torch.max(torch.abs(la[:, :5, :] - lb[:, :5, :]))), 1e-5)

        # Autoregressive generation
        gen_ids, gen_dts = mdl.generate(ids[:1, :4, :], prefix_dt_s=dts[:1, :4], max_new_events=6)
        self.assertEqual(tuple(gen_ids.shape), (1, 10, 13))
        self.assertEqual(tuple(gen_dts.shape), (1, 10))
        sample_tok_str = DEFAULT_V2_POLY_VOCAB.decode_ids(gen_ids[0, -1].tolist())
        parsed_gen = parse_v2_token(sample_tok_str)
        self.assertTrue(parsed_gen["has_poly_fields"])

    def test_backward_compat_pass3_v2_checkpoint_loading(self) -> None:
        """Pass 3 `v2` checkpoints (10 factors) MUST load identically with strict=True and
        produce bit-identical logits/surprisals after the `v2_poly` upgrade.
        """
        torch.manual_seed(42)
        cfg_v2 = WaveGPTConfig.from_preset("cpu", stream_mode="v2")
        cfg_v2.dropout = 0.0
        m_orig = WaveGPT(cfg_v2).eval()

        ids = torch.stack([torch.randint(3, v, (1, 8)) for v in cfg_v2.factor_vocab_sizes], dim=-1)
        dts = torch.linspace(0.1, 1.2, 8).unsqueeze(0)
        with torch.no_grad():
            ref_out = m_orig(ids, dt_s=dts)
            ref_surp = m_orig.compute_token_surprisals(ids, dt_s=dts)

        # Save in exact Pass 3 checkpoint format
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = os.path.join(td, "pass3_v2_ckpt.pt")
            torch.save(
                {
                    "model_family": "v8_open",
                    "track": "open",
                    "preset": "cpu",
                    "license_tier": "apache2_open",
                    "config": cfg_v2.to_dict(),
                    "state_dict": m_orig.state_dict(),
                },
                ckpt_p,
            )
            m_loaded, meta = load_wave_gpt_checkpoint(ckpt_p, map_location="cpu")
            self.assertEqual(meta["model_family"], "v8_open")
            self.assertEqual(m_loaded.cfg.stream_mode, "v2")
            self.assertEqual(m_loaded.n_factors, 10)
            with torch.no_grad():
                new_out = m_loaded(ids, dt_s=dts)
                new_surp = m_loaded.compute_token_surprisals(ids, dt_s=dts)
            for la, lb in zip(ref_out["factor_logits"], new_out["factor_logits"]):
                self.assertTrue(torch.allclose(la, lb, atol=0.0))
            self.assertTrue(np.allclose(ref_surp["surprisal_nats"], new_surp["surprisal_nats"], atol=0.0))

        # If real Pass 3 checkpoint exists on disk, verify read-only load + forward + generate!
        real_ckpt = os.path.join(
            _PROJ_ROOT, "wave_audit", "weights_v8_open", "wave_gpt_v8_open_compact_3m.pt"
        )
        if os.path.isfile(real_ckpt):
            m_real = WaveGPT.from_checkpoint(real_ckpt, map_location="cpu")
            self.assertEqual(m_real.cfg.stream_mode, "v2")
            self.assertEqual(m_real.n_factors, 10)
            real_ids = torch.stack(
                [torch.randint(3, v, (1, 6)) for v in m_real.cfg.factor_vocab_sizes], dim=-1
            )
            real_surp = m_real.compute_token_surprisals(real_ids)
            self.assertTrue(np.all(np.isfinite(real_surp["surprisal_nats"])))
            gen_ids, _ = m_real.generate(real_ids[:, :3, :], max_new_events=3)
            self.assertEqual(tuple(gen_ids.shape), (1, 6, 10))


if __name__ == "__main__":
    unittest.main()
