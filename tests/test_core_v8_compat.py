"""Backward-compatibility and v8 opt-in feature tests for wave_audit.core.verify_event.

Covers:
  (a) 100% v1-v7 backward compatibility (default args, return_wave=True legacy schema,
      JSON-serializability after popping s_tonal, bit-for-bit s_tonal invariance,
      auto-mask safety on pure impulses).
  (b) Opt-in gap-occlusion masking (both explicit `gap_mask_intervals` and automatic
      `mask_gap_occlusions=True`) recovering tonal certification under synthetic
      +16 dB snapping-shrimp broadband gap occlusion (fixing v7 Memo §1.2 drop).
  (c) Opt-in `return_all_waves=True` clean `s_pulse` and `s_impulse` unwhitened
      time-domain waveform synthesis and correlation against synthetic ground truth.
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

import numpy as np
from scipy import signal

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from wave_audit import core as wac


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a0 = np.asarray(a, dtype=np.float64).ravel()
    b0 = np.asarray(b, dtype=np.float64).ravel()
    n = min(a0.size, b0.size)
    a0 = a0[:n] - np.mean(a0[:n])
    b0 = b0[:n] - np.mean(b0[:n])
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-18:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def _make_whistle(
    fs: float,
    dur_s: float,
    f_start: float,
    f_end: float,
    f_arch: float = 900.0,
    amp: float = 1.8,
) -> tuple[np.ndarray, np.ndarray]:
    N = int(round(dur_s * fs))
    t = np.arange(N, dtype=np.float64) / fs
    u = t / max(dur_s, 1e-6)
    f_t = f_start + (f_end - f_start) * u + f_arch * np.sin(math.pi * u)
    phi = 2.0 * math.pi * np.cumsum(f_t) / fs
    env = np.sin(math.pi * u) ** 0.45
    sig = env * (np.sin(phi) + 0.30 * np.sin(2.0 * phi))
    sig /= float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    return amp * sig, f_t


def _make_periodic_pulse_train(
    fs: float,
    dur_s: float,
    f_rep_start: float = 260.0,
    f_rep_end: float = 310.0,
    amp: float = 3.2,
) -> np.ndarray:
    """Synthesize a band-limited periodic pulse train (rich k=1..12 comb harmonics)."""
    N = int(round(dur_s * fs))
    t = np.arange(N, dtype=np.float64) / fs
    u = t / max(dur_s, 1e-6)
    f_rep = f_rep_start + (f_rep_end - f_rep_start) * u
    phi = 2.0 * math.pi * np.cumsum(f_rep) / fs
    # Rich harmonic pulse train (k=2..14, resonant in 0.7-5 kHz like biological burst pulses)
    sig = np.zeros(N, dtype=np.float64)
    for k in range(2, 15):
        if k * max(f_rep_start, f_rep_end) < 0.42 * fs:
            sig += (1.0 / (k ** 0.35)) * np.cos(k * phi + 0.15 * k)
    env = np.sin(math.pi * u) ** 0.5
    sig *= env
    sig /= float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    return amp * sig


def _make_aperiodic_clicks(
    fs: float,
    dur_s: float,
    n_clicks: int = 8,
    rng: np.random.Generator | None = None,
    amp: float = 9.0,
) -> np.ndarray:
    """Synthesize aperiodic broadband clicks (0.3 ms damped pulses) inside [0, dur_s]."""
    if rng is None:
        rng = np.random.default_rng(77)
    N = int(round(dur_s * fs))
    sig = np.zeros(N, dtype=np.float64)
    # Irregularly spaced click times (aperiodic!)
    margin = int(round(0.015 * fs))
    # Draw sorted random positions with >= 12 ms separation
    positions: list[int] = []
    min_sep = int(round(0.012 * fs))
    for _ in range(n_clicks * 20):
        if len(positions) >= n_clicks:
            break
        p = int(rng.integers(margin, max(margin + 1, N - margin)))
        if all(abs(p - q) >= min_sep for q in positions):
            positions.append(p)
    positions.sort()

    hw = max(8, int(round(0.0008 * fs)))
    t_loc = np.arange(-hw, hw + 1, dtype=np.float64) / fs
    for p in positions:
        fc = float(rng.uniform(3000.0, 9000.0))
        sigma = 0.00018
        click = np.exp(-0.5 * (t_loc / sigma) ** 2) * np.cos(2.0 * math.pi * fc * t_loc + float(rng.uniform(0, 2 * math.pi)))
        click /= float(np.max(np.abs(click))) + 1e-12
        a = max(0, p - hw)
        b = min(N, p + hw + 1)
        ga = a - (p - hw)
        gb = ga + (b - a)
        sig[a:b] += amp * click[ga:gb]
    return sig


class TestCoreV8Compat(unittest.TestCase):
    def test_default_args_legacy_schema_and_json_serializable(self) -> None:
        """(a) Default args and return_wave=True preserve exact v1-v7 schema & JSON compatibility."""
        fs = 48000.0
        rng = np.random.default_rng(101)
        dur = 0.35
        sig, f_t = _make_whistle(fs, dur, 4200.0, 6800.0, f_arch=800.0, amp=2.2)
        bg = rng.normal(0.0, 1.0, int(round((dur + 0.70) * fs)))
        off = int(round(0.35 * fs))
        x = bg.copy()
        x[off:off + sig.size] += sig

        ev_def = wac.verify_event(
            x[None, :], fs, 0.35, 0.35 + dur,
            float(np.min(f_t)) - 200.0, float(np.max(f_t)) + 200.0,
            x_start_s=0.0,
        )
        self.assertEqual(ev_def["verdict"], "tonal")
        self.assertEqual(ev_def["physics_class"], "tonal")
        for forbidden in ("s_tonal", "s_pulse", "s_impulse", "gap_masked_frac"):
            self.assertNotIn(forbidden, ev_def)
        # Must be strictly JSON-serializable
        json.dumps(ev_def)

        # Legacy return_wave=True: ONLY s_tonal added; popping s_tonal restores exact schema!
        ev_rw = wac.verify_event(
            x[None, :], fs, 0.35, 0.35 + dur,
            float(np.min(f_t)) - 200.0, float(np.max(f_t)) + 200.0,
            x_start_s=0.0, return_wave=True,
        )
        self.assertIn("s_tonal", ev_rw)
        self.assertNotIn("s_pulse", ev_rw)
        self.assertNotIn("s_impulse", ev_rw)
        self.assertNotIn("gap_masked_frac", ev_rw)
        s_tonal_legacy = ev_rw.pop("s_tonal")
        self.assertEqual(ev_rw, ev_def)
        json.dumps(ev_rw)

        # return_all_waves=True must NOT alter s_tonal or any scalar metrics!
        ev_all = wac.verify_event(
            x[None, :], fs, 0.35, 0.35 + dur,
            float(np.min(f_t)) - 200.0, float(np.max(f_t)) + 200.0,
            x_start_s=0.0, return_wave=True, return_all_waves=True,
        )
        self.assertIn("s_tonal", ev_all)
        self.assertTrue(np.array_equal(s_tonal_legacy, ev_all["s_tonal"]))
        self.assertGreater(_pearson_r(ev_all["s_tonal"][0], sig), 0.85)

    def test_gap_occlusion_masking_recovers_tonal_under_16db_shrimp(self) -> None:
        """(b) Opt-in gap masking recovers tonal certification under +16 dB snapping-shrimp occlusion."""
        fs = 48000.0
        rng = np.random.default_rng(2026)
        n_trials = 10
        cert_default = 0
        cert_explicit = 0
        cert_auto = 0
        tir_default = []
        tir_explicit = []
        tir_auto = []

        for k in range(n_trials):
            dur = float(rng.uniform(0.32, 0.48))
            f_a = float(rng.uniform(3500.0, 6500.0))
            f_b = float(rng.uniform(5500.0, 9500.0))
            sig, f_t = _make_whistle(fs, dur, f_a, f_b, f_arch=float(rng.uniform(-900.0, 900.0)), amp=1.1)
            N_tot = int(round((dur + 0.70) * fs))
            bg = rng.normal(0.0, 1.0, N_tot)
            off = int(round(0.35 * fs))
            x_mix = bg.copy()
            x_mix[off:off + sig.size] += sig

            # Obliterate a 45-60% middle gap with a +16 dB broadband snapping-shrimp burst
            # (broadband floor surge + dense high-kurtosis snapping-shrimp impulses, as in v7 §1.2)
            gap_frac = float(rng.uniform(0.45, 0.60))
            g0_rel = float(rng.uniform(0.16, 0.25)) * dur
            g1_rel = g0_rel + gap_frac * dur
            oc0 = off + int(round(g0_rel * fs))
            oc1 = off + int(round(g1_rel * fs))
            gap_n = oc1 - oc0
            shrimp_burst = rng.normal(0.0, 6.5, gap_n)
            # Add dense snapping-shrimp impulsive snaps inside the gap (~250 snaps/s)
            n_snaps = max(12, int(round(250.0 * (gap_n / fs))))
            snap_pos = rng.integers(8, max(9, gap_n - 8), size=n_snaps)
            for sp in snap_pos:
                shrimp_burst[sp - 2:sp + 3] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(18.0, 32.0)) * np.array([0.3, 0.8, 1.0, -0.7, 0.2])
            x_mix[oc0:oc1] += shrimp_burst

            ct = (0.35 + np.linspace(0.0, dur, 64)).tolist()
            cf = np.interp(np.linspace(0.0, dur, 64), np.arange(sig.size) / fs, f_t).tolist()
            f_lo = float(np.min(f_t)) - 150.0
            f_hi = float(np.max(f_t)) + 150.0

            ev_def = wac.verify_event(
                x_mix[None, :], fs, 0.35, 0.35 + dur, f_lo, f_hi,
                x_start_s=0.0, contour_t=ct, contour_f=cf,
            )
            ev_exp = wac.verify_event(
                x_mix[None, :], fs, 0.35, 0.35 + dur, f_lo, f_hi,
                x_start_s=0.0, contour_t=ct, contour_f=cf,
                gap_mask_intervals=[(0.35 + g0_rel, 0.35 + g1_rel)],
            )
            ev_aut = wac.verify_event(
                x_mix[None, :], fs, 0.35, 0.35 + dur, f_lo, f_hi,
                x_start_s=0.0, contour_t=ct, contour_f=cf,
                mask_gap_occlusions=True,
            )

            cert_default += int(ev_def["verdict"] == "tonal")
            cert_explicit += int(ev_exp["verdict"] == "tonal")
            cert_auto += int(ev_aut["verdict"] == "tonal")
            tir_default.append(ev_def["tonal_impulse_ratio"])
            tir_explicit.append(ev_exp["tonal_impulse_ratio"])
            tir_auto.append(ev_aut["tonal_impulse_ratio"])
            self.assertGreater(ev_exp["gap_masked_frac"], 0.30)
            self.assertGreater(ev_aut["gap_masked_frac"], 0.30)

        # Default unmasked certification drops severely under +16 dB broadband gap occlusion
        self.assertLessEqual(cert_default, 4, f"Expected default cert drop, got {cert_default}/{n_trials}")
        # Both explicit and automatic gap masking recover tonal certification to >= 90%
        self.assertGreaterEqual(cert_explicit, 9, f"Explicit gap mask cert too low: {cert_explicit}/{n_trials}")
        self.assertGreaterEqual(cert_auto, 9, f"Auto gap mask cert too low: {cert_auto}/{n_trials}")
        self.assertGreater(float(np.median(tir_explicit)), float(np.median(tir_default)) + 0.35)
        self.assertGreater(float(np.median(tir_auto)), float(np.median(tir_default)) + 0.35)

    def test_auto_gap_mask_does_not_suppress_pure_impulses(self) -> None:
        """Auto gap-occlusion masking safety guard must preserve pure broadband impulses."""
        fs = 48000.0
        rng = np.random.default_rng(303)
        dur = 0.28
        clicks = _make_aperiodic_clicks(fs, dur, n_clicks=10, rng=rng, amp=10.0)
        bg = rng.normal(0.0, 1.0, int(round((dur + 0.70) * fs)))
        off = int(round(0.35 * fs))
        x = bg.copy()
        x[off:off + clicks.size] += clicks

        ev_def = wac.verify_event(x[None, :], fs, 0.35, 0.35 + dur, 1000.0, 12000.0, x_start_s=0.0)
        ev_aut = wac.verify_event(
            x[None, :], fs, 0.35, 0.35 + dur, 1000.0, 12000.0,
            x_start_s=0.0, mask_gap_occlusions=True,
        )
        self.assertEqual(ev_def["verdict"], "impulse")
        self.assertEqual(ev_aut["verdict"], "impulse")
        self.assertEqual(ev_aut["physics_class"], "impulse")

    def test_return_all_waves_s_pulse_clean_synthesis(self) -> None:
        """(c1) return_all_waves=True returns clean s_pulse correlating strongly with ground truth."""
        fs = 48000.0
        rng = np.random.default_rng(404)
        dur = 0.36
        sig_p = _make_periodic_pulse_train(fs, dur, f_rep_start=360.0, f_rep_end=420.0, amp=3.0)
        bg = rng.normal(0.0, 0.8, int(round((dur + 0.70) * fs)))
        off = int(round(0.35 * fs))
        x = bg.copy()
        x[off:off + sig_p.size] += sig_p

        ev = wac.verify_event(
            x[None, :], fs, 0.35, 0.35 + dur, 700.0, 6000.0,
            x_start_s=0.0, return_wave=True, return_all_waves=True,
        )
        self.assertEqual(ev["physics_class"], "periodic_pulse")
        self.assertIn("s_pulse", ev)
        s_pulse = ev["s_pulse"]
        self.assertEqual(s_pulse.shape, (1, sig_p.size))
        r_pulse = _pearson_r(s_pulse[0], sig_p)
        self.assertGreater(r_pulse, 0.82, f"s_pulse correlation too low: {r_pulse:.3f}")
        # Subtracting s_pulse should remove most of the pulse-train energy
        res_e = float(np.sum((sig_p - s_pulse[0]) ** 2))
        sig_e = float(np.sum(sig_p ** 2))
        self.assertLess(res_e / sig_e, 0.35)

    def test_return_all_waves_s_impulse_clean_synthesis(self) -> None:
        """(c2) return_all_waves=True returns clean s_impulse correlating strongly with ground truth."""
        fs = 48000.0
        rng = np.random.default_rng(505)
        dur = 0.30
        sig_i = _make_aperiodic_clicks(fs, dur, n_clicks=8, rng=rng, amp=11.0)
        bg = rng.normal(0.0, 0.6, int(round((dur + 0.70) * fs)))
        off = int(round(0.35 * fs))
        x = bg.copy()
        x[off:off + sig_i.size] += sig_i

        ev = wac.verify_event(
            x[None, :], fs, 0.35, 0.35 + dur, 1000.0, 12000.0,
            x_start_s=0.0, return_wave=True, return_all_waves=True,
        )
        self.assertEqual(ev["verdict"], "impulse")
        self.assertEqual(ev["physics_class"], "impulse")
        self.assertIn("s_impulse", ev)
        s_imp = ev["s_impulse"]
        self.assertEqual(s_imp.shape, (1, sig_i.size))
        r_imp = _pearson_r(s_imp[0], sig_i)
        self.assertGreater(r_imp, 0.82, f"s_impulse correlation too low: {r_imp:.3f}")
        # Verify inter-click background is cleanly zeroed (>60% of samples strictly zero)
        zero_frac = float(np.mean(np.abs(s_imp[0]) < 1e-12))
        self.assertGreater(zero_frac, 0.60, f"Expected sparse zeroed background, got zero_frac={zero_frac:.3f}")

    def test_multichannel_and_scale_factor_forwarding(self) -> None:
        """Verify M=2 multichannel shapes and scale_factor forwarding for new opt-in args."""
        fs = 24000.0  # with domain="orca" (scale_factor=2.0), virtual fs=48 kHz
        rng = np.random.default_rng(606)
        dur = 0.70  # virtual 0.35 s
        sig, f_t = _make_whistle(fs, dur, 2000.0, 3400.0, f_arch=400.0, amp=2.0)
        N_tot = int(round((dur + 1.40) * fs))
        off = int(round(0.70 * fs))
        x = rng.normal(0.0, 1.0, (2, N_tot))
        delay_samp = int(round(0.002 * fs))  # realistic 2 ms underwater propagation delay (non-zero-lag)
        x[0, off:off + sig.size] += sig
        x[1, off + delay_samp:off + delay_samp + sig.size] += sig
        # Add +16 dB gap occlusion in [0.95, 1.25] s
        oc0 = int(round(0.95 * fs))
        oc1 = int(round(1.25 * fs))
        x[:, oc0:oc1] += rng.normal(0.0, 6.5, (2, oc1 - oc0))

        ev = wac.verify_event(
            x, fs, 0.70, 0.70 + dur,
            float(np.min(f_t)) - 100.0, float(np.max(f_t)) + 100.0,
            x_start_s=0.0, domain="orca",
            gap_mask_intervals=[(0.95, 1.25)],
            return_all_waves=True,
        )
        self.assertEqual(ev["verdict"], "tonal")
        self.assertIn("s_tonal", ev)
        self.assertEqual(ev["s_tonal"].shape, (2, sig.size))
        self.assertGreater(ev["gap_masked_frac"], 0.35)


if __name__ == "__main__":
    unittest.main()
