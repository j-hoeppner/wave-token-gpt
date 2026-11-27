"""WAVE-AUDIT Core Engine ("Subtract-and-Prove Bioacoustics").

Pure-physics waveform decomposition, tonal-vs-impulse Bayes factor (Delta-BIC in bits),
lag-0-free multichannel propagation audit, and recording-internal surrogate calibration.
Works identically for M = 1 (single hydrophone) and M >= 2 (multi-hydrophone arrays)
across arbitrary sample rates (44.1 kHz .. 250+ kHz) without cropping < 5 kHz.

Pipeline order (mandatory):
  Step 0: ADC clipping mask (|x| >= 0.99 * x_clip, +-0.2 ms dilation)
  Step 1: Stationary narrowband technical line synthesis & subtraction (s_tech)
  Step 2: Broadband echolocation click CLEAN peeling (s_clicks) BEFORE whistle tracking
  Step 3: Lag-0-free per-channel whitened incoherent spectrogram + steered coherence
  Step 4: Closed-form Complex B-Spline Harmonic Oscillator (Delta_B = 25 ms, K = 1..4)
          vs. Sparse Multipath Impulse CLEAN (Delta-BIC_T-I in bits) on locally
          Welch-whitened audio + f0-notched kurtosis + harmonic phase locking +
          recording-internal surrogates (0.5 s block-phase-randomized for M=1;
          24x circular channel shifts for M>=2).
"""
from __future__ import annotations

import itertools
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
from scipy import linalg, ndimage, signal


# ---------------------------------------------------------------------------
# Helpers: array orientation, clipping, PSD whitening
# ---------------------------------------------------------------------------

def _as_mc(x: np.ndarray) -> np.ndarray:
    """Convert audio array to shape (M, N) float64.

    Accepts (N,), (N, M) [soundfile convention, M <= 16], or (M, N) [M <= 16 < N].
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 16:
        return arr.T.copy()
    return arr.copy()


def _mad_sigma(x: np.ndarray) -> float:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return max(1.4826 * mad, 1e-12)


def _excess_kurtosis(x: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is not None:
        x = x[~mask]
    if x.size < 16:
        return 0.0
    xc = x - np.mean(x)
    m2 = float(np.mean(xc * xc))
    if m2 < 1e-24:
        return 0.0
    m4 = float(np.mean((xc * xc) ** 2))
    return float(m4 / (m2 * m2) - 3.0)


# ---------------------------------------------------------------------------
# Step 0: ADC Clipping Mask
# ---------------------------------------------------------------------------

def detect_clipping(
    x: np.ndarray,
    fs: float,
    clip_thresh: float = 0.99,
    pad_ms: float = 0.2,
    auto_peak_floor: float = 0.985,
) -> Tuple[np.ndarray, float]:
    """Detect ADC-clipped samples (|x| >= clip_thresh * x_clip) with +-pad_ms dilation.

    For standard float WAVs normalized to [-1, 1], clipping is only triggered when the
    channel reaches at least `auto_peak_floor` (0.985), preventing false clipping flags
    on quiet float recordings. If signal amplitude exceeds 1.0 (e.g. raw int16 values),
    x_clip scales to max(|x|).
    """
    xm = _as_mc(x)
    M, N = xm.shape
    pad_n = max(1, int(round(pad_ms * 1e-3 * fs)))
    mask = np.zeros((M, N), dtype=bool)
    kernel = np.ones(2 * pad_n + 1, dtype=bool)
    for m in range(M):
        peak = float(np.max(np.abs(xm[m]))) if N > 0 else 0.0
        if peak < auto_peak_floor:
            continue
        x_clip = 1.0 if peak <= 1.005 else peak
        raw = np.abs(xm[m]) >= clip_thresh * x_clip
        if np.any(raw):
            mask[m] = ndimage.binary_dilation(raw, structure=kernel)
    return mask, float(np.mean(mask))


def _interpolate_clipped(xm: np.ndarray, clip_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate short clipped runs so FFT/whitening doesn't splatter harmonics."""
    if not np.any(clip_mask):
        return xm
    out = xm.copy()
    M, N = out.shape
    idx = np.arange(N)
    for m in range(M):
        cm = clip_mask[m]
        if not np.any(cm) or np.all(cm):
            continue
        good = ~cm
        out[m, cm] = np.interp(idx[cm], idx[good], out[m, good])
    return out


# ---------------------------------------------------------------------------
# Step 1: Stationary Narrowband Technical Line Notch (s_tech)
# ---------------------------------------------------------------------------

def notch_stationary_lines(
    x: np.ndarray,
    fs: float,
    block_s: float = 0.5,
    thresh_db: float = 12.0,
    min_persist: float = 0.75,
    fmin: float = 200.0,
    fmax: Optional[float] = None,
    max_lines: int = 16,
    known_lines_hz: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Detect & subtract stationary narrowband technical tones (e.g. 19.66 kHz inverter,
    trawler/tank lines) by coherent least-squares sinusoid synthesis.

    Returns (x_clean, s_tech, detected_lines_hz).
    """
    xm = _as_mc(x)
    M, N = xm.shape
    dur = N / fs
    if fmax is None:
        fmax = 0.48 * fs

    lines_hz: List[float] = list(known_lines_hz) if known_lines_hz else []

    # Automatic detection requires enough duration to confirm stationarity (>= 1.5 s)
    if dur >= max(1.5, 3.0 * block_s):
        n_blk = max(3, int(dur // block_s))
        blk_len = N // n_blk
        # Power-of-two FFT for ~1-2 Hz resolution
        nfft = 1 << int(np.ceil(np.log2(max(blk_len, int(fs / 2.0)))))
        nfft = min(nfft, 1 << 18)  # cap 262144
        win = np.hanning(blk_len)
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        band = (freqs >= fmin) & (freqs <= fmax)
        f_sub = freqs[band]
        if f_sub.size > 64:
            # Incoherent power per sub-block across channels
            P_blk = np.zeros((n_blk, f_sub.size), dtype=np.float64)
            for b in range(n_blk):
                seg = xm[:, b * blk_len:(b + 1) * blk_len] * win[None, :]
                X = np.fft.rfft(seg, n=nfft, axis=1)[:, band]
                P_blk[b] = np.mean(np.abs(X) ** 2, axis=0)
            P_db = 10.0 * np.log10(P_blk + 1e-30)
            # Local spectral median background (width ~60 Hz)
            df = float(f_sub[1] - f_sub[0])
            med_w = max(11, int(round(60.0 / max(df, 1e-6))) | 1)
            bg_db = ndimage.median_filter(P_db, size=(1, med_w), mode="nearest")
            snr_db = P_db - bg_db
            persist = np.mean(snr_db >= thresh_db, axis=0)
            med_snr = np.median(snr_db, axis=0)
            cand = (persist >= min_persist) & (med_snr >= thresh_db)
            if np.any(cand):
                # Group contiguous bins into narrow lines (<= 15 Hz wide)
                labeled, n_lab = ndimage.label(cand)
                peaks = []
                for lab in range(1, n_lab + 1):
                    idx = np.flatnonzero(labeled == lab)
                    bw_hz = (idx[-1] - idx[0] + 1) * df
                    if bw_hz <= 20.0:
                        best = idx[int(np.argmax(med_snr[idx]))]
                        peaks.append((float(med_snr[best]), float(f_sub[best])))
                peaks.sort(reverse=True)
                for _, f0 in peaks[:max_lines]:
                    if all(abs(f0 - e) > 10.0 for e in lines_hz):
                        lines_hz.append(f0)

    if not lines_hz:
        return xm, np.zeros_like(xm), []

    # Subtract each stationary line via O(N) sparse B-spline complex demodulation (~50x faster!)
    t = np.arange(N, dtype=np.float64) / fs
    s_tech = np.zeros_like(xm)
    x_rem = xm.copy()
    n_knots, idx_k, w0_k, w1_k, G_base_k, D2_k = _bspline_sparse_weights(N, fs, knot_dt=2.0)
    ds_k = float(np.mean(np.diag(G_base_k))) + 1e-12
    G_reg_k = G_base_k + 0.1 * ds_k * (D2_k.T @ D2_k) + 1e-6 * ds_k * np.eye(n_knots)
    c_fac_k = linalg.cho_factor(G_reg_k, lower=True)
    rhs_r = np.empty((n_knots, M), dtype=np.float64)
    rhs_i = np.empty((n_knots, M), dtype=np.float64)

    for f0 in lines_hz:
        if f0 <= 0 or f0 >= 0.49 * fs:
            continue
        ang = 2.0 * np.pi * f0 * t
        c_vec = np.cos(ang)
        s_vec = np.sin(ang)
        for m in range(M):
            yr = x_rem[m] * c_vec
            yi = -x_rem[m] * s_vec
            rhs_r[:, m] = np.bincount(idx_k, weights=w0_k * yr, minlength=n_knots) + np.bincount(
                idx_k + 1, weights=w1_k * yr, minlength=n_knots
            )
            rhs_i[:, m] = np.bincount(idx_k, weights=w0_k * yi, minlength=n_knots) + np.bincount(
                idx_k + 1, weights=w1_k * yi, minlength=n_knots
            )
        Wr = linalg.cho_solve(c_fac_k, rhs_r)
        Wi = linalg.cho_solve(c_fac_k, rhs_i)
        Cr = (w0_k[:, None] * Wr[idx_k] + w1_k[:, None] * Wr[idx_k + 1]).T
        Ci = (w0_k[:, None] * Wi[idx_k] + w1_k[:, None] * Wi[idx_k + 1]).T
        line_sig = Cr * c_vec[None, :] - Ci * s_vec[None, :]
        s_tech += line_sig
        x_rem -= line_sig

    return x_rem, s_tech, sorted(lines_hz)


# ---------------------------------------------------------------------------
# Step 2: Broadband Echolocation Click CLEAN Peeling (s_clicks)
# ---------------------------------------------------------------------------

def peel_clicks(
    x: np.ndarray,
    fs: float,
    hp_hz: float = 12000.0,
    mad_thresh: float = 6.5,
    refractory_ms: float = 1.5,
    half_win_ms: float = 0.45,
    max_clicks_per_s: float = 250.0,
    clip_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Peel impulsive broadband echolocation clicks from raw audio BEFORE whistle analysis.

    Detects clicks via high-pass (> hp_hz) analytic envelope peak picking across channels,
    then subtracts a smooth Hann-tapered high-pass-verified impulse template at each click
    instant (only removing broadband transient energy, leaving continuous narrowband
    whistles intact!).
    """
    xm = _as_mc(x)
    M, N = xm.shape
    dur = N / fs
    nyq = 0.5 * fs
    hp_eff = min(hp_hz, 0.35 * fs)
    if hp_eff < 4000.0 or N < 256:
        return xm.copy(), np.zeros_like(xm), []

    sos_hp = signal.butter(4, hp_eff / nyq, btype="highpass", output="sos")
    # High-pass signal for click detection AND broadband click peeling
    # Subtracting the tapered high-passed click waveform guarantees we NEVER punch
    # holes into low- or mid-frequency whistles below hp_eff, while removing click
    # energy cleanly across > hp_eff AND high-SNR broadband transients!
    x_hp = signal.sosfiltfilt(sos_hp, xm, axis=1)
    if clip_mask is not None and np.any(clip_mask):
        x_hp = np.where(clip_mask, 0.0, x_hp)

    # Smooth rectified envelope (0.15 ms)
    env_win = max(3, int(round(0.15e-3 * fs)) | 1)
    kernel = np.ones(env_win, dtype=np.float64) / env_win
    env = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        env[m] = np.convolve(np.abs(x_hp[m]), kernel, mode="same")

    # Per-channel robust threshold
    half_n = max(8, int(round(half_win_ms * 1e-3 * fs)))
    ref_n = max(16, int(round(refractory_ms * 1e-3 * fs)))
    taper = np.hanning(2 * half_n + 1)
    max_clicks = max(10, int(round(max_clicks_per_s * dur)))

    s_clicks = np.zeros_like(xm)
    x_clean = xm.copy()
    events: List[Dict[str, Any]] = []

    # Detect & peel per channel (preserves exact per-channel click arrival times tau_m!)
    all_times: List[float] = []
    for m in range(M):
        med = float(np.median(env[m]))
        sig = _mad_sigma(env[m])
        thr = med + mad_thresh * sig
        peaks, props = signal.find_peaks(env[m], height=thr, distance=ref_n)
        if peaks.size == 0:
            continue
        # Sort by descending amplitude, cap max_clicks
        order = np.argsort(props["peak_heights"])[::-1][:max_clicks]
        peaks = peaks[order]
        for pk in peaks:
            a = max(0, pk - half_n)
            b = min(N, pk + half_n + 1)
            ta = a - (pk - half_n)
            tb = ta + (b - a)
            w = taper[ta:tb]
            # Extract click atom from high-pass waveform (strictly localized broadband click)
            atom = x_hp[m, a:b] * w
            s_clicks[m, a:b] += atom
            x_clean[m, a:b] -= atom
            x_hp[m, a:b] -= atom
            if m == 0:
                all_times.append(float(pk / fs))
                events.append({
                    "t_s": round(float(pk / fs), 6),
                    "snr_mad": round(float((env[m, pk] - med) / sig), 2),
                })

    events.sort(key=lambda e: e["t_s"])
    return x_clean, s_clicks, events


# ---------------------------------------------------------------------------
# Step 3: Lag-0-Free Multichannel Spectrogram & Cross-Spectral Coherence
# ---------------------------------------------------------------------------

def compute_whitened_spectrogram(
    x: np.ndarray,
    fs: float,
    nperseg: Optional[int] = None,
    hop: Optional[int] = None,
    fmin: float = 300.0,
    fmax: Optional[float] = None,
    suppress_broadband: bool = True,
) -> Dict[str, Any]:
    """Compute lag-0-free per-channel whitened incoherent spectrogram.

    NEVER sums channels at lag 0 (fixes the y.mean(1) comb-filter bug!).
    For M >= 2, averages power *incoherently* across channels after per-channel
    median spectral whitening.
    """
    xm = _as_mc(x)
    M, N = xm.shape
    if fmax is None:
        fmax = min(50000.0, 0.48 * fs)
    if nperseg is None:
        # ~16 ms window (62.5 Hz bin resolution at 64/192 kHz, ~43 Hz at 44.1 kHz)
        target = int(round(0.016 * fs))
        nperseg = 1 << int(round(np.log2(max(256, target))))
    nperseg = min(nperseg, max(64, N))
    if hop is None:
        hop = max(16, int(round(0.002 * fs)))  # ~2 ms hop
    noverlap = max(0, nperseg - hop)

    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)
    sel_f = (freqs >= fmin) & (freqs <= fmax)
    f_out = freqs[sel_f]

    S_ch_db = []
    S_ch_lin = []
    t_out = None
    for m in range(M):
        f_ax, t_ax, Z = signal.stft(
            xm[m], fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros"
        )
        t_out = t_ax
        P = np.abs(Z[sel_f]) ** 2
        # Robust per-frequency background median
        bg = np.median(P, axis=1, keepdims=True) + 1e-30
        P_norm = P / bg
        P_db = 10.0 * np.log10(P_norm + 1e-12)
        if suppress_broadband and P_db.shape[0] > 8:
            # Subtract positive column median (broadband click/burst floor)
            col_med = np.maximum(np.median(P_db, axis=0, keepdims=True), 0.0)
            P_db = P_db - col_med
            P_norm = 10.0 ** (P_db / 10.0)
        S_ch_db.append(P_db)
        S_ch_lin.append(P_norm)

    S_ch_db_arr = np.stack(S_ch_db, axis=0)    # (M, F, T)
    S_ch_lin_arr = np.stack(S_ch_lin, axis=0)  # (M, F, T)
    # Incoherent average power across channels (lag-0 free!)
    S_incoh_lin = np.mean(S_ch_lin_arr, axis=0)
    S_incoh_db = 10.0 * np.log10(S_incoh_lin + 1e-12)

    return {
        "f": f_out,
        "t": t_out,
        "S_db": S_incoh_db,
        "S_lin": S_incoh_lin,
        "S_ch_db": S_ch_db_arr,
        "nperseg": nperseg,
        "hop": hop,
    }


def estimate_multichannel_propagation(
    x: np.ndarray,
    fs: float,
    f0: float,
    f1: float,
    tau_max_s: float = 0.0095,
    null_starts_s: Tuple[float, ...] = (0.020, 0.032, 0.044, 0.056),
) -> Optional[Dict[str, Any]]:
    """Lag-0-free multichannel cross-spectral coherence, rank-1 TDOA, triangle closure,
    and exact dB loss from buggy `y.mean(1)` lag-0 comb-filtering!
    """
    xm = _as_mc(x)
    M, N = xm.shape
    if M < 2 or N < 64:
        return None

    f_lo = max(100.0, float(f0))
    f_hi = min(0.48 * fs, max(float(f1), f_lo + 150.0))
    fl = max(0.15 * (f_hi - f_lo), 100.0)

    # Decimate to working rate >= 2.4 * (f_hi + fl) so FFT cross-correlations are 10-50x faster
    # with identical exact band-limited analytic cross-correlation and sub-microsecond timing!
    f_need = min(0.48 * fs, f_hi + fl)
    decim = max(1, int(fs // max(2.4 * f_need, 12000.0)))
    if decim > 1 and N // decim >= 64:
        x_w = signal.resample_poly(xm, 1, decim, axis=1)
        fs_w = fs / decim
    else:
        x_w = xm
        fs_w = fs

    N_w = x_w.shape[1]
    nf = 1 << int(np.ceil(np.log2(max(2 * N_w, int(round(0.16 * fs_w))))))
    win = np.hanning(N_w)
    # Use rfft (2x faster than full fft!) and zero negative freqs via complex ifft on compact grid
    Xr = np.fft.rfft(x_w * win[None, :], n=nf, axis=1)
    fr = np.fft.rfftfreq(nf, 1.0 / fs_w)

    w = np.clip((fr - (f_lo - fl)) / fl, 0.0, 1.0) * np.clip(((f_hi + fl) - fr) / fl, 0.0, 1.0)
    Xrw = Xr * w[None, :]
    # Analytic signal norm (positive freqs only, factor 2 cancels in normalized correlation)
    en = np.sqrt(np.sum(np.abs(Xrw) ** 2, axis=1)) + 1e-30

    # Zero-padded full complex spectrum length nf for exact analytic envelope cross-correlation
    lags = np.fft.fftfreq(nf, 1.0 / nf) / fs_w
    phys = np.abs(lags) <= tau_max_s
    null_masks = [(np.abs(lags) >= a) & (np.abs(lags) <= a + tau_max_s) for a in null_starts_s]

    pairs = list(itertools.combinations(range(M), 2))
    tau_pair: Dict[Tuple[int, int], float] = {}
    cohs: List[float] = []
    null_cohs: List[List[float]] = []

    buf = np.zeros(nf, dtype=np.complex128)
    n_pos = Xrw.shape[1]
    for i, j in pairs:
        buf[:] = 0.0
        buf[:n_pos] = Xrw[i] * np.conj(Xrw[j])
        cc = np.abs(np.fft.ifft(buf)) / (en[i] * en[j]) * nf
        cc_phys = np.where(phys, cc, -1.0)
        idx = int(np.argmax(cc_phys))
        tau_val = float(lags[idx])
        if 0 < idx < nf - 1:
            y0, y1, y2 = cc[idx - 1], cc[idx], cc[idx + 1]
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                tau_val += float(delta / fs_w)
        tau_pair[(i, j)] = tau_val
        cohs.append(float(cc[idx]))
        null_cohs.append([float(cc[nm].max()) if np.any(nm) else 0.0 for nm in null_masks])

    null_arr = np.asarray(null_cohs, dtype=np.float64)
    null_means = null_arr.mean(axis=0)
    mc_coh = float(np.mean(cohs))
    mc_coh_null = float(null_means.mean())
    mc_z = float((mc_coh - mc_coh_null) / (float(null_means.std()) + 0.02))

    # Triangle closure error (for M >= 3)
    closures_ms: List[float] = []
    if M >= 3:
        for a, b, c in itertools.combinations(range(M), 3):
            closures_ms.append(abs(tau_pair[(a, b)] + tau_pair[(b, c)] - tau_pair[(a, c)]) * 1e3)
    closure_ms = float(np.median(closures_ms)) if closures_ms else 0.0
    frac_zero = float(np.mean([abs(t) < 3e-5 for t in tau_pair.values()]))

    # Rank-1 least-squares per-channel delays tau_m
    A_ls = np.zeros((len(pairs), M - 1), dtype=np.float64)
    b_ls = np.zeros(len(pairs), dtype=np.float64)
    for row, (i, j) in enumerate(pairs):
        if i > 0:
            A_ls[row, i - 1] += 1.0
        if j > 0:
            A_ls[row, j - 1] -= 1.0
        b_ls[row] = tau_pair[(i, j)]
    tau_rel, _, _, _ = linalg.lstsq(A_ls, b_ls)
    tau_ch = np.concatenate([[0.0], tau_rel])
    tau_ch -= np.mean(tau_ch)

    # Measure EXACT dB loss from buggy lag-0 `y.mean(1)` comb-filtering vs delay-aligned sum!
    pos_f = (fr >= f_lo) & (fr <= f_hi)
    Xf = Xrw[:, pos_f]
    ff = fr[pos_f]
    P_lag0 = float(np.sum(np.abs(np.mean(Xf, axis=0)) ** 2))
    P_incoh = float(np.mean(np.sum(np.abs(Xf) ** 2, axis=1)))
    phase_plus = np.exp(+2j * np.pi * tau_ch[:, None] * ff[None, :])
    phase_minus = np.exp(-2j * np.pi * tau_ch[:, None] * ff[None, :])
    P_steer_plus = float(np.sum(np.abs(np.mean(Xf * phase_plus, axis=0)) ** 2))
    P_steer_minus = float(np.sum(np.abs(np.mean(Xf * phase_minus, axis=0)) ** 2))
    if P_steer_plus >= P_steer_minus:
        P_steered = P_steer_plus
        steer_sign = +1.0
    else:
        P_steered = P_steer_minus
        steer_sign = -1.0

    comb_loss_steered_db = float(10.0 * np.log10((P_steered + 1e-30) / (P_lag0 + 1e-30)))
    comb_loss_incoh_db = float(10.0 * np.log10((P_incoh + 1e-30) / (P_lag0 + 1e-30)))

    return {
        "mc_coherence": round(mc_coh, 4),
        "mc_coherence_null": round(mc_coh_null, 4),
        "mc_z": round(mc_z, 3),
        "closure_ms": round(closure_ms, 4),
        "frac_zero_lag": round(frac_zero, 3),
        "tau_ch_ms": [round(float(v * 1e3 * steer_sign), 4) for v in tau_ch],
        "tau_pairs_ms": [round(float(tau_pair[p] * 1e3), 4) for p in pairs],
        "comb_loss_steered_db": round(comb_loss_steered_db, 2),
        "comb_loss_incoh_db": round(comb_loss_incoh_db, 2),
    }


# ---------------------------------------------------------------------------
# Step 4: Local Whitening + Closed-Form Complex B-Spline Harmonic Oscillator
#         vs. Sparse Multipath Impulse CLEAN (Delta-BIC in bits)
# ---------------------------------------------------------------------------

def _whiten_event_segment(
    xm: np.ndarray,
    fs: float,
    i0: int,
    i1: int,
    f_lo: float,
    f_hi: float,
    clip_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, np.ndarray, int]:
    """Locally Welch-whiten event slice [i0:i1] using surround context in xm,
    decimated to working rate fs_work >= 2.1 * f_hi so active band fills Nyquist
    and noise samples have exact unit variance (Var = 1 per independent DOF).

    Returns (y_white [M, N_ev_w], fs_work, psd_bg_scale [M, F_w], n_dof_per_ch).
    """
    M, N_tot = xm.shape
    x_use = _interpolate_clipped(xm, clip_mask) if clip_mask is not None else xm

    # Choose integer decimation factor so fs_work >= 2.2 * f_hi
    decim = max(1, int(fs // max(2.25 * f_hi, 8000.0)))
    # Keep decim reasonable and exact
    if decim > 1:
        # Anti-aliased polyphase decimation
        x_work = signal.resample_poly(x_use, 1, decim, axis=1)
        fs_work = fs / decim
        i0_w = int(round(i0 / decim))
        i1_w = max(i0_w + 32, int(round(i1 / decim)))
        i1_w = min(i1_w, x_work.shape[1])
    else:
        x_work = x_use
        fs_work = fs
        i0_w, i1_w = i0, i1

    N_w = x_work.shape[1]
    N_ev = i1_w - i0_w
    if N_ev < 32:
        return np.zeros((M, max(N_ev, 32)), dtype=np.float64), fs_work, np.ones((M, 1)), 32

    # Estimate robust background PSD from surround (leaving 50 ms guard around event)
    guard = int(round(0.05 * fs_work))
    pre = x_work[:, :max(0, i0_w - guard)]
    post = x_work[:, min(N_w, i1_w + guard):]
    bg_segs = [s for s in (pre, post) if s.shape[1] >= 128]

    nfft_ev = 1 << int(np.ceil(np.log2(max(N_ev, 256))))
    freqs_ev = np.fft.rfftfreq(nfft_ev, 1.0 / fs_work)

    # Welch PSD on surround (or full segment with median across frames if no surround)
    nper_bg = min(1024, max(128, 1 << int(np.floor(np.log2(max(128, N_ev // 2))))))
    psd_ev = np.zeros((M, freqs_ev.size), dtype=np.float64)

    for m in range(M):
        if bg_segs:
            psds = []
            for seg in bg_segs:
                np_s = min(nper_bg, seg.shape[1])
                f_b, P_b = signal.welch(
                    seg[m], fs=fs_work, nperseg=np_s, noverlap=np_s // 2, average="median"
                )
                psds.append(np.interp(freqs_ev, f_b, P_b))
            P_bg = np.median(np.stack(psds, axis=0), axis=0)
        else:
            np_s = min(nper_bg, N_w)
            f_b, P_b = signal.welch(
                x_work[m], fs=fs_work, nperseg=np_s, noverlap=np_s // 2, average="median"
            )
            P_bg = np.interp(freqs_ev, f_b, P_b)
        # Floor PSD to prevent blowing up stopbands / zeros
        in_b = (freqs_ev >= f_lo) & (freqs_ev <= min(f_hi, 0.48 * fs_work))
        med_in = float(np.median(P_bg[in_b])) if np.any(in_b) else float(np.median(P_bg))
        P_bg = np.maximum(P_bg, max(med_in * 1e-4, 1e-24))
        psd_ev[m] = P_bg

    # Smooth bandpass whitening transfer function H(f) = W_bp(f) / sqrt(PSD_bg(f))
    f_hi_eff = min(f_hi, 0.47 * fs_work)
    tr_lo = max(50.0, 0.15 * f_lo)
    tr_hi = max(200.0, 0.05 * f_hi_eff)
    bp = (
        np.clip((freqs_ev - (f_lo - tr_lo)) / tr_lo, 0.0, 1.0)
        * np.clip(((f_hi_eff + tr_hi) - freqs_ev) / tr_hi, 0.0, 1.0)
    )
    # Effective bandwidth fraction (for exact Parseval unit-variance DOF calibration!)
    bw_frac = float(np.mean(bp ** 2))
    bw_frac = max(bw_frac, 0.05)

    # Whiten event + small edge pad to avoid circular wrap
    pad_e = min(128, i0_w, N_w - i1_w)
    ev_pad = x_work[:, i0_w - pad_e:i1_w + pad_e]
    N_pad = ev_pad.shape[1]
    nf_p = 1 << int(np.ceil(np.log2(max(N_pad, 256))))
    fr_p = np.fft.rfftfreq(nf_p, 1.0 / fs_work)
    bp_p = np.interp(fr_p, freqs_ev, bp)

    y_white = np.zeros((M, N_ev), dtype=np.float64)
    for m in range(M):
        P_p = np.interp(fr_p, freqs_ev, psd_ev[m])
        # Normalization: for stationary noise with one-sided PSD P(f) [power/Hz],
        # Parseval gives Var(ifft(X / sqrt(P * fs_work / 2))) = bw_frac.
        # Dividing by sqrt(bw_frac) makes per-sample variance = 1.0 on background noise,
        # and scaling by sqrt(bw_frac) makes sum(y^2) = chi^2_{N_dof} with N_dof = bw_frac * N_ev!
        H = bp_p / np.sqrt(P_p * (fs_work * 0.5) + 1e-30)
        X_p = np.fft.rfft(ev_pad[m], n=nf_p)
        yw_pad = np.fft.irfft(X_p * H, n=nf_p)[:N_pad]
        yw = yw_pad[pad_e:pad_e + N_ev]

        # Empirical robust surround variance calibration (guarantees exact unit-noise
        # scaling even under non-Gaussian ambient noise or Welch bias!)
        if bg_segs:
            bg_ref = np.concatenate([s[m] for s in bg_segs])
            nb = min(bg_ref.size, int(round(0.6 * fs_work)))
            bg_ref = bg_ref[:nb]
            nf_b = 1 << int(np.ceil(np.log2(max(nb, 256))))
            fr_b = np.fft.rfftfreq(nf_b, 1.0 / fs_work)
            H_b = np.interp(fr_b, freqs_ev, bp) / np.sqrt(
                np.interp(fr_b, freqs_ev, psd_ev[m]) * (fs_work * 0.5) + 1e-30
            )
            bg_w = np.fft.irfft(np.fft.rfft(bg_ref, n=nf_b) * H_b, n=nf_b)[:nb]
            # Robust scale using MAD so stray clicks in surround don't inflate noise floor!
            sig_bg = _mad_sigma(bg_w)
            if sig_bg > 1e-8:
                # Target std = sqrt(bw_frac) so E[sum(y_white^2)] = bw_frac * N_ev = N_dof!
                yw = yw * (math.sqrt(bw_frac) / sig_bg)
        y_white[m] = yw

    n_dof = max(16, int(round(bw_frac * N_ev)))
    return y_white, fs_work, psd_ev, n_dof


# ---------------------------------------------------------------------------
# Cross-Domain Dimensionless Time-Scale Presets (v4.0)
# Maps any taxon's vocal band cleanly into the 0.3-46 kHz virtual dolphin band
# via fs_virtual = fs * scale_factor (exact sample-for-sample invariance!).
# ---------------------------------------------------------------------------

DOMAIN_PRESETS: Dict[str, Dict[str, float]] = {
    "dolphin": {"scale_factor": 1.0, "fmin": 300.0, "fmax": 50000.0, "min_dur_s": 0.08},
    "orca": {"scale_factor": 2.0, "fmin": 300.0, "fmax": 25000.0, "min_dur_s": 0.12},
    "baleen": {"scale_factor": 60.0, "fmin": 10.0, "fmax": 800.0, "min_dur_s": 2.5},
    "bird": {"scale_factor": 1.0, "fmin": 500.0, "fmax": 14000.0, "min_dur_s": 0.05},
    "bat": {"scale_factor": 0.125, "fmin": 12000.0, "fmax": 180000.0, "min_dur_s": 0.003},
}


def resolve_domain_scale(domain: Optional[str] = None, scale_factor: Optional[float] = None) -> float:
    """Resolve effective dimensionless time-scale factor (`fs_virtual = fs * scale_factor`)."""
    if scale_factor is not None:
        sc = float(scale_factor)
        if sc <= 0.0:
            raise ValueError(f"scale_factor must be > 0, got {sc}")
        return sc
    if domain is not None:
        key = str(domain).strip().lower()
        if key not in DOMAIN_PRESETS:
            raise ValueError(f"Unknown domain {domain!r}; choose from {sorted(DOMAIN_PRESETS)}")
        return float(DOMAIN_PRESETS[key]["scale_factor"])
    return 1.0


def _extract_ridge_in_box(
    y_white: np.ndarray,
    fs_work: float,
    f0: float,
    f1: float,
    contour_t: Optional[np.ndarray] = None,
    contour_f: Optional[np.ndarray] = None,
    t0_ref: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract or refine instantaneous fundamental frequency track f_track(t) inside [f0, f1].

    v4.0 upgrades:
      - Adaptive chirp-rate STFT windowing (`sigma_opt ~ 1/sqrt(|alpha|)`) & dynamic Viterbi
        slope ceiling for ultra-fast sweeps (60-250+ kHz/s) and ultra-short chirps (35-70 ms).
      - Gardner & Magnasco (2006) reassigned instantaneous-frequency refinement (`f_ins = f_k -
        (fs/2pi) Im(Z_dh / Z_h)`) along the Viterbi ridge for high-sweep-rate precision.
      - Tighter crossing-safe guide corridor when neural contours are supplied.
    """
    M, N = y_white.shape
    dur = max(N / fs_work, 1e-4)
    t_samples = np.arange(N, dtype=np.float64) / fs_work

    has_guide = (contour_t is not None and contour_f is not None and len(contour_t) >= 2)
    guide_t = guide_f = None
    if has_guide:
        ct = np.asarray(contour_t, dtype=np.float64) - t0_ref
        cf = np.asarray(contour_f, dtype=np.float64)
        order = np.argsort(ct)
        guide_t, guide_f = ct[order], cf[order]

    # Estimate implied sweep rate to select uncertainty-optimal STFT window (Gardner & Magnasco 2006)
    # Guard against wide low-frequency boxes ([300, 8000 Hz]) falsely triggering fast-chirp mode!
    est_rate_hz_s = abs(float(f1) - float(f0)) / max(dur, 0.02)
    is_fast_or_short = (
        (dur < 0.070)
        or (est_rate_hz_s > 45000.0)
        or (est_rate_hz_s > 28000.0 and float(f0) >= 2000.0 and (float(f1) - float(f0)) >= 2500.0)
    )

    if is_fast_or_short:
        # Optimal window duration ~ 1 / sqrt(|alpha|), bounded to [2.5 ms, 12 ms]
        win_opt_s = float(np.clip(1.3 / math.sqrt(max(est_rate_hz_s, 10000.0)), 0.0028, min(0.012, 0.45 * dur)))
        nperseg = 1 << int(round(np.log2(max(64, min(N, int(round(win_opt_s * fs_work)))))))
        hop = max(16, min(nperseg // 4, int(round(0.0015 * fs_work))))
    else:
        nperseg = 1 << int(round(np.log2(max(128, min(N, int(round(0.020 * fs_work)))))))
        if f1 <= 4500.0:
            nperseg = min(N, max(nperseg, 1 << int(round(np.log2(max(256, int(round(0.032 * fs_work))))))))
        hop = max(16, int(round(0.004 * fs_work)))
    noverlap = max(0, nperseg - hop)

    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs_work)
    margin = max(180.0, 0.12 * (f1 - f0))
    f_lo = max(150.0, f0 - margin)
    f_hi = min(0.47 * fs_work, f1 + margin)
    sel = (freqs >= f_lo) & (freqs <= f_hi)
    if np.sum(sel) < 3:
        if has_guide:
            return t_samples, np.clip(np.interp(t_samples, guide_t, guide_f), max(100.0, 0.5 * f0), min(0.47 * fs_work, 1.5 * f1))
        f_mid = 0.5 * (f0 + f1)
        return t_samples, np.full(N, f_mid, dtype=np.float64)

    f_sub = freqs[sel]
    P_sum = None
    Z_h_sum = None
    Z_dh_sum = None
    t_ax = None
    win_h = np.hanning(nperseg)
    # Derivative of Hann window dh/dt for Gardner-Magnasco instantaneous-frequency reassignment
    win_dh = np.gradient(win_h) * fs_work if is_fast_or_short else None
    dh_norm_ratio = (
        math.sqrt(float(np.sum(win_dh ** 2)) / (float(np.sum(win_h ** 2)) + 1e-30))
        if win_dh is not None
        else 1.0
    )

    for m in range(M):
        _, t_ax, Z = signal.stft(
            y_white[m], fs=fs_work, window=win_h, nperseg=nperseg, noverlap=noverlap,
            boundary="zeros", scaling="psd",
        )
        Zs = Z[sel]
        Pm = np.abs(Zs) ** 2
        P_sum = Pm if P_sum is None else (P_sum + Pm)
        if is_fast_or_short and win_dh is not None:
            _, _, Zd = signal.stft(
                y_white[m], fs=fs_work, window=win_dh, nperseg=nperseg, noverlap=noverlap,
                boundary="zeros", scaling="psd",
            )
            # Energy-weighted reassigned instantaneous frequency numerator: Im(Z_dh * conj(Z_h))
            num_m = np.imag(Zd[sel] * np.conj(Zs)) * dh_norm_ratio
            Z_dh_sum = num_m if Z_dh_sum is None else (Z_dh_sum + num_m)
            Z_h_sum = Pm if Z_h_sum is None else (Z_h_sum + Pm)

    P_log = np.log(P_sum / M + 1e-12)
    P_score = P_log.copy()
    if has_guide and t_ax is not None:
        f_g_ax = np.interp(t_ax, guide_t, guide_f)
        diff_hz = f_sub[:, None] - f_g_ax[None, :]
        # Tighter crossing-safe guide corridor (+-140 Hz quadratic + hard wall outside +-380 Hz)
        P_score -= 0.5 * (diff_hz / 150.0) ** 2 + np.where(np.abs(diff_hz) > 380.0, 8.0, 0.0)
    F_n, T_n = P_log.shape
    if T_n < 2:
        f_best = float(f_sub[int(np.argmax(P_score[:, 0]))])
        return t_samples, np.full(N, f_best, dtype=np.float64)

    # Viterbi DP ridge tracker with dynamic chirp-rate jump budget!
    df = float(f_sub[1] - f_sub[0])
    dt = float(t_ax[1] - t_ax[0]) if T_n > 1 else (hop / fs_work)
    if is_fast_or_short:
        rate_cap = max(60000.0, 2.5 * est_rate_hz_s)
        max_jump = max(3, min(F_n // 2 + 1, int(math.ceil(rate_cap * dt / max(df, 1.0)))))
        pen_scale = 0.04  # light jump penalty so steep 60-250 kHz/s ramps track effortlessly!
    else:
        max_jump = max(2, min(12, int(math.ceil((25000.0 if f1 > 4500 else 12000.0) * dt / max(df, 1.0)))))
        pen_scale = 0.18

    dp = np.zeros_like(P_score)
    back = np.zeros((F_n, T_n), dtype=np.int32)
    dp[:, 0] = P_score[:, 0]

    for t_i in range(1, T_n):
        prev = dp[:, t_i - 1]
        for f_i in range(F_n):
            lo = max(0, f_i - max_jump)
            hi = min(F_n, f_i + max_jump + 1)
            offs = np.arange(lo, hi) - f_i
            scores = prev[lo:hi] - pen_scale * (offs * offs)
            best_rel = int(np.argmax(scores))
            dp[f_i, t_i] = P_score[f_i, t_i] + scores[best_rel]
            back[f_i, t_i] = lo + best_rel

    path = np.zeros(T_n, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t_i in range(T_n - 2, -1, -1):
        path[t_i] = back[path[t_i + 1], t_i + 1]

    # Sub-bin frequency refinement: Gardner-Magnasco IF reassignment for fast chirps,
    # parabolic log-power interpolation for standard whistles!
    f_ridge = np.zeros(T_n, dtype=np.float64)
    for t_i in range(T_n):
        k = path[t_i]
        fk = f_sub[k]
        if is_fast_or_short and Z_dh_sum is not None and Z_h_sum is not None:
            denom_z = float(Z_h_sum[k, t_i])
            if denom_z > 1e-12:
                df_reass = -float(Z_dh_sum[k, t_i]) / (2.0 * np.pi * denom_z)
                fk += float(np.clip(df_reass, -1.25 * df, 1.25 * df))
        elif 0 < k < F_n - 1:
            y0, y1, y2 = P_log[k - 1, t_i], P_log[k, t_i], P_log[k + 1, t_i]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-12:
                fk += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) * df
        f_ridge[t_i] = fk

    if T_n >= 5 and not is_fast_or_short:
        f_ridge = ndimage.median_filter(f_ridge, size=3, mode="nearest")
    elif T_n >= 7:
        # Gentle Savitzky-Golay preserves linear/quadratic steep chirps without flattening!
        f_ridge = signal.savgol_filter(f_ridge, window_length=5, polyorder=2, mode="interp")
    f_track = np.interp(t_samples, t_ax, f_ridge)
    return t_samples, np.clip(f_track, f_lo, f_hi)


def _bspline_sparse_weights(N: int, fs_work: float, knot_dt: float = 0.025):
    """Exact O(N) sparse representation of smooth raised-cosine B-spline partition of unity.

    Every sample n falls between knot idx[n] and idx[n]+1 with weights w0[n] and w1[n] = 1 - w0[n].
    Returns (n_knots, idx, w0, w1, G_tridiag, D2) where G_tridiag = 0.5 * (B @ B.T) is exact
    for harmonic carriers (k*f0 >> 1/knot_dt).
    """
    dur = (N - 1) / fs_work if N > 1 else 0.0
    n_knots = max(3, int(round(dur / knot_dt)) + 1)
    n_knots = min(n_knots, max(3, N // 16))
    u = np.linspace(0.0, n_knots - 1.0, N)
    idx = np.minimum(np.floor(u).astype(np.int32), n_knots - 2)
    frac = u - idx
    w0 = 0.5 * (1.0 + np.cos(np.pi * frac))
    w1 = 1.0 - w0

    # Exact Gram matrix B @ B.T (tridiagonal!) in O(N) via bincount!
    diag = np.bincount(idx, weights=w0 * w0, minlength=n_knots) + np.bincount(
        idx + 1, weights=w1 * w1, minlength=n_knots
    )
    off = np.bincount(idx, weights=w0 * w1, minlength=n_knots - 1)
    BBt = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    G_base = 0.5 * BBt

    D2 = np.zeros((max(1, n_knots - 2), n_knots), dtype=np.float64)
    for i in range(n_knots - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    return n_knots, idx, w0, w1, G_base, D2


def _fit_tonal_bspline(
    y_white: np.ndarray,
    fs_work: float,
    f_track: np.ndarray,
    n_dof_per_ch: int,
    tau_ch_s: Optional[np.ndarray] = None,
    knot_dt: float = 0.025,
    max_harmonics: int = 4,
    ridge_lam: float = 0.05,
    refine_phase: bool = True,
    max_df_refine: float = 220.0,
) -> Dict[str, Any]:
    """O(N) Closed-form Delay-Aligned Complex B-Spline Harmonic Oscillator fit on whitened audio.

    Model per channel m:
      s_m(t) = Re{ sum_{k=1..K} (sum_b w_{m,k,b} B_b(t)) exp(i k phi(t - tau_m)) }
    Uses exact O(N) sparse 2-knot gather/scatter + tridiagonal Cholesky solve.
    Selects optimal K* in {1..max_harmonics} maximizing Delta-BIC_tonal (bits), and
    for M >= 2 also computes exact contour-aligned SNR loss of buggy `y.mean(1)` lag-0
    summation vs. single-channel and delay-aligned 4-channel coherent beamforming!
    """
    M, N = y_white.shape
    t = np.arange(N, dtype=np.float64) / fs_work
    n_knots, idx, w0, w1, G_base, D2 = _bspline_sparse_weights(N, fs_work, knot_dt=knot_dt)
    pen_mat = D2.T @ D2
    diag_scale = float(np.mean(np.diag(G_base))) + 1e-12
    G_reg = G_base + ridge_lam * diag_scale * pen_mat + 1e-6 * diag_scale * np.eye(n_knots)
    c_fac = linalg.cho_factor(G_reg, lower=True)
    d_eff_ch = 2.0 * float(np.trace(linalg.cho_solve(c_fac, G_base)))

    f_max_track = float(np.max(f_track))
    K_max = min(max_harmonics, max(1, int(0.46 * fs_work / max(f_max_track, 100.0))))
    e_total_y = float(np.sum(y_white ** 2))

    def _solve_k_mat(phi_mat: np.ndarray, k: int, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        S_hat = np.empty_like(target)
        C_env = np.empty((M, N), dtype=np.complex128)
        for m in range(M):
            ang = k * phi_mat[m]
            cos_k = np.cos(ang)
            sin_k = np.sin(ang)
            yr = target[m] * cos_k
            yi = -target[m] * sin_k
            rr = np.bincount(idx, weights=w0 * yr, minlength=n_knots) + np.bincount(
                idx + 1, weights=w1 * yr, minlength=n_knots
            )
            ri = np.bincount(idx, weights=w0 * yi, minlength=n_knots) + np.bincount(
                idx + 1, weights=w1 * yi, minlength=n_knots
            )
            wr = linalg.cho_solve(c_fac, rr)
            wi = linalg.cho_solve(c_fac, ri)
            cr = w0 * wr[idx] + w1 * wr[idx + 1]
            ci = w0 * wi[idx] + w1 * wi[idx + 1]
            S_hat[m] = cr * cos_k - ci * sin_k
            C_env[m] = cr + 1j * ci
        return S_hat, C_env

    def _build_and_refine_phi(tau_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi_base = 2.0 * np.pi * np.cumsum(f_track) / fs_work
        phis = np.empty((M, N), dtype=np.float64)
        for m in range(M):
            if abs(float(tau_vec[m])) > 1e-7:
                phis[m] = np.interp(np.clip(t - tau_vec[m], t[0], t[-1]), t, phi_base)
            else:
                phis[m] = phi_base
        S1, C1 = _solve_k_mat(phis, 1, y_white)
        if refine_phase and N > 64:
            sm = max(5, int(round(0.018 * fs_work)) | 1)
            phis_new = phis.copy()
            for m in range(M):
                dc = np.diff(C1[m]) * fs_work
                cm = 0.5 * (C1[m, :-1] + C1[m, 1:])
                df = np.clip(
                    np.imag(dc * np.conj(cm)) / (2.0 * np.pi * (np.abs(cm) ** 2 + 1e-12)),
                    -max_df_refine,
                    max_df_refine,
                )
                df_s = ndimage.uniform_filter1d(df, size=sm, mode="nearest")
                phis_new[m] = phis[m] + 2.0 * np.pi * np.cumsum(np.r_[df_s, df_s[-1:]]) / fs_work
            S1_new, C1_new = _solve_k_mat(phis_new, 1, y_white)
            if float(np.sum((y_white - S1_new) ** 2)) < float(np.sum((y_white - S1) ** 2)):
                return phis_new, S1_new, C1_new
        return phis, S1, C1

    # Select best delay-alignment sign (+tau, -tau, or 0) on k=1
    tau_cands = [np.zeros(M, dtype=np.float64)]
    if M >= 2 and tau_ch_s is not None and np.max(np.abs(tau_ch_s)) > 1e-5:
        tau_arr = np.asarray(tau_ch_s, dtype=np.float64)
        tau_cands.extend([tau_arr, -tau_arr])

    best_e1 = -1.0
    best_pack = None
    best_tau = tau_cands[0]
    for tv in tau_cands:
        ph, s1, c1 = _build_and_refine_phi(tv)
        e1 = e_total_y - float(np.sum((y_white - s1) ** 2))
        if e1 > best_e1:
            best_e1 = e1
            best_pack = (ph, s1, c1)
            best_tau = tv
    phis, S1, C1 = best_pack

    # Update effective f_track from mean refined phase derivative
    f_track_ref = np.clip(np.mean(np.diff(phis, axis=1), axis=0) * fs_work / (2.0 * np.pi), 100.0, 0.46 * fs_work)
    f_track_ref = np.r_[f_track_ref, f_track_ref[-1:]]

    # Measure EXACT contour-aligned comb-filter SNR loss of buggy `y.mean(1)` vs 1-ch & steered 4-ch!
    comb_contour_metrics: Optional[Dict[str, float]] = None
    if M >= 2:
        # Lag-0 mean signal y_lag0 = mean_m(y_white[m]); noise var = 1/M -> scale by sqrt(M) for unit noise!
        y_lag0 = np.mean(y_white, axis=0, keepdims=True) * math.sqrt(M)
        phi_mean = np.mean(phis, axis=0)
        ang0 = phi_mean
        ck0, sk0 = np.cos(ang0), np.sin(ang0)
        yr0, yi0 = y_lag0[0] * ck0, -y_lag0[0] * sk0
        rr0 = np.bincount(idx, weights=w0 * yr0, minlength=n_knots) + np.bincount(idx + 1, weights=w1 * yr0, minlength=n_knots)
        ri0 = np.bincount(idx, weights=w0 * yi0, minlength=n_knots) + np.bincount(idx + 1, weights=w1 * yi0, minlength=n_knots)
        wr0, wi0 = linalg.cho_solve(c_fac, rr0), linalg.cho_solve(c_fac, ri0)
        s_lag0 = (w0 * wr0[idx] + w1 * wr0[idx + 1]) * ck0 - (w0 * wi0[idx] + w1 * wi0[idx + 1]) * sk0
        e_lag0 = max(0.0, float(np.sum(y_lag0 ** 2) - np.sum((y_lag0[0] - s_lag0) ** 2)))

        # Per-channel incoherent average signal energy (unit noise per channel)
        e_1ch = max(0.0, best_e1 / M)
        # Coherent delay-aligned 4-channel beamformer energy: sum_t (sum_m |C1[m,t]|)^2 / (2 M)
        # Note: ||S1[m]||^2 ~ 0.5 * sum_t |C1[m,t]|^2, so coherent sum across M equal-noise channels
        # achieves 0.5 * sum_t (sum_m |C1[m,t]|)^2 / M (exact +6.02 dB array gain for M=4!).
        e_steered = float(0.5 * np.sum(np.sum(np.abs(C1), axis=0) ** 2) / M)

        snr_1ch_db = 10.0 * math.log10(max(e_1ch / max(d_eff_ch, 1.0), 1e-4))
        snr_lag0_db = 10.0 * math.log10(max(e_lag0 / max(d_eff_ch, 1.0), 1e-4))
        snr_steered_db = 10.0 * math.log10(max(e_steered / max(d_eff_ch, 1.0), 1e-4))
        comb_contour_metrics = {
            "snr_1ch_db": round(snr_1ch_db, 2),
            "snr_lag0_mean_db": round(snr_lag0_db, 2),
            "snr_steered_db": round(snr_steered_db, 2),
            "comb_loss_vs_1ch_db": round(snr_1ch_db - snr_lag0_db, 2),
            "comb_loss_vs_steered_db": round(snr_steered_db - snr_lag0_db, 2),
        }

    # Fit harmonics k = 2..K_max sequentially
    n_dof_tot = M * n_dof_per_ch
    ln_n = math.log(max(n_dof_tot, 16))
    d_contour = 0.5 * n_knots

    rem = y_white - S1
    s_harmonics: List[np.ndarray] = [S1]
    c_harmonics: List[np.ndarray] = [C1]
    d_harmonics: List[float] = [M * d_eff_ch]
    e_harmonics: List[float] = [max(0.0, best_e1)]

    for k in range(2, K_max + 1):
        S_k, C_k = _solve_k_mat(phis, k, rem)
        e_before = float(np.sum(rem ** 2))
        e_after = float(np.sum((rem - S_k) ** 2))
        dE = max(0.0, e_before - e_after)
        s_harmonics.append(S_k)
        c_harmonics.append(C_k)
        d_harmonics.append(M * d_eff_ch)
        e_harmonics.append(dE)
        rem = rem - S_k

    # Select optimal active harmonic prefix K* in 1..K_max maximizing Delta-BIC
    best_bic = -1e18
    best_k = 1
    cum_e = 0.0
    cum_d = d_contour
    for k_idx in range(K_max):
        cum_e += e_harmonics[k_idx]
        cum_d += d_harmonics[k_idx]
        bic_k = (cum_e - cum_d * ln_n) / (2.0 * math.log(2.0))
        if k_idx == 0 or bic_k > best_bic:
            best_bic = bic_k
            best_k = k_idx + 1

    s_best = np.zeros_like(y_white)
    for k_idx in range(best_k):
        s_best += s_harmonics[k_idx]

    e_explained_tonal = float(max(0.0, e_total_y - float(np.sum((y_white - s_best) ** 2))))
    d_total = d_contour + sum(d_harmonics[:best_k])
    delta_bic_tonal = (e_explained_tonal - d_total * ln_n) / (2.0 * math.log(2.0))

    # Excess harmonic energy in k = 5..8 (burst-pulse ladder check!)
    e_high_harm = 0.0
    K_hi_max = min(8, int(0.46 * fs_work / max(float(np.max(f_track_ref)), 100.0)))
    if K_hi_max >= 5:
        rem_hi = y_white - s_best
        for k in range(5, K_hi_max + 1):
            S_k, _ = _solve_k_mat(phis, k, rem_hi)
            e_before = float(np.sum(rem_hi ** 2))
            e_after = float(np.sum((rem_hi - S_k) ** 2))
            e_high_harm += max(0.0, (e_before - e_after) - M * d_eff_ch)
            rem_hi = rem_hi - S_k
    harm_high_ratio = float(e_high_harm / (e_explained_tonal + 1e-6))

    # Harmonic Phase Locking (HPL) between k=1 and k=2
    hpl_21 = 0.0
    if len(c_harmonics) >= 2:
        c1, c2 = c_harmonics[0], c_harmonics[1]
        w_ph = np.abs(c1) * np.abs(c2)
        if float(np.sum(w_ph)) > 1e-9:
            cross = c2 * np.conj(c1) ** 2
            unit = cross / (np.abs(cross) + 1e-24)
            r_ch = [float(np.abs(np.sum(w_ph[m] * unit[m])) / (np.sum(w_ph[m]) + 1e-12)) for m in range(M)]
            hpl_21 = float(np.mean(r_ch))

    tonal_snr_lin = max(0.0, e_explained_tonal / max(d_total, 1.0) - 1.0)
    tonal_snr_db = float(10.0 * math.log10(tonal_snr_lin + 1e-6)) if tonal_snr_lin > 0 else -20.0
    e_excess_total = max(e_total_y - n_dof_tot, 1e-6)
    tonal_var_frac = float(np.clip(e_explained_tonal / e_excess_total, 0.0, 1.5))

    # Envelope flatness (middle 80% CV of |C1|) for active-sonar flat-top Tukey discrimination
    amp1 = np.mean(np.abs(C1), axis=0)
    m_lo = max(0, int(0.10 * N))
    m_hi = min(N, max(m_lo + 4, int(0.90 * N)))
    amp_mid = amp1[m_lo:m_hi]
    env_cv = float(np.std(amp_mid) / (float(np.mean(amp_mid)) + 1e-12))

    return {
        "delta_bic_tonal": float(delta_bic_tonal),
        "best_k": int(best_k),
        "e_explained": float(e_explained_tonal),
        "d_eff": float(d_total),
        "tonal_var_frac": float(tonal_var_frac),
        "tonal_snr_db": float(tonal_snr_db),
        "harm_high_ratio": float(harm_high_ratio),
        "hpl_21": float(hpl_21),
        "env_cv": float(env_cv),
        "f_track": f_track_ref,
        "phis": phis,
        "best_tau_s": best_tau,
        "s_white": s_best,
        "s_harm_energies": [round(float(v), 2) for v in e_harmonics],
        "comb_contour": comb_contour_metrics,
    }


def _build_bandlimited_dirac_atoms(fs_work: float, f_lo: float, f_hi: float) -> List[np.ndarray]:
    """Build exact unit-norm flat-spectrum band-limited Dirac delta + Hilbert quadrature pair
    spanning [f_lo, f_hi]. Strictly broadband time-localized impulse atoms (cannot alias
    into narrowband 1-2 kHz tonal sine waves!).
    """
    hw = max(8, min(64, int(round(1.5e-3 * fs_work))))
    L = 2 * hw + 1
    nf = 1 << int(np.ceil(np.log2(L * 2)))
    fr = np.fft.rfftfreq(nf, 1.0 / fs_work)
    f_hi_e = min(f_hi, 0.46 * fs_work)
    tr_lo = max(50.0, 0.15 * f_lo)
    tr_hi = max(200.0, 0.05 * f_hi_e)
    bp = np.clip((fr - (f_lo - tr_lo)) / tr_lo, 0.0, 1.0) * np.clip(((f_hi_e + tr_hi) - fr) / tr_hi, 0.0, 1.0)
    c = nf // 2
    win = np.hanning(L)

    imp0 = np.fft.fftshift(np.fft.irfft(bp, n=nf))
    g0 = imp0[c - hw:c + hw + 1] * win
    g0 -= np.mean(g0)
    g0 /= float(np.linalg.norm(g0)) + 1e-12

    imp1 = np.fft.fftshift(np.fft.irfft(-1j * bp, n=nf))
    g1 = imp1[c - hw:c + hw + 1] * win
    g1 -= np.mean(g1)
    g1 /= float(np.linalg.norm(g1)) + 1e-12
    return [g0, g1]


def _fit_impulse_clean(
    y_white: np.ndarray,
    fs_work: float,
    n_dof_per_ch: int,
    f_lo: float = 300.0,
    f_hi: Optional[float] = None,
    max_pulses: int = 240,
) -> Dict[str, Any]:
    """Sparse Broadband Impulse Train CLEAN (H_imp) on locally whitened audio.

    Uses exact band-limited Dirac-delta quadrature atoms [g_even, g_odd] with flat
    spectrum across [f_lo, f_hi]. Broadband clicks and low-pass-filtered (< 8 kHz)
    off-axis burst pulses match these impulses with ~85-95% efficiency, while continuous
    narrowband tonal whistles (including 0.8-2 kHz Type B!) have O(1/(B*T)) overlap.
    """
    M, N = y_white.shape
    if f_hi is None:
        f_hi = 0.46 * fs_work
    n_dof_tot = M * n_dof_per_ch
    ln_n = math.log(max(n_dof_tot, 16))

    atoms = _build_bandlimited_dirac_atoms(fs_work, f_lo, f_hi)
    hw = atoms[0].size // 2
    nf_c = 1 << int(np.ceil(np.log2(N + 2 * hw + 1)))
    atom_ffts = []
    for g in atoms:
        g_pad = np.zeros(nf_c, dtype=np.float64)
        g_pad[:hw + 1] = g[hw:]
        if hw > 0:
            g_pad[-hw:] = g[:hw]
        atom_ffts.append(np.conj(np.fft.rfft(g_pad)))

    # 2.5 effective params per quadrature impulse (time + 2 quadrature amps)
    per_pulse_pen = 2.5 * ln_n
    min_sep = max(3, int(round(0.45e-3 * fs_work)))
    amp_thr = math.sqrt(per_pulse_pen)

    s_imp = np.zeros_like(y_white)
    total_e = 0.0
    total_pulses = 0
    pulse_indices_work: List[List[int]] = []

    for m in range(M):
        rem = y_white[m].copy()
        n_pulses_m = 0
        peaks_m: List[int] = []
        for _pass in range(4):
            if n_pulses_m >= max_pulses:
                break
            R_fft = np.fft.rfft(rem, n=nf_c)
            c0 = np.fft.irfft(R_fft * atom_ffts[0], n=nf_c)[:N]
            c1 = np.fft.irfft(R_fft * atom_ffts[1], n=nf_c)[:N]
            env = np.sqrt(c0 * c0 + c1 * c1)

            peaks, _ = signal.find_peaks(env, height=amp_thr, distance=min_sep)
            if peaks.size == 0:
                break
            order = np.argsort(env[peaks])[::-1]
            added_this_pass = 0
            for pk in peaks[order]:
                if n_pulses_m >= max_pulses:
                    break
                a = max(0, pk - hw)
                b = min(N, pk + hw + 1)
                ga = a - (pk - hw)
                gb = ga + (b - a)
                g0s = atoms[0][ga:gb]
                g1s = atoms[1][ga:gb]
                n0 = float(np.dot(g0s, g0s))
                n1 = float(np.dot(g1s, g1s))
                if n0 < 0.25 or n1 < 0.25:
                    continue
                r_seg = rem[a:b]
                a0 = float(np.dot(r_seg, g0s)) / n0
                a1 = float(np.dot(r_seg, g1s)) / n1
                sub = a0 * g0s + a1 * g1s
                dE = float(np.sum(r_seg ** 2) - np.sum((r_seg - sub) ** 2))
                if dE > per_pulse_pen:
                    rem[a:b] -= sub
                    s_imp[m, a:b] += sub
                    n_pulses_m += 1
                    peaks_m.append(int(pk))
                    added_this_pass += 1
            if added_this_pass == 0:
                break

        e_m = max(0.0, float(np.sum(y_white[m] ** 2) - np.sum(rem ** 2)))
        total_e += e_m
        total_pulses += n_pulses_m
        pulse_indices_work.append(peaks_m)

    d_imp = 2.5 * total_pulses + (2.0 if total_pulses > 0 else 0.0)
    delta_bic_imp = (total_e - d_imp * ln_n) / (2.0 * math.log(2.0)) if total_pulses > 0 else 0.0
    e_excess_total = max(float(np.sum(y_white ** 2)) - n_dof_tot, 1e-6)
    imp_var_frac = float(np.clip(total_e / e_excess_total, 0.0, 1.5))

    return {
        "delta_bic_imp": float(delta_bic_imp),
        "n_pulses": int(total_pulses),
        "e_explained": float(total_e),
        "d_eff": float(d_imp),
        "imp_var_frac": float(imp_var_frac),
        "s_white": s_imp,
        "pulse_indices_work": pulse_indices_work,
    }


def _fit_periodic_pulse_train(
    y_white: np.ndarray,
    fs_work: float,
    n_dof_per_ch: int,
    f_rep_min: float = 70.0,
    f_rep_max: float = 1600.0,
) -> Dict[str, Any]:
    """3rd Physics Hypothesis H_P (v5.0): Separable Phase-Folded Periodic Pulse-Train Oscillator.

    Models periodic pulse trains (killer-whale discrete pulsed calls, dolphin burst pulses/buzzes,
    bray grunts) as s_P[m, n] = a_m(t_n) * h_m(phi_rep(t_n) mod 2*pi), where phi_rep(t) tracks
    the repetition-rate modulation f_rep(t) via Hilbert-envelope autocorrelation and h_m is a
    B-bin periodic pulse-shape template capturing all k*f_rep comb harmonics (k = 1..B/2) in O(N)!
    Cleanly separates periodic pulse trains (rich high comb harmonics k >= 5) from both smooth
    tonal whistles (H_T, k = 1..4) and aperiodic clicks/transients (H_I, low periodicity).
    """
    M, N = y_white.shape
    dur = N / fs_work
    zero_out = {
        "delta_bic_pulse_train": 0.0,
        "f_rep_hz": None,
        "pulse_train_var_explained": 0.0,
        "pulse_env_periodicity": 0.0,
        "pulse_high_harm_frac": 0.0,
        "e_explained": 0.0,
        "d_eff": 0.0,
        "f_rep_track": None,
    }
    if dur < 0.035 or N < 128:
        return zero_out

    # 1. Short-time (50 ms) multi-channel Hilbert-envelope autocorrelation -> handles sweeping f_rep(t)!
    #    (Global autocorrelation smears out +-35% PRR sweeps in burst pulses & killer-whale calls!)
    lag_min = max(4, int(math.floor(fs_work / f_rep_max)))
    lag_max = min(int(N // 4), int(math.ceil(fs_work / f_rep_min)))
    if lag_max <= lag_min + 2:
        return zero_out

    st_win = min(N, max(int(round(0.055 * fs_work)), 2 * lag_max + 8))
    st_hop = max(64, st_win // 2)
    nf_st = 1 << int(np.ceil(np.log2(2 * st_win)))
    st_peaks_r = []
    st_peaks_lag = []
    pos_st = 0
    while pos_st + st_win <= N:
        seg_st = y_white[:, pos_st:pos_st + st_win]
        r_st = np.zeros(st_win, dtype=np.float64)
        for m in range(M):
            ev_m = np.abs(signal.hilbert(seg_st[m]))
            ev_c = ev_m - np.mean(ev_m)
            vv = float(np.dot(ev_c, ev_c))
            if vv > 1e-18:
                Em = np.fft.rfft(ev_c, n=nf_st)
                r_st += np.fft.irfft(Em * np.conj(Em), n=nf_st)[:st_win] / vv
        r_st /= max(M, 1)
        lags_st = np.arange(st_win, dtype=np.float64)
        r_st_u = r_st / np.maximum(1.0 - lags_st / float(st_win), 0.30)
        hi_st = min(lag_max, st_win // 2 - 1)
        if hi_st > lag_min + 2:
            seg_r = r_st_u[lag_min:hi_st + 1]
            pk_i = lag_min + int(np.argmax(seg_r))
            pk_v = float(r_st_u[pk_i])
            for div in (2, 3):
                sub_l = int(round(pk_i / div))
                if lag_min <= sub_l <= hi_st:
                    lo_s, hi_s = max(lag_min, sub_l - 2), min(hi_st + 1, sub_l + 3)
                    sv = float(np.max(r_st_u[lo_s:hi_s]))
                    if sv >= 0.72 * pk_v:
                        pk_i = lo_s + int(np.argmax(r_st_u[lo_s:hi_s]))
                        pk_v = sv
                        break
            st_peaks_r.append(pk_v)
            st_peaks_lag.append(float(pk_i))
        if pos_st + st_win == N:
            break
        pos_st = min(N - st_win, pos_st + st_hop)

    if not st_peaks_r:
        return zero_out
    r_peak = float(np.median(st_peaks_r))
    lag_arr = np.asarray(st_peaks_lag, dtype=np.float64)
    lag_f = float(np.median(lag_arr))
    # Require consistent repetition period across frames (rejects aperiodic Poisson clicks whose
    # random inter-click pairs produce wild lag scatter across 55 ms frames!)
    lag_cv = float(np.std(lag_arr) / max(lag_f, 1.0)) if lag_arr.size >= 2 else 0.0
    if lag_cv > 0.32 or r_peak < 0.14 or (N / max(lag_f, 1.0)) < 3.5:
        return zero_out

    f_rep_med = float(np.clip(fs_work / max(lag_f, 1.0), f_rep_min, f_rep_max))

    # 2. Track slow repetition-rate modulation f_rep(t) across overlapping 45 ms frames
    win_n = min(N, max(int(round(0.045 * fs_work)), int(round(3.5 * lag_f))))
    hop_n = max(64, win_n // 2)
    f_centers = []
    f_vals = []
    lo_loc = max(lag_min, int(round(0.75 * lag_f)))
    hi_loc = min(lag_max, max(lo_loc + 2, int(round(1.25 * lag_f))))
    pos = 0
    while pos + win_n <= N:
        seg = y_white[:, pos:pos + win_n]
        nf_w = 1 << int(np.ceil(np.log2(2 * win_n)))
        rw = np.zeros(win_n, dtype=np.float64)
        for m in range(M):
            ev_m = np.abs(signal.hilbert(seg[m]))
            ev_c = ev_m - np.mean(ev_m)
            vv = float(np.dot(ev_c, ev_c))
            if vv > 1e-18:
                Ew = np.fft.rfft(ev_c, n=nf_w)
                rw += np.fft.irfft(Ew * np.conj(Ew), n=nf_w)[:win_n] / vv
        rw /= max(M, 1)
        hi_e = min(hi_loc, win_n // 2 - 1)
        if hi_e > lo_loc + 1:
            sub = rw[lo_loc:hi_e + 1]
            k_loc = lo_loc + int(np.argmax(sub))
            if rw[k_loc] > 0.08:
                f_vals.append(float(fs_work / max(k_loc, 1)))
            else:
                f_vals.append(f_rep_med)
        else:
            f_vals.append(f_rep_med)
        f_centers.append(pos + 0.5 * win_n)
        pos += hop_n

    n_rep_frames = max(1, len(f_vals))
    if len(f_vals) >= 3:
        f_vals_sm = ndimage.median_filter(np.asarray(f_vals, dtype=np.float64), size=3, mode="nearest")
        f_rep_track = np.interp(np.arange(N, dtype=np.float64), np.asarray(f_centers, dtype=np.float64), f_vals_sm)
    else:
        f_rep_track = np.full(N, f_rep_med, dtype=np.float64)

    phi_rep = 2.0 * np.pi * np.cumsum(f_rep_track) / fs_work

    # 3. Separable Phase-Folded Periodic Pulse-Train Model: s_P[m, n] = a_m(t_n) * h_m(phi_rep mod 2pi)
    B = int(np.clip(round(fs_work / max(f_rep_med, f_rep_min)), 16, 48))
    b_idx = np.floor((np.mod(phi_rep, 2.0 * np.pi) / (2.0 * np.pi)) * B).astype(np.int32)
    b_idx = np.clip(b_idx, 0, B - 1)

    # Slow raised-cosine envelope basis (45 ms knot spacing)
    n_knots_a = max(3, min(14, int(round(dur / 0.045)) + 1))
    u_a = np.linspace(0.0, n_knots_a - 1.0, N)
    ia = np.minimum(np.floor(u_a).astype(np.int32), n_knots_a - 2)
    wa1 = 0.5 * (1.0 - np.cos(np.pi * (u_a - ia)))
    wa0 = 1.0 - wa1

    e_total_y = float(np.sum(y_white ** 2))
    e_explained = 0.0
    high_harm_fracs = []

    for m in range(M):
        ym = y_white[m]
        a_m = np.ones(N, dtype=np.float64)
        h_m = np.zeros(B, dtype=np.float64)
        for _it in range(2):
            num_h = np.bincount(b_idx, weights=a_m * ym, minlength=B)
            den_h = np.bincount(b_idx, weights=a_m * a_m, minlength=B) + 1e-6
            h_m = num_h / den_h
            h_m -= np.mean(h_m)
            h_rms = float(np.sqrt(np.mean(h_m ** 2)))
            if h_rms < 1e-12:
                break
            h_m /= h_rms
            hp = h_m[b_idx]
            # Solve smooth knot envelope a_m(t) via weighted knot averages (O(N), non-negative)
            num_k = np.bincount(ia, weights=wa0 * ym * hp, minlength=n_knots_a) + np.bincount(
                ia + 1, weights=wa1 * ym * hp, minlength=n_knots_a
            )
            den_k = np.bincount(ia, weights=wa0 * hp * hp, minlength=n_knots_a) + np.bincount(
                ia + 1, weights=wa1 * hp * hp, minlength=n_knots_a
            ) + 1e-6
            ak = np.maximum(0.0, num_k / den_k)
            a_m = wa0 * ak[ia] + wa1 * ak[ia + 1]

        s_pm = a_m * h_m[b_idx]
        e_m = max(0.0, float(np.sum(ym ** 2) - np.sum((ym - s_pm) ** 2)))
        e_explained += e_m

        # Measure fraction of periodic template energy in high comb harmonics k >= 5 (separates H_P from H_T!)
        H_pow = np.abs(np.fft.rfft(h_m)) ** 2
        if H_pow.size > 5:
            tot_h = float(np.sum(H_pow[1:])) + 1e-18
            hi_h = float(np.sum(H_pow[5:]))
            high_harm_fracs.append(hi_h / tot_h)
        else:
            high_harm_fracs.append(0.0)

    n_dof_tot = M * n_dof_per_ch
    ln_n = math.log(max(n_dof_tot, 16))
    d_eff_p = float(M * (B + n_knots_a) + n_rep_frames)
    delta_bic_p = (e_explained - d_eff_p * ln_n) / (2.0 * math.log(2.0))
    e_excess = max(e_total_y - n_dof_tot, 1e-6)
    var_exp = float(np.clip(e_explained / e_excess, 0.0, 1.5))

    return {
        "delta_bic_pulse_train": float(delta_bic_p),
        "f_rep_hz": round(float(np.median(f_rep_track)), 2),
        "pulse_train_var_explained": round(var_exp, 4),
        "pulse_env_periodicity": round(float(r_peak), 4),
        "pulse_high_harm_frac": round(float(np.mean(high_harm_fracs)) if high_harm_fracs else 0.0, 4),
        "e_explained": float(e_explained),
        "d_eff": d_eff_p,
        "f_rep_track": f_rep_track,
    }


def _synthesize_raw_tonal(
    x_ev: np.ndarray,
    fs: float,
    f_track_work: np.ndarray,
    fs_work: float,
    best_k: int,
    knot_dt: float = 0.025,
    ridge_lam: float = 0.25,
) -> np.ndarray:
    """O(N) synthesis of exact unwhitened time-domain tonal wave s_tonal(t) in the original
    audio domain (for residual subtraction & neural counterfactual tests!).
    """
    xm = _as_mc(x_ev)
    M, N = xm.shape
    t_raw = np.arange(N, dtype=np.float64) / fs
    t_w = np.arange(f_track_work.size, dtype=np.float64) / fs_work
    f_raw = np.interp(t_raw, t_w, f_track_work)
    phi = 2.0 * np.pi * np.cumsum(f_raw) / fs

    n_knots, idx, w0, w1, G_base, D2 = _bspline_sparse_weights(N, fs, knot_dt=knot_dt)
    pen_mat = D2.T @ D2
    diag_scale = float(np.mean(np.diag(G_base))) + 1e-12
    G_reg = G_base + ridge_lam * diag_scale * pen_mat + 1e-6 * diag_scale * np.eye(n_knots)
    c_fac = linalg.cho_factor(G_reg, lower=True)

    rem = xm.copy()
    s_raw = np.zeros_like(xm)
    rhs_r = np.empty((n_knots, M), dtype=np.float64)
    rhs_i = np.empty((n_knots, M), dtype=np.float64)

    for k in range(1, best_k + 1):
        if k * float(np.max(f_raw)) >= 0.48 * fs:
            break
        ang = k * phi
        cos_k = np.cos(ang)
        sin_k = np.sin(ang)
        for m in range(M):
            yr = rem[m] * cos_k
            yi = -rem[m] * sin_k
            rhs_r[:, m] = np.bincount(idx, weights=w0 * yr, minlength=n_knots) + np.bincount(
                idx + 1, weights=w1 * yr, minlength=n_knots
            )
            rhs_i[:, m] = np.bincount(idx, weights=w0 * yi, minlength=n_knots) + np.bincount(
                idx + 1, weights=w1 * yi, minlength=n_knots
            )
        Wr = linalg.cho_solve(c_fac, rhs_r)
        Wi = linalg.cho_solve(c_fac, rhs_i)
        Cr = (w0[:, None] * Wr[idx] + w1[:, None] * Wr[idx + 1]).T
        Ci = (w0[:, None] * Wi[idx] + w1[:, None] * Wi[idx + 1]).T
        S_k = Cr * cos_k[None, :] - Ci * sin_k[None, :]
        s_raw += S_k
        rem -= S_k

    # Taper 5 ms at boundaries so subtraction never creates edge clicks
    tap = min(N // 6, int(round(0.005 * fs)))
    if tap > 2:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(tap) / tap))
        s_raw[:, :tap] *= ramp[None, :]
        s_raw[:, -tap:] *= ramp[::-1][None, :]
    return s_raw


def _synthesize_raw_pulse_train(
    x_ev: np.ndarray,
    fs: float,
    f_rep_track_work: np.ndarray,
    fs_work: float,
    f_lo: float = 200.0,
    f_hi: Optional[float] = None,
) -> np.ndarray:
    """O(N) synthesis of clean unwhitened time-domain periodic pulse-train wave s_pulse(t)
    in the original audio domain via separable phase-folded template + smooth envelope.
    """
    xm = _as_mc(x_ev)
    M, N = xm.shape
    if N < 32 or f_rep_track_work is None or f_rep_track_work.size < 2:
        return np.zeros_like(xm)

    nyq = 0.5 * fs
    f_lo_eff = max(120.0, float(f_lo))
    f_hi_eff = min(0.46 * fs, float(f_hi) if f_hi is not None else 0.46 * fs)
    if f_hi_eff > f_lo_eff + 100.0 and N > 32:
        sos = signal.butter(4, [f_lo_eff / nyq, f_hi_eff / nyq], btype="bandpass", output="sos")
        x_bp = signal.sosfiltfilt(sos, xm, axis=1)
    else:
        x_bp = xm.copy()

    t_raw = np.arange(N, dtype=np.float64) / fs
    t_w = np.arange(f_rep_track_work.size, dtype=np.float64) / fs_work
    f_rep_raw = np.interp(t_raw, t_w, f_rep_track_work)
    f_rep_med = float(np.median(f_rep_raw))
    if f_rep_med <= 10.0:
        return np.zeros_like(xm)

    phi_rep = 2.0 * np.pi * np.cumsum(f_rep_raw) / fs
    B = int(np.clip(round(2.0 * f_hi_eff / max(f_rep_med, 70.0)), 16, 128))
    u_b = (np.mod(phi_rep, 2.0 * np.pi) / (2.0 * np.pi)) * B
    b0 = np.floor(u_b).astype(np.int32) % B
    b1 = (b0 + 1) % B
    fb = u_b - np.floor(u_b)

    dur = N / fs
    n_knots_a = max(3, min(14, int(round(dur / 0.045)) + 1))
    u_a = np.linspace(0.0, n_knots_a - 1.0, N)
    ia = np.minimum(np.floor(u_a).astype(np.int32), n_knots_a - 2)
    wa1 = 0.5 * (1.0 - np.cos(np.pi * (u_a - ia)))
    wa0 = 1.0 - wa1

    # Overlapping raised-cosine time-segment templates (~55 ms per segment) track sweeping
    # f_rep(t) without integer-lag high-harmonic phase smear while averaging 15-25+ periods!
    n_seg = max(1, min(12, int(round(dur / 0.055))))
    if n_seg > 1:
        u_s = np.linspace(0.0, n_seg - 1.0, N)
        iseg = np.minimum(np.floor(u_s).astype(np.int32), n_seg - 2)
        ws1 = 0.5 * (1.0 - np.cos(np.pi * (u_s - iseg)))
        ws0 = 1.0 - ws1
    else:
        iseg = np.zeros(N, dtype=np.int32)
        ws0 = np.ones(N, dtype=np.float64)
        ws1 = np.zeros(N, dtype=np.float64)

    s_raw = np.zeros_like(xm)
    for m in range(M):
        ym = x_bp[m]
        a_m = np.ones(N, dtype=np.float64)
        h_segs = np.zeros((n_seg, B), dtype=np.float64)
        for _it in range(2):
            for s_i in range(n_seg):
                if n_seg == 1:
                    w_s = np.ones(N, dtype=np.float64)
                else:
                    w_s = np.where(iseg == s_i, ws0, 0.0) + np.where(iseg + 1 == s_i, ws1, 0.0)
                num_h = np.bincount(b0, weights=w_s * a_m * ym, minlength=B)
                den_h = np.bincount(b0, weights=w_s * a_m * a_m, minlength=B) + 1e-6
                hs = num_h / den_h
                hs -= np.mean(hs)
                h_rms = float(np.sqrt(np.mean(hs ** 2)))
                if h_rms >= 1e-12:
                    hs /= h_rms
                h_segs[s_i] = hs
            if n_seg == 1:
                hp = (1.0 - fb) * h_segs[0, b0] + fb * h_segs[0, b1]
            else:
                hp0 = (1.0 - fb) * h_segs[iseg, b0] + fb * h_segs[iseg, b1]
                hp1 = (1.0 - fb) * h_segs[iseg + 1, b0] + fb * h_segs[iseg + 1, b1]
                hp = ws0 * hp0 + ws1 * hp1
            num_k = np.bincount(ia, weights=wa0 * ym * hp, minlength=n_knots_a) + np.bincount(
                ia + 1, weights=wa1 * ym * hp, minlength=n_knots_a
            )
            den_k = np.bincount(ia, weights=wa0 * hp * hp, minlength=n_knots_a) + np.bincount(
                ia + 1, weights=wa1 * hp * hp, minlength=n_knots_a
            ) + 1e-6
            ak = np.maximum(0.0, num_k / den_k)
            a_m = wa0 * ak[ia] + wa1 * ak[ia + 1]

        s_raw[m] = a_m * hp

    tap = min(N // 6, int(round(0.005 * fs)))
    if tap > 2:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(tap) / tap))
        s_raw[:, :tap] *= ramp[None, :]
        s_raw[:, -tap:] *= ramp[::-1][None, :]
    return s_raw


def _synthesize_raw_impulse(
    x_ev: np.ndarray,
    fs: float,
    pulse_indices_work: Sequence[Sequence[int]],
    fs_work: float,
    f_lo: float = 200.0,
    f_hi: Optional[float] = None,
    half_win_ms: float = 1.0,
) -> np.ndarray:
    """O(N) synthesis of clean unwhitened time-domain broadband impulse wave s_impulse(t)
    in the original audio domain by smoothly gating detected H_I impulses on the band-limited
    unwhitened waveform (preserving exact per-click phase and spectral shape while zeroing
    inter-click ocean noise).
    """
    xm = _as_mc(x_ev)
    M, N = xm.shape
    if N < 16 or not pulse_indices_work:
        return np.zeros_like(xm)

    nyq = 0.5 * fs
    f_lo_eff = max(150.0, float(f_lo))
    f_hi_eff = min(0.46 * fs, float(f_hi) if f_hi is not None else 0.46 * fs)
    if f_hi_eff > f_lo_eff + 100.0 and N > 32:
        sos = signal.butter(4, [f_lo_eff / nyq, f_hi_eff / nyq], btype="bandpass", output="sos")
        x_bp = signal.sosfiltfilt(sos, xm, axis=1)
    else:
        x_bp = xm.copy()

    hw = max(4, int(round(half_win_ms * 1e-3 * fs)))
    win = signal.windows.tukey(2 * hw + 1, alpha=0.7)
    ratio = fs / max(fs_work, 1.0)
    search_r = max(2, int(round(ratio)))

    s_raw = np.zeros_like(xm)
    for m in range(M):
        peaks_w = pulse_indices_work[m] if m < len(pulse_indices_work) else ()
        if not peaks_w:
            continue
        mask = np.zeros(N, dtype=np.float64)
        abs_x = np.abs(x_bp[m])
        for pk_w in peaks_w:
            pk_est = int(np.clip(round(float(pk_w) * ratio), 0, N - 1))
            lo_r = max(0, pk_est - search_r)
            hi_r = min(N, pk_est + search_r + 1)
            pk_raw = lo_r + int(np.argmax(abs_x[lo_r:hi_r])) if hi_r > lo_r else pk_est
            a = max(0, pk_raw - hw)
            b = min(N, pk_raw + hw + 1)
            ga = a - (pk_raw - hw)
            gb = ga + (b - a)
            mask[a:b] = np.maximum(mask[a:b], win[ga:gb])
        s_raw[m] = x_bp[m] * mask

    tap = min(N // 8, int(round(0.002 * fs)))
    if tap > 2:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(tap) / tap))
        s_raw[:, :tap] *= ramp[None, :]
        s_raw[:, -tap:] *= ramp[::-1][None, :]
    return s_raw


def _build_gap_occlusion_mask(
    y_white: np.ndarray,
    fs_work: float,
    t0: float,
    t1: float,
    f_lo_eval: float,
    f_hi_eval: float,
    gap_mask_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    auto_detect: bool = False,
    excess_db: float = 6.0,
    taper_ms: float = 3.0,
) -> Tuple[np.ndarray, float]:
    """Build a smooth [0, 1] sample-level mask that zeroes broadband snapping-shrimp / click
    burst occlusions inside bridged contour gaps during H_T-vs-H_I verification.

    Supports explicit `gap_mask_intervals` [(g0_s, g1_s), ...] and/or automatic broadband
    floor-jump detection (`auto_detect=True`, via across-frequency median STFT power excess
    >= `excess_db` dB, which is invariant to narrowband tonal whistles).
    Returns `(w_mask, frac_masked)` where `frac_masked = 1 - mean(w_mask^2)`.
    """
    M, N = y_white.shape
    occluded = np.zeros(N, dtype=bool)

    if gap_mask_intervals is not None:
        for seg in gap_mask_intervals:
            if seg is None or len(seg) < 2:
                continue
            g0, g1 = float(seg[0]), float(seg[1])
            if g1 <= g0:
                continue
            j0 = max(0, int(round((g0 - float(t0)) * fs_work)))
            j1 = min(N, int(round((g1 - float(t0)) * fs_work)))
            if j1 > j0:
                occluded[j0:j1] = True

    if auto_detect and N >= 128:
        nperseg = 1 << int(round(np.log2(max(64, min(N // 2, int(round(0.008 * fs_work)))))))
        hop = max(16, nperseg // 4)
        freqs = np.fft.rfftfreq(nperseg, 1.0 / fs_work)
        sel = (freqs >= max(200.0, f_lo_eval)) & (freqs <= min(f_hi_eval, 0.46 * fs_work))
        if int(np.sum(sel)) >= 8:
            P_sum = None
            t_ax = None
            for m in range(M):
                _, t_ax, Z = signal.stft(
                    y_white[m], fs=1.0, window="hann", nperseg=nperseg,
                    noverlap=max(0, nperseg - hop), boundary="zeros", scaling="psd",
                )
                Pm = np.abs(Z[sel]) ** 2
                P_sum = Pm if P_sum is None else (P_sum + Pm)
            P_avg = P_sum / max(M, 1)
            # Across-frequency median power per time frame: unaffected by narrowband whistles,
            # jumps by +6..+20 dB during broadband snapping-shrimp / click-burst occlusions!
            p_med = np.median(P_avg, axis=0)
            p_ref = min(1.0, max(0.35, float(np.percentile(p_med, 20))))
            exc_db = 10.0 * np.log10(np.maximum(p_med, 1e-18) / p_ref)
            bad_frames = exc_db >= float(excess_db)
            if np.any(bad_frames) and t_ax is not None:
                # Dilate by 1 STFT frame to cleanly cover burst onset/offset shoulders
                bad_frames = ndimage.binary_dilation(bad_frames, iterations=1)
                half_f = max(hop, nperseg // 2)
                for ti in np.nonzero(bad_frames)[0]:
                    c_idx = int(round(float(t_ax[ti])))
                    a = max(0, c_idx - half_f)
                    b = min(N, c_idx + half_f)
                    occluded[a:b] = True

    if not np.any(occluded):
        return np.ones(N, dtype=np.float64), 0.0

    # Smooth raised-cosine taper strictly outside `occluded` so zeroing gaps creates no step clicks
    taper_n = max(4, int(round(taper_ms * 1e-3 * fs_work)))
    if taper_n % 2 == 0:
        taper_n += 1
    valid_core = ndimage.binary_erosion(~occluded, iterations=max(1, taper_n // 2), border_value=1)
    kern = np.hanning(taper_n + 2)[1:-1]
    kern /= float(np.sum(kern)) + 1e-12
    w_mask = np.convolve(valid_core.astype(np.float64), kern, mode="same")
    w_mask = np.where(occluded, 0.0, np.clip(w_mask, 0.0, 1.0))
    frac_masked = float(np.clip(1.0 - float(np.mean(w_mask ** 2)), 0.0, 1.0))
    return w_mask, frac_masked


def _detect_biphonic_residual(
    res_tonal: np.ndarray,
    y_white: np.ndarray,
    fs_work: float,
    f_track_primary: np.ndarray,
    f_lo_eval: float,
    f_hi_eval: float,
) -> Dict[str, Any]:
    """Inspect post-peeling whitened residual `res_tonal = y_white - s_best` for an
    independent secondary narrowband voice (e.g. killer whale biphonic calls, dual-voice birdsong).
    Masks +-350 Hz around all harmonics k*f_1(t) (k=1..6) of the primary voice and requires
    BOTH strong SNR above noise (>= 12.5 dB over >= 55% of frames) AND physical prominence
    within 18 dB of the primary voice (preventing faint distant background whistles or -30 dB
    residual leakage on loud calls from triggering false biphonic flags!).
    """
    M, N = res_tonal.shape
    dur = N / fs_work
    if dur < 0.08 or f_hi_eval - f_lo_eval < 1500.0:
        return {"biphonic_detected": False, "secondary_voice_hz": None, "secondary_voice_snr_db": 0.0}

    nperseg = 1 << int(round(np.log2(max(128, min(N, int(round(0.020 * fs_work)))))))
    hop = max(16, int(round(0.004 * fs_work)))
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs_work)
    sel = (freqs >= max(250.0, f_lo_eval)) & (freqs <= min(0.46 * fs_work, f_hi_eval))
    if np.sum(sel) < 12:
        return {"biphonic_detected": False, "secondary_voice_hz": None, "secondary_voice_snr_db": 0.0}

    f_sub = freqs[sel]
    P_sum = None
    P_raw_sum = None
    t_ax = None
    for m in range(M):
        _, t_ax, Z = signal.stft(
            res_tonal[m], fs=fs_work, window="hann", nperseg=nperseg, noverlap=max(0, nperseg - hop), boundary="zeros"
        )
        Pm = np.abs(Z[sel]) ** 2
        P_sum = Pm if P_sum is None else (P_sum + Pm)
        _, _, Zr = signal.stft(
            y_white[m], fs=fs_work, window="hann", nperseg=nperseg, noverlap=max(0, nperseg - hop), boundary="zeros"
        )
        Pr = np.abs(Zr[sel]) ** 2
        P_raw_sum = Pr if P_raw_sum is None else (P_raw_sum + Pr)
    P_avg = P_sum / M
    P_raw_avg = P_raw_sum / M
    F_n, T_n = P_avg.shape
    if T_n < 6:
        return {"biphonic_detected": False, "secondary_voice_hz": None, "secondary_voice_snr_db": 0.0}

    # Measure primary voice median ridge power from y_white
    t_samples = np.arange(N, dtype=np.float64) / fs_work
    f1_ax = np.interp(t_ax, t_samples, f_track_primary)
    df_sub = float(f_sub[1] - f_sub[0]) if F_n > 1 else 50.0
    k1_idx = np.clip(np.round((f1_ax - f_sub[0]) / max(df_sub, 1.0)).astype(int), 0, F_n - 1)
    p1_med = float(np.median(P_raw_avg[k1_idx, np.arange(T_n)])) + 1e-18

    # Mask +-360 Hz around k*f_1(t) for k=1..6
    harm_mask = np.zeros((F_n, T_n), dtype=bool)
    for k in range(1, 7):
        fk = k * f1_ax[None, :]
        harm_mask |= (np.abs(f_sub[:, None] - fk) <= 360.0)

    valid_bg = ~harm_mask
    if int(np.sum(valid_bg)) < 20:
        return {"biphonic_detected": False, "secondary_voice_hz": None, "secondary_voice_snr_db": 0.0}
    bg_p75 = float(np.percentile(P_avg[valid_bg], 75)) + 1e-18
    snr_db = 10.0 * np.log10(np.maximum(P_avg, 1e-18) / bg_p75)
    snr_clean = np.where(harm_mask, -30.0, snr_db)

    # Check if a coherent secondary narrowband ridge persists across >= 55% of frames!
    peak_idx = np.argmax(snr_clean, axis=0)
    peak_snr = snr_clean[peak_idx, np.arange(T_n)]
    peak_p2 = P_avg[peak_idx, np.arange(T_n)]
    peak_f = f_sub[peak_idx]
    strong = peak_snr >= 10.5
    if float(np.mean(strong)) < 0.55:
        return {"biphonic_detected": False, "secondary_voice_hz": None, "secondary_voice_snr_db": 0.0}

    # Verify ridge smoothness, non-harmonic ratio, and physical prominence within 18 dB of primary voice!
    f_strong = peak_f[strong]
    f2_med = float(np.median(f_strong))
    df_step = np.abs(np.diff(f_strong))
    frac_smooth = float(np.mean(df_step <= 320.0)) if df_step.size > 0 else 0.0
    rel_to_primary_db = 10.0 * math.log10((float(np.median(peak_p2[strong])) + 1e-18) / p1_med)
    f1_med = float(np.median(f1_ax))
    ratio = f2_med / max(f1_med, 1.0)
    non_harm = abs(ratio - round(ratio)) > 0.12 if ratio >= 1.4 else (abs(f2_med - f1_med) > 450.0)
    is_bi = (
        (frac_smooth >= 0.72)
        and non_harm
        and (float(np.median(peak_snr[strong])) >= 12.5)
        and (rel_to_primary_db >= -18.0)
    )
    return {
        "biphonic_detected": bool(is_bi),
        "secondary_voice_hz": round(f2_med, 1) if is_bi else None,
        "secondary_voice_snr_db": round(float(np.median(peak_snr[strong])), 2) if is_bi else 0.0,
    }


def verify_event(
    x: np.ndarray,
    fs: float,
    t0: float,
    t1: float,
    f0: float,
    f1: float,
    x_start_s: float = 0.0,
    contour_t: Optional[Sequence[float]] = None,
    contour_f: Optional[Sequence[float]] = None,
    tau_max_s: float = 0.0095,
    knot_dt: float = 0.025,
    max_harmonics: int = 4,
    return_wave: bool = False,
    scale_factor: Optional[float] = None,
    domain: Optional[str] = None,
    return_all_waves: bool = False,
    mask_gap_occlusions: bool = False,
    gap_mask_intervals: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Run the full WAVE-AUDIT v4.0 physical verification on a candidate time-frequency event.

    Supports exact dimensionless cross-domain time-scale invariance via `domain`
    ({'dolphin','orca','baleen','bird','bat'}) or explicit `scale_factor` (`fs_virtual = fs * scale_factor`).
    Opt-in v8 extensions (default off for 100% bit-for-bit v1-v7 backward compatibility):
      - `mask_gap_occlusions=True` and/or `gap_mask_intervals=[(g0_s, g1_s), ...]`: masks broadband
        snapping-shrimp / click-burst occlusions inside bridged contour gaps during H_T-vs-H_I verification.
      - `return_all_waves=True`: returns `s_tonal` plus `s_pulse` (when periodic pulse train fits) and
        `s_impulse` (when H_I impulses are detected) without altering `return_wave=True` legacy schema.
    """
    sc = resolve_domain_scale(domain=domain, scale_factor=scale_factor)
    if abs(sc - 1.0) > 1e-9:
        ct_v = [float(t) / sc for t in contour_t] if contour_t is not None else None
        cf_v = [float(f) * sc for f in contour_f] if contour_f is not None else None
        gap_v = (
            [(float(g0) / sc, float(g1) / sc) for g0, g1 in gap_mask_intervals]
            if gap_mask_intervals is not None
            else None
        )
        res_v = verify_event(
            x, fs=fs * sc, t0=t0 / sc, t1=t1 / sc, f0=f0 * sc, f1=f1 * sc,
            x_start_s=x_start_s / sc, contour_t=ct_v, contour_f=cf_v,
            tau_max_s=tau_max_s / sc, knot_dt=knot_dt, max_harmonics=max_harmonics,
            return_wave=return_wave, scale_factor=1.0, domain=None,
            return_all_waves=return_all_waves,
            mask_gap_occlusions=mask_gap_occlusions,
            gap_mask_intervals=gap_v,
        )
        # Convert virtual timestamps & frequencies back to true physical domain!
        for k_t in ("t0", "t1", "dur_s"):
            if k_t in res_v and res_v[k_t] is not None:
                res_v[k_t] = round(float(res_v[k_t]) * sc, 5)
        for k_f in ("f_min", "f_max", "f_median", "secondary_voice_hz", "f_rep_hz"):
            if k_f in res_v and res_v[k_f] is not None:
                res_v[k_f] = round(float(res_v[k_f]) / sc, 3)
        if "contour_t" in res_v:
            res_v["contour_t"] = [round(float(t) * sc, 5) for t in res_v["contour_t"]]
        if "contour_f" in res_v:
            res_v["contour_f"] = [round(float(f) / sc, 3) for f in res_v["contour_f"]]
        res_v["scale_factor"] = sc
        if domain is not None:
            res_v["domain"] = str(domain).lower()
        return res_v

    xm = _as_mc(x)
    M, N_tot = xm.shape
    i0 = max(0, int(round((t0 - x_start_s) * fs)))
    i1 = min(N_tot, int(round((t1 - x_start_s) * fs)))
    if i1 - i0 < max(32, int(round(0.014 * fs))):
        return {
            "verdict": "noise",
            "physics_class": "noise",
            "delta_bic_tonal": 0.0,
            "delta_bic_pulse_train": 0.0,
            "delta_bic_imp": 0.0,
            "delta_bic_t_minus_i": 0.0,
            "tonal_score": -100.0,
            "error": "event_too_short",
        }

    # Step 0: ADC clipping mask
    clip_mask, clip_frac = detect_clipping(xm, fs)
    clip_ev_frac = float(np.mean(clip_mask[:, i0:i1]))
    x_declip = _interpolate_clipped(xm, clip_mask)

    # Step 2 (out-of-band click protection): peel broadband echolocation clicks above
    # max(14 kHz, 4.2*f1) so unrelated high-freq clicks don't corrupt low/mid-band scoring!
    hp_clk = max(14000.0, 4.2 * f1)
    if hp_clk < 0.38 * fs:
        x_use, _, _ = peel_clicks(x_declip, fs, hp_hz=hp_clk, clip_mask=clip_mask)
    else:
        x_use = x_declip

    # Evaluation band for whitened Delta-BIC competition:
    # Covers fundamental + up to 4.2*f1 (at least 8.5 kHz, capped at 38 kHz for ultrasonic chirps)
    f_lo_eval = max(200.0, min(300.0, 0.5 * f0))
    f_hi_eval = min(0.46 * fs, min(38000.0, max(8500.0, 4.2 * f1, f1 + 2500.0)))

    # Local Welch pre-whitening -> unit-variance per independent DOF
    y_white, fs_work, _, n_dof_per_ch = _whiten_event_segment(
        x_use, fs, i0, i1, f_lo=f_lo_eval, f_hi=f_hi_eval, clip_mask=None
    )

    # Multichannel propagation audit (M >= 2) BEFORE B-spline fit so we align phi(t - tau_m)!
    mc = None
    tau_ch_s = None
    if M >= 2:
        pad_mc = int(round(0.010 * fs))
        mc = estimate_multichannel_propagation(
            x_use[:, max(0, i0 - pad_mc):min(N_tot, i1 + pad_mc)],
            fs=fs, f0=f0, f1=f1, tau_max_s=tau_max_s,
        )
        if mc is not None:
            tau_ch_s = np.asarray(mc["tau_ch_ms"], dtype=np.float64) * 1e-3

    # Adaptive chirp-rate knot spacing & phase-derivative budget for ultra-fast / ultra-short chirps
    # Guarded identically to _extract_ridge_in_box so wide low-band boxes never overfit burst pulses!
    dur_ev = max(float(t1 - t0), 0.02)
    est_rate_hz_s = abs(float(f1) - float(f0)) / dur_ev
    fast_knot_trigger = (
        (dur_ev < 0.070)
        or (est_rate_hz_s > 45000.0)
        or (est_rate_hz_s > 35000.0 and float(f0) >= 2000.0 and (float(f1) - float(f0)) >= 2500.0)
    )
    if fast_knot_trigger:
        knot_dt_eff = float(np.clip(min(knot_dt, dur_ev / 4.0, 450.0 / max(est_rate_hz_s, 1.0)), 0.008, knot_dt))
        max_df_ref = float(min(1800.0, max(220.0, 0.015 * est_rate_hz_s)))
    else:
        knot_dt_eff = knot_dt
        max_df_ref = 220.0

    ct_rel = (np.asarray(contour_t, dtype=np.float64) - float(t0)) if (contour_t is not None and len(contour_t) >= 3) else None

    # Opt-in gap-occlusion masking (default off -> 100% bit-for-bit identical to v1-v7)
    gap_mask_active = bool(mask_gap_occlusions or (gap_mask_intervals is not None))
    gap_masked_frac = 0.0
    y_eval = y_white
    n_dof_eval = n_dof_per_ch

    if gap_mask_active:
        w_mask, gap_masked_frac = _build_gap_occlusion_mask(
            y_white, fs_work, t0, t1, f_lo_eval, f_hi_eval,
            gap_mask_intervals=gap_mask_intervals,
            auto_detect=bool(mask_gap_occlusions),
        )
        if 0.0 < gap_masked_frac <= 0.82:
            y_eval = y_white * w_mask[None, :]
            n_dof_eval = max(16, int(round(n_dof_per_ch * float(np.mean(w_mask ** 2)))))
        else:
            gap_masked_frac = 0.0

    # Extract lag-0-free frequency ridge f_0(t) inside [f0, f1] (adaptive STFT + Gardner-Magnasco IF!)
    t_w, f_track = _extract_ridge_in_box(y_eval, fs_work, f0, f1, contour_t=ct_rel, contour_f=contour_f)

    # Compete H_tonal (Delay-Aligned Complex B-Spline Oscillator) vs H_imp (Band-Limited Dirac CLEAN)
    tonal = _fit_tonal_bspline(
        y_eval, fs_work, f_track, n_dof_per_ch=n_dof_eval,
        tau_ch_s=tau_ch_s, knot_dt=knot_dt_eff, max_harmonics=max_harmonics,
        max_df_refine=max_df_ref,
    )

    # Safety guard for auto-detected gap masking (no explicit intervals): if unmasked regions
    # do NOT contain a tonal signal (e.g., genuine broadband click/impulse train), revert to
    # unmasked y_white so H_I and H_P are never suppressed!
    if (
        mask_gap_occlusions
        and gap_mask_intervals is None
        and gap_masked_frac > 0.0
        and tonal["delta_bic_tonal"] < 25.0
    ):
        y_eval = y_white
        n_dof_eval = n_dof_per_ch
        gap_masked_frac = 0.0
        t_w, f_track = _extract_ridge_in_box(y_eval, fs_work, f0, f1, contour_t=ct_rel, contour_f=contour_f)
        tonal = _fit_tonal_bspline(
            y_eval, fs_work, f_track, n_dof_per_ch=n_dof_eval,
            tau_ch_s=tau_ch_s, knot_dt=knot_dt_eff, max_harmonics=max_harmonics,
            max_df_refine=max_df_ref,
        )

    if mc is not None and tonal.get("comb_contour") is not None:
        mc.update(tonal["comb_contour"])

    imp = _fit_impulse_clean(
        y_eval, fs_work, n_dof_per_ch=n_dof_eval, f_lo=f_lo_eval, f_hi=f_hi_eval
    )
    ptrain = _fit_periodic_pulse_train(
        y_eval, fs_work, n_dof_per_ch=n_dof_eval,
    )

    # Residual after subtracting tonal harmonic model (f0-notched whitened waveform!)
    res_tonal = y_eval - tonal["s_white"]

    # In-band (<= 8 kHz) raw & f0-notched waveform kurtosis
    nyq_w = 0.5 * fs_work
    if f_hi_eval > 8500.0 and nyq_w > 8500.0:
        sos_inb = signal.butter(4, [max(200.0, f_lo_eval) / nyq_w, 8000.0 / nyq_w], btype="bandpass", output="sos")
        y_inb = signal.sosfiltfilt(sos_inb, y_eval, axis=1)
        r_inb = signal.sosfiltfilt(sos_inb, res_tonal, axis=1)
    else:
        y_inb = y_eval
        r_inb = res_tonal

    kurt_raw_inband = float(np.median([_excess_kurtosis(y_inb[m]) for m in range(M)]))
    kurt_notched_inband = float(np.median([_excess_kurtosis(r_inb[m]) for m in range(M)]))

    # Box-band tonal capture: fraction of energy in [f0-200, f1+200] captured by H_tonal
    N_w_ev = y_eval.shape[1]
    fr_w = np.fft.rfftfreq(N_w_ev, 1.0 / fs_work)
    box_m = (fr_w >= max(150.0, f0 - 200.0)) & (fr_w <= min(0.47 * fs_work, f1 + 200.0))
    if np.any(box_m):
        Py_box = float(np.sum(np.abs(np.fft.rfft(y_eval, axis=1)[:, box_m]) ** 2))
        Pr_box = float(np.sum(np.abs(np.fft.rfft(res_tonal, axis=1)[:, box_m]) ** 2))
        box_tonal_capture = float(np.clip(1.0 - Pr_box / (Py_box + 1e-12), 0.0, 1.0))
    else:
        box_tonal_capture = 0.0

    # Mid-band (4-15 kHz) and high-band (15-60 kHz) stats on original de-clipped audio
    kurt_midband = 0.0
    midband_db = 0.0
    kurt_highband = 0.0
    highband_db = 0.0
    nyq_raw = 0.5 * fs
    guard_r = int(round(0.08 * fs))
    has_bg = (i0 > guard_r + 256) or (N_tot - i1 > guard_r + 256)

    def _band_stats(lo_hz: float, hi_hz: float) -> Tuple[float, float]:
        if hi_hz >= 0.48 * fs or hi_hz <= lo_hz + 500.0:
            return 0.0, 0.0
        sos = signal.butter(4, [lo_hz / nyq_raw, hi_hz / nyq_raw], btype="bandpass", output="sos")
        xb = signal.sosfiltfilt(sos, x_declip, axis=1)
        ev_b = xb[:, i0:i1]
        k_val = float(np.median([_excess_kurtosis(ev_b[m]) for m in range(M)]))
        if has_bg:
            frame_n = max(128, int(round(0.006 * fs)))
            def _frame_med_db(arr: np.ndarray) -> float:
                nf_ = arr.shape[1] // frame_n
                if nf_ < 2:
                    return 10.0 * math.log10(float(np.mean(arr ** 2)) + 1e-24)
                p = np.mean(arr[:, :nf_ * frame_n].reshape(M, nf_, frame_n) ** 2, axis=2)
                return float(np.median(10.0 * np.log10(np.median(p, axis=1) + 1e-24)))
            db_ev = _frame_med_db(ev_b)
            bg_parts = []
            if i0 > guard_r + frame_n * 2:
                bg_parts.append(xb[:, :i0 - guard_r])
            if N_tot - i1 > guard_r + frame_n * 2:
                bg_parts.append(xb[:, i1 + guard_r:])
            db_bg = float(np.median([_frame_med_db(p) for p in bg_parts])) if bg_parts else db_ev
            return k_val, float(db_ev - db_bg)
        return k_val, 0.0

    kurt_midband, midband_db = _band_stats(4000.0, min(15000.0, 0.45 * fs))
    if fs >= 36000.0:
        kurt_highband, highband_db = _band_stats(15000.0, min(60000.0, 0.46 * fs))

    e_res_inb = float(np.sum(r_inb ** 2))
    e_raw_inb = float(np.sum(y_inb ** 2))
    inband_tonal_capture = float(np.clip(1.0 - e_res_inb / (e_raw_inb + 1e-12), 0.0, 1.0))

    # Tonal vs. Impulse physical statistics:
    dbic_t = tonal["delta_bic_tonal"]
    dbic_i = imp["delta_bic_imp"]
    dbic_ti = dbic_t - dbic_i
    e_t = tonal["e_explained"]
    e_i = imp["e_explained"]
    tonal_impulse_ratio = float(e_t / (e_t + e_i + 1e-6))
    ti_log2_ratio = float(math.log2((e_t + tonal["d_eff"] + 1.0) / (e_i + imp["d_eff"] + 1.0)))

    f_tr = tonal["f_track"]
    f_med = float(np.median(f_tr))
    f_bw_rel = float((np.percentile(f_tr, 95) - np.percentile(f_tr, 5)) / max(f_med, 1.0))

    # Non-stationary vessel/engine tonal guard (< 650 Hz):
    # (a) Flanking-gap foreground excess (< 5.5 dB over +-0.35 s context), AND
    # (b) DEMON propeller-cavitation envelope comb (1-8 kHz carrier modulated at 5-30 Hz blade rate,
    #     catching revving motorboat engine sweeps that surge +6..+9 dB briefly!).
    fg_excess_db = 99.0
    vessel_tonal_guard = False
    demon_peak_db = 0.0
    demon_vessel_guard = False
    if f_med < 650.0 and has_bg:
        f_g_lo = max(180.0, float(np.percentile(f_tr, 5)) - 80.0)
        f_g_hi = min(min(1200.0, 0.45 * fs), max(f_g_lo + 160.0, float(np.percentile(f_tr, 95)) + 120.0))
        sos_fg = signal.butter(4, [f_g_lo / nyq_raw, f_g_hi / nyq_raw], btype="bandpass", output="sos")
        xfg = signal.sosfiltfilt(sos_fg, x_declip, axis=1)
        p_ev = float(np.mean(xfg[:, i0:i1] ** 2)) + 1e-24
        g_fg = int(round(0.05 * fs))
        bg_p = []
        if i0 > g_fg + 256:
            bg_p.append(float(np.mean(xfg[:, :i0 - g_fg] ** 2)) + 1e-24)
        if N_tot - i1 > g_fg + 256:
            bg_p.append(float(np.mean(xfg[:, i1 + g_fg:] ** 2)) + 1e-24)
        if bg_p:
            p_bg = float(np.median(bg_p))
            fg_excess_db = float(10.0 * math.log10(p_ev / p_bg))
            if fg_excess_db < 5.5:
                vessel_tonal_guard = True

        # DEMON blade-rate envelope comb in 1-8 kHz carrier across full context window (>= 0.8 s)
        if fs >= 18000.0 and (N_tot / fs) >= 0.75:
            sos_dm = signal.butter(4, [1000.0 / nyq_raw, min(8000.0, 0.45 * fs) / nyq_raw], btype="bandpass", output="sos")
            x_cav = signal.sosfiltfilt(sos_dm, x_declip, axis=1)
            # Decimate squared envelope to ~200 Hz (5 ms bins) -> clean 4..40 Hz DEMON FFT!
            bin_n = max(1, int(round(0.005 * fs)))
            n_b = x_cav.shape[1] // bin_n
            if n_b >= 120:
                env_sq = np.mean(x_cav[:, :n_b * bin_n].reshape(M, n_b, bin_n) ** 2, axis=2)
                env_sq = np.sqrt(np.maximum(env_sq, 1e-24))
                env_ac = env_sq - np.mean(env_sq, axis=1, keepdims=True)
                win_d = np.hanning(n_b)[None, :]
                Dm = np.mean(np.abs(np.fft.rfft(env_ac * win_d, axis=1)) ** 2, axis=0)
                fd = np.fft.rfftfreq(n_b, d=bin_n / fs)
                sel_d = (fd >= 5.0) & (fd <= 32.0)
                if np.sum(sel_d) >= 8:
                    dm_sub = Dm[sel_d]
                    demon_peak_db = float(10.0 * math.log10((float(np.max(dm_sub)) + 1e-24) / (float(np.median(dm_sub)) + 1e-24)))
                    if demon_peak_db >= 11.5:
                        demon_vessel_guard = True

    # Active-Sonar LFM Linearity & Flat-Envelope Guard (v4.0):
    # Machine-generated LFM sonar pings combine exact linear frequency ramp (R^2 > 0.998,
    # lin_resid_rel < 0.015), flat-top Tukey amplitude envelope (env_cv < 0.16), and pure
    # fundamental (negligible 2nd harmonic < 3% of k=1 energy). Biological whistles violate >= 1.
    sonar_lfm_guard = False
    lin_resid_rel = 1.0
    env_cv = float(tonal.get("env_cv", 1.0))
    harm_e = tonal.get("s_harm_energies", [1.0])
    harm2_ratio = float(harm_e[1] / max(harm_e[0], 1e-6)) if len(harm_e) >= 2 else 0.0
    if dur_ev >= 0.28 and f_tr.size >= 64:
        tr_lo = int(0.08 * f_tr.size)
        tr_hi = max(tr_lo + 16, int(0.92 * f_tr.size))
        f_mid_seg = f_tr[tr_lo:tr_hi]
        t_mid_seg = np.linspace(0.0, 1.0, f_mid_seg.size)
        slope_l, int_l = np.polyfit(t_mid_seg, f_mid_seg, 1)
        span_l = abs(float(slope_l))
        if span_l >= 700.0:
            resid_l = f_mid_seg - (slope_l * t_mid_seg + int_l)
            lin_resid_rel = float(np.std(resid_l) / span_l)
            if lin_resid_rel < 0.015 and env_cv < 0.16 and harm2_ratio < 0.03:
                sonar_lfm_guard = True

    # Physics verdict (strictly calibrated: requires BOTH positive Delta-BIC_tonal,
    # non-flat biological modulation, tonal_impulse_ratio dominance, low k=5..8 ladder energy,
    # and passing the vessel, DEMON cavitation, and active-sonar LFM guards!)
    is_tech = (
        (mc is not None and mc["frac_zero_lag"] >= 0.5)
        or (f_bw_rel < 0.012 and (t1 - t0) >= 0.12)
        or vessel_tonal_guard
        or demon_vessel_guard
        or sonar_lfm_guard
    )
    if is_tech:
        verdict = "tech"
    elif dbic_t <= 15.0 and dbic_i <= 15.0:
        verdict = "noise"
    elif (
        dbic_t >= 25.0
        and tonal_impulse_ratio >= 0.18
        and tonal["harm_high_ratio"] < 0.25
        and box_tonal_capture >= 0.10
    ):
        verdict = "tonal"
    elif dbic_i >= 25.0 and (tonal_impulse_ratio < 0.15 or tonal["harm_high_ratio"] >= 0.35):
        verdict = "impulse"
    else:
        verdict = "ambiguous"

    # Unified 5-way Physics Classification (v5.0: H_T vs H_P vs H_I vs tech vs noise)
    # Preserves `verdict` 100% backward-compatibly while explicitly separating periodic pulse
    # trains (killer-whale pulsed calls, dolphin burst pulses/buzzes, bray grunts) from clicks!
    dbic_p = float(ptrain["delta_bic_pulse_train"])
    p_hi_harm = float(ptrain["pulse_high_harm_frac"])
    p_r_env = float(ptrain["pulse_env_periodicity"])
    # Periodic pulse train H_P triggers on EITHER phase-locked harmonic comb (killer-whale
    # pulsed calls: high delta_bic_p + rich k>=5 harmonics) OR jittered periodic burst pulses
    # (impulsive event with strong short-time Hilbert-envelope periodicity r_env >= 0.18)!
    is_periodic_pulse_coherent = (dbic_p >= 25.0 and p_hi_harm >= 0.20 and p_r_env >= 0.12)
    is_periodic_pulse_jittered = (
        dbic_i >= 25.0
        and ptrain["f_rep_hz"] is not None
        and p_r_env >= 0.24
        and tonal_impulse_ratio < 0.22
    )
    is_periodic_pulse_strong = is_periodic_pulse_coherent or is_periodic_pulse_jittered
    is_hard_tech = (
        (mc is not None and mc["frac_zero_lag"] >= 0.5)
        or vessel_tonal_guard
        or demon_vessel_guard
        or sonar_lfm_guard
    )
    if is_hard_tech:
        physics_class = "tech"
    elif verdict == "tech":
        physics_class = "periodic_pulse" if is_periodic_pulse_strong else "tech"
    elif verdict == "tonal":
        if is_periodic_pulse_coherent and dbic_p > 1.15 * dbic_t and tonal["harm_high_ratio"] >= 0.16:
            physics_class = "periodic_pulse"
        else:
            physics_class = "tonal"
    elif is_periodic_pulse_jittered or (is_periodic_pulse_coherent and dbic_p >= 0.10 * max(dbic_i, 1.0)):
        physics_class = "periodic_pulse"
    elif verdict == "impulse" or dbic_i >= 25.0:
        physics_class = "impulse"
    else:
        physics_class = "noise"

    # Biphonic / Dual-Voice Residual Check (v4.0): detect independent non-harmonic secondary voice!
    if verdict == "tonal":
        biph = _detect_biphonic_residual(res_tonal, y_eval, fs_work, f_tr, f_lo_eval, f_hi_eval)
    else:
        biph = {"biphonic_detected": False, "secondary_voice_hz": None, "secondary_voice_snr_db": 0.0}

    step_c = max(1, int(round(0.010 * fs_work)))
    ct_out = np.round(t0 + t_w[::step_c], 4).tolist()
    cf_out = np.round(f_tr[::step_c], 1).tolist()

    out: Dict[str, Any] = {
        "verdict": verdict,
        "physics_class": physics_class,
        "t0": round(float(t0), 4),
        "t1": round(float(t1), 4),
        "dur_s": round(float(t1 - t0), 4),
        "f_min": round(float(np.percentile(f_tr, 5)), 1),
        "f_max": round(float(np.percentile(f_tr, 95)), 1),
        "f_median": round(f_med, 1),
        "f_bw_rel": round(f_bw_rel, 4),
        "delta_bic_tonal": round(float(dbic_t), 2),
        "delta_bic_pulse_train": round(float(dbic_p), 2),
        "f_rep_hz": ptrain["f_rep_hz"],
        "pulse_train_var_explained": ptrain["pulse_train_var_explained"],
        "pulse_env_periodicity": ptrain["pulse_env_periodicity"],
        "pulse_high_harm_frac": ptrain["pulse_high_harm_frac"],
        "delta_bic_imp": round(float(dbic_i), 2),
        "delta_bic_t_minus_i": round(float(dbic_ti), 2),
        "tonal_impulse_ratio": round(float(tonal_impulse_ratio), 4),
        "ti_log2_ratio": round(float(ti_log2_ratio), 3),
        "box_tonal_capture": round(float(box_tonal_capture), 4),
        "best_k_harmonics": int(tonal["best_k"]),
        "tonal_var_frac": round(float(tonal["tonal_var_frac"]), 4),
        "imp_var_frac": round(float(imp["imp_var_frac"]), 4),
        "inband_tonal_capture": round(float(inband_tonal_capture), 4),
        "tonal_snr_db": round(float(tonal["tonal_snr_db"]), 2),
        "n_imp_pulses": int(imp["n_pulses"]),
        "kurt_raw_inband": round(float(kurt_raw_inband), 3),
        "kurt_notched_inband": round(float(kurt_notched_inband), 3),
        "kurt_midband": round(float(kurt_midband), 3),
        "midband_db": round(float(midband_db), 2),
        "kurt_highband": round(float(kurt_highband), 3),
        "highband_db": round(float(highband_db), 2),
        "harm_high_ratio": round(float(tonal["harm_high_ratio"]), 4),
        "hpl_21": round(float(tonal["hpl_21"]), 4),
        "fg_excess_db": round(float(fg_excess_db), 2) if fg_excess_db < 90.0 else None,
        "vessel_tonal_guard": bool(vessel_tonal_guard),
        "demon_peak_db": round(float(demon_peak_db), 2) if demon_peak_db > 0 else None,
        "demon_vessel_guard": bool(demon_vessel_guard),
        "sonar_lfm_guard": bool(sonar_lfm_guard),
        "lin_resid_rel": round(float(lin_resid_rel), 4) if lin_resid_rel < 0.99 else None,
        "env_cv": round(float(env_cv), 4),
        "biphonic_detected": bool(biph["biphonic_detected"]),
        "secondary_voice_hz": biph["secondary_voice_hz"],
        "secondary_voice_snr_db": biph["secondary_voice_snr_db"],
        "clip_frac": round(float(clip_ev_frac), 5),
        "mc": mc,
        "contour_t": ct_out,
        "contour_f": cf_out,
    }

    if gap_mask_active:
        out["gap_masked_frac"] = round(float(gap_masked_frac), 4)

    if return_wave or return_all_waves:
        out["s_tonal"] = _synthesize_raw_tonal(
            x_declip[:, i0:i1], fs=fs, f_track_work=f_tr, fs_work=fs_work,
            best_k=tonal["best_k"], knot_dt=knot_dt_eff,
        )
    if return_all_waves:
        if ptrain.get("f_rep_hz") is not None and ptrain.get("f_rep_track") is not None:
            out["s_pulse"] = _synthesize_raw_pulse_train(
                x_declip[:, i0:i1], fs=fs, f_rep_track_work=ptrain["f_rep_track"],
                fs_work=fs_work, f_lo=f_lo_eval, f_hi=f_hi_eval,
            )
        if imp.get("n_pulses", 0) > 0 and imp.get("pulse_indices_work"):
            out["s_impulse"] = _synthesize_raw_impulse(
                x_declip[:, i0:i1], fs=fs, pulse_indices_work=imp["pulse_indices_work"],
                fs_work=fs_work, f_lo=f_lo_eval, f_hi=f_hi_eval,
            )
    return out


# ---------------------------------------------------------------------------
# Recording-Internal Surrogates (M=1 block-phase-randomized; M>=2 circular shift)
# ---------------------------------------------------------------------------

def make_phase_surrogate(
    x: np.ndarray,
    fs: float,
    block_s: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """0.5 s Hann-windowed overlap-add block-phase-randomized surrogate (M=1 or per-ch).

    Preserves exact non-stationary local power spectrum S(f, t) in every 0.5 s block
    while destroying coherent FM contours and impulsive time-domain phase alignment.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    xm = _as_mc(x)
    M, N = xm.shape
    blk = min(N, max(256, int(round(block_s * fs))))
    hop = max(128, blk // 2)
    win = np.hanning(blk)
    # Energy-preserving COLA overlap-add with reflect-padded boundaries (ZERO edge blow-up!)
    xm_pad = np.pad(xm, ((0, 0), (hop, hop)), mode="reflect")
    N_pad = xm_pad.shape[1]
    out_pad = np.zeros_like(xm_pad)
    norm_pad = np.zeros(N_pad, dtype=np.float64)

    pos = 0
    while pos < N_pad:
        end = min(N_pad, pos + blk)
        L = end - pos
        w = win[:L] if L < blk else win
        norm_pad[pos:end] += w * w
        for m in range(M):
            seg = xm_pad[m, pos:end] * w
            X = np.fft.rfft(seg)
            phases = rng.uniform(0.0, 2.0 * np.pi, size=X.size)
            phases[0] = 0.0
            if L % 2 == 0:
                phases[-1] = 0.0
            Xs = np.abs(X) * np.exp(1j * phases)
            out_pad[m, pos:end] += np.fft.irfft(Xs, n=L) * w
        if end == N_pad:
            break
        pos += hop

    out_pad /= np.maximum(norm_pad[None, :], 0.15)
    return out_pad[:, hop:hop + N]


def make_channel_shift_surrogate(
    x: np.ndarray,
    fs: float,
    shifts_s: Optional[Sequence[float]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Circular channel-shifted surrogate for M >= 2 arrays (destroys physical propagation
    coherence while preserving 100% of real single-channel whistles, clicks, and noise).
    """
    xm = _as_mc(x)
    M, N = xm.shape
    if M < 2:
        return make_phase_surrogate(xm, fs, rng=rng)
    if rng is None:
        rng = np.random.default_rng(42)
    dur = N / fs
    if shifts_s is None:
        # Distinct shifts separated by at least 0.25 s (well beyond tau_max)
        step = max(0.30, dur / (M + 1.5))
        shifts_s = [0.0] + [float((m * step + rng.uniform(0.05, 0.20)) % max(dur, 0.5)) for m in range(1, M)]
    out = np.empty_like(xm)
    for m in range(M):
        s_n = int(round(shifts_s[m] * fs)) % max(N, 1)
        out[m] = np.roll(xm[m], s_n)
    return out


def calibrate_fdr_threshold(
    real_scores: Sequence[float],
    null_scores: Sequence[float],
    target_fpr: float = 0.01,
    min_threshold: float = 10.0,
) -> Dict[str, Any]:
    """Calibrate score threshold from recording-internal surrogates at empirical FPR <= target_fpr."""
    r = np.asarray(real_scores, dtype=np.float64)
    n = np.asarray(null_scores, dtype=np.float64)
    if n.size == 0:
        thr = float(min_threshold)
        return {
            "threshold": thr,
            "target_fpr": float(target_fpr),
            "achieved_fpr": 0.0,
            "n_null": 0,
            "n_real_pass": int(np.sum(r >= thr)),
        }
    q = float(np.quantile(n, max(0.0, min(1.0, 1.0 - target_fpr))))
    thr = max(float(min_threshold), q + 1e-6)
    achieved_fpr = float(np.mean(n >= thr))
    return {
        "threshold": round(thr, 3),
        "target_fpr": float(target_fpr),
        "achieved_fpr": round(achieved_fpr, 5),
        "n_null": int(n.size),
        "null_p50": round(float(np.median(n)), 2),
        "null_p99": round(float(np.quantile(n, 0.99)), 2),
        "null_max": round(float(np.max(n)), 2),
        "n_real_pass": int(np.sum(r >= thr)),
    }


# ---------------------------------------------------------------------------
# Pure-Physics Ridge Candidate Proposer (used standalone or fused with neural proposer)
# ---------------------------------------------------------------------------

def propose_tonal_candidates(
    x_clean: np.ndarray,
    fs: float,
    t_offset_s: float = 0.0,
    fmin: float = 300.0,
    fmax: Optional[float] = None,
    min_dur_s: float = 0.08,
    snr_seed_db: float = 6.5,
    neural_proposer: Optional[Callable[[np.ndarray, float], List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Propose candidate tonal contours across the FULL band (0.3-50 kHz, NO 5 kHz crop!).

    Runs two complementary resolution passes:
      - Low band (0.3-4.5 kHz): 32 ms FFT (~31 Hz resolution) to cleanly resolve Type B / LFN!
      - Full/Mid-High band (2.0-fmax): 16 ms FFT (~62.5 Hz resolution) for standard whistles!
    Optionally merges/replaces proposals with a neural proposer (`wave_audit/proposer.py`).
    """
    xm = _as_mc(x_clean)
    if fmax is None:
        fmax = min(50000.0, 0.46 * fs)

    if neural_proposer is not None:
        try:
            return neural_proposer(xm, fs, t_offset_s=t_offset_s)
        except TypeError:
            out = neural_proposer(xm, fs)
            if t_offset_s != 0.0:
                for c in out:
                    c["t0"] += t_offset_s
                    c["t1"] += t_offset_s
                    if "contour_t" in c:
                        c["contour_t"] = [float(t) + t_offset_s for t in c["contour_t"]]
            return out

    cands: List[Dict[str, Any]] = []
    bands = []
    if fmin < 4000.0:
        bands.append((fmin, min(4500.0, fmax), 0.032, 0.004, 10.0))
    if fmax > 2500.0:
        bands.append((max(fmin, 2000.0), fmax, 0.016, 0.004, 15.0))

    for b_lo, b_hi, win_s, hop_s, max_df_bins_per_s in bands:
        nperseg = 1 << int(round(np.log2(max(256, int(round(win_s * fs))))))
        hop = max(32, int(round(hop_s * fs)))
        sp = compute_whitened_spectrogram(
            xm, fs, nperseg=nperseg, hop=hop, fmin=b_lo, fmax=b_hi, suppress_broadband=True
        )
        S = sp["S_db"]
        f_ax, t_ax = sp["f"], sp["t"]
        if S.size == 0 or S.shape[1] < 5:
            continue

        # Smooth slightly along time (3 frames) to link faint tonal ridges
        S_sm = ndimage.uniform_filter(S, size=(1, 3), mode="nearest")
        # Local frequency-peak ridge mask: above snr_seed_db AND local maximum across +-2 freq bins
        loc_max = ndimage.maximum_filter(S_sm, size=(5, 1))
        ridge_mask = (S_sm >= snr_seed_db) & (S_sm >= loc_max - 1.0)
        # Bridge 1-frame gaps along time
        ridge_mask = ndimage.binary_closing(ridge_mask, structure=np.ones((3, 3)))
        labeled, n_lab = ndimage.label(ridge_mask, structure=np.ones((3, 3)))

        dt = float(t_ax[1] - t_ax[0]) if t_ax.size > 1 else hop_s
        min_frames = max(3, int(round(min_dur_s / dt)))

        # O(F*T) single-pass bounding-box lookup instead of O(n_lab * F * T) full-array scans!
        slices = ndimage.find_objects(labeled)
        for lab, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            f_sl, t_sl = sl
            if (t_sl.stop - t_sl.start) < min_frames:
                continue
            sub = labeled[f_sl, t_sl]
            fi_loc, ti_loc = np.nonzero(sub == lab)
            if ti_loc.size < min_frames:
                continue
            fi = fi_loc + f_sl.start
            ti = ti_loc + t_sl.start
            t_min_i, t_max_i = int(ti.min()), int(ti.max())
            dur = (t_max_i - t_min_i) * dt
            if dur < min_dur_s:
                continue
            # Extract peak frequency per time column inside component
            uniq_t = np.unique(ti)
            if uniq_t.size < min_frames:
                continue
            ct = []
            cf = []
            peak_db = []
            for tc in uniq_t:
                fs_here = fi[ti == tc]
                vals = S[fs_here, tc]
                best = int(np.argmax(vals))
                ct.append(t_offset_s + float(t_ax[tc]))
                cf.append(float(f_ax[fs_here[best]]))
                peak_db.append(float(vals[best]))

            f_lo_c = float(np.percentile(cf, 5))
            f_hi_c = float(np.percentile(cf, 95))
            cands.append({
                "t0": float(ct[0]),
                "t1": float(ct[-1]),
                "f0": max(b_lo, f_lo_c - 150.0),
                "f1": min(b_hi, f_hi_c + 150.0),
                "contour_t": ct,
                "contour_f": cf,
                "seed_db": float(np.median(peak_db)),
                "band": "low" if b_hi <= 4500.0 else "std",
            })

    # Deduplicate overlapping candidates (IoU in time + median freq within 12%)
    cands.sort(key=lambda c: -c["seed_db"])
    kept: List[Dict[str, Any]] = []
    for c in cands:
        dup = False
        for k in kept:
            ov = min(c["t1"], k["t1"]) - max(c["t0"], k["t0"])
            if ov <= 0:
                continue
            min_d = min(c["t1"] - c["t0"], k["t1"] - k["t0"])
            if ov >= 0.45 * min_d:
                fc_med = float(np.median(c["contour_f"]))
                fk_med = float(np.median(k["contour_f"]))
                if abs(fc_med - fk_med) / max(fk_med, 1.0) < 0.14:
                    dup = True
                    break
        if not dup:
            kept.append(c)

    kept.sort(key=lambda c: c["t0"])
    return kept


# ---------------------------------------------------------------------------
# End-to-End Recording Audit API (Shared by Local 002.wav & Colab Paper Audits)
# ---------------------------------------------------------------------------

def _synthesize_injection_whistle(
    fs: float,
    dur_s: float,
    f0_start: float,
    f0_end: float,
    snr_db: float,
    bg_rms: float,
    n_harmonics: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a physically realistic FM harmonic whistle with slow amplitude envelope."""
    if rng is None:
        rng = np.random.default_rng(0)
    N = max(64, int(round(dur_s * fs)))
    t = np.arange(N, dtype=np.float64) / fs
    u = t / max(dur_s, 1e-6)
    # Smooth random curvature (cubic Bezier / arch)
    f_mid = 0.5 * (f0_start + f0_end) + rng.uniform(-0.25, 0.25) * abs(f0_end - f0_start + 500.0)
    f_mid = float(np.clip(f_mid, 400.0, 0.40 * fs))
    f_inst = (1 - u) ** 2 * f0_start + 2 * (1 - u) * u * f_mid + u ** 2 * f0_end
    phi = 2.0 * np.pi * np.cumsum(f_inst) / fs + rng.uniform(0, 2 * np.pi)
    env = np.sin(np.pi * u) ** 0.5
    s = np.zeros(N, dtype=np.float64)
    for k in range(1, n_harmonics + 1):
        if k * float(np.max(f_inst)) >= 0.45 * fs:
            break
        ak = 1.0 / (k ** 1.3)
        s += ak * env * np.cos(k * phi + rng.uniform(0, 2 * np.pi))
    s_rms = float(np.sqrt(np.mean(s ** 2))) + 1e-12
    # Scale to target narrowband SNR relative to local residual RMS
    target_amp = bg_rms * (10.0 ** (snr_db / 20.0)) * 0.25
    s = s * (target_amp / s_rms)
    return s, t, f_inst


def audit_recording(
    wav_or_array: Union[str, os.PathLike, np.ndarray],
    fs: Optional[float] = None,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
    chunk_s: float = 10.0,
    overlap_s: float = 1.0,
    min_dur_s: Optional[float] = None,
    snr_seed_db: float = 6.5,
    tau_max_s: float = 0.0095,
    run_surrogates: bool = True,
    n_surrogate_chunks: int = 4,
    target_fpr: float = 0.01,
    peel_whistles: bool = True,
    n_passes: int = 2,
    neural_proposer: Optional[Callable[[np.ndarray, float], List[Dict[str, Any]]]] = None,
    run_injection: bool = False,
    n_inject: int = 40,
    return_residual: bool = False,
    seed: int = 42,
    scale_factor: Optional[float] = None,
    domain: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the complete WAVE-AUDIT v4.0 ("Subtract-and-Prove") engine on a WAV file or array.

    Works identically on M=1 (DCLDE 2011, OpenWhistle, Di Nardo 2023, Garraf 2024)
    and M>=2 (SolarWave 002.wav) recordings, and supports exact dimensionless cross-domain
    time-scale invariance via `domain` ({'dolphin','orca','baleen','bird','bat'}) or
    explicit `scale_factor` (`fs_virtual = fs * scale_factor`).

    Returns a compact, JSON-serializable dictionary (except optional `residual` array
    if `return_residual=True`) containing:
      - meta: recording parameters, clipping fraction, notched technical lines, domain/scale_factor
      - events: all proposed & physically verified events with Delta-BIC, kurtosis, HPL, MC
      - whistles: subset certified as tonal whistles passing surrogate-calibrated FDR <= target_fpr
      - impulses: subset classified as burst-pulse / impulse trains
      - clicks_summary: echolocation click count & rate from Step 2 CLEAN peeling
      - surrogate: empirical null distribution & calibrated Delta-BIC threshold
      - completeness: optional Horvitz-Thompson injection-recovery curve & corrected count
      - residual_stats: RMS reduction & residual whiteness/kurtosis
    """
    rng = np.random.default_rng(seed)
    sc = resolve_domain_scale(domain=domain, scale_factor=scale_factor)
    dom_key = str(domain).strip().lower() if domain is not None else None
    preset = DOMAIN_PRESETS.get(dom_key, DOMAIN_PRESETS["dolphin"]) if dom_key is not None else DOMAIN_PRESETS["dolphin"]

    fmin_phys = float(preset["fmin"] if fmin is None else fmin)
    fmax_req_phys = float(preset["fmax"] if fmax is None else fmax)
    min_dur_phys = float(preset.get("min_dur_s", 0.08 * sc)) if min_dur_s is None else float(min_dur_s)

    # Load audio (streaming chunk-by-chunk from WAV or slicing array)
    is_path = isinstance(wav_or_array, (str, os.PathLike))
    if is_path:
        info = sf.info(str(wav_or_array))
        fs_phys = float(info.samplerate)
        total_dur_phys = info.frames / fs_phys
        M = info.channels
        t_hi_phys = total_dur_phys if t_end is None else min(float(t_end), total_dur_phys)
        t_lo_phys = max(0.0, float(t_start))
    else:
        arr = _as_mc(wav_or_array)
        if fs is None:
            raise ValueError("`fs` is required when passing a numpy array to audit_recording()")
        fs_phys = float(fs)
        M, N_arr = arr.shape
        total_dur_phys = N_arr / fs_phys
        t_hi_phys = total_dur_phys if t_end is None else min(float(t_end), total_dur_phys)
        t_lo_phys = max(0.0, float(t_start))

    # Map into dimensionless virtual dolphin coordinates (exact sample-for-sample invariance!)
    fs_v = fs_phys * sc
    fmin_v = fmin_phys * sc
    fmax_eff_phys = min(fmax_req_phys, 0.46 * fs_phys)
    fmax_eff_v = fmax_eff_phys * sc
    t_lo_v = t_lo_phys / sc
    t_hi_v = t_hi_phys / sc
    dur_proc_phys = max(0.0, t_hi_phys - t_lo_phys)
    dur_proc_v = max(0.0, t_hi_v - t_lo_v)
    min_dur_v = min_dur_phys / sc
    tau_max_v = tau_max_s / sc

    eff_chunk_s = min(chunk_s, max(dur_proc_v, 0.5))
    step_s = max(0.25, eff_chunk_s - overlap_s) if dur_proc_v > eff_chunk_s else max(dur_proc_v, 0.5)

    all_events: List[Dict[str, Any]] = []
    null_scores: List[float] = []
    tech_lines_all: List[float] = []
    total_clicks = 0
    clip_fracs: List[float] = []
    raw_energy_sum = 0.0
    res_energy_sum = 0.0
    res_kurts: List[float] = []
    residual_chunks: List[np.ndarray] = []

    # Build chunk schedule in virtual seconds (cs_v * fs_v == cs_phys * fs_phys!)
    chunk_starts = []
    cur = t_lo_v
    while cur < t_hi_v - 0.05:
        chunk_starts.append(cur)
        if cur + eff_chunk_s >= t_hi_v - 1e-4:
            break
        cur += step_s

    # Pick evenly spaced chunks for surrogate calibration
    if run_surrogates and chunk_starts:
        surr_idx = set(np.linspace(0, len(chunk_starts) - 1, min(n_surrogate_chunks, len(chunk_starts)), dtype=int).tolist())
    else:
        surr_idx = set()

    sf_handle = sf.SoundFile(str(wav_or_array)) if is_path else None
    try:
        for ci, cs in enumerate(chunk_starts):
            ce = min(t_hi_v, cs + eff_chunk_s)
            n_frames = int(round((ce - cs) * fs_v))
            if n_frames < 128:
                continue
            if sf_handle is not None:
                sf_handle.seek(int(round(cs * fs_v)))
                raw = sf_handle.read(n_frames, dtype="float64", always_2d=True)
                xm = raw.T
            else:
                i_a = int(round(cs * fs_v))
                xm = arr[:, i_a:i_a + n_frames].copy()

            raw_energy_sum += float(np.sum(xm ** 2))

            # Step 0: Clipping
            clip_m, cf = detect_clipping(xm, fs_v)
            clip_fracs.append(cf)
            xm_dc = _interpolate_clipped(xm, clip_m)

            # Step 1: Stationary technical lines
            x_notec, s_tech, lines_hz = notch_stationary_lines(xm_dc, fs_v, fmin=fmin_v, fmax=fmax_eff_v)
            tech_lines_all.extend(lines_hz)

            # Step 2: Click CLEAN peeling BEFORE whistle tracking
            x_clk_clean, s_clicks, clk_ev = peel_clicks(x_notec, fs_v, clip_mask=clip_m)
            total_clicks += len(clk_ev)

            # Step 3 & 4: True multi-pass "Subtract-and-Repropose" residual peeling!
            own_lo = cs if ci == 0 else cs + 0.5 * overlap_s
            own_hi = ce if ci == len(chunk_starts) - 1 else ce - 0.5 * overlap_s

            def _is_dup_event(ev_cand: Dict[str, Any], existing: List[Dict[str, Any]]) -> bool:
                c_t0, c_t1 = float(ev_cand["t0"]), float(ev_cand["t1"])
                c_dur = max(c_t1 - c_t0, 1e-4)
                c_f = float(np.median(ev_cand["contour_f"])) if ev_cand.get("contour_f") else float(ev_cand.get("f_median", 0.5 * (ev_cand["f0"] + ev_cand["f1"])))
                for ex in existing:
                    ov = min(c_t1, float(ex["t1"])) - max(c_t0, float(ex["t0"]))
                    if ov > 0.35 * min(c_dur, max(float(ex["t1"]) - float(ex["t0"]), 1e-4)):
                        ex_f = float(ex.get("f_median", 0.0))
                        if ex_f > 0 and abs(c_f - ex_f) / ex_f < 0.14:
                            return True
                return False

            x_res = x_clk_clean.copy()
            chunk_events: List[Dict[str, Any]] = []
            eff_passes = max(1, int(n_passes)) if peel_whistles else 1
            for pass_i in range(1, eff_passes + 1):
                cands = propose_tonal_candidates(
                    x_res, fs_v, t_offset_s=cs, fmin=fmin_v, fmax=fmax_eff_v,
                    min_dur_s=min_dur_v, snr_seed_db=snr_seed_db, neural_proposer=neural_proposer,
                )
                cands.sort(key=lambda c: -c["seed_db"])
                n_peeled_pass = 0
                for c in cands:
                    t_mid = 0.5 * (c["t0"] + c["t1"])
                    if not (own_lo <= t_mid <= own_hi):
                        continue
                    if pass_i > 1 and _is_dup_event(c, chunk_events):
                        continue
                    ctx_a = max(cs, c["t0"] - 0.35)
                    ctx_b = min(ce, c["t1"] + 0.35)
                    ia = int(round((ctx_a - cs) * fs_v))
                    ib = min(x_res.shape[1], int(round((ctx_b - cs) * fs_v)))
                    ev_res = verify_event(
                        x_res[:, ia:ib], fs=fs_v,
                        t0=c["t0"], t1=c["t1"], f0=c["f0"], f1=c["f1"],
                        x_start_s=ctx_a,
                        contour_t=c.get("contour_t"), contour_f=c.get("contour_f"),
                        tau_max_s=tau_max_v,
                        return_wave=peel_whistles,
                    )
                    if peel_whistles and ev_res.get("verdict") == "tonal" and "s_tonal" in ev_res:
                        sw = ev_res.pop("s_tonal")
                        j0 = int(round((c["t0"] - cs) * fs_v))
                        j1 = j0 + sw.shape[1]
                        if 0 <= j0 and j1 <= x_res.shape[1]:
                            x_res[:, j0:j1] -= sw
                            n_peeled_pass += 1
                    elif "s_tonal" in ev_res:
                        ev_res.pop("s_tonal", None)
                    ev_res["band"] = c.get("band", "std")
                    ev_res["pass_idx"] = pass_i
                    chunk_events.append(ev_res)
                    all_events.append(ev_res)
                if n_peeled_pass == 0:
                    break

            res_energy_sum += float(np.sum(x_res ** 2))
            res_kurts.append(float(np.median([_excess_kurtosis(x_res[m]) for m in range(M)])))
            if return_residual:
                ka = int(round((own_lo - cs) * fs_v))
                kb = int(round((own_hi - cs) * fs_v))
                residual_chunks.append(x_res[:, ka:kb].astype(np.float32))

            # Recording-internal surrogate calibration (exact same n_passes pipeline!)
            if ci in surr_idx:
                if M >= 2:
                    x_surr = make_channel_shift_surrogate(x_clk_clean, fs_v, rng=rng)
                else:
                    x_surr = make_phase_surrogate(x_clk_clean, fs_v, block_s=0.5, rng=rng)
                x_surr_res = x_surr.copy()
                s_cands_tot = 0
                for pass_i in range(1, eff_passes + 1):
                    s_cands = propose_tonal_candidates(
                        x_surr_res, fs_v, t_offset_s=cs, fmin=fmin_v, fmax=fmax_eff_v,
                        min_dur_s=min_dur_v, snr_seed_db=snr_seed_db, neural_proposer=neural_proposer,
                    )
                    s_cands_tot += len(s_cands)
                    n_sp = 0
                    for s_c in s_cands[:60]:
                        ctx_a = max(cs, s_c["t0"] - 0.35)
                        ctx_b = min(ce, s_c["t1"] + 0.35)
                        ia = int(round((ctx_a - cs) * fs_v))
                        ib = min(x_surr_res.shape[1], int(round((ctx_b - cs) * fs_v)))
                        sr = verify_event(
                            x_surr_res[:, ia:ib], fs=fs_v,
                            t0=s_c["t0"], t1=s_c["t1"], f0=s_c["f0"], f1=s_c["f1"],
                            x_start_s=ctx_a,
                            contour_t=s_c.get("contour_t"), contour_f=s_c.get("contour_f"),
                            tau_max_s=tau_max_v,
                            return_wave=(pass_i < eff_passes),
                        )
                        if pass_i < eff_passes and sr.get("verdict") == "tonal" and "s_tonal" in sr:
                            sw_s = sr.pop("s_tonal")
                            j0 = int(round((s_c["t0"] - cs) * fs_v))
                            j1 = j0 + sw_s.shape[1]
                            if 0 <= j0 and j1 <= x_surr_res.shape[1]:
                                x_surr_res[:, j0:j1] -= sw_s
                                n_sp += 1
                        else:
                            sr.pop("s_tonal", None)
                        if M >= 2 and sr.get("mc") is not None:
                            mc_ok = (sr["mc"]["closure_ms"] < 0.35 and sr["mc"]["mc_z"] > 2.5 and sr["mc"]["frac_zero_lag"] < 0.5)
                            null_scores.append(sr["delta_bic_tonal"] if mc_ok else 0.0)
                        else:
                            null_scores.append(sr["delta_bic_tonal"])
                    if n_sp == 0:
                        break
                if s_cands_tot < 10:
                    null_scores.extend([0.0] * (10 - s_cands_tot))
    finally:
        if sf_handle is not None:
            sf_handle.close()

    # Convert virtual coordinates back to physical seconds & Hz when scale_factor != 1
    if abs(sc - 1.0) > 1e-9:
        for e in all_events:
            for k_t in ("t0", "t1", "dur_s"):
                if k_t in e and e[k_t] is not None:
                    e[k_t] = round(float(e[k_t]) * sc, 5)
            for k_f in ("f_min", "f_max", "f_median", "secondary_voice_hz", "f_rep_hz"):
                if k_f in e and e[k_f] is not None:
                    e[k_f] = round(float(e[k_f]) / sc, 3)
            if "contour_t" in e:
                e["contour_t"] = [round(float(t) * sc, 5) for t in e["contour_t"]]
            if "contour_f" in e:
                e["contour_f"] = [round(float(f) / sc, 3) for f in e["contour_f"]]
        tech_lines_all = [float(f_l) / sc for f_l in tech_lines_all]

    all_events.sort(key=lambda e: e.get("t0", 0.0))

    # Calibrate FDR threshold from recording-internal surrogates
    real_scores = [float(e.get("delta_bic_tonal", 0.0)) for e in all_events]
    surr_cal = calibrate_fdr_threshold(real_scores, null_scores, target_fpr=target_fpr, min_threshold=12.0)
    thr_bic = float(surr_cal["threshold"])

    whistles = []
    impulses = []
    for e in all_events:
        if e.get("verdict") == "impulse":
            impulses.append(e)
            continue
        if e.get("verdict") == "tech":
            continue
        mc_pass = True
        if M >= 2 and e.get("mc") is not None:
            mc_pass = (e["mc"]["frac_zero_lag"] < 0.5 and (e["mc"]["mc_z"] > 2.0 or e["mc"]["closure_ms"] < 0.4))
        if (
            e.get("delta_bic_tonal", 0.0) >= thr_bic
            and e.get("tonal_impulse_ratio", 0.0) >= 0.18
            and e.get("harm_high_ratio", 1.0) < 0.25
            and e.get("box_tonal_capture", 0.0) >= 0.10
            and mc_pass
        ):
            e["certified_tonal"] = True
            whistles.append(e)
        else:
            e["certified_tonal"] = False

    # Optional Horvitz-Thompson completeness self-injection into residual (in virtual domain!)
    completeness = None
    if run_injection and residual_chunks:
        res_cat = np.concatenate(residual_chunks, axis=1)
        if res_cat.shape[1] >= int(2.0 * fs_v):
            snr_grid = [0.0, 3.0, 6.0, 10.0, 15.0]
            bg_rms = float(np.sqrt(np.mean(res_cat ** 2))) + 1e-12
            per_snr = {}
            for snr_db in snr_grid:
                hits = 0
                n_s = max(4, n_inject // len(snr_grid))
                for _ in range(n_s):
                    dur_i = float(rng.uniform(0.15, 0.55))
                    f_a = float(rng.uniform(max(fmin_v, 800.0), min(fmax_eff_v * 0.6, 16000.0)))
                    f_b = float(np.clip(f_a * rng.uniform(0.6, 1.8), max(fmin_v, 600.0), fmax_eff_v * 0.8))
                    s_inj, _, _ = _synthesize_injection_whistle(fs_v, dur_i, f_a, f_b, snr_db, bg_rms, rng=rng)
                    win_n = int(round((dur_i + 1.0) * fs_v))
                    if win_n >= res_cat.shape[1]:
                        continue
                    pos = int(rng.integers(0, res_cat.shape[1] - win_n))
                    seg = res_cat[:, pos:pos + win_n].astype(np.float64).copy()
                    ins = int(round(0.5 * fs_v))
                    for m in range(M):
                        seg[m, ins:ins + s_inj.size] += s_inj
                    ev = verify_event(
                        seg, fs=fs_v, t0=0.5, t1=0.5 + dur_i,
                        f0=min(f_a, f_b), f1=max(f_a, f_b), x_start_s=0.0,
                    )
                    if (
                        ev["delta_bic_tonal"] >= thr_bic
                        and ev["tonal_impulse_ratio"] >= 0.18
                        and ev["harm_high_ratio"] < 0.25
                        and ev["box_tonal_capture"] >= 0.10
                    ):
                        hits += 1
                per_snr[str(int(snr_db))] = round(hits / max(n_s, 1), 3)
            ht_sum = 0.0
            for w in whistles:
                s_est = w.get("tonal_snr_db", 10.0)
                nearest = min(snr_grid, key=lambda g: abs(g - s_est))
                p_det = max(0.15, per_snr.get(str(int(nearest)), 0.5))
                ht_sum += 1.0 / p_det
            completeness = {
                "p_det_by_snr_db": per_snr,
                "raw_whistle_count": len(whistles),
                "ht_corrected_count": round(ht_sum, 1),
            }

    # Deduplicate technical lines across chunks (within 5/sc Hz)
    tech_uniq: List[float] = []
    tol_hz = 5.0 / max(sc, 1e-6)
    for f_l in sorted(tech_lines_all):
        if all(abs(f_l - u) > tol_hz for u in tech_uniq):
            tech_uniq.append(round(f_l, 3))

    result: Dict[str, Any] = {
        "meta": {
            "source": str(wav_or_array) if is_path else "array",
            "fs": float(fs_phys),
            "n_channels": int(M),
            "t_start": round(float(t_lo_phys), 3),
            "t_end": round(float(t_hi_phys), 3),
            "duration_s": round(float(dur_proc_phys), 3),
            "fmin_hz": float(fmin_phys),
            "fmax_hz": float(fmax_eff_phys),
            "domain": dom_key or "dolphin",
            "scale_factor": float(sc),
            "clip_frac": round(float(np.mean(clip_fracs)) if clip_fracs else 0.0, 6),
            "tech_lines_hz": tech_uniq,
        },
        "summary": {
            "n_candidates": len(all_events),
            "n_whistles": len(whistles),
            "n_periodic_pulses": int(sum(1 for e in all_events if e.get("physics_class") == "periodic_pulse")),
            "n_impulses": len(impulses),
            "whistle_rate_per_min": round(len(whistles) / max(dur_proc_phys / 60.0, 1e-6), 2),
            "n_clicks_peeled": int(total_clicks),
            "click_rate_per_s": round(total_clicks / max(dur_proc_phys, 1e-6), 2),
            "n_biphonic": int(sum(1 for w in whistles if w.get("biphonic_detected"))),
        },
        "surrogate": surr_cal,
        "residual_stats": {
            "energy_explained_frac": round(float(max(0.0, 1.0 - res_energy_sum / (raw_energy_sum + 1e-30))), 4),
            "residual_excess_kurtosis_median": round(float(np.median(res_kurts)) if res_kurts else 0.0, 3),
        },
        "completeness": completeness,
        "whistles": whistles,
        "impulses": impulses,
        "events": all_events,
    }
    if return_residual and residual_chunks:
        result["residual"] = np.concatenate(residual_chunks, axis=1)
    return result
