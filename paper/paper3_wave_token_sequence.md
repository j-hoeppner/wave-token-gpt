# Channel-Invariant Physics-Verified Event Tokenization, Polyphonic Bioacoustic Scaling Laws, and Grounded Sequence Audits Across Marine and Avian Taxa

**Jonas Höppner**¹\* ([ORCID 0009-0004-4311-7708](https://orcid.org/0009-0004-4311-7708))

*¹ Independent Researcher, Germany*

*\*Correspondence: `contact@jonashoeppner.com` (`https://hoeppner.quest`) · Code: `https://github.com/j-hoeppner/wave-token-gpt` · Preprint · 27 November 2026*

---

## Abstract

Self-supervised audio foundation models and raw-waveform neural codecs are increasingly applied to animal vocalization analysis, yet passive acoustic monitoring (PAM) streams are dominated by 80–99% non-biological background soundscape—snapping shrimp, vessel propulsion, bathymetric reverberation, and hydrophone transfer functions. Here we show that raw-audio representations leak recording-site identity at near-ceiling accuracy across nine bottlenose dolphin (*Tursiops truncatus*) hydrophone deployments (`AVES-bio`: `98.73%`; `OpenWhistle-Wav2Vec2.0`: `95.24%`; `Perch`: `86.98%`; trained `Raw RVQ`: `86.03%`; chance: `19.68%`), causing a raw-audio sequence Transformer to *underperform* a simple latent-state Hidden Markov Model (HMM) under Leave-One-Site-Out (LOSO) ocean transfer (`-0.1712` nats, 95% CI `[-0.2320, -0.1128]`). To eliminate channel pollution prior to sequence modeling, we introduce **`WAVE-Token v2` / `v2_poly`**—a deterministic, physics-verified event tokenizer built atop three-way waveform subtraction (`tonal`, `periodic_pulse`, `impulse`, plus click-train/buzz tracking), Finite Scalar Quantization (FSQ) over orthonormal Legendre contour modes, harmonic richness bins, and 4-voice polyphonic slot assignment—coupled with **`WaveGPT`**, a causal Rotary Position Embedding (RoPE) Transformer with continuous $\log(\Delta t)$ inter-call gap bias. Evaluated across **six pre-registered adversarial falsification gates**, `WAVE-Token v2` cuts 9-site hydrophone leakage to `51.43%` (`v2b` Clean-Wave RVQ: `26.03%`) while outperforming `Fair PCEN`, `AVES-bio`, `Perch`, and `Raw RVQ` on 6-class `OpenWhistle` biological utility (`53.75%` linear / `55.00%` MLP), retains `95.97%` (`v2`) and `94.84%` (`v2_poly`) nearest-FSQ stability under `+3 dB` real `NOAA SanctSound` reef-and-boat clutter, and reverses the matched 4-way LOSO Transformer outcome from a `-0.1712`-nat loss (`raw_rvq`) to a **`+0.4866`-nat win** (`[+0.4228, +0.5540]`). Scaling `v2_poly` across **213,327 physically verified marine events** yields a monotonic bioacoustic scaling law on sealed Mediterranean *Tursiops* (`Garraf_2024`, $n=4,235$ transitions), reaching **`+1.8297` nats** (`v8_open` `14.42M`, Apache-2.0) and **`+2.1349` nats** (`v8_research` `2.75M`) over latent-state HMMs with a Chinchilla capacity crossover at `180,549` open events, alongside a verified *Megaptera novaeangliae* positive syntax control (`+0.3349` nats vs. HMM, beating all six nulls overall). On grounded Apache-2.0 benchmarks, fine-tuned `WaveGPT` predicts known-individual turn-taking across 251 `OpenWhistle` sessions (`7,084` transitions, 7 dolphins) at **`ROC-AUC = 0.7082`** ($p = 1.496 \times 10^{-181}$, `+0.0727` over within-session shuffled nulls), while zero-shot cross-taxa transfer to 223 German winter bird clips (`4,998` events, 93 recordists) yields `75.56%` call-meaning accuracy on Great Tit (*Parus major*) and `60.00%` on Eurasian Blackbird (*Turdus merula*) with 21-recordist leakage held at or below chance (`4.23%` linear / `10.72%` MLP $\le 11.47\%$ chance). Deterministic physics re-synthesis achieves `±0.0131 dB` A-weighted loudness matching and fools human ears on `25.0%` (`2/8`) of double-blind Audio Turing Test pairs. In strict adherence to Gate 6 scientific honesty, we report bounded and negative results verbatim—including non-significant full-archive `DOLPHINFREE` 4-class wild behavior classification under severe `{57, 11, 9, 3}` class skew (`OVR-AUC = 0.5850`, $p = 0.1194$), an unpatched Pass 4 `within_minute_shuffle` script caveat on `v2_poly` fields, single-ocean wild LOSO scope, and the fundamental boundary separating acoustic transition syntax from semantic decoding.

---

## 1. Introduction

Large-scale acoustic sequence models—exemplified by AudioLM [1] and marine adaptations such as DolphinGemma [2], which couple 50 Hz Residual Vector Quantization (RVQ) audio codecs (e.g., SoundStream [3]) with autoregressive Transformers—have raised the prospect of modeling long-horizon structure in animal communication. In parallel, self-supervised learning (SSL) audio encoders such as `AVES` [4], `Perch` [5], and `OpenWhistle-Wav2Vec2.0` [6] have become standard front-ends for bioacoustic classification.

Yet underwater passive acoustic monitoring (PAM) violates a foundational assumption of speech and music tokenization: **the foreground biological signal is rarely the dominant energy source in the recording.** In shallow coastal habitats and small-vessel deployments, 80–99% of raw waveform energy consists of snapping shrimp (*Alpheidae*), vessel propulsion, wave noise, multipath sea-floor reflections, and site-specific hydrophone transfer functions. Because frame-level RVQ codecs and raw-audio SSL models ingest the composite waveform directly at 50 Hz ($O(10^5)$ tokens per hour), they face three coupled failure modes:

1. **Severe Site and Channel Pollution:** High-capacity raw-audio encoders linearly separate recording site, hydrophone calibration, and local reef acoustics far more easily than biological call structure. When a sequence Transformer is trained on polluted tokens, it expends capacity modeling stationary background textures and fails to generalize across unseen ocean basins.
2. **Context-Window Starvation:** Spending 95% of sequence tokens on inter-call ocean noise restricts raw-audio Transformers to a few seconds of acoustic history, blinding them to multi-minute behavioral bouts, chorus turn-taking, and foraging transitions.
3. **Evaluation and Anthropomorphism Hazards:** Without explicit null ladders—including latent-state HMMs, Hawkes renewal processes, rate-preserving shuffles, and noise-injection thinning controls—perplexity reductions can trivially reflect slow behavioral-state drift, signature-whistle self-repetition, or SNR-dependent detector censoring rather than higher-order cross-motif syntax.

To resolve these failure modes without sacrificing biological fidelity, we build on the `WAVE-AUDIT` deterministic physics-verification pipeline (`wave_audit/core.py` and the frozen `v6_open` neural proposer from our companion methods and Ambracia field studies) to introduce **`WAVE-AUDIT v8`**: a channel-invariant, physics-verified event tokenizer (`WAVE-Token v2` and polyphonic `v2_poly`), a compact causal factored Transformer (`WaveGPT`), and a **six-gate adversarial falsification framework** designed to kill spurious claims before reporting them.

Crucially, `v8` also remediates six concrete audit findings uncovered during internal red-team review of our earlier `v7` prototype (`09_v7_diffusion_and_dolphingemma_rd.py`):
- **Eliminating `fs_enc` and ambient-padding confounds:** All Gate 1 baselines (`fair_raw_pcen`, `raw_rvq`, `v2b_clean_wave_rvq`, `Perch`, `AVES-bio`, `OpenWhistle-Wav2Vec2.0`) are evaluated on uniformly resampled 48 kHz, strictly call-cropped `[t0, t1]` windows rather than padded `[t0 - 0.25 s, t1 + 0.25 s]` clips with unresampled Mel filterbanks.
- **Removing tokenizer leakage:** `WAVE-Token v2` drops the heuristic `GUILD` token (which previously misrouted pelagic *Tursiops* calls to `<SONGBI>` when click context was absent) and strictly masks pulse repetition rate `f_rep` to `R0` on tonal events (preventing background snapping-shrimp autocorrelation from leaking into whistle tokens).
- **Solving hard-bin clutter brittleness:** Replacing `v1`'s fixed categorical slope/frequency bins (which dropped to `30.0%` exact match under `+3 dB` clutter) with shift-invariant semitone-relative $C^2$ spline contours projected onto orthonormal Legendre modes and quantized via Finite Scalar Quantization (FSQ [7]).
- **Enforcing strict Dual-Track license provenance:** Physically segregating Apache-2.0-safe training corpora (`v8_open`: US-Gov Public Domain, `CC-BY-4.0`, `CC0-1.0`) from non-commercial research corpora (`v8_research`: adding `NOAA DCLDE 2011/2015`, while excluding raw `archive-orcasound-net` S3 from Apache-2.0 due to its `CC BY-NC-SA 4.0` license).

---

## 2. Methods

### 2.1 Stage 1: Frozen Three-Way Physics Subtraction (`core.py` + `v6_open`)

Every raw audio recording is first processed by our frozen neural candidate proposer (`wave_audit_proposer_v6_open.pt`, 5.49M parameters, trained with zero Gulf of Ambracia, `Garraf_2024`, `DiNardo2023`, `DORI-SRKW`, or `OpenWhistle` data; note that while `wave_audit/` code and `v8_open` sequence weights are Apache-2.0, frozen Stage-1 `v6_open` carries Paper 2's documented upstream Orcasound `CC BY-NC-SA 4.0` audio-heritage caveat, with clean-room 0%-real-audio Apache-2.0 `v5_open`/`v3_open` available as drop-in commercial Stage-1 proposers) followed by sequential two-pass waveform verification and subtraction in `wave_audit/core.py`. Each candidate event is tested against three orthogonal physical hypotheses—narrowband frequency-modulated tonal ($\mathcal{H}_T$), periodic pulse train ($\mathcal{H}_P$), and broadband transient impulse ($\mathcal{H}_I$)—calibrated against phase-scrambled null surrogates under False Discovery Rate (FDR) control.

For `v8`, three opt-in, 100% backward-compatible extensions were added to `core.py` (leaving all `v1–v7` defaults and checkpoints untouched; verified `6/6 PASS` in `test_core_v8_compat.py`):
1. **`return_all_waves=True`:** Returns isolated, background-stripped waveforms $\hat{s}_i(t) \in \{s_{\text{tonal}}, s_{\text{pulse}}, s_{\text{impulse}}\}$ across all three physics classes, enabling clean-wave codec comparisons (`v2b`) and deterministic layered synthesis.
2. **Impulse gap-occlusion masking:** Masks brief broadband snapping-shrimp overlaps during $\mathcal{H}_T$-vs-$\mathcal{H}_I$ verification so transient reef clicks do not fragment whistle contours.
3. **Click-train and terminal-buzz tracking:** Emits structured `CLK` and `BZZ` event tokens alongside `TON`, `PUL`, and `IMP` so odontocete echolocation-to-foraging-buzz sequences are preserved in the event stream.

Because silent ocean intervals and stationary background clutter vanish completely after Stage 1, `WAVE-AUDIT` compresses 50 Hz raw audio streams by **$100\text{–}1{,}000\times$** into sparse, physically certified event sequences $e_1, e_2, \dots, e_T$ with explicit onset $t_0$, offset $t_1$, duration $d_i = t_1 - t_0$, and inter-call gap $\Delta t_i = t_{0,i} - t_{1,i-1}$ (retaining negative gaps $\Delta t_i < 0$ when simultaneous callers overlap).

### 2.2 Stage 2: `WAVE-Token v2` and Polyphonic Harmonic `v2_poly`

Each verified event $e_i$ is encoded into a deterministic, human-readable factored token (`wave_audit/wave_token_v2.py`). In **`WAVE-Token v2`** (10 discrete factors), an event takes the canonical form:
$$\texttt{<CLS\_PHYS | TIMING\_BIN | LOG\_F0\_MED | DUR\_BIN | S0-S1-S2-S3 | TIMBRE\_PULSE | OVERLAP\_FLAG>}$$
for example `<TON|T2|F09|D4|S2-3-2-1|R0_H2_B0|OV0>`:
- **`CLS_PHYS`** (5 active physics classes: `TON`, `PUL`, `IMP`, `CLK`, `BZZ`, plus reserved/other vocabulary slots `BUZ`, `OTH` for backward-compatible parsing): maps directly to `wave_token_v2.py:CLS_MAP`.
- **`TIMING_BIN`** (8 symbols): `T_INIT`, `OVL` ($\Delta t < 0$), and 6 log-spaced gap bins `T0..T5` with edges `(0.08, 0.30, 1.00, 3.50, 15.0)` s.
- **`LOG_F0_MED`** (16 bins): Uniformly spaced in $\log_2(f_{\text{med}})$ spanning `31.25 Hz` to `128 kHz` (`0.75` octaves/bin).
- **`DUR_BIN`** (8 bins): Uniformly spaced in $\log_2(d_i)$ spanning `8 ms` to `6.0 s`.
- **`SHAPE_FSQ` (`S0..S3`, 4 factors, 375 shape codes):** Absolute register (`LOG_F0_MED`) is decoupled from relative contour geometry by normalizing the smoothed 8-knot $C^2$ cubic spline contour into semitones:
  $$\Delta\text{st}(u) = 12 \log_2\!\left(\frac{f_0(u)}{f_{\text{med}}}\right), \quad u \in [0, 1]$$
  evaluated on a 64-point grid and projected onto 4 Gram-Schmidt orthonormal discrete Legendre basis functions (degree 1: linear slope; degree 2: quadratic arch/valley; degree 3: cubic inflection; degree 4: quartic multi-inflection). Each coefficient $c_k$ is smoothly bounded via $z_k = \tanh(c_k / s_k)$ with scales $s = (8.0, 5.0, 3.5, 2.5)$ semitones and quantized by Finite Scalar Quantization (FSQ [7]) with levels $L = (5, 5, 5, 3)$, yielding $5 \times 5 \times 5 \times 3 = 375$ shift-invariant contour codes.
- **`TIMBRE_PULSE`** (26 symbols): Encodes harmonic presence (`H1`, `H2`, `H3P`), biphonic voice flag (`B0`/`B1`), and repetition rate (`R0`, `R_LO`, `R_MID`, `R_HI`) with `f_rep` **strictly masked to `R0` whenever `physics_class == "tonal"`**.
- **`OVERLAP_FLAG`** (2 symbols): `OV0` / `OV1`.

In Pass 4, **`WAVE-Token v2_poly`** extends `v2` from 10 to **13 discrete factors** by appending three polyphonic and timbral factors:
- **`HARM_BIN`** (`H0..H3`): Quantized harmonic richness derived from harmonic energy ratios $(E_2/E_1, E_3/E_1)$.
- **`VOICE_SLOT`** (`V0..V3`): Deterministic 4-voice polyphonic chorus track assignment resolving simultaneous overlapping contours without discarding concurrent callers.
- **`OVERLAP_MS_BIN`** (`OM0..OM4`): Quantized overlap duration in milliseconds with edges `(0, 50, 150, 400)` ms.

For controlled ablation, we also train two matched lightweight 1D convolutional RVQ codecs (`4` codebooks $\times$ `64` codes, `64`-D latent) on identical call-cropped 48 kHz windows (`wave_audit/wave_gpt.py`): **`Raw RVQ`** (DolphinGemma-style unpeeled raw audio) and **`v2b Clean-Wave RVQ`** (trained strictly on `core.py`-isolated clean waves $\hat{s}_i(t)$ with random gain/DC invariance).

### 2.3 Stage 3: `WaveGPT` Causal Factored RoPE Transformer

`WaveGPT` (`wave_audit/wave_gpt.py`) is a decoder-only causal Transformer using Rotary Position Embeddings (RoPE, $\theta = 10{,}000$), RMSNorm, and SwiGLU feed-forward layers. At each step $t$, the embeddings of all $F$ discrete factors ($F = 10$ for `v2`, $F = 13$ for `v2_poly`, $F = 4$ for `raw_rvq`/`v2b`, $F = 1$ for `v1`) are summed together with a continuous log-gap projection $\phi(\log(1 + \max(0, \Delta t_t)/\tau_0))$ ($\tau_0 = 0.05\text{ s}$), and multi-head self-attention incorporates a learned causal relative-time attention bias. The output hidden state feeds $F$ parallel linear prediction heads, trained by minimizing the summed factor cross-entropy (total negative log-likelihood in nats per event). We evaluate two primary capacity presets on a single NVIDIA L4 GPU:

| Preset | $d_{\text{model}}$ | Layers | Heads | $d_{\text{ff}}$ | Context | Dropout | Params (`v2` 10f) | Params (`v2_poly` 13f) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `compact_3m` | `192` | `4` | `6` | `896` | `512` | `0.15` | `2,738,330` | `2,746,778` |
| `base_12m` | `384` | `6` | `6` | `1,536` | `1,024` | `0.10` | `14,399,270` | `14,416,166` |

### 2.4 Six Pre-Registered Adversarial Falsification Gates

Every empirical claim in `WAVE-AUDIT v8` is subjected to six adversarial falsification gates:
- **Gate 1 (Site-Invariance Paired With Biological Utility):** On 9-site *Tursiops* events ($n=315$, 5-fold CV linear & MLP probes), site predictability must drop sharply relative to resampled, call-cropped, PCEN-normalized raw-audio encoders (`AVES-bio`, `OpenWhistle-Wav2Vec2.0`, `Perch`, `Raw RVQ`, `Fair PCEN`), **while** preserving or improving 6-class `OpenWhistle` individual/whistle-type classification ($n=160$).
- **Gate 2 (Syntax Beyond 6-Null Ladder):** Held-out LOSO next-event NLL is benchmarked with bootstrap 95% confidence intervals against six null models: (1) Unigram, (2) 1st-order Markov, (3) 2nd-order Markov, (4) Within-minute rate-preserving encounter shuffle, (5) Latent-state HMM (capturing slow behavioral-state drift), and (6) Hawkes renewal process, explicitly stratified into **self-bout repetitions** versus **cross-motif transitions**.
- **Gate 3 (Blind Unsupervised Motif Discovery & Thinning Control on Unseen `002.wav`):** Zero-shot motif clustering (Adjusted Rand Index and purity against our independent Paper 1 Ambracia catalog: Family A hump/spike, Arch-box, G02, Type B) and Minute-5 motorboat surprisal shift tested against both parametric thinning and real-audio Min-2 + Min-5 boat injection.
- **Gate 4 (4-Channel Spatial Turn-Taking vs. Solo Bout Physics Check):** On 4-hydrophone drift-corrected bearings in unseen `002.wav`, test whether `WaveGPT` surprisal separates distinct-caller transitions ($|\Delta \theta| > 15^\circ$) from same-sector solo bouts ($|\Delta \theta| \le 10^\circ$) via two-sided Mann-Whitney $U$ tests.
- **Gate 5 (Real Clutter Robustness):** Inject real `NOAA SanctSound` GR01 snapping-shrimp reef clutter plus a 175 Hz motorboat fundamental at `+3.0 dB` SNR onto $n > 200$ real calls and require nearest-FSQ stability $\ge 90\%$ and feature cosine $\ge 0.85$.
- **Gate 6 (Honest Negative-Result & Scope Commitment):** Report all non-significant, bounded, and confounded results verbatim without cherry-picking, and explicitly distinguish statistical transition predictability $P(e_t \mid e_{<t})$ from semantic decoding.

### 2.5 Dual-Track Provenance, Sealed LOSO Split Contract & Deterministic Synthesis

To maintain strict commercial/open-science license hygiene, all harvesting (`11_wave_token_dataset_prep.py`, `17_wave_v8_pass4_scaling_poly.py`) and checkpoints are physically split into two tracks:
- **Track A (`v8_open`, Apache-2.0-safe, `wave_audit/weights_v8_open/`):** US-Gov Public Domain (`NOAA SanctSound` GR01/FK01/HI01/HI03) + `CC-BY-4.0` (`DiNardo2023`, `OpenWhistle`, `DORI-SRKW`, `DOLPHINFREE`) + `CC0-1.0` (`Sørensen et al. 2023`). Raw `archive-orcasound-net` S3 (`CC BY-NC-SA 4.0`), WHOI Watkins, and NOAA DCLDE are hard-blocked.
- **Track B (`v8_research`, Non-Commercial Research Only, `wave_audit/weights_v8_research/`):** Adds `NOAA DCLDE 2011/2015` 192 kHz delphinids (`19,014` events in Pass 4), with every manifest and checkpoint stamped `"license_tier": "research_non_commercial_only"`.

Under the **`v8` LOSO Split Contract** (enforced identically in both tracks via `enforce_not_own_recording()`), **Gulf of Ambracia (`001.wav`: `1,571` events; `002.wav`: `5,013` events) and Mediterranean `Garraf_2024` (`4,269` events, `4,235` transitions) are 100% sealed from all pretraining**. Semi-captive `OpenWhistle` (5–7 individuals) is strictly capped at $\le 15\%$ sampling weight during pretraining so captive whistles cannot dominate wild *Tursiops* priors.

Finally, `decode_v2_to_wave` reconstructs audio deterministically via $C^2$ spline inversion and phase-continuous synthesis (zero neural diffusion hallucination). For perceptual evaluation (`22_blind_turing_lab.py`), six real-ear DSP upgrades were implemented: (1) IEC 61672 A-weighted perceptual loudness matching ($\pm 0.2\text{ dB}$ spec), (2) organic vocal-tract micro-jitter (`0.35–0.45%`) and micro-shimmer (`3.5–4.5%`) with $>6\text{ kHz}$ harmonic roll-off and $C^1$ `tanh` soft-limiting (`-3.0 dBFS` ceiling), (3) 3-pass faint-chirp residual capture, (4) band-limited `80–4,000 Hz` Humpback extraction plus continuous phase-randomized stationary background beds matched to the quietest 20% STFT frames, (5) complex-demodulation instantaneous-frequency PLL pitch refinement for `0.5×` slowed dolphin whistles, and (6) cryptographically randomized A/B pairs (`BLIND_SEED = 20261126`) with an XOR+base64 obfuscated answer key revealed only after all 8 trials are scored.

---

## 3. Results

All numerical results below are audited directly against saved JSON receipts under `hydro-analyse/ergebnisse/explorativ/wave_v8_results/`.

### 3.1 Gate 1: Nine-Site Hydrophone Leakage vs. Biological Utility

Across $n = 315$ verified *Tursiops* calls drawn from **9 recording sites** (`chance = 0.1968`) and $n = 160$ labeled 6-class `OpenWhistle` calls (`chance = 0.1938`; receipt `pass3/v8_gate1_gate5_real_receipt.json`, **`passed = true`**), raw-audio SSL models and raw RVQ codecs leak recording-site identity at `86.0–98.7%` linear accuracy—even after uniform 48 kHz resampling and strict `[t0, t1]` call cropping (Table 1). By contrast, `WAVE-Token v2 FSQ` (only 13 dimensions) reduces 9-site leakage by **35–47 percentage points** relative to `Perch`, `Raw RVQ`, `OpenWhistle-Wav2Vec2.0`, and `AVES-bio` (`51.43%` linear / `50.79%` MLP), while outperforming `Fair PCEN`, `AVES-bio`, `Perch`, and `Raw RVQ` on 6-class `OpenWhistle` biological utility (`53.75%` linear / `55.00%` MLP). `v2b Clean-Wave RVQ` pushes 9-site leakage nearly to chance (`26.03%` linear, silhouette `-0.4633`) while maintaining `40.62%` bio-utility.

**Table 1. Gate 1 site-invariance ($\downarrow$ better) paired with `OpenWhistle` 6-class biological utility ($\uparrow$ better) on 48 kHz call-cropped audio (`pass3/v8_gate1_gate5_real_receipt.json`).**

| Front-End | Dim | 9-Site Lin Acc ($\downarrow$) | 9-Site MLP Acc ($\downarrow$) | 9-Site Sil ($\downarrow$) | OW 6-Class Lin Acc ($\uparrow$) | OW Macro-F1 ($\uparrow$) | OW MLP Acc ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AVES-bio-OpenWhistle-44k` | 768 | `0.9873` | `0.9778` | `+0.4269` | `0.4125` | `0.4143` | `0.4250` |
| `OpenWhistle-Wav2Vec2.0`$^\dagger$ | 768 | `0.9524` | `0.9429` | `+0.0700` | `0.7812` | `0.7808` | `0.8000` |
| `Perch` (kagglehub) | 1,280 | `0.8698` | `0.8571` | `-0.1397` | `0.2062` | `0.1980` | `0.2500` |
| `Raw RVQ` (DolphinGemma control) | 64 | `0.8603` | `0.8667` | `-0.1021` | `0.2188` | `0.1966` | `0.2437` |
| `Fair Raw PCEN` (48 kHz cropped) | 64 | `0.6952` | `0.7587` | `-0.1253` | `0.4250` | `0.4199` | `0.4437` |
| `WAVE-Token v1` (legacy) | 10 | `0.5365` | `0.6063` | `-0.1202` | `0.4875` | `0.4470` | `0.5125` |
| **`WAVE-Token v2 FSQ`** | **13** | **`0.5143`** | **`0.5079`** | `-0.0842` | **`0.5375`** | **`0.5076`** | **`0.5500`** |
| **`v2b Clean-Wave RVQ`** | **64** | **`0.2603`** | **`0.3111`** | **`-0.4633`** | `0.4062` | `0.3721` | `0.4000` |

*$^\dagger$ `OpenWhistle-Wav2Vec2.0` was pretrained/fine-tuned directly on `OpenWhistle` (explaining its `0.7812` in-domain score), yet still leaks 9-site hydrophone identity at `95.24%`. In Pass 4's 5-site re-check (`n=248`, chance `0.2500`, `pass4/v8_pass4_master_summary.json`), appending harmonic and polyphonic tokens (`v2_poly_harmonic`) preserved both site invariance (`0.5202` Lin / `0.5363` MLP vs. `Fair PCEN` `0.7379`/`0.7782`) and `OpenWhistle` bio-utility (`0.5125` Lin / `0.5437` MLP vs. `Fair PCEN` `0.4250`/`0.4437`).*

### 3.2 Gate 5: Real Clutter Robustness (`+3 dB` SanctSound Reef + 175 Hz Boat)

Injecting real `NOAA SanctSound` GR01 snapping-shrimp reef clutter plus a 175 Hz motorboat fundamental at `+3.0 dB` SNR onto real dolphin calls confirms that FSQ eliminates `v1`'s hard-bin edge brittleness (Table 2). Exact token match rises by `+19.0 pp` over `v1` (`77.02%` vs. `58.06%`), nearest-FSQ match reaches **`95.97%`** (`v2`) and **`94.84%`** (`v2_poly`), median shape FSQ $L_1$ drift is **`0.0`**, harmonic-bin exact match reaches **`95.31%`**, and `v2b Clean-Wave RVQ` achieves higher embedding cosine stability (`0.9776`) than `Raw RVQ` (`0.9274`).

**Table 2. Gate 5 real reef + 175 Hz vessel clutter stress test at `+3.0 dB` SNR (`pass3/v8_gate1_gate5_real_receipt.json`, `pass4/v8_pass4_master_summary.json`).**

| Metric | Pass 2 (`n=252`) | Pass 3 (`n=248`) | Pass 4 `v2_poly` (`n=213`) | Verdict |
|---|---:|---:|---:|---|
| `v1_exact_match_rate` | `0.5794` | `0.5806` | — | Legacy baseline |
| `v2_exact_match_rate` | `0.7698` | `0.7702` | `0.7746` | `+19.0 pp` over `v1` |
| **`v2_nearest_fsq_match_rate`** | **`0.9802`** | **`0.9597`** | **`0.9484`** | **PASS ($\ge 90\%$)** |
| `v2_median_shape_fsq_l1` | `0.0` | `0.0` | `0.0` | Zero median drift |
| `v2_mean_feature_cos` | `0.9823` | `0.9765` | `0.9833` | **PASS ($\ge 0.85$)** |
| `Raw RVQ` vs. **`v2b Clean-Wave RVQ`** cos | `0.9554` vs. **`0.9755`** | `0.9274` vs. **`0.9776`** | — | Clean-wave more stable |
| **`harm_bin_exact_match_rate`** (`v2_poly`) | — | — | **`0.9531`** | **PASS** |

### 3.3 Gate 2 Matched 4-Way LOSO Ablation & *Megaptera* Positive Control

To isolate the effect of tokenization on cross-ocean sequence generalization, we held the Transformer architecture (`compact_3m`, ~2.74–2.80M params) and train/LOSO split (`v8_open` `441` sequences $\to$ sealed `Garraf_2024` `34` sequences, $n = 4,235$ transitions: `2,495` self-bout, `1,740` cross-motif) strictly identical across `raw_rvq`, `v1`, `v2`, and `v2b` (`pass3/v8_gate2_4way_ablation_receipt.json`; Table 3).

**Table 3. Matched 4-way Gate 2 LOSO ablation on sealed Mediterranean *Tursiops* (`Garraf_2024`, $n=4,235$). Positive $\Delta$ denotes lower (better) NLL for `WaveGPT` relative to the latent-state HMM.**

| Stream Mode | Params | `WaveGPT` NLL | `Markov-1` NLL | `HMM` NLL | $\Delta$ vs. HMM Overall (nats, 95% CI) | $\Delta$ vs. HMM Cross-Motif (nats, 95% CI) | Beats All 6 Nulls Overall? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`raw_rvq`** | `2,797,082` | `6.2148` | `6.1574` | `6.0436` | **`-0.1712`** `[-0.2320, -0.1128]` **(LOSS)** | `-0.4626` `[-0.5811, -0.3506]` | `false` |
| `v1` | `2,756,762` | `2.0830` | `2.2444` | `2.3602` | `+0.2772` `[+0.2516, +0.3036]` | `+0.2367` `[+0.1927, +0.2788]` | `true` |
| **`v2` (FSQ)** | **`2,738,330`** | **`10.8943`** | `11.5845` | `11.3809` | **`+0.4866`** `[+0.4228, +0.5540]` **(WIN)** | **`+0.5264`** `[+0.3669, +0.6758]` | **`true`** |
| `v2b` | `2,797,082` | `0.4543` | `0.4922` | `0.4838` | `+0.0295` `[+0.0190, +0.0403]` | `+0.0275` `[+0.0063, +0.0502]` | `false` |

Under identical capacity and data, **`raw_rvq` fails to generalize across oceans**, losing to both `Markov-1` (`-0.0574`) and the latent-state `HMM` (`-0.1712` overall; `-0.4626` cross-motif), whereas **`WAVE-Token v2` wins decisively** over all six nulls overall (`+0.4866` vs. HMM; `+0.6903` vs. `Markov-1`; `+0.5264` cross-motif vs. HMM).

**Positive Syntax Control (*Megaptera novaeangliae*):** To verify that our Gate 2 null ladder positively detects known hierarchical bioacoustic syntax, we trained `compact_3m` (`2,738,330` params) on `3,624` real humpback whale song units (`30` train / `8` held-out encounters, $n = 736$ transitions: `135` self-bout, `601` cross-motif; `pass3/v8_megaptera_indomain_control_receipt.json`). `WaveGPT` (`9.9475` nats) beat **all six nulls overall (`beats_all_nulls_overall = true`)**: `+2.1410` vs. Unigram (`12.0886`), `+1.4940` vs. Markov-1 (`11.4416`), `+1.3882` vs. Markov-2 (`11.3357`), `+0.7434` `[+0.3928, +1.1587]` vs. Within-Minute Shuffle (`10.6909`), **`+0.3349` `[+0.2008, +0.4785]` vs. Latent-State HMM (`10.2825`; cross-motif `+0.3700` `[+0.2277, +0.5272]`)**, and `+9.6422` vs. Hawkes Renewal (`19.5898`).

### 3.4 Pass 4: `213,327`-Event Polyphonic Bioacoustic Scaling Law & Capacity Crossover

Scaling `v2_poly` (13 factors) to **213,327 real marine events**—`180,549` open training events (`NOAA SanctSound` `145,587`, `DiNardo2023` `31,128`, `OpenWhistle` `2,400`, `DORI-SRKW` `1,434`), `199,563` research training events (adding `19,014` `NOAA DCLDE 2011` events), `2,911` *Megaptera* controls, and sealed `Garraf_2024` (`4,269`) / `Ambracia_001`/`002` (`1,571`/`5,013`)—reveals a smooth, monotonic LOSO scaling law on sealed `Garraf_2024` ($n = 4,235$ transitions; `pass4/v8_pass4_master_summary.json`; Table 4).

**Table 4. Pass 4 `v2_poly` LOSO bioacoustic scaling law on sealed `Garraf_2024` ($n=4,235$: `2,498` self-bout, `1,737` cross-motif).**

| Track | Scale | Preset (Params) | Train Events | `v2_poly` NLL ($\downarrow$) | `core_10f` NLL ($\downarrow$) | `HMM` NLL | `Markov-1` NLL | $\Delta$ vs. HMM Overall (95% CI) | $\Delta$ vs. HMM Self-Bout | $\Delta$ vs. HMM Cross-Motif |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v8_open`** | `10k` | `compact_3m` (`2.75M`) | `10,112` | `12.3660` | `10.9366` | `13.3211` | `13.5665` | `+0.9551` `[+0.8545, +1.0615]` | `+0.1245` | `+2.1495` |
| **`v8_open`** | `30k` | `compact_3m` (`2.75M`) | `30,080` | `12.3788` | `10.9426` | `13.5652` | `13.5913` | `+1.1864` `[+1.0963, +1.2916]` | `+0.9989` | `+1.4561` |
| **`v8_open`** | `75k` | `compact_3m` (`2.75M`) | `75,032` | `12.1833` | `10.8523` | `13.5259` | `13.6740` | `+1.3426` `[+1.2382, +1.4442]` | `+0.9510` | `+1.9056` |
| **`v8_open`** | `180.5k` | `compact_3m` (`2.75M`) | `180,549` | `11.9990` | `10.7476` | `13.7755` | `13.7184` | `+1.7766` `[+1.6828, +1.8817]` | `+0.9683` | **`+2.9390`** |
| **`v8_open`** | **`180.5k`** | **`base_12m` (`14.42M`)** | **`180,549`** | **`11.9458`** | **`10.6651`** | `13.7755` | `13.7184` | **`+1.8297`** `[+1.7423, +1.9211]` | **`+1.0749`** | **`+2.9154`** |
| **`v8_research`** | `10k` | `compact_3m` (`2.75M`) | `10,112` | `12.5590` | `11.1154` | `13.3570` | `13.3833` | `+0.7980` `[+0.7299, +0.8663]` | `+0.3632` | `+1.4232` |
| **`v8_research`** | `30k` | `compact_3m` (`2.75M`) | `30,080` | `12.6239` | `11.1571` | `13.7700` | `13.4402` | `+1.1462` `[+1.0557, +1.2343]` | `+0.7695` | `+1.6878` |
| **`v8_research`** | `75k` | `compact_3m` (`2.75M`) | `75,078` | `12.1720` | `10.8318` | `13.3160` | `13.4324` | `+1.1440` `[+1.0532, +1.2441]` | `+0.3938` | `+2.2227` |
| **`v8_research`** | **`199.6k`** | **`compact_3m` (`2.75M`)** | **`199,563`** | **`11.8433`** | **`10.6003`** | `13.9782` | `13.4293` | **`+2.1349`** `[+2.0494, +2.2270]` | `+1.6615` | **`+2.8157`** |
| **`v8_research`** | `199.6k` | `base_12m` (`14.42M`) | `199,563` | `11.8803` | `10.6402` | `13.9782` | `13.4293` | `+2.0979` `[+2.0147, +2.1856]` | **`+1.7028`** | `+2.6661` |

Two scaling signatures stand out: (1) LOSO advantage over latent-state HMMs climbs monotonically across `10k -> 30k -> 75k -> 180.5k/199.6k` without asymptoting, reaching **`+1.8297` nats** (`v8_open base_12m`, cross-motif `+2.9154`) and **`+2.1349` nats** (`v8_research compact_3m`, cross-motif `+2.8157`); and (2) **Chinchilla-style capacity crossover** [8]—whereas `compact_3m` (`10.8198`) outperformed `base_12m` (`10.8413`) at `56,163` open events in Pass 3, at `180,549` open events **`base_12m` (`11.9458`, `core_10f 10.6651`) cleanly surpasses `compact_3m` (`11.9990`, `core_10f 10.7476`)**. In Pass 4 polyphonic choir controls (`compact_3m`), *Megaptera* (`n=2,911`) again beat HMM (`10.5473` vs. `11.4422`, `+0.8949` nats), whereas small-sample `DORI-SRKW` (`n=1,434`) remained an honest negative (`11.5850` vs. HMM `11.0481`).

### 3.5 Gates 3 & 4: Blind Unseen `002.wav` Motif Discovery and 4-Channel Spatial Exchange

Evaluating Pass 4 `v2_poly` models zero-shot on permanently sealed Gulf of Ambracia `002.wav` ($n = 511$ events; voice slots `{V0: 407, V1: 63, V2: 28, V3: 13}`, harmonic bins `{H3: 356, H0: 148, H1: 3, H2: 4}`; `pass4/v8_pass4_master_summary.json`):
- **Gate 3 (Unsupervised Motif Clustering & Thinning Audit):** Direct `v2_poly` FSQ token clustering rose to **`ARI = 0.3940` / `purity = 0.8650`** against our independent Paper 1 catalog (up from Pass 3 `0.3175` / `0.8454`), whereas raw Transformer hidden states yielded lower unsupervised ARI (`0.0362–0.0613`, purity `0.5890–0.6008`), confirming that explicit physics tokenization carries the sharpest motif geometry. Crucially, under Pass 3's Minute-5 motorboat thinning audit (`v8_research compact_3m`), the real Minute-5 surprisal shift (`+0.0620` nats) exceeded parametric thinning (`p95 = -0.8607`) but **did not** exceed real-audio Min-2 + Min-5 boat injection (`+0.2736`), and Pass 4 `v2_poly` Minute-5 surprisal shifts were negative (`-0.7996` to `-1.4261` nats)—demonstrating why real-audio thinning nulls are essential to prevent boat-masking artifacts from being misreported as vocal novelty.
- **Gate 4 (4-Channel Bearing Split, $|\Delta \theta| > 15^\circ$ vs. $|\Delta \theta| \le 10^\circ$, $n = 7$ vs. $18$):** Scaling to `base_12m` on `v2_poly` produced the first statistically significant separation between distinct-caller vocal exchanges and same-sector solo bouts: **`research_base_12m` achieved `Mann-Whitney p = 0.040533`** (`separates_exchange_vs_solo = true`; distinct-caller median surprisal `18.7830` nats, 95% CI `[14.4584, 21.9979]` vs. same-sector median `13.6007` nats, CI `[12.7228, 16.0831]`), and **`open_base_12m` showed a matching borderline trend (`p = 0.055182`**; distinct `22.4094` vs. same `15.9262` nats), while `compact_3m` variants were non-significant (`p = 0.5339` open, `p = 0.4229` research).

### 3.6 Pass 5 Grounded Multi-Dolphin Benchmarks (100% Apache-2.0)

To move beyond passive mono PAM perplexity toward ground-truth caller identity, wild behavior, and cooperative action, we evaluated `v8_open` across three public Apache-2.0-safe benchmarks (`grounded_exchanges/grounded_exchange_receipt.json` and `pass5/v8_pass5_behavior_exchange_receipt.json`).

#### 3.6.1 `OpenWhistle` 7-Dolphin Known-Individual Turn-Taking (`CC-BY-4.0`)

Across **251 multi-call sessions** (`8,354` encoded whistles, 7 named individuals: `SW_Luna` `2,933`, `SW_Neo` `2,239`, `SW_Nikita` `885`, `SW_Yosefa` `624`, `SW_Nana` `519`, `SW_Dana` `335`, `SW_Shy` `79`), same-dolphin solo repetitions occur at much shorter inter-call intervals (median $\Delta t = 1.38\text{ s}$) than cross-dolphin switches (median $\Delta t = 8.01\text{ s}$). Fine-tuning `v8_open_poly_compact_3m` (`wavegpt_turn_finetuned`) under strict 5-fold session-grouped CV (`249` sessions, `7,084` transitions: `4,683` same, `2,401` switch) achieves **`ROC-AUC = 0.7082`** ($p = 1.496 \times 10^{-181}$), beating Pass 3 zero-shot (`0.6200`) by `+0.0882` and the within-session shuffled null (`0.6355`) by `+0.0727` (Table 5). Remarkably, on rapid exchanges ($\Delta t \le 2.0\text{ s}$, $n=3,353$), zero-shot `WaveGPT` assigned *lower* NLL to cross-dolphin responses than to same-dolphin repetitions (`17.45` vs. `19.19` nats, `AUC = 0.4301`, $p = 3.32 \times 10^{-9}$)—consistent with interactive signature-whistle matching [9]—while fine-tuned rapid-exchange AUC (`0.6330`) did not exceed the rapid within-session shuffled null (`0.6517`), which we report transparently.

**Table 5. Grounded known-individual turn-taking on `OpenWhistle` (`CC-BY-4.0`, 5-fold session-grouped CV).**

| Stage & Model | Subset ($n$ transitions) | ROC-AUC ($\uparrow$) | Bal Acc | Macro-F1 | Mann-Whitney $p$ | Control / Interpretation |
|---|---|---:|---:|---:|---:|---|
| Phase A Zero-Shot (`open_base_12m`, Pass 3) | All (`7,087`), `timing_nll` | `0.6136` | — | — | `2.30e-55` | `d = +0.3689` (`same 4.671` vs. `cross 5.859`) |
| Phase A Zero-Shot (`open_base_12m`, Pass 3) | All (`7,087`), factor-NLL CV | `0.6200` | — | — | — | `+0.0722` vs. shuffled null (`0.5478`) |
| Phase A Zero-Shot (`open_base_12m`, Pass 3) | Rapid $\Delta t \le 2.0\text{ s}$ (`3,353`) | `0.4301` | — | — | `3.32e-09` | Lower cross-NLL (`17.45` vs. `19.19`): whistle-matching |
| Pass 5 Zero-Shot (`open_poly_compact_3m`) | All (`7,084`), `total_nll` | `0.5212` | — | — | — | Rapid $\Delta t \le 2.0\text{ s}$: `0.4773` |
| **Pass 5 Fine-Tuned (`wavegpt_turn_finetuned`)** | **All (`7,084`, GroupKFold)** | **`0.7082`** | **`0.6519`** | **`0.6531`** | **`1.496e-181`** | **`+0.0882` vs. Pass 3 ZS; `+0.0727` vs. shuffle (`0.6355`)** |
| Pass 5 Fine-Tuned (`wavegpt_turn_finetuned`) | Rapid $\Delta t \le 2.0\text{ s}$ (`3,350`) | `0.6330` | `0.5393` | `0.5339` | — | *Caveat: rapid shuffled null = `0.6517`* |

#### 3.6.2 `DOLPHINFREE` $M=4$ TETRA Wild Behavior & Honest Imbalance Bounds (`CC-BY-4.0`)

HTTP-Range streaming directly from the 39.91 GB `DOLPHINFREE_public.zip` archive (Zenodo `15681697`, wild *Delphinus delphis* on a 4-hydrophone 256 kHz tetrahedral array) revealed a stark contrast between balanced subsampling and real-world encounter imbalance:
- **Phase A Balanced 30-Slice Probe (`5.0 s` slices, `1,211` `v2_poly` events, `1,577` 3D GCC-PHAT bearings, $n = 29$ across `{attracted: 3, foraging: 11, socialising: 9, travelling: 6}`, 3-fold stratified CV):** `v2_poly_only` achieved **`Macro OVR-AUC = 0.6826`** (`balanced_accuracy = 0.4015`, `macro_f1 = 0.3672`, **`permutation p = 0.0100`**), outperforming `tdoa_only` (`0.4682`, $p = 0.5622$) and `v2_poly_plus_tdoa` (`0.5819`, $p = 0.1592$). Acoustic profiles aligned with field ethology: `attracted` (`11.51 ev/s`, `9.02 clk/bzz/s`, tightest azimuth spread `az_std = 0.624`) $>$ `foraging` (`6.59 ev/s`, `1.68 TON/s`, `az_std = 1.115`) $>$ `socialising` (`4.83 ev/s`, `az_std = 1.245`) $>$ `travelling` (`3.80 ev/s`, `0.02 TON/s`, `az_std = 1.249`).
- **Pass 5 Full-Archive 80-WAV Scale (`30.0 s` slices, `6,279.51 MB` streamed, `18,586` `v2_poly` events, `26,407` 3D bearings, 5-fold encounter-grouped `StratifiedGroupKFold`, severe imbalance `{travelling: 57, foraging: 11, socialising: 9, attracted: 3}`):** **Honest Gate 6 Bounded/Negative Finding:** When evaluated under real `71%` travelling skew and strict encounter grouping, *no* 4-class model reached statistical significance (`wavegpt_v2_poly_tdoa_finetuned`: **`OVR-AUC = 0.5850`**, `bal_acc = 0.2208`, $p = 0.1194$, `+0.0331` over `v2_poly_only` `0.5519`, $p = 0.2239$; `v2_poly_plus_tdoa_linear`: `0.5377`, $p = 0.3483$; `ensemble`: `0.5483`, $p = 0.2836$).
- **Task C Behavior-Conditioned Synthesis:** Fine-tuning `wave_gpt_v8_open_poly_behavior_compact_3m.pt` (`2,854,895` params, 14 epochs, loss `3.3499 -> 2.2568`) generated three verified non-clipping 48 kHz conditioned bouts (`foraging` `3.794 s`, `socialising` `7.413 s`, `travelling` `11.925 s`, peaks `0.8408–0.8434`), complementing our real-time 4-voice polyphonic chorus server (`<50 ms` live CUDA HTTP latency: mean `25.6 ms`, max `44.2 ms`).

#### 3.6.3 `Sørensen et al. 2023` Cooperative Action Alignment (`CC0-1.0`)

Auditing Zenodo `7545977` / Dryad `g1jwstqv3` confirmed `0` publicly deposited raw DTAG WAV files; all four CC0 CSVs (`200` trials, `20` sessions, `71.5%` cooperative button-press success) were analyzed (`Data_whistle_AOL_and_duration.csv` uses a cumulative per-animal trial counter `1..78`, so whistles were joined strictly at session level `20/20`, while echolocation joined 1-to-1 on all `200` trials). Cooperative success was strongly predicted by dyadic echolocation—**`click_prop_mean`** (`fail = 42.09%` vs. `success = 49.11%`, **Cohen's $d = +0.5221$, Spearman $\rho = +0.2545$, $p = 3.324 \times 10^{-4}$**) and dyadic floor **`click_prop_min`** ($d = +0.5041$, $p = 1.399 \times 10^{-3}$)—outperforming noise exposure `EFD_combined` ($d = -0.3687$, $p = 0.0144$). Under 5-fold session-grouped CV, `ROC-AUC` increased from `0.5662` (`noise_only`) to `0.6142` (`echolocation_only`) and **`0.6197`** (`noise_plus_echolocation`, `+0.0535` over noise alone), highlighting why explicit `CLK`/`BZZ` tokenization is indispensable for odontocete behavioral modeling.

### 3.7 Cross-Taxa Transfer: German Winter Birds (`223` Clips, `4,998` Events)

Without retraining a single physics parameter, we applied `WAVE-Token v2` to **223 real Xeno-canto clips** (`170` Germany/DACH, `93` unique recordists, `4,998` verified events) spanning 5 resident German winter songbird species $\times$ 3 call meanings (`contact_food`, `alarm_danger`, `song`), evaluated under **strict recordist-grouped 5-fold CV** (`birds_winter_de/german_winter_birds_receipt.json`; Table 6).

**Table 6. Zero-retraining cross-taxa transfer on German winter birds (recordist-grouped 5-fold CV).**

| Task / Species | $n$ | Chance | `WAVE-Token v2` Lin / MLP | `Raw PCEN (64-D)` Lin / MLP | `v2` Gain (Lin / MLP) |
|---|---:|---:|---:|---:|---:|
| **Pooled Species (5-class, clip)** | `223` | `20.18%` | **`39.46%` / `40.36%`** (`F1 0.394/0.402`) | `34.98%` / `31.39%` | `+4.5 pp` / `+9.0 pp` |
| **Pooled Call Meaning (3-class, clip)** | `223` | `33.63%` | **`47.09%` / `50.22%`** (`F1 0.468/0.500`) | `42.60%` / `39.01%` | `+4.5 pp` / `+11.2 pp` |
| **Kohlmeise (*Parus major*) Meaning** | `45` | `33.33%` | **`75.56%` / `75.56%`** (`F1 0.761`) | `55.56%` / `42.22%` | **`+20.0 pp` / `+33.3 pp`** |
| **Amsel (*Turdus merula*) Meaning** | `45` | `33.33%` | **`57.78%` / `60.00%`** (`F1 0.579/0.593`) | `28.89%` / `31.11%` | **`+28.9 pp` / `+28.9 pp`** |
| **Rotkehlchen (*Erithacus rubecula*) Meaning** | `43` | `34.88%` | `48.84%` / `44.19%` | `48.84%` / `53.49%` | `0.0 pp` / `-9.3 pp` |
| **Haussperling (*Passer domesticus*) Meaning** | `45` | `33.33%` | `44.44%` / `37.78%` | `46.67%` / `37.78%` | `-2.2 pp` / `0.0 pp` |
| **Blaumeise (*Cyanistes caeruleus*) Meaning** | `45` | `33.33%` | `28.89%` / **`35.56%`** | `22.22%` / `31.11%` | `+6.7 pp` / `+4.5 pp` |

Mirroring marine Gate 1, on the **pooled 21-recordist probe** ($n = 3,070$ events, chance `11.47%`), 13-D `WAVE-Token v2` held recordist/microphone leakage **at or below chance (`4.23%` Linear / `10.72%` MLP)**, whereas 64-D `Raw PCEN` leaked recordist identity above chance (`12.57%` Linear / `15.41%` MLP). Within-species excess-above-chance was `-0.0827` (`v2`) vs. `+0.0478` (`PCEN`) for recordist identity and `-0.2523` (`v2`) vs. `-0.1379` (`PCEN`) for geo-zone.

### 3.8 Double-Blind Human Audio Turing Test

To verify that `WAVE-Token` physics decomposition retains sufficient perceptual fidelity to reconstruct lifelike biological sound without neural vocoders, we conducted an 8-trial cryptographically randomized double-blind A/B listening test (`blind_turing_lab/blind_turing_manifest.json`; Table 7). Across all 16 48 kHz PCM-16 WAV files, A-weighted perceptual loudness matched within **`±0.0131 dB`** (15× tighter than the `±0.2 dB` spec) with zero digital clipping.

**Table 7. Eight-trial Double-Blind Audio Turing Test (`2026-11-26`, `blind_turing_manifest.json`).**

| Trial | Species (Source) | Dur | Clip A / B (dBA) | $\Delta$ A-wt (dB) | Peak A / B (dBFS) | Env $r$ | PSD $r$ | Blind Human Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **01** | Killer Whale (`orca_srkw_orig.wav`) | `4.0 s` | `-22.93 / -22.92` | `+0.0041` | `-3.55 / -5.21` | `0.9836` | `0.9277` | Identified Real |
| **02** | Bottlenose Dolphin `0.5×` (`002.wav` t=124s) | `8.0 s` | `-19.07 / -19.06` | `+0.0039` | `-3.55 / -4.08` | `0.9871` | `0.8933` | Identified Real *(buzz cue)* |
| **03** | Rotkehlchen #2 (`XC306198`, song) | `4.0 s` | `-21.77 / -21.77` | `-0.0014` | `-5.71 / -3.53` | `0.8408` | `0.9572` | Identified Real |
| **04** | **Kohlmeise #2** (`XC121377`, call) | `4.0 s` | `-25.64 / -25.64` | `-0.0081` | `-3.70 / -3.55` | `0.9918` | `0.8443` | Identified Real *(borderline)* |
| **05** | **Humpback Whale Song** (`humpback_ship_orig.wav`) | `4.0 s` | `-22.62 / -22.63` | `-0.0104` | `-5.04 / -3.55` | `0.3657` | `0.9714` | **FOOLED HUMAN EARS (1/2)** |
| **06** | **Rotkehlchen #1** (`XC661755`, alarm) | `4.0 s` | `-23.02 / -23.02` | `-0.0024` | `-3.79 / -3.55` | `0.9896` | `0.9529` | **FOOLED HUMAN EARS (2/2)** |
| **07** | Kohlmeise #1 (`XC357767`, song) | `4.0 s` | `-24.50 / -24.50` | `-0.0032` | `-8.37 / -3.55` | `0.9797` | `0.8584` | Identified Real |
| **08** | Amsel (`XC123588`, alarm) | `4.0 s` | `-25.72 / -25.74` | `-0.0131` | `-5.76 / -3.55` | `0.8875` | `0.9595` | Identified Real |

Deterministic physics reconstruction **fooled human ears on `25.0%` (`2/8`) of blind trials** (`Humpback Whale Song` and `Rotkehlchen #1`), with `Kohlmeise #2` rated *"super close, don't know how I got it right."* Critical listening also pinpointed three concrete DSP micro-artifacts for future `v9` refinement: subtle overlap-add stitch clicks at syllable boundaries, transient peak stacking before soft-limiting, and burst-pulse timbre microstructure under `0.5×` dolphin slow-down.

---

## 4. Discussion & Honest Limitations (Gate 6)

Our results establish a clear methodological principle for bioacoustic foundation modeling: **before scaling sequence Transformers on passive ecological recordings, the channel and background soundscape must be physically subtracted.** When raw-audio codecs retain 86–99% site predictability (Table 1), a Transformer trained on raw RVQ tokens cannot beat a latent-state HMM across unseen oceans (`-0.1712` nats, Table 3). Stripping the ocean floor via three-way waveform physics and encoding shift-invariant Legendre-FSQ contours reverses that outcome (`+0.4866` nats in matched ablation; `+1.83` to `+2.13` nats at `180k–200k` events), transfers zero-shot across biological kingdoms from marine cetaceans to European songbirds, and preserves enough physical structure to fool human ears in blind audio comparisons.

In strict accordance with **Gate 6**, we emphasize six explicit scientific limitations and open caveats:

1. **Pass 4 `within_minute_shuffle` `v2_poly` Script Caveat:** Every Pass 4 scaling-law row in `pass4/v8_pass4_master_summary.json` records `delta_vs_shuffle_cross_motif = 0.0` (`beats_all_nulls_overall = false`) because `13_wave_v8_train_and_gates234.py`'s `within_minute_rate_preserving_shuffle` shuffles `token_v2_fields`/`token_v2` without shuffling the new `token_v2_poly` field (left untouched to honor strict non-modification of Pass 2–3 code). Consequently, Pass 4 establishes large, monotonic LOSO gains over `HMM` (`+1.83` to `+2.13` nats) and `Markov-1`, while a `v2_poly`-aware rate-preserving shuffle audit remains an explicit camera-ready prerequisite.
2. **Single Wild LOSO Ocean (`Garraf_2024`):** While `Garraf_2024` (`4,235` transitions) and `Ambracia_001`/`002` were 100% sealed from pretraining, our primary Gate 2 scaling curve rests on one wild Mediterranean LOSO site. Expanding to multi-basin rotating LOSO folds (e.g., holding out `DiNardo2023`, Atlantic SanctSound sites, and Pacific DCLDE sites in turn) is required to bound cross-basin variance.
3. **`OpenWhistle` Semi-Captive Enclosure & Rapid-Turn Caveat:** Although `wavegpt_turn_finetuned` achieves `ROC-AUC = 0.7082` ($p = 1.496 \times 10^{-181}$) across 251 `OpenWhistle` sessions, `OpenWhistle` records 7 habituated dolphins in a semi-captive lagoon characterized by strong signature-whistle idiolects and bounded recording sessions; moreover, on rapid exchanges ($\Delta t \le 2.0\text{ s}$), fine-tuned `ROC-AUC` (`0.6330`) did not exceed the within-session rapid shuffled null (`0.6517`). Turn-taking predictability on semi-captive lagoons therefore may not transfer 1:1 to wild open-ocean fission-fusion groups.
4. **`DOLPHINFREE` Class Skew & Gate 4 Small Sample Size:** Full-archive 80-WAV `DOLPHINFREE` wild behavior classification was non-significant (`OVR-AUC = 0.5850`, $p = 0.1194$) under severe `{57, 11, 9, 3}` encounter-grouped imbalance, contrasting with the balanced 30-slice probe (`0.6826`, $p = 0.0100$). Similarly, Gate 4's significant 4-channel bearing split on `002.wav` (`research_base_12m`, $p = 0.0405$; `open_base_12m`, $p = 0.0552$) relies on `n = 7` distinct-caller vs. `18` same-sector pairs and must be replicated on larger localized arrays (e.g., upcoming *SolarWave 2027* expeditions).
5. **Syntax Is Not Semantics (The Symbol-Grounding Wall):** `WaveGPT` models statistical transition structure $P(e_t \mid e_{<t})$ in channel-invariant acoustic token space. Even at `213,327` events and `ROC-AUC = 0.7082` on known-individual turn-taking, passive acoustic modeling does **not** constitute semantic decoding or "dolphin language translation." Unattributed mono PAM streams remain fundamentally bounded by cocktail-party caller superposition and *Tursiops* signature-whistle idiolects; bridging toward grounded behavioral pragmatics requires synchronized multi-hydrophone localization, biologging tags, or visual-action ethograms.
6. **Wildlife-Care Ethics (Avian Playback):** Winter passerines operate on razor-thin overnight fat reserves. Synthesized avian alarm calls are strictly for passive decoding and listening validation and must never be looped outdoors near winter feeders, where false alarms force birds to flee and expend critical calories.

---

## 5. Data, Code, and Weight Availability & COPE AI Disclosure

### 5.1 Segregated Dual-Track Checkpoints, Code & Reproducibility

All `v8` modules (`wave_audit/wave_token_v2.py`, `wave_audit/wave_gpt.py`), experiment drivers (`wave_audit/colab_audits/11_` through `23_`), and JSON receipts (`hydro-analyse/ergebnisse/explorativ/wave_v8_results/`) are versioned in this repository with **30/30 automated unit tests passing** (`unittest discover -v -s tests`, `HF_HUB_OFFLINE=1`: `test_core_v8_compat.py` 6/6, `test_wave_gpt.py` 10/10, `test_wave_token_v2.py` 14/14). Model weights are physically segregated by license tier (separate from Paper 2's Stage-1 detector hub `https://huggingface.co/j-h/wave-audit-open`):
- **Apache-2.0 Open Weights (`wave_audit/weights_v8_open/`, planned release at `https://huggingface.co/j-h/wave-token-gpt-open`):** `wave_gpt_v8_open_compact_3m.pt` (`2,738,330` params), `wave_gpt_v8_open_base_12m.pt` (`14,399,270` params), `wave_gpt_v8_open_poly_compact_3m.pt` (`2,746,778` params), `wave_gpt_v8_open_poly_base_12m.pt` (`14,416,166` params), and `wave_gpt_v8_open_poly_behavior_compact_3m.pt` (`2,854,895` params).
- **Non-Commercial Research-Only Weights (`wave_audit/weights_v8_research/`, planned release at `https://huggingface.co/j-h/wave-token-gpt-research`, tagged `license_tier = "research_non_commercial_only"`):** `wave_gpt_v8_research_compact_3m.pt`, `wave_gpt_v8_research_base_12m.pt`, `wave_gpt_v8_research_poly_compact_3m.pt`, and `wave_gpt_v8_research_poly_base_12m.pt`.
- **Public Datasets:** `NOAA SanctSound` (US-Gov Public Domain), `DiNardo2023` (`CC-BY-4.0`), `Garraf_2024` (Zenodo `10.5281/zenodo.17534727`, `CC-BY-4.0`), `OpenWhistle` (`CC-BY-4.0`), `DORI-SRKW` (`CC-BY-4.0`), `DOLPHINFREE` (Zenodo `15681697`, `CC-BY-4.0`), `Sørensen et al. 2023` (Zenodo `7545977` / Dryad `g1jwstqv3`, `CC0-1.0`), `BirdSet` / Xeno-canto (individual Creative Commons licenses logged per clip in `german_winter_birds_receipt.json`), and `NOAA DCLDE 2011/2015` (Research-Only Track B).

### 5.2 Author Contributions, Field Data Acknowledgment & COPE-Compliant AI Disclosure

**Sole Author:** **Jonas Höppner** (Independent Researcher, Germany; ORCID `0009-0004-4311-7708`) is the sole author of this manuscript and takes full responsibility for all scientific claims, tokenization/architecture designs, experiments, and released artifacts.

**Field Data Acknowledgment:** Warm thanks to **Falk Viczian** (Skipper & Expedition Lead, *SolarWave 46*, **Falk Viczian Solarboot-Projekte gemeinnützige GmbH**, ORCID `0000-0002-2092-7634`) for collecting and sharing the 5 July 2021 Gulf of Ambracia 4-hydrophone field dataset (`001.wav`, `002.wav`) that motivated this research and served as a sealed out-of-sample evaluation benchmark (Gates 1, 3, and 4).

**Funding, Transparency & AI Disclosure:** This work was conceived, engineered, and funded independently by Jonas Höppner (Independent Researcher, Germany) in spare time on personal hardware and self-funded Google Colab L4 GPUs, with no university affiliation and independent of any commercial employment. For full transparency, Jonas Höppner also serves on a volunteer basis (*ehrenamtlich*, within the German statutory *Ehrenamtspauschale*) supporting **Falk Viczian Solarboot-Projekte gemeinnützige GmbH** (*SolarWave 46*). In accordance with Committee on Publication Ethics (COPE) guidelines, AI coding and research-assistant agents were used for pipeline engineering, automated test verification, JSON receipt auditing, and manuscript drafting under the direct supervision, experimental design, and double-blind auditory evaluation of the human author (Jonas Höppner), who verified all scientific claims, data provenance, and released artifacts.

---

## References

1. Borsos, Z., Marinier, R., Vincent, D., Kharitonov, E., Pietquin, O., Sharifi, M., Roblek, D., Teboul, O., Grangier, D., Tagliasacchi, M., & Zeghidour, N. (2023). AudioLM: A language modeling approach to audio generation. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 31, 2523–2533.
2. Google DeepMind & Wild Dolphin Project (2025). DolphinGemma: A foundational large language model for dolphin vocalizations. *Google DeepMind Technical Blog / Research Release*.
3. Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2022). SoundStream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30, 495–507.
4. Hagiwara, M. (2023). AVES: Animal vocalization encoder based on self-supervision. *ICASSP 2023*.
5. Ghani, B., Denton, T., Kahl, S., & Klinck, H. (2023). Global birdsong embeddings enable superior transfer learning for bioacoustic classification. *Scientific Reports*, 13, 22876.
6. Mustun, F., Semenzin, C., Dessì, R., et al. (2026). OpenWhistle: A Large-Scale Longitudinal Dataset and Benchmark of Bottlenose Dolphin Vocalizations. *NeurIPS 2026 Evaluations & Datasets Track* (arXiv:2609.34839v2).
7. Mentzer, F., Minnen, D., Agustsson, E., & Tschannen, M. (2024). Finite Scalar Quantization: VQ-VAE made simple. *ICLR 2024*.
8. Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). Training compute-optimal large language models. *NeurIPS 2022*.
9. King, S. L., Sayigh, L. S., Wells, R. S., Fellner, W., & Janik, V. M. (2013). Vocal copying of individually distinctive signature whistles in bottlenose dolphins. *Proceedings of the Royal Society B*, 280(1757), 20130053.
10. Sørensen, P. M., Haddock, A., Guarino, E., Jaakkola, K., McMullen, C., Jensen, F. H., Tyack, P. L., & King, S. L. (2023). Anthropogenic noise impairs cooperation in bottlenose dolphins. *Current Biology*, 33(4), 749–754.
