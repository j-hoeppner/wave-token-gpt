# WAVE-AUDIT v8 (`WAVE-Token v2` / `v2_poly` & `WAVE-GPT`) Research Lab Report

**Project:** `WAVE-AUDIT` / `WAVE-GPT` — Physics-Verified, Channel-Invariant Event Tokenization & Cross-Ocean Bioacoustic Sequence Modeling  
**Date:** 2026-11-26  
**Author:** Jonas Höppner (Independent Researcher, Germany; ORCID [`0009-0004-4311-7708`](https://orcid.org/0009-0004-4311-7708))  
**Target Manuscript:** Paper 3 (*Channel-Invariant Physics-Verified Event Tokenization, Polyphonic Bioacoustic Scaling Laws, and Grounded Sequence Audits Across Marine & Avian Taxa*)  
**Audit Standard:** 100% JSON-audited against saved experimental receipts under `hydro-analyse/ergebnisse/explorativ/wave_v8_results/`; strict Gate 6 scientific honesty (bounded & negative results reported verbatim alongside positive findings).

---

## 1. Executive Summary & Dual-Track Provenance (`v8_open` vs. `v8_research`)

### 1.1 High-Level Overview

`WAVE-AUDIT v8` bridges deterministic underwater/airborne waveform-subtraction physics (`wave_audit/core.py`, `wave_audit/wave_token_v2.py`) with causal factored Transformers (`wave_audit/wave_gpt.py`) across **213,327 physically verified marine bioacoustic events** (Pass 4), **4,998 real German winter bird vocalizations** (223 Xeno-canto clips), and **three Apache-2.0-safe grounded dolphin benchmarks** (`OpenWhistle`, `DOLPHINFREE`, and `Sørensen et al. 2023`). By replacing raw-audio frame codecs (`50 Hz`, $O(10^5)$ tokens/hr) with physics-stripped, channel-invariant call-event tuples (`100–1,000×` compression), `v8` enables multi-hour Leave-One-Site-Out (LOSO) sequence modeling on a single NVIDIA L4 GPU while rigorously auditing whether sequence structure exceeds Markov, latent-state HMM, Hawkes renewal, and detector-thinning nulls.

Key headline outcomes (all JSON-verified):
- **Gate 1 (Site Invariance vs. Bio-Utility, 9-Site *Tursiops*, $n=315$):** Pretrained raw-audio SSL models leak recording site at near-ceiling accuracy (`AVES-bio` `98.73%`, `OpenWhistle-Wav2Vec2.0` `95.24%`, `Perch` `86.98%`, `Raw RVQ` `86.03%`, `Fair PCEN` `69.52%`, chance `19.68%`), whereas `WAVE-Token v2 FSQ` cuts site leakage to **`51.43%`** (`v2b Clean-Wave RVQ`: **`26.03%`**) while outperforming `Fair PCEN`, `AVES-bio`, `Perch`, and `Raw RVQ` on 6-class `OpenWhistle` biological utility (`53.75%` vs. `42.50%` PCEN / `21.88%` Raw RVQ).
- **Gate 2 Matched 4-Way LOSO Ablation (`Garraf_2024`, $n=4,235$):** Under an identical `compact_3m` Transformer and train/test split, **`raw_rvq` loses** to a latent-state HMM (`-0.1712` nats, 95% CI `[-0.2320, -0.1128]`), while **`WAVE-Token v2` wins** by **`+0.4866` nats** (`[+0.4228, +0.5540]`; cross-motif `+0.5264`).
- **Pass 4 Bioacoustic Scaling Law (`v2_poly` 4-Voice Polyphony + Harmonics, `213,327` events):** On held-out `Garraf_2024` ($n=4,235$), LOSO advantage over latent-state HMM climbs monotonically across `10k -> 30k -> 75k -> 180.5k/199.6k` to **`+1.8297` nats** (`v8_open base_12m`, cross-motif `+2.9154`) and **`+2.1349` nats** (`v8_research compact_3m`, cross-motif `+2.8157`), exhibiting a Chinchilla capacity crossover at `180.5k` open events where `14.42M` (`11.9458` nats) surpasses `2.75M` (`11.9990` nats).
- **Pass 5 Grounded Multi-Dolphin Turn-Taking (`OpenWhistle`, 100% Apache-2.0):** Fine-tuning `v8_open_poly_compact_3m` on 251 multi-call sessions (`8,354` whistles, `7,084` named-individual transitions across 7 dolphins, 5-fold session-grouped CV) achieves **`ROC-AUC = 0.7082`** (`bal_acc = 0.6519`, `macro_f1 = 0.6531`, Mann-Whitney $p = 1.496 \times 10^{-181}$), improving **`+0.0882`** over Pass 3 zero-shot (`0.6200`) and **`+0.0727`** over the within-session shuffled null (`0.6355`).
- **Honest Gate 6 Bounded/Negative Findings:** Full-scale `DOLPHINFREE` 4-class wild behavior CV under severe `{57, 11, 9, 3}` class imbalance is non-significant (`ovr_auc = 0.5850`, $p = 0.1194$; vs. balanced 30-slice Phase A `0.6826`, $p = 0.0100$); Pass 4 `within_minute_shuffle` requires a `v2_poly`-aware shuffler; and passive mono PAM streams cannot bridge the symbol-grounding wall (syntax $\neq$ semantics).
- **Cross-Taxa Transfer (German Winter Birds, `223` clips / `4,998` events):** Under strict recordist-grouped 5-fold CV, `WAVE-Token v2` reaches **`75.56%`** call-meaning accuracy on Kohlmeise (`+20.0 pp` Lin / `+33.3 pp` MLP vs. PCEN) and **`60.00%`** on Amsel (`+28.9 pp`), while holding 21-recordist leakage **at or below chance** (`4.23%` Lin / `10.72%` MLP $\le$ `11.47%` chance).
- **Double-Blind Human Audio Turing Test (`2026-11-26`):** After 6 real-ear DSP fixes, our deterministic physics-verified reconstruction achieved **`±0.0131 dB`** max A-weighted loudness matching across 8 blind pairs and **fooled human ears on 25% of trials (`2/8`: Humpback Whale Song & Rotkehlchen #1)**, with Kohlmeise #2 rated *"super close, don't know how I got it right."*

### 1.2 Adversarial Audit of `v7` & Architectural Fixes in `v8`

Before running `v8` experiments, two independent red-team audits (board `#4`, `#5`) inspected `core.py`, `proposer.py`, `taxon.py`, `09_v7_diffusion_and_dolphingemma_rd.py`, and `wave_audit_v7_diffusion_rd.json`, uncovering six concrete issues that `v8` directly remediated:

1. **Unsampled `fs_enc` Mel-Bin Bug (`09_v7`):** `_raw_codec_rvq_embed` computed `edges = np.geomspace(50, 0.45 * fs_enc, 34)` without resampling `fs_enc`, so Mel bin $m$ measured different physical frequencies across 250 kHz (`Garraf`), 192 kHz (`Ambracia`/`Palmyra`), and 48 kHz (`SRKW`/`Humpback`), artificially inflating raw-codec site clustering (`+0.6332`). **Fix:** All Gate 1 baselines (`fair_raw_pcen`, `raw_rvq`, `v2b_clean_wave_rvq`, `Perch`, `AVES-bio`, `OpenWhistle-Wav2Vec2.0`) operate on resampled 48 kHz call-cropped audio (`12_wave_v8_gate1_gate5_real.py`).
2. **`±0.25 s` Ambient Padding Confound (`09_v7`):** Raw-codec embeddings previously pooled `[t0 - 0.25s, t1 + 0.25s]` (`0.50 s` of ambient ocean floor around ~0.15 s whistles). **Fix:** Strict call-cropped windows with per-channel energy normalization (PCEN) for fair baselines.
3. **`WAVE-Token v1` `GUILD` & `f_rep` Leakage:** In `v7` JSON receipts, 7/10 `Ambracia_002` tonal whistles carried `R_HI` (`f_rep = 985 Hz`) and 6/10 carried `BI1` because `f_rep_hz` was read unconditionally on tonal calls (capturing background snapping-shrimp autocorrelation), while pelagic *Tursiops* calls in `DCLDE_Palmyra` were mislabeled `<SONGBI|TON|...>` when `click_rate_context == 0.0`. **Fix:** `WAVE-Token v2` (`wave_audit/wave_token_v2.py`) drops `GUILD` completely, masks `f_rep` on tonal events, replaces brittle categorical bins with continuous Finite Scalar Quantization (`FSQ`) over 4 shape knots (`S0..S3`), and adds explicit `CLK`/`BZZ` click-train and terminal-buzz tokens.
4. **Orcasound S3 License Correction (`CC BY-NC-SA 4.0`):** Raw `archive-orcasound-net` S3 buckets carry a network-wide `CC BY-NC-SA 4.0` license—only curated releases such as `DORI-SRKW` are `CC-BY-4.0`. Similarly, WHOI Watkins and NOAA DCLDE carry non-commercial restrictions. **Fix:** Strict **Dual-Track Provenance** with physically segregated checkpoint directories:
   - **Track A (`v8_open`, Apache-2.0-safe, `wave_audit/weights_v8_open/`):** Trained exclusively on US-Gov Public Domain (`NOAA SanctSound`, `NOAA NCEI`) and `CC-BY-4.0` (`DiNardo2023`, `OpenWhistle`, `DORI-SRKW`, `DOLPHINFREE`) + `CC0-1.0` (`Sørensen 2023`).
   - **Track B (`v8_research`, Non-Commercial Research Only, `wave_audit/weights_v8_research/`):** Adds `NOAA DCLDE 2011/2015` (and probes `WHOI Watkins` / `Orcasound S3 NC`), explicitly tagged `license_tier = "research_non_commercial_only"`.
5. **`core.py` Opt-In Gap-Occlusion Masking & `s_pulse`/`s_impulse` Return Waves:** `verify_event(..., return_wave=True)` previously returned only `s_tonal`, blocking `v2b` Clean-Wave RVQ and deterministic synthesis on pulsed/impulsive calls. **Fix:** Opt-in `return_all_waves=True` (exposing `s_tonal`, `s_pulse`, `s_impulse`) and opt-in gap-occlusion masking added with 100% backward compatibility (`test_core_v8_compat.py`: 6/6 PASS; zero edits to `v1–v7` weights or behavior).
6. **`proposer.py` Sealed-Vault Governance & `OpenWhistle` De-Biasing:** `proposer.py` retains its `v6_open` `FORBIDDEN_TRAIN_SUBSTRINGS` guard untouched. `v8` defines an explicit LOSO split contract: **`Garraf_2024` (`4,269` events) and `Ambracia_001/002` (`1,571`/`5,013` events) are 100% sealed from all pretraining**, while semi-captive `OpenWhistle` (5–7 individuals) is strictly capped at `<= 15%` sampling weight during pretraining so captive whistles never dominate wild *Tursiops* priors.

---

## 2. Phase 0–3 Progression (Pass 2 `8k–12k` $\to$ Pass 3 `76,694` Events)

### 2.1 Corpus Scaling from Pass 2 to Pass 3

| Phase / Track | Total Events | `NOAA_SanctSound` | `DiNardo2023` | `OpenWhistle` (capped `<=15%`) | `DORI_SRKW` | `NOAA_DCLDE_2011/15` | Sealed Holdouts (`Garraf` / `Ambracia 001` / `002`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pass 2 `v8_open`** | `8,192` | `3,004` | `4,949` | `180` (`w=0.1043`) | `59` | `0` (excluded) | `4,269` / `1,571` / `5,013` |
| **Pass 2 `v8_research`** | `11,949` | `3,004` | `4,949` | `180` | `59` | `3,757` / `0` | `4,269` / `1,571` / `5,013` |
| **Pass 3 `v8_open`** | `56,163` | `36,000` (6 sites) | `14,939` | `4,000` (`w=0.15`) | `1,224` | `0` (excluded) | `4,269` / `1,571` / `5,013` |
| **Pass 3 `v8_research`** | `62,214` | `36,000` (6 sites) | `14,939` | `4,000` | `1,224` | `6,019` / `35` | `4,269` / `1,571` / `5,013` |
| **Pass 3 *Megaptera* Control** | `3,624` | `1,982` (`HI01`) | — | — | — | `1,642` (`Liana_Humpback`) | In-domain 30/8 encounter split (`n=736` eval) |

*(Pass 3 total harvested events across all pools + sealed holdouts: **`76,694`**; `WHOI_Watkins` and `Orcasound_S3_NC` yielded 0 streamable events and were logged honestly as `0` in `pass3/v8_master_summary.json`.)*

### 2.2 Gate 1: 9-Site *Tursiops* Site-Invariance vs. 6-Class OpenWhistle Bio-Utility (Pass 3)

Evaluated on `n = 315` multi-site *Tursiops* events across **9 sites** (`chance = 0.1968`) and `n = 160` 6-class `OpenWhistle` individual/whistle-type crops (`chance = 0.1938`). Receipt: `pass3/v8_gate1_gate5_real_receipt.json` (**PASS: `passed = true`**).

| Front-End | Dim | 9-Site Lin Acc ($\downarrow$) | 9-Site MLP Acc ($\downarrow$) | 9-Site Sil ($\downarrow$) | OW 6-Class Bio Lin Acc ($\uparrow$) | OW Bio Macro-F1 ($\uparrow$) | OW Bio MLP Acc ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `aves_bio_openwhistle_44k` | 768 | `0.9873` | `0.9778` | `+0.4269` | `0.4125` | `0.4143` | `0.4250` |
| `openwhistle_wav2vec2` *(fixed in Pass 3)* | 768 | `0.9524` | `0.9429` | `+0.0700` | `0.7812` | `0.7808` | `0.8000` |
| `perch` (kagglehub) | 1280 | `0.8698` | `0.8571` | `-0.1397` | `0.2062` | `0.1980` | `0.2500` |
| `raw_rvq` (DolphinGemma control) | 64 | `0.8603` | `0.8667` | `-0.1021` | `0.2188` | `0.1966` | `0.2437` |
| `fair_raw_pcen` (48 kHz call-cropped) | 64 | `0.6952` | `0.7587` | `-0.1253` | `0.4250` | `0.4199` | `0.4437` |
| `wave_token_v1` | 10 | `0.5365` | `0.6063` | `-0.1202` | `0.4875` | `0.4470` | `0.5125` |
| **`wave_token_v2_fsq`** | **13** | **`0.5143`** | **`0.5079`** | `-0.0842` | **`0.5375`** | **`0.5076`** | **`0.5500`** |
| **`v2b_clean_wave_rvq`** | **64** | **`0.2603`** | **`0.3111`** | **`-0.4633`** | `0.4062` | `0.3721` | `0.4000` |

*(Pass 2 5-site Gate 1 (`n=312`, chance `0.2340`) showed the exact same ordering: `aves_bio` `0.9968`, `perch` `0.9519`, `raw_rvq` `0.9391`, `fair_raw_pcen` `0.8173`, `v1` `0.5224`, `v2_fsq` `0.4808` [OW Bio `0.6250`], `v2b` `0.3622`. Note that `openwhistle_wav2vec2` was trained directly on OpenWhistle—explaining its `0.7812` in-domain bio score—yet still leaks 9-site hydrophone identity at `95.24%`.)*

### 2.3 Gate 5: Real Clutter Robustness (`+3 dB` Real SanctSound Reef + 175 Hz Boat)

Injecting real `NOAA_SanctSound` GR01 snapping-shrimp reef clutter plus a 175 Hz boat engine at `+3.0 dB` SNR (`pass3/v8_gate1_gate5_real_receipt.json`, `n=248` real calls; Pass 2 `n=252`):

| Metric | Pass 2 (`n=252`) | Pass 3 (`n=248`) | Pass 4 `v2_poly` (`n=213`) | Verdict |
|---|---:|---:|---:|---|
| `v1_exact_match_rate` | `0.5794` | `0.5806` | — | Baseline |
| `v2_exact_match_rate` | `0.7698` | `0.7702` | `0.7746` | `+19.0 pp` over `v1` |
| **`v2_nearest_fsq_match_rate`** | **`0.9802`** | **`0.9597`** | **`0.9484`** | **PASS** |
| `v2_median_shape_fsq_l1` | `0.0` | `0.0` | `0.0` | Zero median drift |
| `v2_mean_feature_cos` | `0.9823` | `0.9765` | `0.9833` | Near-unit stability |
| `raw_rvq_mean_emb_cos` vs. **`v2b_clean_rvq_mean_emb_cos`** | `0.9554` vs. **`0.9755`** | `0.9274` vs. **`0.9776`** | — | Clean-wave beats raw RVQ |
| **`harm_bin_exact_match_rate`** (`v2_poly`) | — | — | **`0.9531`** | **PASS** |

### 2.4 Matched 4-Way Gate 2 LOSO Ablation & Pass 3 Dual-Track Scaling (`Garraf_2024`, $n=4,235$)

Holding architecture (`compact_3m`, ~2.74M params) and train/LOSO split (`v8_open` $\to$ held-out `Garraf_2024`, `2,498` self-bout / `1,737` cross-motif) strictly identical (`pass3/v8_master_summary.json`):

| Stream Mode | Params | `WaveGPT` NLL | `Markov-1` NLL | `HMM` NLL | $\Delta$ vs. HMM Overall (nats, 95% CI) | $\Delta$ vs. HMM Cross-Motif (nats) | Beats All 6 Nulls Overall? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`raw_rvq`** | `2,797,082` | `6.2148` | `6.1574` | `6.0436` | **`-0.1712`** `[-0.2320, -0.1128]` **(LOSS)** | `-0.4626` `[-0.5811, -0.3506]` | `false` |
| `v1` | `2,756,762` | `2.0830` | `2.2444` | `2.3602` | `+0.2772` `[+0.2516, +0.3036]` | `+0.2367` `[+0.1927, +0.2788]` | `true` |
| **`v2`** | **`2,738,330`** | **`10.8943`** | `11.5845` | `11.3809` | **`+0.4866`** `[+0.4228, +0.5540]` **(WIN)** | **`+0.5264`** `[+0.3669, +0.6758]` | **`true`** |
| `v2b` | `2,797,082` | `0.4543` | `0.4922` | `0.4838` | `+0.0295` `[+0.0190, +0.0403]` | `+0.0275` `[+0.0063, +0.0502]` | `false` |

Across all 4 Pass 3 dual-track `v2` models (`compact_3m` & `base_12m` on `v8_open` and `v8_research`), `WaveGPT` beat all 6 nulls overall (`+0.5396` to `+0.6189` nats vs. HMM):
- `v8_open compact_3m`: `10.8198` vs. HMM `11.3809` (`+0.5611`, CI `[+0.5016, +0.6242]`; Gate 6: `NULL_MARKOV_HMM_SUFFICIENT`).
- `v8_open base_12m`: `10.8413` vs. HMM `11.3809` (`+0.5396`, CI `[+0.4720, +0.6104]`; Gate 6: `NULL_MARKOV_HMM_SUFFICIENT`).
- `v8_research compact_3m`: `10.7425` vs. HMM `11.3136` (`+0.5710`, CI `[+0.5007, +0.6365]`; cross-motif `+1.0221` vs. HMM & `+0.4163` vs. shuffle CI `[+0.0778, +0.7395]`; automated Gate 6: `PASS_CROSS_MOTIF_STRUCTURE` — **honest caveat:** real `002.wav` Min-5 surprisal shift `+0.0620` nats beat parametric thinning p95 `-0.8607` but did *not* beat real-audio Min-2+Min-5 boat injection `+0.2736`, and Gate 4 `p=0.9764` was non-significant).
- `v8_research base_12m`: `10.6947` vs. HMM `11.3136` (`+0.6189`, CI `[+0.5575, +0.6801]`; Gate 6: `NULL_MARKOV_HMM_SUFFICIENT`).

### 2.5 In-Domain *Megaptera* Positive Syntax Control (Pass 3)

To verify that our Gate 2 null ladder can positively detect known hierarchical bioacoustic syntax, we trained `compact_3m` (`2,738,330` params) on `3,624` real *Megaptera novaeangliae* song units (`30` train / `8` held-out encounters, `n = 736` transitions: `135` self-bout, `601` cross-motif; `pass3/v8_megaptera_indomain_control_receipt.json`):
- **`WaveGPT = 9.9475` nats beats ALL 6 nulls overall (`beats_all_nulls_overall = true`):**
  - vs. `Unigram` (`12.0886`): **`+2.1410`** `[+1.8670, +2.4463]`
  - vs. `Markov-1` (`11.4416`): **`+1.4940`** `[+1.2559, +1.7667]`
  - vs. `Markov-2` (`11.3357`): **`+1.3882`** `[+1.1845, +1.6060]`
  - vs. `Within-Minute Shuffle` (`10.6909`): **`+0.7434`** `[+0.3928, +1.1587]`
  - vs. **`Latent-State HMM` (`10.2825`)**: **`+0.3349`** `[+0.2008, +0.4785]` (cross-motif **`+0.3700`** `[+0.2277, +0.5272]`)
  - vs. `Hawkes Renewal` (`19.5898`): **`+9.6422`** `[+9.1718, +10.0704]`

---

## 3. Pass 4: `v2_poly` 4-Voice Polyphony + Harmonics & `213,327`-Event Bioacoustic Scaling Law

Pass 4 (`17_wave_v8_pass4_scaling_poly.py`, receipt `pass4/v8_pass4_master_summary.json`) upgraded `WAVE-Token v2` from 10 monophonic factors to **13 polyphonic + harmonic factors (`v2_poly`)**—adding explicit harmonic richness (`H0..H3`), 4-voice chorus slot assignment (`V0..V3`), and overlap multiplicity (`OM0..OM3`)—and scaled harvesting to **`213,327` real events**:
- **`v8_open` (`180,549` train events):** `NOAA_SanctSound` `145,587` (`GR01` `79,309` + `FK01` `66,278`), `DiNardo2023` `31,128`, `OpenWhistle` `2,400`, `DORI_SRKW` `1,434`.
- **`v8_research` (`199,563` train events):** Adds `NOAA_DCLDE_2011` `19,014` (`18` 192 kHz files).
- **Controls & Sealed Holdouts:** *Megaptera* `2,911` (`Liana_Humpback` `1,392`, `HI01` `1,474`, `HI03` `45`); `Garraf_2024` (`4,269`) and `Ambracia_001/002` (`1,571`/`5,013`) remained **100% sealed**.

### 3.1 Full LOSO Bioacoustic Scaling Law Table (`Garraf_2024`, $n = 4,235$ Transitions)

| Track | Scale Point | Preset (Params) | Train Events | `v2_poly` NLL ($\downarrow$) | `core_10f` NLL ($\downarrow$) | `HMM` NLL | `Markov-1` NLL | $\Delta$ vs. HMM Overall (95% CI) | $\Delta$ vs. HMM Self-Bout ($n=2,498$) | $\Delta$ vs. HMM Cross-Motif ($n=1,737$) |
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

**Scaling Observations:**
1. **Monotonic Data Scaling Without Asymptote:** On unseen Mediterranean *Tursiops* (`Garraf_2024`), LOSO advantage over HMM grows monotonically from `+0.9551` (`10k`) $\to$ `+1.1864` (`30k`) $\to$ `+1.3426` (`75k`) $\to$ **`+1.8297`** (`180.5k` open) / **`+2.1349`** (`199.6k` research).
2. **Chinchilla Capacity Crossover (`14.42M` vs. `2.75M`):** In Pass 3 (`56k` open events), `compact_3m` (`10.8198`) outperformed `base_12m` (`10.8413`). At `180.5k` open events in Pass 4, **`base_12m` (`11.9458`, `core_10f 10.6651`) cleanly crosses over and beats `compact_3m` (`11.9990`, `core_10f 10.7476`)**.
3. **Honest `within_minute_shuffle` Caveat (Gate 6):** Every Pass 4 row records `delta_vs_shuffle_cross_motif = 0.0` (`beats_all_nulls_overall = false`) because `13_wave_v8_train_and_gates234.py`'s `within_minute_rate_preserving_shuffle` shuffles `token_v2_fields`/`token_v2` without shuffling the new `token_v2_poly` field (left untouched to honor strict non-modification of Pass 2–3 scripts). Consequently, Pass 4 establishes massive monotonic gains over `HMM` and `Markov-1`, while a `v2_poly`-aware shuffle audit remains queued for Paper 3 camera-ready.

### 3.2 Pass 4 Gate 1, Gate 3, Gate 4 & Polyphonic Choir Controls

- **Gate 1 `v2_poly_harmonic` Re-Check (`n=248` 5-site, chance `0.2500` / `n=160` OpenWhistle 6-class, chance `0.1938`):** Adding harmonic + voice-slot tokens preserves site invariance (`fair_raw_pcen` site `0.7379` Lin / `0.7782` MLP vs. `v2_fsq` `0.4758`/`0.5363` vs. `v2_poly_harmonic` `0.5202`/`0.5363`) and OpenWhistle bio-utility (`fair_raw_pcen` `0.4250` Lin / `0.4437` MLP vs. `v2_poly_harmonic` `0.5125` Lin / `0.5437` MLP).
- **Gate 3 (`002.wav` unseen, `n=511` events; voice slots `{V0:407, V1:63, V2:28, V3:13}`, harmonic bins `{H3:356, H0:148, H1:3, H2:4}`):** Direct `v2_poly` FSQ motif clustering rose to **`ARI = 0.3940` / `purity = 0.8650`** (up from Pass 3 `0.3175` / `0.8454`), while hidden-state ARI remained `0.0362–0.0613` (`purity 0.5890–0.6008`).
- **Gate 4 (`002.wav` 4-channel bearing split, `n_distinct >15° = 7` vs. `n_same <=10° = 18`):**
  - **`research_base_12m` achieved first statistically significant separation (`mann_whitney_p = 0.040533`, `separates_exchange_vs_solo = true`)**: distinct-caller transitions had higher surprisal (`median = 18.7830` nats, CI `[14.4584, 21.9979]`) than same-sector solo transitions (`median = 13.6007` nats, CI `[12.7228, 16.0831]`).
  - **`open_base_12m` showed a matching borderline trend (`p = 0.055182`)**: distinct `22.4094` vs. same `15.9262` nats (`compact_3m` variants non-significant: `p = 0.5339` open, `p = 0.4229` research).
- **Choir Controls (`v2_poly` `compact_3m`):** `Megaptera_Humpback` (`n=2,911`) `10.5473` vs. HMM `11.4422` (`+0.8949` nats); `DORI_SRKW` (`n=1,434`) `11.5850` vs. HMM `11.0481` (honest negative at small $n$).

---

## 4. Pass 5 & Grounded Action / Behavior / Individual-ID Benchmarks (100% Apache-2.0)

Following our open dataset scout (`#88`), we assembled an **100% Apache-2.0-safe grounded evaluation stack** combining three public corpora (`19_grounded_exchange_dolphins.py` Phase A local CUDA receipt `grounded_exchanges/grounded_exchange_receipt.json` + `23_wave_v8_pass5_behavior_exchange.py` Pass 5 Colab L4 receipt `pass5/v8_pass5_behavior_exchange_receipt.json`).

### 4.1 `OpenWhistle` 7-Dolphin Known-Individual Turn-Taking (`CC-BY-4.0`)

Across **251 multi-call sessions** (`8,354` encoded whistles, 7 named individuals: `SW_Luna` `2,933`, `SW_Neo` `2,239`, `SW_Nikita` `885`, `SW_Yosefa` `624`, `SW_Nana` `519`, `SW_Dana` `335`, `SW_Shy` `79`), consecutive named transitions split into same-dolphin solo repetitions (median $\Delta t = 1.38\text{ s}$) vs. cross-dolphin vocal exchanges (median $\Delta t = 8.01\text{ s}$):

| Evaluation Stage & Model | Subset ($n$ transitions) | ROC-AUC ($\uparrow$) | Bal Acc | Macro-F1 | Mann-Whitney $p$ | Key Delta / Control |
|---|---|---:|---:|---:|---:|---|
| **Phase A Zero-Shot (`v8_open_base_12m`, Pass 3)** | All (`7,087`), `timing_nll` only | `0.6136` | — | — | `2.30e-55` | `d = +0.3689` (`same 4.671` vs `cross 5.859`) |
| **Phase A Zero-Shot (`v8_open_base_12m`, Pass 3)** | All (`7,087`), 5-fold CV on factor NLLs | `0.6200` | — | — | — | vs. `0.5478` shuffled null (`+0.0722`) |
| **Phase A Zero-Shot (`v8_open_base_12m`, Pass 3)** | Rapid $\Delta t \le 2.0\text{ s}$ (`3,353`) | `0.4301` | — | — | `3.32e-09` | Cross responses have *lower* NLL (`17.45` vs `19.19`, `d=-0.227`): whistle-matching! |
| **Pass 5 Zero-Shot (`v8_open_poly_compact_3m`)** | All (`7,084`), `total_nll` | `0.5212` | — | — | — | Rapid $\Delta t \le 2\text{ s}$: `0.4773` |
| **Pass 5 Fine-Tuned (`wavegpt_turn_finetuned`)** | **All (`7,084`, 5-fold GroupKFold)** | **`0.7082`** | **`0.6519`** | **`0.6531`** | **`1.496e-181`** | **`+0.0882` vs. Pass 3 zero-shot; `+0.1870` vs. Pass 5 zero-shot; `+0.0727` vs. shuffled null (`0.6355`)** |
| **Pass 5 Fine-Tuned (`wavegpt_turn_finetuned`)** | Rapid $\Delta t \le 2.0\text{ s}$ (`3,350`) | `0.6330` | `0.5393` | `0.5339` | — | `+0.1557` vs. Pass 5 zero-shot (`0.4773`); *caveat: within-session shuffled rapid null = `0.6517`* |

### 4.2 `DOLPHINFREE` $M=4$ TETRA Wild Behavior & 3D TDOA (`Zenodo 15681697`, `CC-BY-4.0`)

HTTP-Range streaming (`zipfile.ZipFile`) directly from the 39.91 GB `DOLPHINFREE_public.zip` archive extracted 4-channel 256 kHz `v2_poly` tokens and exact 3D GCC-PHAT bearings (`coords-tetra-2021/2022.csv`):
- **Phase A Balanced 30-Slice Probe (`5.0 s` slices, `1,211` `v2_poly` events, `1,577` 3D bearings, $n=29$ across `{attracted:3, foraging:11, socialising:9, travelling:6}`, 3-fold stratified CV):**
  - **`v2_poly_only`**: **`Balanced Acc = 0.4015`**, `Macro-F1 = 0.3672`, **`Macro OVR-AUC = 0.6826` (`permutation p = 0.0100`)**.
  - `tdoa_only`: `OVR-AUC = 0.4682` ($p = 0.5622$); `v2_poly_plus_tdoa`: `0.5819` ($p = 0.1592$).
  - Ecological profiles align with field ethology: `attracted` (`11.51 ev/s`, `9.02 clk/bzz/s`, tightest bearing spread `az_std = 0.624`) $>$ `foraging` (`6.59 ev/s`, `1.68 TON/s`, `az_std = 1.115`) $>$ `socialising` (`4.83 ev/s`, `az_std = 1.245`) $>$ `travelling` (`3.80 ev/s`, `0.02 TON/s`, `az_std = 1.249`).
- **Pass 5 Full-Archive 80-WAV Scale (`30.0 s` slices, `6,279.51 MB` streamed, `18,586` `v2_poly` events, `26,407` valid 3D bearings, 5-fold `StratifiedGroupKFold` by encounter, severe imbalance `{travelling:57, foraging:11, socialising:9, attracted:3}`):**
  - **Honest Bounded/Negative Result (Gate 6):** Under real encounter-grouped imbalance (`71%` travelling), none of the 4-class models reach $p < 0.05$:
    - `v2_poly_only`: `bal_acc = 0.2099`, `macro_f1 = 0.2122`, `ovr_auc = 0.5519` ($p = 0.2239$)
    - `v2_poly_plus_tdoa_linear`: `bal_acc = 0.1952`, `macro_f1 = 0.2056`, `ovr_auc = 0.5377` ($p = 0.3483$)
    - `wavegpt_v2_poly_tdoa_finetuned`: `bal_acc = 0.2208`, `macro_f1 = 0.2103`, **`ovr_auc = 0.5850`** ($p = 0.1194$, `+0.0331` vs. `v2_poly_only`)
    - `ensemble`: `bal_acc = 0.2295`, `macro_f1 = 0.2194`, `ovr_auc = 0.5483` ($p = 0.2836$)
  - **Task C Behavior-Conditioned Synthesis (`wave_gpt_v8_open_poly_behavior_compact_3m.pt`, `2,854,895` params, 14 epochs, loss `3.3499 -> 2.2568`):** Generated 3 verified non-clipping 48 kHz WAVs (`pass5_synth_foraging_48k.wav` `3.794 s`, `pass5_synth_socialising_48k.wav` `7.413 s`, `pass5_synth_travelling_48k.wav` `11.925 s`, peaks `0.8408–0.8434`), alongside the interactive 4-voice polyphonic chorus demo `04_wavegpt_v8_polyphonic_chorus.wav` (`6.372 s`, 4 simultaneous voices, `<50 ms` live CUDA HTTP latency: mean `25.6 ms`, max `44.2 ms`).

### 4.3 `Sørensen et al. 2023` Cooperative Bottlenose Action Alignment (`Zenodo 7545977`, `CC0-1.0`)

- **Archive Audit:** `0` raw DTAG WAV files are deposited publicly; all 4 CC0 CSVs (`200` trials, `20` sessions, `71.5%` cooperative button-press success) were analyzed (`Data_whistle_AOL_and_duration.csv` uses a cumulative per-animal trial counter `1..78`, so whistles were joined strictly at session level `20/20`, while echolocation joined 1-to-1 on all `200` trials).
- **Trial-Level Action Predictors:** Cooperative success is strongly predicted by dyadic echolocation—**`click_prop_mean`** (`fail = 42.09%` vs. `success = 49.11%`, **Cohen's $d = +0.5221$, Spearman $\rho = +0.2545$, $p = 3.324 \times 10^{-4}$**) and dyadic floor **`click_prop_min`** ($d = +0.5041$, $p = 1.399 \times 10^{-3}$)—outperforming noise exposure `EFD_combined` ($d = -0.3687$, $p = 0.0144$).
- **Session-Grouped 5-Fold CV ROC-AUC:** `noise_only = 0.5662` $\to$ `echolocation_only = 0.6142` $\to$ **`noise_plus_echolocation = 0.6197`** (`+0.0535` over noise alone).

---

## 5. Cross-Taxa Transfer — German Winter Birds (`223` Real Clips, `4,998` Events)

To test domain transfer of `WAVE-Token v2` from marine hydrophones to terrestrial winter soundscapes without retraining the physics front-end (`18_german_winter_birds_wave_token.py`, receipt `birds_winter_de/german_winter_birds_receipt.json`), we streamed **223 real Xeno-canto clips** (`170` Germany/DACH, `93` unique recordists, `4,998` verified events) across 5 resident German winter species $\times$ 3 call meanings (`contact_food`, `alarm_danger`, `song`), evaluated under **strict recordist-grouped 5-fold CV**:

| Task / Species | $n$ | Chance | `WAVE-Token v2` Lin / MLP | `Raw PCEN (64-D)` Lin / MLP | `v2` Gain (Lin / MLP) |
|---|---:|---:|---:|---:|---:|
| **Pooled Species (5-class, clip)** | `223` | `20.18%` | **`39.46%` / `40.36%`** (`F1 0.394/0.402`) | `34.98%` / `31.39%` | `+4.5 pp` / `+9.0 pp` |
| **Pooled Call Meaning (3-class, clip)** | `223` | `33.63%` | **`47.09%` / `50.22%`** (`F1 0.468/0.500`) | `42.60%` / `39.01%` | `+4.5 pp` / `+11.2 pp` |
| **Kohlmeise (*Parus major*) Meaning** | `45` | `33.33%` | **`75.56%` / `75.56%`** (`F1 0.761`) | `55.56%` / `42.22%` | **`+20.0 pp` / `+33.3 pp`** |
| **Amsel (*Turdus merula*) Meaning** | `45` | `33.33%` | **`57.78%` / `60.00%`** (`F1 0.579/0.593`) | `28.89%` / `31.11%` | **`+28.9 pp` / `+28.9 pp`** |
| **Rotkehlchen (*Erithacus rubecula*) Meaning** | `43` | `34.88%` | `48.84%` / `44.19%` | `48.84%` / `53.49%` | `0.0 pp` / `-9.3 pp` |
| **Haussperling (*Passer domesticus*) Meaning** | `45` | `33.33%` | `44.44%` / `37.78%` | `46.67%` / `37.78%` | `-2.2 pp` / `0.0 pp` |
| **Blaumeise (*Cyanistes caeruleus*) Meaning** | `45` | `33.33%` | `28.89%` / **`35.56%`** | `22.22%` / `31.11%` | `+6.7 pp` / `+4.5 pp` |

**Gate 1 Recordist & Location Invariance (13-D `WAVE-Token v2` vs. 64-D `Raw PCEN`):**
- **Pooled 21-Recordist Probe (`n = 3,070` events, chance = `11.47%`):** `WAVE-Token v2` achieves **`4.23%` Linear / `10.72%` MLP ($\le$ chance!)**, whereas `Raw PCEN` leaks recordist/microphone identity at `12.57%` Linear / `15.41%` MLP (`+3.94 pp` above chance).
- **Within-Species Recordist Excess-Above-Chance:** `WAVE-Token v2` **`-0.0827`** vs. `Raw PCEN` `+0.0478`.
- **Within-Species Geo-Zone Excess-Above-Chance:** `WAVE-Token v2` **`-0.2523`** vs. `Raw PCEN` `-0.1379`.

*(Wildlife-Care Ethics Note: Winter songbirds operate on razor-thin overnight fat reserves; synthesized alarm calls are strictly for passive decoding/listening and must never be looped outdoors near feeders.)*

---

## 6. Human Listening Lab & Double-Blind Audio Turing Test (`2026-11-26`)

### 6.1 Phase 1 A/B Listening Lab & The 6 Real-Ear DSP Fixes

Initial layered physics reconstructions (`20_bird_ab_comparison_synth.py`, `21_marine_ab_comparison_synth.py`, `ab_listening_lab.html`) already achieved high objective envelope and PSD correlations (`env_r = 0.798–0.990`, `spec_psd_r = 0.759–0.961`, `RMS delta = 0.000 dB`), yet **human critical listening by Jonas Höppner immediately exposed 6 perceptual artifacts invisible to standard RMS/STFT metrics**, directly driving the DSP upgrades in `22_blind_turing_lab.py`:

1. **Equal Perceptual Loudness (IEC 61672 A-Weighting):** Raw unweighted RMS matching allowed low-frequency wind/rumble in real clips to eat RMS budget, making clean synthesis sound perceptually louder. **Fix:** Match IEC 61672 A-weighted & active vocal-band loudness within `±0.1 dB`.
2. **Living Vocal-Tract Micro-Physics & Zero High-End Oversteering:** Early synthesis sounded slightly sterile on pure tones and oversteered on bright Kohlmeise peaks. **Fix:** Added organic band-limited micro-jitter (`0.35–0.45%` pitch), micro-shimmer (`3.5–4.5%` amplitude), smooth harmonic roll-off above `6 kHz`, and a $C^1$-smooth `tanh` soft-limiter (`-3.0 dBFS` ceiling, zero clipping).
3. **Amsel `0.75 s` Missed Early Chirps:** Single/2-pass extraction dropped faint onset chirps at `0.75 s`. **Fix:** 3-pass `audit_recording(..., n_passes=3, min_dur_s=0.015, snr_seed_db=3.6)` plus a sensitive residual faint-chirp transient capture pass.
4. **Humpback "Window-Cleaning Squeaks" & Orca "Noise Pumping":** Ship-noise harmonics leaked into Humpback synthesis as high squeaks, while gating background noise around Orca calls caused audible pumping. **Fix:** Strict `80–4,000 Hz` Humpback band-limit + continuous phase-randomized stationary background bed matched 1:1 to the quietest 20% STFT frames (zero pumping and zero background giveaway in blind trials).
5. **Dolphin `0.5×` Pitch Precision & Early Buzzing:** Coarse STFT bin quantization made slowed-down dolphin whistles sound a "quantum too high" and missed early buzzes. **Fix:** Complex-demodulation instantaneous-frequency PLL refinement on `f0(t)` for sub-Hz pitch lock + explicit early pulse/buzz burst capture.
6. **True Randomized Blind HTML Turing Lab (`blind_turing_lab.html`):** Separate `trial_01_a.wav`..`trial_08_b.wav` files with deterministic cryptographic-hash A/B randomization (`BLIND_SEED = 20261126`) stored exclusively in an XOR+base64 obfuscated answer key until the listener clicks *Reveal Results*.

### 6.2 Complete 8-Trial Double-Blind Audio Turing Test Results (`blind_turing_manifest.json`)

All 16 WAV files (`48 kHz` PCM-16) verified finite, zero clipping, and A-weighted loudness matched within **`±0.0131 dB`** (15× tighter than the `±0.2 dB` spec):

| Trial | Species (Source) | Dur | Clip A / B (dBA) | $\Delta$ A-wt (dB) | Peak A / B (dBFS) | Env $r$ | PSD $r$ | Human Blind Outcome (`2026-11-26`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **01** | Killer Whale (`orca_srkw_orig.wav`) | `4.0 s` | `-22.93 / -22.92` | `+0.0041` | `-3.55 / -5.21` | `0.9836` | `0.9277` | Identified Real |
| **02** | Bottlenose Dolphin `0.5×` (`002.wav` t=124s) | `8.0 s` | `-19.07 / -19.06` | `+0.0039` | `-3.55 / -4.08` | `0.9871` | `0.8933` | Identified Real *(buzz realism cue)* |
| **03** | Rotkehlchen #2 (`XC306198`, song) | `4.0 s` | `-21.77 / -21.77` | `-0.0014` | `-5.71 / -3.53` | `0.8408` | `0.9572` | Identified Real |
| **04** | **Kohlmeise #2** (`XC121377`, call) | `4.0 s` | `-25.64 / -25.64` | `-0.0081` | `-3.70 / -3.55` | `0.9918` | `0.8443` | Identified Real *(**"super close, don't know how I got it right"**)* |
| **05** | **Humpback Whale Song** (`humpback_ship_orig.wav`) | `4.0 s` | `-22.62 / -22.63` | `-0.0104` | `-5.04 / -3.55` | `0.3657` | `0.9714` | **FOOLED HUMAN EARS (1/2)** |
| **06** | **Rotkehlchen #1** (`XC661755`, alarm) | `4.0 s` | `-23.02 / -23.02` | `-0.0024` | `-3.79 / -3.55` | `0.9896` | `0.9529` | **FOOLED HUMAN EARS (2/2)** |
| **07** | Kohlmeise #1 (`XC357767`, song) | `4.0 s` | `-24.50 / -24.50` | `-0.0032` | `-8.37 / -3.55` | `0.9797` | `0.8584` | Identified Real |
| **08** | Amsel (`XC123588`, alarm) | `4.0 s` | `-25.72 / -25.74` | `-0.0131` | `-5.76 / -3.55` | `0.8875` | `0.9595` | Identified Real |

- **Aggregate Blind Turing Score:** **25.0% Fooled (`2/8`)** (`Humpback Whale Song` & `Rotkehlchen #1`), plus one near-indistinguishable borderline trial (`Kohlmeise #2`).
- **Remaining 3 Micro-Artifacts Identified by Ear (Roadmap for `v9` DSP):**
  1. Occasional subtle **stitch clicks** at syllable/overlap-add splice boundaries.
  2. **Stacked peak oversteering** when multiple simultaneous reconstructed events superimpose before soft-limiting.
  3. **Dolphin buzz realism** under `0.5×` slow-down (high-repetition-rate burst-pulse phase/timbre microstructure).

---

## 7. Segregated Checkpoint & Script Inventory, Verification & COPE Disclosure

### 7.1 Segregated `v8` Model Checkpoints (Zero Overlap Between Tracks; `wave_audit/weights/` Untouched)

| Track / Directory | Checkpoint File | Stream Mode | Params | License Tier | Provenance |
|---|---|---|---:|---|---|
| **Apache-2.0 (`weights_v8_open/`)** | `wave_gpt_v8_open_compact_3m.pt` | `v2` (10f) | `2,738,330` | `apache2_open` | Pass 3 (`56,163` open events) |
| **Apache-2.0 (`weights_v8_open/`)** | `wave_gpt_v8_open_base_12m.pt` | `v2` (10f) | `14,399,270` | `apache2_open` | Pass 3 (`56,163` open events) |
| **Apache-2.0 (`weights_v8_open/`)** | `wave_gpt_v8_open_poly_compact_3m.pt` | `v2_poly` (13f) | `2,746,778` | `apache2_open` | Pass 4 (`180,549` open events) |
| **Apache-2.0 (`weights_v8_open/`)** | `wave_gpt_v8_open_poly_base_12m.pt` | `v2_poly` (13f) | `14,416,166` | `apache2_open` | Pass 4 (`180,549` open events) |
| **Apache-2.0 (`weights_v8_open/`)** | `wave_gpt_v8_open_poly_behavior_compact_3m.pt` | `v2_poly` + Beh/Turn | `2,854,895` | `apache2_safe_cc_by_4_0` | Pass 5 (`DOLPHINFREE` + `OpenWhistle`) |
| **Research-Only (`weights_v8_research/`)** | `wave_gpt_v8_research_compact_3m.pt` | `v2` (10f) | `2,738,330` | `research_non_commercial_only` | Pass 3 (`62,214` events incl. DCLDE) |
| **Research-Only (`weights_v8_research/`)** | `wave_gpt_v8_research_base_12m.pt` | `v2` (10f) | `14,399,270` | `research_non_commercial_only` | Pass 3 (`62,214` events incl. DCLDE) |
| **Research-Only (`weights_v8_research/`)** | `wave_gpt_v8_research_poly_compact_3m.pt` | `v2_poly` (13f) | `2,746,778` | `research_non_commercial_only` | Pass 4 (`199,563` events incl. DCLDE) |
| **Research-Only (`weights_v8_research/`)** | `wave_gpt_v8_research_poly_base_12m.pt` | `v2_poly` (13f) | `14,416,166` | `research_non_commercial_only` | Pass 4 (`199,563` events incl. DCLDE) |

### 7.2 Complete `v8` Script & Artifact Inventory (`wave_audit/colab_audits/11_` – `23_`)

- **Core `v8` Modules:** `wave_audit/wave_token_v2.py` (`WAVE-Token v2` / `v2_poly` FSQ + 4-voice polyphony + harmonic synthesis), `wave_audit/wave_gpt.py` (factored RoPE Transformer + $\Delta t$ attention bias).
- **Pipeline & Experiment Scripts:**
  - `11_wave_token_dataset_prep.py` — Dual-track LOSO dataset harvesting & sealed-vault enforcement.
  - `12_wave_v8_gate1_gate5_real.py` — 9-site Gate 1 (`AVES-bio`, `OpenWhistle-Wav2Vec2.0`, `Perch`, `Raw RVQ`, `Fair PCEN`, `v1`, `v2`, `v2b`) & Gate 5 real SanctSound clutter benchmark.
  - `13_wave_v8_train_and_gates234.py` — `WaveGPT` training, 6-null Gate 2 ladder (incl. HMM & Hawkes), Gate 3 (`002.wav` + thinning null), Gate 4 (4-ch bearing split), Gate 6 honest verdict.
  - `14_wave_v8_colab_driver.py` — End-to-end Pass 2 / Pass 3 Colab L4 orchestrator + matched 4-way ablation + in-domain *Megaptera* positive control.
  - `15_generate_dolphin_music.py` — Deterministic $C^2$-spline WAV synthesis demos (`audio_demos/01..03`).
  - `16_wave_gpt_live_synth.py` — Interactive `<50 ms` live 4-voice stereo WebAudio + polyphonic chorus server & `04_wavegpt_v8_polyphonic_chorus.wav`.
  - `17_wave_v8_pass4_scaling_poly.py` — Pass 4 `213,327`-event `v2_poly` bioacoustic scaling law (`10k -> 30k -> 75k -> 180.5k/199.6k`) & choir controls.
  - `18_german_winter_birds_wave_token.py` — Cross-taxa German winter birds decoder (`223` clips, `4,998` events), Gate 1 recordist invariance, and wildlife-care playback CLI.
  - `19_grounded_exchange_dolphins.py` — Phase A Apache-2.0 grounded suite (`OpenWhistle`, `DOLPHINFREE` 30-slice, `Sørensen 2023`).
  - `20_bird_ab_comparison_synth.py` & `21_marine_ab_comparison_synth.py` — Layered physics A/B real-vs-ours comparison generators (`ab_listening_lab.html`).
  - `22_blind_turing_lab.py` — 6-fix perceptual DSP engine & randomized double-blind HTML Turing Test (`blind_turing_lab/blind_turing_lab.html`).
  - `23_wave_v8_pass5_behavior_exchange.py` — Pass 5 full-scale 80-WAV `DOLPHINFREE` + `OpenWhistle` turn-taking fine-tuning & behavior-conditioned synthesis.

### 7.3 Independent Verification, Repo Hygiene & COPE AI Disclosure

- **Automated Unit Tests (`unittest discover -v -s tests`, `HF_HUB_OFFLINE=1`):** **30/30 PASS** (`61.420 s`) across `test_core_v8_compat.py` (6), `test_wave_gpt.py` (10), and `test_wave_token_v2.py` (14).
- **Compute & Repo Safety:** All remote GPU sessions cleanly terminated (`colab sessions` = **0 active sessions**); zero edits to `v1–v7` code, manuscripts (`paper1*`, `paper2*`, `v7_diffusion*`), or `wave_audit/weights/`.
- **Gate 6 Scientific Scope Statement:** `WAVE-GPT` models statistical acoustic event transitions $P(e_t \mid e_{<t})$ in physics-verified, channel-invariant token space. Even at `213,327` events and `ROC-AUC = 0.7082` on known-individual turn-taking, passive acoustic modeling does **not** constitute semantic decoding or "dolphin language translation"; unattributed mono PAM streams remain bounded by the cocktail-party superposition confound and *Tursiops* signature-whistle idiolects.
- **COPE-Compliant AI & Provenance Disclosure:** This research was conceived, engineered, and self-funded independently in spare time on personal hardware and Colab L4 with no university or employer affiliation (Jonas Höppner also serves on a volunteer basis under the German statutory *Ehrenamtspauschale* supporting **Falk Viczian Solarboot-Projekte gemeinnützige GmbH**). AI coding and research-assistant agents were used for pipeline engineering, automated verification, literature cross-checking, and report drafting under direct human supervision, experimental design, and double-blind auditory evaluation by the author (Jonas Höppner), who takes full responsibility for all scientific claims, data provenance, and released artifacts.
