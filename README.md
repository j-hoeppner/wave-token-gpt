# WAVE-Token v2 & WAVE-GPT: Channel-Invariant Bioacoustic Event Tokenization & Sequence Modeling

**Physics-verified, channel-invariant event tokenization (`v2` / `v2_poly`), polyphonic bioacoustic scaling laws, grounded multi-dolphin turn-taking, zero-retraining cross-taxa bird decoding, and real-time waveform synthesis.**

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24582866.svg)](https://doi.org/10.5281/zenodo.24582866)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open Weights: Hugging Face](https://img.shields.io/badge/HF_Open-j--h%2Fwave--token--gpt--open-yellow.svg)](https://huggingface.co/j-h/wave-token-gpt-open)
[![Research Weights: Hugging Face](https://img.shields.io/badge/HF_Research-j--h%2Fwave--token--gpt--research-orange.svg)](https://huggingface.co/j-h/wave-token-gpt-research)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--4311--7708-a6ce39.svg)](https://orcid.org/0009-0004-4311-7708)

> **Companion Website + Live Synthetic Audio Demos:** [j-hoeppner.github.io/wave-token-gpt](https://j-hoeppner.github.io/wave-token-gpt/)  
> **Paper 3 Preprint (Zenodo DOI):** [`10.5281/zenodo.24582866`](https://doi.org/10.5281/zenodo.24582866) · [`paper/paper3_wave_token_sequence.pdf`](paper/paper3_wave_token_sequence.pdf) ([Full Lab Report](paper/v8_wave_token_lab_report.md))  
> **TDCommons Defensive Disclosures:** [Disclosure A (Physics-Verified Event Tokenization)](tdcommons/DEFENSIVE_DISCLOSURE_A_WAVE_AUDIT_TOKEN.pdf) · [Disclosure B (Real-Time Polyphonic Synthesis)](tdcommons/DEFENSIVE_DISCLOSURE_B_REALTIME_SYNTH.pdf)  
> **Physics Front-End Companion (Paper 2):** [`j-hoeppner/wave-audit`](https://github.com/j-hoeppner/wave-audit) · [`10.5281/zenodo.24582677`](https://doi.org/10.5281/zenodo.24582677)

---

## Plain-Language Overview

Why do raw-audio bioacoustic foundation models struggle when moved to a new ocean or hydrophone?

Across nine bottlenose dolphin (*Tursiops truncatus*) deployments, we measured that standard raw-audio encoders leak the **recording site / hydrophone identity** at near-ceiling accuracy (`AVES-bio`: **98.73%**, `OpenWhistle-Wav2Vec2.0`: **95.24%**, `Perch`: **86.98%**, trained `Raw RVQ`: **86.03%** vs. `19.68%` chance). Because they memorize the background channel, a raw-audio Transformer actually **loses** to a simple Hidden Markov Model (`-0.1712` nats) when tested on an unseen Mediterranean site.

**WAVE-Token v2 / v2_poly + WAVE-GPT** solves this by putting **deterministic waveform-subtraction physics** (`WAVE-AUDIT`) *before* tokenization:

1. **Strip the Ocean, Keep the Animal (`wave_audit/wave_token_v2.py`):** Competes three explicit physical wave models (`tonal`, `periodic_pulse`, `impulse`, plus `CLK`/`BZZ` click-train/buzz tracking), subtracts background clutter, and compresses every verified call (`100–1,000×`) into a discrete, human-auditable event tuple with orthonormal Legendre contour modes (FSQ), harmonic richness (`H0..H3`), and 4-voice polyphonic chorus slots (`V0..V3`).
2. **Causal Factored RoPE Transformer (`wave_audit/wave_gpt.py`):** Predicts multi-factor bioacoustic event streams with continuous $\log(\Delta t)$ inter-call gap attention bias and deterministic $C^2$-spline audio decoding (`decode_v2_to_wave`).
3. **Strict Track Segregation:**
   - **Track A (`j-h/wave-token-gpt-open`, Apache-2.0):** `100%` U.S. Gov Public Domain (`NOAA SanctSound`) + `CC-BY-4.0` (`DiNardo2023`, `OpenWhistle`, `DORI-SRKW`, `DOLPHINFREE`) — **zero non-commercial or sealed-vault audio**.
   - **Track B (`j-h/wave-token-gpt-research`, Non-Commercial Research Only):** Adds `NOAA_DCLDE_2011` (`19,014` events) strictly segregated from Apache-2.0 weights.

---

## Verified Highlights (Gates 1–6, Pass 4 Scaling, Pass 5 & Cross-Taxa)

All numbers below are backed by compact JSON receipts in [`results/`](results/).

| Experiment / Falsification Gate | Key Result | Honest Scope / Caveat |
|---|---|---|
| **Gate 1: 9-Site Hydrophone Leakage vs. Bio-Utility** | `WAVE-Token v2` cuts 9-site leakage from `98.73%` (`AVES-bio`) / `86.03%` (`Raw RVQ`) to **`51.43%`** (`v2b`: **`26.03%`**) while reaching **`53.75%` Lin / `55.00%` MLP** on 6-class `OpenWhistle` utility. | Residual site signal reflects genuine population acoustic dialect & SNR differences. |
| **Gate 2: Matched 4-Way LOSO (`Garraf_2024`, $n=4,235$)** | `Raw RVQ` **loses** to HMM (**`-0.1712` nats**); `WAVE-Token v2` **reverses** it to a **`+0.4866`-nat win** (`+0.5264` cross-motif), beating all 6 nulls. | Evaluates statistical sequence predictability, not semantic meaning. |
| **Pass 4: Polyphonic Scaling Law (`213,327` Events)** | Monotonic scaling on unseen Mediterranean `Garraf_2024`: **`+0.9551`** (`10k`) $\to$ **`+1.8297` nats** (`v8_open` `base_12m`, `180.5k`, Apache-2.0) and **`+2.1349` nats** (`v8_research` `compact_3m`, `199.6k`). Chinchilla crossover at `180.5k`. | `within_minute_shuffle` in Pass 4 kept Pass 3's 10-factor shuffler; `v2_poly`-aware shuffle queued for camera-ready. |
| **Gate 3 & Gate 4 (`002.wav` Unseen Coastal Array)** | Gate 3 motif clustering: **`ARI = 0.3940` / `purity = 0.8650`**. Gate 4 4-ch bearing split: `v8_research_poly_base_12m` reaches **`p = 0.0405`** (`18.78` vs. `13.60` nats; `v8_open` `p = 0.0552`). | Modest bearing-split sample (`n_distinct = 7` vs. `n_same = 18`); needs larger array replication. |
| **Gate 5: `+3 dB` Real Reef & Boat Clutter Stability** | **`95.97%`** (`v2`) / **`94.84%`** (`v2_poly`) nearest-FSQ match, **`95.31%`** `harm_bin` exact match, median L1 drift **`0.0`**. | — |
| **Pass 5: Grounded 7-Dolphin Turn-Taking (`OpenWhistle`)** | `251` sessions, `7,084` named transitions (5-fold session-grouped CV): **`ROC-AUC = 0.7082`** ($p = 1.496 \times 10^{-181}$, `+0.0882` over zero-shot). | Rapid subset ($\Delta t \le 2.0\text{ s}$) `ROC-AUC = 0.6330` vs. within-session shuffled rapid null `0.6517`. |
| **Gate 6 (Honest Bounded Result): `DOLPHINFREE` 4-Class** | Balanced 30-slice probe: `OVR-AUC = 0.6826` ($p = 0.010$). Full 80-WAV archive (`71%` travelling imbalance): **`OVR-AUC = 0.5850` ($p = 0.1194$, non-significant)**. | Reported verbatim under Gate 6 scientific honesty: syntax $\neq$ semantics. |
| **Zero-Retraining German Winter Birds (`223` clips)** | Recordist-grouped 5-fold CV: **`75.56%`** Great Tit (*Parus major*) call meaning, **`60.00%`** Blackbird (*Turdus merula*), 21-recordist leakage **`4.23%` Lin / `10.72%` MLP $\le$ `11.47%` chance**. | Never play synthesized avian alarm calls outdoors to wild birds. |
| **Double-Blind Human Audio Turing Test (`n = 8` pairs)** | Loudness-matched to `±0.0131 dB` A-weighted: **`25.0%` (`2/8`)** human-ear fool rate on physics-synthesized resynthesis. | Small `n = 8` exploratory human evaluation. |

---

## Quickstart: Live Synthesis & Offline Tests

### 1. Install Dependencies & Run Offline Unit Tests

```bash
pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m unittest discover -v -s tests
```

### 2. Generate & Synthesize Polyphonic Dolphin Events (Apache-2.0 `v8_open`)

```python
import torch
import soundfile as sf
from huggingface_hub import hf_hub_download
from wave_audit.wave_gpt import load_wave_gpt_checkpoint, DEFAULT_V2_POLY_VOCAB
from wave_audit.wave_token_v2 import decode_v2_to_wave

# Download the flagship Apache-2.0 v2_poly checkpoint (14.42M params)
ckpt_path = hf_hub_download(
    repo_id="j-h/wave-token-gpt-open",
    filename="wave_gpt_v8_open_poly_base_12m.pt",
)
model, meta = load_wave_gpt_checkpoint(ckpt_path, map_location="cpu")

# Seed with an initial dolphin whistle event token and sample 8 continuations
seed_events = ["<TON|DT2|DUR2|F3|SP2|R_NA|S2-3-4-3|H2|V0|OM0>"]
prefix_ids, prefix_dt_s = DEFAULT_V2_POLY_VOCAB.encode_sequence(seed_events, prepend_bos=True)

with torch.no_grad():
    gen_ids, gen_dt_s = model.generate(
        prefix_ids=torch.from_numpy(prefix_ids).unsqueeze(0),
        prefix_dt_s=torch.from_numpy(prefix_dt_s).unsqueeze(0),
        max_new_events=8,
        temperature=0.85,
    )

# Deterministically decode the first generated token to a 96 kHz waveform
tok = DEFAULT_V2_POLY_VOCAB.decode_ids(gen_ids[0, len(prefix_ids)].tolist())
wav, info = decode_v2_to_wave(tok, fs=96000.0, amplitude=0.85)
sf.write("wavegpt_sample_event.wav", wav, 96000)
print("Synthesized:", tok, "| duration (s):", round(len(wav) / 96000.0, 3))
```

### 3. Real-Time Interactive Live Synthesizer (`16_wave_gpt_live_synth.py`)

```bash
python wave_audit/colab_audits/16_wave_gpt_live_synth.py --help
```

---

## Repository Map

- `wave_audit/` — Core physics verifier (`core.py`), event tokenizer & deterministic synthesizer (`wave_token_v2.py`), and causal factored Transformer (`wave_gpt.py`)
- `wave_audit/colab_audits/` — Reproducibility scripts `11_` through `23_` (dataset prep, Gates 1–6, Pass 4 scaling, live synth, German winter birds, grounded exchanges, blind Turing lab, Pass 5 behavior/turn-taking)
- `tests/` — Offline unit test suite (`test_core_v8_compat.py`, `test_wave_token_v2.py`, `test_wave_gpt.py`)
- `paper/` — Paper 3 PDF (`paper3_wave_token_sequence.pdf`), Markdown source, and full lab report (`v8_wave_token_lab_report.md`)
- `tdcommons/` — Defensive Disclosure A & B PDFs (prior-art open-science disclosures)
- `results/` — Compact JSON receipts for Gates 1–6, Pass 4, Pass 5, birds, and blind Turing
- `docs/` — Standalone GitHub Pages website (`docs/index.html`), synthetic audio demos (`docs/audio/`), and Hugging Face model cards
- `SHA256SUMS_v8.txt` — Cryptographic digests for all 9 Hugging Face checkpoints (no `.pt` binaries in Git)

---

## Authorship, Affiliation & COPE Disclosure

- **Sole Author:** **Jonas Höppner** (Independent Researcher, Germany; ORCID [`0009-0004-4311-7708`](https://orcid.org/0009-0004-4311-7708)).
- **Field Data Acknowledgment:** **Falk Viczian** (Skipper & Expedition Lead, *SolarWave 46*, *Falk Viczian Solarboot-Projekte gemeinnützige GmbH*, ORCID [`0000-0002-2092-7634`](https://orcid.org/0000-0002-2092-7634)).
- **Independence & Transparency:** Conceived, engineered, and self-funded independently in spare time on personal hardware and Colab L4 with no university or commercial employer affiliation. Jonas Höppner also serves on a volunteer basis (*ehrenamtlich*, German statutory *Ehrenamtspauschale*) supporting *Falk Viczian Solarboot-Projekte gemeinnützige GmbH*.

## Citation

```bibtex
@misc{hoeppner2026wavetokengpt,
  author       = {H{\"o}ppner, Jonas and Viczian, Falk},
  title        = {Channel-Invariant Physics-Verified Event Tokenization, Polyphonic Bioacoustic Scaling Laws, and Grounded Sequence Audits Across Marine and Avian Taxa},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24582866},
  howpublished = {\url{https://github.com/j-hoeppner/wave-token-gpt}},
  note         = {ORCID: 0009-0004-4311-7708; Apache-2.0 code \& open weights}
}
```
