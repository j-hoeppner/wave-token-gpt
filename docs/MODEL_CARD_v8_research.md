---
license: other
license_name: research-non-commercial-only
library_name: pytorch
pipeline_tag: audio-to-audio
tags:
  - bioacoustics
  - marine-acoustics
  - dolphins
  - whales
  - physics-informed
  - event-tokenization
  - transformer
  - pytorch
  - non-commercial
  - research-only
datasets:
  - NOAA-SanctSound
  - DiNardo2023
  - OpenWhistle
  - DORI-SRKW
  - NOAA-DCLDE-2011
---

# WAVE-Token / WAVE-GPT Research-Only Weights (`v8_research`, Non-Commercial)

> [!CAUTION]
> **STRICTLY RESEARCH-ONLY / NON-COMMERCIAL LICENSE NOTICE**
>
> The checkpoints in **`j-h/wave-token-gpt-research`** include **`NOAA_DCLDE_2011` (`19,014` events from 18 `192 kHz` recordings in Pass 4; `6,019` + `35` DCLDE 2011/2015 events in Pass 3)** in their pretraining corpus. Because NOAA/Scripps DCLDE workshop corpora carry **non-commercial research and educational restrictions**, these weights are **NOT licensed under Apache-2.0** and **MUST NOT be used for commercial products, paid APIs, or commercial derivative training**.
>
> **For commercial-safe Apache-2.0 weights** trained exclusively on U.S. Government Public Domain (`NOAA SanctSound`) and `CC-BY-4.0` datasets (`180,549` open events), use **[`j-h/wave-token-gpt-open`](https://huggingface.co/j-h/wave-token-gpt-open)** instead.

---

## 1. Included Research-Only Checkpoints

Exact SHA-256 digests for all 4 checkpoints are provided in `SHA256SUMS_v8.txt`.

| Checkpoint File | Size | Stream Mode | Parameters | Training Provenance | License Tier |
|---|---:|---|---:|---|---|
| **`wave_gpt_v8_research_poly_compact_3m.pt`** | `11.01 MB` | `v2_poly` (13 factors) | `2,746,778` | Pass 4 (`199,563` events incl. `19,014` `NOAA_DCLDE_2011`) | `research_non_commercial_only` |
| **`wave_gpt_v8_research_poly_base_12m.pt`** | `57.69 MB` | `v2_poly` (13 factors) | `14,416,166` | Pass 4 (`199,563` events incl. `19,014` `NOAA_DCLDE_2011`) | `research_non_commercial_only` |
| `wave_gpt_v8_research_compact_3m.pt` | `10.97 MB` | `v2` (10 factors) | `2,738,330` | Pass 3 (`62,214` events incl. `6,054` `NOAA_DCLDE_2011/15`) | `research_non_commercial_only` |
| `wave_gpt_v8_research_base_12m.pt` | `57.62 MB` | `v2` (10 factors) | `14,399,270` | Pass 3 (`62,214` events incl. `6,054` `NOAA_DCLDE_2011/15`) | `research_non_commercial_only` |

**Zero-Leakage Sealing Preserved:** Just like `v8_open`, Mediterranean *Tursiops* holdouts **`Garraf_2024` (`4,269` events)** and **Ambracian Gulf `001.wav` / `002.wav` (`1,571` / `5,013` events)** were **100% sealed from all pretraining**. (`WHOI_Watkins` and `Orcasound_S3_NC` yielded `0` streamable events and contributed `0` events.)

---

## 2. Exact Quantitative Delta vs. `v8_open` (Apache-2.0 Track)

Adding `19,014` broadband `192 kHz` `NOAA_DCLDE_2011` events (`+10.5%` corpus size over `180,549` open events) yields measurable gains on unseen Mediterranean *Tursiops* (`Garraf_2024`, $n = 4,235$) and on the 4-channel Ambracian Gulf bearing-split exchange audit (`002.wav`, Gate 4):

### 2.1 Pass 4 LOSO Scaling & Head-to-Head (`Garraf_2024`, $n = 4,235$ Transitions)

| Model | Track | Train Events | `v2_poly` NLL ($\downarrow$) | `core_10f` NLL ($\downarrow$) | `HMM` NLL | $\Delta$ vs. HMM Overall (95% CI) | $\Delta$ vs. HMM Self-Bout | $\Delta$ vs. HMM Cross-Motif |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v8_open_poly_compact_3m` | Apache-2.0 | `180,549` | `11.9990` | `10.7476` | `13.7755` | `+1.7766` `[+1.6828, +1.8817]` | `+0.9683` | **`+2.9390`** |
| `v8_open_poly_base_12m` | Apache-2.0 | `180,549` | `11.9458` | `10.6651` | `13.7755` | `+1.8297` `[+1.7423, +1.9211]` | `+1.0749` | `+2.9154` |
| **`v8_research_poly_compact_3m`** | **Research-Only** | **`199,563`** | **`11.8433`** | **`10.6003`** | `13.9782` | **`+2.1349`** `[+2.0494, +2.2270]` | `+1.6615` | `+2.8157` |
| **`v8_research_poly_base_12m`** | **Research-Only** | **`199,563`** | `11.8803` | `10.6402` | `13.9782` | `+2.0979` `[+2.0147, +2.1856]` | **`+1.7028`** | `+2.6661` |

- **Headline LOSO Gain (`Garraf_2024`):** `v8_research_poly_compact_3m` achieves **`+2.1349` nats vs. HMM** (`+0.3052` nats stronger margin over HMM than the best Apache-2.0 checkpoint `v8_open_poly_base_12m` at `+1.8297`, and `-0.1025` nats lower raw `v2_poly` NLL).
- **Monotonic `v8_research` Scaling Curve (`compact_3m`):** `+0.7980` (`10k`) $\to$ `+1.1462` (`30k`) $\to$ `+1.1440` (`75k`) $\to$ **`+2.1349`** (`199.6k`).

### 2.2 Gate 4 (`002.wav` 4-Channel Bearing Split: Distinct-Caller $>15^\circ$ vs. Same-Sector $\le 10^\circ$)
- **`v8_research_poly_base_12m` achieved the first statistically significant separation (`mann_whitney_p = 0.040533`, `separates_exchange_vs_solo = true`):**
  - Distinct-caller transitions ($n = 7$): median surprisal **`18.7830` nats** (95% CI `[14.4584, 21.9979]`)
  - Same-sector solo transitions ($n = 18$): median surprisal **`13.6007` nats** (95% CI `[12.7228, 16.0831]`)
- **Comparison vs. `v8_open_poly_base_12m`:** Borderline trend in the exact same direction (`mann_whitney_p = 0.055182`, distinct `22.4094` vs. same `15.9262` nats). Both `compact_3m` variants were non-significant (`p = 0.4229` research, `p = 0.5339` open).

### 2.3 Pass 3 Monophonic (`v2`, 10-Factor) Comparison
- `v8_research_compact_3m`: `10.7425` vs. HMM `11.3136` (`+0.5710` nats; cross-motif `+1.0221` vs. HMM, `+0.4163` vs. shuffle; honest caveat: `002.wav` Min-5 surprisal shift `+0.0620` did not beat real-audio Min-2+Min-5 boat injection `+0.2736`, Gate 4 `p = 0.9764`).
- `v8_research_base_12m`: `10.6947` vs. HMM `11.3136` (`+0.6189` nats vs. `v8_open_base_12m` `+0.5396`).

---

## 3. Research-Only Python Quickstart

```python
import torch
from huggingface_hub import hf_hub_download
from wave_audit.wave_gpt import load_wave_gpt_checkpoint, DEFAULT_V2_POLY_VOCAB
from wave_audit.wave_token_v2 import decode_v2_to_wave

# Non-commercial academic/research use ONLY
ckpt_path = hf_hub_download(
    repo_id="j-h/wave-token-gpt-research",
    filename="wave_gpt_v8_research_poly_compact_3m.pt",
)
model, meta = load_wave_gpt_checkpoint(ckpt_path, map_location="cpu")

seed_events = ["<TON|DT2|DUR2|F3|SP2|R_NA|S2-3-4-3|H2|V0|OM0>"]
prefix_ids, prefix_dt_s = DEFAULT_V2_POLY_VOCAB.encode_sequence(seed_events, prepend_bos=True)

with torch.no_grad():
    gen_ids, _ = model.generate(
        prefix_ids=torch.from_numpy(prefix_ids).unsqueeze(0),
        prefix_dt_s=torch.from_numpy(prefix_dt_s).unsqueeze(0),
        max_new_events=8,
        temperature=0.85,
    )

tok = DEFAULT_V2_POLY_VOCAB.decode_ids(gen_ids[0, len(prefix_ids)].tolist())
wav, info = decode_v2_to_wave(tok, fs=96000.0, amplitude=0.85)
```

---

## 4. Limitations, Provenance & COPE AI Disclosure

1. **Non-Commercial Restriction:** Strictly for non-commercial academic, conservation, and educational research. Commercial deployments must use `j-h/wave-token-gpt-open` (Apache-2.0).
2. **Gate 6 Scientific Honesty:** `WAVE-GPT` models acoustic event sequence statistics $P(e_t \mid e_{<t})$ and does **not** perform semantic decoding or "dolphin language translation." Pass 4 `within_minute_shuffle` requires a `v2_poly`-aware shuffler (queued for Paper 3 camera-ready). Gate 4 bearing-split separation (`p = 0.0405`) is based on a modest sample (`n_distinct = 7` vs. `n_same = 18`) and should be replicated on larger multi-channel arrays.
3. **Authorship & Field Data Credit:** Model & methods by **Jonas Höppner** (volunteer researcher, *Solarboot-Projekte gemeinnützige GmbH*, ORCID [`0009-0004-4311-7708`](https://orcid.org/0009-0004-4311-7708)). Sealed Ambracian Gulf *SolarWave 46* 4-hydrophone evaluation dataset by **Falk Viczian** (*Solarboot-Projekte gemeinnützige GmbH*, ORCID [`0000-0002-2092-7634`](https://orcid.org/0000-0002-2092-7634)).
4. **COPE-Compliant AI Disclosure:** Conducted independently in spare time on personal hardware and Colab L4 under the volunteer open-science umbrella of *Solarboot-Projekte gemeinnützige GmbH* (no university or employer affiliation). AI coding and research-assistant agents were used for pipeline engineering, automated verification, literature cross-checking, and documentation under direct human supervision by Jonas Höppner, who takes full responsibility for all scientific claims, data provenance, and released artifacts.

## Citation

```bibtex
@misc{hoeppner2026wavetokengptresearch,
  author       = {H{\"o}ppner, Jonas},
  title        = {{WAVE-Token v2 / WAVE-GPT} Research-Only Weights (v8\_research): Non-Commercial Polyphonic Bioacoustic Sequence Models},
  year         = {2026},
  publisher    = {Solarboot-Projekte gemeinn{\"u}tzige GmbH},
  howpublished = {Hugging Face Model Repository \url{https://huggingface.co/j-h/wave-token-gpt-research}},
  note         = {Non-commercial research-only weights (includes NOAA DCLDE 2011); ORCID: 0009-0004-4311-7708}
}
```
