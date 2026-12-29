---
license: cc-by-4.0
task_categories:
  - audio-classification
  - automatic-speech-recognition
  - audio-to-audio
tags:
  - acoustics
  - room-impulse-response
  - rir
  - iso-3382-1
  - reverberation
  - speech-enhancement
  - flac
size_categories:
  - 1K<n<10K
pretty_name: OpenRIR-CCBY
---

# OpenRIR-CCBY

Train and test ASR, dereverberation, speech enhancement, VAD, and room-estimation models with measured impulse responses you can use commercially. OpenRIR-CCBY packages 1,494 physical room impulse responses from 21 MIT and CC-BY-4.0 collections at 48 kHz 24-bit mono FLAC with direct sound starting at 10 ms.

![OpenRIR-CCBY — 1,494 measured room responses from 21 collections](docs/assets/openrir-hero.png)

[Listening Space](https://huggingface.co/spaces/Lumonopolis/openrir-ccby) · [GitHub](https://github.com/Lumonopolis/openrir-ccby) · [Methodology](docs/METHODOLOGY.md) · [Source collections](docs/CORPORA.md) · [Excluded corpora](EXCLUDED_CORPORA.md)

## Why use it

- **Commercial speech and audio training:** Convolve dry speech with measured RIRs for ASR, VAD, enhancement, or dereverberation training. Every collection is checked against its upstream record and unpacked archive files, and each row records its source and license.
- **Unseen-room evaluation and blind acoustics:** Benchmark room generalization and blind estimation across 103 room groups with broadband `RT60`, `C50`, `C80`, `D50`, and `DRR (±8 ms)`, plus octave-band decay times where valid (`null` where invalid or out of band).
- **Drop-in convolution and browser auditioning:** Load aligned 48 kHz 24-bit FLACs from Hugging Face without normalizing 21 mismatched archives, or audition dry speech and your own audio across all 103 rooms in the Listening Space.

## Splits

Each of the 103 room groups sits in a single split. Collections measured on the same Aalto University campus (`ok5_workspaces`, `mrtd_coupled`, `motus_aalto`, and `arni_aalto`) and the `dechorate` variable-wall lab are held together in `train`, so no room from those collections appears in `val` or `test`.

| Split | Responses | Room groups | State IDs | Size |
|---|---:|---:|---:|---:|
| `train` | 1,052 | 66 | 467 | 95.23 MiB |
| `val` | 195 | 15 | 69 | 14.32 MiB |
| `test` | 247 | 22 | 160 | 36.39 MiB |
| **Total** | **1,494** | **103** | **696** | **145.94 MiB** |

The three Parquet shards total 145.94 MiB, spanning 103 room groups (696 state IDs) with broadband RT60 from 0.102 s to 7.620 s and DRR (±8.0 ms) from −30.73 dB to +20.51 dB.

## Loading

```bash
pip install "datasets==3.6.0" soundfile librosa
```

```python
from datasets import load_dataset

ds = load_dataset("Lumonopolis/openrir-ccby")
row = ds["test"][0]
rir = row["audio"]["array"]
sr = row["audio"]["sampling_rate"]
```

When both signals are at 48 kHz, trim `row["direct_peak_idx"]` samples from the start of the full convolution to preserve direct-path alignment; for other sample rates, [`openrir_ccby/convolve.py`](https://github.com/Lumonopolis/openrir-ccby/blob/main/openrir_ccby/convolve.py) rescales both the response and `direct_peak_idx`.

## Limits, licensing, and citation

Multichannel array and SOFA captures are reduced to one omnidirectional or reference capsule, or one ear of a dummy head (Aachen AIR); original channel counts and extracted indices are kept in every row. All audio is stored at 48 kHz while `orig_sr` preserves the native rate (950 at 48 kHz, 352 at 44.1 kHz, and 192 at 16 kHz). For the 16 kHz BUT ReverbDB recordings, 8 kHz decay times are masked to `null` (125 Hz–4 kHz remain eligible, with invalid fits left `null`); see [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the 76-column schema, filtering log, and IEEE ACE verification.

Audio recordings are CC-BY-4.0 (20 collections, 1,367 rows) or MIT (`aachen_air`, 127 rows). Redistributions must keep the verbatim MIT notice in [licenses/AACHEN_AIR_MIT_LICENSE.txt](licenses/AACHEN_AIR_MIT_LICENSE.txt) and credit upstream creators listed in [docs/CORPORA.md](docs/CORPORA.md) and [`openrir_ccby/provenance.py`](https://github.com/Lumonopolis/openrir-ccby/blob/main/openrir_ccby/provenance.py) per each row's `source_corpus`, `license_spdx`, and `source_doi_or_url`. Curation code is Apache-2.0.
