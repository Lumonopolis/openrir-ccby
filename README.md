# OpenRIR-CCBY

Train and test ASR, dereverberation, speech enhancement, VAD, and room-estimation models with measured impulse responses you can use commercially. OpenRIR-CCBY packages 1,494 physical room impulse responses from 21 MIT and CC-BY-4.0 collections at 48 kHz 24-bit mono FLAC with direct sound starting at 10 ms.

![OpenRIR-CCBY — 1,494 measured room responses from 21 collections](docs/assets/openrir-hero.png)

[Listening Space](https://huggingface.co/spaces/Lumonopolis/openrir-ccby) · [Hugging Face Dataset](https://huggingface.co/datasets/Lumonopolis/openrir-ccby) · [Benchmarks](BENCHMARKS.md) · [Methodology](docs/METHODOLOGY.md) · [Source collections](docs/CORPORA.md) · [Excluded corpora](EXCLUDED_CORPORA.md)

## Why use it

- **Commercial speech and audio training:** Convolve dry speech with measured RIRs for ASR, VAD, enhancement, or dereverberation training. Every collection is checked against its upstream record and unpacked archive files, and each row records its source and license.
- **Unseen-room evaluation and blind acoustics:** Benchmark room generalization and blind estimation across 103 room groups with broadband `RT60`, `C50`, `C80`, `D50`, and `DRR (±8 ms)`, plus octave-band decay times where valid (`null` where invalid or out of band).
- **Drop-in convolution and browser auditioning:** Load aligned 48 kHz 24-bit FLACs from Hugging Face without normalizing 21 mismatched archives, or audition dry speech and your own audio across all 103 rooms in the Listening Space.

## Splits

Each of the 103 room groups sits in a single split. Collections measured on the same Aalto University campus (`ok5_workspaces`, `mrtd_coupled`, `motus_aalto`, `arni_aalto`, and `sauna_aalto`) and the `dechorate` variable-wall lab are held together in `train`, so no room from those collections appears in `val` or `test`.

| Split | Responses | Room groups | State IDs | Size |
|---|---:|---:|---:|---:|
| `train` | 1,052 | 66 | 467 | 95.23 MiB |
| `val` | 195 | 15 | 69 | 14.32 MiB |
| `test` | 247 | 22 | 160 | 36.39 MiB |
| **Total** | **1,494** | **103** | **696** | **145.94 MiB** |

The three Parquet shards total 145.94 MiB. The 103 room groups (696 state IDs) span offices, lecture halls, concert halls, chapels, coupled corridors, residential rooms, a wooden sauna, a passenger car (source outside, windows closed), and variable-acoustics chambers, with broadband RT60 from 0.102 s to 7.620 s and DRR (±8.0 ms) from −30.73 dB to +20.51 dB. All 14 single-microphone responses from the IEEE ACE Challenge sit in `test` as a reference check against published ISO 3382-1 values.

## Quickstart

For training and evaluation loops (no `datasets` version pin needed):

```bash
pip install openrir-ccby
```

```python
from openrir_ccby import OpenRIRSampler

rooms = OpenRIRSampler.from_hub("train", target_sr=16000, seed=42)
wet, rir = rooms.convolve(dry_16k, sr=16000, rt60_range=(0.2, 0.9), snr_db=(5.0, 20.0))

# Batched zero-shift convolution (cached partitioned RFFT bank, optional zero-copy `out=`):
wet_batch, batch_rirs = rooms.convolve_batch(dry_batch_16k, sr=16000, workers=2)

# Find top-5 measured acoustic twins in (log10 RT60, DRR, C50) space:
twins = rooms.match_acoustics(rt60_s=0.65, drr_db=3.5, c50_db=8.0, k=5)

# Sample a measured near-field / far-field pair from the exact same physical room:
near_rir, far_rir = rooms.sample_same_room_pair(min_drr_gap_db=4.0)
```

Or load the Parquet dataset directly with Hugging Face `datasets`:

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

For zero-shift convolution, trimming `row["direct_peak_idx"]` directly assumes both signals are at 48 kHz; `openrir_ccby.convolve.convolve_aligned` rescales both the response and `direct_peak_idx` for other sample rates. Git omits the Parquet shards; place the Hub `data/*.parquet` files under `dataset_v1/hf_dataset/data/` before running the local CLI:

```bash
pip install -e .
openrir stats --data-dir dataset_v1/hf_dataset/data
openrir verify-provenance --data-dir dataset_v1/hf_dataset/data
openrir convolve --rir-id aachen_air__aula_carolina__0000 --in dry.wav --out wet.wav
```

## Documentation

- [Benchmarks](BENCHMARKS.md) — UPOLA convolution throughput, 138.15 MiB train-bank RAM, and all-1,052 `float64` parity.
- [Source collections and citations](docs/CORPORA.md) — all 21 collections, native sample rates, acoustic ranges, and citations.
- [Methodology and schema](docs/METHODOLOGY.md) — 76-column Parquet schema, ISO 3382-1 computation, filtering counts, and IEEE ACE verification.
- [Excluded corpora](EXCLUDED_CORPORA.md) — candidate datasets omitted for license restrictions, archive contradictions, synthetic-only scope, or truncated lengths.

## Limits, license, and citation

Multichannel array and SOFA captures are reduced to one omnidirectional or reference capsule, or one ear of a dummy head (Aachen AIR); original channel counts and extracted indices are kept in every row. All audio is packaged at 48 kHz while `orig_sr` preserves the native rate (950 at 48 kHz, 352 at 44.1 kHz, and 192 at 16 kHz). For the 16 kHz BUT ReverbDB recordings, 8 kHz decay times are masked to `null` (125 Hz–4 kHz remain eligible, with invalid fits left `null`); see [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for schema, filtering, and per-band fit details.

Curation and verification code is Apache-2.0. Audio recordings remain CC-BY-4.0 (20 collections, 1,367 rows) or MIT (`aachen_air`, 127 rows) under their upstream creators. Redistributions must keep the verbatim MIT notice in [licenses/AACHEN_AIR_MIT_LICENSE.txt](licenses/AACHEN_AIR_MIT_LICENSE.txt) and credit upstream sources per each row's `source_corpus`, `license_spdx`, and `source_doi_or_url`; full citations for all 21 collections are listed in [docs/CORPORA.md](docs/CORPORA.md).
