# Methodology and Schema

## Parquet schema

Each row stores mono 48 kHz 24-bit PCM FLAC audio (`audio`, decoded by `datasets.Audio(sampling_rate=48000)`) alongside 75 metadata and acoustic columns (76 columns total):

- Provenance (15): `id`, `split`, `source_corpus`, `license_spdx` (`MIT` or `CC-BY-4.0`), `license_url`, `source_doi_or_url`, `room_id`, `acoustic_state_id`, `space_family`, `acoustics_type` (`natural`, `coupled_spaces`, or `assisted_reverb`), `source_file`, `orig_sr`, `orig_channels`, `channel_extracted`, `audio_sha256`.
- Direct-sound alignment (5): `sr` (`48000`), `duration_s`, `direct_peak_idx`, `direct_onset_idx`, `direct_arrival_ms`.
- Broadband ISO 3382-1 (13): `edt_s`, `t20_s`, `t30_s`, `rt60_s`, `rt60_method` (`T30` or `T20`), `inr_db`, `r2`, `crosspoint_s`, `drr_8ms_db` (IEEE ACE ±8.0 ms window), `drr_2p5ms_db` (±2.5 ms window), `c50_db`, `c80_db`, `d50_pct`.
- 7-octave ISO 3382-1 (42, at `125, 250, 500, 1000, 2000, 4000, 8000` Hz): `rt60_{fc}hz_s`, `t20_{fc}hz_s`, `t30_{fc}hz_s`, `edt_{fc}hz_s`, `inr_{fc}hz_db`, `r2_{fc}hz`.

## Signal standardization and ISO 3382-1 computation

Multichannel captures are reduced to a single omnidirectional reference channel, spatially separated raw capsules, or one ear of a dummy head (`aachen_air`; `motus_aalto` uses `raw_rirs/` only, excluding spherical harmonics; `st_nicholas_chapel` uses the omnidirectional FuMa B-format `W` channel). Original channel counts (`orig_channels`) and extracted channel indices (`channel_extracted`) are stored on every row.

Of the 1,494 curated recordings, 950 originate at 48 kHz, 352 at 44.1 kHz (`darmstadt_helsinki`, `arni_aalto`, and `openair_r1_reactor`), and 192 at 16 kHz (`but_reverbdb`). Non-48 kHz signals are resampled to 48 kHz with polyphase filtering (`scipy.signal.resample_poly`) and DC-centered, while `orig_sr` preserves the native rate.

A forward first-arrival detector locates the first sample exceeding both −20 dB of global peak and 8× the quiet baseline noise standard deviation. This prevents cropping distant or head-shadowed direct arrivals where a later reflection exceeds the direct wave. Each response is aligned with a 10.0 ms (480-sample) pre-onset pad, peak-normalized to −1.0 dBFS, and encoded as 24-bit PCM FLAC.

Broadband and IEC 61260-1 4th-order time-reversed octave-band Schroeder curves use iterative Lundeby (1995) noise-floor and crosspoint compensation. Octave bands are evaluated only where `fc * sqrt(2) < 0.49 * min(sr, orig_sr)`. For the 16 kHz-native `but_reverbdb` recordings, `8000 Hz` decay times (`rt60_8000hz_s`, `t20_8000hz_s`, `t30_8000hz_s`, `edt_8000hz_s`) are masked to `null` with `inr_8000hz_db` and `r2_8000hz` set to `0.0`. Bands from 125 Hz through 4 kHz remain eligible, and invalid per-band fits remain `null` (on `but_reverbdb`, 41, 17, and 2 rows have null fits at 125, 250, and 2000 Hz respectively).

## Quality filtering and curation caps

Of 3,367 candidate measurements inspected across all 21 collections, 515 were rejected by automated checks, leaving 2,852 passing responses from which 1,494 were selected (per-corpus counts are recorded in `dataset_v1/hygiene_rejection_log.json`):

| Rejection reason | Count |
|---|---:|
| Low INR (<35 dB) or invalid decay fit (r² < 0.95) | 281 |
| Fewer than 4 valid octave bands | 172 |
| Post-trim RT60 drift >3% vs. untrimmed source | 47 |
| DC offset (`abs(mean)/peak > 0.10`) | 6 |
| Clipped or flat-topped waveform | 5 |
| Post-FLAC re-decode validation failure | 4 |

In `but_reverbdb`, all 8 clean Czech rooms pass (192 curated responses), while the ninth room (`VUT_FIT_L227`, a reverberant stairwell flagged for background noise in upstream `read_me.txt`) had no inspected sweeps pass the `INR >= 35 dB` and `>= 4` valid octave-band criteria and was excluded. Across all 1,494 packaged FLACs, 0/1,494 crop >1% pre-onset energy and 0/1,494 contain >=−20 dB signal in the leading 2 ms (max −21.43 dB).

To keep individual labs from dominating multi-room diversity, single-room corpora are capped at 24 responses via furthest-point sampling in `(log10 RT60, DRR, C50)` space (`churchir`, `meshrir`, `homula_rir`, `st_nicholas_chapel`, `nbi_auditorium`, `flair`, `sauna_aalto`, `ir64_car`). Variable-acoustics chambers are capped at 72–88 stratified measurements (`arni_aalto`: 72 measurements from 71 panel configurations spanning 0–55 closed panels across all six Zenodo archives; `motus_aalto`: 72 across 6 furniture states; `dechorate`: 88 across 11 wall states).

By `acoustics_type`, the release contains 1,416 `natural` passive responses, 72 `coupled_spaces` (`mrtd_coupled`), and 6 `assisted_reverb` (`detmold_srir` KonzertHaus `RevC2–RevC7`). By license, 1,367 responses (20 collections) are `CC-BY-4.0` and 127 responses (`aachen_air`) are `MIT`.

## Room-disjoint splitting and leakage controls

Every physical `room_id` belongs to exactly one split. Upstream TU Ilmenau `.mat` metadata typos (`H1520a6` -> `H1520a`, `H2520` -> `H3520`) are canonicalized from filenames before splitting so measurements from the same room cannot straddle splits.

Because `ok5_workspaces`, `mrtd_coupled`, `motus_aalto`, and `arni_aalto` were recorded on the same Aalto University campus (with verified physical overlap between `ok5_workspaces` and `mrtd_coupled` inside Otakaari 5), all four corpora and `dechorate` are locked in `train`. All 14 IEEE ACE single-microphone RIRs and the OpenAIR R1 Nuclear Reactor Hall sit in `test`. Remaining independent room groups are stratified across `train`, `val`, and `test` by space family and median RT60.

## IEEE ACE Challenge verification (`n=14`)

Comparing our ISO 3382-1 implementation against published IEEE ACE Challenge `Crucif` channel-1 ground truth:

| Input | T30 median rel. error | T20 median rel. error | DRR (±8.0 ms) MAE |
|---|---:|---:|---:|
| Original ACE WAVs | 0.0479% | 0.0333% | 0.00108 dB |
| Packaged 48 kHz FLACs | 0.2619% | 0.0568% | 0.00132 dB |
