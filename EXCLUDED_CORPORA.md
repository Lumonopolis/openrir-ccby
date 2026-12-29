# Excluded RIR Corpora

Every candidate corpus considered for OpenRIR-CCBY was checked against its primary upstream distribution URL (Zenodo/DataCite API, institutional page, or OpenSLR page) and inside its unpacked archive (`LICENSE`, `LICENCE`, `README`, `METADATA`, PDF, and SOFA/HDF5 attributes).

Corpora with NonCommercial (`NC`), ShareAlike (`SA`), NoDerivatives (`ND`), missing or research-only terms, synthetic-only scope, truncated lengths, or contradictions between web metadata and archive files are excluded and enforced in `openrir_ccby/provenance.py`.

## Internal archive contradictions

| Corpus | Upstream URL | Web / API badge | Actual archive or upstream license | Action |
|---|---|---|---|---|
| York Minster Chapter House | `https://doi.org/10.5281/zenodo.4040994` | Zenodo API reports `cc-by-4.0` | Internal `CA-PUB-YM-CH-DataSet-v1.0/LICENCE.txt` and `METADATA.txt` state `CC BY-NC-SA 4.0`. | Excluded (`4040994`) |
| Ely Cathedral Lady Chapel | `https://doi.org/10.5281/zenodo.5150020` | Zenodo API reports `cc-by-4.0` | Internal `CA-PUB-EC-LC-DataSet-v1.0/LICENCE.txt` and `METADATA.txt` state `CC BY-NC-SA 4.0`. | Excluded (`5150020`) |
| OpenSLR SLR28 (`rirs_noises`) | `https://www.openslr.org/28/` | Wrapper states `Apache 2.0` | Real RIR subset embeds RWCP (`https://www.openslr.org/13/` specifies `"Research and development use only"`). | Excluded (`openslr.org/28`, `openslr.org/13`) |
| MIT Acoustical Reverberation Scene Statistics Survey | `https://mcdermottlab.mit.edu/Reverb/IR_Survey.html` | Third-party mirrors tag `cc-by-4.0` | Primary MIT page and `jtraer/IR_Analysis_Synthesis` carry no OSI/CC license or redistribution grant. | Excluded (`mcdermottlab.mit.edu`) |
| `audioSP-UoY/narrowband-truncated-rirs` | `https://huggingface.co/datasets/audioSP-UoY/narrowband-truncated-rirs` | `custom-multi-license` | Combines `CC-BY-NC-SA-4.0`, custom, unspecified, and mixed-license sources and applies narrowband truncation. | Excluded (`narrowband-truncated-rirs`) |

## Excluded by primary license, ShareAlike terms, or scope

| Corpus | Primary source / DOI | Verified license / reason | Action |
|---|---|---|---|
| MYRiAD | `https://doi.org/10.5281/zenodo.7389996` | `CC-BY-NC-SA-4.0` (verified Zenodo API) | Excluded |
| MusicSphere St. Jakobus Church | `https://doi.org/10.5281/zenodo.20037928` / `19496982` | `CC-BY-NC-SA-4.0` (verified Zenodo API) | Excluded |
| Treble10-RIR | `treble-technologies/Treble10-RIR` | `CC-BY-NC-SA-4.0` (verified HF API) | Excluded |
| RIR-Mega | `mandipgoswami/rirmega` & `rir-mega-speech` | `CC-BY-NC-4.0` and simulated-only | Excluded |
| C4DM QMUL RIR | `https://isophonics.net/content/room-impulse-response-data-set` | `CC-BY-NC-SA-4.0` | Excluded |
| EchoThief | `https://www.echothief.com/` | Custom non-OSI license | Excluded |
| OpenAIR (bulk / unverified rooms) | `openair.hosted.york.ac.uk` (offline; expired SSL) | Mixes `CC-BY-SA-3.0` (e.g. *Usina del Arte*, Wayback `page_id=770`) and `CC-BY-NC` room-by-room. Only *R1 Nuclear Reactor Hall* (verified `CC-BY-4.0` via Wayback `page_id=626`) is included. | Bulk excluded |
| SRIRACHA | Variable-absorption shoebox archive | `CC-BY-SA-4.0` (ShareAlike) | Excluded |
| BRAS | `https://doi.org/10.14279/depositonce-6726.3` | `CC-BY-SA-4.0` (ShareAlike, TU Berlin DepositOnce) | Excluded |
| SMARD | `https://smard.es.aau.dk/` | Academic research distribution with no formal OSI/CC redistribution license | Excluded |
| TAU-SRIR DB | Tampere University | Non-commercial research license | Excluded |
| EduRa | `https://doi.org/10.5281/zenodo.5747086` | `CC-BY-4.0`, but audio files are room-model simulations rather than real acoustic RIR measurements. | Excluded (real measured RIRs only) |
| Synesthetic RIR Dataset | `https://doi.org/10.5281/zenodo.17503961` | `CC-BY-4.0`, but all 17,640 WAVs are synthetic `pyroomacoustics` shoebox simulations rather than real measurements. | Excluded (real measured RIRs only) |
| In-Car McVAMPIRE v1.0 | `https://doi.org/10.5281/zenodo.12806684` | `CC-BY-4.0`, real minivan measurements, but all 94 IR WAVs are truncated to `2,040` samples at `24 kHz` (`0.085 s`, below the `0.10 s` ISO 3382-1 decay floor). | Excluded (`<0.10 s` truncated IRs) |
| MOSAIC-RIR | `cnlcs/MOSAIC-RIR` | Manually gated on Hugging Face (`gated=manual`). | Excluded (non-reproducible unauthenticated build) |
