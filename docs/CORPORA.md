# Source Collections and Citations

OpenRIR-CCBY v0.2 draws from 21 measured room impulse response collections: 20 licensed CC-BY-4.0 (1,367 responses) and 1 licensed MIT (127 responses, `aachen_air`). Every collection was checked against its primary upstream distribution URL or Zenodo/DataCite API record, and every unpacked archive was inspected so any internal `LICENSE`, `LICENCE`, `README`, `read_me.txt`, or SOFA attribute agrees with the upstream grant with zero contradictions.

Three of the seven additions in v0.2 carry explicit internal CC-BY-4.0 notices inside the deposited files (`but_reverbdb` `read_me.txt`, `meshrir` `LICENSE`, and `st_nicholas_chapel` `LICENSE.txt`); the remaining four (`arni_aalto`, `homula_rir`, `nbi_auditorium`, `flair`) have no separate embedded license file and rely on their primary Zenodo/DataCite CC-BY-4.0 records with zero contradicting internal terms.

## Included collections (21)

| Corpus | Source | License | Native SR | Acoustics type | RIRs | Room groups | State IDs | RT60 range (s) | DRR ±8 ms (dB) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `darmstadt_helsinki` | Zenodo 1434786 | CC-BY-4.0 | 44.1 kHz | `natural` | 279 | 19 | 44 | 0.251–1.195 | −5.19..+18.10 |
| `ok5_workspaces` | Zenodo 18622201 | CC-BY-4.0 | 48 kHz | `natural` (Otakaari 5) | 222 | 24 | 24 | 0.305–3.088 | −7.35..+13.55 |
| `but_reverbdb` | VUT FIT RIR-Only | CC-BY-4.0 | 16 kHz | `natural` (8 Czech rooms) | 192 | 8 | 192 | 0.375–1.699 | −21.02..+15.13 |
| `aachen_air` | RWTH IKS v1.4 | MIT | 48 kHz | `natural` | 127 | 9 | 16 | 0.127–7.620 | −8.56..+20.51 |
| `tu_ilmenau_srir` | Zenodo 6541444 | CC-BY-4.0 | 48 kHz | `natural` | 124 | 15 | 42 | 0.447–2.291 | −4.45..+4.62 |
| `dechorate` | Zenodo 5562386 | CC-BY-4.0 | 48 kHz | `natural` (var-wall lab) | 88 | 1 | 11 | 0.149–0.603 | −7.58..+13.02 |
| `arni_aalto` | Zenodo 6985104 (0–55 panels) | CC-BY-4.0 | 44.1 kHz | `natural` (var-panel lab) | 72 | 1 | 72 | 0.426–1.354 | −8.94..+2.87 |
| `motus_aalto` | Zenodo 4923187 (`raw_rirs` only) | CC-BY-4.0 | 48 kHz | `natural` (var-furniture lab) | 72 | 1 | 6 | 0.361–1.172 | −8.89..+5.89 |
| `mrtd_coupled` | Zenodo 13341566 | CC-BY-4.0 | 48 kHz | `coupled_spaces` (Otakaari 5) | 72 | 3 | 72 | 0.269–2.696 | −30.73..+8.29 |
| `churchir` | Zenodo 14901751 | CC-BY-4.0 | 48 kHz | `natural` | 24 | 1 | 24 | 4.036–4.252 | −13.67..+0.11 |
| `detmold_srir` | Zenodo 4116247 | CC-BY-4.0 | 48 kHz | `natural` + `assisted_reverb` | 24 | 3 | 24 | 0.944–3.040 | −8.08..+8.77 |
| `flair` | Zenodo 17037517 | CC-BY-4.0 | 48 kHz | `natural` | 24 | 1 | 24 | 0.257–0.435 | −4.21..+4.44 |
| `homula_rir` | Zenodo 15053008 | CC-BY-4.0 | 48 kHz | `natural` | 24 | 1 | 24 | 0.820–0.858 | −2.29..+4.57 |
| `meshrir` | Zenodo 5500451 (`S1-M3969`) | CC-BY-4.0 | 48 kHz | `natural` (3D grid lab) | 24 | 1 | 24 | 0.356–0.392 | +3.39..+6.89 |
| `nbi_auditorium` | Zenodo 14212820 | CC-BY-4.0 | 48 kHz | `natural` | 24 | 1 | 24 | 1.024–1.059 | −5.77..−2.33 |
| `sauna_aalto` | Zenodo 14851522 | CC-BY-4.0 | 48 kHz | `natural` | 24 | 1 | 24 | 0.223–0.288 | +9.43..+9.83 |
| `st_nicholas_chapel` | Zenodo 23312556 | CC-BY-4.0 | 48 kHz | `natural` (Aachen Cathedral) | 24 | 1 | 24 | 3.784–4.270 | −30.42..+1.57 |
| `ir64_car` | Zenodo 15168578 | CC-BY-4.0 | 48 kHz | `natural` | 21 | 1 | 7 | 0.102–0.397 | −3.34..+2.71 |
| `th_koeln_srir` | Zenodo 5031335 | CC-BY-4.0 | 48 kHz | `natural` | 18 | 3 | 3 | 0.780–1.180 | −5.72..+6.21 |
| `ieee_ace` | Zenodo 6257551 | CC-BY-4.0 | 48 kHz | `natural` | 14 | 7 | 14 | 0.353–1.494 | −2.28..+12.20 |
| `openair_r1_reactor` | Wayback `page_id=626` | CC-BY-4.0 | 44.1 kHz | `natural` | 1 | 1 | 1 | 4.816 | −10.36 |

## Citations

- `aachen_air` — Jeub, Schafer & Vary, "A Binaural Room Impulse Response Database for the Evaluation of Dereverberation Algorithms", DSP 2009. Verbatim MIT notice in [licenses/AACHEN_AIR_MIT_LICENSE.txt](../licenses/AACHEN_AIR_MIT_LICENSE.txt).
- `arni_aalto` — Prawda, Schlecht & Valimaki, "Calibrating the Sabine and Eyring formulas", JASA 2022 (`https://doi.org/10.5281/zenodo.6985104`).
- `but_reverbdb` — Szoke et al., "Building and evaluation of a real room impulse response dataset", IEEE JSTSP 2019 (`https://speech.fit.vut.cz/software/but-speech-fit-reverb-database`, RIR-Only archive excluding speech).
- `churchir` — ChurchIR: A Dataset of Multichannel Church Impulse Responses for Spatial Audio Applications (`https://doi.org/10.5281/zenodo.14901751`).
- `darmstadt_helsinki` — DoubleEcho RIR Samples Darmstadt and Helsinki (Summer-Autumn 2018) (`https://doi.org/10.5281/zenodo.1434786`).
- `dechorate` — Di Carlo et al., "dEchorate: a calibrated room impulse response dataset for echo-aware signal processing", EURASIP JASM 2021 (`https://doi.org/10.5281/zenodo.5562386`).
- `detmold_srir` — Amengual Gari et al., Open Database of Spatial Room Impulse Responses at Detmold University of Music (`https://doi.org/10.5281/zenodo.4116247`).
- `flair` — FLAIR: Room Impulse Response Dataset with Laser-Calibrated Room Geometry (`https://doi.org/10.5281/zenodo.17037517`).
- `homula_rir` — Politecnico di Milano ISPL, HOMULA-RIR: Room Impulse Response Dataset for Teleconferencing and Spatial Audio Applications (`https://doi.org/10.5281/zenodo.15053008`).
- `ieee_ace` — Eaton et al., "Estimation of Room Acoustic Parameters: The ACE Challenge", IEEE/ACM TASLP 2016 (`https://doi.org/10.5281/zenodo.6257551`).
- `ir64_car` — IR64-CAR: Impulse Responses Captured with a Spherical Microphone Array Inside a Passenger Vehicle (`https://doi.org/10.5281/zenodo.15168578`).
- `meshrir` — Koyama et al., "MeshRIR: A Dataset of Room Impulse Responses on Meshed Grid Points for Evaluating Sound Field Analysis and Synthesis Methods", IEEE WASPAA 2021 (`https://doi.org/10.5281/zenodo.5500451`).
- `motus_aalto` — Gotz et al., Motus: Higher-Order Ambisonic RIRs and 3D Models (`https://doi.org/10.5281/zenodo.4923187`).
- `mrtd_coupled` — Gotz et al., Multi Room Transition Dataset (MRTD) (`https://doi.org/10.5281/zenodo.13341566`).
- `nbi_auditorium` — DTU Electro, Room Impulse Response Dataset: Niels Bohr Institute - Auditorium A (`https://doi.org/10.5281/zenodo.14212820`).
- `ok5_workspaces` — OK5: Spatial Room Impulse Responses from 25 Spaces in our Work Environment (`https://doi.org/10.5281/zenodo.18622201`).
- `openair_r1_reactor` — OpenAIR Library (University of York), R1 Nuclear Reactor Hall (CC-BY-4.0 verified via Wayback `page_id=626`).
- `sauna_aalto` — Prawda et al., Dataset of Sauna Impulse Responses, Aalto University (`https://doi.org/10.5281/zenodo.14851522`).
- `st_nicholas_chapel` — Zerwas & Kayku, Room acoustic measurement and decay analysis data of the St. Nicholas Chapel, Aachen Cathedral v1.2 (`https://doi.org/10.5281/zenodo.23312556`).
- `th_koeln_srir` — Lubeck et al., A High-Resolution Spatial Room Impulse Response Database, TH Koln (`https://doi.org/10.5281/zenodo.5031335`).
- `tu_ilmenau_srir` — Klein et al., TU Ilmenau Measured Spatial Room Impulse Responses v1.0 (`https://doi.org/10.5281/zenodo.6541444`).
