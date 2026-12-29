"""Ironclad primary-source MIT/CC0/CC-BY-4.0 provenance registry and leakage/license guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ALLOWED_SPDX: frozenset[str] = frozenset({
    "MIT",
    "CC0-1.0",
    "CC-BY-4.0",
})

SPDX_LICENSE_URLS: dict[str, str] = {
    "MIT": "https://opensource.org/license/mit",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
}

BLOCKED_CORPORA: dict[str, str] = {
    "mit_ir_survey": "No primary-source OSI/CC license (mcdermottlab.mit.edu/Reverb/IR_Survey.html)",
    "c4dm_qmul": "CC-BY-NC-SA-4.0 (isophonics.net/content/room-impulse-response-data-set)",
    "echothief": "Custom non-OSI license (echothief.com)",
    "myriad": "CC-BY-NC-SA-4.0 (Zenodo 7389996)",
    "treble10_rir": "CC-BY-NC-SA-4.0 (Hugging Face treble-technologies/Treble10-RIR)",
    "rirmega": "CC-BY-NC-4.0 and synthetic-only (mandipgoswami/rirmega)",
    "rwcp_slr13": "Research and development use only (openslr.org/13/)",
    "openair_usina_del_arte": "CC-BY-SA-3.0 ShareAlike (Wayback page_id=770)",
    "openair_bulk": "Mixed room-by-room BY-NC/BY-SA; only individually verified CC-BY-4.0/CC0 rooms allowed",
    "york_minster_4040994": "Internal CA-PUB-YM-CH-DataSet-v1.0/LICENCE.txt states CC-BY-NC-SA-4.0 despite Zenodo API cc-by-4.0 badge (EU grant 797586)",
    "ely_cathedral_5150020": "Internal CA-PUB-EC-LC-DataSet-v1.0/LICENCE.txt states CC-BY-NC-SA-4.0 despite Zenodo API cc-by-4.0 badge (EU grant 797586)",
    "musicsphere_jakobus": "CC-BY-NC-SA-4.0 (verified Zenodo 20037928 / 19496982)",
    "edura_5747086": "Simulated room models rather than real measured RIRs (Zenodo 5747086)",
    "tau_srir": "Non-commercial research license",
    "sriracha": "CC-BY-SA-4.0 ShareAlike",
    "bras_depositonce": "CC-BY-SA-4.0 ShareAlike (TU Berlin DepositOnce 10.14279/depositonce-6726.3)",
    "smard_aau": "No formal OSI/CC redistribution license on primary Aalborg University page (smard.es.aau.dk)",
    "synesthetic_rir_17503961": "Synthetic pyroomacoustics shoebox RIRs rather than real acoustic measurements (Zenodo 17503961)",
}

BLOCKED_URL_SUBSTRINGS: tuple[str, ...] = (
    "mcdermottlab.mit.edu",
    "mit_environmental_impulse_responses",
    "mit-impulse-response-survey",
    "echothief.com",
    "isophonics.net",
    "7389996",  # MYRiAD
    "4040994",  # York Minster Chapter House (internal LICENCE.txt = CC-BY-NC-SA-4.0)
    "5150020",  # Ely Cathedral Lady Chapel (internal LICENCE.txt = CC-BY-NC-SA-4.0)
    "20037928", # MusicSphere Jakobus (CC-BY-NC-SA-4.0)
    "19496982", # MusicSphere Jakobus (CC-BY-NC-SA-4.0)
    "treble10",
    "rirmega",
    "openslr.org/13",
    "openslr.org/28",
    "rirs_noises",
    "depositonce-6726",
    "smard.es.aau.dk",
    "17503961",  # Synesthetic RIR (synthetic-only pyroomacoustics)
    "by-nc",
    "by-sa",
    "by-nd",
    "nc-sa",
    "narrowband-truncated-rirs",
)


@dataclass(frozen=True)
class CorpusMetadata:
    corpus_id: str
    display_name: str
    license_spdx: str
    license_url: str
    source_doi_or_url: str
    primary_verification_url: str
    space_family: str
    citation: str


CORPUS_REGISTRY: dict[str, CorpusMetadata] = {
    "ieee_ace": CorpusMetadata(
        corpus_id="ieee_ace",
        display_name="IEEE-AASP ACE Challenge Corpus",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.6257551",
        primary_verification_url="https://zenodo.org/api/records/6257551",
        space_family="university_rooms",
        citation="Eaton et al., 'Estimation of Room Acoustic Parameters: The ACE Challenge', IEEE/ACM TASLP 2016.",
    ),
    "ok5_workspaces": CorpusMetadata(
        corpus_id="ok5_workspaces",
        display_name="OK5: Spatial RIRs from 25 Workplace Spaces",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.18622201",
        primary_verification_url="https://zenodo.org/api/records/18622201",
        space_family="workplaces",
        citation="OK5 Spatial Room Impulse Responses from 25 Spaces in our Work Environment, Zenodo 18622201.",
    ),
    "tu_ilmenau_srir": CorpusMetadata(
        corpus_id="tu_ilmenau_srir",
        display_name="TU Ilmenau Measured Spatial RIR Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.6541444",
        primary_verification_url="https://zenodo.org/api/records/6541444",
        space_family="university_rooms",
        citation="Klein et al., TU Ilmenau Measured Spatial Room Impulse Responses v1.0, Zenodo 6541444.",
    ),
    "motus_aalto": CorpusMetadata(
        corpus_id="motus_aalto",
        display_name="MOTUS Variable-Furniture Room RIR Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.4923187",
        primary_verification_url="https://zenodo.org/api/records/4923187",
        space_family="variable_acoustics",
        citation="Gotz et al., Motus: Higher-Order Ambisonic RIRs and 3D Models, Zenodo 4923187.",
    ),
    "openair_r1_reactor": CorpusMetadata(
        corpus_id="openair_r1_reactor",
        display_name="OpenAIR R1 Nuclear Reactor Hall (CC-BY-4.0 Verified)",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://webfiles.york.ac.uk/OPENAIR/IRs/r1-nuclear-reactor-hall/mono/r1_omni.wav",
        primary_verification_url="https://web.archive.org/web/2023/https://www.openair.hosted.york.ac.uk/?page_id=626",
        space_family="industrial_hall",
        citation="OpenAIR Library (University of York), R1 Nuclear Reactor Hall (CC-BY-4.0 verified via page_id=626).",
    ),
    "aachen_air": CorpusMetadata(
        corpus_id="aachen_air",
        display_name="Aachen Impulse Response (AIR) Database v1.4",
        license_spdx="MIT",
        license_url=SPDX_LICENSE_URLS["MIT"],
        source_doi_or_url="https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/",
        primary_verification_url="https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/",
        space_family="university_rooms",
        citation="Jeub, Schafer & Vary, 'A Binaural Room Impulse Response Database for the Evaluation of Dereverberation Algorithms', DSP 2009.",
    ),
    "th_koeln_srir": CorpusMetadata(
        corpus_id="th_koeln_srir",
        display_name="TH Koln High-Resolution SRIR Database (Omni Earthworks M30)",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.5031335",
        primary_verification_url="https://zenodo.org/api/records/5031335",
        space_family="university_halls",
        citation="Lubeck et al., A High-Resolution Spatial Room Impulse Response Database, TH Koln, Zenodo 5031335.",
    ),
    "sauna_aalto": CorpusMetadata(
        corpus_id="sauna_aalto",
        display_name="Aalto Sauna Impulse Response Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.14851522",
        primary_verification_url="https://zenodo.org/api/records/14851522",
        space_family="small_timber_room",
        citation="Prawda et al., Dataset of Sauna Impulse Responses, Aalto University, Zenodo 14851522.",
    ),
    "dechorate": CorpusMetadata(
        corpus_id="dechorate",
        display_name="dEchorate Calibrated Multichannel RIR Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.5562386",
        primary_verification_url="https://zenodo.org/api/records/5562386",
        space_family="variable_acoustics",
        citation="Di Carlo et al., 'dEchorate: a calibrated room impulse response dataset for echo-aware signal processing', EURASIP JASM 2021.",
    ),
    "mrtd_coupled": CorpusMetadata(
        corpus_id="mrtd_coupled",
        display_name="Multi-Room Transition Dataset (MRTD)",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.13341566",
        primary_verification_url="https://zenodo.org/api/records/13341566",
        space_family="coupled_spaces",
        citation="Gotz et al., Multi Room Transition Dataset (MRTD), Zenodo 13341566.",
    ),
    "detmold_srir": CorpusMetadata(
        corpus_id="detmold_srir",
        display_name="Detmold University of Music SRIR Database",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.4116247",
        primary_verification_url="https://zenodo.org/api/records/4116247",
        space_family="concert_halls",
        citation="Amengual Gari et al., Open Database of Spatial Room Impulse Responses at Detmold University of Music, Zenodo 4116247.",
    ),
    "churchir": CorpusMetadata(
        corpus_id="churchir",
        display_name="ChurchIR Multichannel Church Impulse Responses",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.14901751",
        primary_verification_url="https://zenodo.org/api/records/14901751",
        space_family="cathedral_heritage",
        citation="ChurchIR: A Dataset of Multichannel Church Impulse Responses for Spatial Audio Applications, Zenodo 14901751.",
    ),
    "ir64_car": CorpusMetadata(
        corpus_id="ir64_car",
        display_name="IR64-CAR Passenger Vehicle Cabin RIR Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.15168578",
        primary_verification_url="https://zenodo.org/api/records/15168578",
        space_family="vehicle_cabin",
        citation="IR64-CAR: Impulse Responses Captured with a Spherical Microphone Array Inside a Passenger Vehicle, Zenodo 15168578.",
    ),
    "darmstadt_helsinki": CorpusMetadata(
        corpus_id="darmstadt_helsinki",
        display_name="Darmstadt & Helsinki Multi-Room Field RIR Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.1434786",
        primary_verification_url="https://zenodo.org/api/records/1434786",
        space_family="field_rooms",
        citation="DoubleEcho RIR Samples Darmstadt and Helsinki (Summer-Autumn 2018), Zenodo 1434786.",
    ),
    "coupled_aalto_7848561": CorpusMetadata(
        corpus_id="coupled_aalto_7848561",
        display_name="Aalto Coupled Rooms Transition SRIR Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.7848561",
        primary_verification_url="https://zenodo.org/api/records/7848561",
        space_family="coupled_spaces",
        citation="Gotz et al., Measured Spatial RIRs for the Transition Between Coupled Rooms, Zenodo 7848561.",
    ),
    "but_reverbdb": CorpusMetadata(
        corpus_id="but_reverbdb",
        display_name="BUT Speech@FIT Reverb Database (RIR-Only)",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://speech.fit.vut.cz/software/but-speech-fit-reverb-database",
        primary_verification_url="https://speech.fit.vut.cz/software/but-speech-fit-reverb-database",
        space_family="university_rooms",
        citation="Szoke et al., 'Building and evaluation of a real room impulse response dataset', IEEE JSTSP 2019.",
    ),
    "meshrir": CorpusMetadata(
        corpus_id="meshrir",
        display_name="MeshRIR Dense 3D Grid Room Impulse Responses (S1-M3969)",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.5500451",
        primary_verification_url="https://zenodo.org/api/records/5500451",
        space_family="acoustic_lab",
        citation="Koyama et al., 'MeshRIR: A Dataset of Room Impulse Responses on Meshed Grid Points for Evaluating Sound Field Analysis and Synthesis Methods', IEEE WASPAA 2021.",
    ),
    "homula_rir": CorpusMetadata(
        corpus_id="homula_rir",
        display_name="HOMULA-RIR Politecnico di Milano Seminar Room Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.15053008",
        primary_verification_url="https://zenodo.org/api/records/15053008",
        space_family="university_halls",
        citation="Politecnico di Milano ISPL, HOMULA-RIR: Room Impulse Response Dataset for Teleconferencing and Spatial Audio Applications, Zenodo 15053008.",
    ),
    "st_nicholas_chapel": CorpusMetadata(
        corpus_id="st_nicholas_chapel",
        display_name="St. Nicholas Chapel, Aachen Cathedral Measured RIRs",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.23312556",
        primary_verification_url="https://zenodo.org/api/records/23312556",
        space_family="cathedral_heritage",
        citation="Zerwas & Kayku, Room acoustic measurement and decay analysis data of the St. Nicholas Chapel, Aachen Cathedral (v1.2), Zenodo 23312556 (2026).",
    ),
    "nbi_auditorium": CorpusMetadata(
        corpus_id="nbi_auditorium",
        display_name="Niels Bohr Institute Auditorium A Measured RIRs",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.14212820",
        primary_verification_url="https://zenodo.org/api/records/14212820",
        space_family="university_halls",
        citation="DTU Electro, Room Impulse Response Dataset: Niels Bohr Institute - Auditorium A, Zenodo 14212820 (2024).",
    ),
    "flair": CorpusMetadata(
        corpus_id="flair",
        display_name="FLAIR Laser-Calibrated Room Impulse Response Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.17037517",
        primary_verification_url="https://zenodo.org/api/records/17037517",
        space_family="acoustic_lab",
        citation="FLAIR: Room Impulse Response Dataset with Laser-Calibrated Room Geometry, Zenodo 17037517 (2025).",
    ),
    "arni_aalto": CorpusMetadata(
        corpus_id="arni_aalto",
        display_name="Aalto Arni Variable Acoustics Room Impulse Response Dataset",
        license_spdx="CC-BY-4.0",
        license_url=SPDX_LICENSE_URLS["CC-BY-4.0"],
        source_doi_or_url="https://doi.org/10.5281/zenodo.6985104",
        primary_verification_url="https://zenodo.org/api/records/6985104",
        space_family="variable_acoustics",
        citation="Prawda, Schlecht & Valimaki, 'Calibrating the Sabine and Eyring formulas', JASA 2022 (Zenodo 6985104).",
    ),
}


def is_spdx_allowed(spdx: str) -> bool:
    s = spdx.strip()
    if s not in ALLOWED_SPDX:
        return False
    low = s.lower()
    return not any(bad in low for bad in ("nc", "-sa", "nd", "gpl", "sampling", "custom", "unknown"))


def assert_row_provenance_clean(row: dict[str, Any]) -> None:
    """Strictly validate per-row SPDX, license URL, corpus ID, source URL, and SHA-256."""
    corpus = str(row.get("source_corpus", "")).strip()
    if corpus not in CORPUS_REGISTRY:
        raise ValueError(f"Unregistered source_corpus: {corpus!r}")
    if corpus.lower() in BLOCKED_CORPORA:
        raise ValueError(f"Blocked source_corpus: {corpus!r}")

    spdx = str(row.get("license_spdx", "")).strip()
    if not is_spdx_allowed(spdx):
        raise ValueError(f"Disallowed license_spdx {spdx!r} for corpus {corpus!r}")

    reg = CORPUS_REGISTRY[corpus]
    if spdx != reg.license_spdx:
        raise ValueError(f"SPDX mismatch for {corpus!r}: row={spdx!r} != registry={reg.license_spdx!r}")

    lic_url = str(row.get("license_url", "")).strip()
    src_url = str(row.get("source_doi_or_url", "")).strip()
    if not lic_url.startswith("https://") or not src_url.startswith("https://"):
        raise ValueError(f"Non-HTTPS provenance URLs for {corpus!r}: lic={lic_url!r}, src={src_url!r}")

    combined = f"{corpus} {spdx} {lic_url} {src_url}".lower()
    for pat in BLOCKED_URL_SUBSTRINGS:
        if pat in combined:
            raise ValueError(f"Blocked provenance pattern {pat!r} detected in {combined!r}")

    sha = str(row.get("audio_sha256", "")).strip()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"Invalid audio_sha256: {sha!r}")

    room_id = str(row.get("room_id", "")).strip()
    if not room_id:
        raise ValueError("Missing room_id")


def verify_room_disjoint_splits(split_rows: dict[str, list[dict[str, Any]]]) -> dict[str, set[str]]:
    """Assert zero shared room_id across train, val, and test splits."""
    rooms_by_split: dict[str, set[str]] = {}
    for split, rows in split_rows.items():
        rooms_by_split[split] = {str(r["room_id"]) for r in rows}
    names = sorted(rooms_by_split.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = rooms_by_split[a] & rooms_by_split[b]
            if overlap:
                raise ValueError(f"Room leakage between {a!r} and {b!r}: {sorted(overlap)[:5]}")
    return rooms_by_split
