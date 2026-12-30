"""Verification suite for OpenRIR-CCBY provenance guards, ISO 3382-1 physics oracle, and built HF Parquet."""

from __future__ import annotations

import csv
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from openrir_ccby.iso3382 import OCTAVE_BANDS_HZ, compute_iso3382_metrics
from openrir_ccby.provenance import (
    ALLOWED_SPDX,
    BLOCKED_CORPORA,
    CORPUS_REGISTRY,
    assert_row_provenance_clean,
    is_spdx_allowed,
    verify_room_disjoint_splits,
)

PROJ_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACE_CACHE = Path(os.environ.get("OPENRIR_ACE_DIR", "data_cache/ace"))


def _load_ace_crucif_ch1_gt(ace_dir: Path) -> dict[tuple[str, int], dict[str, float]]:
    p1 = ace_dir / "Data" / "20150814T154139_Corpus_Mean_DRRs_and_T60s.csv"
    p2 = ace_dir / "Data" / "20150225T195903_test_t60_DRR_measurement_results.csv"

    code_map: dict[tuple[str, float], tuple[str, int]] = {}
    with p1.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) > 9 and row[0].strip() == "Crucif" and int(row[4].strip()) == 1:
                code_map[(row[1].strip(), round(float(row[7].strip()), 3))] = (
                    row[2].strip(),
                    int(row[3].strip()),
                )

    gt: dict[tuple[str, int], dict[str, float]] = {}
    with p2.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) >= 32 and row[7].strip() == "Crucif" and row[12].strip() == "1" and row[10].strip() == "1":
                fb_drr = float(row[22].strip())
                hit = code_map.get((row[3].strip(), round(fb_drr, 3)))
                if hit:
                    gt[hit] = {
                        "fb_drr": fb_drr,
                        "fb_t30_iso": float(row[25].strip()),
                        "fb_t20_iso": float(row[26].strip()),
                    }
    return gt


def test_provenance_registry_strict_whitelist() -> None:
    assert ALLOWED_SPDX == {"MIT", "CC0-1.0", "CC-BY-4.0"}
    for cid, meta in CORPUS_REGISTRY.items():
        assert is_spdx_allowed(meta.license_spdx), f"Disallowed SPDX for {cid}: {meta.license_spdx}"
        assert meta.license_url.startswith("https://")
        assert meta.source_doi_or_url.startswith("https://")
        row = {
            "source_corpus": cid,
            "license_spdx": meta.license_spdx,
            "license_url": meta.license_url,
            "source_doi_or_url": meta.source_doi_or_url,
            "room_id": f"{cid}__room01",
            "audio_sha256": hashlib.sha256(cid.encode()).hexdigest(),
        }
        assert_row_provenance_clean(row)


@pytest.mark.parametrize(
    "bad_row",
    [
        {
            "source_corpus": "mit_ir_survey",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://mcdermottlab.mit.edu/Reverb/IR_Survey.html",
            "room_id": "mit_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-NC-4.0",
            "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
            "source_doi_or_url": "https://doi.org/10.5281/zenodo.6257551",
            "room_id": "ace_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-SA-4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "source_doi_or_url": "https://doi.org/10.5281/zenodo.6257551",
            "room_id": "ace_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://huggingface.co/datasets/audioSP-UoY/narrowband-truncated-rirs",
            "room_id": "ace_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://www.openslr.org/28/",
            "room_id": "ace_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://doi.org/10.5281/zenodo.4040994",
            "room_id": "york_minster_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://doi.org/10.5281/zenodo.5150020",
            "room_id": "ely_cathedral_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://doi.org/10.14279/depositonce-6726.3",
            "room_id": "bras_01",
            "audio_sha256": "0" * 64,
        },
        {
            "source_corpus": "ieee_ace",
            "license_spdx": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_doi_or_url": "https://doi.org/10.5281/zenodo.17503961",
            "room_id": "synesthetic_01",
            "audio_sha256": "0" * 64,
        },
    ],
)
def test_blocked_sources_and_licenses_rejected(bad_row: dict[str, str]) -> None:
    assert len(BLOCKED_CORPORA) >= 17
    with pytest.raises(ValueError):
        assert_row_provenance_clean(bad_row)


def test_direct_arrival_does_not_crop_shadowed_distant_direct_sound() -> None:
    """Ensure distant hall RIRs where a later reflection exceeds direct peak keep the true direct arrival."""
    from openrir_ccby.iso3382 import find_direct_arrival

    sr = 48000
    h = np.zeros(int(2.0 * sr), dtype=np.float64)
    rng = np.random.default_rng(7)
    h += rng.normal(0.0, 1e-5, size=h.size)
    direct_idx = int(round(0.0583 * sr))  # 58.3 ms (20 m)
    refl_idx = int(round(0.1059 * sr))    # 105.9 ms stronger reflection
    h[direct_idx] = 0.35
    h[refl_idx] = 1.0

    pk, onset = find_direct_arrival(h, sr)
    assert abs(onset - direct_idx) <= 2, f"Missed shadowed direct arrival: onset={onset}, expected {direct_idx}"
    assert abs(pk - direct_idx) <= 240, f"direct_peak_idx jumped to reflection {pk} instead of {direct_idx}"


def test_convolve_aligned_zero_sample_shift() -> None:
    from openrir_ccby.convolve import convolve_aligned

    sr = 48000
    dry = np.zeros(4800, dtype=np.float64)
    impulse_pos = 1200
    dry[impulse_pos] = 1.0

    rir = np.zeros(4800, dtype=np.float64)
    rir_peak = 480  # 10 ms pre-delay
    rir[rir_peak] = 1.0
    rir[rir_peak + 240] = 0.25  # early reflection

    wet = convolve_aligned(dry, rir, direct_peak_idx=rir_peak, dry_sr=sr, rir_sr=sr)
    assert wet.shape == dry.shape
    assert int(np.argmax(np.abs(wet))) == impulse_pos


def test_room_disjoint_guard_detects_leakage() -> None:
    clean = {
        "train": [{"room_id": "r1"}, {"room_id": "r2"}],
        "val": [{"room_id": "r3"}],
        "test": [{"room_id": "r4"}],
    }
    res = verify_room_disjoint_splits(clean)
    assert res["train"] == {"r1", "r2"}

    leaky = {
        "train": [{"room_id": "r1"}, {"room_id": "r3"}],
        "val": [{"room_id": "r3"}],
        "test": [{"room_id": "r4"}],
    }
    with pytest.raises(ValueError, match="Room leakage"):
        verify_room_disjoint_splits(leaky)


def test_iso3382_analytical_exponential_decay() -> None:
    sr = 48000
    rt60_true = 1.20
    tau = rt60_true / (3.0 * math.log(10.0))  # amplitude time constant: exp(-t/tau) -> energy exp(-2t/tau) = -60 dB at rt60
    rng = np.random.default_rng(42)
    t = np.arange(int(3.0 * sr), dtype=np.float64) / sr
    noise = rng.standard_normal(t.size)
    h = np.zeros(int(3.01 * sr), dtype=np.float64)
    onset = 480  # 10 ms pre-delay
    h[onset : onset + t.size] = noise * np.exp(-t / tau)
    h[onset] = 1.5  # clear direct impulse

    m = compute_iso3382_metrics(h, sr)
    assert m.broadband.valid
    assert m.broadband.t30_s is not None and abs(m.broadband.t30_s - rt60_true) / rt60_true < 0.03
    assert m.broadband.t20_s is not None and abs(m.broadband.t20_s - rt60_true) / rt60_true < 0.03
    assert m.broadband.edt_s is not None and 0.5 < m.broadband.edt_s < 1.6
    assert 0.0 <= m.d50_pct <= 100.0
    assert m.c80_db > m.c50_db
    assert len(m.octaves) == len(OCTAVE_BANDS_HZ)


def test_ieee_ace_official_iso3382_oracle() -> None:
    if not (DEFAULT_ACE_CACHE / "Single").exists():
        pytest.skip(f"IEEE ACE cache not found at {DEFAULT_ACE_CACHE}")

    gt_map = _load_ace_crucif_ch1_gt(DEFAULT_ACE_CACHE)
    rir_wavs = sorted(
        p for p in (DEFAULT_ACE_CACHE / "Single").rglob("*.wav")
        if "rir" in p.name.lower() and "noise" not in p.name.lower()
    )
    assert len(rir_wavs) == 14

    t30_errs = []
    t20_errs = []
    drr_errs = []
    for p in rir_wavs:
        rel = p.relative_to(DEFAULT_ACE_CACHE)
        gt = gt_map[(rel.parts[1], int(rel.parts[2]))]
        w, sr = sf.read(p, dtype="float64")
        if w.ndim > 1:
            w = w[:, 0]
        m = compute_iso3382_metrics(w, sr)
        assert m.broadband.valid
        assert m.broadband.t30_s is not None and m.broadband.t20_s is not None
        t30_errs.append(abs(m.broadband.t30_s - gt["fb_t30_iso"]) / gt["fb_t30_iso"] * 100.0)
        t20_errs.append(abs(m.broadband.t20_s - gt["fb_t20_iso"]) / gt["fb_t20_iso"] * 100.0)
        drr_errs.append(abs(m.drr_8ms_db - gt["fb_drr"]))

    med_t30_pct = float(np.median(t30_errs))
    med_t20_pct = float(np.median(t20_errs))
    mae_drr_db = float(np.mean(drr_errs))
    assert med_t30_pct < 0.5, f"ACE T30 median rel err {med_t30_pct:.3f}% >= 0.5%"
    assert med_t20_pct < 0.5, f"ACE T20 median rel err {med_t20_pct:.3f}% >= 0.5%"
    assert mae_drr_db < 0.05, f"ACE DRR MAE {mae_drr_db:.4f} dB >= 0.05 dB"


def test_built_hf_parquet_dataset_integrity() -> None:
    data_dir = PROJ_ROOT / "dataset_v1" / "hf_dataset" / "data"
    if not data_dir.exists() or not list(data_dir.glob("*.parquet")):
        pytest.skip("Built HF Parquet not present yet")

    from datasets import load_dataset

    ds = load_dataset(
        "parquet",
        data_files={
            "train": str(data_dir / "train-*.parquet"),
            "val": str(data_dir / "val-*.parquet"),
            "test": str(data_dir / "test-*.parquet"),
        },
    )
    split_rows: dict[str, list[dict[str, object]]] = {}
    for split in ("train", "val", "test"):
        assert len(ds[split]) > 0
        # Verify HF datasets.Audio auto-decoding on first item
        sample_audio = ds[split][0]["audio"]
        assert sample_audio["sampling_rate"] == 48000
        assert isinstance(sample_audio["array"], np.ndarray) and sample_audio["array"].size >= 2400

        # Validate provenance and acoustic metrics across all rows without decoding every FLAC
        meta_table = ds[split].remove_columns(["audio"]).to_list()
        for row in meta_table:
            assert_row_provenance_clean(row)
            assert row["sr"] == 48000
            assert row["rt60_s"] is not None and 0.05 <= row["rt60_s"] <= 15.0
            assert row["drr_8ms_db"] is not None and math.isfinite(row["drr_8ms_db"])
            assert row["c50_db"] is not None and math.isfinite(row["c50_db"])
            assert row["c80_db"] is not None and math.isfinite(row["c80_db"])
            assert row["d50_pct"] is not None and 0.0 <= row["d50_pct"] <= 100.0
        split_rows[split] = meta_table

    rooms = verify_room_disjoint_splits(split_rows)
    total_rooms = sum(len(v) for v in rooms.values())
    assert total_rooms >= 100, f"Expected >=100 distinct physical room groups, got {total_rooms}"
    assert len(OCTAVE_BANDS_HZ) == 7
    # Ensure every Parquet shard stays strictly <= 250 MiB
    for pq_file in data_dir.glob("*.parquet"):
        assert pq_file.stat().st_size <= 250 * 1024 * 1024, f"Shard exceeds 250 MiB: {pq_file.name}"
    # Ensure v0.2 headline corpora are present and 16 kHz native RIRs mask 8000 Hz octave band cleanly
    present_corpora = {r["source_corpus"] for sp in ("train", "val", "test") for r in split_rows[sp]}
    for req_corpus in ("but_reverbdb", "arni_aalto", "meshrir", "homula_rir", "st_nicholas_chapel", "nbi_auditorium", "flair"):
        assert req_corpus in present_corpora, f"Missing expected v0.2 corpus: {req_corpus}"
    for sp in ("train", "val", "test"):
        for r in split_rows[sp]:
            if r["orig_sr"] <= 16000:
                assert r["rt60_8000hz_s"] is None, f"16 kHz native RIR {r['id']} should not populate 8000 Hz octave"
    # Ensure TU Ilmenau metadata typos (H1520a6, H2520) are canonicalized and never appear as separate rooms
    all_room_ids = set().union(*rooms.values())
    assert "tu_ilmenau_srir__h1520a6" not in all_room_ids
    assert "tu_ilmenau_srir__h2520" not in all_room_ids
    # Ensure overlapping Aalto Otakaari 5 / Acoustics Lab corpora are locked strictly in train
    for sp in ("val", "test"):
        for r in split_rows[sp]:
            assert r["source_corpus"] not in ("ok5_workspaces", "mrtd_coupled", "motus_aalto", "arni_aalto", "dechorate"), (
                f"Train-locked Aalto/variable-lab corpus {r['source_corpus']} leaked into {sp}"
            )
    # Ensure MOTUS uses raw mic capsules only (no spherical harmonics sh_rirs)
    for sp in ("train", "val", "test"):
        for r in split_rows[sp]:
            if r["source_corpus"] == "motus_aalto":
                assert "sh_rirs" not in r["source_file"]
    # Ensure all 14 IEEE ACE single-mic RIRs are preserved in test
    ace_test = [r for r in split_rows["test"] if r["source_corpus"] == "ieee_ace"]
    assert len(ace_test) == 14
    # Ensure verbatim MIT license notice for Aachen AIR is bundled in the repo
    mit_notice = PROJ_ROOT / "licenses" / "AACHEN_AIR_MIT_LICENSE.txt"
    assert mit_notice.exists() and "MIT License" in mit_notice.read_text(encoding="utf-8")


def test_openrir_sampler_zero_shift_and_same_room_drr_pairs() -> None:
    data_dir = PROJ_ROOT / "dataset_v1" / "hf_dataset" / "data"
    if not (data_dir / "test-00000-of-00001.parquet").is_file():
        pytest.skip("Built HF Parquet not present yet")

    from openrir_ccby import OpenRIRSampler

    sampler = OpenRIRSampler.from_local(data_dir, split="test", target_sr=16000)
    assert len(sampler) == 247

    rng = np.random.default_rng(123)
    near, far = sampler.sample_same_room_pair(min_drr_gap_db=4.0, rt60_range=(0.2, 2.0), rng=rng)
    assert near.room_id == far.room_id
    assert near.sr == 16000 and far.sr == 16000
    assert near.drr_8ms_db is not None and far.drr_8ms_db is not None
    assert (near.drr_8ms_db - far.drr_8ms_db) >= 4.0

    dry = np.zeros(3200, dtype=np.float32)
    dry[800] = 1.0
    wet, used = sampler.convolve(dry, sr=16000, rir=near)
    assert used.id == near.id
    assert wet.shape == dry.shape
    assert abs(int(np.argmax(np.abs(wet))) - 800) <= 1
