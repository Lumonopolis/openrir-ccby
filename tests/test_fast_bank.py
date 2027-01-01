"""Tests for PartitionedRIRBank, OpenRIRSampler fast/batch augmentation, acoustic-twin matching, and SNR noise."""

from __future__ import annotations

import io
import math
import os
import typing
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
from openrir_ccby import (
    OpenRIRSampler,
    PartitionedRIRBank,
    RirSample,
    convolve_aligned,
    mix_diffuse_noise,
)
from openrir_ccby.fast_bank import _active_speech_rms

PROJ_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE_DATA_DIRS = (
    Path(os.environ["OPENRIR_DATA_DIR"]) if "OPENRIR_DATA_DIR" in os.environ else None,
    PROJ_ROOT / "dataset_v1" / "hf_dataset" / "data",
)


def _find_data_dir() -> Path | None:
    for cand in _CANDIDATE_DATA_DIRS:
        if cand is not None and (cand / "train-00000-of-00001.parquet").is_file():
            return cand
    return None


def _make_synthetic_rir(sr: int = 16000, duration_s: float = 2.4, rt60_s: float = 0.9, peak_idx: int = 160, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = round(duration_s * sr)
    h = np.zeros(n, dtype=np.float32)
    tau = rt60_s / (3.0 * math.log(10.0))
    t = np.arange(n - peak_idx, dtype=np.float64) / sr
    h[peak_idx:] = (rng.standard_normal(t.size) * np.exp(-t / tau) * 0.12).astype(np.float32)
    h[peak_idx] = 1.0
    return h


def test_partitioned_bank_exact_parity_zero_shift_and_zerocopy() -> None:
    sr = 16000
    rirs = [
        (_make_synthetic_rir(sr, duration_s=0.4, rt60_s=0.25, peak_idx=160, seed=1), 160),
        (_make_synthetic_rir(sr, duration_s=2.8, rt60_s=1.20, peak_idx=173, seed=2), 173),
        (_make_synthetic_rir(sr, duration_s=6.5, rt60_s=3.50, peak_idx=211, seed=3), 211),
    ]
    bank = PartitionedRIRBank(len(rirs), sr=sr, loader=lambda i: rirs[i])

    # 1. Exact 0-sample direct-peak alignment on impulse
    imp = np.zeros(4096, dtype=np.float32)
    imp[1200] = 1.0
    for idx in range(len(rirs)):
        wet_imp = bank.convolve_one(imp, idx)
        assert wet_imp.shape == (4096,)
        assert int(np.argmax(np.abs(wet_imp))) == 1200

    # 2. Exact <= 1e-5 parity vs float64 convolve_aligned across lengths, stereo, preserve_length, and peak_dbfs
    rng = np.random.default_rng(19)
    for n_x in (1500, 4096, 48000, 96000):
        dry = (rng.standard_normal(n_x) * 0.15).astype(np.float32)
        for idx, (h, pk) in enumerate(rirs):
            for preserve in (True, False):
                for peak_db in (-1.0, None):
                    ref = convolve_aligned(dry, h, pk, dry_sr=sr, rir_sr=sr, preserve_length=preserve, peak_dbfs=peak_db)
                    got = bank.convolve_one(dry, idx, preserve_length=preserve, peak_dbfs=peak_db)
                    assert got.shape == ref.shape
                    err = float(np.max(np.abs(got - ref)))
                    assert err <= 1e-5, f"Parity diff {err:.2e} > 1e-5 (n_x={n_x}, idx={idx}, preserve={preserve}, peak={peak_db})"

    # Stereo downmix parity
    stereo = (rng.standard_normal((16000, 2)) * 0.15).astype(np.float32)
    ref_st = convolve_aligned(stereo, rirs[1][0], rirs[1][1], dry_sr=sr, rir_sr=sr)
    got_st = bank.convolve_one(stereo, 1)
    assert float(np.max(np.abs(got_st - ref_st))) <= 1e-5

    # Zero-copy output buffer hook (single & batch) + multi-worker parity
    out_single = np.empty(48000, dtype=np.float32)
    dry_1 = (rng.standard_normal(48000) * 0.15).astype(np.float32)
    ret_single = bank.convolve_one(dry_1, 2, out=out_single)
    assert ret_single is out_single
    ref_1 = convolve_aligned(dry_1, rirs[2][0], rirs[2][1], dry_sr=sr, rir_sr=sr)
    assert float(np.max(np.abs(out_single - ref_1))) <= 1e-5

    dry_batch = (rng.standard_normal((8, 48000)) * 0.15).astype(np.float32)
    b_idxs = [0, 1, 2, 0, 2, 1, 2, 0]
    out_b1 = np.empty((8, 48000), dtype=np.float32)
    out_b2 = np.empty((8, 48000), dtype=np.float32)
    ret_b1 = bank.convolve_batch(dry_batch, b_idxs, workers=1, out=out_b1)
    ret_b2 = bank.convolve_batch(dry_batch, b_idxs, workers=2, out=out_b2)
    assert ret_b1 is out_b1 and ret_b2 is out_b2
    assert float(np.max(np.abs(out_b1 - out_b2))) == 0.0

    # Regression checks: tail_s dtype == float32 (NumPy 1.26 safety), reconstruct_waveform, subnormal int16 clip, invalid args
    entry2 = bank.get_entry(2)
    assert entry2.tail_s is not None and entry2.tail_s.dtype == np.float32
    rec_h, rec_pk = bank.reconstruct_waveform(2)
    assert rec_pk == rirs[2][1] and rec_h.shape == rirs[2][0].shape
    ref_norm = rirs[2][0].astype(np.float64)
    ref_norm = (ref_norm / np.sqrt(np.sum(ref_norm**2))).astype(np.float32)
    assert float(np.max(np.abs(rec_h - ref_norm))) <= 1e-4

    # Subnormal tail sample must not wrap int16
    sub_rir = np.zeros(4096 * 4, dtype=np.float32)
    sub_rir[100] = 1.0
    sub_rir[4096 * 3] = np.float32(6e-41)
    sub_bank = PartitionedRIRBank(1, sr=sr, loader=lambda _: (sub_rir, 100))
    sub_e = sub_bank.get_entry(0)
    assert sub_e.tail_s is not None and sub_e.tail_s.dtype == np.float32
    assert sub_e.tail_q is not None and int(np.max(np.abs(sub_e.tail_q))) <= 32767
    sub_bank.close()

    with pytest.raises(ValueError, match="block_size"):
        PartitionedRIRBank(1, sr=sr, loader=lambda _: rirs[0], block_size=0)
    with pytest.raises(ValueError, match="n_items"):
        PartitionedRIRBank(-1, sr=sr, loader=lambda _: rirs[0])

    # Variable-length sequence batch with workers=2 & out rejection
    var_list = [dry_1[:4000], dry_1[:12000], dry_1[:24000], dry_1[:48000]]
    res_seq1 = bank.convolve_batch(var_list, [0, 1, 2, 1], workers=1)
    res_seq2 = bank.convolve_batch(var_list, [0, 1, 2, 1], workers=2)
    assert isinstance(res_seq1, list) and isinstance(res_seq2, list)
    assert all(np.array_equal(a, b) for a, b in zip(res_seq1, res_seq2, strict=True))
    with pytest.raises(ValueError, match="2D"):
        bank.convolve_batch(var_list, [0, 1, 2, 1], out=out_b1)
    bank.close()


def test_mix_diffuse_noise_snr_calibration_and_determinism() -> None:
    sr = 16000
    rng = np.random.default_rng(7)
    # Speech-like signal with 0.5 s silence + 2.0 s active speech + 0.5 s silence
    wet = np.zeros(48000, dtype=np.float32)
    wet[8000:40000] = (rng.standard_normal(32000) * 0.1).astype(np.float32)
    sig_rms = _active_speech_rms(wet, sr)

    for color in ("pink", "white", "brown"):
        for target_snr in (0.0, 10.0, 20.0):
            m1 = mix_diffuse_noise(wet, target_snr, sr=sr, noise_color=color, rng=np.random.default_rng(42))
            m2 = mix_diffuse_noise(wet, target_snr, sr=sr, noise_color=color, rng=np.random.default_rng(42))
            assert np.array_equal(m1, m2)
            added = m1 - wet
            noise_rms = float(math.sqrt(float(np.mean(added.astype(np.float64) ** 2))))
            measured_snr = 20.0 * math.log10(sig_rms / noise_rms)
            assert abs(measured_snr - target_snr) < 0.05, f"color={color} expected {target_snr} dB, got {measured_snr:.3f} dB"

    # Custom diffuse noise bed shorter, equal, and longer than target audio + reversed SNR tuple + 2D downmix
    for bed_len in (5000, 48000, 72000):
        bed = (rng.standard_normal(bed_len) * 0.05).astype(np.float32)
        mc = mix_diffuse_noise(wet, (15.0, 12.0), sr=sr, diffuse_noise=bed, rng=np.random.default_rng(9))
        assert mc.shape == wet.shape
        added_c = mc - wet
        meas_c = 20.0 * math.log10(sig_rms / float(math.sqrt(float(np.mean(added_c.astype(np.float64) ** 2)))))
        assert 11.95 <= meas_c <= 15.05

    # Stereo wet & stereo diffuse bed downmix (must preserve frame length, not double length)
    stereo_wet = np.stack([wet, wet], axis=-1)
    stereo_bed = np.stack([rng.standard_normal(10000).astype(np.float32)] * 2, axis=-1)
    m_st = mix_diffuse_noise(stereo_wet, 10.0, sr=sr, diffuse_noise=stereo_bed, rng=np.random.default_rng(5))
    assert m_st.shape == (48000,)

    # Zero-energy noise bed leaves wet unchanged; empty bed or bad snr tuple raises ValueError
    assert np.array_equal(mix_diffuse_noise(wet, 10.0, sr=sr, diffuse_noise=np.zeros(1000, dtype=np.float32)), wet)
    with pytest.raises(ValueError, match="non-empty"):
        mix_diffuse_noise(wet, 10.0, sr=sr, diffuse_noise=np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError, match="length 2"):
        mix_diffuse_noise(wet, (10.0,), sr=sr)  # type: ignore[arg-type]


def test_sampler_preserves_zero_direct_peak_and_readonly_waveform(tmp_path: Path) -> None:
    wav = np.zeros(4800, dtype=np.float32)
    wav[0] = 0.85
    wav[120:2400] = 0.02
    buf = io.BytesIO()
    sf.write(buf, wav, 48000, format="FLAC", subtype="PCM_24")
    row = {
        "id": "synth__room_0__0",
        "split": "train",
        "audio": {"bytes": buf.getvalue(), "path": "r0.flac"},
        "source_corpus": "ok5_workspaces",
        "license_spdx": "CC-BY-4.0",
        "space_family": "workplaces",
        "room_id": "synth__room_0",
        "direct_peak_idx": 0,
        "rt60_s": 0.6,
        "drr_8ms_db": 4.0,
        "c50_db": 9.0,
    }
    zero_pq = tmp_path / "zero_peak.parquet"
    pq.write_table(pa.Table.from_pylist([row]), zero_pq)
    with OpenRIRSampler(zero_pq, target_sr=48000) as zs:
        sample0 = zs._decode(0)
        assert sample0.direct_peak_idx == 0
        assert not sample0.waveform.flags.writeable


def test_sampler_real_parquet_fast_bank_ram_matching_and_seeding() -> None:
    data_dir = _find_data_dir()
    if data_dir is None:
        pytest.skip("Built OpenRIR-CCBY Parquet not present locally")

    train_s = OpenRIRSampler.from_local(data_dir, split="train", target_sr=16000, seed=1234)
    test_s = OpenRIRSampler.from_local(data_dir, split="test", target_sr=16000, seed=1234)
    assert len(train_s) == 1052 and len(test_s) == 247

    # 1. Preload all 1,052 train RIRs @ 16 kHz and verify strict <= 150 MiB RAM cap
    train_s.preload(sr=16000)
    bank_mib = train_s.bank_memory_bytes(sr=16000) / (1024.0 * 1024.0)
    assert bank_mib <= 150.0, f"Full 1,052-RIR 16 kHz bank exceeded 150 MiB: {bank_mib:.2f} MiB"

    # 2. Verify <= 1e-5 max abs diff against exact float64 convolve_aligned across 25 diverse RIRs (incl. longest)
    rng = np.random.default_rng(99)
    dry = (rng.standard_normal(48000) * 0.15).astype(np.float32)
    bank = train_s._get_bank(16000)
    lengths = [bank.get_entry(i).n_samples for i in range(len(train_s))]
    check_idxs = list(np.argsort(lengths)[-10:]) + [int(i) for i in rng.integers(0, len(train_s), size=15)]
    max_err = 0.0
    for idx in check_idxs:
        raw_sample = train_s._decode(idx, out_sr=16000)
        ref = convolve_aligned(dry, raw_sample.waveform, raw_sample.direct_peak_idx, dry_sr=16000, rir_sr=16000)
        got, used = train_s.convolve(dry, sr=16000, rir_idx=idx)
        assert used.id == raw_sample.id
        err = float(np.max(np.abs(got - ref)))
        max_err = max(max_err, err)
    assert max_err <= 1e-5, f"Worst real-RIR max abs diff {max_err:.2e} > 1e-5"

    # 3. Deterministic split-salted seeding & SNR batch reproducibility
    dry_b = (rng.standard_normal((8, 48000)) * 0.15).astype(np.float32)
    w1, s1 = train_s.convolve_batch(dry_b, sr=16000, seed=77, snr_db=(5.0, 15.0), workers=2)
    w2, s2 = train_s.convolve_batch(dry_b, sr=16000, seed=77, snr_db=(5.0, 15.0), workers=1)
    assert isinstance(w1, np.ndarray) and isinstance(w2, np.ndarray)
    assert [s.id for s in s1] == [s.id for s in s2]
    assert np.array_equal(w1, w2)

    # Same seed on train vs test uses split-salted RNG (distinct RIR draws)
    _, ts1 = test_s.convolve(dry, sr=16000, seed=77)
    _, tr1 = train_s.convolve(dry, sr=16000, seed=77)
    assert ts1.room_id != tr1.room_id

    # 4. Acoustic-twin matching (exact self-match + multi-metric query + room exclusion)
    target = test_s._decode(0, out_sr=16000)
    self_hits = test_s.match_acoustics(
        rt60_s=target.rt60_s,
        drr_db=target.drr_8ms_db,
        c50_db=target.c50_db,
        k=5,
        lazy_waveform=True,
    )
    assert len(self_hits) == 5
    assert self_hits[0].sample.id == target.id
    assert self_hits[0].distance < 1e-12
    assert all(self_hits[i].distance <= self_hits[i + 1].distance + 1e-12 for i in range(4))

    excl_hits = train_s.match_acoustics(
        rt60_s=0.65,
        drr_db=4.0,
        c50_db=8.0,
        space_family="workplaces",
        exclude_rooms={self_hits[0].sample.room_id},
        k=5,
    )
    assert len(excl_hits) == 5
    assert all(m.sample.space_family == "workplaces" for m in excl_hits)

    # 5. Same-room batch broadcast (rir_idx=...) exact match vs per-item convolve_one
    w_same1, s_same1 = train_s.convolve_batch(dry_b, sr=16000, rir_idx=12, workers=1)
    w_same2, s_same2 = train_s.convolve_batch(dry_b, sr=16000, rir_idx=12, workers=2)
    assert isinstance(w_same1, np.ndarray) and isinstance(w_same2, np.ndarray)
    assert np.array_equal(w_same1, w_same2)
    assert len({s.id for s in s_same1}) == 1 and len({s.id for s in s_same2}) == 1
    w_ref_item, _ = train_s.convolve(dry_b[0], sr=16000, rir_idx=12)
    assert np.array_equal(w_same1[0], w_ref_item)

    # 6. Regression checks: cold lazy match_acoustics does 0 FLAC decodes, native_sr preserved, NaN/neg-weights rejected
    cold_s = OpenRIRSampler.from_local(data_dir, split="test", target_sr=None)
    cold_hits = cold_s.match_acoustics(rt60_s=0.65, drr_db=4.0, c50_db=8.0, k=3, lazy_waveform=True)
    assert len(cold_hits) == 3
    assert cold_s.bank_memory_bytes() == 0
    assert all(m.sample.sr == 48000 for m in cold_hits)
    with pytest.raises(ValueError, match="finite"):
        cold_s.match_acoustics(rt60_s=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        cold_s.match_acoustics(drr_db=float("inf"))
    with pytest.raises(ValueError, match="weights"):
        cold_s.match_acoustics(rt60_s=0.5, weights=(-1.0, 1.0, 1.0))

    # Typing compatibility + selector conflict + empty dry + external RirSample fallback
    hints = typing.get_type_hints(OpenRIRSampler.__enter__)
    assert hints["return"] is OpenRIRSampler
    with pytest.raises(ValueError, match="at most one"):
        train_s.convolve(dry, sr=16000, rir=target, rir_idx=0)
    with pytest.raises(ValueError, match="at most one"):
        train_s.convolve_batch(dry_b, sr=16000, rir=target, rir_idx=0)
    ext_rir = RirSample(
        id="external__custom__0",
        room_id="external_room",
        source_corpus="custom",
        license_spdx="CC-BY-4.0",
        space_family="custom",
        rt60_s=0.5,
        drr_8ms_db=5.0,
        c50_db=10.0,
        sr=16000,
        direct_peak_idx=160,
        waveform=_make_synthetic_rir(16000, duration_s=0.5, rt60_s=0.4, peak_idx=160, seed=5),
    )
    empty_wet, _ = train_s.convolve(np.zeros(0, dtype=np.float32), sr=16000, rir=ext_rir)
    assert empty_wet.size == 0
    with pytest.raises(ValueError, match="preserve_length"):
        train_s.convolve_batch(dry_b, sr=16000, rir=ext_rir, preserve_length=False)
    cold_s.close()
    train_s.close()
    test_s.close()
