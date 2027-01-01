#!/usr/bin/env python3
"""Reproducible CPU-only benchmark for OpenRIR-CCBY PartitionedRIRBank and acoustic-twin matching."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from openrir_ccby import OpenRIRSampler, convolve_aligned
from scipy.fft import irfft, rfft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-utts", type=int, default=384)
    args = ap.parse_args()

    rng = np.random.default_rng(2027)
    dry_1 = (rng.standard_normal(48000) * 0.15).astype(np.float32)  # 3.0 s @ 16 kHz
    dry_b64 = (rng.standard_normal((64, 48000)) * 0.15).astype(np.float32)

    # --- 0. Measure bare 1-core SciPy PocketFFT rfft+irfft floor for (12, 8192) float32 ---
    fft_x = rng.standard_normal((12, 8192)).astype(np.float32)
    irfft(rfft(fft_x, axis=-1, workers=1), n=8192, axis=-1, workers=1)
    t0 = time.perf_counter()
    for _ in range(300):
        spec = rfft(fft_x, axis=-1, workers=1)
        irfft(spec, n=8192, axis=-1, workers=1)
    fft_floor_ms = (time.perf_counter() - t0) / 300.0 * 1e3
    fft_floor_ups = 1000.0 / fft_floor_ms

    # --- 1. Preload full 1,052-RIR 16 kHz UPOLA bank & verify exact memory + ALL-1,052 parity ---
    sampler = OpenRIRSampler.from_local(args.data_dir, split="train", target_sr=16000, seed=42)
    t_pre0 = time.perf_counter()
    sampler.preload(sr=16000)
    t_preload = time.perf_counter() - t_pre0
    bank_bytes = sampler.bank_memory_bytes(sr=16000)
    bank_mib = bank_bytes / (1024.0 * 1024.0)

    bank = sampler._get_bank(16000)
    rir_durs_s = np.array([bank.get_entry(i).n_samples / 16000.0 for i in range(len(sampler))], dtype=np.float64)
    pop_mean_dur_s = float(np.mean(rir_durs_s))

    max_err_all = 0.0
    all_errs: list[float] = []
    worst_id = ""
    for i in range(len(sampler)):
        wav16, pk16 = sampler._decode_raw(i, 16000)
        ref = convolve_aligned(dry_1, wav16, pk16, dry_sr=16000, rir_sr=16000)
        got, sample = sampler.convolve(dry_1, sr=16000, rir_idx=i)
        e = float(np.max(np.abs(got - ref)))
        all_errs.append(e)
        if e > max_err_all:
            max_err_all = e
            worst_id = sample.id
    median_err_all = float(np.median(all_errs))
    p99_err_all = float(np.percentile(all_errs, 99))

    # --- 2. Matched RIR index sets (eliminating length-draw confounds between baseline & UPOLA) ---
    n_utts = int(args.n_utts)
    n_batches = n_utts // 64
    eval_idxs = [int(i) for i in rng.integers(0, len(sampler), size=n_utts)]
    # Stratified 24-RIR subset spanning the exact population length distribution for same-room sweeps
    sorted_by_len = np.argsort(rir_durs_s)
    same_room_idxs = [int(sorted_by_len[p]) for p in np.linspace(0, len(sampler) - 1, 24, dtype=int)]
    eval_mean_dur_s = float(np.mean(rir_durs_s[eval_idxs]))
    same_room_mean_dur_s = float(np.mean(rir_durs_s[same_room_idxs]))

    # Baselines evaluated on the exact first 128 RIRs of eval_idxs (matched distribution)
    base_idxs = eval_idxs[:128]
    base_mean_dur_s = float(np.mean(rir_durs_s[base_idxs]))
    s_cold = OpenRIRSampler.from_local(args.data_dir, split="train", target_sr=None, max_waveform_cache=1)

    t0 = time.perf_counter()
    for i in base_idxs:
        wav, pk = s_cold._decode_raw(i, 48000)
        convolve_aligned(dry_1, wav, pk, dry_sr=16000, rir_sr=48000)
    dt_cold48 = time.perf_counter() - t0
    cold48_ups = len(base_idxs) / dt_cold48

    raw48_pairs = [s_cold._decode_raw(i, 48000) for i in base_idxs]
    t0 = time.perf_counter()
    for wav, pk in raw48_pairs:
        convolve_aligned(dry_1, wav, pk, dry_sr=16000, rir_sr=48000)
    dt_warm48 = time.perf_counter() - t0
    warm48_ups = len(raw48_pairs) / dt_warm48

    raw16_pairs = [s_cold._decode_raw(i, 16000) for i in base_idxs]
    t0 = time.perf_counter()
    for wav, pk in raw16_pairs:
        convolve_aligned(dry_1, wav, pk, dry_sr=16000, rir_sr=16000)
    dt_warm16 = time.perf_counter() - t0
    warm16_ups = len(raw16_pairs) / dt_warm16

    # --- 3. UPOLA throughput benchmarks (3-second 16 kHz utterances) ---
    out_1 = np.empty(48000, dtype=np.float32)
    out_b = np.empty((64, 48000), dtype=np.float32)
    # Warmup caches & worker pool
    sampler.convolve(dry_1, sr=16000, rir_idx=eval_idxs[0])
    sampler.convolve(dry_1, sr=16000, rt60_range=(0.2, 2.0))
    sampler.convolve_batch(dry_b64, sr=16000, rir_indices=eval_idxs[:64], workers=1, out=out_b)
    sampler.convolve_batch(dry_b64, sr=16000, rir_indices=eval_idxs[:64], workers=2, out=out_b)

    t0 = time.perf_counter()
    for i in eval_idxs:
        sampler.convolve(dry_1, sr=16000, rir_idx=i)
    one_call_ups = n_utts / (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for i in eval_idxs:
        sampler.convolve(dry_1, sr=16000, rir_idx=i, out=out_1)
    one_call_zc_ups = n_utts / (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for _ in range(n_utts):
        sampler.convolve(dry_1, sr=16000, rt60_range=(0.2, 2.0), out=out_1)
    one_call_filt_ups = n_utts / (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for k in range(n_batches):
        sampler.convolve_batch(dry_b64, sr=16000, rir_indices=eval_idxs[k * 64 : (k + 1) * 64], workers=1, out=out_b)
    batch_1c_ups = (n_batches * 64) / (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for k in range(n_batches):
        sampler.convolve_batch(dry_b64, sr=16000, rir_indices=eval_idxs[k * 64 : (k + 1) * 64], workers=2, out=out_b)
    batch_2c_ups = (n_batches * 64) / (time.perf_counter() - t0)

    t0 = time.perf_counter()
    for idx_sr in same_room_idxs:
        sampler.convolve_batch(dry_b64, sr=16000, rir_idx=idx_sr, workers=2, out=out_b)
    batch_2c_same_ups = (len(same_room_idxs) * 64) / (time.perf_counter() - t0)

    # Cold zero-decode acoustic-twin matching latency (1,000 queries on non-preloaded sampler)
    cold_match_s = OpenRIRSampler.from_local(args.data_dir, split="train", target_sr=16000)
    cold_match_s.match_acoustics(rt60_s=0.65, drr_db=3.5, c50_db=8.0, k=5, lazy_waveform=True)
    t0 = time.perf_counter()
    for _ in range(1000):
        cold_match_s.match_acoustics(rt60_s=0.65, drr_db=3.5, c50_db=8.0, k=5, lazy_waveform=True)
    match_us = (time.perf_counter() - t0) / 1000.0 * 1e6
    cold_match_bank_bytes = cold_match_s.bank_memory_bytes()

    sampler.close()
    s_cold.close()
    cold_match_s.close()

    result = {
        "env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "utterance_s": 3.0,
        "sample_rate_hz": 16000,
        "train_bank_rirs": len(sampler),
        "rir_duration_mean_s": {
            "population_1052": round(pop_mean_dur_s, 3),
            "baseline_128": round(base_mean_dur_s, 3),
            "eval_384": round(eval_mean_dur_s, 3),
            "same_room_stratified_24": round(same_room_mean_dur_s, 3),
        },
        "pocketfft_floor_12x8192_f32": {
            "latency_ms": round(fft_floor_ms, 3),
            "throughput_utt_per_s": round(fft_floor_ups, 1),
        },
        "bank_preload_s": round(t_preload, 3),
        "bank_memory_bytes": bank_bytes,
        "bank_memory_mib": round(bank_mib, 2),
        "parity_all_1052_train_rirs": {
            "median_max_abs_diff": float(f"{median_err_all:.3e}"),
            "p99_max_abs_diff": float(f"{p99_err_all:.3e}"),
            "worst_max_abs_diff": float(f"{max_err_all:.3e}"),
            "worst_rir_id": worst_id,
        },
        "throughput_utt_per_s": {
            "baseline_cold_48k_flac_resample_f64": round(cold48_ups, 1),
            "baseline_warm_48k_resample_f64": round(warm48_ups, 1),
            "baseline_warm_16k_f64_fftconvolve": round(warm16_ups, 1),
            "upola_single_call_1core": round(one_call_ups, 1),
            "upola_single_call_1core_zerocopy": round(one_call_zc_ups, 1),
            "upola_single_call_1core_filtered_rt60": round(one_call_filt_ups, 1),
            "upola_batch64_1core_zerocopy": round(batch_1c_ups, 1),
            "upola_batch64_2core_zerocopy": round(batch_2c_ups, 1),
            "upola_batch64_2core_same_room_stratified": round(batch_2c_same_ups, 1),
        },
        "speedup_vs_baseline": {
            "single_1core_vs_cold48k": round(one_call_zc_ups / cold48_ups, 2),
            "single_1core_vs_warm48k": round(one_call_zc_ups / warm48_ups, 2),
            "single_1core_vs_warm16k": round(one_call_zc_ups / warm16_ups, 2),
            "batch64_2core_vs_cold48k": round(batch_2c_ups / cold48_ups, 2),
            "batch64_2core_vs_warm48k": round(batch_2c_ups / warm48_ups, 2),
            "batch64_2core_vs_warm16k": round(batch_2c_ups / warm16_ups, 2),
            "batch64_2core_same_room_vs_cold48k": round(batch_2c_same_ups / cold48_ups, 2),
        },
        "match_acoustics_cold_latency_us": round(match_us, 1),
        "match_acoustics_cold_bank_bytes_after_1000_queries": cold_match_bank_bytes,
    }

    text = json.dumps(result, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
