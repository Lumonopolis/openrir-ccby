# OpenRIR-CCBY Benchmarks

CPU-only, pure NumPy/SciPy benchmarks for `OpenRIRSampler` and `PartitionedRIRBank`. Every number below is taken directly from [benchmarks/bench_results.json](benchmarks/bench_results.json).

## Environment & Reproduction

- **Hardware / OS:** Apple Silicon (`arm64`), `macOS-26.7.3-arm64-arm-64bit`, Python `3.12.12`
- **CPU limits:** `nice -n 10`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, GPU unused
- **Workload:** 3.0 s (`48,000` samples) 16 kHz utterances, `preserve_length=True`, `peak_dbfs=-1.0`, zero-sample direct-peak alignment against the full `1,052`-RIR `train` split (population mean RIR duration `1.514 s`; matched baseline draw `n=128` mean `1.532 s`; UPOLA eval draw `n=384` mean `1.492 s`; stratified same-room draw `n=24` mean `1.594 s`)
- **Bank layout (`PartitionedRIRBank`):** L1-resident Uniform Partitioned Overlap-Add (UPOLA), `block_size=4096` (`n_fft=8192`), `head_partitions=2` (`0..512 ms`) in exact `complex64`, tail partitions (`p >= 2`) in 64-float sub-band `int16` plus exact `float32` Nyquist bins

```bash
nice -n 10 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python benchmarks/bench_openrir.py \
  --data-dir dataset_v1/hf_dataset/data \
  --out-json benchmarks/bench_results.json
```

## Convolution Throughput (3.0 s @ 16 kHz)

| Path | Threads | Throughput (utt/s) | Latency (ms/utt) | vs Cold 48 kHz | vs Warm 48 kHz | vs Warm 16 kHz |
|---|---:|---:|---:|---:|---:|---:|
| Legacy `convolve_aligned` (cold 48 kHz FLAC + `resample_poly` + `f64` FFT) | 1 | 287.6 | 3.48 | 1.00× | — | — |
| Legacy `convolve_aligned` (warm 48 kHz RIR + `resample_poly` + `f64` FFT) | 1 | 379.4 | 2.64 | 1.32× | 1.00× | — |
| Legacy `convolve_aligned` (warm 16 kHz RIR + `f64` FFT) | 1 | 689.3 | 1.45 | 2.40× | 1.82× | 1.00× |
| `OpenRIRSampler.convolve` (UPOLA, allocating output) | 1 | 1,602.8 | 0.62 | 5.57× | 4.22× | 2.33× |
| `OpenRIRSampler.convolve` (UPOLA, zero-copy `out=`) | 1 | 1,609.1 | 0.62 | 5.59× | 4.24× | 2.33× |
| `OpenRIRSampler.convolve` (UPOLA, cached `rt60_range=(0.2, 2.0)`, `out=`) | 1 | 1,643.2 | 0.61 | 5.71× | 4.33× | 2.38× |
| `OpenRIRSampler.convolve_batch` (`B=64`, random RIRs, `out=`) | 1 | 1,611.0 | 0.62 | 5.60× | 4.25× | 2.34× |
| `OpenRIRSampler.convolve_batch` (`B=64`, random RIRs, `workers=2`, `out=`) | 2 | 2,854.0 | 0.35 | 9.92× | 7.52× | 4.14× |
| `OpenRIRSampler.convolve_batch` (`B=64`, stratified same-room sweep, `workers=2`, `out=`) | 2 | 2,718.3 | 0.37 | 9.45× | 7.16× | 3.94× |

**Scope & scaling notes:**
- Single-call timings reuse one `187.5 KiB` (`48,000 × 4 B`) utterance buffer; `convolve_batch` streams an `11.72 MiB` `(64, 48000)` `float32` tensor.
- Measured in the same run, bare 1-core SciPy PocketFFT `rfft + irfft` on `(12, 8192)` `float32` takes **`0.408 ms`** (**`2,449.6 utt/s`**) before complex multiply, overlap-add, or peak checks. `OpenRIRSampler.convolve` runs at `65.7%` of that bare FFT floor (`1,609.1 utt/s`, `5.59×` vs cold 48 kHz, `4.24×` vs warm 48 kHz), and 2-core `convolve_batch` reaches `2,854.0 utt/s` (`9.92×` vs cold 48 kHz, `7.52×` vs warm 48 kHz) under the `OMP_NUM_THREADS=2` benchmark cap. Throughput exceeds the `1,000 utt/s` 1-core target and scales across additional CPU cores via `workers=`.
- Cold zero-FLAC-decode acoustic-twin matching (`match_acoustics(rt60_s=0.65, drr_db=3.5, c50_db=8.0, k=5, lazy_waveform=True)` on a non-preloaded sampler): **`65.1 µs`** per query (`0` bytes decoded in bank after 1,000 queries).

## Memory Footprint & Numerical Parity (All 1,052 Train RIRs)

| Metric | Measured | Gate |
|---|---:|---:|
| Full `1,052`-RIR 16 kHz UPOLA bank RAM (`bank_memory_bytes()`) | **138.15 MiB** (`144,858,604 B`) | `<= 150 MiB` |
| Full `1,052`-RIR 16 kHz preload wall time | **2.63 s** | — |
| Parity vs exact `float64` `convolve_aligned` (median max abs diff, `n=1,052`) | **`2.98e-7`** | `<= 1e-5` |
| Parity vs exact `float64` `convolve_aligned` (p99 max abs diff, `n=1,052`) | **`5.49e-6`** | `<= 1e-5` |
| Parity vs exact `float64` `convolve_aligned` (worst across all `1,052` RIRs) | **`6.96e-6`** (`churchir__churchir_sanctuary__0014`) | `<= 1e-5` |
| Direct-peak alignment error | **0 samples** | `0` |
