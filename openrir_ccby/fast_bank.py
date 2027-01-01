"""Compact float32/sub-band-int16 Uniform Partitioned Overlap-Add (UPOLA) RIR bank and SNR-calibrated diffuse noise mixer."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.fft import irfft, rfft

NoiseColor = Literal["pink", "white", "brown"]
_SUBBAND_GROUP = 64


@dataclass(frozen=True, slots=True)
class _PartitionedEntry:
    head_c64: np.ndarray      # [hl, B + 1] complex64 (exact early reflections)
    tail_q: np.ndarray | None # [m_p, 2*B // 64, 64] int16 (late decaying tail)
    tail_s: np.ndarray | None # [m_p, 2*B // 64, 1] float32 per-64-float scale
    tail_nyq: np.ndarray | None  # [m_p] float32 Nyquist real bin
    peak_idx: int
    n_samples: int

    @property
    def nbytes(self) -> int:
        total = int(self.head_c64.nbytes)
        if self.tail_q is not None:
            total += int(self.tail_q.nbytes)
        if self.tail_s is not None:
            total += int(self.tail_s.nbytes)
        if self.tail_nyq is not None:
            total += int(self.tail_nyq.nbytes)
        return total


def _encode_partitioned_rir(
    wav: np.ndarray,
    peak_idx: int,
    block_size: int,
    head_partitions: int,
) -> _PartitionedEntry:
    h64 = np.asarray(wav, dtype=np.float64).reshape(-1)
    energy = float(np.sqrt(np.sum(h64 * h64)))
    if energy > 1e-12:
        h64 = h64 / energy
    h = h64.astype(np.float32, copy=False)
    n_samples = int(h.size)
    if n_samples == 0:
        h = np.zeros(1, dtype=np.float32)
        n_samples = 1
    pk = max(0, min(int(peak_idx), n_samples - 1))

    n_fft = 2 * block_size
    n_sub = (2 * block_size) // _SUBBAND_GROUP
    n_p = max(1, (n_samples + block_size - 1) // block_size)
    pad = np.zeros((n_p, n_fft), dtype=np.float32)
    full = n_samples // block_size
    if full:
        pad[:full, :block_size] = h[: full * block_size].reshape(full, block_size)
    rem = n_samples - full * block_size
    if rem:
        pad[full, :rem] = h[full * block_size :]

    H = rfft(pad, axis=-1, workers=1, overwrite_x=True).astype(np.complex64, copy=False)
    hl = min(n_p, head_partitions)
    head_c64 = np.ascontiguousarray(H[:hl])

    m_p = n_p - hl
    if m_p > 0:
        ri_g = H[hl:, :block_size].view(np.float32).reshape(m_p, n_sub, _SUBBAND_GROUP)
        sc = (np.max(np.abs(ri_g), axis=-1, keepdims=True) / np.float32(32767.0)).astype(np.float32, copy=False)
        sc = np.where(sc > 0.0, sc, np.float32(1.0)).astype(np.float32, copy=False)
        tail_q = np.ascontiguousarray(np.clip(np.rint(ri_g / sc), -32767, 32767).astype(np.int16))
        tail_s = np.ascontiguousarray(sc)
        tail_nyq = np.ascontiguousarray(H[hl:, block_size].real.astype(np.float32))
    else:
        tail_q = None
        tail_s = None
        tail_nyq = None

    return _PartitionedEntry(
        head_c64=head_c64,
        tail_q=tail_q,
        tail_s=tail_s,
        tail_nyq=tail_nyq,
        peak_idx=pk,
        n_samples=n_samples,
    )


def _active_speech_rms(sig: np.ndarray, sr: int) -> float:
    """Compute active-frame RMS (frames >= -40 dB below peak 20 ms frame), falling back to full RMS."""
    x = np.asarray(sig, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return 0.0
    frame_len = max(1, round(0.020 * sr))
    n_frames = x.size // frame_len
    if n_frames >= 2:
        frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        fe = np.mean(frames.astype(np.float64) ** 2, axis=1)
        peak_e = float(np.max(fe))
        if peak_e > 1e-24:
            active = fe >= peak_e * 1e-4  # -40 dB power threshold
            if np.any(active):
                return float(math.sqrt(float(np.mean(fe[active]))))
    return float(math.sqrt(float(np.mean(x.astype(np.float64) ** 2))))


def _generate_colored_noise(
    n_samples: int,
    *,
    sr: int,
    color: NoiseColor,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate unit-RMS deterministic white, pink (1/f), or brown (1/f^2) diffuse noise."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    white = rng.standard_normal(n_samples).astype(np.float32)
    if color == "white":
        noise = white
    elif color in ("pink", "brown"):
        spec = rfft(white, workers=1)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sr))
        alpha = 0.5 if color == "pink" else 1.0
        scale = np.zeros_like(freqs, dtype=np.float32)
        pos = freqs > 0.0
        scale[pos] = np.power(freqs[pos], -alpha).astype(np.float32)
        spec *= scale
        spec[0] = 0.0
        noise = irfft(spec, n=n_samples, workers=1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unsupported noise_color {color!r}; expected 'pink', 'white', or 'brown'.")

    noise = noise - float(np.mean(noise))
    rms = float(math.sqrt(float(np.mean(noise.astype(np.float64) ** 2))))
    if rms > 1e-12:
        noise = (noise / rms).astype(np.float32, copy=False)
    return noise


def mix_diffuse_noise(
    wet: np.ndarray,
    snr_db: float | tuple[float, float],
    *,
    sr: int = 16000,
    noise_color: NoiseColor = "pink",
    diffuse_noise: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix SNR-calibrated diffuse noise into reverberated speech using active-frame RMS."""
    gen = rng if rng is not None else np.random.default_rng()
    if isinstance(snr_db, (tuple, list)):
        if len(snr_db) != 2:
            raise ValueError(f"snr_db range must have length 2, got {len(snr_db)}")
        lo, hi = float(snr_db[0]), float(snr_db[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"snr_db range endpoints must be finite, got {snr_db!r}")
        if lo > hi:
            lo, hi = hi, lo
        target_snr = float(gen.uniform(lo, hi))
    else:
        target_snr = float(snr_db)
        if not math.isfinite(target_snr):
            raise ValueError(f"snr_db must be finite, got {snr_db!r}")

    x = np.asarray(wet, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=-1, dtype=np.float32).reshape(-1)
    else:
        x = x.reshape(-1)
    n_samples = x.size
    if n_samples == 0:
        return x.copy()
    sig_rms = _active_speech_rms(x, sr)
    if sig_rms <= 1e-12:
        return x.copy()

    if diffuse_noise is not None:
        bed = np.asarray(diffuse_noise, dtype=np.float32)
        if bed.ndim > 1:
            bed = np.mean(bed, axis=-1, dtype=np.float32).reshape(-1)
        else:
            bed = bed.reshape(-1)
        if bed.size == 0:
            raise ValueError("diffuse_noise must be non-empty.")
        if bed.size >= n_samples:
            max_off = bed.size - n_samples
            off = int(gen.integers(0, max_off + 1)) if max_off > 0 else 0
            noise = bed[off : off + n_samples].copy()
        else:
            reps = (n_samples + bed.size - 1) // bed.size + 1
            tiled = np.tile(bed, reps)
            off = int(gen.integers(0, bed.size))
            noise = tiled[off : off + n_samples].copy()
        n_rms = float(math.sqrt(float(np.mean(noise.astype(np.float64) ** 2))))
        if n_rms <= 1e-12:
            return x.copy()
        noise = (noise / n_rms).astype(np.float32, copy=False)
    else:
        noise = _generate_colored_noise(n_samples, sr=sr, color=noise_color, rng=gen)

    gain = float(sig_rms * (10.0 ** (-target_snr / 20.0)))
    return (x + noise * gain).astype(np.float32, copy=False)


class PartitionedRIRBank:
    """Lazily populated L1-cache-resident UPOLA RIR convolution bank (pure NumPy/SciPy)."""

    def __init__(
        self,
        n_items: int,
        sr: int,
        loader: Callable[[int], tuple[np.ndarray, int]],
        *,
        block_size: int | None = None,
        head_partitions: int = 2,
    ) -> None:
        self.n_items = int(n_items)
        if self.n_items < 0:
            raise ValueError(f"n_items must be >= 0, got {self.n_items}")
        self.sr = int(sr)
        self.block_size = int(block_size if block_size is not None else (4096 if self.sr <= 24000 else 8192))
        if self.block_size <= 0 or (2 * self.block_size) % _SUBBAND_GROUP != 0:
            raise ValueError(f"block_size must be > 0 and 2 * block_size divisible by {_SUBBAND_GROUP}, got {self.block_size}")
        self.n_fft = 2 * self.block_size
        self.n_bins = self.block_size + 1
        self.head_partitions = max(1, int(head_partitions))
        self._loader = loader
        self._entries: list[_PartitionedEntry | None] = [None] * self.n_items
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._pools: dict[int, ThreadPoolExecutor] = {}

    def get_entry(self, idx: int) -> _PartitionedEntry:
        entry = self._entries[idx]
        if entry is not None:
            return entry
        wav, pk = self._loader(idx)
        encoded = _encode_partitioned_rir(wav, pk, self.block_size, self.head_partitions)
        with self._lock:
            existing = self._entries[idx]
            if existing is None:
                self._entries[idx] = encoded
                return encoded
            return existing

    def preload(self, indices: Sequence[int] | None = None) -> int:
        """Populate cached partitioned RFFT entries for all (or selected) RIRs."""
        targets = range(self.n_items) if indices is None else indices
        loaded = 0
        for idx in targets:
            i = int(idx)
            if self._entries[i] is None:
                self.get_entry(i)
                loaded += 1
        return loaded

    def cached_count(self) -> int:
        return sum(1 for e in self._entries if e is not None)

    def memory_bytes(self) -> int:
        return sum(e.nbytes for e in self._entries if e is not None)

    def reconstruct_waveform(self, idx: int) -> tuple[np.ndarray, int]:
        """Reconstruct energy-normalized float32 waveform from cached partitioned spectra."""
        entry = self.get_entry(idx)
        B = self.block_size
        hl = entry.head_c64.shape[0]
        m_p = 0 if entry.tail_q is None else entry.tail_q.shape[0]
        n_p = hl + m_p
        out = np.empty(n_p * B, dtype=np.float32)

        y_head = irfft(entry.head_c64, n=self.n_fft, axis=-1, workers=1)
        out[: hl * B] = y_head[:, :B].ravel()
        if m_p > 0 and entry.tail_q is not None and entry.tail_s is not None and entry.tail_nyq is not None:
            Ht = np.empty((m_p, self.n_bins), dtype=np.complex64)
            Ht[:, :B] = (entry.tail_q.astype(np.float32) * entry.tail_s).reshape(m_p, 2 * B).view(np.complex64)
            Ht[:, B] = entry.tail_nyq
            y_tail = irfft(Ht, n=self.n_fft, axis=-1, workers=1, overwrite_x=True)
            out[hl * B :] = y_tail[:, :B].ravel()
        return out[: entry.n_samples].copy(), entry.peak_idx

    def _scratch(self, n_x: int, n_y: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        B = self.block_size
        x_pad = getattr(self._tls, "x_pad", None)
        if x_pad is None or x_pad.shape[0] < n_x:
            x_pad = np.empty((n_x, self.n_fft), dtype=np.float32)
            self._tls.x_pad = x_pad
        y_buf = getattr(self._tls, "y_buf", None)
        if y_buf is None or y_buf.shape[0] < n_y:
            y_buf = np.empty((n_y, self.n_bins), dtype=np.complex64)
            self._tls.y_buf = y_buf
        tmp_c = getattr(self._tls, "tmp_c", None)
        if tmp_c is None or tmp_c.shape[0] < n_x:
            tmp_c = np.empty((n_x, self.n_bins), dtype=np.complex64)
            self._tls.tmp_c = tmp_c
        out_len = (n_y + 1) * B
        out_buf = getattr(self._tls, "out_buf", None)
        if out_buf is None or out_buf.size < out_len:
            out_buf = np.empty(out_len, dtype=np.float32)
            self._tls.out_buf = out_buf
        return x_pad[:n_x], y_buf[:n_y], tmp_c[:n_x], out_buf[:out_len]

    def _dequant_tail(self, entry: _PartitionedEntry, m_p: int) -> tuple[np.ndarray, np.ndarray]:
        assert entry.tail_q is not None and entry.tail_s is not None and entry.tail_nyq is not None
        B = self.block_size
        Ht = (entry.tail_q[:m_p].astype(np.float32) * entry.tail_s[:m_p]).reshape(m_p, 2 * B).view(np.complex64)
        return Ht, entry.tail_nyq[:m_p]

    def convolve_one(
        self,
        dry_wav: np.ndarray,
        idx: int,
        *,
        preserve_length: bool = True,
        peak_dbfs: float | None = -1.0,
        snr_db: float | tuple[float, float] | None = None,
        noise_color: NoiseColor = "pink",
        diffuse_noise: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        out: np.ndarray | None = None,
        _predequant: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Zero-shift convolve one 1D (or multichannel downmixed) utterance against cached RIR `idx`."""
        x = np.asarray(dry_wav, dtype=np.float32)
        if x.ndim > 1:
            x = np.mean(x, axis=-1, dtype=np.float32)
        else:
            x = x.reshape(-1)

        n_x_samples = int(x.size)
        if n_x_samples == 0:
            res = np.zeros(0, dtype=np.float32)
            if out is not None:
                if out.shape != (0,) or out.dtype != np.float32:
                    raise ValueError(f"out buffer must have shape (0,) and dtype float32, got {out.shape}/{out.dtype}")
                out[...] = res
                return out
            return res

        entry = self.get_entry(idx)
        B = self.block_size
        n_fft = self.n_fft
        pk = entry.peak_idx
        n_x = (n_x_samples + B - 1) // B
        hl = entry.head_c64.shape[0]
        m_p_total = 0 if entry.tail_q is None else entry.tail_q.shape[0]
        n_h = hl + m_p_total

        full_len = n_x_samples + entry.n_samples - 1
        start = max(0, min(pk, max(0, full_len - 1)))
        target_end = start + n_x_samples if preserve_length else full_len
        n_y = min(n_x + n_h - 1, (target_end + B - 1) // B)
        n_y = max(1, n_y)

        x_pad, y_spec, tmp_c, out_buf = self._scratch(n_x, n_y)
        x_pad[:, B:] = 0.0
        full_blocks = n_x_samples // B
        if full_blocks:
            x_pad[:full_blocks, :B] = x[: full_blocks * B].reshape(full_blocks, B)
        rem = n_x_samples - full_blocks * B
        if rem:
            x_pad[full_blocks, :rem] = x[full_blocks * B :]
            x_pad[full_blocks, rem:B] = 0.0

        X = rfft(x_pad, axis=-1, workers=1, overwrite_x=True)

        k0 = min(n_x, n_y)
        np.multiply(X[:k0], entry.head_c64[0], out=y_spec[:k0])
        if n_y > k0:
            y_spec[k0:].fill(0.0)

        hl_use = min(hl, n_y)
        for p in range(1, hl_use):
            k_end = min(n_x, n_y - p)
            if k_end > 0:
                np.multiply(X[:k_end], entry.head_c64[p], out=tmp_c[:k_end])
                np.add(y_spec[p : p + k_end], tmp_c[:k_end], out=y_spec[p : p + k_end])

        m_p = min(m_p_total, max(0, n_y - hl))
        if m_p > 0 and entry.tail_q is not None and entry.tail_s is not None and entry.tail_nyq is not None:
            if _predequant is not None and _predequant[0].shape[0] >= m_p:
                Ht, nyq = _predequant[0][:m_p], _predequant[1][:m_p]
            else:
                Ht, nyq = self._dequant_tail(entry, m_p)
            X_m, X_n = X[:, :B], X[:, B]
            Y_m, Y_n = y_spec[:, :B], y_spec[:, B]
            tmp_m = tmp_c[:, :B]
            for p in range(m_p):
                lag = hl + p
                k_end = min(n_x, n_y - lag)
                if k_end > 0:
                    np.multiply(X_m[:k_end], Ht[p], out=tmp_m[:k_end])
                    np.add(Y_m[lag : lag + k_end], tmp_m[:k_end], out=Y_m[lag : lag + k_end])
                    Y_n[lag : lag + k_end] += X_n[:k_end] * nyq[p]

        y_blk = irfft(y_spec, n=n_fft, axis=-1, workers=1, overwrite_x=True)
        n_even = (n_y + 1) // 2
        n_odd = n_y // 2
        even_len = n_even * n_fft
        out_buf[:even_len].reshape(n_even, n_fft)[:] = y_blk[0::2]
        if even_len < out_buf.size:
            out_buf[even_len:] = 0.0
        if n_odd:
            out_buf[B : B + n_odd * n_fft].reshape(n_odd, n_fft)[:] += y_blk[1::2]

        end_avail = min(target_end, full_len)
        wet_slice = out_buf[start:end_avail]
        expected_len = n_x_samples if preserve_length else max(0, full_len - start)

        if out is not None:
            if out.shape != (expected_len,) or out.dtype != np.float32:
                raise ValueError(f"out buffer must have shape ({expected_len},) and dtype float32, got {out.shape}/{out.dtype}")
            wet = out
            wet[: wet_slice.size] = wet_slice
            if wet_slice.size < expected_len:
                wet[wet_slice.size :] = 0.0
        else:
            if wet_slice.size < expected_len:
                wet = np.zeros(expected_len, dtype=np.float32)
                wet[: wet_slice.size] = wet_slice
            else:
                wet = wet_slice.copy()

        if snr_db is not None:
            mixed = mix_diffuse_noise(
                wet,
                snr_db,
                sr=self.sr,
                noise_color=noise_color,
                diffuse_noise=diffuse_noise,
                rng=rng,
            )
            wet[...] = mixed

        if peak_dbfs is not None and wet.size > 0:
            pk_val = max(-float(wet.min()), float(wet.max()))
            ceil_lin = float(10.0 ** (peak_dbfs / 20.0))
            if pk_val > ceil_lin:
                wet *= float(ceil_lin / pk_val)

        return wet

    def _get_pool(self, workers: int) -> ThreadPoolExecutor:
        w = max(1, int(workers))
        with self._lock:
            pool = self._pools.get(w)
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=w)
                self._pools[w] = pool
            return pool

    def convolve_batch(
        self,
        dry_batch: np.ndarray | Sequence[np.ndarray],
        rir_indices: Sequence[int] | np.ndarray,
        *,
        preserve_length: bool = True,
        peak_dbfs: float | None = -1.0,
        snr_db: float | tuple[float, float] | None = None,
        noise_color: NoiseColor = "pink",
        diffuse_noise: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        workers: int = 1,
        out: np.ndarray | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Batch zero-shift convolution with L1-resident per-item execution and optional multi-worker scaling."""
        idxs = [int(i) for i in rir_indices]
        nb = len(idxs)
        if isinstance(dry_batch, np.ndarray) and dry_batch.ndim == 2:
            if dry_batch.shape[0] != nb:
                raise ValueError(f"Batch size mismatch: dry_batch has {dry_batch.shape[0]} rows, rir_indices has {nb}.")
            n_t = int(dry_batch.shape[1])
            if not preserve_length:
                raise ValueError("preserve_length=False requires variable-length list output; pass a sequence of 1D arrays.")
            if out is not None:
                if out.shape != (nb, n_t) or out.dtype != np.float32:
                    raise ValueError(f"out must have shape ({nb}, {n_t}) and dtype float32, got {out.shape}/{out.dtype}")
                dst = out
            else:
                dst = np.empty((nb, n_t), dtype=np.float32)
            if nb == 0:
                return dst

            # Pre-spawn deterministic per-item RNGs when SNR noise mixing is requested
            item_rngs: list[np.random.Generator | None]
            if snr_db is not None:
                base_rng = rng if rng is not None else np.random.default_rng()
                seeds = base_rng.integers(0, 2**63 - 1, size=nb, dtype=np.int64)
                item_rngs = [np.random.default_rng(int(s)) for s in seeds]
            else:
                item_rngs = [None] * nb

            shared_predeq: tuple[np.ndarray, np.ndarray] | None = None
            uniq_idxs = set(idxs)
            if len(uniq_idxs) == 1:
                shared_entry = self.get_entry(idxs[0])
                if shared_entry.tail_q is not None:
                    B = self.block_size
                    n_x = (n_t + B - 1) // B
                    hl = shared_entry.head_c64.shape[0]
                    m_p_tot = shared_entry.tail_q.shape[0]
                    full_len = n_t + shared_entry.n_samples - 1
                    start = max(0, min(shared_entry.peak_idx, max(0, full_len - 1)))
                    n_y = max(1, min(n_x + hl + m_p_tot - 1, (start + n_t + B - 1) // B))
                    m_p_use = min(m_p_tot, max(0, n_y - hl))
                    if m_p_use > 0:
                        shared_predeq = self._dequant_tail(shared_entry, m_p_use)

            w_eff = max(1, int(workers))
            if w_eff == 1 or nb < 4:
                for b in range(nb):
                    self.convolve_one(
                        dry_batch[b],
                        idxs[b],
                        preserve_length=True,
                        peak_dbfs=peak_dbfs,
                        snr_db=snr_db,
                        noise_color=noise_color,
                        diffuse_noise=diffuse_noise,
                        rng=item_rngs[b],
                        out=dst[b],
                        _predequant=shared_predeq,
                    )
                return dst

            # Ensure all referenced RIR entries are decoded before parallel workers start
            for i in uniq_idxs:
                self.get_entry(i)

            pool = self._get_pool(w_eff)
            chunk = (nb + w_eff - 1) // w_eff

            def _run_slice(lo: int, hi: int) -> None:
                for b in range(lo, hi):
                    self.convolve_one(
                        dry_batch[b],
                        idxs[b],
                        preserve_length=True,
                        peak_dbfs=peak_dbfs,
                        snr_db=snr_db,
                        noise_color=noise_color,
                        diffuse_noise=diffuse_noise,
                        rng=item_rngs[b],
                        out=dst[b],
                        _predequant=shared_predeq,
                    )

            futs = [pool.submit(_run_slice, lo, min(nb, lo + chunk)) for lo in range(0, nb, chunk)]
            for f in futs:
                f.result()
            return dst

        # Sequence of variable-length 1D (or multichannel) arrays
        if out is not None:
            raise ValueError("out buffer is only supported for 2D [B, T] ndarray dry_batch.")
        items = list(dry_batch)
        if len(items) != nb:
            raise ValueError(f"Batch size mismatch: got {len(items)} waveforms and {nb} rir_indices.")
        item_rngs = [None] * nb
        if snr_db is not None:
            base_rng = rng if rng is not None else np.random.default_rng()
            seeds = base_rng.integers(0, 2**63 - 1, size=nb, dtype=np.int64)
            item_rngs = [np.random.default_rng(int(s)) for s in seeds]

        w_eff = max(1, int(workers))
        if w_eff == 1 or nb < 4:
            return [
                self.convolve_one(
                    items[b],
                    idxs[b],
                    preserve_length=preserve_length,
                    peak_dbfs=peak_dbfs,
                    snr_db=snr_db,
                    noise_color=noise_color,
                    diffuse_noise=diffuse_noise,
                    rng=item_rngs[b],
                )
                for b in range(nb)
            ]

        for i in set(idxs):
            self.get_entry(i)
        results: list[np.ndarray | None] = [None] * nb
        pool = self._get_pool(w_eff)
        chunk = (nb + w_eff - 1) // w_eff

        def _run_seq(lo: int, hi: int) -> None:
            for b in range(lo, hi):
                results[b] = self.convolve_one(
                    items[b],
                    idxs[b],
                    preserve_length=preserve_length,
                    peak_dbfs=peak_dbfs,
                    snr_db=snr_db,
                    noise_color=noise_color,
                    diffuse_noise=diffuse_noise,
                    rng=item_rngs[b],
                )

        futs = [pool.submit(_run_seq, lo, min(nb, lo + chunk)) for lo in range(0, nb, chunk)]
        for f in futs:
            f.result()
        return [r for r in results if r is not None]

    def close(self) -> None:
        with self._lock:
            for pool in self._pools.values():
                pool.shutdown(wait=True)
            self._pools.clear()
