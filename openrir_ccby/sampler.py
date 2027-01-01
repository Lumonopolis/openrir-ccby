"""Lightweight zero-`datasets` Parquet/Hub sampler with cached UPOLA RFFT augmentation and acoustic-twin matching."""

from __future__ import annotations

import io
import math
import zlib
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from .convolve import convolve_aligned
from .fast_bank import NoiseColor, PartitionedRIRBank, mix_diffuse_noise

DEFAULT_HUB_REPO = "Lumonopolis/openrir-ccby"
SPLIT_FILENAMES = {
    "train": "data/train-00000-of-00001.parquet",
    "val": "data/val-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}
_META_COLS = (
    "id",
    "split",
    "source_corpus",
    "license_spdx",
    "room_id",
    "space_family",
    "acoustics_type",
    "sr",
    "direct_peak_idx",
    "rt60_s",
    "drr_8ms_db",
    "c50_db",
)


class RirSample:
    """One measured room impulse response with zero-shift peak index and ISO 3382-1 metadata."""

    __slots__ = (
        "_waveform",
        "_waveform_loader",
        "c50_db",
        "direct_peak_idx",
        "drr_8ms_db",
        "id",
        "license_spdx",
        "room_id",
        "rt60_s",
        "source_corpus",
        "space_family",
        "sr",
    )

    def __init__(
        self,
        id: str,
        room_id: str,
        source_corpus: str,
        license_spdx: str,
        space_family: str | None,
        rt60_s: float | None,
        drr_8ms_db: float | None,
        c50_db: float | None,
        sr: int,
        direct_peak_idx: int,
        waveform: np.ndarray | None = None,
        *,
        _waveform_loader: Callable[[], np.ndarray] | None = None,
    ) -> None:
        self.id = id
        self.room_id = room_id
        self.source_corpus = source_corpus
        self.license_spdx = license_spdx
        self.space_family = space_family
        self.rt60_s = rt60_s
        self.drr_8ms_db = drr_8ms_db
        self.c50_db = c50_db
        self.sr = sr
        self.direct_peak_idx = direct_peak_idx
        self._waveform = waveform
        self._waveform_loader = _waveform_loader

    @property
    def waveform(self) -> np.ndarray:
        if self._waveform is None:
            if self._waveform_loader is None:
                raise RuntimeError(f"RirSample {self.id!r} has neither waveform nor lazy loader.")
            self._waveform = self._waveform_loader()
            self._waveform_loader = None
        return self._waveform

    def __repr__(self) -> str:
        return (
            f"RirSample(id={self.id!r}, room_id={self.room_id!r}, sr={self.sr}, "
            f"rt60_s={self.rt60_s}, drr_8ms_db={self.drr_8ms_db}, c50_db={self.c50_db})"
        )


@dataclass(frozen=True, slots=True)
class AcousticMatch:
    """Ranked acoustic-twin match returned by `OpenRIRSampler.match_acoustics`."""

    index: int
    distance: float
    sample: RirSample


class OpenRIRSampler:
    """Fast pyarrow/soundfile sampler with cached partitioned RFFT bank (no `datasets` or PyTorch required)."""

    def __init__(
        self,
        parquet_path: str | Path,
        *,
        target_sr: int | None = None,
        seed: int | None = None,
        max_waveform_cache: int = 64,
    ) -> None:
        self.parquet_path = Path(parquet_path)
        if not self.parquet_path.is_file():
            raise FileNotFoundError(f"OpenRIR-CCBY Parquet file not found: {self.parquet_path}")
        self.target_sr = int(target_sr) if target_sr is not None else None
        self.max_waveform_cache = max(1, int(max_waveform_cache))

        schema_names = set(pq.read_schema(self.parquet_path).names)
        cols = [c for c in _META_COLS if c in schema_names] + ["audio"]
        table = pq.read_table(self.parquet_path, columns=cols)
        self._rows: list[dict[str, Any]] = table.to_pylist()
        self.split: str = str(self._rows[0].get("split") or self.parquet_path.stem) if self._rows else "unknown"
        self._split_salt: int = int(zlib.crc32(self.split.encode("utf-8")) & 0xFFFFFFFF)
        self._default_seed: int | None = int(seed) if seed is not None else None
        self._rng: np.random.Generator | None = (
            self._make_rng(self._default_seed) if self._default_seed is not None else None
        )

        self._waveform_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, int]] = OrderedDict()
        self._filter_cache: OrderedDict[tuple[Any, ...], tuple[int, ...]] = OrderedDict()
        self._banks: dict[int, PartitionedRIRBank] = {}
        self._id_to_idx: dict[str, int] = {}
        self._by_room: dict[str, list[int]] = defaultdict(list)

        n = len(self._rows)
        self._feat_log_rt60 = np.full(n, np.nan, dtype=np.float64)
        self._feat_drr = np.full(n, np.nan, dtype=np.float64)
        self._feat_c50 = np.full(n, np.nan, dtype=np.float64)

        for idx, row in enumerate(self._rows):
            self._id_to_idx[str(row["id"])] = idx
            self._by_room[str(row["room_id"])].append(idx)
            rt = row.get("rt60_s")
            if rt is not None and float(rt) > 0.0:
                self._feat_log_rt60[idx] = math.log10(float(rt))
            drr = row.get("drr_8ms_db")
            if drr is not None and math.isfinite(float(drr)):
                self._feat_drr[idx] = float(drr)
            c50 = row.get("c50_db")
            if c50 is not None and math.isfinite(float(c50)):
                self._feat_c50[idx] = float(c50)

        def _safe_std(arr: np.ndarray, fallback: float) -> float:
            valid = arr[np.isfinite(arr)]
            if valid.size < 2:
                return fallback
            s = float(np.std(valid))
            return s if s > 1e-6 else fallback

        self._feat_std = (
            _safe_std(self._feat_log_rt60, 0.25),
            _safe_std(self._feat_drr, 6.0),
            _safe_std(self._feat_c50, 6.0),
        )

    @classmethod
    def from_local(
        cls,
        data_dir: str | Path = "dataset_v1/hf_dataset/data",
        split: str = "train",
        *,
        target_sr: int | None = None,
        seed: int | None = None,
        max_waveform_cache: int = 64,
    ) -> OpenRIRSampler:
        matches = sorted(Path(data_dir).glob(f"{split}-*.parquet"))
        if not matches:
            raise FileNotFoundError(f"No {split}-*.parquet found in {data_dir}")
        return cls(matches[0], target_sr=target_sr, seed=seed, max_waveform_cache=max_waveform_cache)

    @classmethod
    def from_hub(
        cls,
        split: str = "train",
        *,
        repo_id: str = DEFAULT_HUB_REPO,
        target_sr: int | None = None,
        seed: int | None = None,
        max_waveform_cache: int = 64,
        local_files_only: bool = False,
    ) -> OpenRIRSampler:
        if split not in SPLIT_FILENAMES:
            raise ValueError(f"split must be one of {sorted(SPLIT_FILENAMES)}, got {split!r}")
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo_id,
            filename=SPLIT_FILENAMES[split],
            repo_type="dataset",
            local_files_only=local_files_only,
        )
        return cls(path, target_sr=target_sr, seed=seed, max_waveform_cache=max_waveform_cache)

    def __len__(self) -> int:
        return len(self._rows)

    def _make_rng(self, seed: int) -> np.random.Generator:
        ss = np.random.SeedSequence([int(seed) & 0xFFFFFFFFFFFFFFFF, self._split_salt])
        return np.random.default_rng(ss)

    def _resolve_rng(self, rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
        if seed is not None:
            return self._make_rng(seed)
        if rng is not None:
            return rng
        if self._rng is not None:
            return self._rng
        return np.random.default_rng()

    def _decode_raw(self, idx: int, eff_sr: int) -> tuple[np.ndarray, int]:
        row = self._rows[idx]
        aud = row["audio"]
        raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        raw_pk = row.get("direct_peak_idx")
        peak_idx = int(raw_pk) if raw_pk is not None else int(np.argmax(np.abs(wav)))
        if sr != eff_sr:
            g = math.gcd(int(sr), eff_sr)
            wav = resample_poly(wav.astype(np.float64), eff_sr // g, int(sr) // g).astype(np.float32)
            peak_idx = round(peak_idx * (float(eff_sr) / float(sr)))
        return wav, max(0, min(peak_idx, max(0, wav.size - 1)))

    def _get_bank(self, sr: int) -> PartitionedRIRBank:
        eff_sr = int(sr)
        bank = self._banks.get(eff_sr)
        if bank is None:
            bank = PartitionedRIRBank(
                len(self._rows),
                eff_sr,
                loader=lambda i, s=eff_sr: self._decode_raw(i, s),
            )
            self._banks[eff_sr] = bank
        return bank

    def preload(self, *, sr: int | None = None, indices: Sequence[int] | None = None) -> int:
        """Pre-populate the cached partitioned RFFT bank for `sr` (defaults to `target_sr` or 16000 Hz)."""
        eff_sr = int(sr or self.target_sr or 16000)
        return self._get_bank(eff_sr).preload(indices=indices)

    def bank_memory_bytes(self, *, sr: int | None = None) -> int:
        """Return exact byte footprint of the cached partitioned RFFT bank(s)."""
        if sr is not None:
            bank = self._banks.get(int(sr))
            return 0 if bank is None else bank.memory_bytes()
        return sum(b.memory_bytes() for b in self._banks.values())

    def _build_sample(
        self,
        idx: int,
        eff_sr: int,
        *,
        wav: np.ndarray | None = None,
        peak_idx: int | None = None,
        lazy: bool = False,
    ) -> RirSample:
        row = self._rows[idx]
        if lazy:
            raw_pk = row.get("direct_peak_idx")
            if raw_pk is not None:
                native_sr = int(row.get("sr") or 48000)
                pk = int(raw_pk) if native_sr == eff_sr else round(int(raw_pk) * (float(eff_sr) / float(native_sr)))
                pk = max(0, pk)
            else:
                pk = self._get_bank(eff_sr).get_entry(idx).peak_idx

            def _load_wf(i: int = idx, s: int = eff_sr) -> np.ndarray:
                w, _ = self._decode_cached_waveform(i, s)
                return w

            return RirSample(
                id=str(row["id"]),
                room_id=str(row["room_id"]),
                source_corpus=str(row["source_corpus"]),
                license_spdx=str(row["license_spdx"]),
                space_family=row.get("space_family"),
                rt60_s=float(row["rt60_s"]) if row.get("rt60_s") is not None else None,
                drr_8ms_db=float(row["drr_8ms_db"]) if row.get("drr_8ms_db") is not None else None,
                c50_db=float(row["c50_db"]) if row.get("c50_db") is not None else None,
                sr=eff_sr,
                direct_peak_idx=pk,
                _waveform_loader=_load_wf,
            )

        if wav is None or peak_idx is None:
            wav, peak_idx = self._decode_cached_waveform(idx, eff_sr)
        return RirSample(
            id=str(row["id"]),
            room_id=str(row["room_id"]),
            source_corpus=str(row["source_corpus"]),
            license_spdx=str(row["license_spdx"]),
            space_family=row.get("space_family"),
            rt60_s=float(row["rt60_s"]) if row.get("rt60_s") is not None else None,
            drr_8ms_db=float(row["drr_8ms_db"]) if row.get("drr_8ms_db") is not None else None,
            c50_db=float(row["c50_db"]) if row.get("c50_db") is not None else None,
            sr=eff_sr,
            direct_peak_idx=int(peak_idx),
            waveform=wav,
        )

    def _decode_cached_waveform(self, idx: int, eff_sr: int) -> tuple[np.ndarray, int]:
        key = (idx, eff_sr)
        hit = self._waveform_cache.get(key)
        if hit is not None:
            self._waveform_cache.move_to_end(key)
            return hit
        wav, pk = self._decode_raw(idx, eff_sr)
        wav.setflags(write=False)
        self._waveform_cache[key] = (wav, pk)
        while len(self._waveform_cache) > self.max_waveform_cache:
            self._waveform_cache.popitem(last=False)
        return wav, pk

    def _decode(self, idx: int, out_sr: int | None = None) -> RirSample:
        row = self._rows[idx]
        native_sr = int(row.get("sr") or 48000)
        eff_sr = int(out_sr or self.target_sr or native_sr)
        return self._build_sample(idx, eff_sr, lazy=False)

    def _filter_indices_cached(
        self,
        *,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        license_spdx: str | None = None,
        source_corpus: str | None = None,
        exclude_rooms: Collection[str] | None = None,
    ) -> tuple[int, ...]:
        excl_key = frozenset(exclude_rooms) if exclude_rooms else None
        key = (
            (float(rt60_range[0]), float(rt60_range[1])) if rt60_range is not None else None,
            (float(drr_range[0]), float(drr_range[1])) if drr_range is not None else None,
            space_family,
            license_spdx,
            source_corpus,
            excl_key,
        )
        hit = self._filter_cache.get(key)
        if hit is not None:
            self._filter_cache.move_to_end(key)
            return hit

        out: list[int] = []
        for idx, row in enumerate(self._rows):
            rt60 = row.get("rt60_s")
            drr = row.get("drr_8ms_db")
            if rt60_range and (rt60 is None or not (rt60_range[0] <= float(rt60) <= rt60_range[1])):
                continue
            if drr_range and (drr is None or not (drr_range[0] <= float(drr) <= drr_range[1])):
                continue
            if space_family and row.get("space_family") != space_family:
                continue
            if license_spdx and row.get("license_spdx") != license_spdx:
                continue
            if source_corpus and row.get("source_corpus") != source_corpus:
                continue
            if excl_key is not None and str(row.get("room_id")) in excl_key:
                continue
            out.append(idx)
        res = tuple(out)
        self._filter_cache[key] = res
        if len(self._filter_cache) > 256:
            self._filter_cache.popitem(last=False)
        return res

    def filter_indices(
        self,
        *,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        license_spdx: str | None = None,
        source_corpus: str | None = None,
        exclude_rooms: Collection[str] | None = None,
    ) -> list[int]:
        return list(
            self._filter_indices_cached(
                rt60_range=rt60_range,
                drr_range=drr_range,
                space_family=space_family,
                license_spdx=license_spdx,
                source_corpus=source_corpus,
                exclude_rooms=exclude_rooms,
            )
        )

    def sample(
        self,
        *,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        sr: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> RirSample:
        pool = self._filter_indices_cached(rt60_range=rt60_range, drr_range=drr_range, space_family=space_family)
        if not pool:
            raise ValueError("No OpenRIR-CCBY rows match the requested acoustic filters.")
        gen = self._resolve_rng(rng, seed)
        idx = pool[int(gen.integers(0, len(pool)))]
        return self._decode(idx, out_sr=sr)

    def match_acoustics(
        self,
        *,
        rt60_s: float | None = None,
        drr_db: float | None = None,
        c50_db: float | None = None,
        space_family: str | None = None,
        source_corpus: str | None = None,
        license_spdx: str | None = None,
        exclude_rooms: Collection[str] | None = None,
        k: int = 5,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sr: int | None = None,
        lazy_waveform: bool = False,
    ) -> list[AcousticMatch]:
        """Find the top-`k` acoustic-twin RIRs by standardized distance in (log10 RT60, DRR, C50) space."""
        if rt60_s is None and drr_db is None and c50_db is None:
            raise ValueError("At least one of rt60_s, drr_db, or c50_db must be specified.")
        if rt60_s is not None and (not math.isfinite(float(rt60_s)) or float(rt60_s) <= 0.0):
            raise ValueError(f"rt60_s must be finite and > 0, got {rt60_s!r}")
        if drr_db is not None and not math.isfinite(float(drr_db)):
            raise ValueError(f"drr_db must be finite, got {drr_db!r}")
        if c50_db is not None and not math.isfinite(float(c50_db)):
            raise ValueError(f"c50_db must be finite, got {c50_db!r}")
        if k <= 0:
            raise ValueError(f"k must be >= 1, got {k!r}")
        if len(weights) != 3:
            raise ValueError(f"weights must have length 3, got {len(weights)}")
        w_rt, w_drr, w_c50 = (float(weights[0]), float(weights[1]), float(weights[2]))
        if any(not math.isfinite(w) or w < 0.0 for w in (w_rt, w_drr, w_c50)):
            raise ValueError(f"weights must be finite and >= 0, got {weights!r}")

        pool = self._filter_indices_cached(
            space_family=space_family,
            source_corpus=source_corpus,
            license_spdx=license_spdx,
            exclude_rooms=exclude_rooms,
        )
        if not pool:
            return []

        idx_arr = np.asarray(pool, dtype=np.int64)
        std_rt, std_drr, std_c50 = self._feat_std

        dist_sq = np.zeros(idx_arr.size, dtype=np.float64)
        w_sum = 0.0
        valid = np.ones(idx_arr.size, dtype=bool)

        if rt60_s is not None and w_rt > 0.0:
            vals = self._feat_log_rt60[idx_arr]
            valid &= np.isfinite(vals)
            diff = (vals - math.log10(float(rt60_s))) / std_rt
            dist_sq += w_rt * (diff * diff)
            w_sum += w_rt

        if drr_db is not None and w_drr > 0.0:
            vals = self._feat_drr[idx_arr]
            valid &= np.isfinite(vals)
            diff = (vals - float(drr_db)) / std_drr
            dist_sq += w_drr * (diff * diff)
            w_sum += w_drr

        if c50_db is not None and w_c50 > 0.0:
            vals = self._feat_c50[idx_arr]
            valid &= np.isfinite(vals)
            diff = (vals - float(c50_db)) / std_c50
            dist_sq += w_c50 * (diff * diff)
            w_sum += w_c50

        if w_sum <= 0.0:
            raise ValueError("Sum of active acoustic matching weights must be > 0.")

        idx_valid = idx_arr[valid]
        if idx_valid.size == 0:
            return []
        dists = np.sqrt(dist_sq[valid] / w_sum)

        k_eff = min(int(k), int(idx_valid.size))
        if k_eff < idx_valid.size:
            part = np.argpartition(dists, k_eff - 1)[:k_eff]
            order = part[np.argsort(dists[part], kind="mergesort")]
        else:
            order = np.argsort(dists, kind="mergesort")

        matches: list[AcousticMatch] = []
        for pos in order:
            row_idx = int(idx_valid[pos])
            native_sr = int(self._rows[row_idx].get("sr") or 48000)
            eff_sr = int(sr or self.target_sr or native_sr)
            sample = self._build_sample(row_idx, eff_sr, lazy=lazy_waveform)
            matches.append(AcousticMatch(index=row_idx, distance=float(dists[pos]), sample=sample))
        return matches

    def same_room_pairs(
        self,
        *,
        min_drr_gap_db: float = 3.0,
        rt60_range: tuple[float, float] | None = None,
    ) -> list[tuple[int, int]]:
        """Return all (near_idx, far_idx) pairs measured inside the same physical room with DRR gap >= threshold."""
        pairs: list[tuple[int, int]] = []
        for idxs in self._by_room.values():
            valid: list[tuple[int, float]] = []
            for i in idxs:
                row = self._rows[i]
                drr = row.get("drr_8ms_db")
                rt60 = row.get("rt60_s")
                if drr is None:
                    continue
                if rt60_range and (rt60 is None or not (rt60_range[0] <= float(rt60) <= rt60_range[1])):
                    continue
                valid.append((i, float(drr)))
            if len(valid) < 2:
                continue
            for i_near, d_near in valid:
                for i_far, d_far in valid:
                    if d_near - d_far >= min_drr_gap_db:
                        pairs.append((i_near, i_far))
        return pairs

    def sample_same_room_pair(
        self,
        *,
        min_drr_gap_db: float = 3.0,
        rt60_range: tuple[float, float] | None = None,
        sr: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> tuple[RirSample, RirSample]:
        """Sample a physically measured (near_field, far_field) RIR pair from the exact same room."""
        pairs = self.same_room_pairs(min_drr_gap_db=min_drr_gap_db, rt60_range=rt60_range)
        if not pairs:
            raise ValueError(f"No same-room pairs with DRR gap >= {min_drr_gap_db} dB.")
        gen = self._resolve_rng(rng, seed)
        i_near, i_far = pairs[int(gen.integers(0, len(pairs)))]
        return self._decode(i_near, out_sr=sr), self._decode(i_far, out_sr=sr)

    def convolve(
        self,
        dry_wav: np.ndarray,
        *,
        sr: int = 16000,
        rir: RirSample | None = None,
        rir_idx: int | None = None,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        snr_db: float | tuple[float, float] | None = None,
        noise_color: NoiseColor = "pink",
        diffuse_noise: np.ndarray | None = None,
        preserve_length: bool = True,
        peak_dbfs: float | None = -1.0,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, RirSample]:
        """Zero-shift convolve dry audio using the cached partitioned RFFT bank (with optional SNR diffuse noise)."""
        if rir is not None and rir_idx is not None:
            raise ValueError("Specify at most one of rir or rir_idx, not both.")
        gen = self._resolve_rng(rng, seed)
        eff_sr = int(sr)

        idx: int | None = int(rir_idx) if rir_idx is not None else None
        chosen: RirSample | None = rir

        if chosen is not None and idx is None:
            idx = self._id_to_idx.get(chosen.id)

        if idx is None and chosen is None:
            if rt60_range is None and drr_range is None and space_family is None:
                if not self._rows:
                    raise ValueError("OpenRIRSampler has zero rows.")
                idx = int(gen.integers(0, len(self._rows)))
            else:
                pool = self._filter_indices_cached(rt60_range=rt60_range, drr_range=drr_range, space_family=space_family)
                if not pool:
                    raise ValueError("No OpenRIR-CCBY rows match the requested acoustic filters.")
                idx = pool[int(gen.integers(0, len(pool)))]

        if idx is not None:
            bank = self._get_bank(eff_sr)
            wet = bank.convolve_one(
                dry_wav,
                idx,
                preserve_length=preserve_length,
                peak_dbfs=peak_dbfs,
                snr_db=snr_db,
                noise_color=noise_color,
                diffuse_noise=diffuse_noise,
                rng=gen,
                out=out,
            )
            if chosen is None:
                chosen = self._build_sample(idx, eff_sr, lazy=True)
            return wet, chosen

        # Fallback for an external/custom RirSample not belonging to this Parquet split
        assert chosen is not None
        wet = convolve_aligned(
            dry_wav,
            chosen.waveform,
            direct_peak_idx=chosen.direct_peak_idx,
            dry_sr=eff_sr,
            rir_sr=chosen.sr,
            preserve_length=preserve_length,
            peak_dbfs=None if snr_db is not None else peak_dbfs,
        )
        if snr_db is not None:
            wet = mix_diffuse_noise(
                wet,
                snr_db,
                sr=eff_sr,
                noise_color=noise_color,
                diffuse_noise=diffuse_noise,
                rng=gen,
            )
            if peak_dbfs is not None and wet.size > 0:
                pk_val = float(np.max(np.abs(wet)))
                ceil_lin = float(10.0 ** (peak_dbfs / 20.0))
                if pk_val > ceil_lin:
                    wet = (wet * float(ceil_lin / pk_val)).astype(np.float32, copy=False)
        if out is not None:
            if out.shape != wet.shape or out.dtype != np.float32:
                raise ValueError(f"out buffer must have shape {wet.shape} and dtype float32, got {out.shape}/{out.dtype}")
            out[...] = wet
            return out, chosen
        return wet, chosen

    def convolve_batch(
        self,
        dry_batch: np.ndarray | Sequence[np.ndarray],
        *,
        sr: int = 16000,
        rir: RirSample | None = None,
        rir_idx: int | None = None,
        rir_indices: Sequence[int] | np.ndarray | None = None,
        rirs: Sequence[RirSample] | None = None,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        snr_db: float | tuple[float, float] | None = None,
        noise_color: NoiseColor = "pink",
        diffuse_noise: np.ndarray | None = None,
        preserve_length: bool = True,
        peak_dbfs: float | None = -1.0,
        workers: int = 1,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray | list[np.ndarray], list[RirSample]]:
        """Vectorized/batched zero-shift convolution over `[B, T]` arrays or variable-length sequences."""
        n_sel = sum(x is not None for x in (rir, rir_idx, rir_indices, rirs))
        if n_sel > 1:
            raise ValueError("Specify at most one of rir, rir_idx, rir_indices, or rirs.")
        nb = int(dry_batch.shape[0]) if isinstance(dry_batch, np.ndarray) else len(dry_batch)
        gen = self._resolve_rng(rng, seed)
        eff_sr = int(sr)

        if rir is not None:
            rirs = [rir] * nb
        elif rir_idx is not None:
            rir_indices = [int(rir_idx)] * nb

        idxs: list[int]
        samples: list[RirSample]
        if rir_indices is not None:
            idxs = [int(i) for i in rir_indices]
            if len(idxs) != nb:
                raise ValueError(f"Expected {nb} rir_indices, got {len(idxs)}.")
            samples = [self._build_sample(i, eff_sr, lazy=True) for i in idxs]
        elif rirs is not None:
            samples = list(rirs)
            if len(samples) != nb:
                raise ValueError(f"Expected {nb} rirs, got {len(samples)}.")
            mapped = [self._id_to_idx.get(s.id) for s in samples]
            if any(m is None for m in mapped):
                # Mixed/external fallback (keep shape/preserve_length/out semantics aligned with bank.convolve_batch)
                is_2d = isinstance(dry_batch, np.ndarray) and dry_batch.ndim == 2
                if is_2d and not preserve_length:
                    raise ValueError("preserve_length=False requires variable-length list output; pass a sequence of 1D arrays.")
                if not is_2d and out is not None:
                    raise ValueError("out buffer is only supported for 2D [B, T] ndarray dry_batch.")
                if is_2d and out is not None and (out.shape != (nb, int(dry_batch.shape[1])) or out.dtype != np.float32):
                    raise ValueError(
                        f"out must have shape ({nb}, {int(dry_batch.shape[1])}) and dtype float32, got {out.shape}/{out.dtype}"
                    )
                outs = [
                    self.convolve(
                        dry_batch[b],
                        sr=eff_sr,
                        rir=samples[b],
                        rng=gen,
                        snr_db=snr_db,
                        noise_color=noise_color,
                        diffuse_noise=diffuse_noise,
                        preserve_length=preserve_length,
                        peak_dbfs=peak_dbfs,
                    )[0]
                    for b in range(nb)
                ]
                if is_2d:
                    arr = np.empty((0, int(dry_batch.shape[1])), dtype=np.float32) if nb == 0 else np.stack(outs, axis=0)
                    if out is not None:
                        out[...] = arr
                        return out, samples
                    return arr, samples
                return outs, samples
            idxs = [int(m) for m in mapped if m is not None]
        else:
            if rt60_range is None and drr_range is None and space_family is None:
                if not self._rows:
                    raise ValueError("OpenRIRSampler has zero rows.")
                idxs = [int(i) for i in gen.integers(0, len(self._rows), size=nb)]
            else:
                pool = self._filter_indices_cached(rt60_range=rt60_range, drr_range=drr_range, space_family=space_family)
                if not pool:
                    raise ValueError("No OpenRIR-CCBY rows match the requested acoustic filters.")
                draws = gen.integers(0, len(pool), size=nb)
                idxs = [pool[int(d)] for d in draws]
            samples = [self._build_sample(i, eff_sr, lazy=True) for i in idxs]

        bank = self._get_bank(eff_sr)
        wet = bank.convolve_batch(
            dry_batch,
            idxs,
            preserve_length=preserve_length,
            peak_dbfs=peak_dbfs,
            snr_db=snr_db,
            noise_color=noise_color,
            diffuse_noise=diffuse_noise,
            rng=gen,
            workers=workers,
            out=out,
        )
        return wet, samples

    def close(self) -> None:
        for bank in self._banks.values():
            bank.close()

    def __enter__(self) -> OpenRIRSampler:  # noqa: PYI034
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
