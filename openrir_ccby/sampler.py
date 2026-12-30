"""Lightweight zero-`datasets` Parquet/Hub sampler for real-time voice-AI room augmentation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

from .convolve import convolve_aligned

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


@dataclass(frozen=True)
class RirSample:
    """One measured room impulse response with zero-shift peak index and ISO 3382-1 metadata."""

    id: str
    room_id: str
    source_corpus: str
    license_spdx: str
    space_family: str | None
    rt60_s: float | None
    drr_8ms_db: float | None
    c50_db: float | None
    sr: int
    direct_peak_idx: int
    waveform: np.ndarray


class OpenRIRSampler:
    """Fast pyarrow/soundfile sampler for OpenRIR-CCBY (no `datasets` pin required)."""

    def __init__(self, parquet_path: str | Path, *, target_sr: int | None = None) -> None:
        self.parquet_path = Path(parquet_path)
        if not self.parquet_path.is_file():
            raise FileNotFoundError(f"OpenRIR-CCBY Parquet file not found: {self.parquet_path}")
        self.target_sr = int(target_sr) if target_sr is not None else None

        schema_names = set(pq.read_schema(self.parquet_path).names)
        cols = [c for c in _META_COLS if c in schema_names] + ["audio"]
        table = pq.read_table(self.parquet_path, columns=cols)
        self._rows: list[dict[str, Any]] = table.to_pylist()
        self._cache: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
        self._by_room: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(self._rows):
            self._by_room[str(row["room_id"])].append(idx)

    @classmethod
    def from_local(
        cls,
        data_dir: str | Path = "dataset_v1/hf_dataset/data",
        split: str = "train",
        *,
        target_sr: int | None = None,
    ) -> OpenRIRSampler:
        matches = sorted(Path(data_dir).glob(f"{split}-*.parquet"))
        if not matches:
            raise FileNotFoundError(f"No {split}-*.parquet found in {data_dir}")
        return cls(matches[0], target_sr=target_sr)

    @classmethod
    def from_hub(
        cls,
        split: str = "train",
        *,
        repo_id: str = DEFAULT_HUB_REPO,
        target_sr: int | None = None,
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
        return cls(path, target_sr=target_sr)

    def __len__(self) -> int:
        return len(self._rows)

    def _decode(self, idx: int, out_sr: int | None = None) -> RirSample:
        row = self._rows[idx]
        native_sr = int(row.get("sr") or 48000)
        eff_sr = int(out_sr or self.target_sr or native_sr)
        key = (idx, eff_sr)
        if key not in self._cache:
            aud = row["audio"]
            raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            peak_idx = int(row.get("direct_peak_idx") or int(np.argmax(np.abs(wav))))
            if sr != eff_sr:
                g = math.gcd(int(sr), eff_sr)
                wav = resample_poly(wav.astype(np.float64), eff_sr // g, int(sr) // g).astype(np.float32)
                peak_idx = int(round(peak_idx * (float(eff_sr) / float(sr))))
            self._cache[key] = (wav, max(0, min(peak_idx, max(0, wav.size - 1))))

        wav, peak_idx = self._cache[key]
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
            direct_peak_idx=peak_idx,
            waveform=wav,
        )

    def filter_indices(
        self,
        *,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        license_spdx: str | None = None,
        source_corpus: str | None = None,
    ) -> list[int]:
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
            out.append(idx)
        return out

    def sample(
        self,
        *,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        sr: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> RirSample:
        pool = self.filter_indices(rt60_range=rt60_range, drr_range=drr_range, space_family=space_family)
        if not pool:
            raise ValueError("No OpenRIR-CCBY rows match the requested acoustic filters.")
        gen = rng if rng is not None else np.random.default_rng()
        idx = pool[int(gen.integers(0, len(pool)))]
        return self._decode(idx, out_sr=sr)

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
    ) -> tuple[RirSample, RirSample]:
        """Sample a physically measured (near_field, far_field) RIR pair from the exact same room."""
        pairs = self.same_room_pairs(min_drr_gap_db=min_drr_gap_db, rt60_range=rt60_range)
        if not pairs:
            raise ValueError(f"No same-room pairs with DRR gap >= {min_drr_gap_db} dB.")
        gen = rng if rng is not None else np.random.default_rng()
        i_near, i_far = pairs[int(gen.integers(0, len(pairs)))]
        return self._decode(i_near, out_sr=sr), self._decode(i_far, out_sr=sr)

    def convolve(
        self,
        dry_wav: np.ndarray,
        *,
        sr: int = 16000,
        rir: RirSample | None = None,
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        rng: np.random.Generator | None = None,
        preserve_length: bool = True,
        peak_dbfs: float | None = -1.0,
    ) -> tuple[np.ndarray, RirSample]:
        """Zero-shift convolve dry audio with a sampled or supplied OpenRIR-CCBY response."""
        chosen = rir if rir is not None else self.sample(
            rt60_range=rt60_range, drr_range=drr_range, space_family=space_family, sr=sr, rng=rng
        )
        wet = convolve_aligned(
            dry_wav,
            chosen.waveform,
            direct_peak_idx=chosen.direct_peak_idx,
            dry_sr=sr,
            rir_sr=chosen.sr,
            preserve_length=preserve_length,
            peak_dbfs=peak_dbfs,
        )
        return wet, chosen
