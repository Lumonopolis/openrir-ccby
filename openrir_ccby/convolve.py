"""Zero-friction OpenRIR-CCBY loader, zero-shift aligned FFT convolver, and CLI."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from .provenance import assert_row_provenance_clean


def convolve_aligned(
    dry_wav: np.ndarray,
    rir_wav: np.ndarray,
    direct_peak_idx: int,
    dry_sr: int = 48000,
    rir_sr: int = 48000,
    preserve_length: bool = True,
    peak_dbfs: float | None = -1.0,
) -> np.ndarray:
    """Convolve dry audio with an RIR and remove direct-path delay so speech alignment shifts by 0 samples."""
    x = np.asarray(dry_wav, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=-1)
    else:
        x = x.reshape(-1)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    h = np.asarray(rir_wav, dtype=np.float64).reshape(-1)
    peak_idx = int(direct_peak_idx)

    if rir_sr != dry_sr:
        g = math.gcd(int(rir_sr), int(dry_sr))
        h = resample_poly(h, int(dry_sr) // g, int(rir_sr) // g)
        peak_idx = round(peak_idx * (float(dry_sr) / float(rir_sr)))

    # Normalize RIR energy so convolution preserves approximate perceptual level before optional peak ceiling
    h_energy = float(np.sqrt(np.sum(h * h)))
    if h_energy > 1e-12:
        h = h / h_energy

    wet_full = fftconvolve(x, h, mode="full")
    start = max(0, min(peak_idx, max(0, wet_full.size - 1)))
    end = start + x.size if preserve_length else wet_full.size
    wet = wet_full[start:end]
    if preserve_length and wet.size < x.size:
        wet = np.pad(wet, (0, x.size - wet.size))

    if peak_dbfs is not None and wet.size > 0:
        pk = float(np.max(np.abs(wet)))
        ceil_lin = 10.0 ** (peak_dbfs / 20.0)
        if pk > ceil_lin:
            wet = wet * (ceil_lin / pk)
    return wet.astype(np.float32)


class OpenRIRLoader:
    """Filterable local-Parquet or HF Hub loader for OpenRIR-CCBY."""

    def __init__(self, source: str | Path = "dataset_v1/hf_dataset/data") -> None:
        from datasets import load_dataset

        p = Path(source)
        if p.exists():
            data_files = {
                sp: str(p / f"{sp}-*.parquet")
                for sp in ("train", "val", "test")
                if list(p.glob(f"{sp}-*.parquet"))
            }
            self.ds = load_dataset("parquet", data_files=data_files)
        else:
            self.ds = load_dataset(str(source))

    def filter_indices(
        self,
        split: str = "train",
        rt60_range: tuple[float, float] | None = None,
        drr_range: tuple[float, float] | None = None,
        space_family: str | None = None,
        acoustics_type: str | None = None,
        license_spdx: str | None = None,
        source_corpus: str | None = None,
    ) -> list[int]:
        tbl = self.ds[split].remove_columns(["audio"])
        out: list[int] = []
        for idx, row in enumerate(tbl):
            if rt60_range and not (rt60_range[0] <= row["rt60_s"] <= rt60_range[1]):
                continue
            if drr_range and not (drr_range[0] <= row["drr_8ms_db"] <= drr_range[1]):
                continue
            if space_family and row["space_family"] != space_family:
                continue
            if acoustics_type and row.get("acoustics_type") != acoustics_type:
                continue
            if license_spdx and row["license_spdx"] != license_spdx:
                continue
            if source_corpus and row["source_corpus"] != source_corpus:
                continue
            out.append(idx)
        return out

    def get_by_id(self, rir_id: str) -> dict[str, Any]:
        for split in self.ds:
            ids = self.ds[split]["id"]
            if rir_id in ids:
                return self.ds[split][ids.index(rir_id)]
        raise KeyError(f"RIR id not found: {rir_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openrir", description="OpenRIR-CCBY loader, convolver, and provenance verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stats", help="Print split, room, and license counts from local Parquet dir")
    p_st.add_argument("--data-dir", default="dataset_v1/hf_dataset/data")

    p_cv = sub.add_parser("convolve", help="Zero-shift convolve a dry WAV with an OpenRIR-CCBY room")
    p_cv.add_argument("--data-dir", default="dataset_v1/hf_dataset/data")
    p_cv.add_argument("--rir-id", required=True)
    p_cv.add_argument("--in", dest="in_wav", required=True)
    p_cv.add_argument("--out", dest="out_wav", required=True)

    p_vf = sub.add_parser("verify-provenance", help="Audit every row's SPDX license, URL, and SHA-256")
    p_vf.add_argument("--data-dir", default="dataset_v1/hf_dataset/data")

    args = parser.parse_args(argv)
    loader = OpenRIRLoader(args.data_dir)

    if args.cmd == "stats":
        summary = {}
        for sp in loader.ds:
            rows = loader.ds[sp].remove_columns(["audio"]).to_list()
            summary[sp] = {
                "rirs": len(rows),
                "physical_rooms": len({r["room_id"] for r in rows}),
                "licenses": sorted({r["license_spdx"] for r in rows}),
            }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "convolve":
        item = loader.get_by_id(args.rir_id)
        dry, dry_sr = sf.read(args.in_wav, dtype="float64")
        wet = convolve_aligned(
            dry, item["audio"]["array"], int(item["direct_peak_idx"]), dry_sr=dry_sr, rir_sr=int(item["audio"]["sampling_rate"])
        )
        sf.write(args.out_wav, wet, dry_sr, subtype="PCM_24")
        print(f"Wrote {args.out_wav} using {args.rir_id} (RT60={item['rt60_s']:.2f}s, DRR={item['drr_8ms_db']:+.1f}dB)")
        return 0

    if args.cmd == "verify-provenance":
        checked = 0
        for sp in loader.ds:
            for row in loader.ds[sp].remove_columns(["audio"]).to_list():
                assert_row_provenance_clean(row)
                checked += 1
        print(f"Verified {checked} rows: 100% clean MIT/CC0/CC-BY-4.0 provenance.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
