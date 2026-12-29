"""Build OpenRIR-CCBY: curated, primary-source-verified MIT/CC0/CC-BY-4.0 48 kHz lossless FLAC HF Parquet."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Iterator
import zipfile

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.io
from scipy.signal import resample_poly
import soundfile as sf

from .iso3382 import OCTAVE_BANDS_HZ, compute_iso3382_metrics, find_direct_arrival, schroeder_band_decay
from .provenance import CORPUS_REGISTRY, assert_row_provenance_clean, verify_room_disjoint_splits
from .qa_sheet import render_qa_contact_sheet

TARGET_SR = 48000
PRE_DELAY_MS = 10.0
PRE_DELAY_SAMPLES = int(round(PRE_DELAY_MS * 1e-3 * TARGET_SR))  # 480 samples
PEAK_NORM_LINEAR = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS


class HygieneTracker:
    """Tracks every inspected candidate RIR and explicit acoustic-hygiene rejection reasons."""

    def __init__(self) -> None:
        self.inspected: Counter[str] = Counter()
        self.accepted: Counter[str] = Counter()
        self.rejected: dict[str, Counter[str]] = defaultdict(Counter)

    def note_inspected(self, corpus_id: str) -> None:
        self.inspected[corpus_id] += 1

    def note_rejected(self, corpus_id: str, reason: str) -> None:
        self.rejected[corpus_id][reason] += 1

    def note_accepted(self, corpus_id: str) -> None:
        self.accepted[corpus_id] += 1

    def to_dict(self) -> dict[str, Any]:
        totals: Counter[str] = Counter()
        per_corpus: dict[str, Any] = {}
        for c in sorted(self.inspected):
            rej = dict(sorted(self.rejected[c].items()))
            for k, v in rej.items():
                totals[k] += v
            per_corpus[c] = {
                "inspected": self.inspected[c],
                "accepted_pre_curation": self.accepted[c],
                "rejected_total": sum(rej.values()),
                "reasons": rej,
            }
        return {
            "total_inspected": sum(self.inspected.values()),
            "total_accepted_pre_curation": sum(self.accepted.values()),
            "total_rejected": sum(totals.values()),
            "totals_by_reason": dict(sorted(totals.items())),
            "per_corpus": per_corpus,
        }


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "room"


def pathlib_hidden(path_str: str, base_dir: Path | None = None) -> bool:
    p = Path(path_str)
    if base_dir is not None:
        try:
            p = p.relative_to(base_dir)
        except ValueError:
            pass
    return any(pt == "__MACOSX" or pt.startswith("._") or (pt.startswith(".") and pt != ".worktrees") for pt in p.parts)


def resample_mono_48k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if orig_sr == TARGET_SR:
        return x
    g = math.gcd(int(orig_sr), TARGET_SR)
    return resample_poly(x, TARGET_SR // g, int(orig_sr) // g).astype(np.float64)


def _is_clipped(x: np.ndarray) -> bool:
    """Detect digital full-scale clipping or flat-topped peak saturation plateaus."""
    ax = np.abs(x)
    pk = float(np.max(ax))
    if pk <= 1e-9:
        return False
    # Reject hard digital full-scale clipping (>= 5 samples at >= 0.9999)
    if pk >= 0.9999 and int(np.sum(ax >= 0.9999)) >= 5:
        return True
    # Reject flat-topped saturation (>= 4 consecutive samples locked at peak)
    at_pk = ax >= (pk * 0.99999)
    if int(np.sum(at_pk)) >= 4:
        run = 0
        for flag in at_pk:
            run = run + 1 if flag else 0
            if run >= 4:
                return True
    return False


def standardize_and_encode_rir(
    raw_1d: np.ndarray,
    orig_sr: int,
    orig_channels: int,
    channel_extracted: int,
    corpus_id: str,
    room_slug: str,
    acoustic_state_slug: str,
    source_file: str,
    hygiene: HygieneTracker,
    space_family_override: str | None = None,
    acoustics_type: str = "natural",
) -> dict[str, Any] | None:
    """Apply acoustic-hygiene checks, resample to 48 kHz, align/trim, encode 24-bit FLAC, verify ISO 3382-1."""
    hygiene.note_inspected(corpus_id)
    x = np.asarray(raw_1d, dtype=np.float64).reshape(-1)
    if x.size < int(0.10 * orig_sr):
        hygiene.note_rejected(corpus_id, "too_short_or_empty")
        return None
    if not np.all(np.isfinite(x)):
        hygiene.note_rejected(corpus_id, "non_finite_or_silent")
        return None
    pk = float(np.max(np.abs(x)))
    if pk <= 1e-9:
        hygiene.note_rejected(corpus_id, "non_finite_or_silent")
        return None
    if abs(float(np.mean(x))) / pk > 0.10:
        hygiene.note_rejected(corpus_id, "dc_corrupt")
        return None
    if _is_clipped(x):
        hygiene.note_rejected(corpus_id, "clipped_waveform")
        return None

    x48 = resample_mono_48k(x, orig_sr)
    x48 = x48 - float(np.mean(x48))
    if float(np.max(np.abs(x48))) <= 1e-9:
        hygiene.note_rejected(corpus_id, "non_finite_or_silent")
        return None

    raw_metrics = compute_iso3382_metrics(x48, TARGET_SR, orig_sr=orig_sr)
    if not raw_metrics.broadband.valid or raw_metrics.broadband.rt60_s is None or raw_metrics.broadband.inr_db < 35.0:
        hygiene.note_rejected(corpus_id, "low_inr_or_invalid_decay")
        return None
    if not (0.05 <= raw_metrics.broadband.rt60_s <= 15.0):
        hygiene.note_rejected(corpus_id, "rt60_out_of_bounds")
        return None
    valid_oct = sum(1 for v in raw_metrics.octaves.values() if v.valid)
    if valid_oct < 4:
        hygiene.note_rejected(corpus_id, "insufficient_octave_bands")
        return None

    # Standardize pre-delay to 10 ms (480 samples) before direct onset; never crop >1% of real acoustic energy
    onset = raw_metrics.direct_onset_idx
    cut_start = max(0, onset - PRE_DELAY_SAMPLES)
    tot_e = float(np.sum(x48 * x48))
    pre_crop_e = float(np.sum(x48[:cut_start] * x48[:cut_start])) / max(tot_e, 1e-24)
    if pre_crop_e > 0.01:
        hygiene.note_rejected(corpus_id, "ambiguous_pre_onset_energy")
        return None

    if onset >= PRE_DELAY_SAMPLES:
        aligned = x48[cut_start:]
    else:
        aligned = np.pad(x48, (PRE_DELAY_SAMPLES - onset, 0))

    keep_s = max(
        0.50,
        min(
            12.0,
            max(raw_metrics.broadband.crosspoint_s + 1.25, raw_metrics.broadband.rt60_s * 1.65),
        ),
    )
    keep_n = min(aligned.size, int(round((PRE_DELAY_MS * 1e-3 + keep_s) * TARGET_SR)))
    trimmed = aligned[:keep_n].copy()

    if keep_n < aligned.size and trimmed.size > 960:
        fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, 480)))
        trimmed[-480:] *= fade

    t_pk = float(np.max(np.abs(trimmed)))
    if t_pk <= 1e-9:
        hygiene.note_rejected(corpus_id, "non_finite_or_silent")
        return None
    norm = (trimmed * (PEAK_NORM_LINEAR / t_pk)).astype(np.float64)

    buf = io.BytesIO()
    sf.write(buf, norm, TARGET_SR, format="FLAC", subtype="PCM_24")
    flac_bytes = buf.getvalue()
    sha256 = hashlib.sha256(flac_bytes).hexdigest()

    # Re-decode exact stored FLAC and verify RT60 agrees with untrimmed raw measurement within 3%
    decoded, dec_sr = sf.read(io.BytesIO(flac_bytes), dtype="float64")
    assert dec_sr == TARGET_SR
    final_metrics = compute_iso3382_metrics(decoded, TARGET_SR, orig_sr=orig_sr)
    if not final_metrics.broadband.valid or final_metrics.broadband.rt60_s is None:
        hygiene.note_rejected(corpus_id, "post_flac_invalid")
        return None
    if abs(final_metrics.broadband.rt60_s - raw_metrics.broadband.rt60_s) / raw_metrics.broadband.rt60_s > 0.03:
        hygiene.note_rejected(corpus_id, "post_trim_rt60_drift")
        return None

    reg = CORPUS_REGISTRY[corpus_id]
    room_id = f"{corpus_id}__{slugify(room_slug)}"
    state_id = f"{corpus_id}__{slugify(acoustic_state_slug)}"

    row: dict[str, Any] = {
        "source_corpus": corpus_id,
        "license_spdx": reg.license_spdx,
        "license_url": reg.license_url,
        "source_doi_or_url": reg.source_doi_or_url,
        "room_id": room_id,
        "acoustic_state_id": state_id,
        "space_family": space_family_override or reg.space_family,
        "acoustics_type": acoustics_type,
        "source_file": source_file,
        "orig_sr": int(orig_sr),
        "orig_channels": int(orig_channels),
        "channel_extracted": int(channel_extracted),
        "audio_sha256": sha256,
        "_flac_bytes": flac_bytes,
    }
    row.update(final_metrics.to_flat_dict())
    assert_row_provenance_clean(row)
    hygiene.note_accepted(corpus_id)
    return row


def _select_diverse(items: list[dict[str, Any]], max_k: int) -> list[dict[str, Any]]:
    """Deterministic furthest-point selection in standardized (log10 RT60, DRR, C50) space."""
    if len(items) <= max_k:
        return items
    items = sorted(items, key=lambda r: (r["acoustic_state_id"], r["source_file"], r["channel_extracted"]))
    feats = np.array(
        [
            [
                math.log10(max(r["rt60_s"], 0.05)),
                float(r["drr_8ms_db"]) / 10.0,
                float(r["c50_db"]) / 10.0,
            ]
            for r in items
        ],
        dtype=np.float64,
    )
    med_idx = int(np.argsort(feats[:, 0])[len(items) // 2])
    chosen = [med_idx]
    min_dist = np.linalg.norm(feats - feats[med_idx], axis=1)
    min_dist[med_idx] = -1.0
    while len(chosen) < max_k:
        nxt = int(np.argmax(min_dist))
        if min_dist[nxt] <= 0.0:
            break
        chosen.append(nxt)
        d_new = np.linalg.norm(feats - feats[nxt], axis=1)
        min_dist = np.minimum(min_dist, d_new)
        min_dist[nxt] = -1.0
    return [items[i] for i in sorted(chosen)]


# ---------------------- Verified Clean Corpus Adapters ---------------------- #

def iter_ieee_ace(ace_dir: Path, hygiene: HygieneTracker) -> Iterator[dict[str, Any]]:
    single_dir = ace_dir / "Single"
    if not single_dir.exists():
        return
    for p in sorted(single_dir.rglob("*.wav")):
        if "rir" not in p.name.lower() or "noise" in p.name.lower():
            continue
        rel = p.relative_to(ace_dir)
        room, cfg = rel.parts[1], rel.parts[2]
        w, sr = sf.read(p, dtype="float64")
        n_ch = 1 if w.ndim == 1 else w.shape[1]
        w1 = w if w.ndim == 1 else w[:, 0]
        rec = standardize_and_encode_rir(w1, sr, n_ch, 0, "ieee_ace", room, f"{room}_cfg{cfg}", str(rel), hygiene)
        if rec:
            yield rec


def iter_openair_r1(openair_dir: Path, hygiene: HygieneTracker) -> Iterator[dict[str, Any]]:
    p = openair_dir / "openair_r1_nuclear_reactor_hall.wav"
    if not p.exists():
        return
    w, sr = sf.read(p, dtype="float64")
    n_ch = 1 if w.ndim == 1 else w.shape[1]
    w1 = w if w.ndim == 1 else w[:, 0]
    rec = standardize_and_encode_rir(
        w1, sr, n_ch, 0, "openair_r1_reactor", "r1_nuclear_reactor_hall", "r1_nuclear_reactor_hall", p.name, hygiene
    )
    if rec:
        yield rec


def iter_th_koeln(th_dir: Path, hygiene: HygieneTracker) -> Iterator[dict[str, Any]]:
    if not th_dir.exists():
        return
    for p in sorted(th_dir.glob("Omni_ir_earthworksM30_*.wav")):
        parts = p.stem.split("_")
        room = parts[3] if len(parts) >= 4 else p.stem
        w, sr = sf.read(p, dtype="float64")
        n_ch = 1 if w.ndim == 1 else w.shape[1]
        w1 = w if w.ndim == 1 else w[:, 0]
        rec = standardize_and_encode_rir(w1, sr, n_ch, 0, "th_koeln_srir", room, room, p.name, hygiene)
        if rec:
            yield rec


def iter_aachen_air(air_zip: Path, hygiene: HygieneTracker, max_per_room: int = 24) -> Iterator[dict[str, Any]]:
    if not air_zip.exists() or not zipfile.is_zipfile(air_zip):
        return
    room_alias = {
        "lecutre1": "lecture",
        "lecture1": "lecture",
        "lecture2": "lecture",
        "office1": "office",
        "stairway1": "stairway",
        "stairway2": "stairway",
        "stairway3": "stairway",
        "stairway4": "stairway",
    }
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with zipfile.ZipFile(air_zip) as zf:
        lic_txt = zf.read("AIR_1_4/license.txt").decode("utf-8", errors="replace")
        if "MIT License" not in lic_txt:
            raise ValueError("Aachen AIR license.txt missing MIT License header")
        for m in sorted(n for n in zf.namelist() if n.endswith(".mat") and not pathlib_hidden(n)):
            try:
                d = scipy.io.loadmat(io.BytesIO(zf.read(m)))
                h = np.asarray(d["h_air"], dtype=np.float64).reshape(-1)
                ai = d["air_info"]
                room_raw = str(ai["room"][0, 0].squeeze()).strip()
                sr = int(np.asarray(ai["fs"][0, 0]).squeeze())
                ch = int(np.asarray(ai["channel"][0, 0]).squeeze()) if "channel" in ai.dtype.names else 0
            except Exception:
                continue
            canon_room = room_alias.get(room_raw.lower(), room_raw.lower())
            fam = "concert_halls" if "aula" in canon_room else "university_rooms"
            rec = standardize_and_encode_rir(
                h, sr, 1, ch, "aachen_air", canon_room, room_raw, m, hygiene, space_family_override=fam
            )
            if rec:
                by_room[rec["room_id"]].append(rec)
    for rid in sorted(by_room):
        yield from _select_diverse(by_room[rid], max_per_room)


def iter_ok5(ok5_dir: Path, hygiene: HygieneTracker, max_per_room: int = 16) -> Iterator[dict[str, Any]]:
    if not ok5_dir.exists():
        return
    for p in sorted(p for p in ok5_dir.rglob("*.sofa") if not pathlib_hidden(str(p), ok5_dir)):
        room = p.stem
        cands: list[dict[str, Any]] = []
        try:
            with h5py.File(p, "r") as f:
                lic = str(f.attrs.get("License", ""))
                if "noncommercial" in lic.lower() or "sharealike" in lic.lower():
                    raise ValueError(f"Disallowed SOFA license in {p.name}: {lic}")
                ir = f["Data.IR"][:]
                sr = int(np.asarray(f["Data.SamplingRate"][()]).reshape(-1)[0])
        except ValueError:
            raise
        except Exception:
            continue
        n_m, n_r, _ = ir.shape
        ch_list = [0, 1, 3, 5] if n_r >= 6 else ([0, 2] if n_r >= 3 else [0])
        for m_idx in range(n_m):
            for ch in ch_list:
                rec = standardize_and_encode_rir(
                    ir[m_idx, ch, :], sr, n_r, ch, "ok5_workspaces", room, room, f"{p.name}#M{m_idx}_R{ch}", hygiene
                )
                if rec:
                    cands.append(rec)
        yield from _select_diverse(cands, max_per_room)


def iter_tu_ilmenau(tu_dir: Path, hygiene: HygieneTracker, max_per_room: int = 18) -> Iterator[dict[str, Any]]:
    if not tu_dir.exists():
        return
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(p for p in tu_dir.rglob("*.mat") if not pathlib_hidden(str(p), tu_dir)):
        try:
            d = scipy.io.loadmat(p)
            rec_obj = d["recordings"][0, 0]
            ir = np.asarray(rec_obj["ir"], dtype=np.float64)
            sr = int(np.asarray(rec_obj["fs"]).reshape(-1)[0])
        except Exception:
            continue
        # Canonicalize physical room from filename prefix (H1520a_0_0_0.mat -> H1520a, H3520_0_1_1.mat -> H3520),
        # bypassing upstream .mat struct typos ("H1520a6", "H2520") that otherwise leak across splits.
        room_name = p.stem.split("_")[0].strip()
        if ir.ndim == 1:
            ir = ir[:, None]
        n_ch = ir.shape[1]
        fam = "university_halls" if "lecture" in p.parent.name.lower() else "university_rooms"
        ch_list = [0, 3, 6] if n_ch >= 7 else [0]
        rel = str(p.relative_to(tu_dir))
        for ch in ch_list:
            rec = standardize_and_encode_rir(
                ir[:, ch], sr, n_ch, ch, "tu_ilmenau_srir", room_name, f"{room_name}_{p.stem}", f"{rel}#ch{ch}", hygiene, space_family_override=fam
            )
            if rec:
                by_room[rec["room_id"]].append(rec)
    for rid in sorted(by_room):
        yield from _select_diverse(by_room[rid], max_per_room)


def iter_motus(motus_dir: Path, hygiene: HygieneTracker, max_per_state: int = 16) -> Iterator[dict[str, Any]]:
    raw_dir = motus_dir / "raw_rirs"
    if not raw_dir.exists():
        return
    by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(p for p in raw_dir.rglob("*.wav") if not pathlib_hidden(str(p), raw_dir)):
        cfg = p.stem.split("_")[0]
        try:
            w, sr = sf.read(p, dtype="float64")
        except Exception:
            continue
        n_ch = 1 if w.ndim == 1 else w.shape[1]
        ch_list = [0, 8, 16, 24] if n_ch >= 25 else [0]
        for ch in ch_list:
            w1 = w if w.ndim == 1 else w[:, ch]
            rec = standardize_and_encode_rir(
                w1, sr, n_ch, ch, "motus_aalto", "aalto_motus_room", f"aalto_motus_cfg_{cfg}", f"{p.name}#ch{ch}", hygiene
            )
            if rec:
                by_state[cfg].append(rec)
    for cfg in sorted(by_state):
        yield from _select_diverse(by_state[cfg], max_per_state)


def iter_sauna(sauna_zip: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    if not sauna_zip.exists() or not zipfile.is_zipfile(sauna_zip):
        return
    cands: list[dict[str, Any]] = []
    with zipfile.ZipFile(sauna_zip) as zf:
        wavs = sorted(n for n in zf.namelist() if n.lower().endswith(".wav") and not pathlib_hidden(n))
        step = max(1, len(wavs) // 60)
        for name in wavs[::step]:
            try:
                w, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float64")
            except Exception:
                continue
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            w1 = w if w.ndim == 1 else w[:, 0]
            ts_tag = Path(name).stem.replace("IR_Sauna_test_meas_", "")
            rec = standardize_and_encode_rir(w1, sr, n_ch, 0, "sauna_aalto", "aalto_timber_sauna", f"sauna_{ts_tag}", name, hygiene)
            if rec:
                cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_mrtd(mrtd_dir: Path, hygiene: HygieneTracker, max_per_suite: int = 36) -> Iterator[dict[str, Any]]:
    if not mrtd_dir.exists():
        return
    for p in sorted(mrtd_dir.glob("*.sofa")):
        suite = p.stem.split("_zoom_")[0]
        try:
            with h5py.File(p, "r") as f:
                ir = f["Data.IR"][:]
                sr = int(np.asarray(f["Data.SamplingRate"][()]).reshape(-1)[0])
        except Exception:
            continue
        n_m, n_r, _ = ir.shape
        cands: list[dict[str, Any]] = []
        for m_idx in range(n_m):
            rec = standardize_and_encode_rir(
                ir[m_idx, 0, :], sr, n_r, 0, "mrtd_coupled", suite, f"{suite}_pos{m_idx:03d}", f"{p.name}#M{m_idx}_ch0", hygiene, acoustics_type="coupled_spaces"
            )
            if rec:
                cands.append(rec)
        yield from _select_diverse(cands, max_per_suite)


def iter_dechorate(h5_path: Path, hygiene: HygieneTracker, max_per_cfg: int = 12) -> Iterator[dict[str, Any]]:
    if not h5_path.exists():
        return
    try:
        f = h5py.File(h5_path, "r")
    except Exception:
        return
    with f:
        root = f["rir"] if "rir" in f else f
        for room_code in sorted(root.keys()):
            obj = root[room_code]
            cands: list[dict[str, Any]] = []
            if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                arr = np.asarray(obj[:], dtype=np.float64)
                n_mics, n_srcs = arr.shape[1], arr.shape[2]
                mic_idxs = sorted({0, n_mics // 4, n_mics // 2, (3 * n_mics) // 4, n_mics - 1})
                src_idxs = sorted({0, n_srcs // 2, n_srcs - 1})
                for s_idx in src_idxs:
                    for m_idx in mic_idxs:
                        rec = standardize_and_encode_rir(
                            arr[:, m_idx, s_idx],
                            48000,
                            n_mics,
                            m_idx,
                            "dechorate",
                            "bar_ilan_acoustic_lab",
                            f"dechorate_wallcfg_{room_code}",
                            f"{h5_path.name}::{room_code}[m={m_idx},s={s_idx}]",
                            hygiene,
                        )
                        if rec:
                            cands.append(rec)
            yield from _select_diverse(cands, max_per_cfg)


def iter_ir64_car(car_zip: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    if not car_zip.exists() or not zipfile.is_zipfile(car_zip):
        return
    cands: list[dict[str, Any]] = []
    with zipfile.ZipFile(car_zip) as zf:
        readme = zf.read("README.txt").decode("utf-8", errors="replace")
        if "CC BY 4.0" not in readme or "noncommercial" in readme.lower():
            raise ValueError("IR64-CAR README license verification failed")
        for name in sorted(n for n in zf.namelist() if n.lower().endswith(".wav") and not pathlib_hidden(n)):
            try:
                w, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float64")
            except Exception:
                continue
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            ch_list = [0, 16, 32, 48] if n_ch >= 49 else [0]
            for ch in ch_list:
                w1 = w if w.ndim == 1 else w[:, ch]
                rec = standardize_and_encode_rir(
                    w1, sr, n_ch, ch, "ir64_car", "peugeot_208_cabin", f"peugeot_208_{Path(name).stem}", f"{name}#ch{ch}", hygiene
                )
                if rec:
                    cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_churchir(church_zip: Path, hygiene: HygieneTracker, max_total: int = 36) -> Iterator[dict[str, Any]]:
    if not church_zip.exists() or not zipfile.is_zipfile(church_zip):
        return
    cands: list[dict[str, Any]] = []
    with zipfile.ZipFile(church_zip) as zf:
        # Use dedicated OMNI/ folder (uncolored reference omni mic across church positions)
        omnis = sorted(n for n in zf.namelist() if n.startswith("OMNI/") and n.lower().endswith(".wav") and not pathlib_hidden(n))
        for name in omnis:
            try:
                w, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float64")
            except Exception:
                continue
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            w1 = w if w.ndim == 1 else w[:, 0]
            rec = standardize_and_encode_rir(
                w1, sr, n_ch, 0, "churchir", "churchir_sanctuary", f"churchir_{Path(name).stem}", name, hygiene
            )
            if rec:
                cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_detmold(det_zip: Path, hygiene: HygieneTracker, max_per_hall: int = 28) -> Iterator[dict[str, Any]]:
    if not det_zip.exists() or not zipfile.is_zipfile(det_zip):
        return
    by_hall: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with zipfile.ZipFile(det_zip) as zf:
        # SetA_SingleSources/Data/<Hall>/OpenArray/*.wav (reference NTi M2010 omnidirectional open array)
        wavs = sorted(
            n for n in zf.namelist()
            if n.startswith("SetA_SingleSources/Data/")
            and "/OpenArray/" in n
            and n.lower().endswith(".wav")
            and not pathlib_hidden(n)
        )
        for name in wavs:
            hall = Path(name).parts[2]  # Brahmssaal, KonzertHaus, SommerTheater
            try:
                w, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float64")
            except Exception:
                continue
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            w1 = w if w.ndim == 1 else w[:, 0]
            state = f"{hall}_{Path(name).stem}"
            # Detmold KonzertHaus RevC2-RevC7 use active electro-acoustic reverberation enhancement
            is_assisted = bool(re.search(r"RevC[2-7]", Path(name).stem, re.I))
            atype = "assisted_reverb" if is_assisted else "natural"
            rec = standardize_and_encode_rir(
                w1, sr, n_ch, 0, "detmold_srir", hall, state, name, hygiene, acoustics_type=atype
            )
            if rec:
                by_hall[rec["room_id"]].append(rec)
    for rid in sorted(by_hall):
        yield from _select_diverse(by_hall[rid], max_per_hall)


def _canonicalize_dh_room(raw_room: str) -> str:
    """Collapse location/repeat suffixes (L1..L8, again, of4112/office4112) to physical rooms."""
    s = raw_room.strip()
    low = s.lower()
    # Strip trailing L<digits>(again<digits>?)?
    base = re.sub(r"l\d+(?:again\d*)?$", "", low)
    if base.startswith("of411"):
        base = "office" + base[2:]
    if base == "home4115":
        base = "office4115"
    if base == "openstair":
        base = "stair"
    return base or low


def iter_darmstadt_helsinki(dh_zip: Path, hygiene: HygieneTracker, max_per_room: int = 16) -> Iterator[dict[str, Any]]:
    if not dh_zip.exists() or not zipfile.is_zipfile(dh_zip):
        return
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with zipfile.ZipFile(dh_zip) as zf:
        cutrirs = sorted(n for n in zf.namelist() if n.endswith("_cutrir.wav") and not pathlib_hidden(n))
        # Group by canonical physical room first and cap raw reads per room to keep build fast
        grouped_files: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for n in cutrirs:
            m = re.match(r"recorded_([^_]+)", Path(n).stem)
            raw_rm = m.group(1) if m else Path(n).parent.name
            canon = _canonicalize_dh_room(raw_rm)
            grouped_files[canon].append((n, raw_rm))

        for canon in sorted(grouped_files):
            flist = grouped_files[canon]
            # Evenly stride up to 48 candidates per physical room across all locations/devices
            step = max(1, len(flist) // 48)
            for n, raw_rm in flist[::step]:
                try:
                    w, sr = sf.read(io.BytesIO(zf.read(n)), dtype="float64")
                except Exception:
                    continue
                n_ch = 1 if w.ndim == 1 else w.shape[1]
                w1 = w if w.ndim == 1 else w[:, 0]
                fam = "residential_rooms" if canon.startswith("home") else "field_rooms"
                rec = standardize_and_encode_rir(
                    w1, sr, n_ch, 0, "darmstadt_helsinki", canon, raw_rm, n, hygiene, space_family_override=fam
                )
                if rec:
                    by_room[rec["room_id"]].append(rec)
    for rid in sorted(by_room):
        yield from _select_diverse(by_room[rid], max_per_room)


def iter_homula_rir(homula_zip: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    if not homula_zip.exists() or not zipfile.is_zipfile(homula_zip):
        return
    cands: list[dict[str, Any]] = []
    with zipfile.ZipFile(homula_zip) as zf:
        # Use spatially distributed audience Higher-Order Microphones across rows 1..5 (50 positions x 2 sources)
        wavs = sorted(
            n for n in zf.namelist()
            if "/hom/" in n and n.lower().endswith(".wav") and not pathlib_hidden(n)
        )
        for name in wavs:
            try:
                w, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float64")
            except Exception:
                continue
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            w1 = w if w.ndim == 1 else w[:, 0]
            rec = standardize_and_encode_rir(
                w1, sr, n_ch, 0, "homula_rir", "polimi_seminar_room", f"polimi_{Path(name).stem}", name, hygiene
            )
            if rec:
                cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_st_nicholas_chapel(chapel_dir: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    zip_path = chapel_dir / "impulse_responses.zip"
    lic_path = chapel_dir / "LICENSE.txt"
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        return
    if not lic_path.exists():
        raise ValueError("St. Nicholas Chapel LICENSE.txt missing")
    lic_txt = lic_path.read_text(encoding="utf-8", errors="replace")
    if "CC BY 4.0" not in lic_txt or "noncommercial" in lic_txt.lower() or "sharealike" in lic_txt.lower():
        raise ValueError("St. Nicholas Chapel LICENSE.txt verification failed")
    cands: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        wavs = sorted(n for n in zf.namelist() if n.lower().endswith(".wav") and not pathlib_hidden(n))
        for name in wavs:
            try:
                w, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float64")
            except Exception:
                continue
            # 4-ch FuMa B-format (W, X, Y, Z): channel 0 is omnidirectional W
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            w1 = w if w.ndim == 1 else w[:, 0]
            rec = standardize_and_encode_rir(
                w1, sr, n_ch, 0, "st_nicholas_chapel", "aachen_cathedral_st_nicholas_chapel",
                f"st_nicholas_{Path(name).stem}", name, hygiene,
            )
            if rec:
                cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_meshrir(meshrir_dir: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    zip_path = meshrir_dir / "S1-M3969_npy.zip"
    slice_dir = meshrir_dir / "S1-M3969_slice"
    lic_path = meshrir_dir / "LICENSE"
    if not lic_path.exists():
        return
    lic_txt = lic_path.read_text(encoding="utf-8", errors="replace")
    if "Attribution 4.0 International" not in lic_txt or "noncommercial" in lic_txt.lower() or "sharealike" in lic_txt.lower():
        raise ValueError("MeshRIR LICENSE verification failed")
    cands: list[dict[str, Any]] = []
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        with zipfile.ZipFile(zip_path) as zf:
            npys = sorted(
                n for n in zf.namelist()
                if Path(n).name.startswith("ir_") and n.lower().endswith(".npy") and not pathlib_hidden(n)
            )
            step = max(1, len(npys) // 96)
            for name in npys[::step]:
                try:
                    arr = np.load(io.BytesIO(zf.read(name)))
                except Exception:
                    continue
                arr = np.asarray(arr, dtype=np.float64)
                w1 = arr[0] if arr.ndim == 2 else arr.reshape(-1)
                idx_str = Path(name).stem.split("_")[-1]
                rec = standardize_and_encode_rir(
                    w1, 48000, 1, 0, "meshrir", "utokyo_meshrir_lab", f"meshrir_s1_m{idx_str}", name, hygiene
                )
                if rec:
                    cands.append(rec)
    elif slice_dir.exists():
        for p in sorted(slice_dir.glob("ir_*.npy")):
            try:
                arr = np.load(p)
            except Exception:
                continue
            arr = np.asarray(arr, dtype=np.float64)
            w1 = arr[0] if arr.ndim == 2 else arr.reshape(-1)
            idx_str = p.stem.split("_")[-1]
            rec = standardize_and_encode_rir(
                w1, 48000, 1, 0, "meshrir", "utokyo_meshrir_lab", f"meshrir_s1_m{idx_str}", f"S1-M3969_npy.zip::{p.name}", hygiene
            )
            if rec:
                cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_flair(mat_path: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    if not mat_path.exists():
        return
    try:
        d = scipy.io.loadmat(mat_path)
        fs = int(np.asarray(d["fs"]).squeeze())
        rirs = np.asarray(d["rirs"], dtype=np.float64)
    except Exception:
        return
    cands: list[dict[str, Any]] = []
    n_mics, n_srcs = rirs.shape[1], rirs.shape[2]
    step = max(1, n_mics // 45)
    for s_idx in range(n_srcs):
        for m_idx in range(0, n_mics, step):
            rec = standardize_and_encode_rir(
                rirs[:, m_idx, s_idx], fs, 1, 0, "flair", "flair_calibrated_room",
                f"flair_s{s_idx}_m{m_idx:03d}", f"{mat_path.name}::rirs[m={m_idx},s={s_idx}]", hygiene,
            )
            if rec:
                cands.append(rec)
    yield from _select_diverse(cands, max_total)


def iter_nbi_auditorium(h5_path: Path, hygiene: HygieneTracker, max_total: int = 24) -> Iterator[dict[str, Any]]:
    if not h5_path.exists():
        return
    cands: list[dict[str, Any]] = []
    try:
        with h5py.File(h5_path, "r") as f:
            for line_key in ("line01", "line02", "line03"):
                if line_key not in f or "impulse_response" not in f[line_key]:
                    continue
                arr = np.asarray(f[line_key]["impulse_response"][:], dtype=np.float64)
                n_pos = arr.shape[0]
                step = max(1, n_pos // 25)
                for p_idx in range(0, n_pos, step):
                    rec = standardize_and_encode_rir(
                        arr[p_idx], 48000, 1, 0, "nbi_auditorium", "nbi_auditorium_a",
                        f"nbi_{line_key}_p{p_idx:03d}", f"{h5_path.name}::{line_key}[{p_idx}]", hygiene,
                    )
                    if rec:
                        cands.append(rec)
    except Exception:
        return
    yield from _select_diverse(cands, max_total)


def iter_arni(arni_dir: Path, hygiene: HygieneTracker, max_per_bin: int = 12) -> Iterator[dict[str, Any]]:
    """Ingest stratified Arni variable-acoustics panel states spanning 0..55 closed panels."""
    wav_dir = arni_dir / "wavs"
    if not wav_dir.exists():
        return
    by_bin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(wav_dir.glob("IR_numClosed_*.wav")):
        m = re.search(r"numClosed_(\d+)_numComb_(\d+)_mic_(\d+)_sweep_(\d+)", p.name)
        if not m:
            continue
        nc, comb, mic, _ = map(int, m.groups())
        try:
            w, sr = sf.read(p, dtype="float64")
        except Exception:
            continue
        n_ch = 1 if w.ndim == 1 else w.shape[1]
        w1 = w if w.ndim == 1 else w[:, 0]
        if nc <= 5:
            bkey = "00_05"
        elif nc <= 15:
            bkey = "06_15"
        elif nc <= 25:
            bkey = "16_25"
        elif nc <= 35:
            bkey = "26_35"
        elif nc <= 45:
            bkey = "36_45"
        else:
            bkey = "46_55"
        rec = standardize_and_encode_rir(
            w1, sr, n_ch, 0, "arni_aalto", "aalto_arni_var_acoustics",
            f"arni_closed{nc:02d}_comb{comb}_mic{mic}", p.name, hygiene,
        )
        if rec:
            by_bin[bkey].append(rec)
    for bkey in sorted(by_bin):
        yield from _select_diverse(by_bin[bkey], max_per_bin)


def iter_but_reverbdb(but_dir: Path, hygiene: HygieneTracker, max_per_room: int = 24) -> Iterator[dict[str, Any]]:
    """Ingest all 9 real Czech rooms from BUT ReverbDB RIR-Only (v00 sweeps only, zero speech/noise)."""
    ext_dir = but_dir / "extracted"
    if not ext_dir.exists():
        return
    readme_path = ext_dir / "read_me.txt"
    if not readme_path.exists():
        raise ValueError("BUT ReverbDB read_me.txt missing")
    readme_txt = readme_path.read_text(encoding="utf-8", errors="replace")
    if "Creative Commons Attribution 4.0 International License" not in readme_txt or "noncommercial" in readme_txt.lower():
        raise ValueError("BUT ReverbDB read_me.txt license verification failed")

    fam_map = {
        "Hotel_SkalskyDvur_Room112": "hotel_room",
        "Hotel_SkalskyDvur_ConferenceRoom2": "conference_hall",
        "VUT_FIT_L227": "stairwell",
        "VUT_FIT_D105": "university_halls",
        "VUT_FIT_E112": "university_halls",
        "VUT_FIT_C236": "university_rooms",
        "VUT_FIT_L207": "university_rooms",
        "VUT_FIT_L212": "university_rooms",
        "VUT_FIT_Q301": "university_rooms",
    }

    for room_dir in sorted(p for p in ext_dir.iterdir() if p.is_dir() and not pathlib_hidden(str(p), ext_dir)):
        room_name = room_dir.name
        fam = fam_map.get(room_name, "university_rooms")
        wavs = sorted(
            p for p in room_dir.rglob("*.v00.wav")
            if p.parent.name.upper() == "RIR" and not pathlib_hidden(str(p), ext_dir)
        )
        if not wavs:
            continue
        # Evenly stride up to ~72 candidate speaker-mic pairs per room before furthest-point selection
        step = max(1, len(wavs) // 72)
        cands: list[dict[str, Any]] = []
        for p in wavs[::step]:
            try:
                w, sr = sf.read(p, dtype="float64")
            except Exception:
                continue
            n_ch = 1 if w.ndim == 1 else w.shape[1]
            w1 = w if w.ndim == 1 else w[:, 0]
            rel = str(p.relative_to(ext_dir))
            spk_id = p.parts[-4] if len(p.parts) >= 4 else "spk"
            mic_id = p.parts[-3] if len(p.parts) >= 3 else "mic"
            rec = standardize_and_encode_rir(
                w1, sr, n_ch, 0, "but_reverbdb", room_name, f"{room_name}_{spk_id}_m{mic_id}",
                rel, hygiene, space_family_override=fam,
            )
            if rec:
                cands.append(rec)
        yield from _select_diverse(cands, max_per_room)


def assign_room_disjoint_splits(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Deterministically assign every physical room_id to train (~70%), val (~15%), or test (~15%)."""
    rooms_meta: dict[str, dict[str, Any]] = {}
    by_room: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_room[r["room_id"]].append(r)

    for rid, rlist in by_room.items():
        rooms_meta[rid] = {
            "room_id": rid,
            "corpus": rlist[0]["source_corpus"],
            "space_family": rlist[0]["space_family"],
            "rt_med": float(np.median([x["rt60_s"] for x in rlist])),
            "n": len(rlist),
        }

    room_split: dict[str, str] = {}
    remaining: list[dict[str, Any]] = []
    for rid, info in sorted(rooms_meta.items()):
        if info["corpus"] in ("ieee_ace", "openair_r1_reactor"):
            room_split[rid] = "test"
        elif info["corpus"] in ("dechorate", "motus_aalto", "arni_aalto", "ok5_workspaces", "mrtd_coupled"):
            # Keep variable-acoustics chambers and overlapping Aalto Otakaari 5 / Acoustics Lab corpora
            # strictly together in train so val/test have zero physical-building/campus overlap with train.
            room_split[rid] = "train"
        else:
            remaining.append(info)

    remaining.sort(key=lambda x: (x["space_family"], x["rt_med"], x["room_id"]))
    # Balanced split across the remaining independent room groups (~55% train, ~22% val, ~23% test)
    # so val and test remain rich and multi-institutional while train holds Otakaari 5 + variable labs.
    pattern = ("train", "val", "train", "test", "train", "val", "train", "test", "train")
    for idx, info in enumerate(remaining):
        room_split[info["room_id"]] = pattern[idx % len(pattern)]

    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rid in sorted(by_room):
        sp = room_split[rid]
        for idx, rec in enumerate(by_room[rid]):
            rec = dict(rec)
            rec["split"] = sp
            rec["id"] = f"{rid}__{idx:04d}"
            split_rows[sp].append(rec)

    verify_room_disjoint_splits(split_rows)
    return split_rows


def write_hf_parquet(split_rows: dict[str, list[dict[str, Any]]], out_dir: Path) -> dict[str, Any]:
    """Write Hugging Face datasets.Audio-compatible Parquet shards (<= 100 MiB/shard)."""
    data_dir = out_dir / "hf_dataset" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for old in data_dir.glob("*.parquet"):
        old.unlink()

    meta_cols = [
        "id",
        "split",
        "source_corpus",
        "license_spdx",
        "license_url",
        "source_doi_or_url",
        "room_id",
        "acoustic_state_id",
        "space_family",
        "acoustics_type",
        "source_file",
        "orig_sr",
        "orig_channels",
        "channel_extracted",
        "audio_sha256",
        "sr",
        "duration_s",
        "direct_peak_idx",
        "direct_onset_idx",
        "direct_arrival_ms",
        "edt_s",
        "t20_s",
        "t30_s",
        "rt60_s",
        "rt60_method",
        "inr_db",
        "r2",
        "crosspoint_s",
        "drr_8ms_db",
        "drr_2p5ms_db",
        "c50_db",
        "c80_db",
        "d50_pct",
    ]
    for fc in OCTAVE_BANDS_HZ:
        meta_cols.extend([
            f"rt60_{fc}hz_s",
            f"t20_{fc}hz_s",
            f"t30_{fc}hz_s",
            f"edt_{fc}hz_s",
            f"inr_{fc}hz_db",
            f"r2_{fc}hz",
        ])

    hf_features = {
        "id": {"dtype": "string", "_type": "Value"},
        "split": {"dtype": "string", "_type": "Value"},
        "audio": {"sampling_rate": TARGET_SR, "mono": True, "decode": True, "_type": "Audio"},
    }
    str_cols = {
        "id", "split", "source_corpus", "license_spdx", "license_url", "source_doi_or_url",
        "room_id", "acoustic_state_id", "space_family", "acoustics_type", "source_file", "audio_sha256", "rt60_method",
    }
    int_cols = {"orig_sr", "orig_channels", "channel_extracted", "sr", "direct_peak_idx", "direct_onset_idx"}
    for c in meta_cols:
        if c in hf_features:
            continue
        if c in str_cols:
            hf_features[c] = {"dtype": "string", "_type": "Value"}
        elif c in int_cols:
            hf_features[c] = {"dtype": "int64", "_type": "Value"}
        else:
            hf_features[c] = {"dtype": "float64", "_type": "Value"}

    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    fields = [
        pa.field("id", pa.string()),
        pa.field("split", pa.string()),
        pa.field("audio", audio_type),
    ]
    for c in meta_cols:
        if c in ("id", "split"):
            continue
        if c in str_cols:
            fields.append(pa.field(c, pa.string()))
        elif c in int_cols:
            fields.append(pa.field(c, pa.int64()))
        else:
            fields.append(pa.field(c, pa.float64()))

    schema = pa.schema(
        fields,
        metadata={b"huggingface": json.dumps({"info": {"features": hf_features}}).encode("utf-8")},
    )

    shard_stats: dict[str, Any] = {}
    total_bytes = 0
    for split in ("train", "val", "test"):
        rows = split_rows[split]
        shards: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        cur_bytes = 0
        for r in rows:
            sz = len(r["_flac_bytes"])
            if cur and cur_bytes + sz > 100 * 1024 * 1024:
                shards.append(cur)
                cur = []
                cur_bytes = 0
            cur.append(r)
            cur_bytes += sz
        if cur:
            shards.append(cur)

        shard_paths = []
        for si, srows in enumerate(shards):
            cols: dict[str, list[Any]] = {
                "id": [r["id"] for r in srows],
                "split": [r["split"] for r in srows],
                "audio": [{"bytes": r["_flac_bytes"], "path": f"{r['id']}.flac"} for r in srows],
            }
            for c in meta_cols:
                if c in ("id", "split"):
                    continue
                cols[c] = [r.get(c) for r in srows]
            tbl = pa.Table.from_pydict(cols, schema=schema)
            p = data_dir / f"{split}-{si:05d}-of-{len(shards):05d}.parquet"
            pq.write_table(tbl, p, compression="zstd")
            total_bytes += p.stat().st_size
            shard_paths.append({"file": p.name, "rows": len(srows), "mb": round(p.stat().st_size / (1024 * 1024), 2)})
        shard_stats[split] = {
            "n_rirs": len(rows),
            "n_rooms": len({r["room_id"] for r in rows}),
            "n_states": len({r["acoustic_state_id"] for r in rows}),
            "shards": shard_paths,
        }

    return {"total_parquet_mb": round(total_bytes / (1024 * 1024), 2), "splits": shard_stats}


def compute_ace_oracle_rows(ace_dir: Path) -> list[dict[str, Any]]:
    p1 = ace_dir / "Data" / "20150814T154139_Corpus_Mean_DRRs_and_T60s.csv"
    p2 = ace_dir / "Data" / "20150225T195903_test_t60_DRR_measurement_results.csv"
    if not (p1.exists() and p2.exists()):
        return []
    code_map: dict[tuple[str, float], tuple[str, int]] = {}
    with p1.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) > 9 and row[0].strip() == "Crucif" and int(row[4].strip()) == 1:
                code_map[(row[1].strip(), round(float(row[7].strip()), 3))] = (row[2].strip(), int(row[3].strip()))
    gt_map: dict[tuple[str, int], dict[str, float]] = {}
    with p2.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) >= 32 and row[7].strip() == "Crucif" and row[12].strip() == "1" and row[10].strip() == "1":
                fb_drr = float(row[22].strip())
                hit = code_map.get((row[3].strip(), round(fb_drr, 3)))
                if hit:
                    gt_map[hit] = {
                        "fb_drr": fb_drr,
                        "fb_t30_iso": float(row[25].strip()),
                        "fb_t20_iso": float(row[26].strip()),
                    }
    out = []
    for p in sorted((ace_dir / "Single").rglob("*.wav")):
        if "rir" not in p.name.lower() or "noise" in p.name.lower():
            continue
        rel = p.relative_to(ace_dir)
        gt = gt_map[(rel.parts[1], int(rel.parts[2]))]
        w, sr = sf.read(p, dtype="float64")
        if w.ndim > 1:
            w = w[:, 0]
        m = compute_iso3382_metrics(w, sr)
        out.append({
            "room": rel.parts[1],
            "cfg": int(rel.parts[2]),
            "gt_fb_t30_iso": gt["fb_t30_iso"],
            "est_fb_t30": m.broadband.t30_s,
            "gt_fb_t20_iso": gt["fb_t20_iso"],
            "est_fb_t20": m.broadband.t20_s,
            "gt_fb_drr": gt["fb_drr"],
            "est_fb_drr_8ms": m.drr_8ms_db,
        })
    return out


def build_example_edcs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick 5 representative T30 RIRs spanning car cabin / dry booth -> office -> hall -> church."""
    pool = [r for r in rows if r["rt60_method"] == "T30" and r["duration_s"] >= r["rt60_s"] * 0.9]
    ordered = sorted(pool if len(pool) >= 5 else rows, key=lambda r: r["rt60_s"])
    quantiles = [0.01, 0.25, 0.60, 0.90, 0.99]
    picks = []
    seen_rooms: set[str] = set()
    for q in quantiles:
        idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        cand = ordered[idx]
        while cand["room_id"] in seen_rooms and idx + 1 < len(ordered):
            idx += 1
            cand = ordered[idx]
        seen_rooms.add(cand["room_id"])
        w, sr = sf.read(io.BytesIO(cand["_flac_bytes"]), dtype="float64")
        _, onset = find_direct_arrival(w, sr)
        _, edc_db, _, _, _ = schroeder_band_decay(w[onset:], sr)
        t_s = np.arange(edc_db.size, dtype=np.float64) / float(sr)
        step = max(1, edc_db.size // 400)
        picks.append({
            "label": f"{cand['room_id']} (T30={cand['rt60_s']:.2f}s, DRR={cand['drr_8ms_db']:+.1f}dB)",
            "t_s": t_s[::step].tolist(),
            "edc_db": edc_db[::step].tolist(),
        })
    return picks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openrir-build", description="Build OpenRIR-CCBY 48 kHz FLAC HF Parquet")
    parser.add_argument("--out", default="dataset_v1")
    parser.add_argument(
        "--l2-cache",
        default=os.environ.get("OPENRIR_L2_CACHE", "data_cache"),
    )
    parser.add_argument("--cache", default="/tmp/openrir_ccby_cache")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    l2 = Path(args.l2_cache)
    cache = Path(args.cache)

    hygiene = HygieneTracker()
    all_rows: list[dict[str, Any]] = []
    seen_sha: set[str] = set()

    def _ingest(name: str, iterator: Iterator[dict[str, Any]]) -> None:
        added = 0
        rooms: set[str] = set()
        for rec in iterator:
            if rec["audio_sha256"] in seen_sha:
                hygiene.note_rejected(name, "exact_duplicate_sha256")
                continue
            seen_sha.add(rec["audio_sha256"])
            all_rows.append(rec)
            rooms.add(rec["room_id"])
            added += 1
        print(f"[INGEST] {name:22s}: +{added:4d} RIRs across {len(rooms):2d} physical rooms")

    _ingest("ieee_ace", iter_ieee_ace(l2 / "ace", hygiene))
    _ingest("openair_r1_reactor", iter_openair_r1(l2 / "openair", hygiene))
    _ingest("ok5_workspaces", iter_ok5(l2 / "ccby_rirs" / "ok5_18622201", hygiene, max_per_room=16))
    _ingest("tu_ilmenau_srir", iter_tu_ilmenau(l2 / "ccby_rirs" / "tu_ilmenau_6541444", hygiene, max_per_room=18))
    _ingest("motus_aalto", iter_motus(l2 / "ccby_rirs" / "motus_4923187", hygiene, max_per_state=12))
    _ingest("arni_aalto", iter_arni(cache / "arni", hygiene, max_per_bin=12))
    _ingest("aachen_air", iter_aachen_air(cache / "aachen_air" / "air_database_release_1_4.zip", hygiene, max_per_room=24))
    _ingest("th_koeln_srir", iter_th_koeln(cache / "th_koeln", hygiene))
    _ingest("sauna_aalto", iter_sauna(cache / "sauna" / "1s_IRs_02_2025.zip", hygiene, max_total=24))
    _ingest("mrtd_coupled", iter_mrtd(cache / "mrtd", hygiene, max_per_suite=24))
    _ingest("dechorate", iter_dechorate(cache / "dechorate" / "dechorate_rir_processed.hdf5", hygiene, max_per_cfg=8))
    _ingest("ir64_car", iter_ir64_car(cache / "ir64_car" / "dataset.zip", hygiene, max_total=24))
    _ingest("churchir", iter_churchir(cache / "churchir" / "ChurchIR.zip", hygiene, max_total=24))
    _ingest("st_nicholas_chapel", iter_st_nicholas_chapel(cache / "st_nicholas_chapel", hygiene, max_total=24))
    _ingest("detmold_srir", iter_detmold(cache / "detmold" / "DetmoldSRIR_v01.zip", hygiene, max_per_hall=24))
    _ingest("darmstadt_helsinki", iter_darmstadt_helsinki(cache / "darmstadt_helsinki" / "RIR_samples_2018_summer-autumn.zip", hygiene, max_per_room=16))
    _ingest("meshrir", iter_meshrir(cache / "meshrir", hygiene, max_total=24))
    _ingest("homula_rir", iter_homula_rir(cache / "homula_rir" / "HOMULA-RIR.zip", hygiene, max_total=24))
    _ingest("nbi_auditorium", iter_nbi_auditorium(cache / "nbi_auditorium" / "rir_NBI_line.h5", hygiene, max_total=24))
    _ingest("flair", iter_flair(cache / "flair" / "data_FLAIR.mat", hygiene, max_total=24))
    _ingest("but_reverbdb", iter_but_reverbdb(cache / "but_reverbdb", hygiene, max_per_room=24))

    if not all_rows:
        raise SystemExit("No valid RIRs ingested!")

    split_rows = assign_room_disjoint_splits(all_rows)
    parquet_info = write_hf_parquet(split_rows, out_dir)

    ace_oracle = compute_ace_oracle_rows(l2 / "ace")
    # Also compute packaged-FLAC ACE oracle error directly from stored test rows
    ace_gt_by_rel = {(f"Single/{x['room']}/{x['cfg']}", x["room"], x["cfg"]): x for x in ace_oracle}
    ace_pkg_t30_errs, ace_pkg_t20_errs, ace_pkg_drr_errs = [], [], []
    for r in split_rows["test"]:
        if r["source_corpus"] != "ieee_ace":
            continue
        parts = Path(r["source_file"]).parts
        key = (f"Single/{parts[1]}/{parts[2]}", parts[1], int(parts[2]))
        gt = ace_gt_by_rel.get(key)
        if gt and r.get("t30_s") is not None and r.get("t20_s") is not None:
            ace_pkg_t30_errs.append(abs(r["t30_s"] - gt["gt_fb_t30_iso"]) / gt["gt_fb_t30_iso"] * 100.0)
            ace_pkg_t20_errs.append(abs(r["t20_s"] - gt["gt_fb_t20_iso"]) / gt["gt_fb_t20_iso"] * 100.0)
            ace_pkg_drr_errs.append(abs(r["drr_8ms_db"] - gt["gt_fb_drr"]))
    example_edcs = build_example_edcs(all_rows)
    qa_path = render_qa_contact_sheet(
        [r for sp in ("train", "val", "test") for r in split_rows[sp]],
        ace_oracle,
        example_edcs,
        out_dir / "qa_acoustic_audit.png",
    )

    by_corpus: dict[str, dict[str, Any]] = {}
    for c in sorted({r["source_corpus"] for r in all_rows}):
        sub = [r for r in all_rows if r["source_corpus"] == c]
        rts = [r["rt60_s"] for r in sub]
        drrs = [r["drr_8ms_db"] for r in sub]
        by_corpus[c] = {
            "license_spdx": sub[0]["license_spdx"],
            "n_rirs": len(sub),
            "n_rooms": len({r["room_id"] for r in sub}),
            "n_states": len({r["acoustic_state_id"] for r in sub}),
            "rt60_min_s": round(min(rts), 3),
            "rt60_median_s": round(float(np.median(rts)), 3),
            "rt60_max_s": round(max(rts), 3),
            "drr_min_db": round(min(drrs), 2),
            "drr_max_db": round(max(drrs), 2),
        }

    hygiene_dict = hygiene.to_dict()
    (out_dir / "hygiene_rejection_log.json").write_text(json.dumps(hygiene_dict, indent=2), encoding="utf-8")

    summary = {
        "n_rirs": len(all_rows),
        "n_corpora": len(by_corpus),
        "n_room_groups": len({r["room_id"] for r in all_rows}),
        "n_acoustic_states": len({r["acoustic_state_id"] for r in all_rows}),
        "otakaari_5_locked_split": "train",
        "octave_bands_hz": list(OCTAVE_BANDS_HZ),
        "rt60_range_s": [round(min(r["rt60_s"] for r in all_rows), 3), round(max(r["rt60_s"] for r in all_rows), 3)],
        "drr_8ms_range_db": [round(min(r["drr_8ms_db"] for r in all_rows), 2), round(max(r["drr_8ms_db"] for r in all_rows), 2)],
        "parquet": parquet_info,
        "by_corpus": by_corpus,
        "hygiene_totals": {
            "inspected": hygiene_dict["total_inspected"],
            "accepted_pre_curation": hygiene_dict["total_accepted_pre_curation"],
            "rejected": hygiene_dict["total_rejected"],
            "reasons": hygiene_dict["totals_by_reason"],
        },
        "ace_oracle_summary": {
            "raw_wav_n": len(ace_oracle),
            "raw_wav_t30_median_rel_err_pct": round(
                float(np.median([abs(x["est_fb_t30"] - x["gt_fb_t30_iso"]) / x["gt_fb_t30_iso"] * 100.0 for x in ace_oracle])),
                4,
            ) if ace_oracle else None,
            "raw_wav_t20_median_rel_err_pct": round(
                float(np.median([abs(x["est_fb_t20"] - x["gt_fb_t20_iso"]) / x["gt_fb_t20_iso"] * 100.0 for x in ace_oracle])),
                4,
            ) if ace_oracle else None,
            "raw_wav_drr_mae_db": round(
                float(np.mean([abs(x["est_fb_drr_8ms"] - x["gt_fb_drr"]) for x in ace_oracle])),
                5,
            ) if ace_oracle else None,
            "packaged_flac_n": len(ace_pkg_drr_errs),
            "packaged_flac_t30_median_rel_err_pct": round(float(np.median(ace_pkg_t30_errs)), 4) if ace_pkg_t30_errs else None,
            "packaged_flac_t20_median_rel_err_pct": round(float(np.median(ace_pkg_t20_errs)), 4) if ace_pkg_t20_errs else None,
            "packaged_flac_drr_mae_db": round(float(np.mean(ace_pkg_drr_errs)), 5) if ace_pkg_drr_errs else None,
        },
        "qa_sheet": str(qa_path),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== OPENRIR-CCBY FULL DATASET_V1 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
