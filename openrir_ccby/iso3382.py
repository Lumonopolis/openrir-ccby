"""ISO 3382-1 acoustic ground-truth verifier with Lundeby (1995) noise-floor compensation.

Computes broadband and 7-octave (125..8000 Hz) EDT, T20, T30, primary RT60, INR, and R^2,
plus broadband DRR (+-8.0 ms IEEE ACE official window & +-2.5 ms close-path), C50, C80, and D50.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

OCTAVE_BANDS_HZ: tuple[int, ...] = (125, 250, 500, 1000, 2000, 4000, 8000)


@dataclass(frozen=True)
class BandDecay:
    band_hz: int | None
    edt_s: float | None
    t20_s: float | None
    t30_s: float | None
    rt60_s: float | None
    rt60_method: str  # "T30" | "T20" | "invalid"
    inr_db: float
    r2: float
    crosspoint_s: float
    valid: bool


@dataclass(frozen=True)
class RirAcoustics:
    sr: int
    duration_s: float
    direct_peak_idx: int
    direct_onset_idx: int
    direct_arrival_ms: float
    broadband: BandDecay
    octaves: dict[int, BandDecay]
    drr_8ms_db: float
    drr_2p5ms_db: float
    c50_db: float
    c80_db: float
    d50_pct: float

    def to_flat_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sr": self.sr,
            "duration_s": round(self.duration_s, 4),
            "direct_peak_idx": self.direct_peak_idx,
            "direct_onset_idx": self.direct_onset_idx,
            "direct_arrival_ms": round(self.direct_arrival_ms, 3),
            "edt_s": round(self.broadband.edt_s, 4) if self.broadband.edt_s is not None else None,
            "t20_s": round(self.broadband.t20_s, 4) if self.broadband.t20_s is not None else None,
            "t30_s": round(self.broadband.t30_s, 4) if self.broadband.t30_s is not None else None,
            "rt60_s": round(self.broadband.rt60_s, 4) if self.broadband.rt60_s is not None else None,
            "rt60_method": self.broadband.rt60_method,
            "inr_db": round(self.broadband.inr_db, 2),
            "r2": round(self.broadband.r2, 4),
            "crosspoint_s": round(self.broadband.crosspoint_s, 4),
            "drr_8ms_db": round(self.drr_8ms_db, 3),
            "drr_2p5ms_db": round(self.drr_2p5ms_db, 3),
            "c50_db": round(self.c50_db, 3),
            "c80_db": round(self.c80_db, 3),
            "d50_pct": round(self.d50_pct, 2),
        }
        for fc in OCTAVE_BANDS_HZ:
            b = self.octaves[fc]
            out[f"rt60_{fc}hz_s"] = round(b.rt60_s, 4) if b.rt60_s is not None else None
            out[f"t20_{fc}hz_s"] = round(b.t20_s, 4) if b.t20_s is not None else None
            out[f"t30_{fc}hz_s"] = round(b.t30_s, 4) if b.t30_s is not None else None
            out[f"edt_{fc}hz_s"] = round(b.edt_s, 4) if b.edt_s is not None else None
            out[f"inr_{fc}hz_db"] = round(b.inr_db, 2)
            out[f"r2_{fc}hz"] = round(b.r2, 4)
        return out


def find_direct_arrival(
    h: np.ndarray, sr: int, onset_db: float = -20.0, backtrack_ms: float = 2.0
) -> tuple[int, int]:
    """Return (direct_peak_idx, direct_onset_idx) using forward first-arrival detection.

    Searches forward from sample 0 for the first sample exceeding both -20 dB of global peak
    and 8x the quiet baseline noise sigma, so distant or head-shadowed RIRs where a later early
    reflection exceeds the direct wave (e.g. Aula Carolina 15-20 m) lock onto the true direct
    arrival instead of cropping it.
    """
    x = np.asarray(h, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0, 0
    ax = np.abs(x)
    global_peak_idx = int(np.argmax(ax))
    peak_val = float(ax[global_peak_idx])
    if peak_val <= 1e-12:
        return 0, 0

    # Estimate quiet baseline noise floor from the quieter of a short leading prefix or trailing 5%
    lead_n = min(int(round(0.002 * sr)), global_peak_idx)
    tail_n = max(64, int(round(0.05 * x.size)))
    sig_tail = float(np.std(x[-tail_n:]))
    sig_lead = float(np.std(x[:lead_n])) if lead_n >= 32 else sig_tail
    sigma_n = min(sig_lead, sig_tail)

    thresh = max(peak_val * (10.0 ** (onset_db / 20.0)), 8.0 * sigma_n)
    above = np.flatnonzero(ax >= thresh)
    if above.size == 0:
        return global_peak_idx, global_peak_idx

    first_idx = int(above[0])
    # Refine local direct peak within [first_idx, first_idx + 5 ms]
    win_n = max(1, int(round(0.005 * sr)))
    loc_end = min(x.size, first_idx + win_n)
    direct_peak_idx = first_idx + int(np.argmax(ax[first_idx:loc_end]))

    # If the direct arrival IS the global peak (typical case), backtrack up to 2 ms at -20 dB for exact onset
    if abs(direct_peak_idx - global_peak_idx) <= win_n:
        direct_peak_idx = global_peak_idx
        back_n = max(1, int(round(backtrack_ms * 1e-3 * sr)))
        lo = max(0, direct_peak_idx - back_n)
        onset_idx = direct_peak_idx
        rel_thr = peak_val * (10.0 ** (onset_db / 20.0))
        for i in range(lo, direct_peak_idx + 1):
            if ax[i] >= rel_thr:
                onset_idx = i
                break
        return direct_peak_idx, onset_idx

    return direct_peak_idx, first_idx


def _time_reversed_octave_filter(h: np.ndarray, sr: int, fc_hz: float) -> np.ndarray:
    """IEC 61260-1 4th-order Butterworth octave filter on time-reversed RIR to prevent pre-onset ringing."""
    nyq = 0.5 * sr
    f_lo = max(20.0, fc_hz / math.sqrt(2.0))
    f_hi = min(nyq * 0.96, fc_hz * math.sqrt(2.0))
    if f_lo >= f_hi:
        return h.copy()
    sos = butter(4, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
    return sosfilt(sos, h[::-1])[::-1].copy()


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """OLS y = slope * x + intercept -> (slope, intercept, r2)."""
    if x.size < 3:
        return 0.0, 0.0, 0.0
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    denom = float(np.sum(dx * dx))
    if denom <= 1e-18:
        return 0.0, ym, 0.0
    slope = float(np.sum(dx * dy) / denom)
    intercept = ym - slope * xm
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else 0.0
    return slope, intercept, float(np.clip(r2, 0.0, 1.0))


def lundeby_noise_and_crosspoint(
    e: np.ndarray, sr: int, band_hz: int | None = None
) -> tuple[float, int, float]:
    """Lundeby (1995) iterative estimation of noise power P_noise, truncation sample n_cross, and slope (dB/s)."""
    n = e.size
    if n < max(64, int(0.05 * sr)):
        return 0.0, n, -60.0

    tail_n = max(int(0.05 * sr), int(0.10 * n))
    tail_n = min(tail_n, max(1, n // 2))
    p_noise = float(np.mean(e[-tail_n:]))
    e_peak = float(np.max(e[: max(1, int(0.05 * sr))]))
    if e_peak <= 1e-20:
        return p_noise, n, -60.0

    if band_hz is not None and band_hz <= 125:
        win_ms = 40.0
    elif band_hz is not None and band_hz <= 250:
        win_ms = 30.0
    else:
        win_ms = 20.0
    win_n = max(16, int(round(win_ms * 1e-3 * sr)))
    n_blk = n // win_n
    if n_blk < 6:
        return p_noise, n, -60.0

    blk_e = e[: n_blk * win_n].reshape(n_blk, win_n).mean(axis=1)
    blk_t = (np.arange(n_blk, dtype=np.float64) + 0.5) * (win_n / float(sr))
    blk_db = 10.0 * np.log10(np.maximum(blk_e, 1e-24))

    peak_blk_idx = int(np.argmax(blk_db[: max(1, min(n_blk, 5))]))
    peak_db = float(blk_db[peak_blk_idx])
    noise_db = 10.0 * np.log10(max(p_noise, 1e-24))

    if peak_db - noise_db > 75.0:
        return 0.0, n, -60.0

    n_cross = n
    slope = -60.0
    for it in range(5):
        hi_db = peak_db if it == 0 else (peak_db - 5.0)
        lo_db = max(noise_db + (10.0 if it == 0 else 7.0), peak_db - 35.0)
        if hi_db - lo_db < 8.0:
            break
        after = blk_db[peak_blk_idx:]
        below = np.where(after < lo_db)[0]
        stop_idx = (peak_blk_idx + int(below[0])) if below.size > 0 else n_blk
        sel = np.arange(peak_blk_idx, max(peak_blk_idx + 3, min(n_blk, stop_idx)))
        if sel.size < 3:
            break
        mask = (blk_db[sel] <= hi_db + 0.5) & (blk_db[sel] >= lo_db - 0.5)
        if int(np.sum(mask)) >= 3:
            sel = sel[mask]
        s_fit, b_fit, _ = _linear_fit(blk_t[sel], blk_db[sel])
        if s_fit >= -1.0:
            break
        slope = s_fit
        t_cross = (noise_db - b_fit) / slope
        if not math.isfinite(t_cross) or t_cross <= 0.02:
            break
        n_cross = int(min(n, max(int(0.05 * sr), round(t_cross * sr))))

        guard_s = max(0.05, abs(8.0 / slope))
        noise_start = int(round((t_cross + guard_s) * sr))
        if n - noise_start >= max(int(0.05 * sr), int(0.05 * n)):
            p_noise = float(np.mean(e[noise_start:]))
            noise_db = 10.0 * np.log10(max(p_noise, 1e-24))

    return max(0.0, p_noise), int(min(n, max(1, n_cross))), float(slope)


def _fit_decay_window(
    t_axis: np.ndarray, edc_db: np.ndarray, hi_db: float, lo_db: float, min_r2: float = 0.0
) -> tuple[float | None, float]:
    idx = np.where((edc_db <= hi_db) & (edc_db >= lo_db))[0]
    if idx.size < 5 or float(np.min(edc_db)) > lo_db:
        return None, 0.0
    slope, _, r2 = _linear_fit(t_axis[idx], edc_db[idx])
    if slope >= -1e-6:
        return None, r2
    rt60 = float(-60.0 / slope)
    if not (0.03 <= rt60 <= 20.0) or r2 < min_r2:
        return None, r2
    return rt60, r2


def schroeder_band_decay(
    h_aligned: np.ndarray, sr: int, band_hz: int | None = None
) -> tuple[BandDecay, np.ndarray, float, int, float]:
    """Compute ISO 3382-1 EDT, T20, T30, primary RT60, INR, and R^2 on an onset-aligned RIR."""
    e = np.asarray(h_aligned, dtype=np.float64) ** 2
    if e.size < max(64, int(0.05 * sr)) or float(np.max(e)) <= 1e-20:
        inv = BandDecay(band_hz, None, None, None, None, "invalid", 0.0, 0.0, 0.0, False)
        return inv, np.zeros(1, dtype=np.float64), 0.0, 0, 0.0

    p_noise, n_cross, slope_db_s = lundeby_noise_and_crosspoint(e, sr, band_hz=band_hz)

    e_tail = 0.0
    if p_noise > 0.0 and n_cross < e.size and slope_db_s < -1.0:
        rt_est = max(0.05, min(20.0, -60.0 / slope_db_s))
        alpha = 6.0 * math.log(10.0) / rt_est
        e_tail = float(p_noise * sr / max(alpha, 1e-6))

    e_seg = e[:n_cross]
    if p_noise > 0.0 and n_cross < e.size:
        e_clean = np.maximum(e_seg - p_noise, 0.0)
        if float(np.sum(e_clean)) > 0.1 * float(np.sum(e_seg)):
            e_seg = e_clean

    edc = np.cumsum(e_seg[::-1])[::-1] + e_tail
    edc0 = float(edc[0]) if edc.size > 0 else 0.0
    if edc0 <= 1e-24:
        inv = BandDecay(band_hz, None, None, None, None, "invalid", 0.0, 0.0, n_cross / float(sr), False)
        return inv, np.zeros(1, dtype=np.float64), p_noise, n_cross, e_tail

    edc_db = 10.0 * np.log10(np.maximum(edc / edc0, 1e-12))

    win20 = max(1, min(e.size, int(round(0.02 * sr))))
    sig_peak_db = 10.0 * np.log10(max(float(np.mean(e[:win20])), 1e-24))
    inr_db = float(sig_peak_db - 10.0 * np.log10(p_noise)) if p_noise > 1e-24 else 90.0

    t_axis = np.arange(edc_db.size, dtype=np.float64) / float(sr)

    # ISO 3382-1 EDT (0..-10 dB), T20 (-5..-25 dB), T30 (-5..-35 dB)
    edt_s, _ = _fit_decay_window(t_axis, edc_db, 0.0, -10.0, min_r2=0.80) if inr_db >= 25.0 else (None, 0.0)
    t20_raw, r2_t20 = _fit_decay_window(t_axis, edc_db, -5.0, -25.0) if inr_db >= 35.0 else (None, 0.0)
    t30_raw, r2_t30 = _fit_decay_window(t_axis, edc_db, -5.0, -35.0) if inr_db >= 45.0 else (None, 0.0)

    t20_s = t20_raw if (t20_raw is not None and r2_t20 >= 0.95) else None
    t30_s = t30_raw if (t30_raw is not None and r2_t30 >= 0.95) else None

    if t30_s is not None:
        rt60_s, method, r2_primary, valid = t30_s, "T30", r2_t30, True
    elif t20_s is not None:
        rt60_s, method, r2_primary, valid = t20_s, "T20", r2_t20, True
    else:
        rt60_s, method, r2_primary, valid = None, "invalid", max(r2_t30, r2_t20), False

    est = BandDecay(
        band_hz=band_hz,
        edt_s=edt_s,
        t20_s=t20_s,
        t30_s=t30_s,
        rt60_s=rt60_s,
        rt60_method=method,
        inr_db=inr_db,
        r2=r2_primary,
        crosspoint_s=n_cross / float(sr),
        valid=valid,
    )
    return est, edc_db, p_noise, n_cross, e_tail


def _compute_drr(
    e_full: np.ndarray,
    peak_idx: int,
    onset_idx: int,
    sr: int,
    window_ms: float,
    p_noise: float,
    n_cross: int,
    e_tail: float,
) -> float:
    w_drr = int(round(window_ms * 1e-3 * sr))
    d_lo = max(0, peak_idx - w_drr)
    d_hi = min(e_full.size, peak_idx + w_drr + 1)
    e_dir = float(np.sum(e_full[d_lo:d_hi]))
    rev_end = min(e_full.size, onset_idx + n_cross)
    rev_seg = e_full[d_hi:rev_end]
    if p_noise > 0.0 and rev_end < e_full.size:
        e_rev = float(np.sum(np.maximum(rev_seg - p_noise, 0.0))) + e_tail
    else:
        e_rev = float(np.sum(rev_seg)) + e_tail
    return float(10.0 * math.log10(max(e_dir, 1e-18) / max(e_rev, 1e-18)))


def _early_late_energies(
    h_aligned: np.ndarray, sr: int, split_ms: float, p_noise: float, n_cross: int, e_tail: float
) -> tuple[float, float]:
    n_cut = min(h_aligned.size, int(round(split_ms * 1e-3 * sr)))
    e_al = h_aligned ** 2
    e_early = float(np.sum(e_al[:n_cut]))
    late_end = min(h_aligned.size, max(n_cut, n_cross))
    late_seg = e_al[n_cut:late_end]
    if p_noise > 0.0 and late_end < h_aligned.size:
        e_late = float(np.sum(np.maximum(late_seg - p_noise, 0.0))) + e_tail
    else:
        e_late = float(np.sum(late_seg)) + e_tail
    return max(e_early, 1e-18), max(e_late, 1e-18)


def compute_iso3382_metrics(h: np.ndarray, sr: int, orig_sr: int | None = None) -> RirAcoustics:
    """Compute broadband + 7-octave ISO 3382-1 metrics (EDT, T20, T30, DRR, C50, C80, D50, INR, R^2)."""
    x = np.asarray(h, dtype=np.float64).reshape(-1)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("RIR waveform must be non-empty 1D array")

    peak_idx, onset_idx = find_direct_arrival(x, sr)
    h_aligned = x[onset_idx:]

    broad, _, p_noise, n_cross, e_tail = schroeder_band_decay(h_aligned, sr, band_hz=None)

    eff_sr = min(sr, int(orig_sr)) if orig_sr is not None else sr
    octaves: dict[int, BandDecay] = {}
    for fc in OCTAVE_BANDS_HZ:
        if fc * math.sqrt(2.0) < 0.49 * eff_sr:
            hf = _time_reversed_octave_filter(x, sr, float(fc))
            est, _, _, _, _ = schroeder_band_decay(hf[onset_idx:], sr, band_hz=fc)
            octaves[fc] = est
        else:
            octaves[fc] = BandDecay(fc, None, None, None, None, "invalid", 0.0, 0.0, 0.0, False)

    e_full = x ** 2
    drr_8ms_db = _compute_drr(e_full, peak_idx, onset_idx, sr, 8.0, p_noise, n_cross, e_tail)
    drr_2p5ms_db = _compute_drr(e_full, peak_idx, onset_idx, sr, 2.5, p_noise, n_cross, e_tail)

    e50_early, e50_late = _early_late_energies(h_aligned, sr, 50.0, p_noise, n_cross, e_tail)
    c50_db = float(10.0 * math.log10(e50_early / e50_late))
    d50_pct = float(100.0 * e50_early / (e50_early + e50_late))

    e80_early, e80_late = _early_late_energies(h_aligned, sr, 80.0, p_noise, n_cross, e_tail)
    c80_db = float(10.0 * math.log10(e80_early / e80_late))

    return RirAcoustics(
        sr=sr,
        duration_s=x.size / float(sr),
        direct_peak_idx=peak_idx,
        direct_onset_idx=onset_idx,
        direct_arrival_ms=1000.0 * onset_idx / float(sr),
        broadband=broad,
        octaves=octaves,
        drr_8ms_db=drr_8ms_db,
        drr_2p5ms_db=drr_2p5ms_db,
        c50_db=c50_db,
        c80_db=c80_db,
        d50_pct=d50_pct,
    )
