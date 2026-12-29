"""Render the OpenRIR-CCBY acoustic coverage & ISO 3382-1 verification contact sheet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CORPUS_COLORS: dict[str, str] = {
    "ieee_ace": "#d95f02",
    "ok5_workspaces": "#1b9e77",
    "tu_ilmenau_srir": "#7570b3",
    "motus_aalto": "#66a61e",
    "openair_r1_reactor": "#a6761d",
    "aachen_air": "#1f78b4",
    "th_koeln_srir": "#b15928",
    "sauna_aalto": "#e31a1c",
    "dechorate": "#6a3d9a",
    "mrtd_coupled": "#33a02c",
    "detmold_srir": "#fb9a99",
    "churchir": "#f768a1",
    "ir64_car": "#252525",
    "darmstadt_helsinki": "#008080",
    "but_reverbdb": "#e6ab02",
    "arni_aalto": "#17becf",
    "meshrir": "#8c564b",
    "homula_rir": "#e7298a",
    "st_nicholas_chapel": "#984ea3",
    "nbi_auditorium": "#ff7f00",
    "flair": "#a6cee3",
    "mcvampire_car": "#525252",
    "diffrir": "#4daf4a",
}


def render_qa_contact_sheet(
    rows: list[dict[str, Any]],
    ace_oracle_rows: list[dict[str, Any]],
    example_edcs: list[dict[str, Any]],
    out_path: Path | str,
) -> Path:
    """Create a 2x2 publication-grade acoustic audit sheet (RT60 vs DRR, Split RT60, ACE Oracle, EDC curves)."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=160)
    fig.patch.set_facecolor("#fafafa")

    # Panel 1: RT60 vs DRR scatter colored by source corpus
    ax = axes[0, 0]
    corpora = sorted({r["source_corpus"] for r in rows})
    for c in corpora:
        sub = [r for r in rows if r["source_corpus"] == c]
        xs = [r["rt60_s"] for r in sub]
        ys = [r["drr_8ms_db"] for r in sub]
        n_rooms = len({r["room_id"] for r in sub})
        ax.scatter(
            xs,
            ys,
            s=18,
            alpha=0.72,
            color=CORPUS_COLORS.get(c, "#444444"),
            edgecolors="none",
            label=f"{c} ({len(sub)} / {n_rooms}r)",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Broadband RT60 (s, ISO 3382-1)", fontsize=10)
    ax.set_ylabel("DRR +-8.0 ms (dB)", fontsize=10)
    ax.set_title(
        f"Acoustic Coverage: {len(rows):,} Curated 48 kHz RIRs across {len({r['room_id'] for r in rows})} Room Groups",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.2, loc="upper right", ncol=2, framealpha=0.88, markerscale=1.1, handletextpad=0.3, columnspacing=0.6)

    # Panel 2: Room-disjoint split RT60 & C50 distributions
    ax = axes[0, 1]
    split_colors = {"train": "#2b6cb0", "val": "#dd6b20", "test": "#2f855a"}
    bins = np.logspace(np.log10(0.1), np.log10(12.0), 30)
    for split in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split]
        vals = [r["rt60_s"] for r in sub]
        n_r = len({r["room_id"] for r in sub})
        ax.hist(
            vals,
            bins=bins,
            alpha=0.55,
            color=split_colors[split],
            label=f"{split}: {len(sub)} RIRs ({n_r} rooms)",
            edgecolor="white",
            linewidth=0.4,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Broadband RT60 (s)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Strictly Room-Disjoint Split Distribution (0 Shared room_id)", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 3: IEEE ACE Official Oracle Verification (Estimated vs Official CSV T30 & DRR)
    ax = axes[1, 0]
    if ace_oracle_rows:
        gt_t30 = np.array([r["gt_fb_t30_iso"] for r in ace_oracle_rows])
        est_t30 = np.array([r["est_fb_t30"] for r in ace_oracle_rows])
        gt_drr = np.array([r["gt_fb_drr"] for r in ace_oracle_rows])
        est_drr = np.array([r["est_fb_drr_8ms"] for r in ace_oracle_rows])
        med_t30 = float(np.median(np.abs(est_t30 - gt_t30) / gt_t30 * 100.0))
        mae_drr = float(np.mean(np.abs(est_drr - gt_drr)))

        ax.scatter(gt_t30, est_t30, s=48, color="#1f78b4", label=f"T30 ISO (med rel err {med_t30:.3f}%)")
        lo, hi = min(gt_t30.min(), est_t30.min()) * 0.9, max(gt_t30.max(), est_t30.max()) * 1.1
        ax.plot([lo, hi], [lo, hi], "--", color="#555555", lw=1.1, label="y = x")
        ax.set_xlabel("Official IEEE ACE CSV T30 ISO (s)", fontsize=10)
        ax.set_ylabel("OpenRIR-CCBY Verifier T30 (s)", fontsize=10)
        ax.set_title(f"IEEE ACE Oracle Check (n={len(ace_oracle_rows)}): DRR MAE = {mae_drr:.4f} dB", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper left")

        # Inset DRR parity
        ins = ax.inset_axes([0.56, 0.12, 0.40, 0.38])
        ins.scatter(gt_drr, est_drr, s=22, color="#d95f02")
        dlo, dhi = min(gt_drr.min(), est_drr.min()) - 0.5, max(gt_drr.max(), est_drr.max()) + 0.5
        ins.plot([dlo, dhi], [dlo, dhi], "--", color="#555555", lw=0.8)
        ins.set_title("DRR +-8ms (dB)", fontsize=8)
        ins.tick_params(labelsize=7)
        ins.grid(True, alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No ACE Oracle Data", ha="center", va="center")

    # Panel 4: Example Schroeder EDC curves spanning Dry Booth -> Office -> Lecture -> Cathedral
    ax = axes[1, 1]
    for ex in example_edcs:
        ax.plot(ex["t_s"], ex["edc_db"], lw=1.6, label=ex["label"])
    ax.axhline(-5.0, color="#888888", ls=":", lw=0.9)
    ax.axhline(-35.0, color="#888888", ls=":", lw=0.9)
    ax.set_ylim(-60.0, 2.0)
    ax.set_xlim(0.0, max((max(ex["t_s"]) for ex in example_edcs), default=4.0))
    ax.set_xlabel("Time after Direct Onset (s)", fontsize=10)
    ax.set_ylabel("Schroeder EDC (dB)", fontsize=10)
    ax.set_title("Representative Schroeder Decay Curves (Dry -> Cathedral)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "OpenRIR-CCBY v0.2 — Primary-Source MIT / CC0 / CC-BY-4.0 Real RIR Audit Sheet",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
