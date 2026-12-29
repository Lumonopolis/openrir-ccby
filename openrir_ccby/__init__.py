"""OpenRIR-CCBY: primary-source-verified MIT/CC0/CC-BY-4.0 real RIR collection with ISO 3382-1 metrics."""

from .iso3382 import OCTAVE_BANDS_HZ, RirAcoustics, compute_iso3382_metrics
from .provenance import (
    ALLOWED_SPDX,
    BLOCKED_CORPORA,
    CORPUS_REGISTRY,
    CorpusMetadata,
    assert_row_provenance_clean,
    is_spdx_allowed,
    verify_room_disjoint_splits,
)

__all__ = [
    "ALLOWED_SPDX",
    "BLOCKED_CORPORA",
    "CORPUS_REGISTRY",
    "CorpusMetadata",
    "OCTAVE_BANDS_HZ",
    "RirAcoustics",
    "assert_row_provenance_clean",
    "compute_iso3382_metrics",
    "is_spdx_allowed",
    "verify_room_disjoint_splits",
]
