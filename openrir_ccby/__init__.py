"""OpenRIR-CCBY: primary-source-verified MIT/CC0/CC-BY-4.0 real RIR collection with ISO 3382-1 metrics."""

from .convolve import OpenRIRLoader, convolve_aligned
from .fast_bank import PartitionedRIRBank, mix_diffuse_noise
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
from .sampler import AcousticMatch, OpenRIRSampler, RirSample

__all__ = [
    "ALLOWED_SPDX",
    "BLOCKED_CORPORA",
    "CORPUS_REGISTRY",
    "OCTAVE_BANDS_HZ",
    "AcousticMatch",
    "CorpusMetadata",
    "OpenRIRLoader",
    "OpenRIRSampler",
    "PartitionedRIRBank",
    "RirAcoustics",
    "RirSample",
    "assert_row_provenance_clean",
    "compute_iso3382_metrics",
    "convolve_aligned",
    "is_spdx_allowed",
    "mix_diffuse_noise",
    "verify_room_disjoint_splits",
]
