"""Candidate-to-job fit scoring."""

from jobpilot.matching.scorer import (
    DeterministicOverlap,
    compute_deterministic_fit,
    score_fit,
)

__all__ = [
    "DeterministicOverlap",
    "compute_deterministic_fit",
    "score_fit",
]
