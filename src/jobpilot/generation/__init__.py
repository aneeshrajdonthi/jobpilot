"""Tailored résumé bullet and outreach generation."""

from jobpilot.generation.tailor import (
    GroundingReport,
    HallucinationGuardError,
    generate_tailored_output,
    verify_groundedness,
)

__all__ = [
    "GroundingReport",
    "HallucinationGuardError",
    "generate_tailored_output",
    "verify_groundedness",
]
