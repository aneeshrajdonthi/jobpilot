"""Evaluation dataset schema, JSONL loader, and validator."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

TargetRole = Literal[
    "sde_1",
    "ml_engineer",
    "ai_engineer",
    "backend_engineer",
    "data_engineer",
    "data_scientist",
]

TARGET_ROLES: tuple[TargetRole, ...] = (
    "sde_1",
    "ml_engineer",
    "ai_engineer",
    "backend_engineer",
    "data_engineer",
    "data_scientist",
)


class EvalJDItem(BaseModel):
    """Single human-labeled evaluation job posting in JSONL format."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1)
    target_role: TargetRole
    source: str = Field(default="manual", min_length=1)
    jd_text: str = Field(..., min_length=20)
    expected_fit: float = Field(..., ge=0.0, le=100.0)
    expected_skills: list[str] = Field(..., min_length=1)
    expected_project_chunks: list[str] = Field(default_factory=list)
    notes: str = Field(default="")

    @field_validator("expected_skills", "expected_project_chunks", mode="before")
    @classmethod
    def _clean_list(cls, value: list[str] | None) -> list[str]:
        if value is None:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for raw in value:
            cleaned = " ".join(str(raw).split()).strip()
            if cleaned and cleaned.casefold() not in seen:
                seen.add(cleaned.casefold())
                out.append(cleaned)
        return out


def load_eval_dataset(path: Path) -> list[EvalJDItem]:
    """Load and validate all JSONL records in ``path``, failing clearly on any invalid line."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset file not found: {path}")

    items: list[EvalJDItem] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            item = EvalJDItem.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            errors.append(f"Line {line_no}: {exc}")
            continue
        if item.id in seen_ids:
            errors.append(f"Line {line_no}: duplicate id '{item.id}'")
            continue
        seen_ids.add(item.id)
        items.append(item)

    if errors:
        raise ValueError("Invalid evaluation JSONL entries:\n" + "\n".join(errors))
    if not items:
        raise ValueError(f"Evaluation dataset '{path}' contains zero records.")
    return items


def summarize_dataset(items: list[EvalJDItem]) -> str:
    """Return human-readable role distribution summary for an eval dataset."""
    counts = Counter(item.target_role for item in items)
    total = len(items)
    primary = sum(counts[r] for r in ("sde_1", "ml_engineer", "ai_engineer"))
    primary_pct = (100.0 * primary / total) if total else 0.0
    parts = [f"{role}={counts[role]}" for role in TARGET_ROLES]
    return (
        f"Total JDs: {total} | Primary targets (SDE-1/ML/AI): {primary}/{total} "
        f"({primary_pct:.0f}%) | Breakdown: {', '.join(parts)}"
    )


def main(argv: list[str] | None = None) -> int:
    """Validate an evaluation JSONL file from the command line."""
    parser = argparse.ArgumentParser(description="Validate a JobPilot evaluation JSONL file.")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("data/eval/jds.jsonl"),
        help="Path to JSONL dataset (default: data/eval/jds.jsonl).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    try:
        items = load_eval_dataset(args.path)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    sys.stdout.write(f"Valid evaluation dataset: {args.path}\n{summarize_dataset(items)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
