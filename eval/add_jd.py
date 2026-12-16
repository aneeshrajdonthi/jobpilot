"""Interactive terminal helper for appending human-labeled JDs to data/eval/jds.jsonl.

No LLM is used to generate labels; all ground-truth labels come directly from the user.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pydantic import ValidationError

from eval.dataset import TARGET_ROLES, EvalJDItem, TargetRole, load_eval_dataset, summarize_dataset

logger = logging.getLogger(__name__)


def _next_jd_id(existing: list[EvalJDItem]) -> str:
    """Compute the next sequential ``jd-NNN`` identifier."""
    max_num = 0
    for item in existing:
        if item.id.startswith("jd-") and item.id[3:].isdigit():
            max_num = max(max_num, int(item.id[3:]))
    return f"jd-{max_num + 1:03d}"


def _read_multiline_jd() -> str:
    """Read pasted JD text from stdin until a line containing only END (or EOF)."""
    sys.stdout.write("Paste the job description text below. Type 'END' on a new line when done:\n")
    sys.stdout.flush()
    lines: list[str] = []
    while True:
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            return ""
        if not line:
            break
        if line.strip() in {"END", "---END---"}:
            break
        lines.append(line.rstrip("\r\n"))
    return "\n".join(lines).strip()


def _prompt_target_role() -> TargetRole:
    """Prompt the user to choose one of the 6 target roles."""
    sys.stdout.write("\nSelect target_role:\n")
    for idx, role in enumerate(TARGET_ROLES, start=1):
        sys.stdout.write(f"  {idx}. {role}\n")
    sys.stdout.flush()
    while True:
        choice = input("Enter number (1-6) or role name: ").strip().lower()
        if choice.isdigit():
            pos = int(choice)
            if 1 <= pos <= len(TARGET_ROLES):
                return TARGET_ROLES[pos - 1]
        for role in TARGET_ROLES:
            if choice == role:
                return role
        sys.stdout.write("Invalid choice. Please enter 1-6 or a valid role name.\n")


def _prompt_fit_score() -> float:
    """Prompt for human ground-truth fit score (0-100)."""
    while True:
        raw = input("Expected fit score (0-100): ").strip()
        try:
            score = float(raw)
        except ValueError:
            sys.stdout.write("Please enter a numeric score between 0 and 100.\n")
            continue
        if 0.0 <= score <= 100.0:
            return round(score, 1)
        sys.stdout.write("Score must be between 0 and 100.\n")


def _prompt_csv_list(prompt: str, *, required: bool = False) -> list[str]:
    """Prompt for a comma-separated list of values."""
    while True:
        raw = input(prompt).strip()
        items = [part.strip() for part in raw.split(",") if part.strip()]
        if items or not required:
            return items
        sys.stdout.write("At least one item is required.\n")


def main(argv: list[str] | None = None) -> int:
    """Interactive terminal workflow to label and append one JD to JSONL."""
    parser = argparse.ArgumentParser(
        description="Interactively add a human-labeled job description to the eval dataset."
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("data/eval/jds.jsonl"),
        help="Target JSONL file (default: data/eval/jds.jsonl).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    existing: list[EvalJDItem] = []
    if args.file.exists():
        existing = load_eval_dataset(args.file)
        sys.stdout.write(f"Loaded {args.file}: {summarize_dataset(existing)}\n\n")

    jd_text = _read_multiline_jd()
    if len(jd_text) < 20:
        logger.error("JD text too short (<20 chars). Aborted.")
        return 1

    target_role = _prompt_target_role()
    source = input("Source (e.g. linkedin, careers_page, manual) [manual]: ").strip() or "manual"
    expected_fit = _prompt_fit_score()
    expected_skills = _prompt_csv_list(
        "Expected skills (comma-separated, e.g. Python, FastAPI, PyTorch): ",
        required=True,
    )
    expected_chunks = _prompt_csv_list(
        "Expected project/experience sections for retrieval hit rate "
        "(optional comma-separated, e.g. Sample Defect Classifier, Northwind Systems): ",
        required=False,
    )
    notes = input("Optional notes: ").strip()

    try:
        item = EvalJDItem(
            id=_next_jd_id(existing),
            target_role=target_role,
            source=source,
            jd_text=jd_text,
            expected_fit=expected_fit,
            expected_skills=expected_skills,
            expected_project_chunks=expected_chunks,
            notes=notes,
        )
    except ValidationError as exc:
        logger.error("Validation failed: %s", exc)
        return 1

    args.file.parent.mkdir(parents=True, exist_ok=True)
    with args.file.open("a", encoding="utf-8") as handle:
        handle.write(item.model_dump_json() + "\n")

    updated = existing + [item]
    sys.stdout.write(f"\nSaved {item.id} to {args.file}.\n{summarize_dataset(updated)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
