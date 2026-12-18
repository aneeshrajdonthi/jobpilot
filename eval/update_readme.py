"""Refresh the <!-- RESULTS:START --> ... <!-- RESULTS:END --> block in README.md."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger("jobpilot.eval.update_readme")

# Below this many labeled JDs, results are shown as preliminary.
MIN_FINAL_ITEMS = 30

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"


def format_results_section(
    report_data: dict[str, Any],
    *,
    hardware: str = "GTX 1650 Ti 4 GB",
    num_ctx: int | None = None,
) -> str:
    """Format an ``EvalRunReport`` JSON payload into the README Results block."""
    num_items = int(report_data.get("num_items", 0))
    summary = str(report_data.get("dataset_summary", "")).strip()
    generated_at = str(report_data.get("generated_at", "")).strip()
    top_k = int(report_data.get("top_k", 7))
    results: list[dict[str, Any]] = report_data.get("results", [])
    if num_ctx is None:
        recorded = report_data.get("num_ctx")
        num_ctx = int(recorded) if recorded is not None else 4096

    lines: list[str] = []
    if num_items < MIN_FINAL_ITEMS:
        lines += [
            f"> **Preliminary:** only {num_items} labeled JDs (target >= {MIN_FINAL_ITEMS}); "
            "treat these numbers as a smoke test, not a benchmark.",
            "",
        ]
    lines += [
        f"> **Hardware & Context:** `N={num_items}` real public JDs "
        f"(AI-assisted reference labels) | `{hardware}` "
        f"| `JARVIS_NUM_CTX={num_ctx}` | `top_k={top_k}`",
        "",
    ]
    if summary:
        lines.append(f"- **Dataset Coverage:** {summary}")
    if generated_at:
        lines.append(f"- **Last Run:** `{generated_at}`")
    lines.extend(
        [
            "",
            "| Config | Model | Status | Skill P / R / F1 | Fit MAE | Spearman rho | "
            "Retrieval Hit | Grounded | Invalid JSON | Mean Latency | Tok/s | "
            "Cloud Share | Est. Cost |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    skipped_notes: list[str] = []
    for row in results:
        if row.get("status") == "skipped":
            reason = row.get("skip_reason", "No API key configured")
            skipped_notes.append(f"- `{row['config_name']}` skipped: {reason}")
            lines.append(
                f"| `{row['config_name']}` | — | skipped | — | — | — | — | — | — | — | — | — | — |"
            )
            continue

        prf = f"{row['skill_precision']:.2f} / {row['skill_recall']:.2f} / {row['skill_f1']:.2f}"
        lines.append(
            f"| `{row['config_name']}` | `{row['model']}` | completed | {prf} | "
            f"{row['fit_mae']:.2f} | {row['fit_spearman']:.2f} | "
            f"{row['retrieval_hit_rate'] * 100:.1f}% | "
            f"{row['bullet_groundedness_rate'] * 100:.1f}% | "
            f"{row['invalid_json_rate'] * 100:.1f}% | "
            f"{row['mean_latency_ms'] / 1000:.2f}s | "
            f"{row['mean_tokens_per_sec']:.1f} | "
            f"{row['cloud_share_pct']:.1f}% | "
            f"${row['estimated_cost_usd']:.4f} |"
        )

    lines.extend(
        [
            "",
            "![Quality & Grounding Metrics](eval/charts/quality_metrics.png)",
            "",
            "![Latency, Throughput & Cloud Share](eval/charts/latency_throughput.png)",
        ]
    )
    if skipped_notes:
        lines.extend(["", *skipped_notes])
    return "\n".join(lines)


def update_readme(
    results_path: Path,
    readme_path: Path,
    *,
    hardware: str = "GTX 1650 Ti 4 GB",
    num_ctx: int | None = None,
) -> str:
    """Replace content between RESULTS markers in ``readme_path`` from ``results_path``."""
    if not results_path.is_file():
        raise FileNotFoundError(f"Results JSON not found: {results_path}")
    if not readme_path.is_file():
        raise FileNotFoundError(f"README file not found: {readme_path}")

    readme_text = readme_path.read_text(encoding="utf-8")
    start_idx = readme_text.find(START_MARKER)
    end_idx = readme_text.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
        raise ValueError(f"{readme_path} must contain '{START_MARKER}' followed by '{END_MARKER}'.")

    report_data = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(report_data, dict):
        raise ValueError(f"Expected JSON object in {results_path}")

    rendered = format_results_section(report_data, hardware=hardware, num_ctx=num_ctx)
    before = readme_text[: start_idx + len(START_MARKER)]
    after = readme_text[end_idx:]
    updated = f"{before}\n{rendered}\n{after}"
    if not updated.endswith("\n"):
        updated += "\n"

    readme_path.write_text(updated, encoding="utf-8")
    logger.info("Updated %s from %s", readme_path, results_path)
    return updated


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update README.md benchmark Results section from eval/results.json."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("eval/results.json"),
        help="Path to eval results JSON (default: eval/results.json).",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="Path to README.md (default: README.md).",
    )
    parser.add_argument(
        "--hardware",
        default="GTX 1650 Ti 4 GB",
        help="Hardware label shown in Results header.",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=None,
        help=(
            "Override JARVIS_NUM_CTX shown in the header (default: value recorded in results.json)."
        ),
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args(argv)
    try:
        update_readme(
            args.results,
            args.readme,
            hardware=args.hardware,
            num_ctx=args.ctx,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        logger.error("%s", exc)
        return 1
    sys.stdout.write(f"Updated {args.readme} from {args.results}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
