"""Generate Markdown summary table and matplotlib PNG charts from eval results."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger("jobpilot.eval.report")


def render_markdown_table(report_data: dict[str, Any]) -> str:
    """Render a portfolio-ready Markdown report from ``EvalRunReport`` dict."""
    results: list[dict[str, Any]] = report_data.get("results", [])
    lines = [
        "# JobPilot Evaluation Benchmark Results",
        "",
        f"- **Generated at:** `{report_data.get('generated_at', '')}`",
        f"- **Dataset:** `{report_data.get('dataset_path', '')}`",
        f"- **Coverage:** {report_data.get('dataset_summary', '')}",
        f"- **Retrieval Top-K:** `{report_data.get('top_k', 7)}`",
        "",
        "## Summary Table",
        "",
        "| Config | Model | Status | Skill P/R/F1 | Fit MAE | Spearman | "
        "Retrieval Hit | Grounded | Invalid JSON | Mean Latency | Tok/s | "
        "Cloud Share | Est. Cost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    skipped_notes: list[str] = []
    for row in results:
        if row.get("status") == "skipped":
            reason = row.get("skip_reason", "No API key")
            skipped_notes.append(f"- `{row['config_name']}` skipped: {reason}")
            lines.append(
                f"| `{row['config_name']}` | — | skipped | — | — | — | "
                f"— | — | — | — | — | — | — |"
            )
            continue

        prf = (
            f"{row['skill_precision']:.2f} / "
            f"{row['skill_recall']:.2f} / "
            f"{row['skill_f1']:.2f}"
        )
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
            "## Charts",
            "",
            "![Quality & Grounding Metrics](charts/quality_metrics.png)",
            "",
            "![Latency, Throughput & Cloud Share](charts/latency_throughput.png)",
        ]
    )
    if skipped_notes:
        lines.extend(["", "## Skipped Configurations", "", *skipped_notes])
    lines.append("")
    return "\n".join(lines)


def render_charts(report_data: dict[str, Any], charts_dir: Path) -> list[Path]:
    """Render PNG benchmark charts using matplotlib and return written paths."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    completed = [r for r in report_data.get("results", []) if r.get("status") == "completed"]

    quality_path = charts_dir / "quality_metrics.png"
    perf_path = charts_dir / "latency_throughput.png"

    if not completed:
        for out_path, title in (
            (quality_path, "No completed configs to plot"),
            (perf_path, "No completed configs to plot"),
        ):
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, title, ha="center", va="center")
            ax.axis("off")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        return [quality_path, perf_path]

    labels = [f"{r['config_name']}\n({r['model']})" for r in completed]
    x = list(range(len(labels)))

    # Chart 1: Quality rates (left) + Fit MAE / Spearman (right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    width = 0.25
    skill_f1 = [r["skill_f1"] * 100 for r in completed]
    ret_hit = [r["retrieval_hit_rate"] * 100 for r in completed]
    grounded = [r["bullet_groundedness_rate"] * 100 for r in completed]

    ax1.bar([i - width for i in x], skill_f1, width=width, label="Skill F1 (%)", color="#2563eb")
    ax1.bar(x, ret_hit, width=width, label="Retrieval Hit (%)", color="#16a34a")
    ax1.bar([i + width for i in x], grounded, width=width, label="Grounded (%)", color="#9333ea")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Extraction, Retrieval & Grounding")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    maes = [r["fit_mae"] for r in completed]
    spearman = [r["fit_spearman"] * 100 for r in completed]
    ax2.bar(
        [i - 0.18 for i in x],
        maes,
        width=0.36,
        label="Fit MAE (lower=better)",
        color="#ea580c",
    )
    ax2.bar(
        [i + 0.18 for i in x],
        spearman,
        width=0.36,
        label="Spearman rho x100",
        color="#0891b2",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_title("Fit Score Calibration")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(quality_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Latency & Throughput + Cloud Share
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    lat_sec = [r["mean_latency_ms"] / 1000.0 for r in completed]
    tps = [r["mean_tokens_per_sec"] for r in completed]

    ax1.bar([i - 0.18 for i in x], lat_sec, width=0.36, label="Mean Latency (s)", color="#dc2626")
    ax1.bar([i + 0.18 for i in x], tps, width=0.36, label="Throughput (tok/s)", color="#0d9488")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_title("Latency vs. Throughput")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    cloud_pct = [r["cloud_share_pct"] for r in completed]
    ax2.bar(x, cloud_pct, width=0.45, color="#4f46e5", label="Cloud Share (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Cloud Calls (%)")
    ax2.set_title("Routing Cloud Share (%)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(perf_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [quality_path, perf_path]


def generate_report(
    report_data: dict[str, Any],
    *,
    output_md: Path = Path("eval/results.md"),
    charts_dir: Path = Path("eval/charts"),
) -> Path:
    """Write ``eval/results.md`` and matplotlib PNG charts from benchmark JSON dict."""
    render_charts(report_data, charts_dir)
    markdown = render_markdown_table(report_data)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")
    return output_md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate eval/results.md and charts from JSON.")
    parser.add_argument("--input", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--output-md", type=Path, default=Path("eval/results.md"))
    parser.add_argument("--charts-dir", type=Path, default=Path("eval/charts"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    data = json.loads(args.input.read_text(encoding="utf-8"))
    generate_report(data, output_md=args.output_md, charts_dir=args.charts_dir)
    logger.info("Wrote report %s", args.output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
