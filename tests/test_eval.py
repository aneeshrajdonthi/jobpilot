"""Unit tests for Phase 3 evaluation dataset, add_jd helper, metrics, and report."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from eval import add_jd, dataset, report, run_eval, update_readme
from jobpilot.config import Settings
from jobpilot.rag import ProfileRetriever
from tests.conftest import FakeEmbeddingClient, FakeLLMClient


def test_default_eval_dataset_is_valid_and_weighted() -> None:
    """data/eval/jds.jsonl validates cleanly and >=70% target SDE-1/ML/AI."""
    items = dataset.load_eval_dataset(Path("data/eval/jds.jsonl"))
    assert len(items) >= 30
    primary = sum(1 for it in items if it.target_role in {"sde_1", "ml_engineer", "ai_engineer"})
    assert primary / len(items) >= 0.70
    assert f"Total JDs: {len(items)}" in dataset.summarize_dataset(items)


def test_eval_dataset_rejects_duplicate_ids_and_invalid_fit(tmp_path: Path) -> None:
    """load_eval_dataset rejects duplicate IDs or out-of-range expected_fit."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "id": "jd-001",
                "target_role": "sde_1",
                "source": "manual",
                "jd_text": "Software Engineer role requiring Python and SQL.",
                "expected_fit": 150.0,
                "expected_skills": ["Python"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid evaluation JSONL"):
        dataset.load_eval_dataset(bad)


def test_add_jd_interactive_appends_human_labeled_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """eval/add_jd.py reads pasted JD + human labels without any LLM call."""
    target = tmp_path / "jds.jsonl"
    pasted = "Backend Engineer role requiring Python, FastAPI, PostgreSQL, and Docker.\nEND\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(pasted))

    answers = iter(
        [
            "4",  # backend_engineer
            "linkedin",
            "82",
            "Python, FastAPI, PostgreSQL, Docker",
            "Northwind Systems, LedgerFlow",
            "Strong backend match",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    rc = add_jd.main(["--file", str(target)])
    assert rc == 0
    loaded = dataset.load_eval_dataset(target)
    assert len(loaded) == 1
    assert loaded[0].id == "jd-001"
    assert loaded[0].target_role == "backend_engineer"
    assert loaded[0].expected_fit == 82.0


def test_metrics_spearman_prf_and_retrieval_hit() -> None:
    """Verify precision/recall/F1, Spearman correlation, and retrieval hit helper."""
    p, r, f1 = run_eval.compute_skill_prf(["Python", "k8s", "Rust"], ["Python", "Kubernetes"])
    assert p == pytest.approx(2 / 3)
    assert r == pytest.approx(1.0)
    assert f1 == pytest.approx(0.8)

    rho = run_eval.compute_spearman_correlation([10.0, 50.0, 90.0], [20.0, 60.0, 95.0])
    assert rho == pytest.approx(1.0)
    assert run_eval.compute_spearman_correlation([50.0], [50.0]) == 0.0

    assert run_eval.check_retrieval_hit(
        ["Sample Defect Classifier"],
        [("Sample Defect Classifier", "projects_ai_ml.md")],
    )
    assert not run_eval.check_retrieval_hit(
        ["LedgerFlow"],
        [("Sample Defect Classifier", "projects_ai_ml.md")],
    )


def test_run_benchmark_and_generate_report_with_skipped_cloud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_benchmark skips unconfigured cloud cleanly and report.py generates markdown + PNGs."""
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    (profile_dir / "projects.md").write_text(
        "# Projects\n"
        "## Defect Classifier\n"
        "Fine-tuned PyTorch ResNet-18, served via FastAPI and Docker.\n",
        encoding="utf-8",
    )
    store_dir = tmp_path / "vectorstore"
    embedder = FakeEmbeddingClient()
    ProfileRetriever(embedder).reindex(profile_dir, store_dir)

    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text(
        json.dumps(
            {
                "id": "jd-001",
                "target_role": "ml_engineer",
                "source": "synthetic",
                "jd_text": "ML Engineer needing PyTorch, FastAPI, and Docker experience.",
                "expected_fit": 90.0,
                "expected_skills": ["PyTorch", "FastAPI", "Docker"],
                "expected_project_chunks": ["Defect Classifier"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    parsed_json = json.dumps(
        {
            "title": "ML Engineer",
            "company": "Acme",
            "required_skills": ["PyTorch", "FastAPI", "Docker"],
            "nice_to_have_skills": [],
            "experience_level": "mid",
            "location": "Remote",
            "summary": "Deploy PyTorch models with FastAPI.",
        }
    )
    fit_json = json.dumps(
        {
            "llm_score": 88.0,
            "semantic_matched_skills": [],
            "reasoning": "Strong match with PyTorch Defect Classifier.",
        }
    )
    tailored_json = json.dumps(
        {
            "bullets": [
                {
                    "text": "Fine-tuned PyTorch ResNet-18 for image defect classification.",
                    "source_chunk_id": "projects.md#0",
                },
                {
                    "text": "Served PyTorch ResNet-18 predictions through FastAPI.",
                    "source_chunk_id": "projects.md#0",
                },
                {
                    "text": "Packaged FastAPI and PyTorch ResNet-18 inference in Docker.",
                    "source_chunk_id": "projects.md#0",
                },
            ],
            "outreach_message": (
                "Hi Acme, I fine-tuned PyTorch ResNet-18 and deployed via FastAPI and Docker."
            ),
        }
    )

    settings = Settings.model_construct(
        ollama_host="http://127.0.0.1:11434",
        default_model="qwen3.5:4b",
        comparison_model="qwen3:8b",
        embed_model="nomic-embed-text",
        vectorstore_dir=store_dir,
        top_k=7,
        cloud_enabled=False,
    )

    overrides = {
        "4b_local": (FakeLLMClient([parsed_json, fit_json, tailored_json], model="qwen3.5:4b"), ""),
        "cloud": (None, "Skipped: no cloud API key configured"),
    }
    eval_report = run_eval.run_benchmark(
        dataset_path=eval_file,
        configs=("4b_local", "cloud"),
        settings=settings,
        embedder=embedder,
        client_overrides=overrides,
    )

    assert len(eval_report.results) == 2
    local_res, cloud_res = eval_report.results
    assert local_res.status == "completed"
    assert local_res.skill_f1 == pytest.approx(1.0)
    assert local_res.retrieval_hit_rate == pytest.approx(1.0)
    assert local_res.bullet_groundedness_rate == pytest.approx(1.0)
    assert cloud_res.status == "skipped"

    md_path = tmp_path / "results.md"
    charts_dir = tmp_path / "charts"
    report.generate_report(eval_report.model_dump(), output_md=md_path, charts_dir=charts_dir)
    assert md_path.is_file()
    assert "Skipped Configurations" in md_path.read_text(encoding="utf-8")
    assert (charts_dir / "quality_metrics.png").is_file()
    assert (charts_dir / "latency_throughput.png").is_file()

    # Verify update_readme replaces only content between RESULTS markers
    results_json = tmp_path / "results.json"
    results_json.write_text(json.dumps(eval_report.model_dump()), encoding="utf-8")
    readme_file = tmp_path / "README.md"
    readme_file.write_text(
        "# Title\n\n<!-- RESULTS:START -->\nold TBD\n<!-- RESULTS:END -->\n\n## Footer\n",
        encoding="utf-8",
    )
    assert update_readme.main(["--results", str(results_json), "--readme", str(readme_file)]) == 0
    updated_text = readme_file.read_text(encoding="utf-8")
    assert "old TBD" not in updated_text
    assert "`4b_local`" in updated_text
    assert "JARVIS_NUM_CTX=4096" in updated_text
    assert "## Footer" in updated_text


def test_update_readme_fails_clearly_when_markers_missing(tmp_path: Path) -> None:
    """update_readme returns non-zero when RESULTS markers are absent."""
    results_json = tmp_path / "results.json"
    results_json.write_text('{"num_items": 1, "results": []}', encoding="utf-8")
    readme_file = tmp_path / "README.md"
    readme_file.write_text("# No markers here\n", encoding="utf-8")

    assert update_readme.main(["--results", str(results_json), "--readme", str(readme_file)]) == 1


def test_update_readme_uses_recorded_ctx_and_flags_small_runs() -> None:
    """The header must reflect the context actually used and flag preliminary runs."""
    small = {"num_items": 2, "num_ctx": 2048, "top_k": 7, "results": []}
    text = update_readme.format_results_section(small)
    assert "JARVIS_NUM_CTX=2048" in text
    assert "Preliminary" in text

    full = {"num_items": 40, "num_ctx": 4096, "top_k": 7, "results": []}
    text = update_readme.format_results_section(full)
    assert "JARVIS_NUM_CTX=4096" in text
    assert "Preliminary" not in text
