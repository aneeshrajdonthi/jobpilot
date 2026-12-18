"""Benchmark harness comparing 4B local, 8B local, cloud, and routed pipelines."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx
import numpy as np
from pydantic import BaseModel

from eval.dataset import EvalJDItem, load_eval_dataset, summarize_dataset
from eval.report import generate_report
from jobpilot.config import Settings, get_settings
from jobpilot.generation import (
    HallucinationGuardError,
    generate_tailored_output,
    verify_groundedness,
)
from jobpilot.ingest import parse_jd
from jobpilot.llm import (
    LLMClient,
    LLMResponse,
    LLMRouter,
    LocalOllamaClient,
    RouterConfig,
    StructuredOutputError,
    create_optional_cloud_client,
    estimate_cost_usd,
)
from jobpilot.matching import score_fit
from jobpilot.rag import EmbeddingClient, OllamaEmbeddingClient, ProfileRetriever
from jobpilot.schemas import JobPosting

logger = logging.getLogger("jobpilot.eval")

T = TypeVar("T", bound=BaseModel)

ConfigName = Literal["4b_local", "8b_local", "cloud", "router"]
DEFAULT_CONFIGS: tuple[ConfigName, ...] = ("4b_local", "8b_local", "cloud", "router")

_SKILL_CANONICAL_MAP: dict[str, str] = {
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "nodejs": "node.js",
    "node": "node.js",
    "js": "javascript",
    "ts": "typescript",
    "cpp": "c++",
    "tf": "tensorflow",
    "onnx runtime": "onnx",
    "apache kafka": "kafka",
    "apache airflow": "airflow",
    "apache spark": "pyspark",
    "spark": "pyspark",
}


class InstrumentedLLMClient(LLMClient):
    """Transparent wrapper tracking JSON error rates, latency, tokens, and cost."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        call_delay_sec: float = 0.0,
        retry_rate_limit: bool = False,
    ) -> None:
        super().__init__(model=inner.model)
        self.inner = inner
        self.provider_name = inner.provider_name
        self.call_delay_sec = call_delay_sec
        self.retry_rate_limit = retry_rate_limit
        self.total_calls = 0
        self.structured_calls = 0
        self.structured_failures = 0
        self.latencies_ms: list[float] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0

    def _run_with_backoff(self, fn: Callable[[], Any]) -> Any:
        if self.call_delay_sec > 0 and self.total_calls > 0:
            time.sleep(self.call_delay_sec)
        backoffs = (15.0, 30.0, 60.0)
        for attempt in range(len(backoffs) + 1):
            try:
                return fn()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if self.retry_rate_limit and status in {429, 503} and attempt < len(backoffs):
                    wait = backoffs[attempt]
                    logger.warning(
                        "Rate-limited/unavailable (%s) on %s; retrying in %.0fs...",
                        status,
                        self.model,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                raise

    def _record_response(self, resp: LLMResponse) -> None:
        self.total_calls += 1
        self.latencies_ms.append(resp.latency_ms)
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.cost_usd += estimate_cost_usd(
            resp.provider,
            resp.model,
            resp.prompt_tokens,
            resp.completion_tokens,
        )

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        resp: LLMResponse = self._run_with_backoff(
            lambda: self.inner.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        )
        self._record_response(resp)
        return resp

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> tuple[T, LLMResponse]:
        self.structured_calls += 1
        try:
            parsed, resp = self._run_with_backoff(
                lambda: self.inner.generate_structured(
                    prompt,
                    response_model,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            )
        except StructuredOutputError:
            self.structured_failures += 1
            raise
        self._record_response(resp)
        return parsed, resp


class ConfigEvalResult(BaseModel):
    """Aggregated evaluation metrics for one benchmark configuration."""

    config_name: str
    model: str
    status: Literal["completed", "skipped"] = "completed"
    skip_reason: str = ""
    samples_evaluated: int = 0
    skill_precision: float = 0.0
    skill_recall: float = 0.0
    skill_f1: float = 0.0
    fit_mae: float = 0.0
    fit_spearman: float = 0.0
    retrieval_hit_rate: float = 0.0
    bullet_groundedness_rate: float = 0.0
    invalid_json_rate: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_tokens_per_sec: float = 0.0
    cloud_share_pct: float = 0.0
    estimated_cost_usd: float = 0.0


class EvalRunReport(BaseModel):
    """Top-level serializable output produced by ``eval/run_eval.py``."""

    generated_at: str
    dataset_path: str
    dataset_summary: str
    num_items: int
    top_k: int
    num_ctx: int | None = None
    results: list[ConfigEvalResult]


def normalize_skill(skill: str) -> str:
    """Normalize a skill string for precision/recall matching."""
    cleaned = " ".join(skill.casefold().split())
    return _SKILL_CANONICAL_MAP.get(cleaned, cleaned)


def compute_skill_prf(predicted: list[str], expected: list[str]) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) for normalized extracted skills."""
    pred_set = {normalize_skill(s) for s in predicted if s.strip()}
    exp_set = {normalize_skill(s) for s in expected if s.strip()}
    if not pred_set and not exp_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not exp_set:
        return 0.0, 0.0, 0.0
    hits = len(pred_set & exp_set)
    precision = hits / len(pred_set)
    recall = hits / len(exp_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def _average_ranks(values: Sequence[float]) -> np.ndarray:
    """Compute 1-based average ranks (handling ties) without external scipy dependency."""
    n = len(values)
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[order[pos]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_correlation(expected: Sequence[float], predicted: Sequence[float]) -> float:
    """Compute Spearman rank correlation in [-1, 1] (0.0 if < 2 samples or zero variance)."""
    if len(expected) < 2 or len(expected) != len(predicted):
        return 0.0
    rx = _average_ranks(expected)
    ry = _average_ranks(predicted)
    rx_centered = rx - np.mean(rx)
    ry_centered = ry - np.mean(ry)
    denom = float(np.sqrt(np.sum(rx_centered**2) * np.sum(ry_centered**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx_centered * ry_centered) / denom)


def check_retrieval_hit(
    expected_chunks: list[str],
    retrieved_sections_and_sources: list[tuple[str, str]],
) -> bool | None:
    """Return True/False if ``expected_chunks`` is non-empty, else None."""
    if not expected_chunks:
        return None
    haystacks = [
        f"{section} {source}".casefold() for section, source in retrieved_sections_and_sources
    ]
    for target in expected_chunks:
        needle = target.casefold().strip()
        if needle and any(needle in hay for hay in haystacks):
            return True
    return False


def build_eval_client(
    config_name: ConfigName,
    settings: Settings,
) -> tuple[LLMClient | None, str]:
    """Instantiate the LLMClient for ``config_name`` or return ``(None, reason)`` if skipped."""
    if config_name == "4b_local":
        return (
            LocalOllamaClient(
                model=settings.default_model,
                host=settings.ollama_host,
                timeout_sec=settings.llm_timeout_sec,
                num_ctx=settings.jarvis_num_ctx,
            ),
            "",
        )
    if config_name == "8b_local":
        return (
            LocalOllamaClient(
                model=settings.comparison_model,
                host=settings.ollama_host,
                timeout_sec=settings.llm_timeout_sec,
                num_ctx=settings.jarvis_num_ctx,
            ),
            "",
        )
    if config_name == "cloud":
        cloud_settings = settings.model_copy(update={"cloud_enabled": True})
        cloud = create_optional_cloud_client(cloud_settings)
        if cloud is None:
            return None, "Skipped: no cloud API key configured in .env"
        return cloud, ""
    if config_name == "router":
        local = LocalOllamaClient(
            model=settings.default_model,
            host=settings.ollama_host,
            timeout_sec=settings.llm_timeout_sec,
            num_ctx=settings.jarvis_num_ctx,
        )
        cloud_llm: LLMClient | None = create_optional_cloud_client(settings)
        if cloud_llm is not None and getattr(cloud_llm, "_transport", None) is None:
            cloud_llm = InstrumentedLLMClient(
                cloud_llm,
                call_delay_sec=2.0,
                retry_rate_limit=True,
            )
        return (
            LLMRouter(
                local_client=local,
                cloud_client=cloud_llm,
                config=RouterConfig.from_settings(settings),
            ),
            "",
        )
    raise ValueError(f"Unknown eval config: {config_name}")


def evaluate_config(
    config_name: ConfigName,
    items: list[EvalJDItem],
    *,
    client: LLMClient | None,
    skip_reason: str = "",
    retriever: ProfileRetriever,
    store_dir: Path,
    top_k: int = 7,
) -> ConfigEvalResult:
    """Run the full parse -> retrieve -> score -> tailor benchmark for one config."""
    if client is None:
        logger.warning("Skipping config '%s': %s", config_name, skip_reason)
        return ConfigEvalResult(
            config_name=config_name,
            model="N/A",
            status="skipped",
            skip_reason=skip_reason,
        )

    is_live_cloud = client.provider_name == "cloud" and getattr(client, "_transport", None) is None
    instrumented = InstrumentedLLMClient(
        client,
        call_delay_sec=4.0 if is_live_cloud else 0.0,
        retry_rate_limit=is_live_cloud,
    )
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    expected_fits: list[float] = []
    predicted_fits: list[float] = []
    retrieval_hits: list[bool] = []
    grounded_flags: list[bool] = []

    for item in items:
        posting = JobPosting(
            source=f"eval:{item.id}",
            source_type="text",
            raw_text=item.jd_text,
        )
        try:
            # Pass router directly when evaluating router so stage context is preserved.
            active_llm: LLMClient = client if isinstance(client, LLMRouter) else instrumented
            parsed = parse_jd(posting, active_llm)
        except (StructuredOutputError, httpx.HTTPError) as exc:
            logger.warning("[%s] parse_jd failed on %s: %s", config_name, item.id, exc)
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            grounded_flags.append(False)
            continue

        predicted_skills = parsed.required_skills + parsed.nice_to_have_skills
        p, r, f1 = compute_skill_prf(predicted_skills, item.expected_skills)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

        chunks, skill_text = retriever.retrieve_with_skill_context(
            parsed,
            store_dir,
            top_k=top_k,
        )
        hit = check_retrieval_hit(
            item.expected_project_chunks,
            [(c.section, c.source) for c in chunks],
        )
        if hit is not None:
            retrieval_hits.append(hit)

        try:
            fit = score_fit(parsed, chunks, active_llm, extra_profile_text=skill_text or None)
            expected_fits.append(item.expected_fit)
            predicted_fits.append(fit.score)
        except (StructuredOutputError, httpx.HTTPError) as exc:
            logger.warning("[%s] score_fit failed on %s: %s", config_name, item.id, exc)
            grounded_flags.append(False)
            continue

        try:
            tailored = generate_tailored_output(parsed, fit, chunks, active_llm)
            grounded_flags.append(verify_groundedness(tailored, chunks).is_grounded)
        except (StructuredOutputError, HallucinationGuardError, httpx.HTTPError) as exc:
            logger.warning("[%s] generation failed on %s: %s", config_name, item.id, exc)
            grounded_flags.append(False)

    if isinstance(client, LLMRouter):
        decisions = client.decisions
        latencies = [d.latency_ms for d in decisions]
        total_comp_tokens = sum(d.completion_tokens for d in decisions)
        est_cost = client.total_cost_usd
        cloud_share = client.cloud_share * 100.0
        structured_failures = client.structured_failures
        structured_calls = max(client.structured_calls, 1)
    else:
        latencies = instrumented.latencies_ms
        total_comp_tokens = instrumented.completion_tokens
        est_cost = instrumented.cost_usd
        cloud_share = 100.0 if client.provider_name.startswith("cloud") else 0.0
        structured_failures = instrumented.structured_failures
        structured_calls = max(instrumented.structured_calls, 1)

    total_sec = sum(latencies) / 1000.0
    mean_tps = (total_comp_tokens / total_sec) if total_sec > 0 else 0.0
    mae = (
        float(np.mean(np.abs(np.asarray(predicted_fits) - np.asarray(expected_fits))))
        if predicted_fits
        else 0.0
    )
    spearman = compute_spearman_correlation(expected_fits, predicted_fits)

    return ConfigEvalResult(
        config_name=config_name,
        model=client.model,
        status="completed",
        samples_evaluated=len(items),
        skill_precision=round(float(np.mean(precisions)) if precisions else 0.0, 4),
        skill_recall=round(float(np.mean(recalls)) if recalls else 0.0, 4),
        skill_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
        fit_mae=round(mae, 2),
        fit_spearman=round(spearman, 4),
        retrieval_hit_rate=round(
            (sum(retrieval_hits) / len(retrieval_hits)) if retrieval_hits else 0.0,
            4,
        ),
        bullet_groundedness_rate=round(
            (sum(grounded_flags) / len(grounded_flags)) if grounded_flags else 0.0,
            4,
        ),
        invalid_json_rate=round(structured_failures / structured_calls, 4),
        mean_latency_ms=round(float(np.mean(latencies)) if latencies else 0.0, 1),
        p95_latency_ms=round(float(np.percentile(latencies, 95)) if latencies else 0.0, 1),
        mean_tokens_per_sec=round(mean_tps, 2),
        cloud_share_pct=round(cloud_share, 1),
        estimated_cost_usd=round(est_cost, 6),
    )


def run_benchmark(
    *,
    dataset_path: Path,
    configs: Sequence[ConfigName],
    settings: Settings,
    embedder: EmbeddingClient | None = None,
    client_overrides: Mapping[str, tuple[LLMClient | None, str]] | None = None,
    limit: int | None = None,
    top_k: int | None = None,
) -> EvalRunReport:
    """Execute benchmark across requested configurations and return ``EvalRunReport``."""
    items = load_eval_dataset(dataset_path)
    if limit is not None and limit > 0:
        items = items[:limit]

    effective_top_k = top_k if top_k is not None else settings.top_k
    emb = embedder or OllamaEmbeddingClient(
        model=settings.embed_model,
        host=settings.ollama_host,
    )
    retriever = ProfileRetriever(emb)

    results: list[ConfigEvalResult] = []
    for cfg in configs:
        if client_overrides and cfg in client_overrides:
            client, reason = client_overrides[cfg]
        else:
            client, reason = build_eval_client(cfg, settings)
        res = evaluate_config(
            cfg,
            items,
            client=client,
            skip_reason=reason,
            retriever=retriever,
            store_dir=settings.vectorstore_dir,
            top_k=effective_top_k,
        )
        results.append(res)

    return EvalRunReport(
        generated_at=datetime.now(UTC).isoformat(),
        dataset_path=str(dataset_path),
        dataset_summary=summarize_dataset(items),
        num_items=len(items),
        top_k=effective_top_k,
        num_ctx=settings.jarvis_num_ctx,
        results=results,
    )


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run JobPilot Phase 3 evaluation benchmark.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/jds.jsonl"),
        help="Path to labeled JSONL dataset.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=DEFAULT_CONFIGS,
        default=list(DEFAULT_CONFIGS),
        help="Model/router configurations to evaluate.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N JDs only.")
    parser.add_argument("--top-k", type=int, default=None, help="Override top-k retrieval.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results.json"),
        help="JSON output path.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=Path("eval/results.md"),
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--charts-dir",
        type=Path,
        default=Path("eval/charts"),
        help="Directory for generated matplotlib PNG charts.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Only write JSON results without generating markdown/charts.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    _configure_logging()
    args = parse_args(argv)
    settings = get_settings()

    report = run_benchmark(
        dataset_path=args.dataset,
        configs=args.configs,
        settings=settings,
        limit=args.limit,
        top_k=args.top_k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report.model_dump(), indent=2) + "\n", encoding="utf-8")
    logger.info("Saved evaluation JSON to %s", args.output)

    if not args.skip_report:
        generate_report(
            report.model_dump(),
            output_md=args.report_md,
            charts_dir=args.charts_dir,
        )
        logger.info(
            "Generated markdown report %s and charts in %s",
            args.report_md,
            args.charts_dir,
        )

    sys.stdout.write(f"Evaluation complete ({report.num_items} JDs) -> {args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
