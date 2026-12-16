"""Phase 0 smoke test: verify Ollama and OpenJarvis SDK inference + tokens/sec."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

logger = logging.getLogger("jobpilot.smoke_test")

DEFAULT_PROMPT = "Reply in one short sentence: What is local-first AI?"


@dataclass(frozen=True, slots=True)
class SmokeResult:
    """Result from a single smoke-test inference call."""

    backend: str
    model: str
    reply: str
    completion_tokens: int
    elapsed_sec: float
    tokens_per_sec: float


def _configure_logging() -> None:
    """Configure console logging using the standard logging module."""
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def run_ollama_smoke(
    prompt: str,
    model: str,
    host: str,
    timeout: float = 180.0,
) -> SmokeResult:
    """Send one chat prompt directly to Ollama's /api/chat endpoint."""
    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": 128, "num_ctx": 4096},
    }

    start = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
    elapsed = time.perf_counter() - start

    message = data.get("message") or {}
    reply = str(message.get("content", "")).strip()
    eval_count = int(data.get("eval_count", 0) or 0)
    eval_duration_ns = int(data.get("eval_duration", 0) or 0)

    if eval_count > 0 and eval_duration_ns > 0:
        tps = eval_count / (eval_duration_ns / 1_000_000_000)
    elif eval_count > 0 and elapsed > 0:
        tps = eval_count / elapsed
    else:
        tps = 0.0

    return SmokeResult(
        backend="ollama",
        model=model,
        reply=reply,
        completion_tokens=eval_count,
        elapsed_sec=elapsed,
        tokens_per_sec=tps,
    )


def run_openjarvis_smoke(prompt: str, model: str) -> SmokeResult:
    """Send one prompt through the OpenJarvis Python SDK (Jarvis.ask_full)."""
    from openjarvis import Jarvis

    start = time.perf_counter()
    with Jarvis(engine_key="ollama", model=model) as jarvis:
        result = jarvis.ask_full(
            prompt,
            context=False,
            temperature=0.2,
            max_tokens=512,
        )
    elapsed = time.perf_counter() - start

    reply = str(result.get("content", "")).strip()
    usage = result.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    tps = completion_tokens / elapsed if elapsed > 0 and completion_tokens > 0 else 0.0

    return SmokeResult(
        backend="openjarvis",
        model=str(result.get("model", model)),
        reply=reply,
        completion_tokens=completion_tokens,
        elapsed_sec=elapsed,
        tokens_per_sec=tps,
    )


def _log_result(result: SmokeResult) -> None:
    """Log a formatted smoke-test result."""
    logger.info(
        "[%s] model=%s | tokens=%d | elapsed=%.2fs | throughput=%.2f tok/s",
        result.backend,
        result.model,
        result.completion_tokens,
        result.elapsed_sec,
        result.tokens_per_sec,
    )
    logger.info("[%s] reply: %s", result.backend, result.reply)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the smoke test."""
    parser = argparse.ArgumentParser(
        description="Run JobPilot Phase 0 smoke test against Ollama and OpenJarvis."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("JOBPILOT_DEFAULT_MODEL", "qwen3.5:4b"),
        help="Ollama model tag to test (default: qwen3.5:4b).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        help="Ollama base URL (default: http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt text to send to both backends.",
    )
    parser.add_argument(
        "--skip-openjarvis",
        action="store_true",
        help="Only run the direct Ollama check.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the Phase 0 smoke test and return process exit code."""
    load_dotenv()
    _configure_logging()
    args = parse_args(argv)

    logger.info("Running Phase 0 smoke test (model=%s, host=%s)", args.model, args.host)

    try:
        ollama_result = run_ollama_smoke(args.prompt, model=args.model, host=args.host)
        _log_result(ollama_result)
    except Exception as exc:
        logger.error(
            "Ollama smoke test failed (%s). Is 'ollama serve' running and '%s' pulled?",
            exc,
            args.model,
        )
        return 1

    if not args.skip_openjarvis:
        try:
            jarvis_result = run_openjarvis_smoke(args.prompt, model=args.model)
            _log_result(jarvis_result)
        except Exception as exc:
            logger.error(
                "OpenJarvis smoke test failed (%s). Did you run 'uv run jarvis init'?",
                exc,
            )
            return 1

    logger.info("Phase 0 smoke test PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
