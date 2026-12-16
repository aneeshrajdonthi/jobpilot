"""Command-line interface for JobPilot."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from jobpilot.config import Settings, get_settings
from jobpilot.generation import HallucinationGuardError, generate_tailored_output
from jobpilot.ingest import JDIngestionError, ingest_jd, parse_jd
from jobpilot.llm import StructuredOutputError, create_llm_client
from jobpilot.matching import score_fit
from jobpilot.rag import (
    EmbeddingClient,
    EmbeddingError,
    OllamaEmbeddingClient,
    ProfileNotFoundError,
    ProfileRetriever,
    RetrievedChunk,
    VectorStoreError,
)
from jobpilot.schemas import FitResult, ParsedJD, TailoredOutput

logger = logging.getLogger("jobpilot.cli")


def _configure_logging(verbose: bool = False) -> None:
    """Configure stderr logging so stdout stays clean for parsed CLI output."""
    level = logging.DEBUG if verbose else logging.INFO
    pkg_logger = logging.getLogger("jobpilot")
    pkg_logger.setLevel(level)
    pkg_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))
    pkg_logger.addHandler(handler)


def create_embedding_client(
    settings: Settings,
    *,
    embed_model: str | None = None,
) -> EmbeddingClient:
    """Construct the configured ``EmbeddingClient``."""
    return OllamaEmbeddingClient(
        model=embed_model or settings.embed_model,
        host=settings.ollama_host,
    )


def format_parsed_jd(parsed: ParsedJD) -> str:
    """Format a ``ParsedJD`` cleanly for terminal display."""
    req = ", ".join(parsed.required_skills) if parsed.required_skills else "None listed"
    nice = ", ".join(parsed.nice_to_have_skills) if parsed.nice_to_have_skills else "None listed"
    lines = [
        f"Title:            {parsed.title}",
        f"Company:          {parsed.company}",
        f"Experience Level: {parsed.experience_level}",
        f"Location:         {parsed.location}",
        f"Required Skills:  {req}",
        f"Nice-to-Have:     {nice}",
    ]
    if parsed.summary:
        lines.append(f"Summary:          {parsed.summary}")
    return "\n".join(lines)


def format_match_report(
    parsed: ParsedJD,
    fit: FitResult,
    tailored: TailoredOutput,
    chunks: list[RetrievedChunk],
) -> str:
    """Format full match output (JD, fit breakdown, tailored bullets, outreach)."""
    matched = ", ".join(fit.matched_skills) if fit.matched_skills else "None"
    missing = ", ".join(fit.missing_skills) if fit.missing_skills else "None"
    bullets_block = "\n".join(
        f"  - [{bullet.source_chunk_id}] {bullet.text}" for bullet in tailored.bullets
    )
    sources_block = ", ".join(f"{c.chunk_id} ({c.score:.2f})" for c in chunks)

    sections = [
        "=== Parsed Job Description ===",
        format_parsed_jd(parsed),
        "",
        "=== Fit Assessment ===",
        (
            f"Overall Fit Score: {fit.score:.1f}/100 "
            f"(deterministic={fit.deterministic_score or 0.0:.1f}, "
            f"llm={fit.llm_score or 0.0:.1f})"
        ),
        f"Matched Skills:    {matched}",
        f"Missing Skills:    {missing}",
        f"Reasoning:         {fit.reasoning}",
        f"Retrieved Chunks:  {sources_block}",
        "",
        "=== Tailored Resume Bullets ===",
        bullets_block,
        "",
        f"=== Outreach Message ({len(tailored.outreach_message.split())} words) ===",
        tailored.outreach_message,
    ]
    return "\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level JobPilot CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="jobpilot",
        description="JobPilot — local-first AI job-matching agent.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_cmd = subparsers.add_parser(
        "parse",
        help="Ingest a job description (file path, URL, or --text) and extract structured JSON.",
    )
    parse_cmd.add_argument("source", help="Path to JD file, http(s) URL, or raw text with --text.")
    parse_cmd.add_argument(
        "--text",
        action="store_true",
        help="Treat the source argument directly as raw job description text.",
    )
    parse_cmd.add_argument(
        "--backend",
        choices=("openjarvis", "ollama", "cloud", "router"),
        default=None,
        help="Override configured LLM backend.",
    )
    parse_cmd.add_argument(
        "--model",
        default=None,
        help="Override configured model name (e.g. qwen3.5:4b, qwen3:8b).",
    )
    parse_cmd.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON instead of human-readable text.",
    )

    reindex_cmd = subparsers.add_parser(
        "reindex",
        help="Chunk and embed data/profile/*.md into the persistent FAISS vector store.",
    )
    reindex_cmd.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Directory containing candidate markdown files (default: data/profile).",
    )
    reindex_cmd.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Directory to persist FAISS index and metadata (default: data/vectorstore).",
    )
    reindex_cmd.add_argument(
        "--embed-model",
        default=None,
        help="Override embedding model (default: nomic-embed-text).",
    )

    match_cmd = subparsers.add_parser(
        "match",
        help="Parse a JD, retrieve matching profile chunks, score fit, and draft tailored output.",
    )
    match_cmd.add_argument("source", help="Path to JD file, http(s) URL, or raw text with --text.")
    match_cmd.add_argument(
        "--text",
        action="store_true",
        help="Treat the source argument directly as raw job description text.",
    )
    match_cmd.add_argument(
        "--backend",
        choices=("openjarvis", "ollama", "cloud", "router"),
        default=None,
        help="Override configured LLM backend.",
    )
    match_cmd.add_argument(
        "--model",
        default=None,
        help="Override configured model name (e.g. qwen3.5:4b, qwen3:8b).",
    )
    match_cmd.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of profile chunks to retrieve (default: 5).",
    )
    match_cmd.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Override vector store directory (default: data/vectorstore).",
    )
    match_cmd.add_argument(
        "--json",
        action="store_true",
        help="Output full match payload as JSON.",
    )

    return parser


def _handle_parse(args: argparse.Namespace) -> int:
    """Execute the ``jobpilot parse`` subcommand."""
    settings = get_settings()
    try:
        posting = ingest_jd(
            args.source,
            is_text=args.text,
            timeout_sec=settings.ingest_timeout_sec,
        )
        llm = create_llm_client(settings, backend=args.backend, model=args.model)
        parsed = parse_jd(posting, llm)
    except (JDIngestionError, StructuredOutputError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected failure during JD parsing: %s", exc)
        return 1

    output = parsed.model_dump_json(indent=2) if args.json else format_parsed_jd(parsed)
    sys.stdout.write(output + "\n")
    return 0


def _handle_reindex(args: argparse.Namespace) -> int:
    """Execute the ``jobpilot reindex`` subcommand."""
    settings = get_settings()
    profile_dir = args.profile_dir or settings.profile_dir
    store_dir = args.store_dir or settings.vectorstore_dir

    try:
        embedder = create_embedding_client(settings, embed_model=args.embed_model)
        retriever = ProfileRetriever(embedder)
        stats = retriever.reindex(profile_dir, store_dir)
    except (ProfileNotFoundError, EmbeddingError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected failure during profile reindex: %s", exc)
        return 1

    sys.stdout.write(
        f"Indexed {stats.files_indexed} file(s) into {stats.chunks_indexed} chunk(s) "
        f"using '{stats.embed_model}' -> {stats.store_dir}\n"
    )
    return 0


def _handle_match(args: argparse.Namespace) -> int:
    """Execute the ``jobpilot match`` subcommand."""
    settings = get_settings()
    store_dir = args.store_dir or settings.vectorstore_dir
    top_k = args.top_k if args.top_k is not None else settings.top_k

    try:
        posting = ingest_jd(
            args.source,
            is_text=args.text,
            timeout_sec=settings.ingest_timeout_sec,
        )
        llm = create_llm_client(settings, backend=args.backend, model=args.model)
        parsed = parse_jd(posting, llm)

        embedder = create_embedding_client(settings)
        retriever = ProfileRetriever(embedder)
        chunks, skill_text = retriever.retrieve_with_skill_context(
            parsed,
            store_dir,
            top_k=top_k,
        )

        fit = score_fit(parsed, chunks, llm, extra_profile_text=skill_text or None)
        tailored = generate_tailored_output(parsed, fit, chunks, llm)
    except (
        JDIngestionError,
        StructuredOutputError,
        VectorStoreError,
        EmbeddingError,
        HallucinationGuardError,
        ValueError,
    ) as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected failure during JD matching: %s", exc)
        return 1

    if args.json:
        payload = {
            "parsed_jd": parsed.model_dump(),
            "fit_result": fit.model_dump(),
            "tailored_output": tailored.model_dump(),
            "retrieved_chunks": [c.model_dump() for c in chunks],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        sys.stdout.write(format_match_report(parsed, fit, tailored, chunks) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``jobpilot``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _configure_logging(verbose=args.verbose)

    if args.command == "parse":
        return _handle_parse(args)
    if args.command == "reindex":
        return _handle_reindex(args)
    if args.command == "match":
        return _handle_match(args)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
