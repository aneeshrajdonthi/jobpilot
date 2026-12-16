"""Markdown-aware profile chunking for candidate résumés and project notes."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


class ProfileNotFoundError(FileNotFoundError):
    """Raised when no markdown profile files exist to index."""


class ProfileChunk(BaseModel):
    """A single indexed chunk from a candidate markdown profile."""

    chunk_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown text into ``(section_heading, body_text)`` pairs."""
    sections: list[tuple[str, str]] = []
    current_heading = "Profile"
    current_lines: list[str] = []

    for raw_line in markdown.splitlines():
        match = _HEADING_RE.match(raw_line)
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(raw_line)

    trailing_body = "\n".join(current_lines).strip()
    if trailing_body:
        sections.append((current_heading, trailing_body))

    return sections


def chunk_markdown(
    text: str,
    *,
    source: str,
    max_words: int = 160,
    overlap_words: int = 30,
) -> list[ProfileChunk]:
    """Chunk markdown into overlapping section-aware ``ProfileChunk`` objects."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words")

    chunks: list[ProfileChunk] = []
    chunk_idx = 0

    for section, body in _split_sections(text):
        words = body.split()
        if not words:
            continue

        if len(words) <= max_words:
            chunk_text = f"[{section}]\n{body}"
            chunks.append(
                ProfileChunk(
                    chunk_id=f"{source}#{chunk_idx}",
                    source=source,
                    section=section,
                    content=chunk_text,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1
            continue

        step = max_words - overlap_words
        start = 0
        while start < len(words):
            window = words[start : start + max_words]
            chunk_text = f"[{section}]\n{' '.join(window)}"
            chunks.append(
                ProfileChunk(
                    chunk_id=f"{source}#{chunk_idx}",
                    source=source,
                    section=section,
                    content=chunk_text,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1
            if start + max_words >= len(words):
                break
            start += step

    return chunks


def load_profile_chunks(
    profile_dir: Path,
    *,
    max_words: int = 160,
    overlap_words: int = 30,
) -> tuple[list[ProfileChunk], int]:
    """Load and chunk all ``*.md`` files under ``profile_dir``."""
    if not profile_dir.exists():
        raise ProfileNotFoundError(
            f"Profile directory '{profile_dir}' does not exist. "
            "Add your resume/project markdown files under data/profile/."
        )

    md_files = sorted(p for p in profile_dir.glob("*.md") if p.is_file())
    if not md_files:
        raise ProfileNotFoundError(
            f"No *.md files found in '{profile_dir}'. "
            "Add markdown résumé or project notes before running reindex."
        )

    all_chunks: list[ProfileChunk] = []
    for md_path in md_files:
        raw_text = md_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            continue
        file_chunks = chunk_markdown(
            raw_text,
            source=md_path.name,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        all_chunks.extend(file_chunks)

    if not all_chunks:
        raise ProfileNotFoundError(
            f"Markdown files in '{profile_dir}' produced zero non-empty chunks."
        )

    logger.info(
        "Chunked %d markdown file(s) from '%s' into %d chunks.",
        len(md_files),
        profile_dir,
        len(all_chunks),
    )
    return all_chunks, len(md_files)
