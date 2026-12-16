"""Job description ingestion from plain text, local files, and URLs."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from jobpilot.schemas import JobPosting

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "JobPilot/0.1 (local-first job matching agent)"
_NOISE_TAGS = ("script", "style", "noscript", "svg", "iframe", "template")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


class JDIngestionError(RuntimeError):
    """Raised when a job description cannot be loaded or extracted."""


def is_url(value: str) -> bool:
    """Return True if ``value`` is an http or https URL with a network location."""
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def extract_text_from_html(html: str) -> tuple[str, str | None]:
    """Extract clean readable text and optional page title from raw HTML."""
    soup = BeautifulSoup(html, "lxml")
    page_title: str | None = None
    if soup.title and soup.title.string:
        title_text = " ".join(soup.title.string.split()).strip()
        page_title = title_text or None

    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = [
        " ".join(line.split()).strip()
        for line in root.get_text(separator="\n").splitlines()
    ]
    non_empty_lines = [line for line in lines if line]
    text = "\n".join(non_empty_lines)
    text = _MULTI_BLANK_RE.sub("\n\n", text).strip()

    # Fallback to full body if <main>/<article> yielded almost nothing
    if len(text) < 80 and root is not soup.body and soup.body is not None:
        fallback_lines = [
            " ".join(line.split()).strip()
            for line in soup.body.get_text(separator="\n").splitlines()
        ]
        fallback_text = "\n".join(line for line in fallback_lines if line)
        if len(fallback_text) > len(text):
            text = _MULTI_BLANK_RE.sub("\n\n", fallback_text).strip()

    return text, page_title


def fetch_url_jd(
    url: str,
    *,
    timeout_sec: float = 15.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> JobPosting:
    """Fetch a job posting URL over HTTP(S) and extract its readable text."""
    if not is_url(url):
        raise JDIngestionError(f"Invalid job posting URL: {url!r}")

    logger.info("Fetching job posting from URL: %s", url)
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,text/plain,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    try:
        with httpx.Client(
            timeout=timeout_sec,
            follow_redirects=True,
            headers=headers,
        ) as client:
            response = client.get(url)
            response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise JDIngestionError(f"Timed out fetching URL after {timeout_sec:.1f}s: {url}") from exc
    except httpx.HTTPStatusError as exc:
        raise JDIngestionError(
            f"HTTP {exc.response.status_code} while fetching job URL: {url}"
        ) from exc
    except httpx.RequestError as exc:
        raise JDIngestionError(f"Network error fetching job URL {url}: {exc}") from exc

    content_type = response.headers.get("content-type", "").lower()
    raw_body = response.text
    page_title: str | None = None

    if "html" in content_type or "<html" in raw_body[:500].lower():
        text, page_title = extract_text_from_html(raw_body)
    else:
        text = raw_body.strip()

    if not text:
        raise JDIngestionError(f"No readable job description text extracted from URL: {url}")

    return JobPosting(
        source=str(response.url),
        source_type="url",
        raw_text=text,
        page_title=page_title,
    )


def ingest_jd(
    source: str,
    *,
    is_text: bool = False,
    timeout_sec: float = 15.0,
) -> JobPosting:
    """Ingest a job description from raw text, a local file path, or an HTTP(S) URL."""
    stripped = source.strip()
    if not stripped:
        raise JDIngestionError("Job description input is empty.")

    if is_text:
        return JobPosting(source="inline", source_type="text", raw_text=stripped)

    if is_url(stripped):
        return fetch_url_jd(stripped, timeout_sec=timeout_sec)

    path = Path(stripped)
    if path.is_file():
        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise JDIngestionError(f"Failed to read job file '{path}': {exc}") from exc
        if not content:
            raise JDIngestionError(f"Job file '{path}' is empty.")
        logger.info("Loaded job posting from file: %s (%d chars)", path, len(content))
        return JobPosting(source=str(path), source_type="file", raw_text=content)

    raise JDIngestionError(
        f"Source '{stripped}' is neither a valid http(s) URL nor an existing file. "
        "Pass --text to treat the input as raw job description text."
    )
