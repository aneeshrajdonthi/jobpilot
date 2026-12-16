"""Job posting ingestion and structured parsing."""

from jobpilot.ingest.fetcher import (
    JDIngestionError,
    extract_text_from_html,
    fetch_url_jd,
    ingest_jd,
    is_url,
)
from jobpilot.ingest.parser import parse_jd

__all__ = [
    "JDIngestionError",
    "extract_text_from_html",
    "fetch_url_jd",
    "ingest_jd",
    "is_url",
    "parse_jd",
]
