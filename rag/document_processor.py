"""Public document normalization and chunking for CASSANDRA Hybrid RAG (M4.2)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from rag.search_provider import SearchResult

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ProcessedDocument:
    """Cleaned public knowledge chunk preserving full citation provenance."""

    doc_id: str
    title: str
    url: str
    content: str
    retrieved_at: str
    published_at: Optional[str] = None
    source_name: Optional[str] = None


class DocumentProcessor:
    """Cleans and bounds external SearchResult payloads without altering URLs."""

    def __init__(self, max_chunk_chars: int = 360) -> None:
        self._max_chunk_chars = max(80, int(max_chunk_chars))

    @staticmethod
    def _clean_text(raw: str) -> str:
        no_html = _HTML_TAG_RE.sub(" ", raw or "")
        return _WS_RE.sub(" ", no_html).strip()

    def process(self, results: Sequence[SearchResult]) -> list[ProcessedDocument]:
        """Validate, clean, and deduplicate public SearchResult items."""
        processed: list[ProcessedDocument] = []
        seen_urls: set[str] = set()

        for res in results:
            url = (res.url or "").strip()
            title = self._clean_text(res.title)
            snippet = self._clean_text(res.snippet)
            if not url or not title or not snippet:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)

            if len(snippet) > self._max_chunk_chars:
                snippet = snippet[: self._max_chunk_chars].rsplit(" ", 1)[0].strip() + "..."

            doc_id = hashlib.sha256(f"{url}||{title}".encode("utf-8")).hexdigest()[:12]
            processed.append(
                ProcessedDocument(
                    doc_id=doc_id,
                    title=title,
                    url=url,
                    content=snippet,
                    retrieved_at=res.retrieved_at,
                    published_at=res.published_at,
                    source_name=res.source_name,
                )
            )
        return processed
