"""Source ranker for public external knowledge chunks (M4.2)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from rag.document_processor import ProcessedDocument

_TOK_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


@dataclass(frozen=True)
class RankedSource:
    """Public document scored for relevance and citation metadata quality."""

    document: ProcessedDocument
    score: float
    relevance_score: float
    metadata_completeness: float


class SourceRanker:
    """Ranks processed public documents without needing an external vector DB."""

    def rank(
        self,
        query: str,
        documents: Sequence[ProcessedDocument],
        *,
        top_k: int = 3,
    ) -> list[RankedSource]:
        q_tokens = set(_TOK_RE.findall((query or "").lower()))
        ranked: list[RankedSource] = []

        for doc in documents:
            doc_tokens = set(_TOK_RE.findall(f"{doc.title} {doc.content}".lower()))
            if q_tokens and doc_tokens:
                overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            else:
                overlap = 0.0

            meta_pts = 0.6  # title + url + retrieved_at guaranteed by DocumentProcessor
            if doc.published_at:
                meta_pts += 0.25
            if doc.source_name:
                meta_pts += 0.15

            final = round(0.75 * overlap + 0.25 * meta_pts, 4)
            ranked.append(
                RankedSource(
                    document=doc,
                    score=final,
                    relevance_score=round(overlap, 4),
                    metadata_completeness=round(meta_pts, 4),
                )
            )

        ranked.sort(key=lambda r: (r.score, r.relevance_score), reverse=True)
        return ranked[: max(1, int(top_k))]
