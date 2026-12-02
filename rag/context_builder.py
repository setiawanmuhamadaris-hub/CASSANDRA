"""Source-aware external context builder for CASSANDRA Hybrid RAG (M4.2).

Clearly separates retrieved public facts from model-generated interpretation,
preserves URL/title/published_at/retrieved_at metadata, enforces a strict token
budget, and forbids invented citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from rag.source_ranker import RankedSource


@dataclass(frozen=True)
class BuiltExternalContext:
    """Bounded external knowledge block with explicit source provenance."""

    context_block: str
    citations: tuple[dict[str, Optional[str]], ...]
    estimated_tokens: int


class ExternalContextBuilder:
    """Formats ranked external sources for grounded, source-aware generation."""

    def __init__(self, max_tokens: int = 320) -> None:
        self._max_tokens = max(64, int(max_tokens))

    @staticmethod
    def _estimate_tokens(text: str, tokenizer: Any = None) -> int:
        if not text:
            return 0
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return len(tokenizer.encode(text))
        return max(1, (len(text) + 2) // 3)

    def build(
        self,
        sources: Sequence[RankedSource],
        *,
        max_tokens: Optional[int] = None,
        tokenizer: Any = None,
    ) -> BuiltExternalContext:
        if not sources:
            return BuiltExternalContext(
                context_block="",
                citations=(),
                estimated_tokens=0,
            )

        budget = max(64, int(max_tokens if max_tokens is not None else self._max_tokens))
        header = (
            "[FAKTA SUMBER EKSTERNAL — pisahkan fakta sumber dari interpretasi; "
            "JANGAN pernah mengarang kutipan atau URL di luar daftar berikut]:"
        )
        lines = [header]
        citations: list[dict[str, Optional[str]]] = []

        for idx, ranked in enumerate(sources, start=1):
            doc = ranked.document
            pub = f" | Terbit: {doc.published_at}" if doc.published_at else ""
            entry = (
                f"[{idx}] {doc.title} ({doc.url}{pub} | Diambil: {doc.retrieved_at})\n"
                f"    Ringkasan fakta: {doc.content}"
            )
            trial = "\n".join([*lines, entry])
            if self._estimate_tokens(trial, tokenizer) <= budget:
                lines.append(entry)
                citations.append(
                    {
                        "index": str(idx),
                        "title": doc.title,
                        "url": doc.url,
                        "published_at": doc.published_at,
                        "retrieved_at": doc.retrieved_at,
                    }
                )
            else:
                break

        if not citations:
            return BuiltExternalContext(
                context_block="",
                citations=(),
                estimated_tokens=0,
            )

        block = "\n".join(lines)
        return BuiltExternalContext(
            context_block=block,
            citations=tuple(citations),
            estimated_tokens=self._estimate_tokens(block, tokenizer),
        )
