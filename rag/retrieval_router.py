"""Hybrid local-vs-external retrieval router for CASSANDRA (M4.2).

Hybrid boundary rules:
- LOCAL_ONLY: raw journal, personal memories, profile, emotional conversations,
  reflection, conversation summaries, user feedback, personal preferences.
- EXTERNAL_SEARCH: ONLY when user explicitly asks for web/documentation/research
  lookup OR freshness is materially required, AND query passes QuerySanitizer,
  AND an external SearchProvider is explicitly enabled and configured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

from rag.query_sanitizer import QuerySanitizer, SanitizedQuery
from rag.search_provider import DisabledSearchProvider, SearchProvider


class RetrievalMode(str, Enum):
    """Routing decision for a user message."""

    LOCAL_ONLY = "local_only"
    EXTERNAL_SEARCH = "external_search"
    EXTERNAL_REQUESTED_UNCONFIGURED = "external_requested_unconfigured"


@dataclass(frozen=True)
class RouteDecision:
    """Structured routing verdict with privacy-sanitized external query (if applicable)."""

    mode: RetrievalMode
    reason: str
    sanitized_query: Optional[SanitizedQuery] = None
    should_use_local_memory: bool = True
    should_use_external_search: bool = False


_EXPLICIT_EXTERNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(cari\s+di\s+(web|internet|google|online)|search\s+(the\s+)?(web|online)"
        r"|cek\s+di\s+(web|internet)|riset\s+web|web\s+research)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(dokumentasi\s+resmi|official\s+docs?|research\s+paper|paper\s+penelitian"
        r"|jurnal\s+ilmiah|arxiv|rfc\s+\d+)\b",
        re.IGNORECASE,
    ),
)

_FRESHNESS_FACTUAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(berita\s+terbaru|latest\s+(news|version|release)|rilis\s+terbaru"
        r"|versi\s+terbaru|update\s+terbaru|current\s+(version|price|status))\b",
        re.IGNORECASE,
    ),
)

_EMOTIONAL_OR_PERSONAL_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(merasa\s+(sedih|lelah|capek|cemas|stres|kesepian|galau|bingung|takut)"
        r"|curhat|jurnal\s+harian|refleksi\s+diri|perasaanku|isi\s+hatiku"
        r"|i\s+feel\s+(sad|tired|anxious|stressed|lonely|overwhelmed))\b",
        re.IGNORECASE,
    ),
)


class RetrievalRouter:
    """Routes requests strictly between local personal memory and optional public RAG."""

    def __init__(
        self,
        *,
        provider: Optional[SearchProvider] = None,
        sanitizer: Optional[QuerySanitizer] = None,
        external_search_enabled: bool = False,
    ) -> None:
        self._provider: SearchProvider = provider or DisabledSearchProvider()
        self._sanitizer = sanitizer or QuerySanitizer()
        self._external_enabled = bool(external_search_enabled)

    @property
    def provider(self) -> SearchProvider:
        return self._provider

    @property
    def external_search_enabled(self) -> bool:
        return self._external_enabled and self._provider.is_configured

    def route(
        self,
        user_message: str,
        *,
        personal_memory_values: Sequence[str] = (),
    ) -> RouteDecision:
        """Determine whether to stay strictly local or perform sanitized external lookup."""
        text = (user_message or "").strip()
        if not text:
            return RouteDecision(
                mode=RetrievalMode.LOCAL_ONLY,
                reason="empty_message",
                should_use_local_memory=False,
                should_use_external_search=False,
            )

        explicit_external = any(p.search(text) for p in _EXPLICIT_EXTERNAL_PATTERNS)
        freshness_required = any(p.search(text) for p in _FRESHNESS_FACTUAL_PATTERNS)
        is_emotional_personal = any(
            p.search(text) for p in _EMOTIONAL_OR_PERSONAL_ONLY_PATTERNS
        )

        # Rule 4: Never search the web for ordinary emotional/reflective conversations
        if is_emotional_personal and not explicit_external:
            return RouteDecision(
                mode=RetrievalMode.LOCAL_ONLY,
                reason="emotional_or_personal_conversation_local_only",
                should_use_local_memory=True,
                should_use_external_search=False,
            )

        if not explicit_external and not freshness_required:
            return RouteDecision(
                mode=RetrievalMode.LOCAL_ONLY,
                reason="no_external_need_detected",
                should_use_local_memory=True,
                should_use_external_search=False,
            )

        # Always sanitize before considering external retrieval (zero personal context sent)
        sanitized = self._sanitizer.sanitize(
            text,
            personal_memory_values=personal_memory_values,
        )
        if not sanitized.safe_for_external:
            return RouteDecision(
                mode=RetrievalMode.LOCAL_ONLY,
                reason=f"query_blocked_by_privacy_sanitizer:{sanitized.blocked_reason}",
                sanitized_query=sanitized,
                should_use_local_memory=True,
                should_use_external_search=False,
            )

        if not self._external_enabled or not self._provider.is_configured:
            return RouteDecision(
                mode=RetrievalMode.EXTERNAL_REQUESTED_UNCONFIGURED,
                reason="external_provider_not_configured",
                sanitized_query=sanitized,
                should_use_local_memory=True,
                should_use_external_search=False,
            )

        return RouteDecision(
            mode=RetrievalMode.EXTERNAL_SEARCH,
            reason="explicit_or_freshness_public_lookup",
            sanitized_query=sanitized,
            should_use_local_memory=False,
            should_use_external_search=True,
        )
