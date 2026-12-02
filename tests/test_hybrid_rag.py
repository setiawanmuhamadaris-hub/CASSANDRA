"""Unit tests for M4.2 Hybrid Knowledge Architecture & Query Sanitization.

Covers:
21. Privacy-safe external query sanitization (strips PII, credentials, paths, personal memories)
22. No personal context or raw journal sent to external search; emotional chat stays local-only;
    provider-independent unconfigured default never touches network; source-aware context
    separates retrieved facts from model interpretation without inventing citations.
"""

from __future__ import annotations

import pytest

from rag.context_builder import ExternalContextBuilder
from rag.document_processor import DocumentProcessor
from rag.query_sanitizer import QuerySanitizer
from rag.retrieval_router import RetrievalMode, RetrievalRouter
from rag.search_provider import (
    DisabledSearchProvider,
    ExternalSearchNotConfiguredError,
    SearchProvider,
    SearchResult,
)
from rag.source_ranker import SourceRanker


class _MockConfiguredProvider(SearchProvider):
    def __init__(self) -> None:
        self.received_queries: list[str] = []

    @property
    def provider_name(self) -> str:
        return "mock_public_provider"

    @property
    def is_configured(self) -> bool:
        return True

    def search(self, sanitized_query: str, *, max_results: int = 3) -> list[SearchResult]:
        self.received_queries.append(sanitized_query)
        return [
            SearchResult(
                title="SQLite FTS5 Extension Documentation",
                url="https://www.sqlite.org/fts5.html",
                snippet="<p>FTS5 is an SQLite virtual table module that provides full-text search.</p>",
                published_at="2026-01-15",
                retrieved_at="2026-12-02T01:00:00Z",
                source_name="sqlite.org",
            )
        ][:max_results]


def test_query_sanitizer_strips_personal_memories_pii_and_blocks_secrets() -> None:
    sanitizer = QuerySanitizer()

    # Strips personal name, stored memory value, email, and Windows path
    res = sanitizer.sanitize(
        "Tolong cari di web dokumentasi resmi SQLite FTS5 untuk proyek pribadiku "
        "CASSANDRA di D:\\Users\\Aris\\secret.db hubungi aris@example.com namaku Aris",
        personal_memory_values=("Aris", "CASSANDRA", "Bandung"),
    )
    assert res.safe_for_external is True
    assert "aris" not in res.sanitized_query.lower()
    assert "cassandra" not in res.sanitized_query.lower()
    assert "example.com" not in res.sanitized_query.lower()
    assert "d:\\" not in res.sanitized_query.lower()
    assert "sqlite" in res.sanitized_query.lower()
    assert "fts5" in res.sanitized_query.lower()

    # Hard block when credentials/API keys/clinical info are present
    blocked_secret = sanitizer.sanitize(
        "Cari di web kenapa API key sk-secret123456789012345 gagal"
    )
    assert blocked_secret.safe_for_external is False
    assert blocked_secret.sanitized_query == ""

    blocked_clinical = sanitizer.sanitize(
        "Cari di web tentang diagnosis bipolar disorder saya"
    )
    assert blocked_clinical.safe_for_external is False

    # Purely personal/emotional statement becomes empty after stripping -> blocked
    blocked_personal = sanitizer.sanitize(
        "Namaku Aris, hari ini aku merasa sedih dan lelah di jurnal pribadiku.",
        personal_memory_values=("Aris",),
    )
    assert blocked_personal.safe_for_external is False


def test_router_keeps_emotional_and_personal_chat_strictly_local() -> None:
    provider = _MockConfiguredProvider()
    router = RetrievalRouter(provider=provider, external_search_enabled=True)

    # Emotional conversation MUST stay LOCAL_ONLY
    d_emo = router.route(
        "Hari ini aku merasa lelah dan cemas memikirkan pekerjaanku.",
        personal_memory_values=("Aris", "Proyek Desktop"),
    )
    assert d_emo.mode == RetrievalMode.LOCAL_ONLY
    assert d_emo.should_use_external_search is False
    assert d_emo.should_use_local_memory is True
    assert provider.received_queries == []

    # Ordinary reflective question MUST stay LOCAL_ONLY
    d_norm = router.route("Bagaimana cara membagi waktu antara kuliah dan proyek?")
    assert d_norm.mode == RetrievalMode.LOCAL_ONLY
    assert d_norm.should_use_external_search is False


def test_router_default_disabled_provider_and_configured_sanitized_lookup() -> None:
    # Default provider is disabled and never makes network calls
    default_provider = DisabledSearchProvider()
    assert default_provider.is_configured is False
    with pytest.raises(ExternalSearchNotConfiguredError):
        default_provider.search("SQLite FTS5 documentation")

    default_router = RetrievalRouter()
    d_unconf = default_router.route(
        "Cari di web dokumentasi resmi PySide6 QThread terbaru"
    )
    assert d_unconf.mode == RetrievalMode.EXTERNAL_REQUESTED_UNCONFIGURED
    assert d_unconf.should_use_external_search is False
    assert d_unconf.sanitized_query is not None
    assert d_unconf.sanitized_query.safe_for_external is True

    # Configured provider receives ONLY sanitized public query (zero personal data)
    mock_provider = _MockConfiguredProvider()
    active_router = RetrievalRouter(
        provider=mock_provider, external_search_enabled=True
    )
    decision = active_router.route(
        "Cari di web dokumentasi resmi SQLite FTS5 untuk namaku Aris di proyek Orion",
        personal_memory_values=("Aris", "Orion"),
    )
    assert decision.mode == RetrievalMode.EXTERNAL_SEARCH
    assert decision.should_use_external_search is True
    assert decision.sanitized_query is not None
    assert "aris" not in decision.sanitized_query.sanitized_query.lower()
    assert "orion" not in decision.sanitized_query.sanitized_query.lower()

    # Full public RAG pipeline: search -> process -> rank -> source-aware context builder
    raw_results = mock_provider.search(decision.sanitized_query.sanitized_query)
    docs = DocumentProcessor().process(raw_results)
    assert len(docs) == 1
    assert "<p>" not in docs[0].content

    ranked = SourceRanker().rank(decision.sanitized_query.sanitized_query, docs)
    built = ExternalContextBuilder(max_tokens=260).build(ranked)
    assert len(built.citations) == 1
    assert built.citations[0]["url"] == "https://www.sqlite.org/fts5.html"
    assert built.citations[0]["published_at"] == "2026-01-15"
    assert "https://www.sqlite.org/fts5.html" in built.context_block
    assert "JANGAN pernah mengarang kutipan" in built.context_block

    # Empty sources produce empty context (never invented citations)
    empty_built = ExternalContextBuilder().build([])
    assert empty_built.context_block == ""
    assert empty_built.citations == ()
