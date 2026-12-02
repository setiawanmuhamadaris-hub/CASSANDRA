"""Hybrid Knowledge & Privacy-Safe External RAG Interface for CASSANDRA (M4.2)."""

from rag.context_builder import BuiltExternalContext, ExternalContextBuilder
from rag.document_processor import DocumentProcessor, ProcessedDocument
from rag.query_sanitizer import QuerySanitizer, SanitizedQuery
from rag.retrieval_router import RetrievalMode, RetrievalRouter, RouteDecision
from rag.search_provider import (
    DisabledSearchProvider,
    ExternalSearchNotConfiguredError,
    SearchProvider,
    SearchResult,
)
from rag.source_ranker import RankedSource, SourceRanker

__all__ = [
    "BuiltExternalContext",
    "DisabledSearchProvider",
    "DocumentProcessor",
    "ExternalContextBuilder",
    "ExternalSearchNotConfiguredError",
    "ProcessedDocument",
    "QuerySanitizer",
    "RankedSource",
    "RetrievalMode",
    "RetrievalRouter",
    "RouteDecision",
    "SanitizedQuery",
    "SearchProvider",
    "SearchResult",
    "SourceRanker",
]
