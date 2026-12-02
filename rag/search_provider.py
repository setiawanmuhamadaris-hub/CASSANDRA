"""Provider-independent external search interface for CASSANDRA Hybrid RAG (M4.2).

Cloud search is strictly optional and disabled by default until the user
explicitly configures a provider and credentials. Never invents API keys or
undocumented endpoints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


class ExternalSearchNotConfiguredError(RuntimeError):
    """Raised when external search is invoked without an active configured provider."""


@dataclass(frozen=True)
class SearchResult:
    """Single public external search result with strict source provenance."""

    title: str
    url: str
    snippet: str
    retrieved_at: str
    published_at: Optional[str] = None
    source_name: Optional[str] = None


class SearchProvider(ABC):
    """Abstract provider-independent interface for external public knowledge lookup."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the external provider (e.g. 'none', 'tavily', 'brave', 'custom')."""

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Return True only when explicit user configuration & credentials exist."""

    @abstractmethod
    def search(
        self,
        sanitized_query: str,
        *,
        max_results: int = 3,
    ) -> list[SearchResult]:
        """Execute a public web/documentation search using a sanitized query only."""


class DisabledSearchProvider(SearchProvider):
    """Safe default no-op provider when no external cloud search is configured."""

    @property
    def provider_name(self) -> str:
        return "none"

    @property
    def is_configured(self) -> bool:
        return False

    def search(
        self,
        sanitized_query: str,
        *,
        max_results: int = 3,
    ) -> list[SearchResult]:
        _ = (sanitized_query, max_results)
        raise ExternalSearchNotConfiguredError(
            "Pencarian eksternal belum dikonfigurasi. CASSANDRA berjalan sepenuhnya lokal."
        )
