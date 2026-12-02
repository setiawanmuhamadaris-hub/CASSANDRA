"""Local-first Automatic Personal Memory subsystem for CASSANDRA (M4.2)."""

from continual_learning.memory.memory_extractor import (
    ExtractionBatchResult,
    MemoryExtractor,
)
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    ConversationSummary,
    MemoryCandidate,
    MemoryHistoryEntry,
    MemoryItem,
    MemoryManager,
    MemoryPolicyRejectedError,
    MemorySaveOutcome,
    MemoryStoreError,
    apply_memory_migrations,
)
from continual_learning.memory.memory_policy import (
    VALID_MEMORY_CATEGORIES,
    VALID_MEMORY_STATUSES,
    VALID_PRIVACY_CLASSES,
    MemoryCategory,
    MemoryPolicy,
    MemoryStatus,
    PolicyDecision,
    PrivacyClass,
)
from continual_learning.memory.memory_ranker import MemoryRanker, RankedMemory
from continual_learning.memory.memory_retriever import (
    MemoryRetrievalBackend,
    MemoryRetriever,
    RetrievalResult,
    SQLiteFTS5RetrievalBackend,
)
from continual_learning.memory.memory_summarizer import MemorySummarizer

__all__ = [
    "CURRENT_MEMORY_SCHEMA_VERSION",
    "ConversationSummary",
    "ExtractionBatchResult",
    "MemoryCandidate",
    "MemoryCategory",
    "MemoryExtractor",
    "MemoryHistoryEntry",
    "MemoryItem",
    "MemoryManager",
    "MemoryPolicy",
    "MemoryPolicyRejectedError",
    "MemoryRanker",
    "MemoryRetrievalBackend",
    "MemoryRetriever",
    "MemorySaveOutcome",
    "MemoryStatus",
    "MemoryStoreError",
    "MemorySummarizer",
    "PolicyDecision",
    "PrivacyClass",
    "RankedMemory",
    "RetrievalResult",
    "SQLiteFTS5RetrievalBackend",
    "VALID_MEMORY_CATEGORIES",
    "VALID_MEMORY_STATUSES",
    "VALID_PRIVACY_CLASSES",
    "apply_memory_migrations",
]
