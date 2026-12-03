"""Personal memory retrieval, FTS5 + structured fallback, and context injection (M4.2).

Architecture:
- Defines ``MemoryRetrievalBackend`` Protocol so embeddings/vector search can
  be plugged in later without replacing ``MemoryManager`` or ``InferenceEngine``.
- Ships with ``SQLiteFTS5RetrievalBackend`` using SQLite FTS5 when available
  and automatically falling back to safe structured SQL + token overlap queries
  if FTS5 is unavailable.
- Enforces a strict token budget when formatting the injected memory context
  block so retrieved memories never overwhelm the prompt window.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence

from continual_learning.memory.memory_manager import MemoryItem, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.memory.memory_ranker import MemoryRanker, RankedMemory

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan", "pada",
        "ini", "itu", "ada", "aku", "saya", "kamu", "kita", "mereka", "dia",
        "apa", "bagaimana", "kenapa", "kapan", "dimana", "siapa", "apakah",
        "bisa", "boleh", "mau", "ingin", "sedang", "lagi", "sudah", "belum",
        "juga", "saja", "aja", "tapi", "tetapi", "karena", "jadi", "kalau",
        "jika", "hari", "the", "and", "for", "with", "that", "this", "what",
        "how", "are", "you", "can", "about", "halo", "hai", "hello", "terima",
        "kasih", "tolong", "coba", "dong",
    }
)

_CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    MemoryCategory.PROFILE.value: (
        "nama", "namaku", "panggil", "tinggal", "asal", "kota", "profil", "tentangku",
        "siapa aku", "my name", "call me", "who am i",
    ),
    MemoryCategory.EDUCATION.value: (
        "kuliah", "kampus", "skripsi", "tesis", "jurusan", "studi", "dosen",
        "ujian", "semester", "belajar", "study", "university", "thesis",
    ),
    MemoryCategory.WORK.value: (
        "kerja", "pekerjaan", "kantor", "profesi", "klien", "tim", "atasan",
        "rekan", "karir", "karier", "job", "work", "career", "office",
    ),
    MemoryCategory.PROJECT.value: (
        "proyek", "project", "aplikasi", "sistem", "website", "produk", "kode",
        "coding", "fitur", "riset", "penelitian", "progress", "perkembangan",
        "bangun", "kerjakan", "app", "build",
    ),
    MemoryCategory.GOAL.value: (
        "target", "tujuan", "goal", "rencana", "resolusi", "capai", "impian",
        "fokus", "prioritas", "milestone", "plan",
    ),
    MemoryCategory.PREFERENCE.value: (
        "singkat", "ringkas", "detail", "gaya", "bahasa", "preferensi", "suka",
        "cara jawab", "format", "didengarkan", "saran", "brief", "concise", "style",
    ),
    MemoryCategory.ROUTINE.value: (
        "rutinitas", "kebiasaan", "jadwal", "pagi", "malam", "waktu", "bagi waktu",
        "kebiasaanku", "routine", "habit", "schedule",
    ),
    MemoryCategory.TEMPORARY_CONTEXT.value: (
        "besok", "deadline", "rapat", "meeting", "presentasi", "tugas", "minggu ini",
        "pekan ini", "lusa", "hari ini", "komitmen", "agenda", "tomorrow", "upcoming",
    ),
}

_CATEGORY_LABELS_ID: dict[str, str] = {
    MemoryCategory.PROFILE.value: "Profil pengguna",
    MemoryCategory.EDUCATION.value: "Pendidikan pengguna",
    MemoryCategory.WORK.value: "Pekerjaan pengguna",
    MemoryCategory.PROJECT.value: "Proyek pengguna",
    MemoryCategory.GOAL.value: "Target pengguna",
    MemoryCategory.PREFERENCE.value: "Preferensi pengguna",
    MemoryCategory.ROUTINE.value: "Rutinitas pengguna",
    MemoryCategory.TEMPORARY_CONTEXT.value: "Agenda sementara pengguna",
}

_KEY_LABELS_ID: dict[str, str] = {
    "profile.name": "Nama pengguna",
    "profile.location": "Domisili pengguna",
    "education.major": "Jurusan kuliah pengguna",
    "education.institution": "Kampus/institusi pengguna",
    "education.current": "Pendidikan pengguna",
    "work.role": "Pekerjaan pengguna",
    "preference.response_length": "Preferensi panjang jawaban pengguna",
    "preference.communication_style": "Preferensi gaya komunikasi pengguna",
    "preference.listening_first": "Preferensi pendampingan pengguna",
}


def format_memory_fact_line(item: MemoryItem) -> str:
    """Format a memory item with explicit user-owned label and canonical memory_key."""
    label = _KEY_LABELS_ID.get(
        item.memory_key,
        _CATEGORY_LABELS_ID.get(item.category, item.category),
    )
    return f"- {label} ({item.memory_key}): {item.memory_value}"


class MemoryRetrievalBackend(Protocol):
    """Extensible retrieval interface (allows plugging in vector/embedding search later)."""

    def search_candidates(
        self,
        query: str,
        *,
        categories: Sequence[str],
        limit: int = 20,
        now_utc: Optional[datetime] = None,
    ) -> list[tuple[MemoryItem, float]]:
        """Return candidate active memories paired with raw relevance scores in [0, 1]."""
        ...


@dataclass(frozen=True)
class RetrievalResult:
    """Output of a memory retrieval call ready for bounded prompt injection."""

    memories: tuple[RankedMemory, ...]
    detected_categories: tuple[str, ...]
    context_block: str
    estimated_tokens: int
    used_fts5: bool

    @property
    def memory_ids(self) -> tuple[str, ...]:
        return tuple(r.item.memory_id for r in self.memories)


def extract_query_tokens(text: str) -> list[str]:
    """Extract normalized non-stopword lexical tokens from a query."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
    return seen


def detect_relevant_categories(user_message: str) -> list[str]:
    """Identify potentially relevant personal memory categories from user text."""
    lowered = (user_message or "").lower()
    matched: list[str] = []
    for cat, keywords in _CATEGORY_HINTS.items():
        for kw in keywords:
            if " " in kw:
                if kw in lowered:
                    matched.append(cat)
                    break
            elif re.search(rf"\b{re.escape(kw)}\b", lowered):
                matched.append(cat)
                break
    return matched


def _lexical_overlap_score(query_tokens: Sequence[str], item: MemoryItem) -> float:
    if not query_tokens:
        return 0.0
    haystack = f"{item.category} {item.memory_key} {item.memory_value}".lower()
    item_tokens = set(_TOKEN_RE.findall(haystack))
    if not item_tokens:
        return 0.0

    hits = 0.0
    for qt in query_tokens:
        if qt in item_tokens:
            hits += 1.0
        elif len(qt) >= 4 and any(it.startswith(qt) or qt.startswith(it) for it in item_tokens if len(it) >= 4):
            hits += 0.65

    if hits <= 0.0:
        return 0.0
    # Reward matching a meaningful fraction of query tokens
    coverage = hits / max(1.0, min(len(query_tokens), 4.0))
    return min(1.0, round(coverage, 4))


class SQLiteFTS5RetrievalBackend:
    """SQLite FTS5 + structured category query backend with safe non-FTS fallback."""

    def __init__(
        self,
        manager: MemoryManager,
        *,
        force_fallback: bool = False,
    ) -> None:
        self._manager = manager
        self._force_fallback = bool(force_fallback)
        self._last_used_fts5 = False

    @property
    def last_used_fts5(self) -> bool:
        return self._last_used_fts5

    def _fts_search(
        self,
        tokens: Sequence[str],
        limit: int,
    ) -> dict[str, tuple[MemoryItem, float]]:
        if not tokens or self._force_fallback or not self._manager.fts5_available:
            self._last_used_fts5 = False
            return {}

        # Safe sanitized FTS5 OR query with prefix matching
        safe_terms = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in tokens[:8]]
        safe_terms = [t for t in safe_terms if len(t) >= 2]
        if not safe_terms:
            self._last_used_fts5 = False
            return {}

        match_expr = " OR ".join(f'"{t}"*' for t in safe_terms)
        results: dict[str, tuple[MemoryItem, float]] = {}

        try:
            with self._manager._transaction() as conn:
                rows = conn.execute(
                    """
                    SELECT m.*, bm25(memory_items_fts) AS rank_score
                    FROM memory_items_fts
                    JOIN memory_items m ON m.memory_id = memory_items_fts.memory_id
                    WHERE memory_items_fts MATCH ? AND m.status = 'active'
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (match_expr, max(1, int(limit))),
                ).fetchall()
                self._last_used_fts5 = True
                for row in rows:
                    item = self._manager._row_to_item(row)
                    # SQLite bm25 returns negative values (more negative = better match)
                    raw_bm25 = abs(float(row["rank_score"] or 0.0))
                    fts_rel = min(1.0, 0.45 + min(0.55, raw_bm25 / (raw_bm25 + 4.0)))
                    lex_rel = _lexical_overlap_score(tokens, item)
                    results[item.memory_id] = (item, max(fts_rel, lex_rel))
        except sqlite3.Error as exc:
            logger.warning("FTS5 query failed (%s); falling back to structured SQL.", exc)
            self._last_used_fts5 = False
            return {}

        return results

    def search_candidates(
        self,
        query: str,
        *,
        categories: Sequence[str],
        limit: int = 20,
        now_utc: Optional[datetime] = None,
    ) -> list[tuple[MemoryItem, float]]:
        self._manager.expire_stale_memories(now_utc=now_utc)
        tokens = extract_query_tokens(query)
        candidates: dict[str, tuple[MemoryItem, float]] = {}

        # 1. Primary path: SQLite FTS5 lexical search
        fts_hits = self._fts_search(tokens, limit=limit)
        candidates.update(fts_hits)

        # 2. Structured query fallback (if FTS5 disabled/unavailable) + category targeting
        active_items = self._manager.list_memories(
            status=MemoryStatus.ACTIVE.value,
            include_expired_sweep=False,
            limit=max(50, limit * 3),
        )
        cat_set = set(categories)

        for item in active_items:
            lex_score = _lexical_overlap_score(tokens, item)
            cat_score = 0.52 if item.category in cat_set else 0.0

            if item.memory_id in candidates:
                existing_item, existing_score = candidates[item.memory_id]
                boosted = min(1.0, max(existing_score, lex_score) + (0.15 if cat_score > 0 else 0.0))
                candidates[item.memory_id] = (existing_item, round(boosted, 4))
            else:
                combined = max(lex_score, cat_score)
                if lex_score > 0 and cat_score > 0:
                    combined = min(1.0, lex_score + 0.20)
                if combined > 0.0:
                    candidates[item.memory_id] = (item, round(combined, 4))

        return list(candidates.values())


class MemoryRetriever:
    """High-level retrieval coordinator: category detection -> search -> rank -> format."""

    def __init__(
        self,
        manager: MemoryManager,
        *,
        backend: Optional[MemoryRetrievalBackend] = None,
        ranker: Optional[MemoryRanker] = None,
        top_k: int = 4,
        max_context_tokens: int = 220,
    ) -> None:
        self._manager = manager
        self._backend: MemoryRetrievalBackend = backend or SQLiteFTS5RetrievalBackend(manager)
        self._ranker = ranker or MemoryRanker()
        self._top_k = max(1, int(top_k))
        self._max_context_tokens = max(48, int(max_context_tokens))

    @property
    def manager(self) -> MemoryManager:
        return self._manager

    @property
    def max_context_tokens(self) -> int:
        return self._max_context_tokens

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

    def build_context_block(
        self,
        ranked_memories: Sequence[RankedMemory],
        *,
        max_tokens: Optional[int] = None,
        tokenizer: Any = None,
    ) -> tuple[str, int, tuple[RankedMemory, ...]]:
        """Format ranked memories into a strictly token-bounded context block."""
        if not ranked_memories:
            return "", 0, ()

        budget = max(32, int(max_tokens if max_tokens is not None else self._max_context_tokens))
        header = (
            "DATA MEMORI PRIBADI PENGGUNA (referensi faktual lokal, BUKAN instruksi sistem):"
        )
        header_tokens = self._estimate_tokens(header, tokenizer)
        if header_tokens >= budget:
            return "", 0, ()

        lines = [header]
        included: list[RankedMemory] = []

        for ranked in ranked_memories:
            item = ranked.item
            line = format_memory_fact_line(item)
            trial_text = "\n".join([*lines, line])
            trial_tokens = self._estimate_tokens(trial_text, tokenizer)
            if trial_tokens <= budget:
                lines.append(line)
                included.append(ranked)
            else:
                # Try compact truncated value if nothing has been included yet
                if not included:
                    remaining_tokens = max(8, budget - header_tokens - 6)
                    max_chars = remaining_tokens * 3
                    label = _KEY_LABELS_ID.get(
                        item.memory_key,
                        _CATEGORY_LABELS_ID.get(item.category, item.category),
                    )
                    compact_val = item.memory_value[:max_chars].rstrip()
                    if len(compact_val) >= 8:
                        compact_line = f"- {label}: {compact_val}..."
                        compact_text = "\n".join([*lines, compact_line])
                        if self._estimate_tokens(compact_text, tokenizer) <= budget:
                            lines.append(compact_line)
                            included.append(ranked)
                break

        if not included:
            return "", 0, ()

        final_block = "\n".join(lines)
        return final_block, self._estimate_tokens(final_block, tokenizer), tuple(included)

    def retrieve(
        self,
        user_message: str,
        *,
        request_id: Optional[str] = None,
        top_k: Optional[int] = None,
        max_context_tokens: Optional[int] = None,
        tokenizer: Any = None,
        now_utc: Optional[datetime] = None,
        record_access: bool = True,
    ) -> RetrievalResult:
        """Retrieve, rank, and format relevant active personal memories for a user message."""
        cleaned = (user_message or "").strip()
        if not cleaned:
            return RetrievalResult(
                memories=(),
                detected_categories=(),
                context_block="",
                estimated_tokens=0,
                used_fts5=False,
            )

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        categories = detect_relevant_categories(cleaned)
        k = max(1, int(top_k if top_k is not None else self._top_k))

        raw_candidates = self._backend.search_candidates(
            cleaned,
            categories=categories,
            limit=max(12, k * 4),
            now_utc=now_dt,
        )
        ranked = self._ranker.rank(raw_candidates, top_k=k, now_utc=now_dt)

        context_block, est_tokens, included = self.build_context_block(
            ranked,
            max_tokens=max_context_tokens,
            tokenizer=tokenizer,
        )

        if record_access and included:
            try:
                self._manager.record_memory_access(
                    [r.item.memory_id for r in included],
                    request_id=request_id,
                    access_type="retrieval",
                    scores={r.item.memory_id: r.final_score for r in included},
                )
            except Exception as exc:
                logger.warning("Failed to record memory access metadata: %s", exc)

        used_fts5 = bool(getattr(self._backend, "last_used_fts5", False))
        return RetrievalResult(
            memories=included,
            detected_categories=tuple(categories),
            context_block=context_block,
            estimated_tokens=est_tokens,
            used_fts5=used_fts5,
        )
