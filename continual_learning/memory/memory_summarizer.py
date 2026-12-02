"""Local privacy-safe conversation summarizer for CASSANDRA (M4.2).

Produces concise, non-clinical, policy-filtered local session summaries stored
in ``conversation_summaries`` without loading an extra LLM or sending any data
to external services.
"""

from __future__ import annotations

import logging
import re
from typing import Optional, Sequence

from continual_learning.memory.memory_manager import ConversationSummary, MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy

logger = logging.getLogger(__name__)

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "proyek": ("proyek", "project", "aplikasi", "sistem", "coding", "kode"),
    "pekerjaan": ("kerja", "pekerjaan", "kantor", "rapat", "meeting", "deadline", "klien"),
    "pendidikan": ("kuliah", "skripsi", "tesis", "ujian", "tugas", "belajar", "kampus"),
    "target": ("target", "tujuan", "rencana", "goal", "resolusi"),
    "rutinitas": ("rutinitas", "kebiasaan", "jadwal", "waktu", "pagi", "malam"),
    "refleksi": ("refleksi", "hari ini", "cerita", "pikiran"),
}


class MemorySummarizer:
    """Builds bounded local session summaries filtered through MemoryPolicy."""

    def __init__(
        self,
        manager: MemoryManager,
        policy: Optional[MemoryPolicy] = None,
    ) -> None:
        self._manager = manager
        self._policy = policy or manager.policy

    def summarize_session(
        self,
        *,
        session_id: str,
        history: Sequence[dict[str, str]],
        persist: bool = True,
    ) -> Optional[ConversationSummary]:
        """Summarize non-sensitive conversation themes locally."""
        user_turns = [
            str(m.get("content", "")).strip()
            for m in history
            if isinstance(m, dict) and str(m.get("role", "")).lower() == "user"
        ]
        user_turns = [t for t in user_turns if t]
        if not user_turns:
            return None

        safe_turns = [
            t
            for t in user_turns
            if self._policy.contains_sensitive_or_prohibited_content(t) is None
        ]
        if not safe_turns:
            return None

        joined_lower = " ".join(safe_turns).lower()
        detected_topics: list[str] = []
        for topic, keywords in _TOPIC_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", joined_lower) for kw in keywords):
                detected_topics.append(topic)

        if not detected_topics:
            detected_topics = ["refleksi"]

        topics_str = ", ".join(detected_topics[:4])
        summary_text = (
            f"Sesi percakapan lokal ({len(user_turns)} pesan pengguna) "
            f"membahas topik: {topics_str}."
        )

        if not persist:
            from continual_learning.experience_store import utc_now_iso

            now_iso = utc_now_iso()
            return ConversationSummary(
                summary_id="ephemeral",
                session_id=session_id,
                summary_text=summary_text,
                topics=tuple(detected_topics[:4]),
                turn_count=len(user_turns),
                created_at=now_iso,
                updated_at=now_iso,
            )

        return self._manager.save_conversation_summary(
            session_id=session_id,
            summary_text=summary_text,
            topics=detected_topics[:4],
            turn_count=len(user_turns),
        )
