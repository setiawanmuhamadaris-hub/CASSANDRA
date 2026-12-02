"""Adaptive Indonesian Greeting Engine for CASSANDRA (M4.2).

Generates one calm, natural Indonesian session opening adapted from real,
verified active personal memories (projects, goals, active commitments, or
listening preferences) while strictly enforcing:
- Never fabricating memories or user activities
- Never assuming the user's current emotional state
- Asking at most ONE proactive question at a time
- Avoiding repeated greetings within the same session
- Respecting a configurable cooldown window
- Allowing the user to disable adaptive greetings completely
- Not always introducing CASSANDRA by name
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional

from continual_learning.memory.memory_manager import (
    MemoryItem,
    MemoryManager,
    parse_iso_utc,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus

logger = logging.getLogger(__name__)

DEFAULT_STATIC_GREETING_ID = (
    "Halo! Kamu bisa menuliskan apa yang sedang kamu pikirkan atau rasakan. "
    "Aku di sini untuk menemanimu berefleksi."
)
COOLDOWN_NEUTRAL_GREETING_ID = (
    "Aku di sini kapan pun kamu ingin mencatat pikiran atau bercerita."
)


class GreetingMode(str, Enum):
    """Mode chosen for a session opening message."""

    DISABLED = "disabled"
    SESSION_ALREADY_GREETED = "session_already_greeted"
    COOLDOWN_NEUTRAL = "cooldown_neutral"
    NO_HISTORY = "no_history"
    LISTENING_PREFERENCE = "listening_preference"
    ACTIVE_COMMITMENT = "active_commitment"
    ACTIVE_PROJECT = "active_project"
    ACTIVE_GOAL = "active_goal"


@dataclass(frozen=True)
class GreetingResult:
    """Structured opening greeting decision and provenance."""

    message: str
    mode: GreetingMode
    adaptive: bool
    used_memory_ids: tuple[str, ...] = ()
    cooldown_active: bool = False
    should_display: bool = True


def _compact_reference(text: str, max_chars: int = 72) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip()).strip(" .!?;:")
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped if len(clipped) >= 12 else cleaned[:max_chars].strip()


def _enforce_single_question(text: str) -> str:
    """Guarantee at most one question mark in a proactive greeting."""
    if text.count("?") <= 1:
        return text
    first_idx = text.find("?")
    head = text[: first_idx + 1]
    tail = text[first_idx + 1 :].replace("?", ".")
    return head + tail


class AdaptiveGreetingEngine:
    """Generates context-aware, non-intrusive Indonesian session greetings."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        *,
        static_fallback_message: str = DEFAULT_STATIC_GREETING_ID,
    ) -> None:
        self._manager = memory_manager
        self._static_fallback = (
            static_fallback_message.strip() or DEFAULT_STATIC_GREETING_ID
        )
        self._greeted_sessions: set[str] = set()

    def reset_session_guard(self, session_id: Optional[str] = None) -> None:
        """Clear in-memory session repeat guard (mainly for starting a fresh chat)."""
        if session_id is None:
            self._greeted_sessions.clear()
        else:
            self._greeted_sessions.discard(session_id)

    def _is_in_cooldown(self, now_dt: datetime) -> bool:
        cooldown_mins = self._manager.get_greeting_cooldown_minutes()
        if cooldown_mins <= 0:
            return False
        last_ts_str, _last_mode = self._manager.get_last_greeting_info()
        last_dt = parse_iso_utc(last_ts_str)
        if last_dt is None:
            return False
        return (now_dt - last_dt) < timedelta(minutes=cooldown_mins)

    @staticmethod
    def _extract_name(active_items: list[MemoryItem]) -> Optional[str]:
        for item in active_items:
            if (
                item.category == MemoryCategory.PROFILE.value
                and item.memory_key == "profile.name"
                and item.confidence >= 0.70
            ):
                first = item.memory_value.strip().split()[0]
                if 2 <= len(first) <= 24:
                    return first
        return None

    def generate_greeting(
        self,
        *,
        session_id: str,
        now_utc: Optional[datetime] = None,
        record_timestamp: bool = True,
    ) -> GreetingResult:
        """Produce at most one opening greeting for a new conversation session."""
        if session_id in self._greeted_sessions:
            return GreetingResult(
                message="",
                mode=GreetingMode.SESSION_ALREADY_GREETED,
                adaptive=False,
                should_display=False,
            )

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

        if not self._manager.is_adaptive_greeting_enabled():
            self._greeted_sessions.add(session_id)
            return GreetingResult(
                message=self._static_fallback,
                mode=GreetingMode.DISABLED,
                adaptive=False,
                should_display=True,
            )

        if self._is_in_cooldown(now_dt):
            self._greeted_sessions.add(session_id)
            return GreetingResult(
                message=COOLDOWN_NEUTRAL_GREETING_ID,
                mode=GreetingMode.COOLDOWN_NEUTRAL,
                adaptive=False,
                cooldown_active=True,
                should_display=True,
            )

        # Expire stale temporary memories before selecting greeting context
        active_items = self._manager.list_memories(
            status=MemoryStatus.ACTIVE.value,
            include_expired_sweep=True,
            now_utc=now_dt,
            limit=100,
        )

        name = self._extract_name(active_items)
        salutation = f"Hai {name}!" if name else "Hai!"

        # Check explicit user preference for listening-first style
        listening_pref = next(
            (
                m
                for m in active_items
                if m.category == MemoryCategory.PREFERENCE.value
                and m.memory_key == "preference.listening_first"
            ),
            None,
        )
        if listening_pref is not None:
            msg = _enforce_single_question(
                "Aku siap mendengarkan. Ada hal yang ingin kamu ceritakan hari ini?"
            )
            used_ids = (listening_pref.memory_id,)
            mode = GreetingMode.LISTENING_PREFERENCE
        else:
            # Priority 1: Recent active temporary commitment (non-expired)
            recent_commitment = next(
                (
                    m
                    for m in active_items
                    if m.category == MemoryCategory.TEMPORARY_CONTEXT.value
                    and m.confidence >= 0.70
                ),
                None,
            )
            # Priority 2: Recent active project
            recent_project = next(
                (
                    m
                    for m in active_items
                    if m.category == MemoryCategory.PROJECT.value
                    and m.confidence >= 0.70
                ),
                None,
            )
            # Priority 3: Recent active goal
            recent_goal = next(
                (
                    m
                    for m in active_items
                    if m.category == MemoryCategory.GOAL.value
                    and m.confidence >= 0.70
                ),
                None,
            )

            if recent_commitment is not None:
                ref = _compact_reference(recent_commitment.memory_value)
                msg = _enforce_single_question(
                    f"{salutation} Sebelumnya kamu sempat menyebut soal {ref}. "
                    "Bagaimana perkembangannya?"
                )
                used_ids = (recent_commitment.memory_id,)
                mode = GreetingMode.ACTIVE_COMMITMENT
            elif recent_project is not None:
                ref = _compact_reference(recent_project.memory_value)
                msg = _enforce_single_question(
                    f"{salutation} Bagaimana perkembangan {ref} yang sedang kamu kerjakan?"
                )
                used_ids = (recent_project.memory_id,)
                mode = GreetingMode.ACTIVE_PROJECT
            elif recent_goal is not None:
                ref = _compact_reference(recent_goal.memory_value)
                msg = _enforce_single_question(
                    f"{salutation} Bagaimana langkahmu menuju target {ref} sejauh ini?"
                )
                used_ids = (recent_goal.memory_id,)
                mode = GreetingMode.ACTIVE_GOAL
            else:
                msg = _enforce_single_question(
                    f"{salutation} Ada sesuatu yang ingin kamu ceritakan hari ini?"
                )
                used_ids = ()
                mode = GreetingMode.NO_HISTORY

        self._greeted_sessions.add(session_id)
        if record_timestamp:
            self._manager.record_greeting_shown(
                mode=mode.value,
                timestamp=now_dt.isoformat(timespec="microseconds"),
            )
            if used_ids:
                try:
                    self._manager.record_memory_access(
                        used_ids,
                        request_id=f"greeting:{session_id}",
                        access_type="greeting",
                    )
                except Exception as exc:
                    logger.warning("Failed to record greeting memory access: %s", exc)

        return GreetingResult(
            message=msg,
            mode=mode,
            adaptive=True,
            used_memory_ids=used_ids,
            cooldown_active=False,
            should_display=True,
        )
