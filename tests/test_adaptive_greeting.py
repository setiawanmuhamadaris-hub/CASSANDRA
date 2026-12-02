"""Unit tests for M4.2 Adaptive Greeting Engine.

Covers:
14. Adaptive greeting with no history
15. Adaptive greeting using an active project, active commitment, & listening preference
16. Greeting cooldown, session non-repeat guard, and user disable switch
17. No fabricated memories, no assumed emotions, and at most one proactive question
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory
from core.adaptive_greeting import AdaptiveGreetingEngine, GreetingMode


def test_adaptive_greeting_with_no_history_and_no_fabrication(tmp_path: Path) -> None:
    manager = MemoryManager(db_path=tmp_path / "cassandra.db")
    engine = AdaptiveGreetingEngine(memory_manager=manager)
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)

    res = engine.generate_greeting(session_id="sess-empty-1", now_utc=t0)
    assert res.should_display is True
    assert res.adaptive is True
    assert res.mode == GreetingMode.NO_HISTORY
    assert res.used_memory_ids == ()
    assert res.message.count("?") <= 1
    # Must NOT fabricate any project, deadline, or assumed emotion
    lowered = res.message.lower()
    for forbidden in ("proyek", "deadline", "skripsi", "sedih", "stres", "lelah"):
        assert forbidden not in lowered


def test_adaptive_greeting_uses_active_project_and_never_repeats_in_session(
    tmp_path: Path,
) -> None:
    manager = MemoryManager(db_path=tmp_path / "cassandra.db")
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    saved = manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROJECT.value,
            memory_key="project.cassandra_desktop",
            memory_value="aplikasi desktop CASSANDRA",
            confidence=0.90,
            importance=0.85,
        ),
        now_utc=t0,
    )
    assert saved.memory is not None

    engine = AdaptiveGreetingEngine(memory_manager=manager)
    res = engine.generate_greeting(session_id="sess-proj-1", now_utc=t0)
    assert res.mode == GreetingMode.ACTIVE_PROJECT
    assert res.adaptive is True
    assert "aplikasi desktop CASSANDRA" in res.message
    assert res.used_memory_ids == (saved.memory.memory_id,)
    assert res.message.count("?") <= 1

    # Calling again in the SAME session does NOT repeat the greeting
    repeat = engine.generate_greeting(session_id="sess-proj-1", now_utc=t0 + timedelta(minutes=1))
    assert repeat.mode == GreetingMode.SESSION_ALREADY_GREETED
    assert repeat.should_display is False
    assert repeat.message == ""


def test_adaptive_greeting_prioritizes_active_commitment_and_respects_expiration(
    tmp_path: Path,
) -> None:
    manager = MemoryManager(db_path=tmp_path / "cassandra.db")
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.TEMPORARY_CONTEXT.value,
            memory_key="temp.presentasi",
            memory_value="presentasi laporan bulanan",
            confidence=0.85,
            importance=0.80,
            expires_at=(t0 + timedelta(days=1)).isoformat(timespec="microseconds"),
        ),
        now_utc=t0,
    )

    engine = AdaptiveGreetingEngine(memory_manager=manager)
    res_active = engine.generate_greeting(
        session_id="sess-commit-1",
        now_utc=t0 + timedelta(hours=2),
        record_timestamp=False,
    )
    assert res_active.mode == GreetingMode.ACTIVE_COMMITMENT
    assert "presentasi laporan bulanan" in res_active.message
    assert res_active.message.count("?") <= 1

    # After expiration -> must NOT mention the expired commitment
    res_expired = engine.generate_greeting(
        session_id="sess-commit-2",
        now_utc=t0 + timedelta(days=3),
        record_timestamp=False,
    )
    assert res_expired.mode == GreetingMode.NO_HISTORY
    assert "presentasi" not in res_expired.message.lower()


def test_adaptive_greeting_cooldown_and_disable_toggle(tmp_path: Path) -> None:
    manager = MemoryManager(
        db_path=tmp_path / "cassandra.db",
        greeting_cooldown_minutes_default=120,
    )
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROJECT.value,
            memory_key="project.notes",
            memory_value="proyek catatan harian",
            confidence=0.90,
            importance=0.80,
        ),
        now_utc=t0,
    )

    engine = AdaptiveGreetingEngine(memory_manager=manager)

    # First session -> adaptive greeting shown & timestamp recorded
    g1 = engine.generate_greeting(session_id="sess-1", now_utc=t0)
    assert g1.mode == GreetingMode.ACTIVE_PROJECT

    # Second session 30 minutes later (within 120m cooldown) -> calm neutral non-proactive greeting
    g2 = engine.generate_greeting(
        session_id="sess-2", now_utc=t0 + timedelta(minutes=30)
    )
    assert g2.mode == GreetingMode.COOLDOWN_NEUTRAL
    assert g2.cooldown_active is True
    assert g2.adaptive is False
    assert g2.used_memory_ids == ()
    assert g2.message.count("?") == 0

    # Third session after cooldown expires (150m later) -> adaptive greeting allowed again
    g3 = engine.generate_greeting(
        session_id="sess-3", now_utc=t0 + timedelta(minutes=150)
    )
    assert g3.mode == GreetingMode.ACTIVE_PROJECT

    # User disables adaptive greetings -> returns static fallback without reading memories
    manager.set_adaptive_greeting_enabled(False)
    g4 = engine.generate_greeting(
        session_id="sess-4", now_utc=t0 + timedelta(hours=10)
    )
    assert g4.mode == GreetingMode.DISABLED
    assert g4.adaptive is False
    assert g4.used_memory_ids == ()
    assert "catatan harian" not in g4.message


def test_adaptive_greeting_respects_listening_preference(tmp_path: Path) -> None:
    manager = MemoryManager(db_path=tmp_path / "cassandra.db")
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PREFERENCE.value,
            memory_key="preference.listening_first",
            memory_value="Lebih nyaman didengarkan terlebih dahulu sebelum diberi saran",
            confidence=0.90,
            importance=0.90,
        ),
        now_utc=t0,
    )
    engine = AdaptiveGreetingEngine(memory_manager=manager)
    res = engine.generate_greeting(session_id="sess-listen", now_utc=t0)
    assert res.mode == GreetingMode.LISTENING_PREFERENCE
    assert "mendengarkan" in res.message.lower()
    assert res.message.count("?") <= 1
