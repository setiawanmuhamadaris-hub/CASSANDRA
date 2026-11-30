"""Automated tests for FeedbackCollector explicit collection policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from continual_learning.experience_store import (
    ExperienceStore,
    ExportStatus,
    FeedbackType,
    PreferenceCategory,
    ValidationError,
)
from continual_learning.feedback_collector import FeedbackCollector


def test_no_automatic_feedback_capture_on_init(tmp_path: Path) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-quiet")

    assert collector.list_all_feedback() == []
    assert collector.list_approved_examples() == []


def test_positive_and_negative_feedback_signals_not_auto_approved(
    tmp_path: Path,
) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-signals")

    pos = collector.record_helpful(
        "Hari ini aku merasa lebih tenang setelah berjalan kaki.",
        "Senang mendengar jalan kaki tadi membantu pikiranmu lebih tenang.",
    )
    assert pos.feedback_type == FeedbackType.HELPFUL.value
    assert pos.training_approved is False
    assert pos.explicit_training_consent is False

    neg = collector.record_not_helpful(
        "Aku bingung memulai tugas yang menumpuk.",
        "Kerjakan saja semuanya sekaligus sekarang.",
    )
    assert neg.feedback_type == FeedbackType.NOT_HELPFUL.value
    assert neg.preferred_response is None
    assert neg.rejected_response == "Kerjakan saja semuanya sekaligus sekarang."
    assert neg.training_approved is False

    # Cannot approve negative-only record without writing a replacement response first
    with pytest.raises(ValidationError):
        collector.approve_example(neg.feedback_id, explicit_training_consent=True)


def test_correction_and_explicit_learning_example_approval(tmp_path: Path) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-learn")

    corr = collector.record_correction(
        user_message="Aku lagi stres karena tiga tugas mepet deadline.",
        assistant_response="Jangan stres, kerjakan saja pelan-pelan.",
        preferred_response="Wajar kalau terasa menekan dengan tiga deadline berdekatan. Mau kita uraikan mana yang paling ringan untuk dimulai dulu?",
        preference_category=PreferenceCategory.WARMTH,
        explicit_training_consent=True,
        approve_for_training=True,
    )
    assert corr.feedback_type == FeedbackType.CORRECTION.value
    assert corr.training_approved is True
    assert corr.explicit_training_consent is True
    assert corr.rejected_response == "Jangan stres, kerjakan saja pelan-pelan."

    # Save learning example requires explicit consent when approving
    with pytest.raises(ValidationError):
        collector.save_learning_example(
            user_message="Hari ini aku berhasil menyelesaikan presentasi.",
            assistant_response="Keren, langkah kecil itu layak diapresiasi!",
            explicit_training_consent=False,
            approve_for_training=True,
        )

    saved = collector.save_learning_example(
        user_message="Hari ini aku berhasil menyelesaikan presentasi.",
        assistant_response="Keren, langkah kecil itu layak diapresiasi!",
        preference_category=PreferenceCategory.TONE,
        explicit_training_consent=True,
        approve_for_training=True,
    )
    assert saved.feedback_type == FeedbackType.LEARNING_EXAMPLE.value
    assert saved.training_approved is True
    assert len(collector.list_approved_examples()) == 2

    # Rejecting excludes from approved list
    rejected = collector.reject_example(saved.feedback_id)
    assert rejected.training_approved is False
    assert rejected.exported_status == ExportStatus.EXCLUDED.value
    assert len(collector.list_approved_examples()) == 1


def test_editing_negative_feedback_upgrades_to_correction(tmp_path: Path) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-upgrade")

    neg = collector.record_not_helpful(
        "Aku merasa sendirian malam ini.",
        "Cari kesibukan lain saja.",
    )
    edited = collector.edit_preferred_response(
        neg.feedback_id,
        "Malam yang sepi memang sering terasa lebih berat. Aku di sini kalau kamu mau cerita apa yang sedang ada di pikiranmu.",
    )
    assert edited.feedback_type == FeedbackType.CORRECTION.value
    approved = collector.approve_example(edited.feedback_id, explicit_training_consent=True)
    assert approved.training_approved is True
