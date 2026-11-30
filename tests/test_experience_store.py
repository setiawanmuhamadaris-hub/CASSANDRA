"""Automated tests for local SQLite ExperienceStore (Milestone 3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from continual_learning.experience_store import (
    DuplicateFeedbackError,
    ExperienceStore,
    ExportStatus,
    FeedbackType,
    PreferenceCategory,
    ValidationError,
)


def test_db_initialization_and_schema_migration(tmp_path: Path) -> None:
    db_file = tmp_path / "cassandra.db"
    store = ExperienceStore(db_path=db_file)

    assert db_file.exists()
    assert store.get_schema_version() == 1
    assert store.list_feedback() == []
    assert store.list_preferences() == []
    assert store.list_exports() == []


def test_insert_retrieve_update_delete_and_reopen_persistence(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "cassandra.db"
    store = ExperienceStore(db_path=db_file)

    rec = store.insert_feedback(
        session_id="sess-001",
        user_message="Hari ini aku cukup lelah dengan jadwal kuliah.",
        assistant_response="Sebaiknya kamu tidur cepat dan membuat jadwal belajar.",
        feedback_type=FeedbackType.CORRECTION,
        preferred_response="Kedengarannya hari ini padat sekali. Bagian mana yang paling terasa menguras energimu?",
        rejected_response="Sebaiknya kamu tidur cepat dan membuat jadwal belajar.",
        preference_category=PreferenceCategory.REFLECTION_STYLE,
        explicit_training_consent=True,
        training_approved=True,
    )

    fetched = store.get_feedback(rec.feedback_id)
    assert fetched is not None
    assert fetched.user_message == rec.user_message
    assert fetched.preferred_response == rec.preferred_response
    assert fetched.training_approved is True
    assert fetched.explicit_training_consent is True
    assert fetched.exported_status == ExportStatus.NOT_EXPORTED.value

    # Update corrected response
    updated = store.update_feedback(
        rec.feedback_id,
        preferred_response="Hari ini terasa berat ya. Mau cerita sedikit bagian mana yang paling bikin capek?",
        preference_category=PreferenceCategory.WARMTH,
    )
    assert "Mau cerita sedikit" in (updated.preferred_response or "")
    assert updated.preference_category == PreferenceCategory.WARMTH.value

    # Reopen DB with a brand-new ExperienceStore instance to verify durability
    reopened = ExperienceStore(db_path=db_file)
    persisted = reopened.get_feedback(rec.feedback_id)
    assert persisted is not None
    assert persisted.preferred_response == updated.preferred_response
    assert persisted.preference_category == PreferenceCategory.WARMTH.value

    # Delete one record
    assert reopened.delete_feedback(rec.feedback_id) is True
    assert reopened.get_feedback(rec.feedback_id) is None
    assert reopened.delete_feedback(rec.feedback_id) is False


def test_duplicate_submission_and_invalid_data_rejected(tmp_path: Path) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")

    store.insert_feedback(
        session_id="sess-dup",
        user_message="Aku gugup sebelum presentasi.",
        assistant_response="Wajar merasa gugup sebelum presentasi.",
        feedback_type=FeedbackType.HELPFUL,
        preferred_response="Wajar merasa gugup sebelum presentasi.",
    )

    with pytest.raises(DuplicateFeedbackError):
        store.insert_feedback(
            session_id="sess-dup",
            user_message="Aku gugup sebelum presentasi.",
            assistant_response="Wajar merasa gugup sebelum presentasi.",
            feedback_type=FeedbackType.HELPFUL,
            preferred_response="Wajar merasa gugup sebelum presentasi.",
        )

    # Empty fields rejected
    with pytest.raises(ValidationError):
        store.insert_feedback(
            session_id="sess-x",
            user_message="   ",
            assistant_response="Halo",
            feedback_type=FeedbackType.HELPFUL,
        )

    # Approval without explicit consent rejected
    with pytest.raises(ValidationError):
        store.insert_feedback(
            session_id="sess-x",
            user_message="Halo",
            assistant_response="Halo juga",
            feedback_type=FeedbackType.LEARNING_EXAMPLE,
            preferred_response="Halo juga",
            explicit_training_consent=False,
            training_approved=True,
        )

    # Negative-only feedback cannot be approved for training
    with pytest.raises(ValidationError):
        store.insert_feedback(
            session_id="sess-x",
            user_message="Aku capek hari ini",
            assistant_response="Coba istirahat",
            feedback_type=FeedbackType.NOT_HELPFUL,
            preferred_response=None,
            explicit_training_consent=True,
            training_approved=True,
        )


def test_delete_all_feedback_and_preferences_and_exports(tmp_path: Path) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")

    for i in range(3):
        store.insert_feedback(
            session_id=f"sess-{i}",
            user_message=f"Catatan harian sintetis nomor {i}",
            assistant_response=f"Tanggapan nomor {i}",
            feedback_type=FeedbackType.HELPFUL,
            preferred_response=f"Tanggapan nomor {i}",
        )
    assert len(store.list_feedback()) == 3

    deleted_count = store.delete_all_feedback()
    assert deleted_count == 3
    assert store.list_feedback() == []

    # User preferences CRUD
    p1 = store.upsert_preference(PreferenceCategory.RESPONSE_LENGTH, "ringkas 2-3 kalimat")
    p2 = store.upsert_preference(PreferenceCategory.RESPONSE_LENGTH, "singkat 1-2 kalimat")
    assert p1.preference_id == p2.preference_id
    assert p2.preference_value == "singkat 1-2 kalimat"
    assert len(store.list_preferences(active_only=True)) == 1
    assert store.delete_preference(p2.preference_id) is True

    # Export audit history CRUD
    exp = store.record_export(
        record_count=2,
        dataset_hash="a" * 64,
        output_path=tmp_path / "out.jsonl",
        approval_status="approved",
    )
    assert len(store.list_exports()) == 1
    assert store.list_exports()[0].export_id == exp.export_id
