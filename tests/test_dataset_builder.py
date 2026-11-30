"""Automated tests for DatasetBuilder Kaggle JSONL schema & privacy rules."""

from __future__ import annotations

import json
import socket
import urllib.request
from pathlib import Path

import pytest

from continual_learning.dataset_builder import (
    DatasetBuilder,
    ExportConfirmationRequiredError,
    USER_EXPORT_ORIGIN,
    USER_EXPORT_PHASE,
    USER_EXPORT_SPLIT,
    compute_sha256_file,
    scan_sensitive_indicators,
    validate_jsonl_record,
)
from continual_learning.experience_store import (
    ExperienceStore,
    ExportStatus,
    PreferenceCategory,
)
from continual_learning.feedback_collector import FeedbackCollector


def test_valid_jsonl_export_schema_utf8_hash_and_manifest(
    tmp_path: Path,
) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-exp")

    # 1. Approved correction with Indonesian Unicode & punctuation
    collector.record_correction(
        user_message="Hari ini kepalaku penuh banget — tugas kuliah bertumpuk dan aku takut hasilnya nggak maksimal.",
        assistant_response="Selesaikan saja semua tugasnya malam ini.",
        preferred_response="Wajar banget merasa kewalahan saat tugas menumpuk. Dari beberapa tugas itu, mana yang paling ringan untuk dicicil 15 menit dulu?",
        preference_category=PreferenceCategory.WARMTH,
        explicit_training_consent=True,
        approve_for_training=True,
    )
    # 2. Approved learning example
    collector.save_learning_example(
        user_message="Tolong jawab singkat 1–2 kalimat saja ya: hari ini aku berhasil jalan pagi!",
        assistant_response="Langkah kecil yang hangat untuk memulai hari! Bagaimana perasaanmu setelah jalan pagi tadi?",
        preference_category=PreferenceCategory.RESPONSE_LENGTH,
        explicit_training_consent=True,
        approve_for_training=True,
    )
    # 3. Negative-only feedback (MUST be excluded)
    collector.record_not_helpful(
        "Aku lagi kesal dengan rekan tim.",
        "Kamu terlalu sensitif.",
    )
    # 4. Positive-only signal without training approval (MUST be excluded)
    collector.record_helpful(
        "Cuaca hari ini adem banget.",
        "Senang mendengar harimu terasa nyaman.",
    )
    # 5. Duplicate approved example in a second session (MUST be deduplicated)
    collector.save_learning_example(
        user_message="Tolong jawab singkat 1–2 kalimat saja ya: hari ini aku berhasil jalan pagi!",
        assistant_response="Langkah kecil yang hangat untuk memulai hari! Bagaimana perasaanmu setelah jalan pagi tadi?",
        explicit_training_consent=True,
        approve_for_training=True,
        session_id="sess-exp-2",
    )

    builder = DatasetBuilder(
        store=store,
        default_export_dir=tmp_path / "exports",
    )
    preview = builder.build_export_preview()
    assert preview.selected_count == 2
    assert preview.duplicate_count == 1
    assert len(preview.skipped) == 3

    result = builder.export_dataset(confirmed=True)
    assert result.record_count == 2
    assert result.jsonl_path.exists()
    assert result.manifest_path.exists()

    # Verify exact SHA-256 matches file contents on disk
    assert result.dataset_sha256 == compute_sha256_file(result.jsonl_path)

    # Verify UTF-8 & Kaggle-compatible schema for every exported JSONL line
    raw_lines = result.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == 2
    assert "kewalahan" in raw_lines[0]
    assert "1–2" in raw_lines[1]  # UTF-8 en-dash preserved without ASCII escaping

    for idx, line in enumerate(raw_lines, start=1):
        rec = json.loads(line)
        assert validate_jsonl_record(rec) == []
        assert rec["id"] == f"user_fb_{idx:03d}"
        assert rec["origin"] == USER_EXPORT_ORIGIN
        assert rec["origin"] != "synthetic_pilot"
        assert rec["split"] == USER_EXPORT_SPLIT
        assert rec["preference_phase"] == USER_EXPORT_PHASE
        roles = [m["role"] for m in rec["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert all(m["content"].strip() for m in rec["messages"])

    # Verify manifest metadata
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["kaggle_schema_compatible"] is True
    assert manifest["auto_uploaded"] is False
    assert manifest["record_count"] == 2
    assert manifest["dataset_sha256"] == result.dataset_sha256
    assert manifest["origin"] == USER_EXPORT_ORIGIN
    assert manifest["split"] == USER_EXPORT_SPLIT

    # Verify SQLite export audit trail and exported status update
    exports = store.list_exports()
    assert len(exports) == 1
    assert exports[0].dataset_hash == result.dataset_sha256
    exported_rows = store.list_feedback(exported_status=ExportStatus.EXPORTED)
    assert len(exported_rows) == 2


def test_privacy_no_export_without_confirmation_and_no_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("External network call is strictly forbidden!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-priv")
    rec = collector.save_learning_example(
        user_message="Aku ingin berlatih refleksi singkat setiap malam.",
        assistant_response="Boleh, kita bisa mulai dari satu hal yang kamu syukuri hari ini.",
        explicit_training_consent=True,
        approve_for_training=True,
    )

    export_dir = tmp_path / "exports"
    builder = DatasetBuilder(store=store, default_export_dir=export_dir)

    # Calling export without explicit confirmed=True must fail and write nothing
    with pytest.raises(ExportConfirmationRequiredError):
        builder.export_dataset(confirmed=False)
    assert not export_dir.exists()
    assert store.list_exports() == []

    # Confirmed export works strictly offline (zero network calls)
    result = builder.export_dataset(confirmed=True)
    assert result.jsonl_path.exists()

    # Delete operation removes record cleanly
    assert collector.delete_example(rec.feedback_id) is True
    assert store.list_feedback() == []


def test_sensitive_information_flags_and_user_exclusion(tmp_path: Path) -> None:
    flags = scan_sensitive_indicators(
        "Nama saya Budi, email budi.test@example.com, nomor WA 081234567890 di Jl. Merdeka RT 03.",
        "Terima kasih sudah bercerita.",
    )
    codes = {f.code for f in flags}
    assert "email_address" in codes
    assert "phone_number" in codes
    assert "address_hint" in codes
    assert "personal_name_hint" in codes

    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-flag")
    flagged_rec = collector.save_learning_example(
        user_message="Hubungi aku di contoh@example.com ya.",
        assistant_response="Aku tetap di sini di aplikasi lokalmu untuk menemani refleksi.",
        explicit_training_consent=True,
        approve_for_training=True,
    )
    clean_rec = collector.save_learning_example(
        user_message="Hari ini aku agak lelah tapi lega tugas selesai.",
        assistant_response="Melegakan sekali saat tugas berat akhirnya selesai. Apa yang ingin kamu lakukan untuk beristirahat?",
        explicit_training_consent=True,
        approve_for_training=True,
    )

    builder = DatasetBuilder(store=store, default_export_dir=tmp_path / "exports")
    preview = builder.build_export_preview()
    assert preview.selected_count == 2
    assert preview.flagged_count == 1

    # User excludes the flagged record before confirming export
    res = builder.export_dataset(
        excluded_feedback_ids={flagged_rec.feedback_id},
        confirmed=True,
    )
    assert res.record_count == 1
    assert res.excluded_count == 1
    assert res.exported_feedback_ids == (clean_rec.feedback_id,)
