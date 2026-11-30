"""Automated GUI tests for explicit feedback controls, dialogs, and export review."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog

from continual_learning.dataset_builder import DatasetBuilder
from continual_learning.experience_store import ExperienceStore, FeedbackType
from continual_learning.feedback_collector import FeedbackCollector
from desktop.main import FeedbackUIController
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.feedback_dialog import CorrectionDialog, ExperienceReviewDialog


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


def test_normal_chat_messages_not_auto_persisted_and_feedback_linked_to_exact_turn(
    tmp_path: Path, qapp: QApplication
) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-gui-turns")
    builder = DatasetBuilder(store=store, default_export_dir=tmp_path / "exports")

    panel = ChatPanel()
    panel.show()
    _fb_ctrl = FeedbackUIController(
        chat_panel=panel, collector=collector, builder=builder
    )

    # Simulate two ordinary conversation turns
    panel.submit_text("Pesan pertama: aku lelah setelah kuliah.")
    panel.set_loading(False)
    turn_1 = panel.add_assistant_message("Balasan pertama dari CASSANDRA.")

    panel.submit_text("Pesan kedua: tapi aku senang tugas selesai.")
    panel.set_loading(False)
    turn_2 = panel.add_assistant_message("Balasan kedua dari CASSANDRA.")
    qapp.processEvents()

    assert turn_1 is not None and turn_2 is not None
    assert turn_1 != turn_2
    # CRITICAL: Normal chat turns must NOT be auto-persisted to SQLite!
    assert store.list_feedback() == []

    # Click "Kurang membantu" specifically on turn 1
    btns_1 = panel.get_turn_feedback_buttons(turn_1)
    btns_1["not_helpful"].click()
    qapp.processEvents()

    # Click "Membantu" specifically on turn 2
    btns_2 = panel.get_turn_feedback_buttons(turn_2)
    btns_2["helpful"].click()
    qapp.processEvents()

    records = store.list_feedback()
    assert len(records) == 2

    by_asst = {r.assistant_response: r for r in records}
    rec_1 = by_asst["Balasan pertama dari CASSANDRA."]
    rec_2 = by_asst["Balasan kedua dari CASSANDRA."]

    assert rec_1.user_message == "Pesan pertama: aku lelah setelah kuliah."
    assert rec_1.feedback_type == FeedbackType.NOT_HELPFUL.value
    assert rec_1.preferred_response is None
    assert "Kurang membantu" in panel.get_turn_feedback_badge_text(turn_1)

    assert rec_2.user_message == "Pesan kedua: tapi aku senang tugas selesai."
    assert rec_2.feedback_type == FeedbackType.HELPFUL.value
    assert "Membantu" in panel.get_turn_feedback_badge_text(turn_2)

    panel.close()


def test_correction_dialog_submit_and_cancel_do_not_save_on_cancel(
    tmp_path: Path, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-gui-corr")
    builder = DatasetBuilder(store=store, default_export_dir=tmp_path / "exports")

    # Direct dialog open, validation, and cancel check
    dlg = CorrectionDialog(
        user_message="Aku bingung mulai dari mana.",
        assistant_response="Mulai saja langsung sekarang.",
        mode="correction",
    )
    dlg.show()
    qapp.processEvents()
    assert dlg.isVisible()

    # Submitting empty preferred response stays open and shows validation warning
    dlg.set_preferred_response("   ")
    dlg._submit_button.click()
    qapp.processEvents()
    assert dlg.result() != QDialog.DialogCode.Accepted
    assert dlg._error_label.isVisible()

    # Cancel button closes cleanly without saving
    dlg._cancel_button.click()
    qapp.processEvents()
    assert dlg.result() == QDialog.DialogCode.Rejected
    assert store.list_feedback() == []

    # Now wire through ChatPanel + FeedbackUIController: cancel saves nothing
    panel = ChatPanel()
    fb_ctrl = FeedbackUIController(
        chat_panel=panel, collector=collector, builder=builder
    )
    panel.submit_text("Hari ini aku agak cemas soal ujian.")
    panel.set_loading(False)
    turn_id = panel.add_assistant_message("Jangan cemas.")
    assert turn_id is not None

    monkeypatch.setattr(
        CorrectionDialog,
        "exec",
        lambda self: QDialog.DialogCode.Rejected,
    )
    panel.get_turn_feedback_buttons(turn_id)["correct"].click()
    qapp.processEvents()
    assert store.list_feedback() == []

    # Now simulate user filling preferred response + ticking consent & accepting
    def _accept_with_correction(self: CorrectionDialog) -> int:
        self.set_preferred_response(
            "Wajar merasa cemas menjelang ujian. Bagian materi mana yang paling membuatmu khawatir?"
        )
        self.set_consent_checked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(CorrectionDialog, "exec", _accept_with_correction)
    panel.get_turn_feedback_buttons(turn_id)["correct"].click()
    qapp.processEvents()

    saved = store.list_feedback()
    assert len(saved) == 1
    assert saved[0].feedback_type == FeedbackType.CORRECTION.value
    assert saved[0].user_message == "Hari ini aku agak cemas soal ujian."
    assert saved[0].assistant_response == "Jangan cemas."
    assert "Wajar merasa cemas" in (saved[0].preferred_response or "")
    assert saved[0].training_approved is True
    assert saved[0].explicit_training_consent is True
    assert "Koreksi tersimpan" in panel.get_turn_feedback_badge_text(turn_id)

    _ = fb_ctrl
    panel.close()


def test_experience_review_dialog_requires_final_confirmation_and_exports_local(
    tmp_path: Path, qapp: QApplication
) -> None:
    store = ExperienceStore(db_path=tmp_path / "cassandra.db")
    collector = FeedbackCollector(store=store, session_id="sess-review")
    builder = DatasetBuilder(store=store, default_export_dir=tmp_path / "exports")

    collector.save_learning_example(
        user_message="Aku ingin jawaban yang singkat dan hangat.",
        assistant_response="Siap, aku akan menjaga tanggapanku tetap hangat dan ringkas untukmu.",
        explicit_training_consent=True,
        approve_for_training=True,
    )
    collector.save_learning_example(
        user_message="Emailku rahasia@example.com jangan dibagikan.",
        assistant_response="Data ini tetap lokal di perangkatmu.",
        explicit_training_consent=True,
        approve_for_training=True,
    )

    review_dlg = ExperienceReviewDialog(collector=collector, builder=builder)
    review_dlg.show()
    qapp.processEvents()

    # Export button must stay disabled until explicit final confirmation is ticked
    assert review_dlg._candidate_list.count() == 2
    assert review_dlg._export_button.isEnabled() is False

    # Uncheck the flagged sensitive item (item 1)
    flagged_item = review_dlg._candidate_list.item(1)
    assert "PERINGATAN SENSITIF" in flagged_item.text()
    flagged_item.setCheckState(Qt.CheckState.Unchecked)
    qapp.processEvents()

    # Still disabled without final confirmation
    assert review_dlg._export_button.isEnabled() is False

    # Tick final confirmation -> export becomes enabled and writes 1 local JSONL record
    review_dlg._final_confirm_cb.setChecked(True)
    qapp.processEvents()
    assert review_dlg._export_button.isEnabled() is True

    review_dlg._export_button.click()
    qapp.processEvents()

    res = review_dlg.last_export_result
    assert res is not None
    assert res.record_count == 1
    assert res.excluded_count == 1
    assert res.jsonl_path.exists()
    assert res.manifest_path.exists()

    review_dlg.close()
