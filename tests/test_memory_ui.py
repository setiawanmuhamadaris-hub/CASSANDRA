"""PySide6 GUI tests for M4.2 Personal Memory Management UI and ChatPanel controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.memory_dialog import MemoryManagementDialog


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


def test_memory_dialog_view_filter_search_archive_delete_settings_and_export(
    qapp: QApplication, tmp_path: Path
) -> None:
    _ = qapp
    manager = MemoryManager(db_path=tmp_path / "cassandra.db")
    p1 = manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.name",
            memory_value="Aris",
            confidence=0.92,
            importance=0.85,
            source_request_id="req-ui-1",
        )
    )
    p2 = manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROJECT.value,
            memory_key="project.cassandra",
            memory_value="Aplikasi refleksi desktop CASSANDRA",
            confidence=0.90,
            importance=0.88,
            source_request_id="req-ui-2",
        )
    )
    assert p1.memory and p2.memory

    dlg = MemoryManagementDialog(
        memory_manager=manager,
        export_dir=tmp_path / "exports",
    )
    assert dlg._table.rowCount() == 2

    # Filter by category (project only)
    idx_proj = dlg._category_filter.findData(MemoryCategory.PROJECT.value)
    dlg._category_filter.setCurrentIndex(idx_proj)
    assert dlg._table.rowCount() == 1
    assert "CASSANDRA" in dlg._table.item(0, 2).text()

    # Select row -> inspector displays provenance source_request_id
    dlg._table.selectRow(0)
    assert "req-ui-2" in dlg._inspector_text.toPlainText()

    # Reset filter & search keyword
    dlg._category_filter.setCurrentIndex(0)
    dlg._search_input.setText("Aris")
    assert dlg._table.rowCount() == 1
    dlg._search_input.clear()
    assert dlg._table.rowCount() == 2

    # Pause & resume automatic memory toggle
    assert manager.is_auto_memory_enabled() is True
    dlg._toggle_auto_memory()
    assert manager.is_auto_memory_enabled() is False
    assert "DIJEDA" in dlg._auto_memory_status_lbl.text()
    dlg._toggle_auto_memory()
    assert manager.is_auto_memory_enabled() is True

    # Configure adaptive greeting & temporary expiry days
    dlg._adaptive_greeting_cb.setChecked(False)
    assert manager.is_adaptive_greeting_enabled() is False
    dlg._temp_expiry_spin.setValue(14)
    assert manager.get_temp_expiry_days() == 14

    # Archive selected item -> disappears from Active list, appears in Archived list
    dlg._table.selectRow(0)
    archived_id = dlg._displayed_items[0].memory_id
    dlg._archive_or_restore_selected()
    assert dlg._table.rowCount() == 1
    refreshed = manager.get_memory(archived_id)
    assert refreshed is not None and refreshed.status == MemoryStatus.ARCHIVED.value

    # Local JSON export
    exported_path = dlg._export_local()
    assert exported_path.exists()
    payload = json.loads(exported_path.read_text(encoding="utf-8"))
    assert payload["count"] == 2
    assert payload["settings"]["temp_memory_expiry_days"] == 14

    # Delete individual item
    dlg._table.selectRow(0)
    dlg._delete_selected()
    assert dlg._table.rowCount() == 0

    # Clear all remaining memories (including archived)
    dlg._clear_all_memories(skip_confirmation=True)
    assert manager.list_memories(status="all") == []
    dlg.close()


def test_chat_panel_adaptive_greeting_and_discreet_memory_notice(
    qapp: QApplication,
) -> None:
    _ = qapp
    panel = ChatPanel()
    panel.set_adaptive_greeting(
        "Hai Aris! Bagaimana perkembangan proyek desktop yang sedang kamu kerjakan?"
    )
    assert "proyek desktop" in panel.welcome_text

    assert panel.memory_notice_text == ""
    panel.show_memory_saved_notice(2, ("profile", "project"))
    assert "2 item" in panel.memory_notice_text
    assert "profile, project" in panel.memory_notice_text

    panel.show_memory_saved_notice(0)
    assert panel.memory_notice_text == ""
    panel.close()
