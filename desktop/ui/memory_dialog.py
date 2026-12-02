"""Dark-mode Personal Memory Management dialog for CASSANDRA (M4.2).

Gives the user complete transparency and control over local automatic personal
memories:
- View active/archived memories, filter by category, search by keyword
- Inspect source request ID, extraction method, confidence, timestamps & history
- Edit, archive/restore, delete individual memories, or clear all memories
- Pause/resume automatic memory storage (explicitly visible, never hidden)
- Toggle adaptive greetings and configure temporary-memory expiration days
- Export local memory data to JSON (zero network activity)

PRIVACY: Rejected sensitive candidates are never stored or displayed in UI history.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from continual_learning.memory.memory_manager import (
    MemoryItem,
    MemoryManager,
    MemoryPolicyRejectedError,
    MemoryStoreError,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus

logger = logging.getLogger(__name__)

_MEMORY_QSS = """
QDialog {
    background-color: #0B1120;
    color: #E2E8F0;
}
QLabel {
    color: #E2E8F0;
    font-size: 12px;
}
QLabel#titleLabel {
    color: #F8FAFC;
    font-size: 15px;
    font-weight: 700;
}
QLabel#sectionTitle {
    color: #7DD3FC;
    font-size: 12px;
    font-weight: 600;
}
QLabel#mutedHint {
    color: #94A3B8;
    font-size: 11px;
}
QLabel#statusFeedback {
    color: #34D399;
    font-size: 11px;
    font-weight: 500;
}
QFrame#card {
    background-color: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 10px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget, QPlainTextEdit {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid rgba(71, 85, 105, 0.50);
    border-radius: 7px;
    padding: 4px 6px;
    font-size: 11.5px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    border: none;
    padding: 5px 6px;
    font-size: 11px;
    font-weight: 600;
}
QCheckBox {
    color: #E2E8F0;
    font-size: 11.5px;
    spacing: 6px;
}
QPushButton {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
    border: 1px solid rgba(100, 116, 139, 0.45);
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11.5px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: rgba(51, 65, 85, 0.90);
}
QPushButton#primaryButton {
    background-color: rgba(14, 165, 233, 0.28);
    color: #E0F2FE;
    border: 1px solid rgba(56, 189, 248, 0.50);
    font-weight: 600;
}
QPushButton#dangerButton {
    background-color: rgba(153, 27, 27, 0.45);
    color: #FECACA;
    border: 1px solid rgba(248, 113, 113, 0.48);
}
QPushButton#dangerButton:hover {
    background-color: rgba(185, 28, 28, 0.65);
}
"""

_CATEGORY_DISPLAY: dict[str, str] = {
    "all": "Semua Kategori",
    MemoryCategory.PROFILE.value: "Profil",
    MemoryCategory.EDUCATION.value: "Pendidikan",
    MemoryCategory.WORK.value: "Pekerjaan",
    MemoryCategory.PROJECT.value: "Proyek",
    MemoryCategory.GOAL.value: "Target / Tujuan",
    MemoryCategory.PREFERENCE.value: "Preferensi",
    MemoryCategory.ROUTINE.value: "Rutinitas",
    MemoryCategory.TEMPORARY_CONTEXT.value: "Konteks Sementara",
}


class MemoryEditDialog(QDialog):
    """Modal editor for a single persisted personal memory item."""

    def __init__(
        self,
        item: MemoryItem,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Memori Pribadi")
        self.setMinimumWidth(420)
        self.setStyleSheet(_MEMORY_QSS)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        form = QFormLayout()
        self._category_combo = QComboBox(self)
        for cat in MemoryCategory:
            self._category_combo.addItem(_CATEGORY_DISPLAY[cat.value], cat.value)
        idx = self._category_combo.findData(item.category)
        if idx >= 0:
            self._category_combo.setCurrentIndex(idx)
        form.addRow("Kategori:", self._category_combo)

        self._value_edit = QLineEdit(item.memory_value, self)
        self._value_edit.setMaxLength(240)
        form.addRow("Isi Memori:", self._value_edit)

        self._importance_spin = QDoubleSpinBox(self)
        self._importance_spin.setRange(0.1, 1.0)
        self._importance_spin.setSingleStep(0.05)
        self._importance_spin.setValue(item.importance)
        form.addRow("Kepentingan (0.1-1.0):", self._importance_spin)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Batal", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Simpan Perubahan", self)
        save_btn.setObjectName("primaryButton")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    @property
    def edited_category(self) -> str:
        return str(self._category_combo.currentData())

    @property
    def edited_value(self) -> str:
        return self._value_edit.text().strip()

    @property
    def edited_importance(self) -> float:
        return float(self._importance_spin.value())


class MemoryManagementDialog(QDialog):
    """Personal Memory management page with full user privacy controls."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        export_dir: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._manager = memory_manager
        self._export_dir = export_dir or (memory_manager.db_path.parent / "memory")
        self._displayed_items: list[MemoryItem] = []

        self.setWindowTitle("CASSANDRA — Memori Pribadi Lokal")
        self.resize(820, 620)
        self.setStyleSheet(_MEMORY_QSS)

        self._build_ui()
        self._sync_controls_from_store()
        self.refresh_memories()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Memori Pribadi Lokal", self)
        title.setObjectName("titleLabel")
        subtitle = QLabel(
            "Semua memori pribadi disimpan lokal di perangkat ini saja — tidak pernah "
            "dikirim ke pencarian web atau cloud. Kamu selalu memegang kendali penuh.",
            self,
        )
        subtitle.setObjectName("mutedHint")
        subtitle.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        root.addLayout(header)

        # Control card: visible automatic-memory pause/resume, greeting toggle, temp expiry
        controls_card = QFrame(self)
        controls_card.setObjectName("card")
        controls_layout = QVBoxLayout(controls_card)
        controls_layout.setContentsMargins(12, 10, 12, 10)
        controls_layout.setSpacing(8)

        row1 = QHBoxLayout()
        self._auto_memory_status_lbl = QLabel("", controls_card)
        self._auto_memory_status_lbl.setObjectName("sectionTitle")
        row1.addWidget(self._auto_memory_status_lbl, 1)

        self._pause_resume_btn = QPushButton("Jeda Memori Otomatis", controls_card)
        self._pause_resume_btn.setObjectName("primaryButton")
        self._pause_resume_btn.clicked.connect(self._toggle_auto_memory)
        row1.addWidget(self._pause_resume_btn)
        controls_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self._adaptive_greeting_cb = QCheckBox(
            "Aktifkan sapaan adaptif di awal sesi baru", controls_card
        )
        self._adaptive_greeting_cb.toggled.connect(self._on_greeting_toggled)
        row2.addWidget(self._adaptive_greeting_cb)

        row2.addStretch(1)
        row2.addWidget(QLabel("Kedaluwarsa konteks sementara (hari):", controls_card))
        self._temp_expiry_spin = QSpinBox(controls_card)
        self._temp_expiry_spin.setRange(1, 365)
        self._temp_expiry_spin.valueChanged.connect(self._on_temp_expiry_changed)
        row2.addWidget(self._temp_expiry_spin)
        controls_layout.addLayout(row2)

        root.addWidget(controls_card)

        # Filter & search row
        filter_row = QHBoxLayout()
        self._search_input = QLineEdit(self)
        self._search_input.setPlaceholderText("Cari memori berdasarkan kata kunci...")
        self._search_input.textChanged.connect(lambda _t: self.refresh_memories())
        filter_row.addWidget(self._search_input, 2)

        self._category_filter = QComboBox(self)
        for key, label in _CATEGORY_DISPLAY.items():
            self._category_filter.addItem(label, key)
        self._category_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        filter_row.addWidget(self._category_filter, 1)

        self._status_filter = QComboBox(self)
        self._status_filter.addItem("Aktif", MemoryStatus.ACTIVE.value)
        self._status_filter.addItem("Diarsipkan", MemoryStatus.ARCHIVED.value)
        self._status_filter.addItem("Kedaluwarsa", MemoryStatus.EXPIRED.value)
        self._status_filter.addItem("Semua (Non-Terhapus)", "all")
        self._status_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        filter_row.addWidget(self._status_filter, 1)

        refresh_btn = QPushButton("Muat Ulang", self)
        refresh_btn.clicked.connect(self.refresh_memories)
        filter_row.addWidget(refresh_btn)
        root.addLayout(filter_row)

        # Memories table
        self._table = QTableWidget(0, 6, self)
        self._table.setHorizontalHeaderLabels(
            ["Kategori", "Kunci", "Isi Memori", "Status", "Keyakinan", "Diperbarui"]
        )
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self._table, 1)

        # Inspector pane (source, timestamps, expiration, audit history)
        inspector_card = QFrame(self)
        inspector_card.setObjectName("card")
        insp_layout = QVBoxLayout(inspector_card)
        insp_layout.setContentsMargins(10, 8, 10, 8)
        insp_layout.setSpacing(4)
        insp_title = QLabel("Inspeksi Sumber & Riwayat Memori Terpilih", inspector_card)
        insp_title.setObjectName("sectionTitle")
        insp_layout.addWidget(insp_title)

        self._inspector_text = QPlainTextEdit(inspector_card)
        self._inspector_text.setReadOnly(True)
        self._inspector_text.setMaximumHeight(96)
        self._inspector_text.setPlaceholderText(
            "Pilih salah satu memori di tabel untuk melihat sumber request, "
            "waktu pembaruan terakhir, masa berlaku, dan riwayat perubahannya."
        )
        insp_layout.addWidget(self._inspector_text)
        root.addWidget(inspector_card)

        # Action bar
        action_row = QHBoxLayout()
        self._edit_btn = QPushButton("Edit", self)
        self._edit_btn.clicked.connect(self._edit_selected)
        action_row.addWidget(self._edit_btn)

        self._archive_btn = QPushButton("Arsipkan", self)
        self._archive_btn.clicked.connect(self._archive_or_restore_selected)
        action_row.addWidget(self._archive_btn)

        self._delete_btn = QPushButton("Hapus", self)
        self._delete_btn.setObjectName("dangerButton")
        self._delete_btn.clicked.connect(self._delete_selected)
        action_row.addWidget(self._delete_btn)

        action_row.addStretch(1)

        self._export_btn = QPushButton("Ekspor Lokal (JSON)", self)
        self._export_btn.clicked.connect(self._export_local)
        action_row.addWidget(self._export_btn)

        self._clear_all_btn = QPushButton("Hapus Semua Memori", self)
        self._clear_all_btn.setObjectName("dangerButton")
        self._clear_all_btn.clicked.connect(self._clear_all_memories)
        action_row.addWidget(self._clear_all_btn)

        close_btn = QPushButton("Tutup", self)
        close_btn.clicked.connect(self.accept)
        action_row.addWidget(close_btn)
        root.addLayout(action_row)

        self._status_feedback = QLabel("", self)
        self._status_feedback.setObjectName("statusFeedback")
        root.addWidget(self._status_feedback)

    def _sync_controls_from_store(self) -> None:
        auto_on = self._manager.is_auto_memory_enabled()
        if auto_on:
            self._auto_memory_status_lbl.setText(
                "Penyimpanan Memori Otomatis: AKTIF (dengan gerbang privasi ketat)"
            )
            self._pause_resume_btn.setText("Jeda Memori Otomatis")
        else:
            self._auto_memory_status_lbl.setText(
                "Penyimpanan Memori Otomatis: DIJEDA (tidak menyimpan memori baru)"
            )
            self._pause_resume_btn.setText("Lanjutkan Memori Otomatis")

        self._adaptive_greeting_cb.blockSignals(True)
        self._adaptive_greeting_cb.setChecked(
            self._manager.is_adaptive_greeting_enabled()
        )
        self._adaptive_greeting_cb.blockSignals(False)

        self._temp_expiry_spin.blockSignals(True)
        self._temp_expiry_spin.setValue(self._manager.get_temp_expiry_days())
        self._temp_expiry_spin.blockSignals(False)

    def _toggle_auto_memory(self) -> None:
        if self._manager.is_auto_memory_enabled():
            self._manager.pause_auto_memory()
            self._set_feedback("Penyimpanan memori otomatis dijeda.")
        else:
            self._manager.resume_auto_memory()
            self._set_feedback("Penyimpanan memori otomatis dilanjutkan.")
        self._sync_controls_from_store()

    def _on_greeting_toggled(self, checked: bool) -> None:
        self._manager.set_adaptive_greeting_enabled(checked)
        state = "diaktifkan" if checked else "dinonaktifkan"
        self._set_feedback(f"Sapaan adaptif {state}.")

    def _on_temp_expiry_changed(self, days: int) -> None:
        saved = self._manager.set_temp_expiry_days(days)
        self._set_feedback(f"Masa berlaku konteks sementara diatur ke {saved} hari.")

    def _set_feedback(self, msg: str) -> None:
        self._status_feedback.setText(msg)

    def refresh_memories(self) -> None:
        cat = str(self._category_filter.currentData() or "all")
        status = str(self._status_filter.currentData() or MemoryStatus.ACTIVE.value)
        query = self._search_input.text().strip() or None

        self._displayed_items = self._manager.list_memories(
            category=cat,
            status=status,
            search_query=query,
            limit=300,
        )
        self._table.setRowCount(len(self._displayed_items))
        for row_idx, item in enumerate(self._displayed_items):
            cat_lbl = _CATEGORY_DISPLAY.get(item.category, item.category)
            self._table.setItem(row_idx, 0, QTableWidgetItem(cat_lbl))
            self._table.setItem(row_idx, 1, QTableWidgetItem(item.memory_key))
            self._table.setItem(row_idx, 2, QTableWidgetItem(item.memory_value))
            self._table.setItem(row_idx, 3, QTableWidgetItem(item.status))
            self._table.setItem(row_idx, 4, QTableWidgetItem(f"{item.confidence:.2f}"))
            self._table.setItem(row_idx, 5, QTableWidgetItem(item.updated_at[:19]))

        self._inspector_text.clear()
        self._update_action_buttons()

    def _selected_item(self) -> Optional[MemoryItem]:
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_items):
            return self._displayed_items[idx]
        return None

    def _update_action_buttons(self) -> None:
        item = self._selected_item()
        has_sel = item is not None
        self._edit_btn.setEnabled(has_sel)
        self._archive_btn.setEnabled(has_sel)
        self._delete_btn.setEnabled(has_sel)
        if item is not None and item.status == MemoryStatus.ARCHIVED.value:
            self._archive_btn.setText("Aktifkan Kembali")
        else:
            self._archive_btn.setText("Arsipkan")

    def _on_selection_changed(self) -> None:
        self._update_action_buttons()
        item = self._selected_item()
        if item is None:
            self._inspector_text.clear()
            return

        history = self._manager.get_memory_history(item.memory_id, limit=5)
        lines = [
            f"ID: {item.memory_id} | Metode: {item.extraction_method} | Privasi: {item.privacy_class}",
            f"Sumber Request: {item.source_request_id or '-'} | Kepentingan: {item.importance:.2f} | Keyakinan: {item.confidence:.2f}",
            f"Dibuat: {item.created_at[:19]} | Diperbarui: {item.updated_at[:19]} | Diakses: {(item.last_accessed_at or '-')[:19]} | Kedaluwarsa: {(item.expires_at or 'Tidak ada')[:19]}",
        ]
        if history:
            lines.append("Riwayat terbaru:")
            for h in history[:3]:
                lines.append(f"  - [{h.timestamp[:19]}] {h.action}: {h.reason}")
        self._inspector_text.setPlainText("\n".join(lines))

    def _edit_selected(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        dlg = MemoryEditDialog(item, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self._manager.update_memory(
                item.memory_id,
                memory_value=dlg.edited_value,
                category=dlg.edited_category,
                importance=dlg.edited_importance,
            )
            self.refresh_memories()
            self._set_feedback("Memori berhasil diperbarui.")
        except (MemoryPolicyRejectedError, MemoryStoreError) as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _archive_or_restore_selected(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        if item.status == MemoryStatus.ARCHIVED.value:
            self._manager.restore_memory(item.memory_id)
            self._set_feedback("Memori diaktifkan kembali.")
        else:
            self._manager.archive_memory(item.memory_id)
            self._set_feedback("Memori diarsipkan (tidak lagi diambil ke prompt).")
        self.refresh_memories()

    def _delete_selected(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        self._manager.delete_memory(item.memory_id)
        self.refresh_memories()
        self._set_feedback("Memori dihapus permanen dan tidak akan diambil kembali.")

    def _clear_all_memories(self, *, skip_confirmation: bool = False) -> None:
        if not skip_confirmation:
            reply = QMessageBox.question(
                self,
                "Konfirmasi Hapus Semua Memori",
                "Hapus permanen seluruh memori pribadi yang tersimpan secara lokal? "
                "Tindakan ini tidak dapat dibatalkan.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        count = self._manager.clear_all_memories()
        self.refresh_memories()
        self._set_feedback(f"Seluruh memori ({count} item) telah dihapus secara permanen.")

    def _export_local(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = self._export_dir / f"cassandra_memories_{stamp}.json"
        written = self._manager.export_memories_local(out_path)
        self._set_feedback(f"Diekspor lokal ke: {written}")
        return written
