"""Dark-mode Six-Category Personal & Longitudinal Memory Management UI for CASSANDRA (M5.2).

Gives the user complete transparency and control over local personal memories
across 6 organized categories:
1. Profil Saya (My Profile & structured memory items with provenance & audit history)
2. Orang yang Kusebut (People & evolving relationships, disambiguators, merge duplicates)
3. Cerita Penting (Episodic memory summaries, resolve, edit, archive, delete)
4. Topik Berjalan (Ongoing & historical threads, resolve, archive, delete)
5. Preferensi Pribadi (Pronoun/register style, preferred addressing name, communication preferences)
6. Informasi Sensitif (DPAPI-encrypted records, masked by default, on-demand reveal, separate deletion)

PRIVACY:
- Rejected sensitive candidates (passwords, PINs, API keys, clinical diagnoses)
  are NEVER stored or displayed.
- Sensitive records stay encrypted at rest (Windows DPAPI) and are NEVER exported
  in plaintext JSON.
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
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from continual_learning.memory.longitudinal_memory import (
    EpisodeRecord,
    PersonRecord,
    RELATIONSHIP_DISPLAY_ID,
    SensitiveRecordMeta,
    ThreadRecord,
)
from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryItem,
    MemoryManager,
    MemoryPolicyRejectedError,
    MemoryStoreError,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.memory.sensitive_crypto import SensitiveCryptoUnavailableError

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
QLabel#privacyBadge {
    color: #FDE68A;
    font-size: 11px;
    font-weight: 500;
}
QFrame#card {
    background-color: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 10px;
}
QTabWidget::pane {
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 10px;
    background-color: rgba(15, 23, 42, 0.65);
    top: -1px;
}
QTabBar::tab {
    background-color: #0F172A;
    color: #94A3B8;
    border: 1px solid rgba(71, 85, 105, 0.35);
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 6px 11px;
    margin-right: 3px;
    font-size: 11.5px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: rgba(14, 165, 233, 0.22);
    color: #F8FAFC;
    border-color: rgba(56, 189, 248, 0.55);
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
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

_PRONOUN_STYLE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto_mirror", "Adaptif Otomatis (mengikuti gaya pengguna)"),
    ("aku-kamu", "Hangat Santai (aku / kamu)"),
    ("gue-lo", "Santai Akrab (gue / lo)"),
    ("saya-Anda", "Sopan Formal (saya / Anda)"),
    ("name_based", "Berbasis Nama Panggilan"),
    ("neutral", "Netral"),
)

_SENSITIVE_TYPE_DISPLAY: dict[str, str] = {
    "home_address": "Alamat Rumah",
    "precise_location": "Lokasi Spesifik",
    "phone_number": "Nomor Telepon",
    "personal_note": "Catatan Sensitif",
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


class PersonEditDialog(QDialog):
    """Modal editor for updating a person's name, aliases, relationship, or disambiguator."""

    def __init__(self, person: PersonRecord, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit Orang — {person.canonical_name}")
        self.setMinimumWidth(440)
        self.setStyleSheet(_MEMORY_QSS)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        form = QFormLayout()
        self._name_edit = QLineEdit(person.canonical_name, self)
        form.addRow("Nama Utama:", self._name_edit)

        self._aliases_edit = QLineEdit(", ".join(person.aliases), self)
        self._aliases_edit.setPlaceholderText("Pisahkan dengan koma, misal: Din, Nana")
        form.addRow("Panggilan / Alias:", self._aliases_edit)

        self._rel_combo = QComboBox(self)
        for rel_key, rel_label in RELATIONSHIP_DISPLAY_ID.items():
            self._rel_combo.addItem(rel_label, rel_key)
        idx = self._rel_combo.findData(person.relationship_to_user)
        if idx >= 0:
            self._rel_combo.setCurrentIndex(idx)
        form.addRow("Hubungan:", self._rel_combo)

        self._status_edit = QLineEdit(person.relationship_status, self)
        self._status_edit.setPlaceholderText("active / ended / estranged")
        form.addRow("Status Hubungan:", self._status_edit)

        self._disamb_edit = QLineEdit(person.disambiguator or "", self)
        self._disamb_edit.setPlaceholderText("Misal: teman kampus, rekan kerja")
        form.addRow("Pembeda (opsional):", self._disamb_edit)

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
    def edited_name(self) -> str:
        return self._name_edit.text().strip()

    @property
    def edited_aliases(self) -> list[str]:
        return [x.strip() for x in self._aliases_edit.text().split(",") if x.strip()]

    @property
    def edited_relationship(self) -> str:
        return str(self._rel_combo.currentData())

    @property
    def edited_relationship_status(self) -> str:
        return self._status_edit.text().strip() or "active"

    @property
    def edited_disambiguator(self) -> str:
        return self._disamb_edit.text().strip()


class MemoryManagementDialog(QDialog):
    """Six-category Personal & Longitudinal Memory management page with full user control."""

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
        self._displayed_people: list[PersonRecord] = []
        self._displayed_episodes: list[EpisodeRecord] = []
        self._displayed_threads: list[ThreadRecord] = []
        self._displayed_prefs: list[MemoryItem] = []
        self._displayed_sensitive: list[SensitiveRecordMeta] = []
        self._revealed_sensitive_ids: dict[str, str] = {}

        self.setWindowTitle("CASSANDRA — Memori Pribadi Lokal")
        self.resize(900, 680)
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
        title = QLabel("Memori Pribadi & Longitudinal Lokal", self)
        title.setObjectName("titleLabel")
        subtitle = QLabel(
            "Semua memori pribadi disimpan lokal di perangkat ini saja — tidak pernah "
            "dikirim ke pencarian web atau cloud. Kamu memegang kendali penuh atas setiap kategori.",
            self,
        )
        subtitle.setObjectName("mutedHint")
        subtitle.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        root.addLayout(header)

        # Global control card: visible automatic-memory pause/resume, greeting toggle, temp expiry
        controls_card = QFrame(self)
        controls_card.setObjectName("card")
        controls_layout = QVBoxLayout(controls_card)
        controls_layout.setContentsMargins(12, 9, 12, 9)
        controls_layout.setSpacing(6)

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

        # Six organized memory category tabs
        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_profile_tab(), "1. Profil Saya")
        self._tabs.addTab(self._build_people_tab(), "2. Orang yang Kusebut")
        self._tabs.addTab(self._build_episodes_tab(), "3. Cerita Penting")
        self._tabs.addTab(self._build_threads_tab(), "4. Topik Berjalan")
        self._tabs.addTab(self._build_preferences_tab(), "5. Preferensi Pribadi")
        self._tabs.addTab(self._build_sensitive_tab(), "6. Informasi Sensitif")
        root.addWidget(self._tabs, 1)

        # Global bottom action bar
        bottom_row = QHBoxLayout()
        self._export_btn = QPushButton("Ekspor Lokal (JSON)", self)
        self._export_btn.clicked.connect(self._export_local)
        bottom_row.addWidget(self._export_btn)

        self._clear_all_btn = QPushButton("Hapus Semua Memori", self)
        self._clear_all_btn.setObjectName("dangerButton")
        self._clear_all_btn.clicked.connect(self._clear_all_memories)
        bottom_row.addWidget(self._clear_all_btn)

        bottom_row.addStretch(1)

        refresh_all_btn = QPushButton("Muat Ulang Semua", self)
        refresh_all_btn.clicked.connect(self.refresh_memories)
        bottom_row.addWidget(refresh_all_btn)

        close_btn = QPushButton("Tutup", self)
        close_btn.clicked.connect(self.accept)
        bottom_row.addWidget(close_btn)
        root.addLayout(bottom_row)

        self._status_feedback = QLabel("", self)
        self._status_feedback.setObjectName("statusFeedback")
        root.addWidget(self._status_feedback)

    # ------------------------------------------------------------------
    # Tab 1: My Profile & Structured Memory Items (preserves M4.2 API)
    # ------------------------------------------------------------------

    def _build_profile_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self._identity_summary_lbl = QLabel("", page)
        self._identity_summary_lbl.setObjectName("mutedHint")
        layout.addWidget(self._identity_summary_lbl)

        filter_row = QHBoxLayout()
        self._search_input = QLineEdit(page)
        self._search_input.setPlaceholderText("Cari memori berdasarkan kata kunci...")
        self._search_input.textChanged.connect(lambda _t: self.refresh_memories())
        filter_row.addWidget(self._search_input, 2)

        self._category_filter = QComboBox(page)
        for key, label in _CATEGORY_DISPLAY.items():
            self._category_filter.addItem(label, key)
        self._category_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        filter_row.addWidget(self._category_filter, 1)

        self._status_filter = QComboBox(page)
        self._status_filter.addItem("Aktif", MemoryStatus.ACTIVE.value)
        self._status_filter.addItem("Diarsipkan", MemoryStatus.ARCHIVED.value)
        self._status_filter.addItem("Kedaluwarsa", MemoryStatus.EXPIRED.value)
        self._status_filter.addItem("Semua (Non-Terhapus)", "all")
        self._status_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        filter_row.addWidget(self._status_filter, 1)
        layout.addLayout(filter_row)

        self._table = QTableWidget(0, 6, page)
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
        layout.addWidget(self._table, 1)

        inspector_card = QFrame(page)
        inspector_card.setObjectName("card")
        insp_layout = QVBoxLayout(inspector_card)
        insp_layout.setContentsMargins(8, 6, 8, 6)
        insp_layout.setSpacing(4)
        insp_title = QLabel("Inspeksi Sumber & Riwayat Memori Terpilih", inspector_card)
        insp_title.setObjectName("sectionTitle")
        insp_layout.addWidget(insp_title)

        self._inspector_text = QPlainTextEdit(inspector_card)
        self._inspector_text.setReadOnly(True)
        self._inspector_text.setMaximumHeight(84)
        self._inspector_text.setPlaceholderText(
            "Pilih salah satu memori di tabel untuk melihat sumber request, "
            "waktu pembaruan terakhir, masa berlaku, dan riwayat perubahannya."
        )
        insp_layout.addWidget(self._inspector_text)
        layout.addWidget(inspector_card)

        action_row = QHBoxLayout()
        self._edit_btn = QPushButton("Edit", page)
        self._edit_btn.clicked.connect(self._edit_selected)
        action_row.addWidget(self._edit_btn)

        self._archive_btn = QPushButton("Arsipkan", page)
        self._archive_btn.clicked.connect(self._archive_or_restore_selected)
        action_row.addWidget(self._archive_btn)

        self._delete_btn = QPushButton("Hapus", page)
        self._delete_btn.setObjectName("dangerButton")
        self._delete_btn.clicked.connect(self._delete_selected)
        action_row.addWidget(self._delete_btn)
        action_row.addStretch(1)
        layout.addLayout(action_row)
        return page

    # ------------------------------------------------------------------
    # Tab 2: People I Mention
    # ------------------------------------------------------------------

    def _build_people_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Daftar orang penting yang pernah kamu sebut, hubungan, nama panggilan, dan riwayat perubahan hubungan.",
            page,
        )
        hint.setObjectName("mutedHint")
        layout.addWidget(hint)

        self._people_table = QTableWidget(0, 6, page)
        self._people_table.setHorizontalHeaderLabels(
            ["Nama", "Panggilan / Alias", "Hubungan", "Status", "Pembeda", "Terakhir Disebut"]
        )
        self._people_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._people_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._people_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._people_table.verticalHeader().setVisible(False)
        hdr = self._people_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._people_table.itemSelectionChanged.connect(self._on_person_selected)
        layout.addWidget(self._people_table, 1)

        self._people_inspector = QPlainTextEdit(page)
        self._people_inspector.setReadOnly(True)
        self._people_inspector.setMaximumHeight(82)
        self._people_inspector.setPlaceholderText(
            "Pilih orang di tabel untuk melihat riwayat perubahan hubungan dan catatan konteksnya."
        )
        layout.addWidget(self._people_inspector)

        btn_row = QHBoxLayout()
        self._edit_person_btn = QPushButton("Edit Hubungan / Info", page)
        self._edit_person_btn.clicked.connect(self._edit_selected_person)
        btn_row.addWidget(self._edit_person_btn)

        self._merge_person_btn = QPushButton("Gabungkan Duplikat", page)
        self._merge_person_btn.clicked.connect(self._merge_selected_person)
        btn_row.addWidget(self._merge_person_btn)

        self._archive_person_btn = QPushButton("Arsipkan", page)
        self._archive_person_btn.clicked.connect(self._archive_selected_person)
        btn_row.addWidget(self._archive_person_btn)

        self._delete_person_btn = QPushButton("Hapus", page)
        self._delete_person_btn.setObjectName("dangerButton")
        self._delete_person_btn.clicked.connect(self._delete_selected_person)
        btn_row.addWidget(self._delete_person_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 3: Important Stories (Episodic Memory)
    # ------------------------------------------------------------------

    def _build_episodes_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Ringkasan cerita penting yang kamu bagikan. Perasaan yang tercatat hanya terkait kejadian tersebut, bukan label kepribadian.",
            page,
        )
        hint.setObjectName("mutedHint")
        layout.addWidget(hint)

        ep_filter_row = QHBoxLayout()
        self._episodes_search = QLineEdit(page)
        self._episodes_search.setPlaceholderText("Cari topik, ringkasan cerita, atau orang terkait...")
        self._episodes_search.textChanged.connect(lambda _t: self.refresh_memories())
        ep_filter_row.addWidget(self._episodes_search, 1)

        self._episodes_status_filter = QComboBox(page)
        self._episodes_status_filter.addItem("Semua Status", "non_deleted")
        self._episodes_status_filter.addItem("Aktif / Belum Selesai", "active")
        self._episodes_status_filter.addItem("Selesai", "resolved")
        self._episodes_status_filter.addItem("Diarsipkan", "archived")
        self._episodes_status_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        ep_filter_row.addWidget(self._episodes_status_filter)
        layout.addLayout(ep_filter_row)

        self._episodes_table = QTableWidget(0, 7, page)
        self._episodes_table.setHorizontalHeaderLabels(
            ["Tanggal", "Topik", "Ringkasan Cerita", "Orang Terkait", "Thread Terkait", "Status", "Persistensi"]
        )
        self._episodes_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._episodes_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._episodes_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._episodes_table.verticalHeader().setVisible(False)
        hdr = self._episodes_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self._episodes_table.itemSelectionChanged.connect(self._on_episode_selected)
        layout.addWidget(self._episodes_table, 2)

        self._episodes_inspector = QPlainTextEdit(page)
        self._episodes_inspector.setReadOnly(True)
        self._episodes_inspector.setMaximumHeight(74)
        self._episodes_inspector.setPlaceholderText(
            "Pilih cerita untuk melihat detail perasaan saat kejadian, asal penyimpanan, dan konteks yang belum selesai."
        )
        layout.addWidget(self._episodes_inspector)

        audit_lbl = QLabel("Verifikasi Persistensi Terakhir (Committed / Rejected / Failed):", page)
        audit_lbl.setObjectName("mutedHint")
        layout.addWidget(audit_lbl)

        self._write_events_table = QTableWidget(0, 5, page)
        self._write_events_table.setHorizontalHeaderLabels(
            ["Waktu", "Intent", "Topik", "Status Write", "Keterangan"]
        )
        self._write_events_table.setMaximumHeight(110)
        self._write_events_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._write_events_table.verticalHeader().setVisible(False)
        whdr = self._write_events_table.horizontalHeader()
        whdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._write_events_table)

        btn_row = QHBoxLayout()
        self._edit_ep_btn = QPushButton("Edit Ringkasan", page)
        self._edit_ep_btn.clicked.connect(self._edit_selected_episode)
        btn_row.addWidget(self._edit_ep_btn)

        self._resolve_ep_btn = QPushButton("Tandai Selesai", page)
        self._resolve_ep_btn.setObjectName("primaryButton")
        self._resolve_ep_btn.clicked.connect(self._resolve_selected_episode)
        btn_row.addWidget(self._resolve_ep_btn)

        self._archive_ep_btn = QPushButton("Arsipkan", page)
        self._archive_ep_btn.clicked.connect(self._archive_selected_episode)
        btn_row.addWidget(self._archive_ep_btn)

        self._delete_ep_btn = QPushButton("Hapus", page)
        self._delete_ep_btn.setObjectName("dangerButton")
        self._delete_ep_btn.clicked.connect(self._delete_selected_episode)
        btn_row.addWidget(self._delete_ep_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 4: Ongoing Topics (Threads)
    # ------------------------------------------------------------------

    def _build_threads_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Topik percakapan lintas sesi. Topik sensitif (konflik hubungan, mantan pasangan, kesehatan) otomatis disembunyikan dari sapaan pembuka.",
            page,
        )
        hint.setObjectName("mutedHint")
        layout.addWidget(hint)

        self._threads_table = QTableWidget(0, 6, page)
        self._threads_table.setHorizontalHeaderLabels(
            ["Judul Topik", "Kategori", "Konteks Terakhir", "Status", "Aman Sapaan", "Terakhir Dibahas"]
        )
        self._threads_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._threads_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._threads_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._threads_table.verticalHeader().setVisible(False)
        hdr = self._threads_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._threads_table.itemSelectionChanged.connect(self._on_thread_selected)
        layout.addWidget(self._threads_table, 1)

        self._threads_inspector = QPlainTextEdit(page)
        self._threads_inspector.setReadOnly(True)
        self._threads_inspector.setMaximumHeight(78)
        self._threads_inspector.setPlaceholderText(
            "Pilih topik untuk melihat detail yang sudah kamu jelaskan agar CASSANDRA tidak bertanya berulang."
        )
        layout.addWidget(self._threads_inspector)

        btn_row = QHBoxLayout()
        self._resolve_th_btn = QPushButton("Tandai Selesai", page)
        self._resolve_th_btn.setObjectName("primaryButton")
        self._resolve_th_btn.clicked.connect(self._resolve_selected_thread)
        btn_row.addWidget(self._resolve_th_btn)

        self._archive_th_btn = QPushButton("Arsipkan", page)
        self._archive_th_btn.clicked.connect(self._archive_selected_thread)
        btn_row.addWidget(self._archive_th_btn)

        self._delete_th_btn = QPushButton("Hapus", page)
        self._delete_th_btn.setObjectName("dangerButton")
        self._delete_th_btn.clicked.connect(self._delete_selected_thread)
        btn_row.addWidget(self._delete_th_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 5: Personal Preferences (Addressing & Style)
    # ------------------------------------------------------------------

    def _build_preferences_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        quick_card = QFrame(page)
        quick_card.setObjectName("card")
        q_form = QFormLayout(quick_card)
        q_form.setContentsMargins(10, 8, 10, 8)
        q_form.setSpacing(6)

        self._pref_name_input = QLineEdit(quick_card)
        self._pref_name_input.setPlaceholderText("Contoh: Aris, Bang Aris")
        q_form.addRow("Nama Panggilan Utama:", self._pref_name_input)

        self._pronoun_combo = QComboBox(quick_card)
        for val, lbl in _PRONOUN_STYLE_CHOICES:
            self._pronoun_combo.addItem(lbl, val)
        q_form.addRow("Gaya Sapaan / Kata Ganti:", self._pronoun_combo)

        save_pref_btn = QPushButton("Simpan Preferensi Sapaan", quick_card)
        save_pref_btn.setObjectName("primaryButton")
        save_pref_btn.clicked.connect(self._save_quick_addressing_preferences)
        q_form.addRow("", save_pref_btn)
        layout.addWidget(quick_card)

        self._prefs_table = QTableWidget(0, 4, page)
        self._prefs_table.setHorizontalHeaderLabels(
            ["Kunci Preferensi", "Nilai", "Keyakinan", "Diperbarui"]
        )
        self._prefs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._prefs_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._prefs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._prefs_table.verticalHeader().setVisible(False)
        hdr = self._prefs_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._prefs_table, 1)

        btn_row = QHBoxLayout()
        del_pref_btn = QPushButton("Hapus Preferensi Terpilih", page)
        del_pref_btn.setObjectName("dangerButton")
        del_pref_btn.clicked.connect(self._delete_selected_preference)
        btn_row.addWidget(del_pref_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 6: Sensitive Information (DPAPI Encrypted at Rest)
    # ------------------------------------------------------------------

    def _build_sensitive_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        notice = QLabel(
            "Informasi sensitif (seperti alamat rumah yang kamu minta secara eksplisit untuk diingat) "
            "dienkripsi secara lokal menggunakan Windows DPAPI, disembunyikan dari sapaan pembuka, "
            "tidak pernah dikirim ke pencarian eksternal, dan tidak diekspor dalam bentuk teks biasa.",
            page,
        )
        notice.setObjectName("privacyBadge")
        notice.setWordWrap(True)
        layout.addWidget(notice)

        self._sensitive_table = QTableWidget(0, 5, page)
        self._sensitive_table.setHorizontalHeaderLabels(
            ["Jenis", "Label", "Nilai (Terenkripsi)", "Skema Enkripsi", "Diperbarui"]
        )
        self._sensitive_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._sensitive_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._sensitive_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._sensitive_table.verticalHeader().setVisible(False)
        hdr = self._sensitive_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._sensitive_table, 1)

        btn_row = QHBoxLayout()
        self._reveal_sens_btn = QPushButton("Tampilkan / Sembunyikan Nilai", page)
        self._reveal_sens_btn.setObjectName("primaryButton")
        self._reveal_sens_btn.clicked.connect(self._toggle_reveal_sensitive)
        btn_row.addWidget(self._reveal_sens_btn)

        self._edit_sens_btn = QPushButton("Edit Nilai", page)
        self._edit_sens_btn.clicked.connect(self._edit_selected_sensitive)
        btn_row.addWidget(self._edit_sens_btn)

        self._delete_sens_btn = QPushButton("Hapus Item Sensitif", page)
        self._delete_sens_btn.setObjectName("dangerButton")
        self._delete_sens_btn.clicked.connect(self._delete_selected_sensitive)
        btn_row.addWidget(self._delete_sens_btn)

        btn_row.addStretch(1)

        self._delete_all_sens_btn = QPushButton("Hapus Semua Info Sensitif", page)
        self._delete_all_sens_btn.setObjectName("dangerButton")
        self._delete_all_sens_btn.clicked.connect(self._delete_all_sensitive)
        btn_row.addWidget(self._delete_all_sens_btn)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Global Controls & Refresh
    # ------------------------------------------------------------------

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
        self._adaptive_greeting_cb.setChecked(self._manager.is_adaptive_greeting_enabled())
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
        """Refresh all six category tables from local SQLite."""
        # Tab 1: Profile & structured memory items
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

        store = self._manager.longitudinal
        pref_name = store.get_preferred_addressing_name() or "(belum diatur)"
        full_name = store.get_full_name() or "(belum diatur)"
        pronoun_style = store.get_pronoun_style()
        self._identity_summary_lbl.setText(
            f"Panggilan Utama: {pref_name}  •  Nama Lengkap: {full_name}  •  Gaya Sapaan: {pronoun_style}"
        )

        # Tab 2: People
        self._displayed_people = store.list_people(status="active", limit=200)
        self._people_table.setRowCount(len(self._displayed_people))
        for row_idx, person in enumerate(self._displayed_people):
            rel_lbl = RELATIONSHIP_DISPLAY_ID.get(
                person.relationship_to_user, person.relationship_to_user
            )
            self._people_table.setItem(row_idx, 0, QTableWidgetItem(person.canonical_name))
            self._people_table.setItem(row_idx, 1, QTableWidgetItem(", ".join(person.aliases) or "-"))
            self._people_table.setItem(row_idx, 2, QTableWidgetItem(rel_lbl))
            self._people_table.setItem(row_idx, 3, QTableWidgetItem(person.relationship_status))
            self._people_table.setItem(row_idx, 4, QTableWidgetItem(person.disambiguator or "-"))
            self._people_table.setItem(row_idx, 5, QTableWidgetItem(person.last_mentioned_at[:19]))
        self._people_inspector.clear()

        # Tab 4: Ongoing Threads (load first so Tab 3 can display linked thread titles)
        self._displayed_threads = store.list_threads(status="all", limit=100)
        thread_title_map = {th.thread_id: th.title for th in self._displayed_threads}

        # Tab 3: Important Stories (Episodes) with search, status filter, linked thread & persistence status
        ep_status = str(self._episodes_status_filter.currentData() or "non_deleted")
        ep_query = self._episodes_search.text().strip() or None
        self._displayed_episodes = store.list_episodes(
            status=ep_status,
            search_query=ep_query,
            limit=200,
        )
        self._episodes_table.setRowCount(len(self._displayed_episodes))
        for row_idx, ep in enumerate(self._displayed_episodes):
            linked_th_lbl = thread_title_map.get(ep.linked_thread_id or "", "-")
            status_disp = (
                f"{ep.status} ({ep.resolution_state})"
                if ep.resolution_state and ep.resolution_state != ep.status
                else ep.status
            )
            self._episodes_table.setItem(row_idx, 0, QTableWidgetItem(ep.occurred_date))
            self._episodes_table.setItem(row_idx, 1, QTableWidgetItem(ep.topic))
            self._episodes_table.setItem(row_idx, 2, QTableWidgetItem(ep.summary))
            self._episodes_table.setItem(row_idx, 3, QTableWidgetItem(", ".join(ep.people_names) or "-"))
            self._episodes_table.setItem(row_idx, 4, QTableWidgetItem(linked_th_lbl))
            self._episodes_table.setItem(row_idx, 5, QTableWidgetItem(status_disp))
            self._episodes_table.setItem(row_idx, 6, QTableWidgetItem(ep.persistence_status))
        self._episodes_inspector.clear()

        # Recent Write-State Audit Events (verifiable persistence status)
        write_events = self._manager.list_write_events(limit=15)
        self._write_events_table.setRowCount(len(write_events))
        for row_idx, ev in enumerate(write_events):
            self._write_events_table.setItem(row_idx, 0, QTableWidgetItem(str(ev.get("updated_at", ""))[:19]))
            self._write_events_table.setItem(row_idx, 1, QTableWidgetItem(str(ev.get("intent_type", ""))))
            self._write_events_table.setItem(row_idx, 2, QTableWidgetItem(str(ev.get("topic") or "-")))
            self._write_events_table.setItem(row_idx, 3, QTableWidgetItem(str(ev.get("state", ""))))
            self._write_events_table.setItem(
                row_idx,
                4,
                QTableWidgetItem(str(ev.get("reason_detail") or ev.get("reason_code") or "-")),
            )

        self._threads_table.setRowCount(len(self._displayed_threads))
        for row_idx, th in enumerate(self._displayed_threads):
            safe_lbl = "Tidak (Sensitif)" if th.sensitive_for_greeting else "Ya"
            self._threads_table.setItem(row_idx, 0, QTableWidgetItem(th.title))
            self._threads_table.setItem(row_idx, 1, QTableWidgetItem(th.topic))
            self._threads_table.setItem(row_idx, 2, QTableWidgetItem(th.last_known_context))
            self._threads_table.setItem(row_idx, 3, QTableWidgetItem(th.status))
            self._threads_table.setItem(row_idx, 4, QTableWidgetItem(safe_lbl))
            self._threads_table.setItem(row_idx, 5, QTableWidgetItem(th.last_discussed_at[:19]))
        self._threads_inspector.clear()

        # Tab 5: Personal Preferences
        self._pref_name_input.setText(store.get_preferred_addressing_name() or "")
        p_idx = self._pronoun_combo.findData(pronoun_style)
        if p_idx >= 0:
            self._pronoun_combo.setCurrentIndex(p_idx)
        self._displayed_prefs = self._manager.list_memories(
            category=MemoryCategory.PREFERENCE.value,
            status=MemoryStatus.ACTIVE.value,
            limit=100,
        )
        self._prefs_table.setRowCount(len(self._displayed_prefs))
        for row_idx, item in enumerate(self._displayed_prefs):
            self._prefs_table.setItem(row_idx, 0, QTableWidgetItem(item.memory_key))
            self._prefs_table.setItem(row_idx, 1, QTableWidgetItem(item.memory_value))
            self._prefs_table.setItem(row_idx, 2, QTableWidgetItem(f"{item.confidence:.2f}"))
            self._prefs_table.setItem(row_idx, 3, QTableWidgetItem(item.updated_at[:19]))

        # Tab 6: Sensitive Records (masked by default on every refresh!)
        self._revealed_sensitive_ids.clear()
        self._displayed_sensitive = store.list_sensitive_records(include_deleted=False)
        self._render_sensitive_table()

    def _render_sensitive_table(self) -> None:
        self._sensitive_table.setRowCount(len(self._displayed_sensitive))
        for row_idx, meta in enumerate(self._displayed_sensitive):
            type_lbl = _SENSITIVE_TYPE_DISPLAY.get(meta.record_type, meta.record_type)
            display_val = self._revealed_sensitive_ids.get(meta.record_id, meta.masked_preview)
            self._sensitive_table.setItem(row_idx, 0, QTableWidgetItem(type_lbl))
            self._sensitive_table.setItem(row_idx, 1, QTableWidgetItem(meta.label))
            self._sensitive_table.setItem(row_idx, 2, QTableWidgetItem(display_val))
            self._sensitive_table.setItem(row_idx, 3, QTableWidgetItem(meta.encryption_scheme))
            self._sensitive_table.setItem(row_idx, 4, QTableWidgetItem(meta.updated_at[:19]))

    # ------------------------------------------------------------------
    # Tab 1 Actions (100% compatible with M4.2 tests)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Tab 2 Actions: People
    # ------------------------------------------------------------------

    def _selected_person(self) -> Optional[PersonRecord]:
        rows = self._people_table.selectionModel().selectedRows() if self._people_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_people):
            return self._displayed_people[idx]
        return None

    def _on_person_selected(self) -> None:
        person = self._selected_person()
        if person is None:
            self._people_inspector.clear()
            return
        lines = [
            f"ID: {person.person_id} | Pertama disebut: {person.first_mentioned_at[:19]} | Terakhir: {person.last_mentioned_at[:19]}",
            f"Konteks: {'; '.join(person.relevant_context) if person.relevant_context else '-'}",
        ]
        if person.relationship_history:
            lines.append("Riwayat perubahan hubungan:")
            for h in person.relationship_history[-3:]:
                lines.append(
                    f"  - [{str(h.get('changed_at', ''))[:19]}] {h.get('from_relationship')} -> {h.get('to_relationship')} ({h.get('note', '')})"
                )
        self._people_inspector.setPlainText("\n".join(lines))

    def _edit_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        dlg = PersonEditDialog(person, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self._manager.longitudinal.update_person(
                person.person_id,
                canonical_name=dlg.edited_name,
                aliases=dlg.edited_aliases,
                relationship_to_user=dlg.edited_relationship,
                relationship_status=dlg.edited_relationship_status,
                disambiguator=dlg.edited_disambiguator,
            )
            self.refresh_memories()
            self._set_feedback(f"Informasi '{dlg.edited_name}' berhasil diperbarui.")
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _merge_selected_person(self) -> None:
        duplicate = self._selected_person()
        if duplicate is None:
            return
        others = [p for p in self._displayed_people if p.person_id != duplicate.person_id]
        if not others:
            QMessageBox.information(
                self, "Gabungkan Orang", "Perlu minimal 2 orang aktif untuk digabungkan."
            )
            return
        labels = [p.display_label for p in others]
        choice, ok = QInputDialog.getItem(
            self,
            "Gabungkan Duplikat Orang",
            f"Gabungkan '{duplicate.display_label}' ke dalam catatan utama:",
            labels,
            0,
            False,
        )
        if not ok or not choice:
            return
        target_idx = labels.index(choice)
        primary = others[target_idx]
        self._manager.longitudinal.merge_people(primary.person_id, duplicate.person_id)
        self.refresh_memories()
        self._set_feedback(f"'{duplicate.canonical_name}' berhasil digabungkan ke '{primary.canonical_name}'.")

    def _archive_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        self._manager.longitudinal.archive_person(person.person_id)
        self.refresh_memories()
        self._set_feedback(f"Catatan '{person.canonical_name}' diarsipkan.")

    def _delete_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        self._manager.longitudinal.delete_person(person.person_id)
        self.refresh_memories()
        self._set_feedback(f"Catatan '{person.canonical_name}' dihapus.")

    # ------------------------------------------------------------------
    # Tab 3 Actions: Important Stories (Episodes)
    # ------------------------------------------------------------------

    def _selected_episode(self) -> Optional[EpisodeRecord]:
        rows = self._episodes_table.selectionModel().selectedRows() if self._episodes_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_episodes):
            return self._displayed_episodes[idx]
        return None

    def _on_episode_selected(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            self._episodes_inspector.clear()
            return
        lines = [
            f"ID: {ep.episode_id} | Tanggal: {ep.occurred_date} | Status: {ep.status} | Sumber: {ep.source_request_id or '-'}",
            f"Perasaan yang disebut pengguna (khusus kejadian ini): {ep.user_stated_feelings or '-'}",
            f"Konteks belum selesai: {ep.unresolved_context or '-'}",
        ]
        self._episodes_inspector.setPlainText("\n".join(lines))

    def _edit_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        new_summary, ok = QInputDialog.getText(
            self, "Edit Ringkasan Cerita", "Ringkasan cerita:", text=ep.summary
        )
        if not ok or not new_summary.strip():
            return
        try:
            self._manager.longitudinal.update_episode(ep.episode_id, summary=new_summary.strip())
            self.refresh_memories()
            self._set_feedback("Ringkasan cerita berhasil diperbarui.")
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _resolve_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        self._manager.longitudinal.mark_episode_resolved(ep.episode_id, "Ditandai selesai oleh pengguna")
        self.refresh_memories()
        self._set_feedback("Cerita ditandai selesai.")

    def _archive_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        self._manager.longitudinal.archive_episode(ep.episode_id)
        self.refresh_memories()
        self._set_feedback("Cerita diarsipkan.")

    def _delete_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        self._manager.longitudinal.delete_episode(ep.episode_id)
        self.refresh_memories()
        self._set_feedback("Cerita dihapus.")

    # ------------------------------------------------------------------
    # Tab 4 Actions: Ongoing Threads
    # ------------------------------------------------------------------

    def _selected_thread(self) -> Optional[ThreadRecord]:
        rows = self._threads_table.selectionModel().selectedRows() if self._threads_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_threads):
            return self._displayed_threads[idx]
        return None

    def _on_thread_selected(self) -> None:
        th = self._selected_thread()
        if th is None:
            self._threads_inspector.clear()
            return
        explained = "; ".join(th.already_explained) if th.already_explained else "-"
        lines = [
            f"ID: {th.thread_id} | Mode: {th.user_preference_mode} | Pertama: {th.first_discussed_at[:19]}",
            f"Sudah dijelaskan pengguna: {explained}",
        ]
        self._threads_inspector.setPlainText("\n".join(lines))

    def _resolve_selected_thread(self) -> None:
        th = self._selected_thread()
        if th is None:
            return
        self._manager.longitudinal.mark_thread_resolved(th.thread_id, resolution_note="Ditandai selesai oleh pengguna")
        self.refresh_memories()
        self._set_feedback("Topik ditandai selesai.")

    def _archive_selected_thread(self) -> None:
        th = self._selected_thread()
        if th is None:
            return
        self._manager.longitudinal.archive_thread(th.thread_id)
        self.refresh_memories()
        self._set_feedback("Topik diarsipkan.")

    def _delete_selected_thread(self) -> None:
        th = self._selected_thread()
        if th is None:
            return
        self._manager.longitudinal.delete_thread(th.thread_id)
        self.refresh_memories()
        self._set_feedback("Topik dihapus.")

    # ------------------------------------------------------------------
    # Tab 5 Actions: Personal Preferences
    # ------------------------------------------------------------------

    def _save_quick_addressing_preferences(self) -> None:
        pref_name = self._pref_name_input.text().strip()
        pronoun_style = str(self._pronoun_combo.currentData() or "auto_mirror")
        if pref_name:
            self._manager.longitudinal.set_preferred_name(
                pref_name, allow_user_manual_edit=True
            )
        self._manager.save_candidate(
            MemoryCandidate(
                category=MemoryCategory.PREFERENCE.value,
                memory_key="preference.pronoun_style",
                memory_value=pronoun_style,
                confidence=0.98,
                importance=0.90,
                extraction_method="user_manual",
            ),
            allow_user_manual_edit=True,
        )
        self.refresh_memories()
        self._set_feedback("Preferensi nama panggilan & gaya sapaan tersimpan.")

    def _delete_selected_preference(self) -> None:
        rows = self._prefs_table.selectionModel().selectedRows() if self._prefs_table.selectionModel() else []
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_prefs):
            item = self._displayed_prefs[idx]
            self._manager.delete_memory(item.memory_id)
            self.refresh_memories()
            self._set_feedback("Preferensi dihapus.")

    # ------------------------------------------------------------------
    # Tab 6 Actions: Sensitive Information (DPAPI Encrypted)
    # ------------------------------------------------------------------

    def _selected_sensitive(self) -> Optional[SensitiveRecordMeta]:
        rows = self._sensitive_table.selectionModel().selectedRows() if self._sensitive_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_sensitive):
            return self._displayed_sensitive[idx]
        return None

    def _toggle_reveal_sensitive(self) -> None:
        meta = self._selected_sensitive()
        if meta is None:
            return
        if meta.record_id in self._revealed_sensitive_ids:
            self._revealed_sensitive_ids.pop(meta.record_id, None)
            self._render_sensitive_table()
            self._set_feedback("Nilai sensitif disembunyikan kembali.")
            return
        try:
            plaintext = self._manager.longitudinal.reveal_sensitive_record(meta.record_id)
            if plaintext is not None:
                self._revealed_sensitive_ids[meta.record_id] = plaintext
                self._render_sensitive_table()
                self._set_feedback("Nilai sensitif didekripsi sementara untuk ditinjau.")
        except SensitiveCryptoUnavailableError as exc:
            QMessageBox.warning(self, "Dekripsi Tidak Tersedia", str(exc))

    def _edit_selected_sensitive(self) -> None:
        meta = self._selected_sensitive()
        if meta is None:
            return
        current_val = ""
        try:
            current_val = self._manager.longitudinal.reveal_sensitive_record(meta.record_id) or ""
        except SensitiveCryptoUnavailableError:
            pass
        new_val, ok = QInputDialog.getText(
            self, f"Edit {meta.label}", "Nilai baru (akan dienkripsi DPAPI):", text=current_val
        )
        if not ok or not new_val.strip():
            return
        try:
            self._manager.longitudinal.update_sensitive_record(
                meta.record_id, plaintext_value=new_val.strip()
            )
            self.refresh_memories()
            self._set_feedback(f"'{meta.label}' berhasil diperbarui dan dienkripsi ulang.")
        except (MemoryPolicyRejectedError, SensitiveCryptoUnavailableError) as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _delete_selected_sensitive(self) -> None:
        meta = self._selected_sensitive()
        if meta is None:
            return
        self._manager.longitudinal.delete_sensitive_record(meta.record_id)
        self.refresh_memories()
        self._set_feedback(f"Informasi sensitif '{meta.label}' telah dihapus permanen.")

    def _delete_all_sensitive(self, *, skip_confirmation: bool = False) -> int:
        if not skip_confirmation:
            reply = QMessageBox.question(
                self,
                "Hapus Semua Informasi Sensitif",
                "Hapus permanen seluruh informasi sensitif terenkripsi? Memori profil dan cerita biasa tidak ikut terhapus.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return 0
        removed = self._manager.longitudinal.delete_all_sensitive_records()
        self.refresh_memories()
        self._set_feedback(f"{removed} catatan informasi sensitif telah dihapus permanen.")
        return removed

    # ------------------------------------------------------------------
    # Global Clear All & Local JSON Export
    # ------------------------------------------------------------------

    def _clear_all_memories(self, *, skip_confirmation: bool = False) -> None:
        if not skip_confirmation:
            reply = QMessageBox.question(
                self,
                "Konfirmasi Hapus Semua Memori",
                "Hapus permanen seluruh memori pribadi (termasuk orang, cerita, topik, dan info sensitif) "
                "yang tersimpan secara lokal? Tindakan ini tidak dapat dibatalkan.",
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
