"""Dark-mode explicit feedback, preference, and export review dialogs for CASSANDRA.

All operations stay strictly local (SQLite + local JSONL export).
Cancelling any dialog writes nothing to disk or SQLite.
"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from continual_learning.dataset_builder import (
    DatasetBuilder,
    DatasetBuilderError,
    ExportPreview,
    ExportResult,
    PRIVACY_WARNING_NOTICE_ID,
)
from continual_learning.experience_store import (
    ExperienceStoreError,
    FeedbackRecord,
    PreferenceCategory,
)
from continual_learning.feedback_collector import FeedbackCollector

logger = logging.getLogger(__name__)

_DIALOG_QSS = """
QDialog {
    background-color: #0B1120;
    color: #E2E8F0;
}
QLabel {
    color: #E2E8F0;
    font-size: 12px;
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
QFrame#infoBanner {
    background-color: rgba(30, 41, 59, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-radius: 10px;
}
QFrame#warningBanner {
    background-color: rgba(120, 53, 15, 0.38);
    border: 1px solid rgba(251, 191, 36, 0.45);
    border-radius: 10px;
}
QLabel#warningText {
    color: #FDE68A;
    font-size: 11px;
}
QPlainTextEdit, QLineEdit, QListWidget, QComboBox {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid rgba(71, 85, 105, 0.55);
    border-radius: 8px;
    padding: 6px;
    font-size: 12px;
}
QPlainTextEdit:read-only {
    background-color: rgba(15, 23, 42, 0.65);
    color: #CBD5E1;
}
QCheckBox {
    color: #E2E8F0;
    font-size: 11.5px;
    spacing: 8px;
}
QPushButton {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
    border: 1px solid rgba(100, 116, 139, 0.45);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: rgba(51, 65, 85, 0.90);
}
QPushButton#primaryButton {
    background-color: rgba(14, 165, 233, 0.30);
    color: #E0F2FE;
    border: 1px solid rgba(56, 189, 248, 0.55);
    font-weight: 600;
}
QPushButton#primaryButton:hover {
    background-color: rgba(14, 165, 233, 0.48);
}
QPushButton#primaryButton:disabled {
    background-color: rgba(51, 65, 85, 0.45);
    color: #64748B;
    border: 1px solid rgba(71, 85, 105, 0.30);
}
QPushButton#dangerButton {
    background-color: rgba(153, 27, 27, 0.45);
    color: #FECACA;
    border: 1px solid rgba(248, 113, 113, 0.50);
}
QPushButton#dangerButton:hover {
    background-color: rgba(185, 28, 28, 0.60);
}
QTabWidget::pane {
    border: 1px solid rgba(71, 85, 105, 0.40);
    border-radius: 10px;
    background-color: #0B1120;
}
QTabBar::tab {
    background-color: #0F172A;
    color: #94A3B8;
    border: 1px solid rgba(71, 85, 105, 0.35);
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 7px 14px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #1E293B;
    color: #7DD3FC;
    font-weight: 600;
}
"""

CATEGORY_LABELS: tuple[tuple[str, str], ...] = (
    (PreferenceCategory.GENERAL.value, "Umum (general)"),
    (PreferenceCategory.RESPONSE_LENGTH.value, "Panjang jawaban (response_length)"),
    (PreferenceCategory.TONE.value, "Nada bicara (tone)"),
    (PreferenceCategory.WARMTH.value, "Kehangatan (warmth)"),
    (
        PreferenceCategory.QUESTION_FREQUENCY.value,
        "Frekuensi pertanyaan (question_frequency)",
    ),
    (PreferenceCategory.REFLECTION_STYLE.value, "Gaya refleksi (reflection_style)"),
    (
        PreferenceCategory.RESPONSE_STRUCTURE.value,
        "Struktur jawaban (response_structure)",
    ),
)


class CorrectionDialog(QDialog):
    """Modal dialog allowing the user to write a preferred replacement response."""

    def __init__(
        self,
        user_message: str,
        assistant_response: str,
        *,
        initial_preferred: str = "",
        mode: str = "correction",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._user_message = user_message
        self._assistant_response = assistant_response
        self._mode = mode

        if mode == "learning_example":
            self.setWindowTitle("CASSANDRA — Simpan Contoh Belajar")
        else:
            self.setWindowTitle("CASSANDRA — Koreksi Respons")
        self.setMinimumSize(500, 480)
        self.setStyleSheet(_DIALOG_QSS)

        self._build_ui(initial_preferred=initial_preferred)

    def _build_ui(self, *, initial_preferred: str) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        info_frame = QFrame(self)
        info_frame.setObjectName("infoBanner")
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(10, 8, 10, 8)
        info_label = QLabel(
            "Contoh yang kamu setujui disimpan secara lokal di SQLite dan "
            "nantinya dapat kamu tinjau serta ekspor secara manual untuk "
            "pelatihan model. Tidak ada data yang diunggah otomatis ke Kaggle.",
            info_frame,
        )
        info_label.setObjectName("mutedHint")
        info_label.setWordWrap(True)
        info_layout.addWidget(info_label)
        layout.addWidget(info_frame)

        user_title = QLabel("Pesan Pengguna", self)
        user_title.setObjectName("sectionTitle")
        layout.addWidget(user_title)

        self._user_preview = QPlainTextEdit(self)
        self._user_preview.setPlainText(self._user_message)
        self._user_preview.setReadOnly(True)
        self._user_preview.setMaximumHeight(68)
        layout.addWidget(self._user_preview)

        asst_title = QLabel("Respons Asli CASSANDRA", self)
        asst_title.setObjectName("sectionTitle")
        layout.addWidget(asst_title)

        self._assistant_preview = QPlainTextEdit(self)
        self._assistant_preview.setPlainText(self._assistant_response)
        self._assistant_preview.setReadOnly(True)
        self._assistant_preview.setMaximumHeight(82)
        layout.addWidget(self._assistant_preview)

        pref_title = QLabel(
            "Jawaban yang Diharapkan (Target Respons)"
            if self._mode == "learning_example"
            else "Tulis Jawaban Pengganti yang Lebih Sesuai",
            self,
        )
        pref_title.setObjectName("sectionTitle")
        layout.addWidget(pref_title)

        self._preferred_input = QPlainTextEdit(self)
        self._preferred_input.setObjectName("preferredResponseInput")
        self._preferred_input.setPlaceholderText(
            "Tuliskan jawaban yang kamu harapkan dari CASSANDRA..."
        )
        if initial_preferred:
            self._preferred_input.setPlainText(initial_preferred)
        elif self._mode == "learning_example":
            self._preferred_input.setPlainText(self._assistant_response)
        self._preferred_input.setMinimumHeight(105)
        layout.addWidget(self._preferred_input, 1)

        cat_row = QHBoxLayout()
        cat_label = QLabel("Kategori preferensi (opsional):", self)
        cat_row.addWidget(cat_label)
        self._category_combo = QComboBox(self)
        for value, label in CATEGORY_LABELS:
            self._category_combo.addItem(label, value)
        cat_row.addWidget(self._category_combo, 1)
        layout.addLayout(cat_row)

        self._consent_checkbox = QCheckBox(
            "Saya memberi izin eksplisit & menyetujui contoh ini sebagai kandidat "
            "dataset pelatihan (tetap ditinjau ulang sebelum ekspor).",
            self,
        )
        self._consent_checkbox.setObjectName("trainingConsentCheckbox")
        self._consent_checkbox.setChecked(self._mode == "learning_example")
        layout.addWidget(self._consent_checkbox)

        self._error_label = QLabel("", self)
        self._error_label.setStyleSheet("color: #FCA5A5; font-size: 11px;")
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        self._cancel_button = QPushButton("Batal", self)
        self._cancel_button.setObjectName("cancelFeedbackButton")
        self._cancel_button.clicked.connect(self.reject)
        btn_row.addWidget(self._cancel_button)

        submit_label = (
            "Simpan Contoh Belajar"
            if self._mode == "learning_example"
            else "Simpan Koreksi"
        )
        self._submit_button = QPushButton(submit_label, self)
        self._submit_button.setObjectName("primaryButton")
        self._submit_button.clicked.connect(self._on_submit)
        btn_row.addWidget(self._submit_button)

        layout.addLayout(btn_row)

    @property
    def preferred_response(self) -> str:
        return self._preferred_input.toPlainText().strip()

    @property
    def preference_category(self) -> str:
        return str(self._category_combo.currentData() or PreferenceCategory.GENERAL.value)

    @property
    def explicit_consent_and_approved(self) -> bool:
        return bool(self._consent_checkbox.isChecked())

    def set_preferred_response(self, text: str) -> None:
        self._preferred_input.setPlainText(text)

    def set_consent_checked(self, checked: bool) -> None:
        self._consent_checkbox.setChecked(bool(checked))

    def _on_submit(self) -> None:
        if not self.preferred_response:
            self._error_label.setText(
                "Jawaban yang diharapkan tidak boleh kosong sebelum disimpan."
            )
            self._error_label.setVisible(True)
            return
        self._error_label.setVisible(False)
        self.accept()


class ExperienceReviewDialog(QDialog):
    """Local dialog to inspect/edit/delete feedback, manage preferences, and export JSONL."""

    def __init__(
        self,
        collector: FeedbackCollector,
        builder: DatasetBuilder,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._collector = collector
        self._builder = builder
        self._records_by_id: dict[str, FeedbackRecord] = {}
        self._last_preview: Optional[ExportPreview] = None
        self._last_export_result: Optional[ExportResult] = None

        self.setWindowTitle("CASSANDRA — Kelola Feedback, Preferensi & Ekspor Dataset")
        self.setMinimumSize(700, 560)
        self.setStyleSheet(_DIALOG_QSS)

        self._build_ui()
        self.refresh_all()

    @property
    def last_export_result(self) -> Optional[ExportResult]:
        return self._last_export_result

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_feedback_tab(), "Riwayat Feedback")
        self._tabs.addTab(self._build_preferences_tab(), "Preferensi Eksplisit")
        self._tabs.addTab(self._build_export_tab(), "Tinjau & Ekspor JSONL")
        root.addWidget(self._tabs, 1)

        footer = QHBoxLayout()
        db_hint = QLabel(
            f"Penyimpanan lokal: {self._collector.store.db_path} "
            "(SQLite tidak terenkripsi secara default — lindungi akun Windows & disk Anda)",
            self,
        )
        db_hint.setObjectName("mutedHint")
        db_hint.setWordWrap(True)
        footer.addWidget(db_hint, 1)

        close_btn = QPushButton("Tutup", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    # ------------------------------------------------------------------
    # Tab 1: Feedback inspection, editing, approval, rejection, deletion
    # ------------------------------------------------------------------

    def _build_feedback_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self._fb_summary_label = QLabel("", tab)
        self._fb_summary_label.setObjectName("sectionTitle")
        layout.addWidget(self._fb_summary_label)

        self._fb_list = QListWidget(tab)
        self._fb_list.setMaximumHeight(140)
        self._fb_list.currentItemChanged.connect(self._on_feedback_selected)
        layout.addWidget(self._fb_list)

        self._fb_user_view = QPlainTextEdit(tab)
        self._fb_user_view.setReadOnly(True)
        self._fb_user_view.setMaximumHeight(60)
        self._fb_user_view.setPlaceholderText("Pesan pengguna...")
        layout.addWidget(self._fb_user_view)

        self._fb_asst_view = QPlainTextEdit(tab)
        self._fb_asst_view.setReadOnly(True)
        self._fb_asst_view.setMaximumHeight(65)
        self._fb_asst_view.setPlaceholderText("Respons asli CASSANDRA...")
        layout.addWidget(self._fb_asst_view)

        pref_lbl = QLabel("Jawaban yang Diharapkan (bisa diedit):", tab)
        pref_lbl.setObjectName("sectionTitle")
        layout.addWidget(pref_lbl)

        self._fb_pref_edit = QPlainTextEdit(tab)
        self._fb_pref_edit.setMaximumHeight(78)
        self._fb_pref_edit.setPlaceholderText(
            "Tulis atau perbaiki target jawaban untuk catatan ini..."
        )
        layout.addWidget(self._fb_pref_edit)

        action_row = QHBoxLayout()
        self._btn_save_edit = QPushButton("Simpan Edit", tab)
        self._btn_save_edit.clicked.connect(self._on_save_feedback_edit)
        action_row.addWidget(self._btn_save_edit)

        self._btn_approve = QPushButton("Setujui untuk Latihan", tab)
        self._btn_approve.setObjectName("primaryButton")
        self._btn_approve.clicked.connect(self._on_approve_feedback)
        action_row.addWidget(self._btn_approve)

        self._btn_reject = QPushButton("Tolak (Exclude)", tab)
        self._btn_reject.clicked.connect(self._on_reject_feedback)
        action_row.addWidget(self._btn_reject)

        self._btn_delete_one = QPushButton("Hapus 1", tab)
        self._btn_delete_one.setObjectName("dangerButton")
        self._btn_delete_one.clicked.connect(self._on_delete_one_feedback)
        action_row.addWidget(self._btn_delete_one)

        self._btn_delete_all = QPushButton("Hapus Semua Feedback", tab)
        self._btn_delete_all.setObjectName("dangerButton")
        self._btn_delete_all.clicked.connect(self._on_delete_all_feedback)
        action_row.addWidget(self._btn_delete_all)

        layout.addLayout(action_row)
        return tab

    # ------------------------------------------------------------------
    # Tab 2: Explicit user preference settings
    # ------------------------------------------------------------------

    def _build_preferences_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        note = QLabel(
            "Preferensi di sini hanya berasal dari pengaturan yang kamu masukkan "
            "atau konfirmasi secara eksplisit. CASSANDRA tidak menyimpulkan "
            "kondisi klinis atau sifat psikologis dari percakapan.",
            tab,
        )
        note.setObjectName("mutedHint")
        note.setWordWrap(True)
        layout.addWidget(note)

        form_row = QHBoxLayout()
        self._pref_cat_combo = QComboBox(tab)
        for val, lbl in CATEGORY_LABELS:
            if val != PreferenceCategory.GENERAL.value:
                self._pref_cat_combo.addItem(lbl, val)
        form_row.addWidget(self._pref_cat_combo, 1)

        self._pref_val_input = QLineEdit(tab)
        self._pref_val_input.setPlaceholderText(
            "Contoh: ringkas 2-3 kalimat, hangat, 1 pertanyaan reflektif"
        )
        form_row.addWidget(self._pref_val_input, 2)

        save_pref_btn = QPushButton("Simpan Preferensi", tab)
        save_pref_btn.setObjectName("primaryButton")
        save_pref_btn.clicked.connect(self._on_save_preference)
        form_row.addWidget(save_pref_btn)
        layout.addLayout(form_row)

        self._pref_list = QListWidget(tab)
        layout.addWidget(self._pref_list, 1)

        del_pref_btn = QPushButton("Hapus Preferensi Terpilih", tab)
        del_pref_btn.setObjectName("dangerButton")
        del_pref_btn.clicked.connect(self._on_delete_preference)
        layout.addWidget(del_pref_btn, 0, Qt.AlignmentFlag.AlignRight)
        return tab

    # ------------------------------------------------------------------
    # Tab 3: Privacy preview & explicit confirmed local JSONL export
    # ------------------------------------------------------------------

    def _build_export_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(9)

        warn_frame = QFrame(tab)
        warn_frame.setObjectName("warningBanner")
        warn_layout = QVBoxLayout(warn_frame)
        warn_layout.setContentsMargins(10, 8, 10, 8)
        warn_lbl = QLabel(PRIVACY_WARNING_NOTICE_ID, warn_frame)
        warn_lbl.setObjectName("warningText")
        warn_lbl.setWordWrap(True)
        warn_layout.addWidget(warn_lbl)
        layout.addWidget(warn_frame)

        top_row = QHBoxLayout()
        self._export_count_label = QLabel("0 contoh siap diekspor", tab)
        self._export_count_label.setObjectName("sectionTitle")
        top_row.addWidget(self._export_count_label, 1)

        self._include_exported_cb = QCheckBox(
            "Sertakan contoh yang sudah pernah diekspor", tab
        )
        self._include_exported_cb.toggled.connect(lambda _: self.refresh_export_preview())
        top_row.addWidget(self._include_exported_cb)
        layout.addLayout(top_row)

        self._candidate_list = QListWidget(tab)
        self._candidate_list.itemChanged.connect(self._update_export_controls)
        layout.addWidget(self._candidate_list, 1)

        self._final_confirm_cb = QCheckBox(
            "Saya telah meninjau semua contoh terpilih di atas dan mengonfirmasi "
            "ekspor lokal ke file JSONL (tidak diunggah otomatis ke Kaggle).",
            tab,
        )
        self._final_confirm_cb.toggled.connect(self._update_export_controls)
        layout.addWidget(self._final_confirm_cb)

        export_row = QHBoxLayout()
        refresh_btn = QPushButton("Muat Ulang Pratinjau", tab)
        refresh_btn.clicked.connect(self.refresh_export_preview)
        export_row.addWidget(refresh_btn)

        export_row.addStretch(1)

        self._export_button = QPushButton("Ekspor Dataset JSONL Lokal", tab)
        self._export_button.setObjectName("primaryButton")
        self._export_button.setEnabled(False)
        self._export_button.clicked.connect(self._on_confirm_export)
        export_row.addWidget(self._export_button)
        layout.addLayout(export_row)

        self._export_result_label = QLabel("", tab)
        self._export_result_label.setObjectName("mutedHint")
        self._export_result_label.setWordWrap(True)
        self._export_result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self._export_result_label)

        return tab

    # ------------------------------------------------------------------
    # Data refresh & handlers
    # ------------------------------------------------------------------

    def refresh_all(self) -> None:
        self.refresh_feedback_list()
        self.refresh_preferences_list()
        self.refresh_export_preview()

    def refresh_feedback_list(self) -> None:
        self._fb_list.clear()
        self._records_by_id.clear()
        records = self._collector.list_all_feedback()
        approved_cnt = sum(
            1 for r in records if r.training_approved and r.explicit_training_consent
        )
        self._fb_summary_label.setText(
            f"Total feedback tersimpan: {len(records)}  ·  Disetujui untuk latihan: {approved_cnt}"
        )
        for rec in records:
            self._records_by_id[rec.feedback_id] = rec
            snippet = rec.user_message.replace("\n", " ")[:48]
            status_tag = "DISETUJUI" if rec.training_approved else "BELUM DISETUJUI"
            label = (
                f"[{rec.feedback_type}] ({status_tag} · {rec.exported_status}) "
                f"— {snippet}"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, rec.feedback_id)
            self._fb_list.addItem(item)

        if self._fb_list.count() > 0:
            self._fb_list.setCurrentRow(0)
        else:
            self._fb_user_view.clear()
            self._fb_asst_view.clear()
            self._fb_pref_edit.clear()

    def _current_feedback_id(self) -> Optional[str]:
        item = self._fb_list.currentItem()
        if item is None:
            return None
        val = item.data(Qt.ItemDataRole.UserRole)
        return str(val) if val else None

    def _on_feedback_selected(
        self,
        current: Optional[QListWidgetItem],
        _previous: Optional[QListWidgetItem],
    ) -> None:
        if current is None:
            return
        fid = str(current.data(Qt.ItemDataRole.UserRole) or "")
        rec = self._records_by_id.get(fid)
        if rec is None:
            return
        self._fb_user_view.setPlainText(rec.user_message)
        self._fb_asst_view.setPlainText(rec.assistant_response)
        self._fb_pref_edit.setPlainText(rec.preferred_response or "")

    def _on_save_feedback_edit(self) -> None:
        fid = self._current_feedback_id()
        if not fid:
            return
        new_pref = self._fb_pref_edit.toPlainText().strip()
        try:
            self._collector.edit_preferred_response(fid, new_pref)
            self.refresh_all()
        except ExperienceStoreError as exc:
            QMessageBox.warning(self, "Validasi Feedback", str(exc))

    def _on_approve_feedback(self) -> None:
        fid = self._current_feedback_id()
        if not fid:
            return
        try:
            # Persist any edits in preferred box before approving
            edited = self._fb_pref_edit.toPlainText().strip()
            rec = self._records_by_id.get(fid)
            if edited and rec is not None and edited != (rec.preferred_response or ""):
                self._collector.edit_preferred_response(fid, edited)
            self._collector.approve_example(fid, explicit_training_consent=True)
            self.refresh_all()
        except ExperienceStoreError as exc:
            QMessageBox.warning(self, "Tidak Dapat Menyetujui", str(exc))

    def _on_reject_feedback(self) -> None:
        fid = self._current_feedback_id()
        if not fid:
            return
        self._collector.reject_example(fid)
        self.refresh_all()

    def _on_delete_one_feedback(self) -> None:
        fid = self._current_feedback_id()
        if not fid:
            return
        self._collector.delete_example(fid)
        self.refresh_all()

    def _on_delete_all_feedback(self) -> None:
        confirm = QMessageBox.question(
            self,
            "Hapus Semua Feedback",
            "Yakin ingin menghapus permanen seluruh catatan feedback lokal di SQLite?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self._collector.delete_all_feedback()
            self.refresh_all()

    def refresh_preferences_list(self) -> None:
        self._pref_list.clear()
        for pref in self._collector.list_user_preferences():
            state = "aktif" if pref.active_status else "nonaktif"
            item = QListWidgetItem(
                f"{pref.preference_category}: {pref.preference_value} ({state})"
            )
            item.setData(Qt.ItemDataRole.UserRole, pref.preference_id)
            self._pref_list.addItem(item)

    def _on_save_preference(self) -> None:
        cat = str(self._pref_cat_combo.currentData() or "")
        val = self._pref_val_input.text().strip()
        try:
            self._collector.set_user_preference(cat, val)
            self._pref_val_input.clear()
            self.refresh_preferences_list()
        except ExperienceStoreError as exc:
            QMessageBox.warning(self, "Preferensi Tidak Valid", str(exc))

    def _on_delete_preference(self) -> None:
        item = self._pref_list.currentItem()
        if item is None:
            return
        pid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if pid:
            self._collector.delete_user_preference(pid)
            self.refresh_preferences_list()

    def refresh_export_preview(self) -> None:
        self._candidate_list.blockSignals(True)
        self._candidate_list.clear()

        preview = self._builder.build_export_preview(
            include_previously_exported=self._include_exported_cb.isChecked()
        )
        self._last_preview = preview

        for cand in preview.candidates:
            warn_prefix = ""
            if cand.is_flagged:
                labels = ", ".join(f.label_id for f in cand.sensitive_flags)
                warn_prefix = f"[PERINGATAN SENSITIF: {labels}]\n"
            text = (
                f"{warn_prefix}"
                f"Pengguna: {cand.user_message}\n"
                f"Target: {cand.preferred_response}"
            )
            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, cand.feedback_id)
            self._candidate_list.addItem(item)

        self._candidate_list.blockSignals(False)
        self._final_confirm_cb.setChecked(False)
        self._update_export_controls()

    def _selected_and_excluded_ids(self) -> tuple[list[str], set[str]]:
        selected: list[str] = []
        excluded: set[str] = set()
        for idx in range(self._candidate_list.count()):
            item = self._candidate_list.item(idx)
            fid = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(fid)
            else:
                excluded.add(fid)
        return selected, excluded

    def _update_export_controls(self) -> None:
        selected, _ = self._selected_and_excluded_ids()
        flagged_cnt = self._last_preview.flagged_count if self._last_preview else 0
        self._export_count_label.setText(
            f"Contoh terpilih untuk ekspor: {len(selected)} "
            f"(ditandai sensitif: {flagged_cnt})"
        )
        self._export_button.setEnabled(
            len(selected) > 0 and self._final_confirm_cb.isChecked()
        )

    def _on_confirm_export(self) -> None:
        if not self._final_confirm_cb.isChecked():
            return
        selected, excluded = self._selected_and_excluded_ids()
        if not selected:
            return
        try:
            result = self._builder.export_dataset(
                excluded_feedback_ids=excluded,
                confirmed=True,
                include_previously_exported=self._include_exported_cb.isChecked(),
            )
            self._last_export_result = result
            self._export_result_label.setText(
                f"Ekspor lokal berhasil ({result.record_count} contoh)\n"
                f"JSONL: {result.jsonl_path}\n"
                f"Manifest: {result.manifest_path}\n"
                f"SHA-256: {result.dataset_sha256}"
            )
            self.refresh_feedback_list()
            self.refresh_export_preview()
        except DatasetBuilderError as exc:
            QMessageBox.warning(self, "Gagal Mengekspor Dataset", str(exc))
