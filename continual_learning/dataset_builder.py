"""Kaggle-compatible JSONL Dataset Builder with privacy review for CASSANDRA.

Converts explicitly consented, user-approved local feedback records into UTF-8
JSONL files structurally compatible with CASSANDRA's Kaggle dataset schema:

    {
      "id": "user_fb_001",
      "origin": "user_opt_in_feedback",
      "split": "new_feedback",
      "preference_phase": "personal_feedback",
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
      ]
    }

PRIVACY & EXPORT POLICY:
- All exports remain strictly local under ``data/feedback/exports/`` (gitignored).
- No files are ever uploaded automatically to Kaggle or any external service.
- Export requires explicit final confirmation (``confirmed=True``).
- Conservative sensitive-information indicators are advisory warnings only and
  do NOT guarantee complete detection or removal of personal information; manual
  user review is always required before sharing or uploading any dataset.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Optional

from continual_learning.experience_store import (
    ExperienceStore,
    ExportStatus,
    FeedbackRecord,
    FeedbackType,
    normalize_text,
    utc_now_iso,
)
from core.prompt_manager import PromptManager

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "data" / "feedback" / "exports"

USER_EXPORT_ORIGIN = "user_opt_in_feedback"
USER_EXPORT_SPLIT = "new_feedback"
USER_EXPORT_PHASE = "personal_feedback"
DATASET_SCHEMA_VERSION = "cassandra-sft-jsonl-v1"

REQUIRED_RECORD_FIELDS: tuple[str, ...] = (
    "id",
    "origin",
    "split",
    "preference_phase",
    "messages",
)
EXPECTED_MESSAGE_ROLES: tuple[str, ...] = ("system", "user", "assistant")

MIN_MESSAGE_CHARS = 2
MAX_USER_CHARS = 4000
MAX_ASSISTANT_CHARS = 4000
MAX_TOTAL_RECORD_CHARS = 10000

PRIVACY_WARNING_NOTICE_ID: str = (
    "Peringatan konservatif tidak menjamin seluruh informasi pribadi terdeteksi "
    "atau terhapus. Harap tinjau manual setiap contoh sebelum mengekspor atau "
    "mengunggah dataset. CASSANDRA tidak pernah mengunggah file secara otomatis."
)


class DatasetBuilderError(RuntimeError):
    """Base exception for dataset building and export errors."""


class ExportConfirmationRequiredError(DatasetBuilderError):
    """Raised when export_dataset is called without explicit user confirmation."""


class NoEligibleExamplesError(DatasetBuilderError):
    """Raised when no valid approved examples remain to export."""


class DatasetValidationError(DatasetBuilderError, ValueError):
    """Raised when a generated dataset record fails schema validation."""


@dataclass(frozen=True)
class SensitiveFlag:
    """Advisory warning indicating possible personal or sensitive content."""

    code: str
    label_id: str


@dataclass(frozen=True)
class CandidateExample:
    """Validated training candidate prepared for user review prior to export."""

    record_id: str
    feedback_id: str
    user_message: str
    preferred_response: str
    preference_category: str
    feedback_type: str
    sensitive_flags: tuple[SensitiveFlag, ...]
    jsonl_record: dict[str, Any]

    @property
    def is_flagged(self) -> bool:
        return len(self.sensitive_flags) > 0


@dataclass(frozen=True)
class SkippedRecord:
    """Summary of an ineligible or excluded record (without logging raw text)."""

    feedback_id: str
    reason: str


@dataclass(frozen=True)
class ExportPreview:
    """Dry-run review summary produced before any file is written to disk."""

    candidates: tuple[CandidateExample, ...]
    skipped: tuple[SkippedRecord, ...]
    duplicate_count: int
    flagged_count: int
    excluded_count: int
    privacy_notice: str

    @property
    def selected_count(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True)
class ExportResult:
    """Metadata and file locations produced by a confirmed local JSONL export."""

    export_id: str
    timestamp: str
    record_count: int
    flagged_record_count: int
    excluded_count: int
    skipped_count: int
    dataset_sha256: str
    jsonl_path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    exported_feedback_ids: tuple[str, ...]


# Conservative PII / sensitive-content indicators (advisory ONLY, NOT guaranteed PII removal)
_SENSITIVE_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "email_address",
        "Kemungkinan alamat email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "phone_number",
        "Kemungkinan nomor telepon / WhatsApp",
        re.compile(r"(?<!\d)(?:\+62|62|08)\d{7,12}(?!\d)|(?<!\d)\d{3,4}[-\s]\d{3,4}[-\s]\d{3,5}(?!\d)"),
    ),
    (
        "id_or_account_number",
        "Kemungkinan NIK / nomor identitas / rekening",
        re.compile(r"(?<!\d)\d{10,20}(?!\d)"),
    ),
    (
        "address_hint",
        "Kemungkinan alamat rumah/lokasi spesifik",
        re.compile(r"\b(jl\.|jalan\s+[A-Z]|rt\s*\d+|rw\s*\d+|alamat\s+(saya|ku|rumah)|kode\s*pos)\b", re.IGNORECASE),
    ),
    (
        "personal_name_hint",
        "Kemungkinan nama lengkap / identitas diri",
        re.compile(r"\b(nama\s+(saya|lengkap|ku)\s+(adalah\s+)?[A-Za-z]+|namaku\s+[A-Za-z]+|nim\s*[:=]?\s*\d+)\b", re.IGNORECASE),
    ),
    (
        "institution_hint",
        "Kemungkinan nama instansi / kampus / tempat kerja / klinik",
        re.compile(r"\b(universitas\s+\w+|rsud\s+\w+|rumah\s+sakit\s+\w+|klinik\s+\w+|pt\.?\s+[A-Z]\w+)\b", re.IGNORECASE),
    ),
    (
        "sensitive_health_hint",
        "Kemungkinan informasi klinis/medis sensitif atau krisis",
        re.compile(
            r"\b(bunuh\s+diri|menyakiti\s+diri|melukai\s+diri|psikiater|resep\s+dokter"
            r"|antidepresan|obat\s+penenang|diagnos(a|is)\s+dokter)\b",
            re.IGNORECASE,
        ),
    ),
)


def scan_sensitive_indicators(
    user_message: str,
    preferred_response: str,
) -> tuple[SensitiveFlag, ...]:
    """Conservatively flag potential PII or sensitive content for manual review.

    NOTE: This heuristic NEVER guarantees detection or removal of personal data.
    """
    combined = f"{user_message}\n{preferred_response}"
    flags: list[SensitiveFlag] = []
    for code, label, pattern in _SENSITIVE_RULES:
        if pattern.search(combined):
            flags.append(SensitiveFlag(code=code, label_id=label))
    return tuple(flags)


def validate_jsonl_record(
    record: dict[str, Any],
    *,
    min_chars: int = MIN_MESSAGE_CHARS,
    max_user_chars: int = MAX_USER_CHARS,
    max_assistant_chars: int = MAX_ASSISTANT_CHARS,
    max_total_chars: int = MAX_TOTAL_RECORD_CHARS,
) -> list[str]:
    """Validate one JSONL record against CASSANDRA's Kaggle dataset schema."""
    errors: list[str] = []

    for field_name in REQUIRED_RECORD_FIELDS:
        if field_name not in record:
            errors.append(f"Missing required field: {field_name}")

    if record.get("origin") != USER_EXPORT_ORIGIN:
        errors.append(
            f"origin must be {USER_EXPORT_ORIGIN!r}, got {record.get('origin')!r}"
        )
    if record.get("origin") == "synthetic_pilot":
        errors.append("User feedback export must never be labeled 'synthetic_pilot'.")

    if record.get("split") != USER_EXPORT_SPLIT:
        errors.append(
            f"split must be {USER_EXPORT_SPLIT!r}, got {record.get('split')!r}"
        )
    if record.get("preference_phase") != USER_EXPORT_PHASE:
        errors.append(
            f"preference_phase must be {USER_EXPORT_PHASE!r}, "
            f"got {record.get('preference_phase')!r}"
        )

    rec_id = record.get("id")
    if not isinstance(rec_id, str) or not rec_id.strip():
        errors.append("id must be a non-empty string.")

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        errors.append("messages must be a list of 3 messages (system, user, assistant).")
        return errors

    total_chars = 0
    for idx, expected_role in enumerate(EXPECTED_MESSAGE_ROLES):
        msg = messages[idx]
        if not isinstance(msg, dict):
            errors.append(f"messages[{idx}] must be a dict.")
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role != expected_role:
            errors.append(
                f"messages[{idx}].role must be {expected_role!r}, got {role!r}"
            )
        if not isinstance(content, str) or not content.strip():
            errors.append(f"messages[{idx}].content must be a non-empty string.")
            continue

        content_len = len(content.strip())
        total_chars += content_len
        if expected_role == "user":
            if content_len < min_chars:
                errors.append("User message is too short for training export.")
            if content_len > max_user_chars:
                errors.append(
                    f"User message exceeds max length ({content_len} > {max_user_chars})."
                )
        elif expected_role == "assistant":
            if content_len < min_chars:
                errors.append("Assistant target is too short for training export.")
            if content_len > max_assistant_chars:
                errors.append(
                    f"Assistant target exceeds max length ({content_len} > {max_assistant_chars})."
                )

    if total_chars > max_total_chars:
        errors.append(
            f"Total record length exceeds limit ({total_chars} > {max_total_chars})."
        )

    return errors


def compute_sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class DatasetBuilder:
    """Builds validated, privacy-reviewed JSONL datasets from local SQLite feedback."""

    def __init__(
        self,
        store: ExperienceStore,
        *,
        default_export_dir: Optional[Path | str] = None,
        system_prompt: Optional[str] = None,
        max_user_chars: int = MAX_USER_CHARS,
        max_assistant_chars: int = MAX_ASSISTANT_CHARS,
        max_total_chars: int = MAX_TOTAL_RECORD_CHARS,
    ) -> None:
        self._store = store
        self._default_export_dir = (
            Path(default_export_dir)
            if default_export_dir is not None
            else DEFAULT_EXPORT_DIR
        )
        self._system_prompt = (
            system_prompt.strip()
            if system_prompt is not None and system_prompt.strip()
            else PromptManager().build_system_message()
        )
        self._max_user_chars = int(max_user_chars)
        self._max_assistant_chars = int(max_assistant_chars)
        self._max_total_chars = int(max_total_chars)

    @property
    def default_export_dir(self) -> Path:
        return self._default_export_dir

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def _check_record_eligibility(
        self,
        rec: FeedbackRecord,
        excluded_ids: set[str],
        include_previously_exported: bool,
    ) -> Optional[str]:
        """Return a skip reason string if ineligible, or None if eligible."""
        if rec.feedback_id in excluded_ids:
            return "excluded_by_user_review"
        if rec.exported_status == ExportStatus.EXCLUDED.value:
            return "marked_excluded"
        if (
            not include_previously_exported
            and rec.exported_status == ExportStatus.EXPORTED.value
        ):
            return "already_exported"
        if not rec.explicit_training_consent:
            return "missing_explicit_consent"
        if not rec.training_approved:
            return "not_training_approved"

        target = (rec.preferred_response or "").strip()
        user_text = (rec.user_message or "").strip()
        if not user_text:
            return "empty_user_message"
        if not target:
            return "empty_preferred_response"

        # Negative-only feedback must NEVER become an assistant target
        if rec.feedback_type == FeedbackType.NOT_HELPFUL.value and (
            normalize_text(target) == normalize_text(rec.assistant_response)
        ):
            return "negative_only_feedback_not_eligible"

        return None

    def build_export_preview(
        self,
        *,
        excluded_feedback_ids: Optional[Collection[str]] = None,
        include_previously_exported: bool = False,
    ) -> ExportPreview:
        """Build a dry-run preview of exportable examples without writing files."""
        excluded_set = {str(fid).strip() for fid in (excluded_feedback_ids or [])}
        all_records = list(reversed(self._store.list_feedback()))  # oldest -> newest

        candidates: list[CandidateExample] = []
        skipped: list[SkippedRecord] = []
        seen_pairs: set[tuple[str, str]] = set()
        duplicate_count = 0
        excluded_count = 0

        seq_index = 1
        for rec in all_records:
            reason = self._check_record_eligibility(
                rec, excluded_set, include_previously_exported
            )
            if reason is not None:
                if reason == "excluded_by_user_review":
                    excluded_count += 1
                skipped.append(SkippedRecord(feedback_id=rec.feedback_id, reason=reason))
                continue

            user_text = rec.user_message.strip()
            target_text = (rec.preferred_response or "").strip()

            pair_key = (normalize_text(user_text), normalize_text(target_text))
            if pair_key in seen_pairs:
                duplicate_count += 1
                skipped.append(
                    SkippedRecord(
                        feedback_id=rec.feedback_id, reason="duplicate_example"
                    )
                )
                continue

            record_id = f"user_fb_{seq_index:03d}"
            jsonl_record: dict[str, Any] = {
                "id": record_id,
                "origin": USER_EXPORT_ORIGIN,
                "split": USER_EXPORT_SPLIT,
                "preference_phase": USER_EXPORT_PHASE,
                "messages": [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": target_text},
                ],
            }

            validation_errors = validate_jsonl_record(
                jsonl_record,
                max_user_chars=self._max_user_chars,
                max_assistant_chars=self._max_assistant_chars,
                max_total_chars=self._max_total_chars,
            )
            if validation_errors:
                skipped.append(
                    SkippedRecord(
                        feedback_id=rec.feedback_id,
                        reason="validation_failed: " + "; ".join(validation_errors),
                    )
                )
                continue

            seen_pairs.add(pair_key)
            flags = scan_sensitive_indicators(user_text, target_text)
            candidates.append(
                CandidateExample(
                    record_id=record_id,
                    feedback_id=rec.feedback_id,
                    user_message=user_text,
                    preferred_response=target_text,
                    preference_category=rec.preference_category,
                    feedback_type=rec.feedback_type,
                    sensitive_flags=flags,
                    jsonl_record=jsonl_record,
                )
            )
            seq_index += 1

        flagged_count = sum(1 for c in candidates if c.is_flagged)
        return ExportPreview(
            candidates=tuple(candidates),
            skipped=tuple(skipped),
            duplicate_count=duplicate_count,
            flagged_count=flagged_count,
            excluded_count=excluded_count,
            privacy_notice=PRIVACY_WARNING_NOTICE_ID,
        )

    def export_dataset(
        self,
        *,
        output_dir: Optional[Path | str] = None,
        excluded_feedback_ids: Optional[Collection[str]] = None,
        confirmed: bool = False,
        include_previously_exported: bool = False,
        mark_as_exported: bool = True,
    ) -> ExportResult:
        """Write a confirmed local UTF-8 JSONL dataset + SHA-256 manifest.

        NEVER uploads files automatically and refuses to write unless
        ``confirmed=True`` is explicitly passed after user review.
        """
        if confirmed is not True:
            raise ExportConfirmationRequiredError(
                "Ekspor dataset dibatalkan: konfirmasi akhir pengguna wajib diberikan "
                "(confirmed=True) setelah meninjau contoh."
            )

        preview = self.build_export_preview(
            excluded_feedback_ids=excluded_feedback_ids,
            include_previously_exported=include_previously_exported,
        )
        if preview.selected_count == 0:
            raise NoEligibleExamplesError(
                "Tidak ada contoh pelatihan yang memenuhi syarat dan disetujui untuk diekspor."
            )

        target_dir = (
            Path(output_dir) if output_dir is not None else self._default_export_dir
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        export_id = str(uuid.uuid4())
        created_utc = utc_now_iso()
        file_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = export_id[:8]
        base_name = f"cassandra_feedback_{file_stamp}_{short_id}"

        jsonl_path = target_dir / f"{base_name}.jsonl"
        manifest_path = target_dir / f"{base_name}.manifest.json"

        # Serialize strictly as UTF-8 JSONL preserving Indonesian Unicode
        jsonl_lines: list[str] = []
        for candidate in preview.candidates:
            errors = validate_jsonl_record(
                candidate.jsonl_record,
                max_user_chars=self._max_user_chars,
                max_assistant_chars=self._max_assistant_chars,
                max_total_chars=self._max_total_chars,
            )
            if errors:
                raise DatasetValidationError(
                    f"Record {candidate.record_id} failed validation: {errors}"
                )
            jsonl_lines.append(
                json.dumps(candidate.jsonl_record, ensure_ascii=False)
            )

        jsonl_content = "\n".join(jsonl_lines) + "\n"
        jsonl_path.write_text(jsonl_content, encoding="utf-8", newline="\n")

        dataset_sha256 = compute_sha256_file(jsonl_path)
        exported_ids = tuple(c.feedback_id for c in preview.candidates)

        manifest: dict[str, Any] = {
            "export_id": export_id,
            "created_at_utc": created_utc,
            "schema_version": DATASET_SCHEMA_VERSION,
            "kaggle_schema_compatible": True,
            "auto_uploaded": False,
            "origin": USER_EXPORT_ORIGIN,
            "split": USER_EXPORT_SPLIT,
            "preference_phase": USER_EXPORT_PHASE,
            "encoding": "utf-8",
            "record_count": preview.selected_count,
            "flagged_record_count": preview.flagged_count,
            "excluded_count": preview.excluded_count,
            "duplicate_skipped_count": preview.duplicate_count,
            "total_skipped_count": len(preview.skipped),
            "dataset_filename": jsonl_path.name,
            "dataset_sha256": dataset_sha256,
            "source_feedback_ids": list(exported_ids),
            "privacy_notice": PRIVACY_WARNING_NOTICE_ID,
            "storage_security_note": (
                "Ekspor disimpan secara lokal. Database SQLite lokal tidak terenkripsi "
                "secara default; lindungi akun Windows dan enkripsi disk Anda."
            ),
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # Record export audit entry & mark records exported in local SQLite
        self._store.record_export(
            export_id=export_id,
            timestamp=created_utc,
            record_count=preview.selected_count,
            dataset_hash=dataset_sha256,
            output_path=str(jsonl_path),
            approval_status="approved",
        )
        if mark_as_exported:
            self._store.mark_feedback_exported(exported_ids)

        logger.info(
            "Exported local JSONL dataset id=%s records=%d sha256=%s path=%s",
            export_id,
            preview.selected_count,
            dataset_sha256[:12],
            jsonl_path.name,
        )

        return ExportResult(
            export_id=export_id,
            timestamp=created_utc,
            record_count=preview.selected_count,
            flagged_record_count=preview.flagged_count,
            excluded_count=preview.excluded_count,
            skipped_count=len(preview.skipped),
            dataset_sha256=dataset_sha256,
            jsonl_path=jsonl_path,
            manifest_path=manifest_path,
            manifest=manifest,
            exported_feedback_ids=exported_ids,
        )
