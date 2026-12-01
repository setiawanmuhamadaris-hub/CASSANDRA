"""SQLite-backed Model Registry for CASSANDRA (Milestone 4).

Tracks base models and experimental LoRA adapter versions (M1, M2-A, M2-B, etc.)
inside the existing local SQLite database (``data/cassandra.db``), computes
deterministic SHA-256 hashes for local adapter artifacts, manages the single
active model flag, audits switch/fallback events, and supports local JSON export.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from continual_learning.experience_store import (
    DEFAULT_DB_PATH,
    ExperienceStore,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MONITORING_EXPORT_DIR = PROJECT_ROOT / "data" / "monitoring"

VALID_SWITCH_STATUSES: frozenset[str] = frozenset({"switched", "fallback", "failed"})
_IGNORED_HASH_FILES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db", ".gitkeep"})


@dataclass(frozen=True)
class ModelVersion:
    """Registered base model or LoRA adapter version metadata."""

    model_id: str
    display_name: str
    base_model: str
    base_model_revision: Optional[str]
    adapter_path: Optional[str]
    adapter_sha256: Optional[str]
    training_stage: str
    parent_model_id: Optional[str]
    registration_timestamp: str
    evaluation_report_path: Optional[str]
    active_status: bool
    notes: str


@dataclass(frozen=True)
class ModelSwitchEvent:
    """Audit record of a model switch, fallback, or switch failure."""

    event_id: str
    timestamp: str
    from_model_id: Optional[str]
    to_model_id: str
    status: str
    reason: str


def resolve_local_path(
    raw_path: Optional[str | Path],
    project_root: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve an optional relative path against project_root cleanly."""
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    p = Path(text)
    if p.is_absolute():
        return p
    root = project_root or PROJECT_ROOT
    return root / p


def compute_adapter_sha256(
    adapter_path: Optional[str | Path],
    project_root: Optional[Path] = None,
) -> Optional[str]:
    """Compute a deterministic SHA-256 fingerprint for a local adapter file/dir.

    Returns ``None`` if no adapter path is configured or the path does not exist yet.
    """
    resolved = resolve_local_path(adapter_path, project_root=project_root)
    if resolved is None or not resolved.exists():
        return None

    hasher = hashlib.sha256()
    if resolved.is_file():
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    if resolved.is_dir():
        files = sorted(
            p
            for p in resolved.rglob("*")
            if p.is_file()
            and p.name not in _IGNORED_HASH_FILES
            and "__pycache__" not in p.parts
        )
        if not files:
            return None
        for file_path in files:
            rel = file_path.relative_to(resolved).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            with file_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    hasher.update(chunk)
            hasher.update(b"\x00")
        return hasher.hexdigest()

    return None


def resolve_adapter_availability(
    version: ModelVersion,
    project_root: Optional[Path] = None,
) -> tuple[bool, str]:
    """Check whether a registered model's local adapter files are present."""
    if not version.adapter_path:
        return True, "Base model (tanpa adapter LoRA)"
    resolved = resolve_local_path(version.adapter_path, project_root=project_root)
    if resolved is None or not resolved.exists():
        return False, f"Adapter belum ditemukan di {version.adapter_path}"
    if resolved.is_file():
        return True, "File adapter lokal ditemukan"
    files = [
        p
        for p in resolved.iterdir()
        if p.is_file() and p.name not in _IGNORED_HASH_FILES
    ]
    if not files:
        return False, f"Folder adapter kosong: {version.adapter_path}"
    return True, f"Adapter lokal tersedia ({len(files)} file)"


class ModelRegistry:
    """Manages registered base & LoRA model versions in ``data/cassandra.db``."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._project_root = project_root or PROJECT_ROOT
        # Reuse ExperienceStore's single unified non-destructive schema setup
        ExperienceStore(db_path=self._db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def project_root(self) -> Path:
        return self._project_root

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> ModelVersion:
        return ModelVersion(
            model_id=str(row["model_id"]),
            display_name=str(row["display_name"]),
            base_model=str(row["base_model"]),
            base_model_revision=(
                str(row["base_model_revision"])
                if row["base_model_revision"] is not None
                else None
            ),
            adapter_path=(
                str(row["adapter_path"]) if row["adapter_path"] is not None else None
            ),
            adapter_sha256=(
                str(row["adapter_sha256"])
                if row["adapter_sha256"] is not None
                else None
            ),
            training_stage=str(row["training_stage"]),
            parent_model_id=(
                str(row["parent_model_id"])
                if row["parent_model_id"] is not None
                else None
            ),
            registration_timestamp=str(row["registration_timestamp"]),
            evaluation_report_path=(
                str(row["evaluation_report_path"])
                if row["evaluation_report_path"] is not None
                else None
            ),
            active_status=bool(row["active_status"]),
            notes=str(row["notes"] or ""),
        )

    @staticmethod
    def _row_to_switch_event(row: sqlite3.Row) -> ModelSwitchEvent:
        return ModelSwitchEvent(
            event_id=str(row["event_id"]),
            timestamp=str(row["timestamp"]),
            from_model_id=(
                str(row["from_model_id"])
                if row["from_model_id"] is not None
                else None
            ),
            to_model_id=str(row["to_model_id"]),
            status=str(row["status"]),
            reason=str(row["reason"] or ""),
        )

    def register_model(
        self,
        *,
        model_id: str,
        display_name: str,
        base_model: str,
        base_model_revision: Optional[str] = None,
        adapter_path: Optional[str | Path] = None,
        adapter_sha256: Optional[str] = None,
        training_stage: str = "base",
        parent_model_id: Optional[str] = None,
        evaluation_report_path: Optional[str | Path] = None,
        notes: str = "",
        set_active: bool = False,
        registration_timestamp: Optional[str] = None,
    ) -> ModelVersion:
        """Register or update a model/adapter entry in ``model_registry``."""
        clean_id = (model_id or "").strip()
        clean_name = (display_name or "").strip() or clean_id
        clean_base = (base_model or "").strip()
        if not clean_id:
            raise ValueError("model_id must not be empty.")
        if not clean_base:
            raise ValueError("base_model must not be empty.")

        clean_rev = (base_model_revision or "").strip() or None
        clean_adapter = str(adapter_path).strip() if adapter_path is not None else ""
        clean_adapter_val: Optional[str] = clean_adapter or None
        clean_stage = (training_stage or "base").strip() or "base"
        clean_parent = (parent_model_id or "").strip() or None
        clean_eval = (
            str(evaluation_report_path).strip()
            if evaluation_report_path is not None
            else ""
        )
        clean_eval_val: Optional[str] = clean_eval or None
        clean_notes = (notes or "").strip()

        computed_sha = (adapter_sha256 or "").strip() or compute_adapter_sha256(
            clean_adapter_val, project_root=self._project_root
        )
        ts = (registration_timestamp or "").strip() or utc_now_iso()

        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT active_status, registration_timestamp FROM model_registry WHERE model_id = ?",
                (clean_id,),
            ).fetchone()

            if set_active:
                conn.execute("UPDATE model_registry SET active_status = 0")
                active_int = 1
            elif existing is not None:
                active_int = int(existing["active_status"])
            else:
                active_int = 0

            if existing is not None:
                conn.execute(
                    """
                    UPDATE model_registry
                    SET display_name = ?,
                        base_model = ?,
                        base_model_revision = ?,
                        adapter_path = ?,
                        adapter_sha256 = ?,
                        training_stage = ?,
                        parent_model_id = ?,
                        evaluation_report_path = ?,
                        active_status = ?,
                        notes = ?
                    WHERE model_id = ?
                    """,
                    (
                        clean_name,
                        clean_base,
                        clean_rev,
                        clean_adapter_val,
                        computed_sha,
                        clean_stage,
                        clean_parent,
                        clean_eval_val,
                        active_int,
                        clean_notes,
                        clean_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO model_registry (
                        model_id,
                        display_name,
                        base_model,
                        base_model_revision,
                        adapter_path,
                        adapter_sha256,
                        training_stage,
                        parent_model_id,
                        registration_timestamp,
                        evaluation_report_path,
                        active_status,
                        notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_id,
                        clean_name,
                        clean_base,
                        clean_rev,
                        clean_adapter_val,
                        computed_sha,
                        clean_stage,
                        clean_parent,
                        ts,
                        clean_eval_val,
                        active_int,
                        clean_notes,
                    ),
                )

            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (clean_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_model(row)

    def sync_from_config(
        self,
        config: Optional[dict[str, Any]],
    ) -> list[ModelVersion]:
        """Synchronize configured models into SQLite without resetting active choice."""
        cfg = config or {}
        reg_cfg = cfg.get("model_registry", {})
        entries = reg_cfg.get("registered_models") or []

        if not entries:
            base_id = str(cfg.get("model", {}).get("model_id", "Qwen/Qwen3-0.6B"))
            self.register_model(
                model_id="base-qwen3-0.6b",
                display_name=f"Base — {base_id}",
                base_model=base_id,
                training_stage="base",
                notes="Baseline model default.",
            )
        else:
            for item in entries:
                if not isinstance(item, dict) or not item.get("model_id"):
                    continue
                self.register_model(
                    model_id=str(item["model_id"]),
                    display_name=str(item.get("display_name") or item["model_id"]),
                    base_model=str(
                        item.get("base_model")
                        or cfg.get("model", {}).get("model_id", "Qwen/Qwen3-0.6B")
                    ),
                    base_model_revision=item.get("base_model_revision"),
                    adapter_path=item.get("adapter_path"),
                    adapter_sha256=item.get("adapter_sha256"),
                    training_stage=str(item.get("training_stage", "base")),
                    parent_model_id=item.get("parent_model_id"),
                    evaluation_report_path=item.get("evaluation_report_path"),
                    notes=str(item.get("notes", "")),
                    set_active=False,
                )

        # Ensure exactly one stable active model if none is active yet
        if self.get_active_model() is None:
            default_id = str(
                reg_cfg.get("default_active_model_id")
                or reg_cfg.get("fallback_model_id")
                or "base-qwen3-0.6b"
            )
            if self.get_model(default_id) is not None:
                self.set_active_model(default_id)
            else:
                models = self.list_models()
                if models:
                    self.set_active_model(models[0].model_id)

        return self.list_models()

    def get_model(self, model_id: str) -> Optional[ModelVersion]:
        """Look up one registered model version by model_id."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            return self._row_to_model(row) if row is not None else None

    def list_models(self) -> list[ModelVersion]:
        """List all registered models (active first, then registration order)."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_registry
                ORDER BY active_status DESC, registration_timestamp ASC, model_id ASC
                """
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_active_model(self) -> Optional[ModelVersion]:
        """Return the currently active model version, if any."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE active_status = 1 LIMIT 1"
            ).fetchone()
            return self._row_to_model(row) if row is not None else None

    def set_active_model(self, model_id: str) -> ModelVersion:
        """Atomically mark exactly one registered model as active."""
        with self._transaction() as conn:
            exists = conn.execute(
                "SELECT model_id FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            if exists is None:
                raise ValueError(f"Model '{model_id}' is not registered.")
            conn.execute("UPDATE model_registry SET active_status = 0")
            conn.execute(
                "UPDATE model_registry SET active_status = 1 WHERE model_id = ?",
                (model_id,),
            )
            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_model(row)

    def get_fallback_model(
        self, config: Optional[dict[str, Any]] = None
    ) -> Optional[ModelVersion]:
        """Return the configured stable fallback model version."""
        cfg = config or {}
        fallback_id = str(
            cfg.get("model_registry", {}).get("fallback_model_id", "base-qwen3-0.6b")
        )
        found = self.get_model(fallback_id)
        if found is not None:
            return found
        for m in self.list_models():
            if not m.adapter_path:
                return m
        models = self.list_models()
        return models[0] if models else None

    def record_switch_event(
        self,
        *,
        from_model_id: Optional[str],
        to_model_id: str,
        status: str,
        reason: str = "",
    ) -> ModelSwitchEvent:
        """Persist an audit record for a model switch or fallback event."""
        clean_status = (status or "").strip().lower()
        if clean_status not in VALID_SWITCH_STATUSES:
            raise ValueError(f"Unsupported switch status: {status!r}")
        ev_id = str(uuid.uuid4())
        ts = utc_now_iso()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO model_switch_events (
                    event_id,
                    timestamp,
                    from_model_id,
                    to_model_id,
                    status,
                    reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ev_id,
                    ts,
                    (from_model_id or "").strip() or None,
                    to_model_id.strip(),
                    clean_status,
                    (reason or "").strip(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM model_switch_events WHERE event_id = ?",
                (ev_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_switch_event(row)

    def list_switch_events(self, limit: int = 50) -> list[ModelSwitchEvent]:
        """List recent model switch and fallback events newest first."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_switch_events
                ORDER BY timestamp DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_switch_event(r) for r in rows]

    def export_registry_json(
        self,
        output_path: Optional[Path | str] = None,
    ) -> Path:
        """Export model registry metadata and switch history to local JSON."""
        target = (
            Path(output_path)
            if output_path is not None
            else DEFAULT_MONITORING_EXPORT_DIR / "cassandra_model_registry.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        models = [asdict(m) for m in self.list_models()]
        switches = [asdict(ev) for ev in self.list_switch_events(limit=100)]
        payload = {
            "exported_at_utc": utc_now_iso(),
            "auto_uploaded": False,
            "contains_raw_conversations": False,
            "model_count": len(models),
            "models": models,
            "recent_switch_events": switches,
        }
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.info("Exported model registry JSON (%d models) to %s", len(models), target.name)
        return target
