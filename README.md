# CASSANDRA

**Caring Assistant for Self-awareness, Support, Adaptation, Nurturing, Daily Reflection, and Autonomy**

> *"Your Personal AI Wellness Companion."*

CASSANDRA is a local-first Windows desktop companion for daily journaling, self-reflection, and emotional well-being, designed around genuine **continual learning** (updating trainable personal LoRA adapter weights from explicit user feedback rather than relying only on prompt history or memory retrieval).

> **Non-Clinical Boundary:** CASSANDRA is a personal wellness and self-reflection companion. It does not diagnose, treat, or replace licensed mental health professionals.

---

## Project Structure

Preserved from [`Folder Structure.txt`](Folder%20Structure.txt):

```text
CASSANDRA/
├── desktop/
│   ├── main.py                        # Entry point, system tray, QThread inference & feedback controller
│   ├── ui/
│   │   ├── floating_widget.py         # Frameless draggable floating bubble / panel
│   │   ├── chat_panel.py              # Indonesian dark-mode chat panel + explicit per-turn feedback controls
│   │   ├── feedback_dialog.py         # Correction dialog, preference manager, and privacy export review dialog
│   │   └── journal_panel.py           # Planned (future milestone)
│   └── assets/
├── core/
│   ├── model_loader.py                # Lazy single-instance Qwen3-0.6B + optional LoRA loader & safe fallback switching
│   ├── model_registry.py              # SQLite model/adapter registry, SHA-256 hashing, switch audit & JSON export
│   ├── model_monitor.py               # Metadata-only inference logging, time-filtered metrics & local CSV/JSON exports
│   ├── prompt_manager.py              # Indonesian system prompt, Qwen3 non-thinking template, 2048-tok bound
│   ├── safety.py                      # Non-clinical boundaries, post-output checks, conservative crisis response
│   └── inference.py                   # Thread-safe local generation with request_id & fail-safe monitoring
├── docs/
│   └── M4_MODEL_MONITORING.md         # M4 schema, adapter config, dashboard guide, export & privacy boundaries
├── continual_learning/
│   ├── experience_store.py            # Local SQLite store (data/cassandra.db) with migrations & transactions
│   ├── feedback_collector.py          # Explicit opt-in feedback, correction, preference & approval policy
│   └── dataset_builder.py             # Kaggle-compatible UTF-8 JSONL builder, sensitive flags, SHA-256 & manifest
├── data/                              # Local private user data (gitignored; never auto-uploaded)
│   ├── journal/
│   ├── feedback/                      # Local reviewed JSONL exports under data/feedback/exports/
│   └── evaluations/                   # Synthetic baseline dataset & Milestone 2 baseline report
├── kaggle/                            # Planned: Kaggle T4 LoRA training, evaluation, adapter export
├── models/                            # Local base/adapter directories
│   ├── base/
│   └── adapters/
├── tests/                             # Automated test suite (47 tests)
├── configs/
│   └── app_config.json                # Window, model, inference, and drive-D cache paths
├── requirements.txt
└── README.md
```

---

## Current Status

### Milestone 1 — Desktop Floating Prototype (Done)
- Frameless, draggable, always-on-top PySide6 dark-mode floating window with compact bubble / expanded panel modes, system tray integration, and window shortcuts (`Esc`, `Ctrl+Shift+C`, `Ctrl+T`, `Ctrl+Q`).

### Milestone 2 — Local Intelligence & Non-Blocking Chat (Done)
- Local `Qwen/Qwen3-0.6B` FP16 CUDA inference (`torch==2.11.0+cu128`, `transformers==5.24.1`, `enable_thinking=False`) with lazy loading, single-instance locking, background `QThread` execution, and clean VRAM unload (`1315.32 MiB` peak VRAM on RTX 3050 6 GB, `8.12 MiB` after unload).
- Fixed non-clinical safety layer ([core/safety.py](core/safety.py)) and 12-case synthetic Indonesian baseline report ([data/evaluations/milestone2_baseline_report.md](data/evaluations/milestone2_baseline_report.md)).

### Milestone 3 — Explicit Feedback, Experience Store & Dataset Builder (Done)
- **Local SQLite Experience Store ([continual_learning/experience_store.py](continual_learning/experience_store.py)):** Persists ONLY user-submitted feedback (`feedback_records`), explicit preferences (`user_preferences`), and export audit history (`dataset_exports`) in `data/cassandra.db` using Python's built-in `sqlite3` with parameterized SQL and atomic transactions. Ordinary chat turns are never silently persisted.
- **Explicit Feedback UI ([desktop/ui/chat_panel.py](desktop/ui/chat_panel.py), [desktop/ui/feedback_dialog.py](desktop/ui/feedback_dialog.py)):** Per-message controls (`Membantu`, `Kurang membantu`, `Koreksi`, `Simpan contoh belajar`), explicit preference management, full record review/edit/reject/delete/wipe-all controls. Negative-only feedback is never exported as an SFT target.
- **Privacy-Reviewed JSONL Exporter ([continual_learning/dataset_builder.py](continual_learning/dataset_builder.py)):** Exports confirmed local UTF-8 JSONL datasets structurally compatible with CASSANDRA's Kaggle schema (`origin="user_opt_in_feedback"`, `split="new_feedback"`, `preference_phase="personal_feedback"`), alongside conservative sensitive-info review warnings, SHA-256 hash, and `.manifest.json` under `data/feedback/exports/`. No files are ever uploaded automatically.

> **Local Storage Security Note:** `data/cassandra.db` is a standard local SQLite database and is **not encrypted at rest by default**. Protect your Windows user account with a strong password/PIN and enable disk encryption (such as BitLocker). Conservative sensitive-information warnings before export do not guarantee complete PII detection—always review candidate examples manually.

### Milestone 4 — Personal Local Alpha & Model Monitoring (Done)
- **Model Registry ([core/model_registry.py](core/model_registry.py)):** Tracks base (`base-qwen3-0.6b`) and configurable experimental LoRA candidates (`m1-bootstrap-lora`, `m2a-naive-lora`, `m2b-replay-lora`) inside `data/cassandra.db` with deterministic adapter SHA-256 hashing and switch audit history. Base `Qwen3-0.6B` remains the stable default/fallback.
- **Privacy-First Model Monitoring ([core/model_monitor.py](core/model_monitor.py)):** Logs metadata-only inference telemetry (`request_id`, `model_id`, `latency_ms`, `tokens/sec`, `VRAM`, `RAM`, `error_type`) without storing raw prompts/responses/journals, links explicit user feedback to `(request_id, model_id)`, and exposes local metadata exports (Inference CSV, Registry JSON, Feedback Summary CSV) under `data/monitoring/`.
- **Monitoring Dashboard & Safe Model Switching ([desktop/ui/monitoring_dialog.py](desktop/ui/monitoring_dialog.py)):** Dark-mode dashboard with 4 time-window filters (`24h`, `7d`, `30d`, `All time`), separate transparent metrics (no composite quality score), single-model VRAM unload-before-switch with automatic fallback on adapter errors. See [docs/M4_MODEL_MONITORING.md](docs/M4_MODEL_MONITORING.md).

### Not Yet Implemented (Planned for Future Milestones)
- Automated Kaggle ingestion of user-exported JSONL and multi-session continual learning adapter evaluation loop.

---

## Local Setup (Drive `D:` Convention)

Follows `D:\Experiment Area\STRUKTUR_DIREKTORI.txt` so virtual environments, pip caches, and Hugging Face weights stay on drive `D:`:

```powershell
cd "D:\Experiment Area\Project\CASSANDRA"
& "D:\Experiment Area\sdks\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\pip.exe install --cache-dir "D:\Experiment Area\cache\pip" -r requirements.txt
```

## Running CASSANDRA

```powershell
cd "D:\Experiment Area\Project\CASSANDRA"
.\.venv\Scripts\python.exe -m desktop.main
```

Optional flags:
- `--start-compact` — launch directly in compact floating bubble mode
- `--no-tray` — launch without system tray icon
- `--smoke-prompt "<pesan>"` — run a single synthetic end-to-end live GUI inference smoke test and exit cleanly
- `--auto-close-ms 1500` — launch and exit automatically after 1.5s
- `--verbose` — enable debug logs

## Running Tests

```powershell
cd "D:\Experiment Area\Project\CASSANDRA"
.\.venv\Scripts\python.exe -m pytest -v
```
