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
│   ├── main.py                      # Entry point, system tray, non-blocking QThread controller
│   ├── ui/
│   │   ├── floating_widget.py       # Frameless draggable floating bubble / panel
│   │   ├── chat_panel.py            # Indonesian dark-mode chat panel (Enter / Shift+Enter)
│   │   └── journal_panel.py         # Planned (future milestone)
│   └── assets/
├── core/
│   ├── model_loader.py              # Lazy single-instance Qwen3-0.6B CUDA FP16 loader & unload
│   ├── prompt_manager.py            # Indonesian system prompt, Qwen3 non-thinking template, 2048-tok bound
│   ├── safety.py                    # Non-clinical boundaries, post-output checks, conservative crisis response
│   └── inference.py                 # Thread-safe local generation + latency/VRAM metrics
├── continual_learning/              # Planned (Milestone 3/4)
├── data/                            # Local private user data (never auto-uploaded)
│   ├── journal/
│   ├── feedback/
│   └── evaluations/                 # Synthetic baseline dataset & Milestone 2 baseline report
├── kaggle/                          # Planned (Kaggle T4 LoRA training & evaluation)
├── models/                          # Local base/adapter directories
│   ├── base/
│   └── adapters/
├── tests/                           # Automated test suite (33 tests)
├── configs/
│   └── app_config.json              # Window, model, inference, and drive-D cache paths
├── requirements.txt
└── README.md
```

---

## Current Status — Milestone 2 (Local Intelligence & Non-Blocking Chat)

Implemented & Verified on **Windows 11 + NVIDIA GeForce RTX 3050 6GB Laptop GPU**:
- **Milestone 1 preserved:** Frameless floating window, compact/expanded transitions, drag, always-on-top, minimize/close, system tray, shortcuts (`Esc`, `Ctrl+Shift+C`, `Ctrl+T`, `Ctrl+Q`).
- **Local CUDA inference (`Qwen/Qwen3-0.6B`, FP16, `enable_thinking=False`):**
  - PyTorch `2.11.0+cu128` (CUDA `12.8`), Transformers `5.24.1`, Hugging Face cache on drive `D:` (`D:\Experiment Area\cache\huggingface`).
  - Strictly lazy loading (loads on first user message or explicit tray action `"Muat Model Lokal"`), single-instance lock, explicit `"Lepas Model (Bebaskan VRAM)"` tray action, and automatic unload on app exit.
  - Measured FP16 peak VRAM: **`1315.32 MiB`** / `6143.50 MiB`; average baseline latency: **`4.84 s`** (`19.26 tok/s`); allocated VRAM drops to **`8.12 MiB`** after unload.
- **Non-blocking Qt threading:** Dedicated `QThread` + `InferenceWorker` keeps the floating UI responsive during model load and generation, gates inputs while busy, handles CUDA OOM gracefully, and shuts down cleanly even mid-generation.
- **Indonesian chat interface & fixed safety layer:** Natural Indonesian UI, Enter-to-send / Shift+Enter newline, user & assistant bubbles with auto-scroll, non-clinical boundary enforcement, and conservative Indonesian crisis-response guidance (`112` / `119`).

Not yet implemented (planned for Milestone 3+):
- SQLite journal/feedback database & Feedback Collector UI
- Dataset Builder & Replay Buffer
- Kaggle LoRA fine-tuning, evaluation harness, and local versioned Adapter Manager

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
