# CASSANDRA — Milestone 4: Personal Local Alpha & Model Monitoring

Dokumen ini menjelaskan arsitektur, skema database, konfigurasi adapter, panduan membaca dashboard monitoring, ekspor metadata lokal, serta batasan keamanan & privasi pada CASSANDRA M4.

> **Penting (Batasan Non-Klinis):** CASSANDRA adalah pendamping refleksi diri dan kesejahteraan emosional **non-klinis** untuk penggunaan lokal pribadi. Model dasar (`Qwen/Qwen3-0.6B`) maupun kandidat adapter eksperimental (`M1`, `M2-A`, `M2-B`) **belum tervalidasi dan tidak aman untuk penggunaan klinis, diagnosis, atau terapi medis**.

---

## 1. Skema Database (`data/cassandra.db`)

Milestone 4 menggunakan database SQLite tunggal yang sama dengan M3 (`data/cassandra.db`) melalui migrasi **non-destruktif** (`monitoring_schema_migrations` v1) sehingga data `feedback_records`, `user_preferences`, dan `dataset_exports` yang sudah ada tidak dihapus atau di-reset.

### Perubahan Non-Destruktif pada `feedback_records`
Ditambahkan dua kolom opsional (nullable) menggunakan `ALTER TABLE`:
- `request_id TEXT` — UUID dari request inference yang menghasilkan respons.
- `model_id TEXT` — ID model/adapter pada `model_registry` yang menghasilkan respons.
- Indeks: `idx_feedback_request_model (model_id, request_id)`.

### Tabel Baru

#### A. `model_registry`
Menyimpan seluruh versi model dasar dan kandidat LoRA adapter:
| Kolom | Tipe | Keterangan |
| :--- | :--- | :--- |
| `model_id` | `TEXT PRIMARY KEY` | Pengenal unik versi model (mis. `base-qwen3-0.6b`, `m2a-naive-lora`) |
| `display_name` | `TEXT NOT NULL` | Nama tampilan di UI |
| `base_model` | `TEXT NOT NULL` | ID model dasar Hugging Face (`Qwen/Qwen3-0.6B`) |
| `base_model_revision` | `TEXT` | Snapshot / revision hash base model (opsional) |
| `adapter_path` | `TEXT` | Path lokal relatif/absolut ke folder adapter LoRA (`NULL` untuk base model) |
| `adapter_sha256` | `TEXT` | Hash SHA-256 deterministik dari file adapter lokal (jika file ada) |
| `training_stage` | `TEXT NOT NULL` | Tahap eksperimen (`base`, `bootstrap_lora`, `naive_lora`, `replay_lora`) |
| `parent_model_id` | `TEXT` | Garis keturunan model induk (`m2a-naive-lora` -> `m1-bootstrap-lora` -> `base-qwen3-0.6b`) |
| `registration_timestamp` | `TEXT NOT NULL` | Waktu registrasi UTC ISO-8601 |
| `evaluation_report_path` | `TEXT` | Path laporan evaluasi terkait (opsional) |
| `active_status` | `INTEGER NOT NULL` | `1` untuk model aktif saat ini (hanya satu baris yang bernilai `1`) |
| `notes` | `TEXT NOT NULL` | Catatan eksperimen & batasan model |

#### B. `inference_logs` (Metadata-Only)
Secara struktural **tidak memiliki kolom** untuk isi jurnal, prompt mentah, atau respons mentah:
- `request_id` (`TEXT PRIMARY KEY`, UUID4)
- `timestamp` (`TEXT NOT NULL`, UTC ISO-8601)
- `model_id` (`TEXT NOT NULL`)
- `adapter_sha256` (`TEXT`)
- `prompt_version` (`TEXT NOT NULL`)
- `safety_policy_version` (`TEXT NOT NULL`)
- `device` (`TEXT NOT NULL` — `cuda:0`, `cpu`, atau `safety_local`)
- `inference_status` (`TEXT NOT NULL` — `success`, `safety_intercepted`, `error`, `cancelled`)
- `latency_ms` (`REAL NOT NULL`)
- `input_tokens` (`INTEGER NOT NULL`)
- `output_tokens` (`INTEGER NOT NULL`)
- `tokens_per_second` (`REAL`)
- `peak_vram_mb` (`REAL`, `NULL` jika CUDA tidak tersedia)
- `available_system_ram_mb` (`REAL`)
- `error_type` (`TEXT`, nama kelas error saja jika gagal)

#### C. `model_switch_events`
Audit perpindahan model dan pemulihan fallback otomatis:
- `event_id` (`TEXT PRIMARY KEY`), `timestamp`, `from_model_id`, `to_model_id`, `status` (`switched` / `fallback` / `failed`), `reason`.

---

## 2. Konfigurasi Adapter & Model Switching

Seluruh model dan adapter dikonfigurasi secara terpusat di `configs/app_config.json` di bawah blok `"model_registry"` (tanpa hardcode path tersebar di kode):

```json
"model_registry": {
  "default_active_model_id": "base-qwen3-0.6b",
  "fallback_model_id": "base-qwen3-0.6b",
  "min_free_ram_mb": 512,
  "min_free_vram_mb": 1600,
  "registered_models": [
    { "model_id": "base-qwen3-0.6b", "adapter_path": null, "training_stage": "base" },
    { "model_id": "m1-bootstrap-lora", "adapter_path": "models/adapters/m1_bootstrap", "training_stage": "bootstrap_lora" },
    { "model_id": "m2a-naive-lora", "adapter_path": "models/adapters/m2a_naive", "training_stage": "naive_lora" },
    { "model_id": "m2b-replay-lora", "adapter_path": "models/adapters/m2b_replay", "training_stage": "replay_lora" }
  ]
}
```

### Cara Menggunakan Kandidat LoRA Adapter Secara Lokal (Opsional)
1. Tempatkan hasil ekspor adapter dari Kaggle (mis. `adapter_config.json` + `adapter_model.safetensors`) ke folder yang sesuai, misalnya `models/adapters/m2a_naive/`.
2. Pasang `peft` ke `.venv` proyek dengan cache di drive `D:`:
   ```powershell
   cd "D:\Experiment Area\Project\CASSANDRA"
   .\.venv\Scripts\pip.exe install --cache-dir "D:\Experiment Area\cache\pip" peft
   ```
3. Buka **Model Monitoring** (tombol `Monitoring` di footer chat atau menu system tray `Model Monitoring`), pilih kandidat model, lalu klik **Ganti & Muat Model**.

### Jaminan Keamanan Memori & Fallback (RTX 3050 6 GB / RAM 12 GB)
- **Single-model VRAM guard:** Sebelum memuat model baru, `ModelLoader.switch_model()` selalu memanggil `unload()` lebih dulu untuk membebaskan VRAM model lama. Model `M1`, `M2-A`, dan `M2-B` tidak pernah dimuat bersamaan.
- **Pemeriksaan headroom RAM/VRAM:** Mengecek ketersediaan RAM & VRAM sebelum memuat bobot baru.
- **Fallback otomatis:** Jika folder adapter belum tersedia, `peft` belum terpasang, file rusak, atau terjadi OOM/error CUDA, aplikasi **tidak crash** — memori dibersihkan, status fallback dicatat ke `model_switch_events`, pengguna diberi notifikasi, dan model kembali otomatis ke model stabil sebelumnya (`base-qwen3-0.6b`).

---

## 3. Cara Membaca Dashboard Model Monitoring

Akses dashboard lewat tombol **`Monitoring`** di footer panel chat atau menu system tray **`Model Monitoring`**.

Gunakan filter rentang waktu di kanan atas (`Last 24 hours`, `Last 7 days`, `Last 30 days`, `All time`). Semua metrik ditampilkan **secara terpisah** (tanpa angka gabungan "model quality score"):

1. **Model Aktif & Versi Adapter:** Menampilkan `display_name`, `model_id`, `training_stage`, `base_model`, path adapter, serta SHA-256 adapter jika tersedia.
2. **Status Loader:** `UNLOADED` (lazy), `LOADING`, `READY`, atau `ERROR` beserta pesan error terakhir.
3. **Total Inference:** Jumlah seluruh request inference (termasuk yang dicegat safety layer maupun error).
4. **Sukses / Error:** Jumlah inference berhasil dibanding jumlah error.
5. **Rata-rata Latensi:** Rata-rata durasi inference sukses (ms).
6. **Rata-rata Token/dtk:** Kecepatan generasi rata-rata untuk inference yang menggunakan LLM lokal.
7. **GPU VRAM (Alokasi / Bebas):** Penggunaan VRAM aktual saat ini, atau `"CUDA tidak tersedia"` jika berjalan tanpa CUDA.
8. **RAM Sistem Tersedia:** Memori RAM bebas dibandingkan total RAM sistem.
9. **Feedback Eksplisit (`+ / -`):** Jumlah feedback positif (`helpful` + `learning_example`) dan negatif (`not_helpful` + `correction`) yang benar-benar diberikan pengguna secara eksplisit.
10. **Persentase Feedback Positif (dengan Denominator):** Contoh `75.0% (3/4)`. Angka ini **hanya** berdasarkan interaksi yang diberi feedback eksplisit (bukan seluruh percakapan) dan **bukan** ukuran efektivitas klinis.
11. **Aktivitas Inference Terakhir:** Tabel metadata request terbaru (`timestamp`, `request_id`, `model_id`, `status`, `latency`, `tok/s`, `device/error`).
12. **Riwayat Model & Perpindahan Model:** Daftar model yang pernah dipakai serta log switch/fallback.

---

## 4. Cara Ekspor Data Monitoring (Lokal)

Dari bagian bawah dashboard **Model Monitoring**, tersedia 3 tombol ekspor ke folder lokal `data/monitoring/` (sudah dikecualikan dari Git melalui `.gitignore`):

1. **Ekspor Inference CSV (`inference_metrics_<timestamp>.csv`):** Metrik teknis per `request_id` (latensi, token, VRAM/RAM, status, error_type).
2. **Ekspor Model Registry JSON (`model_registry_<timestamp>.json`):** Daftar model/adapter terdaftar, SHA-256, dan riwayat perpindahan model.
3. **Ekspor Feedback Summary CSV (`feedback_summary_<timestamp>.csv`):** Ringkasan agregat jumlah feedback per `model_id`, `feedback_type`, dan `preference_category`.

Ketiga ekspor tersebut **tidak menyertakan isi percakapan atau jurnal mentah** dan **tidak pernah diunggah otomatis** ke Kaggle atau layanan eksternal mana pun.

---

## 5. Batasan Keamanan & Privasi

- **Default metadata-only (`privacy_mode: true`):** Logging monitoring hanya menyimpan metadata teknis; tidak pernah mencatat isi jurnal, prompt mentah, atau respons mentah secara otomatis.
- **Fail-safe logging:** Kegagalan penulisan log SQLite dicatat sebagai warning non-fatal dan tidak pernah menggagalkan proses chat inference.
- **Safety layer tetap aktif:** Pre-generation screening (krisis, permintaan berbahaya, pertanyaan klinis) dan post-generation validation di `core/safety.py` berjalan sebelum dan sesudah inference terlepas dari model/adapter mana yang dipilih.
- **Zero telemetry / zero external API:** Semua inferensi, penyimpanan SQLite, monitoring, dan ekspor berlangsung 100% lokal.
- **Catatan penyimpanan SQLite:** `data/cassandra.db` tidak terenkripsi secara default; pastikan akun Windows terlindungi kata sandi/PIN dan enkripsi disk (mis. BitLocker) aktif.
