# Dokumentasi Backend — Urban Density Monitor

Backend FastAPI untuk memantau kepadatan lalu lintas/orang dari CCTV secara
real-time menggunakan **YOLO11s + ByteTrack**, menyimpan statistik ke
**Supabase (PostgreSQL)**, dan mengklasifikasikan kepadatan dengan
**KMeans** yang dilatih ulang otomatis.

Stack: FastAPI · WebSocket · Ultralytics YOLO11s · ByteTrack (supervision) ·
scikit-learn (KMeans) · asyncpg · Supabase · PyTorch CUDA.

---

## Daftar Isi
- [Diagram Alur](#diagram-alur)
- [Struktur Folder](#struktur-folder)
- [Detail Tiap File](#detail-tiap-file)
- [Skema Database](#skema-database)
- [Cara Menjalankan](#cara-menjalankan)

---

## Diagram Alur

```
CCTV (RTSP/YouTube)
      │  cv2.VideoCapture
      ▼
┌─────────────────────── WebSocket /ws/live/{stream_id} (main.py) ───────────────┐
│  frame ──► YOLOWorker.process_frame()                                          │
│             ├─ detect()          : YOLO + ByteTrack                            │
│             ├─ rider_filter()    : person - rider = real person               │
│             ├─ DensityEngine     : vehicle_score, crowd_score                 │
│             ├─ AlertDecisionEngine: NORMAL / TRAFFIC_ALERT / CROWD_ALERT       │
│             └─ DensityAnalyzer   : Low/Medium/High/Anomaly (KMeans)            │
│                                                                                │
│  payload ──► save_to_db()  ──► Supabase (traffic_history + alerts)             │
│  payload ──► websocket.send_json()  ──► Frontend (frame + statistik)           │
└────────────────────────────────────────────────────────────────────────────────┘
      │
      ▼
retrain_service (background, tiap 6 jam) ──► latih ulang KMeans ──► reload model
```

---

## Struktur Folder

```
app/
├── main.py                       # Entry point, WebSocket, simpan ke DB, scheduler
├── auth/
│   └── jwt_handler.py            # Verifikasi JWT Supabase (satpam API)
├── db/
│   └── asyncpg_client.py         # Pool koneksi Supabase
├── routers/                      # REST API (semua dilindungi JWT)
│   ├── streams.py                # CRUD CCTV
│   ├── history.py                # Baca riwayat traffic
│   ├── alerts.py                 # Baca & tandai alert
│   └── users.py                  # Manajemen user (admin only)
├── services/
│   ├── yolo_worker.py            # Otak deteksi: YOLO + semua engine
│   ├── tracking.py               # ByteTrack + estimasi motion
│   ├── density.py                # Skor kepadatan + alert berbasis baseline waktu
│   ├── clustering.py             # KMeans density classifier + mapping centroid
│   └── retrain_service.py        # Retraining otomatis dari Supabase
├── scripts/
│   └── train_density_model.py    # Runner training MANUAL sekali jalan
└── models/
    ├── yolo11s.pt                # Bobot YOLO
    ├── density_cluster_model.pkl # Model KMeans {model, scaler, features, cluster_labels}
    └── retrain_state.json        # Jumlah record saat training terakhir
```

---

## Detail Tiap File

### `app/main.py` — Entry Point & Live Streaming
Pusat aplikasi yang merangkai semua bagian.

| Komponen | Fungsi |
|----------|--------|
| `lifespan()` | Saat start: buka pool DB + jalankan `retrain_scheduler` di background. Saat stop: hentikan scheduler + tutup pool. |
| CORS middleware | Mengizinkan akses dari semua origin (frontend bisa konek). |
| `include_router(...)` | Mendaftarkan router streams, history, alerts, users. |
| `save_to_db(payload, counts)` | "Kasir": simpan tiap frame ke `traffic_history`; jika status bahaya, simpan ke `alerts`. Memetakan `TRAFFIC_ALERT→High Density`, `CROWD_ALERT→Anomaly` agar lolos CHECK constraint DB. |
| `GET /` | Health check sederhana. |
| `WS /ws/live/{stream_id}` | Inti live: ambil `stream_url` dari DB → buka CCTV → loop baca frame → `YOLOWorker.process_frame` → simpan DB → kirim frame+statistik ke frontend. Auto-reconnect kalau sinyal putus. |

### `app/auth/jwt_handler.py` — Satpam API
| Komponen | Fungsi |
|----------|--------|
| `verify_jwt(credentials)` | Dependency FastAPI. Memverifikasi token Bearer dari Supabase. Mendukung **ES256** (kunci publik via JWKS) dan **HS256** (secret di `.env`). Token kedaluwarsa/palsu → HTTP 401. Mengembalikan payload JWT (berisi `sub` = user id). |

### `app/db/asyncpg_client.py` — Koneksi Database
| Komponen | Fungsi |
|----------|--------|
| `init_db_pool()` | Membuat connection pool asyncpg ke Supabase (`statement_cache_size=0` untuk anti-error PgBouncer). |
| `close_db_pool()` | Menutup pool saat shutdown. |
| `get_db_pool()` | Mengembalikan pool global agar dipakai router & service lain. |

### `app/routers/streams.py` — CRUD CCTV (`/api/streams`)
| Endpoint | Fungsi |
|----------|--------|
| `GET /` | Ambil semua CCTV dari tabel `streams`. |
| `POST /` | Tambah CCTV baru (location_name, stream_url, stream_type). |
| `DELETE /{stream_id}` | Hapus CCTV. |

Model Pydantic: `StreamCreate`, `StreamResponse`. Semua endpoint butuh JWT.

### `app/routers/history.py` — Riwayat Traffic (`/api/history`)
| Endpoint | Fungsi |
|----------|--------|
| `GET /` | Baca `traffic_history` dengan filter `stream_id`, paginasi `limit`/`offset`, urut terbaru. |

### `app/routers/alerts.py` — Notifikasi (`/api/alerts`)
| Endpoint | Fungsi |
|----------|--------|
| `GET /` | Baca `alerts` dengan filter `stream_id` & `is_read`, batas `limit`. |
| `PATCH /{alert_id}/read` | Tandai sebuah alert sebagai sudah dibaca. |

### `app/routers/users.py` — Manajemen User (`/api/users`, Admin Only)
| Komponen | Fungsi |
|----------|--------|
| `kuasai_akses_admin(user_info, pool)` | Cek role user di DB; non-admin → HTTP 403. |
| `GET /` | Daftar semua user. |
| `PUT /{user_id}` | Edit `full_name` / `role` / `is_active` (COALESCE = hanya field yang dikirim yang berubah). |
| `DELETE /{user_id}` | Hapus user. |

### `app/services/yolo_worker.py` — Otak Deteksi
Kelas `YOLOWorker` yang menggabungkan YOLO + semua engine.

| Komponen | Fungsi |
|----------|--------|
| `__init__()` | **Deteksi device CUDA/CPU otomatis** (aktifkan FP16 di GPU), load YOLO11s ke device, inisialisasi tracker + semua engine + `DensityAnalyzer`. |
| `rider_filter(detections)` | Hitung **real person** = total person − person yang berada di dalam bbox motor (rider tidak dihitung sebagai pejalan kaki). |
| `detect(frame)` | Jalankan YOLO (`conf=0.25`, `imgsz=1280`, device, half). Mengembalikan **dua** hal: `raw_detections` (untuk menghitung & menggambar) dan `tracked_detections` (ByteTrack, untuk motion & ID). *Penting: penghitungan TIDAK dari hasil tracker agar objek di lalu lintas padat tidak hilang.* |
| `process_frame(frame)` | Pipeline penuh: deteksi → real person → hitung kendaraan → motion → vehicle/crowd score → sliding window & baseline → alert engine → `DensityAnalyzer`. Mengembalikan `result` + `detections`. |
| `draw_annotations(...)` | Gambar bounding box + panel info (counts, score, density, alert) di frame. |
| `build_payload(...)` | Encode frame ke base64 JPEG + bungkus semua statistik menjadi JSON payload untuk frontend. |

Konstanta: `TARGET_CLASSES` (person, car, motorcycle, bus, truck), `VEHICLE_CLASSES`.
Kelas pendukung: `CameraState` (window + baseline + counter per kamera).

### `app/services/tracking.py` — ByteTrack & Motion
| Komponen | Fungsi |
|----------|--------|
| `MotionTracker.update(detections)` | Bungkus ByteTrack: assign `tracker_id` ke deteksi. |
| `MotionTracker.estimate_motion(detections)` | Hitung rata-rata perpindahan piksel objek antar-frame (untuk deteksi macet/berhenti). |
| `MotionTracker.cleanup(...)` | Buang track lama agar memory tidak bocor saat running lama. |
| `filter_vehicle_detections(detections, classes)` | Saring deteksi hanya kelas kendaraan. |

### `app/services/density.py` — Skor & Alert Berbasis Waktu
| Komponen | Fungsi |
|----------|--------|
| `current_time_slot()` / `slot_label()` | Bagi hari jadi 48 slot (per 30 menit) untuk baseline per waktu. |
| `AlertStatus` | Konstanta status: `NORMAL`, `RAMAI_SEPERTI_BIASA`, `PADAT_TAPI_AMAN`, `TRAFFIC_ALERT`, `CROWD_ALERT`. |
| `DensityEngine.compute_vehicle_score()` | Skor kendaraan berbobot (motor 1, mobil 2, bus 3, truk 4). |
| `DensityEngine.compute_crowd_score()` | Skor kerumunan dari kepadatan orang per area. |
| `SlidingWindowBuffer` | Buffer 300 frame terakhir (deret vehicle/crowd/motion). |
| `TimeOfDayBaseline` | Baseline median + threshold (soft/hard) per slot waktu; butuh ≥20 sampel agar reliable. |
| `AlertDecisionEngine.decide()` | Putuskan status alert dengan membandingkan skor saat ini vs threshold baseline waktu tersebut (mis. macet di jam yang biasanya lengang → `TRAFFIC_ALERT`). |

### `app/services/clustering.py` — KMeans Density Classifier
| Komponen | Fungsi |
|----------|--------|
| `FEATURES` | 7 fitur urutan baku: person, motorcycle, car, bus, truck, total_vehicle, ratio. |
| `build_cluster_label_map(centroids)` | **Inti poin penting**: tentukan label tiap cluster dari **centroid**, bukan urutan indeks KMeans (indeks KMeans acak). Aturan: **Anomaly** = ratio tertinggi; sisanya diranking by total kendaraan → Low/Medium/High. |
| `DensityAnalyzer.analyze(person, motorcycle, car, bus, truck)` | Susun 7 fitur → scaling → `KMeans.predict` → map ke label. Plus *adaptive override*: lonjakan tiba-tiba 2× baseline + banyak orang → paksa `Anomaly`. |
| `DensityAnalyzer.reload()` | Muat ulang pkl dari disk (dipanggil setelah retraining, tanpa restart server). |
| `_fallback_rule(...)` | Rule engine cadangan saat model pkl belum ada/rusak. |

Format pkl: `{model, scaler, features, cluster_labels}`.

### `app/services/retrain_service.py` — Retraining Otomatis
| Komponen | Fungsi |
|----------|--------|
| `_read_state()` / `_write_state()` | Simpan/baca jumlah record saat training terakhir di `retrain_state.json`. |
| `_fetch_training_data()` | Ambil 7 fitur langsung dari `traffic_history` Supabase (bukan CSV) → numpy array. |
| `_train_and_save(X)` | StandardScaler + KMeans(4) + mapping centroid → simpan pkl. KMeans dijalankan via `asyncio.to_thread` agar tak memblokir server. |
| `retrain_density_model(force)` | Satu siklus retrain **dengan guard**: butuh ≥`MIN_TOTAL_ROWS` (200) total, dan dilewati jika record baru < `MIN_NEW_ROWS` (500) kecuali `force=True`. |
| `retrain_scheduler(on_retrained)` | Loop tiap **6 jam**; saat model diperbarui, panggil callback (`analyzer.reload`). |

Konstanta yang bisa disetel di bagian atas file: `N_CLUSTERS`, `MIN_TOTAL_ROWS`, `MIN_NEW_ROWS`, `RETRAIN_INTERVAL_SECONDS`.

### `app/scripts/train_density_model.py` — Training Manual
Runner sekali jalan: buka pool DB → `retrain_density_model(force=True)` → tutup pool.
Dipakai untuk membuat pkl pertama kali atau melatih ulang on-demand.
```bash
python -m app.scripts.train_density_model
```

---

## Skema Database

| Tabel | Kolom penting |
|-------|---------------|
| `users` | id, email, full_name, role (`user`/`admin`), is_active |
| `streams` | id, location_name, stream_url, stream_type (`youtube`/`rtsp`/`cctv`), status |
| `traffic_history` | person_count, motorcycle/car/bus/truck_count, total_vehicle_count, person_vehicle_ratio, density_status (`Low/Medium/High Density`/`Anomaly`) |
| `alerts` | traffic_history_id, stream_id, alert_type (`High Density`/`Anomaly`), alert_message, is_read |

> Catatan constraint: `alerts.alert_type` HANYA menerima `High Density` atau
> `Anomaly`. Itu sebabnya `main.py` memetakan `TRAFFIC_ALERT`/`CROWD_ALERT`
> ke nilai tersebut sebelum insert.

---

## Cara Menjalankan

```bash
# 1. (sekali) pasang PyTorch CUDA — WAJIB build CUDA, bukan +cpu
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 2. pasang dependency lain
pip install -r requirements.txt

# 3. siapkan .env (DATABASE_URL, SUPABASE_URL, SUPABASE_JWT_SECRET)

# 4. (opsional) latih model density pertama kali
python -m app.scripts.train_density_model

# 5. jalankan server
uvicorn app.main:app --reload
```

Setelah server jalan:
- REST API: `http://localhost:8000/docs`
- Live stream: hubungkan WebSocket ke `ws://localhost:8000/ws/live/{stream_id}`
- Retraining otomatis berjalan sendiri tiap 6 jam (lihat log).
</content>
