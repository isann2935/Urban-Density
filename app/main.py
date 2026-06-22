import asyncio
import cv2
import base64
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from contextlib import asynccontextmanager
from app.routers import streams, history, alerts, users  # <-- Tambahkan 'users' di sini
from app.services.yolo_worker import YOLOWorker
from app.services.density import AlertStatus
from app.services.retrain_service import retrain_scheduler
from app.db.asyncpg_client import init_db_pool, close_db_pool, get_db_pool
from fastapi.middleware.cors import CORSMiddleware
# --- Fungsi Kasir (Simpan ke Supabase) ---
async def save_to_db(payload, counts):
    try:
        pool = get_db_pool()
        if not pool:
            return  # Kalau database belum nyambung, lewati aja

        # 1. Simpan ke traffic_history
        query_history = """
        INSERT INTO traffic_history (stream_id, person_count, motorcycle_count, car_count, bus_count, truck_count, total_vehicle_count, person_vehicle_ratio, density_status)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING id
        """
        total_v = counts["motorcycle"] + counts["car"] + counts["bus"] + counts["truck"]
        hist_id = await pool.fetchval(query_history,
            payload["stream_id"], counts["person"], counts["motorcycle"], counts["car"], counts["bus"], counts["truck"],
            total_v, payload["person_vehicle_ratio"], payload["density_status"]
        )

        # 2. Kalau Bahaya, Simpan ke Alerts
        # Petakan status internal -> nilai yang diizinkan CHECK constraint DB
        # (kolom alerts.alert_type hanya menerima 'High Density' atau 'Anomaly')
        ALERT_TYPE_MAP = {
            "TRAFFIC_ALERT": "High Density",
            "CROWD_ALERT": "Anomaly",
        }
        if payload["alert_status"] in ALERT_TYPE_MAP:
            alert_type = ALERT_TYPE_MAP[payload["alert_status"]]
            query_alert = """
            INSERT INTO alerts (traffic_history_id, stream_id, alert_type, alert_message)
            VALUES ($1, $2, $3, $4)
            """
            await pool.execute(query_alert, hist_id, payload["stream_id"], alert_type, f"🚨 {alert_type}")

    except Exception as e:
        print(f"❌ DATABASE ERROR: {e}")

# --- Manajemen Mesin Nyala/Mati ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db_pool()

    # Jadwalkan retraining otomatis (tiap 6 jam, guard >500 record baru).
    # Saat model selesai di-retrain, analyzer pada worker dimuat ulang
    # otomatis tanpa perlu restart server.
    retrain_task = asyncio.create_task(
        retrain_scheduler(on_retrained=worker.cluster_analyzer.reload)
    )

    yield

    retrain_task.cancel()
    try:
        await retrain_task
    except asyncio.CancelledError:
        pass

    await close_db_pool()

app = FastAPI(title="Urban Density Monitor API", lifespan=lifespan)

# --- MULAI DARI SINI: Pasang Surat Izin CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Bolehkan akses dari semua browser/HTML
    allow_credentials=True,
    allow_methods=["*"],  # Bolehkan metode GET, POST, PUT, DELETE
    allow_headers=["*"],  # Bolehkan bawa tiket JWT di Header
)
# --- SAMPAI SINI ---

# Daftarkan Router (Biarkan kode bawahnya tetap sama)
app.include_router(streams.router)
app.include_router(history.router)
app.include_router(alerts.router)
app.include_router(users.router)

worker = YOLOWorker()

@app.get("/")
def read_root():
    return {"message": "✅ Backend Urban Density Monitor Aktif!"}

# --- Jendela Layanan Live Streaming (WebSocket) ---
# --- Jendela Layanan Live Streaming (WebSocket) ---
@app.websocket("/ws/live/{stream_id}")
async def websocket_endpoint(websocket: WebSocket, stream_id: str):
    await websocket.accept()
    print(f"🔗 Client terhubung ke stream: {stream_id}")

    # --- KOKI BACA PESANAN DARI DATABASE ---
    pool = get_db_pool()
    if not pool:
        print("❌ Database belum nyambung!")
        await websocket.close()
        return

    try:
        # Cari URL asli berdasarkan ID yang diklik di HTML
        query = "SELECT stream_url FROM streams WHERE id = $1"
        stream_url = await pool.fetchval(query, stream_id)

        if not stream_url:
            print(f"❌ CCTV dengan ID {stream_id} tidak ditemukan!")
            await websocket.close()
            return

        print(f"🎥 Membuka CCTV: {stream_url}")

    except Exception as e:
        print(f"❌ Error Database: {e}")
        await websocket.close()
        return
    # --- SELESAI BACA PESANAN ---

    # Koki mulai memasak URL yang sudah didapat
    cap = cv2.VideoCapture(stream_url)

    try:
        while True:

            if not cap.isOpened():
                print("🔄 Reconnecting ke CCTV...")
                cap = cv2.VideoCapture(stream_url)
                await asyncio.sleep(2)
                continue

            ret, frame = cap.read()

            if not ret:
                print("⚠️ Sinyal CCTV putus!")
                cap.release()
                await asyncio.sleep(2)
                continue # Langsung lompat ke putaran awal, jangan ke bawah

            # A. Koki YOLO Menganalisis Frame
            # ==================================================
            # YOLO11s WORKER
            # ==================================================

            result, detections = worker.process_frame(
                frame
            )

            annotated_frame = worker.draw_annotations(
                frame,
                detections,
                result
            )

            payload = worker.build_payload(
                annotated_frame,
                result
            )

            if payload is None:
                continue

            payload["stream_id"] = stream_id

            counts = {
                "person":
                    result["person_count"],

                "motorcycle":
                    result["vehicle_counts"]["motorcycle"],

                "car":
                    result["vehicle_counts"]["car"],

                "bus":
                    result["vehicle_counts"]["bus"],

                "truck":
                    result["vehicle_counts"]["truck"]
            }

            await save_to_db(
                payload,
                counts
            )

            await websocket.send_json(
                payload
            )

            await asyncio.sleep(0.03)

    except WebSocketDisconnect:
        print(f"❌ Client terputus dari stream: {stream_id}")
    except Exception as e:
        print(f"⚠️ Error: {e}")
    finally:
        cap.release()
        print("🛑 Stream CCTV ditutup.")
