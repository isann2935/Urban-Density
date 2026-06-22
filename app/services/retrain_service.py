# app/services/retrain_service.py
#
# Service retraining model KMeans density secara otomatis.
#
# Alur:
#   1. Setiap 6 jam scheduler bangun.
#   2. Cek jumlah record di traffic_history.
#   3. Hanya retrain kalau ada >500 record BARU sejak training terakhir
#      (atau kalau model belum pernah dibuat).
#   4. Ambil data langsung dari Supabase (bukan CSV).
#   5. StandardScaler + KMeans(4), mapping cluster -> label dari centroid.
#   6. Simpan {model, scaler, features, cluster_labels} ke pkl.
#   7. Panggil callback on_retrained (mis. reload model di proses live).

import os
import json
import asyncio

import joblib
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from app.db.asyncpg_client import get_db_pool
from app.services.clustering import (
    FEATURES,
    build_cluster_label_map,
)


# ============================================================
# KONFIGURASI
# ============================================================

MODEL_PATH = "app/models/density_cluster_model.pkl"
STATE_PATH = "app/models/retrain_state.json"

N_CLUSTERS = 4

# Minimal data absolut untuk boleh training sama sekali
MIN_TOTAL_ROWS = 200

# Ambang record baru sebelum retraining ulang dijalankan
MIN_NEW_ROWS = 500

# Interval scheduler (detik)
RETRAIN_INTERVAL_SECONDS = 6 * 60 * 60


# ============================================================
# STATE (jumlah record saat training terakhir)
# ============================================================

def _read_state():
    if not os.path.exists(STATE_PATH):
        return {"last_trained_count": 0}
    try:
        with open(STATE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {"last_trained_count": 0}


def _write_state(count):
    try:
        os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
        with open(STATE_PATH, "w") as f:
            json.dump({"last_trained_count": int(count)}, f)
    except Exception as e:
        print(f"⚠️ Gagal menyimpan retrain state: {e}")


# ============================================================
# TRAINING INTI
# ============================================================

async def _fetch_training_data():
    """
    Ambil seluruh fitur dari traffic_history.
    Return numpy array (n_samples, n_features) sesuai urutan FEATURES.
    """
    pool = get_db_pool()
    if not pool:
        print("❌ Database belum siap")
        return None

    # Susun SELECT sesuai urutan FEATURES supaya kolom selaras
    columns = ", ".join(FEATURES)
    query = f"SELECT {columns} FROM traffic_history"

    rows = await pool.fetch(query)

    if not rows:
        return np.empty((0, len(FEATURES)))

    data = np.array(
        [[float(r[f]) for f in FEATURES] for r in rows],
        dtype=float,
    )
    return data


def _train_and_save(X):
    """
    Latih scaler + KMeans, tentukan mapping cluster dari centroid,
    lalu simpan bundle ke pkl. Bagian sinkron (CPU-bound).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=42,
        n_init=20,
    )
    model.fit(X_scaled)

    # Centroid dikembalikan ke satuan asli untuk penentuan label
    centers_unscaled = scaler.inverse_transform(model.cluster_centers_)

    cluster_labels = build_cluster_label_map(centers_unscaled, FEATURES)

    # Log centroid + label hasil mapping
    print("\n===== CLUSTER CENTERS (satuan asli) =====")
    for i, center in enumerate(centers_unscaled):
        print(
            f"Cluster {i} -> {cluster_labels.get(i, '?'):<14} | "
            f"person={center[0]:.1f}, "
            f"motor={center[1]:.1f}, car={center[2]:.1f}, "
            f"bus={center[3]:.1f}, truck={center[4]:.1f}, "
            f"total_veh={center[5]:.1f}, ratio={center[6]:.2f}"
        )

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": FEATURES,
            "cluster_labels": cluster_labels,
        },
        MODEL_PATH,
    )
    print("✅ density_cluster_model.pkl updated")


async def retrain_density_model(force=False):
    """
    Jalankan satu siklus retraining (dengan guard data baru).

    Return:
        True  -> model di-retrain & disimpan
        False -> dilewati (data kurang / belum cukup record baru)
    """
    print("🧠 Cek retraining density model...")

    X = await _fetch_training_data()

    if X is None:
        return False

    total_rows = len(X)

    if total_rows < MIN_TOTAL_ROWS:
        print(
            f"⚠️ Data terlalu sedikit untuk training "
            f"({total_rows} < {MIN_TOTAL_ROWS})"
        )
        return False

    state = _read_state()
    last_count = state.get("last_trained_count", 0)
    new_rows = total_rows - last_count
    model_exists = os.path.exists(MODEL_PATH)

    # Skip kalau model sudah ada & record baru belum cukup signifikan
    if model_exists and not force and new_rows < MIN_NEW_ROWS:
        print(
            f"⏭️ Lewati retraining: hanya {new_rows} record baru "
            f"(butuh >= {MIN_NEW_ROWS}). Total={total_rows}"
        )
        return False

    print(
        f"🚀 Mulai training. Total={total_rows}, "
        f"record baru={new_rows}, force={force}"
    )

    # KMeans sinkron & CPU-bound -> jalankan di thread agar event loop bebas
    await asyncio.to_thread(_train_and_save, X)

    _write_state(total_rows)
    return True


# ============================================================
# SCHEDULER
# ============================================================

async def retrain_scheduler(on_retrained=None):
    """
    Loop tak berujung: retrain tiap RETRAIN_INTERVAL_SECONDS.

    on_retrained: callable (opsional) dipanggil saat model berhasil
                  di-retrain, mis. analyzer.reload untuk memuat ulang
                  model pada proses live.
    """
    print("⏰ Retrain scheduler aktif (interval 6 jam).")

    while True:
        try:
            updated = await retrain_density_model()

            if updated and on_retrained is not None:
                try:
                    on_retrained()
                except Exception as e:
                    print(f"⚠️ on_retrained callback error: {e}")

        except asyncio.CancelledError:
            print("🛑 Retrain scheduler dihentikan.")
            raise
        except Exception as e:
            print(f"❌ Retrain Error: {e}")

        print("⏰ Next retraining check in 6 hours...")
        await asyncio.sleep(RETRAIN_INTERVAL_SECONDS)
