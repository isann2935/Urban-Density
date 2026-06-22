import os
import joblib
import numpy as np
from collections import deque


# ============================================================
# FITUR & LABEL
# ============================================================

# Urutan fitur HARUS konsisten antara training (retrain_service.py)
# dan inference (DensityAnalyzer). Selalu rujuk list ini.
FEATURES = [
    "person_count",
    "motorcycle_count",
    "car_count",
    "bus_count",
    "truck_count",
    "total_vehicle_count",
    "person_vehicle_ratio",
]

DENSITY_LABELS = [
    "Low Density",
    "Medium Density",
    "High Density",
]


# ============================================================
# CENTROID -> LABEL MAPPING
# ============================================================

def build_cluster_label_map(centroids_unscaled, features=FEATURES):
    """
    Tentukan label tiap cluster BERDASARKAN CENTROID hasil training,
    bukan berdasarkan urutan indeks KMeans (indeks KMeans acak).

    Aturan (sesuai keputusan desain):
      - Anomaly  = cluster dengan person_vehicle_ratio centroid TERTINGGI
                   (pola tak biasa: kerumunan orang relatif terhadap kendaraan)
      - Sisanya  = diranking naik berdasarkan total_vehicle_count centroid
                   -> Low Density, Medium Density, High Density

    Return:
        dict { cluster_index (int) : label (str) }
    """

    centroids = np.asarray(centroids_unscaled, dtype=float)

    ratio_idx = features.index("person_vehicle_ratio")
    vehicle_idx = features.index("total_vehicle_count")

    n_clusters = centroids.shape[0]

    # 1. Anomaly = ratio tertinggi
    anomaly_cluster = int(np.argmax(centroids[:, ratio_idx]))

    # 2. Sisa cluster diranking by total_vehicle_count (naik)
    remaining = [
        i for i in range(n_clusters)
        if i != anomaly_cluster
    ]

    remaining_sorted = sorted(
        remaining,
        key=lambda i: centroids[i, vehicle_idx]
    )

    label_map = {}

    for rank, cluster_idx in enumerate(remaining_sorted):

        # Kalau cluster > 4, label berlebih dipangkas ke "High Density"
        if rank < len(DENSITY_LABELS):
            label_map[cluster_idx] = DENSITY_LABELS[rank]
        else:
            label_map[cluster_idx] = DENSITY_LABELS[-1]

    label_map[anomaly_cluster] = "Anomaly"

    return label_map


# ============================================================
# DENSITY ANALYZER
# ============================================================

class DensityAnalyzer:
    """
    Adaptive Density Analyzer (KMeans + StandardScaler)

    Input (analyze):
        person_count
        motorcycle_count
        car_count
        bus_count
        truck_count

    Output status:
        Low Density / Medium Density / High Density / Anomaly

    Format pkl yang didukung:
        {
            "model":    KMeans terlatih,
            "scaler":   StandardScaler terlatih,
            "features": list nama fitur (urutan),
            "cluster_labels": { idx_cluster: label }   # opsional
        }
    Kalau "cluster_labels" tidak ada, mapping dihitung ulang dari centroid.
    """

    def __init__(self):

        self.model_path = "app/models/density_cluster_model.pkl"

        self.window_size = 300

        self.person_history = deque(maxlen=self.window_size)
        self.vehicle_history = deque(maxlen=self.window_size)
        self.ratio_history = deque(maxlen=self.window_size)

        self.model = None
        self.scaler = None
        self.features = FEATURES
        self.cluster_labels = {}

        self._load_model()

    # --------------------------------------------------------
    # LOAD / RELOAD MODEL
    # --------------------------------------------------------

    def reload(self):
        """
        Muat ulang model dari disk. Dipanggil setelah retraining
        supaya proses live langsung memakai model terbaru
        tanpa perlu restart server.
        """
        print("🔄 Reloading density model...")
        self._load_model()

    def _load_model(self):

        if not os.path.exists(self.model_path):
            print(
                "⚠️ density_cluster_model.pkl belum ada "
                "-> pakai fallback rule engine"
            )
            self.model = None
            self.scaler = None
            self.cluster_labels = {}
            return

        try:
            bundle = joblib.load(self.model_path)

            # Hanya dukung format dict baru {model, scaler, features, ...}
            if not isinstance(bundle, dict) or "model" not in bundle:
                print(
                    "⚠️ Format pkl lama / tidak dikenal "
                    "-> pakai fallback rule engine"
                )
                self.model = None
                self.scaler = None
                self.cluster_labels = {}
                return

            self.model = bundle["model"]
            self.scaler = bundle.get("scaler")
            self.features = bundle.get("features", FEATURES)

            # Ambil mapping dari pkl; kalau tak ada, hitung dari centroid
            cluster_labels = bundle.get("cluster_labels")

            if cluster_labels:
                # joblib bisa menyimpan key sebagai int/str, pastikan int
                self.cluster_labels = {
                    int(k): v for k, v in cluster_labels.items()
                }
            else:
                self.cluster_labels = self._recompute_label_map()

            print(
                f"✅ Density model loaded. "
                f"Mapping cluster: {self.cluster_labels}"
            )

        except Exception as e:
            print(f"⚠️ Gagal load model: {e} -> fallback rule engine")
            self.model = None
            self.scaler = None
            self.cluster_labels = {}

    def _recompute_label_map(self):
        """
        Hitung mapping cluster->label dari centroid model.
        Centroid di-inverse_transform dulu kalau ada scaler,
        supaya berada di satuan asli.
        """
        try:
            centers = self.model.cluster_centers_

            if self.scaler is not None:
                centers = self.scaler.inverse_transform(centers)

            return build_cluster_label_map(centers, self.features)

        except Exception as e:
            print(f"⚠️ Gagal hitung mapping centroid: {e}")
            return {}

    # --------------------------------------------------------
    # ADAPTIVE BASELINE
    # --------------------------------------------------------

    def _adaptive_baseline(self):

        if len(self.vehicle_history) < 30:

            return {
                "vehicle_baseline": 0,
                "ratio_baseline": 0,
                "ready": False
            }

        return {
            "vehicle_baseline": float(np.median(self.vehicle_history)),
            "ratio_baseline": float(np.median(self.ratio_history)),
            "ready": True
        }

    # --------------------------------------------------------
    # ANALYZE
    # --------------------------------------------------------

    def analyze(
        self,
        person_count,
        motorcycle_count=0,
        car_count=0,
        bus_count=0,
        truck_count=0,
    ):

        total_vehicle = (
            motorcycle_count
            + car_count
            + bus_count
            + truck_count
        )

        ratio = person_count / max(total_vehicle, 1)

        self.person_history.append(person_count)
        self.vehicle_history.append(total_vehicle)
        self.ratio_history.append(ratio)

        baseline = self._adaptive_baseline()

        # ==================================================
        # PRIORITAS 1: MODEL KMEANS (kalau ada)
        # ==================================================

        if self.model is not None and self.scaler is not None:

            try:

                feature_values = {
                    "person_count": person_count,
                    "motorcycle_count": motorcycle_count,
                    "car_count": car_count,
                    "bus_count": bus_count,
                    "truck_count": truck_count,
                    "total_vehicle_count": total_vehicle,
                    "person_vehicle_ratio": ratio,
                }

                # Susun vektor sesuai urutan fitur saat training
                X = np.array([
                    [feature_values[f] for f in self.features]
                ], dtype=float)

                X_scaled = self.scaler.transform(X)

                cluster = int(self.model.predict(X_scaled)[0])

                status = self.cluster_labels.get(
                    cluster,
                    "Low Density"
                )

            except Exception as e:
                print(f"⚠️ Predict error: {e} -> fallback rule")
                status = self._fallback_rule(
                    person_count, total_vehicle, ratio
                )

        else:

            status = self._fallback_rule(
                person_count, total_vehicle, ratio
            )

        # ==================================================
        # ADAPTIVE OVERRIDE
        # ==================================================

        if baseline["ready"]:

            vehicle_baseline = baseline["vehicle_baseline"]

            if (
                vehicle_baseline > 0
                and total_vehicle > vehicle_baseline * 2
                and person_count > 15
            ):
                status = "Anomaly"

        return {
            "person_count": person_count,
            "vehicle_count": total_vehicle,
            "ratio": round(ratio, 2),
            "status": status,
            "baseline_vehicle": round(
                baseline["vehicle_baseline"], 2
            ),
            "baseline_ratio": round(
                baseline["ratio_baseline"], 2
            ),
            "window_ready": baseline["ready"]
        }

    # --------------------------------------------------------
    # FALLBACK RULE ENGINE
    # --------------------------------------------------------

    @staticmethod
    def _fallback_rule(person_count, total_vehicle, ratio):

        if ratio > 5 and person_count > 20:
            return "Anomaly"

        if total_vehicle > 40:
            return "High Density"

        if total_vehicle > 20:
            return "Medium Density"

        return "Low Density"
