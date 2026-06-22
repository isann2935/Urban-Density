# app/services/yolo_worker.py

import cv2
import time
import numpy as np
import supervision as sv
import torch

from ultralytics import YOLO

from app.services.tracking import (
    MotionTracker,
    filter_vehicle_detections
)

from app.services.density import (
    DensityEngine,
    SlidingWindowBuffer,
    TimeOfDayBaseline,
    AlertDecisionEngine,
    FrameDetection,
    DensitySnapshot,
    current_time_slot,
    AlertStatus
)

from app.services.clustering import (
    DensityAnalyzer
)


# ============================================================
# CONSTANTS
# ============================================================

TARGET_CLASSES = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

VEHICLE_CLASSES = [
    2,
    3,
    5,
    7
]


# ============================================================
# CAMERA STATE
# ============================================================

class CameraState:

    def __init__(
        self,
        window_size=300
    ):

        self.window = SlidingWindowBuffer(
            maxlen=window_size
        )

        self.tod_baseline = (
            TimeOfDayBaseline()
        )

        self.total_frames = 0

        self.created_at = time.time()

        self.updated_at = time.time()


# ============================================================
# YOLO WORKER
# ============================================================

class YOLOWorker:

    def __init__(self):

        # ====================================================
        # DEVICE SELECTION (CUDA / CPU)
        # ====================================================

        if torch.cuda.is_available():
            self.device = "cuda:0"
            # FP16 hanya aman & cepat di GPU
            self.use_half = True
            gpu_name = torch.cuda.get_device_name(0)
            print(f"⚡ CUDA tersedia -> pakai GPU: {gpu_name}")
        else:
            self.device = "cpu"
            self.use_half = False
            print("🐢 CUDA tidak tersedia -> pakai CPU")

        print(
            "Loading YOLO11s..."
        )

        self.model = YOLO(
            "app/models/yolo11s.pt"
        )

        # Pindahkan bobot model ke device terpilih
        self.model.to(self.device)

        print(
            f"✅ YOLO11s loaded di {self.device}"
        )

        self.motion_tracker = (
            MotionTracker()
        )

        self.density_engine = (
            DensityEngine()
        )

        self.alert_engine = (
            AlertDecisionEngine()
        )

        self.cluster_analyzer = (
            DensityAnalyzer()
        )

        self.state = CameraState()

    # ========================================================
    # RIDER FILTER
    # ========================================================

    def rider_filter(
        self,
        detections: sv.Detections
    ):

        """
        Person yang berada di dalam
        bounding box motor dianggap rider.

        Real Person =
            Person Total - Rider
        """

        if len(detections) == 0:
            return 0

        person_boxes = []
        motorcycle_boxes = []

        for i, cls_id in enumerate(
            detections.class_id
        ):

            box = detections.xyxy[i]

            if cls_id == 0:
                person_boxes.append(box)

            elif cls_id == 3:
                motorcycle_boxes.append(box)

        rider_count = 0

        for person_box in person_boxes:

            px1, py1, px2, py2 = person_box

            center_x = (px1 + px2) / 2
            center_y = (py1 + py2) / 2

            for moto_box in motorcycle_boxes:

                mx1, my1, mx2, my2 = moto_box

                inside = (
                    mx1 <= center_x <= mx2
                    and
                    my1 <= center_y <= my2
                )

                if inside:

                    rider_count += 1
                    break

        real_person = max(
            len(person_boxes) - rider_count,
            0
        )

        return real_person

    # ========================================================
    # YOLO INFERENCE
    # ========================================================

    def detect(
        self,
        frame
    ):

        results = self.model.predict(
            frame,
            classes=list(
                TARGET_CLASSES.keys()
            ),
            conf=0.25,        # lebih rendah -> tangkap objek kecil/jauh
            iou=0.5,
            imgsz=1280,       # resolusi inferensi lebih besar -> motor/orang kecil terdeteksi
            device=self.device,
            half=self.use_half,
            verbose=False
        )[0]

        raw_detections = (
            sv.Detections
            .from_ultralytics(results)
        )

        # PENTING: tracker hanya untuk motion & ID, BUKAN untuk menghitung.
        # ByteTrack membuang deteksi yang belum jadi track stabil, jadi kalau
        # dipakai menghitung, banyak objek hilang di lalu lintas padat.
        tracked_detections = (
            self.motion_tracker.update(
                raw_detections
            )
        )

        return raw_detections, tracked_detections

# ========================================================
# PROCESS FRAME
# ========================================================

    def process_frame(
        self,
        frame
    ):

        frame_area = (
            frame.shape[0]
            * frame.shape[1]
        )

        # detections      = mentah (untuk menghitung & menggambar)
        # tracked         = hasil ByteTrack (untuk motion & ID)
        detections, tracked = self.detect(frame)

    # ==========================================
    # REAL PERSON (RIDER FILTER)
    # ==========================================

        real_person = self.rider_filter(
            detections
        )

    # ==========================================
    # VEHICLE COUNTS
    # ==========================================

        vehicle_counts = {
            "motorcycle": 0,
            "car": 0,
            "bus": 0,
            "truck": 0
        }

        if len(detections) > 0:

            for cls_id in detections.class_id:

                cls_id = int(cls_id)

                if cls_id == 2:
                    vehicle_counts["car"] += 1

                elif cls_id == 3:
                    vehicle_counts["motorcycle"] += 1

                elif cls_id == 5:
                    vehicle_counts["bus"] += 1

                elif cls_id == 7:
                    vehicle_counts["truck"] += 1

        vehicle_total = (
            vehicle_counts["motorcycle"]
            + vehicle_counts["car"]
            + vehicle_counts["bus"]
            + vehicle_counts["truck"]
        )

    # ==========================================
    # MOTION SCORE
    # ==========================================

        # motion butuh tracker_id -> pakai hasil tracked, bukan mentah
        vehicle_detections = (
            filter_vehicle_detections(
                tracked,
                VEHICLE_CLASSES
            )
        )

        avg_motion = (
            self.motion_tracker
            .estimate_motion(
                vehicle_detections
            )
        )

    # ==========================================
    # VEHICLE SCORE
    # ==========================================

        vehicle_score = (
            self.density_engine
            .compute_vehicle_score(
                vehicle_counts
            )
        )

    # ==========================================
    # CROWD SCORE
    # ==========================================

        crowd_series = (
            self.state.window
            .get_crowd_series()
        )

        crowd_baseline = (
            float(np.median(crowd_series))
            if len(crowd_series) > 0
            else 0.0
        )

        crowd_score = (
            self.density_engine
            .compute_crowd_score(
                real_person,
                frame_area,
                crowd_baseline
            )
        )

    # ==========================================
    # FRAME DETECTION
    # ==========================================

        detection = FrameDetection(
            timestamp=time.time(),
            person_count=real_person,
            vehicle_counts=vehicle_counts,
            vehicle_score=vehicle_score,
            crowd_score=crowd_score,
            avg_motion=avg_motion
        )

    # ==========================================
    # SLIDING WINDOW
    # ==========================================

        snapshot = DensitySnapshot(
            timestamp=time.time(),
            vehicle_score=vehicle_score,
            crowd_score=crowd_score,
            avg_motion=avg_motion,
            time_slot=current_time_slot()
        )

        self.state.window.push(
            snapshot
        )

        self.state.tod_baseline.push(
            snapshot
        )

        self.state.total_frames += 1

    # ==========================================
    # ALERT ENGINE
    # ==========================================

        alert_status, alert_detail = (
            self.alert_engine.decide(
                camera_id="default",
                detection=detection,
                tod_baseline=self.state.tod_baseline
            )
        )

    # ==========================================
    # CLUSTER ANALYZER
    # ==========================================

        density_result = (
            self.cluster_analyzer.analyze(
                person_count=real_person,
                motorcycle_count=vehicle_counts["motorcycle"],
                car_count=vehicle_counts["car"],
                bus_count=vehicle_counts["bus"],
                truck_count=vehicle_counts["truck"],
            )
        )

        result = {

            "person_count":
                real_person,

            "vehicle_counts":
                vehicle_counts,

            "vehicle_total":
                vehicle_total,

            "vehicle_score":
                vehicle_score,

            "crowd_score":
                crowd_score,

            "avg_motion":
                round(avg_motion, 2),

            "alert_status":
                alert_status,

            "alert_detail":
                alert_detail,

            "density_status":
                density_result["status"],

            "person_vehicle_ratio":
                density_result["ratio"],

            "window_ready":
                density_result["window_ready"],

            "baseline_vehicle":
                density_result["baseline_vehicle"],

            "baseline_ratio":
                density_result["baseline_ratio"]
        }

        return (
            result,
            detections
        )
    # ========================================================
# DRAW ANNOTATIONS
# ========================================================

    def draw_annotations(
        self,
        frame,
        detections,
        result
    ):

        output = frame.copy()

        COLORS = {
            0: (0,255,0),
            2: (255,0,0),
            3: (0,255,255),
            5: (255,0,255),
            7: (0,128,255)
        }

        for i in range(len(detections)):

            cls_id = int(
                detections.class_id[i]
            )

            conf = float(
                detections.confidence[i]
            )

            x1,y1,x2,y2 = map(
                int,
                detections.xyxy[i]
            )

            class_name = TARGET_CLASSES.get(
                cls_id,
                "unknown"
            )

            color = COLORS.get(
                cls_id,
                (255,255,255)
            )

            track_text = ""

            if (
                detections.tracker_id
                is not None
            ):
                track_text = (
                    f" #{int(detections.tracker_id[i])}"
                )

            label = (
                f"{class_name}"
                f"{track_text}"
            )

            cv2.rectangle(
                output,
                (x1,y1),
                (x2,y2),
                color,
                2
            )

            cv2.putText(
                output,
                label,
                (x1,max(y1-5,20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    # ======================================
    # INFO PANEL
    # ======================================

        h, w = output.shape[:2]

        cv2.rectangle(
            output,
            (0,0),
            (w,100),
            (0,0,0),
            -1
        )

        # =====================================================
        # ADVANCED INFO PANEL
        # =====================================================

        h, w = output.shape[:2]

        panel_w = 340
        panel_h = 300

        x = w - panel_w - 10
        y = 10

        overlay = output.copy()

        cv2.rectangle(
            overlay,
            (x, y),
            (x + panel_w, y + panel_h),
            (20,20,20),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.75,
            output,
            0.25,
            0,
            output
        )

        vehicle_counts = result["vehicle_counts"]

        motorcycle = vehicle_counts["motorcycle"]
        car = vehicle_counts["car"]
        bus = vehicle_counts["bus"]
        truck = vehicle_counts["truck"]

        line = 0

        def put(text, color=(255,255,255)):

            nonlocal line

            cv2.putText(
                output,
                text,
                (x + 10, y + 25 + line * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

            line += 1

        put("URBAN DENSITY MONITOR", (0,255,255))

        line += 1

        put(
            f"Person          : {result['person_count']}",
            (0,255,0)
        )

        put(
            f"Motorcycle      : {motorcycle}"
        )

        put(
            f"Car             : {car}"
        )

        put(
            f"Bus             : {bus}"
        )

        put(
            f"Truck           : {truck}"
        )

        line += 1

        put(
            f"Vehicle Total   : {result['vehicle_total']}",
            (255,255,0)
        )

        put(
            f"Ratio           : {result['person_vehicle_ratio']}"
        )

        line += 1

        put(
            f"Vehicle Score   : {result['vehicle_score']}",
            (255,200,0)
        )

        put(
            f"Crowd Score     : {result['crowd_score']}",
            (0,255,255)
        )

        put(
            f"Motion          : {result['avg_motion']:.2f}"
        )

        line += 1

        put(
            f"Density         : {result['density_status']}",
            (0,255,0)
        )

        put(
            f"Alert           : {result['alert_status']}",
            (0,0,255)
        )

        return output


    # ========================================================
# BUILD PAYLOAD
# ========================================================

    def build_payload(
        self,
        annotated_frame,
        result
    ):

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame
        )

        if not success:
            return None

        import base64

        frame_b64 = (
            base64.b64encode(buffer)
            .decode("utf-8")
        )

        payload = {

            "type":
                "frame_update",

            "frame":
                f"data:image/jpeg;base64,{frame_b64}",

            "frame_base64":
                frame_b64,

            "person_count":
                result["person_count"],

            "vehicle_counts":
                result["vehicle_counts"],

            "vehicle_total":
                result["vehicle_total"],

            "density_status":
                result["density_status"],

            "alert_status":
                result["alert_status"],

            "person_vehicle_ratio":
                result["person_vehicle_ratio"],

            "vehicle_score":
                result["vehicle_score"],

            "crowd_score":
                result["crowd_score"],

            "avg_motion":
                result["avg_motion"],

            "baseline_vehicle":
                result["baseline_vehicle"],

            "baseline_ratio":
                result["baseline_ratio"]
        }

        return payload