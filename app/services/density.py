# app/services/density.py

import numpy as np
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from datetime import datetime


# ============================================================
# CONSTANTS
# ============================================================

VEHICLE_WEIGHTS = {
    "motorcycle": 1.0,
    "car": 2.0,
    "bus": 3.0,
    "truck": 4.0,
}


# ============================================================
# TIME SLOT UTILITIES
# ============================================================

def current_time_slot(dt: Optional[datetime] = None) -> int:
    """
    48 slot per hari.
    1 slot = 30 menit.
    """
    dt = dt or datetime.now()
    return dt.hour * 2 + (1 if dt.minute >= 30 else 0)


def slot_label(slot: int) -> str:
    hour = slot // 2
    minute = (slot % 2) * 30
    return f"{hour:02d}:{minute:02d}"


# ============================================================
# ALERT STATUS
# ============================================================

class AlertStatus:
    NORMAL = "NORMAL"

    RAMAI_SEPERTI_BIASA = "RAMAI_SEPERTI_BIASA"

    PADAT_TAPI_AMAN = "PADAT_TAPI_AMAN"

    TRAFFIC_ALERT = "TRAFFIC_ALERT"

    CROWD_ALERT = "CROWD_ALERT"


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class FrameDetection:
    timestamp: float

    person_count: int

    vehicle_counts: Dict[str, int]

    vehicle_score: float

    crowd_score: float

    avg_motion: float = 0.0


@dataclass
class DensitySnapshot:
    timestamp: float

    vehicle_score: float

    crowd_score: float

    avg_motion: float

    time_slot: int


# ============================================================
# DENSITY ENGINE
# ============================================================

class DensityEngine:

    @staticmethod
    def compute_vehicle_score(
        vehicle_counts: Dict[str, int]
    ) -> float:

        score = 0.0

        for vehicle_type, count in vehicle_counts.items():
            score += count * VEHICLE_WEIGHTS.get(vehicle_type, 1.0)

        return round(score, 2)

    @staticmethod
    def compute_crowd_score(
        person_count: int,
        frame_area_px: int,
        crowd_baseline: float = 0.0
    ) -> float:

        area_norm = frame_area_px / 1_000_000

        density = person_count / max(area_norm, 0.1)

        delta = max(0.0, density - crowd_baseline)

        score = density + (0.5 * delta)

        return round(score, 2)


# ============================================================
# SLIDING WINDOW
# ============================================================

class SlidingWindowBuffer:

    def __init__(self, maxlen: int = 300):
        self.maxlen = maxlen
        self.buffer = deque(maxlen=maxlen)

    def push(self, snapshot: DensitySnapshot):
        self.buffer.append(snapshot)

    @property
    def is_ready(self) -> bool:
        return len(self.buffer) >= 30

    @property
    def fill_ratio(self) -> float:
        return len(self.buffer) / self.maxlen

    def get_vehicle_series(self):
        return np.array(
            [x.vehicle_score for x in self.buffer]
        )

    def get_crowd_series(self):
        return np.array(
            [x.crowd_score for x in self.buffer]
        )

    def get_motion_series(self):
        return np.array(
            [x.avg_motion for x in self.buffer]
        )


# ============================================================
# TIME OF DAY BASELINE
# ============================================================

class TimeOfDayBaseline:

    NUM_SLOTS = 48

    def __init__(self):

        self.vehicle_history = defaultdict(list)

        self.crowd_history = defaultdict(list)

        self.motion_history = defaultdict(list)

        self.min_samples = 20

    def push(self, snapshot: DensitySnapshot):

        slot = snapshot.time_slot

        self.vehicle_history[slot].append(
            snapshot.vehicle_score
        )

        self.crowd_history[slot].append(
            snapshot.crowd_score
        )

        self.motion_history[slot].append(
            snapshot.avg_motion
        )

        for history in (
            self.vehicle_history,
            self.crowd_history,
            self.motion_history,
        ):
            if len(history[slot]) > 500:
                history[slot] = history[slot][-500:]

    def get_slot_stats(
        self,
        slot: int,
        series: str = "vehicle"
    ):

        history_map = {
            "vehicle": self.vehicle_history,
            "crowd": self.crowd_history,
            "motion": self.motion_history,
        }

        values = history_map[series].get(slot, [])

        if len(values) < self.min_samples:

            return {
                "baseline": None,
                "threshold_soft": None,
                "threshold_hard": None,
                "is_reliable": False,
                "n_samples": len(values),
            }

        arr = np.array(values)

        median = float(np.median(arr))

        std = float(np.std(arr))

        return {
            "baseline": round(median, 2),
            "threshold_soft": round(median + 1.5 * std, 2),
            "threshold_hard": round(median + 2.5 * std, 2),
            "std": round(std, 2),
            "is_reliable": True,
            "n_samples": len(values),
        }


# ============================================================
# ALERT DECISION ENGINE
# ============================================================

class AlertDecisionEngine:

    def __init__(
        self,
        motion_stop_thresh: float = 2.0,
        red_light_max_dur: float = 120.0
    ):

        self.motion_stop_thresh = motion_stop_thresh

        self.red_light_max_dur = red_light_max_dur

        self.stop_start = {}

    def decide(
        self,
        camera_id: str,
        detection: FrameDetection,
        tod_baseline: TimeOfDayBaseline
    ) -> Tuple[str, dict]:

        slot = current_time_slot()

        stats_vehicle = tod_baseline.get_slot_stats(
            slot,
            "vehicle"
        )

        stats_crowd = tod_baseline.get_slot_stats(
            slot,
            "crowd"
        )

        detail = {
            "slot": slot,
            "slot_label": slot_label(slot),
            "vehicle_stats": stats_vehicle,
            "crowd_stats": stats_crowd,
        }

        if not stats_vehicle["is_reliable"]:

            return AlertStatus.NORMAL, detail

        vehicle_score = detection.vehicle_score

        crowd_score = detection.crowd_score

        if (
            stats_crowd["is_reliable"]
            and crowd_score > stats_crowd["threshold_hard"]
        ):
            return AlertStatus.CROWD_ALERT, detail

        if vehicle_score > stats_vehicle["threshold_hard"]:
            return AlertStatus.TRAFFIC_ALERT, detail

        if vehicle_score > stats_vehicle["threshold_soft"]:
            return AlertStatus.RAMAI_SEPERTI_BIASA, detail

        return AlertStatus.NORMAL, detail