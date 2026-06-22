# app/services/tracking.py

import numpy as np
import supervision as sv


class MotionTracker:
    """
    ByteTrack wrapper.

    Tugas:
    - assign track_id
    - hitung rata-rata motion kendaraan
    """

    def __init__(
        self,
        track_activation_threshold=0.3,
        lost_track_buffer=30,
        minimum_matching_threshold=0.8,
    ):

        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
        )

        self.prev_positions = {}

    def update(
        self,
        detections: sv.Detections
    ) -> sv.Detections:

        return self.tracker.update_with_detections(
            detections
        )

    def estimate_motion(
        self,
        detections: sv.Detections
    ) -> float:
        """
        Return:
            avg_motion (pixel/frame)
        """

        if (
            detections.tracker_id is None
            or len(detections) == 0
        ):
            return 0.0

        motions = []

        for i, track_id in enumerate(
            detections.tracker_id
        ):

            x1, y1, x2, y2 = detections.xyxy[i]

            center = np.array([
                (x1 + x2) / 2,
                (y1 + y2) / 2
            ])

            track_id = int(track_id)

            if track_id in self.prev_positions:

                dist = np.linalg.norm(
                    center -
                    self.prev_positions[track_id]
                )

                motions.append(float(dist))

            self.prev_positions[
                track_id
            ] = center

        if len(motions) == 0:
            return 0.0

        return float(np.mean(motions))

    def cleanup(
        self,
        active_track_ids
    ):
        """
        Hapus track lama supaya memory
        tidak bocor setelah running berhari-hari.
        """

        active_track_ids = {
            int(x)
            for x in active_track_ids
        }

        self.prev_positions = {
            tid: pos
            for tid, pos
            in self.prev_positions.items()
            if tid in active_track_ids
        }


def filter_vehicle_detections(
    detections: sv.Detections,
    vehicle_classes: list
) -> sv.Detections:

    if len(detections) == 0:
        return sv.Detections.empty()

    mask = np.array([
        int(cls_id) in vehicle_classes
        for cls_id in detections.class_id
    ])

    if not mask.any():
        return sv.Detections.empty()

    return detections[mask]