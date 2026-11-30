import json
from pathlib import Path
import cv2
import numpy as np


class FieldCalibrator:
    def __init__(self, calibration_path="calibrations/field_calibration.json"):
        self.path = Path(calibration_path)
        self.field_length = 105.0
        self.field_width = 65.0
        self.metric_ready = False
        self.H = None
        self.load()

    def load(self):
        if not self.path.exists():
            print("[Campo] No hay calibracion.")
            return
        with self.path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        self.field_length = float(d.get("reference_field_length_m", 105.0))
        self.field_width = float(d.get("reference_field_width_m", 65.0))
        self.metric_ready = bool(d.get("metric_ready", False))
        H = d.get("homography_image_to_field")
        if H is not None:
            self.H = np.asarray(H, dtype=np.float32)
        print(f"[Campo] Referencia estimada: {self.field_length:.0f} x {self.field_width:.0f} m")
        print("[Campo] Calibracion base:", "OK" if self.H is not None else "NO")

    def transform_point(self, point):
        if point is None or self.H is None:
            return None
        p = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        out = cv2.perspectiveTransform(p, self.H)[0,0]
        return (float(out[0]), float(out[1]))

    def add_transformed_positions_to_tracks(self, tracks):
        for _, object_tracks in tracks.items():
            for frame_tracks in object_tracks:
                for _, track in frame_tracks.items():
                    p = track.get("position_adjusted", track.get("position"))
                    tp = self.transform_point(p)
                    track["position_transformed"] = tp
                    track["metric_position_valid"] = tp is not None
        return tracks
