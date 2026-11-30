import cv2
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import supervision as sv
from camera_movement_estimator import CameraMovementEstimator

VIDEO = Path("input_videos/08fd33_4.mp4")
MODEL = Path("models/best.pt")
CAL = Path("calibrations/field_calibration.json")
OUTPUT = Path("output_videos/player_metrics_check.mp4")

# Suavizado: calcula velocidad sobre ~0.5 s, no frame a frame.
SPEED_WINDOW_SECONDS = 0.50


def foot(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def main():
    if not VIDEO.exists():
        raise FileNotFoundError(f"No encuentro {VIDEO}")
    if not MODEL.exists():
        raise FileNotFoundError(f"No encuentro {MODEL}")
    if not CAL.exists():
        raise FileNotFoundError(f"No encuentro {CAL}")

    print("1/5 Leyendo video...")
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError("El video no contiene frames.")

    print("2/5 Detectando y siguiendo jugadores...")
    model = YOLO(str(MODEL))
    tracker = sv.ByteTrack(frame_rate=int(round(fps)))
    player_tracks = []

    for start in range(0, len(frames), 20):
        results = model.predict(frames[start:start+20], conf=0.15, verbose=False)
        for result in results:
            names = result.names
            det = sv.Detections.from_ultralytics(result)

            keep = []
            for i, cid in enumerate(det.class_id):
                name = str(names[int(cid)]).lower()
                keep.append(name in ("player", "goalkeeper"))

            det = det[np.array(keep, dtype=bool)] if len(keep) else det
            tracked = tracker.update_with_detections(det)

            current = {}
            for d in tracked:
                bbox = d[0].tolist()
                tid = int(d[4])
                current[tid] = bbox
            player_tracks.append(current)

    print("3/5 Calculando movimiento de camara...")
    cam = CameraMovementEstimator(frames[0])
    camera_H = cam.get_camera_movement(frames, fps=fps)

    print("4/5 Pasando jugadores a metros...")
    with CAL.open("r", encoding="utf-8") as f:
        data = json.load(f)
    H_ref_to_field = np.asarray(data["homography_image_to_field"], dtype=np.float32)

    positions = {}  # tid -> frame -> (x_m,y_m)
    for i, frame_tracks in enumerate(player_tracks):
        try:
            H_cur_to_ref = np.linalg.inv(camera_H[i]).astype(np.float32)
        except np.linalg.LinAlgError:
            continue

        for tid, bbox in frame_tracks.items():
            p = foot(bbox)
            arr = np.array([[[p[0], p[1]]]], dtype=np.float32)
            pref = cv2.perspectiveTransform(arr, H_cur_to_ref)
            pf = cv2.perspectiveTransform(pref, H_ref_to_field)[0, 0]
            x, y = float(pf[0]), float(pf[1])

            # Guardamos margen amplio para diagnóstico.
            if -15 <= x <= 120 and -15 <= y <= 80:
                positions.setdefault(tid, {})[i] = (x, y)

    window = max(2, int(round(fps * SPEED_WINDOW_SECONDS)))
    speeds = {}
    distances = {}

    for tid, pts in positions.items():
        ordered = sorted(pts.items())
        total = 0.0
        prev = None
        for frame_i, p in ordered:
            if prev is not None:
                gap = frame_i - prev[0]
                # Solo sumamos continuidad razonable del mismo track.
                if 0 < gap <= max(2, int(fps * 0.25)):
                    total += float(np.linalg.norm(np.array(p) - np.array(prev[1])))
            distances[(tid, frame_i)] = total
            prev = (frame_i, p)

        for frame_i, p in ordered:
            target = frame_i - window
            candidates = [j for j in pts.keys() if target - 2 <= j <= target + 2]
            if not candidates:
                continue
            j = min(candidates, key=lambda q: abs(q-target))
            dt = (frame_i - j) / fps
            if dt <= 0:
                continue
            meters = float(np.linalg.norm(np.array(p) - np.array(pts[j])))
            speeds[(tid, frame_i)] = (meters / dt) * 3.6

    print("5/5 Creando video de comprobacion...")
    h, w = frames[0].shape[:2]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    max_seen = {}
    for i, frame in enumerate(frames):
        out = frame.copy()
        for tid, bbox in player_tracks[i].items():
            if tid not in positions or i not in positions[tid]:
                continue

            x1, y1, x2, y2 = map(int, bbox)
            speed = speeds.get((tid, i))
            dist = distances.get((tid, i), 0.0)
            if speed is not None:
                max_seen[tid] = max(max_seen.get(tid, 0.0), speed)

            cv2.rectangle(out, (x1,y1), (x2,y2), (255,255,255), 2)
            label = f"ID {tid}"
            if speed is not None:
                label += f" | {speed:.1f} km/h"
            cv2.putText(out, label, (x1, max(25,y1-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)

        cv2.rectangle(out, (15,15), (790,80), (0,0,0), -1)
        cv2.putText(out, "TEST METRICAS - campo estimado 105 x 65 m",
                    (30,48), cv2.FONT_HERSHEY_SIMPLEX, .72, (255,255,255), 2)
        cv2.putText(out, "Aun NO integrado en main.py",
                    (30,72), cv2.FONT_HERSHEY_SIMPLEX, .50, (255,255,255), 1)
        writer.write(out)

    writer.release()

    print("")
    print("RESULTADO")
    print("Video:", OUTPUT)
    print("Jugadores/track IDs medidos:", len(positions))
    if max_seen:
        vals = np.array(list(max_seen.values()), dtype=float)
        print(f"Mediana de maximos por track: {np.median(vals):.1f} km/h")
        print(f"Maximo observado: {np.max(vals):.1f} km/h")
        print("Tracks con mayor velocidad:")
        for tid, v in sorted(max_seen.items(), key=lambda x:x[1], reverse=True)[:10]:
            print(f"  ID {tid}: {v:.1f} km/h")
    print("")
    print("NO ejecutes main.py todavia.")
    print("Pasame player_metrics_check.mp4 y copia tambien estas lineas de RESULTADO.")


if __name__ == "__main__":
    main()
