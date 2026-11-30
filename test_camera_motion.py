import cv2
import json
import numpy as np
from pathlib import Path

VIDEO = Path("input_videos/08fd33_4.mp4")
CALIBRATION = Path("calibrations/field_calibration.json")
OUTPUT = Path("output_videos/camera_motion_check.mp4")

# El frame usado al calibrar el círculo central.
REFERENCE_TIME_SECONDS = 10.0

def make_mask(gray):
    """Evita cielo/gradas y bordes; prioriza césped y marcas relativamente estables."""
    h, w = gray.shape
    mask = np.zeros_like(gray)
    # Zona útil aproximada: terreno de juego, evitando la franja superior.
    cv2.rectangle(mask, (0, int(h * 0.30)), (w - 1, h - 1), 255, -1)
    return mask

def estimate_transform(ref_gray, frame_gray, detector, matcher, ref_kp, ref_des, mask):
    kp, des = detector.detectAndCompute(frame_gray, mask)
    if des is None or ref_des is None or len(kp) < 8:
        return None, 0

    pairs = matcher.knnMatch(ref_des, des, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.72 * n.distance:
                good.append(m)

    if len(good) < 10:
        return None, len(good)

    # Puntos referencia -> frame actual
    src = np.float32([ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return None, len(good)

    nin = int(inliers.sum()) if inliers is not None else 0
    if nin < 8:
        return None, nin
    return H, nin

def main():
    if not VIDEO.exists():
        raise FileNotFoundError(f"No encuentro {VIDEO}")
    if not CALIBRATION.exists():
        raise FileNotFoundError(f"No encuentro {CALIBRATION}")

    with CALIBRATION.open("r", encoding="utf-8") as f:
        data = json.load(f)

    H_image_to_field = np.asarray(data["homography_image_to_field"], dtype=np.float64)
    H_field_to_ref = np.linalg.inv(H_image_to_field)

    L = float(data.get("reference_field_length_m", 105.0))
    W = float(data.get("reference_field_width_m", 65.0))

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ref_no = min(max(int(REFERENCE_TIME_SECONDS * fps), 0), total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_no)
    ok, ref = cap.read()
    if not ok:
        raise RuntimeError("No pude leer el frame de referencia.")

    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    mask = make_mask(ref_gray)

    # SIFT suele ser más estable que ORB para este tipo de paneo/perspectiva.
    detector = cv2.SIFT_create(nfeatures=5000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ref_kp, ref_des = detector.detectAndCompute(ref_gray, mask)

    # Geometría que dibujaremos para comprobar el seguimiento.
    center = np.array([L / 2.0, W / 2.0], dtype=np.float32)
    circle = []
    for a in np.linspace(0, 2*np.pi, 120):
        circle.append([center[0] + 9.15*np.cos(a), center[1] + 9.15*np.sin(a)])
    circle = np.asarray(circle, dtype=np.float32)

    midline = np.asarray([[L/2.0, 0.0], [L/2.0, W]], dtype=np.float32)

    def field_to_reference(field_pts):
        arr = field_pts.reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, H_field_to_ref.astype(np.float32))

    circle_ref = field_to_reference(circle)
    line_ref = field_to_reference(midline)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    last_good_H = np.eye(3, dtype=np.float64)
    good_frames = 0
    fallback_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H_ref_to_current, inliers = estimate_transform(
            ref_gray, gray, detector, matcher, ref_kp, ref_des, mask
        )

        if H_ref_to_current is not None:
            last_good_H = H_ref_to_current
            good_frames += 1
            status = f"CAMARA SEGUIDA | referencias={inliers}"
        else:
            H_ref_to_current = last_good_H
            fallback_frames += 1
            status = "REFERENCIA DEBIL | usando ultimo movimiento"

        circ_now = cv2.perspectiveTransform(
            circle_ref.astype(np.float32), H_ref_to_current.astype(np.float32)
        )
        line_now = cv2.perspectiveTransform(
            line_ref.astype(np.float32), H_ref_to_current.astype(np.float32)
        )

        c = np.round(circ_now).astype(np.int32)
        ln = np.round(line_now.reshape(-1,2)).astype(np.int32)

        cv2.polylines(frame, [c], True, (255,255,255), 3)
        cv2.line(frame, tuple(ln[0]), tuple(ln[1]), (255,255,255), 3)

        cv2.rectangle(frame, (15, 15), (900, 92), (0,0,0), -1)
        cv2.putText(frame, "PRUEBA MOVIMIENTO DE CAMARA", (30,48),
                    cv2.FONT_HERSHEY_SIMPLEX, .85, (255,255,255), 2)
        cv2.putText(frame, status, (30,78),
                    cv2.FONT_HERSHEY_SIMPLEX, .60, (255,255,255), 2)

        writer.write(frame)

    cap.release()
    writer.release()

    print("")
    print("PRUEBA TERMINADA")
    print("Video creado:", OUTPUT)
    print("Frames con movimiento detectado:", good_frames)
    print("Frames usando ultimo movimiento:", fallback_frames)
    print("")
    print("NO ejecutes main.py todavia.")
    print("Abre camera_motion_check.mp4 y pasamelo.")

if __name__ == "__main__":
    main()
