import cv2
import json
import numpy as np
from pathlib import Path

VIDEO_PATH = Path("input_videos/08fd33_4.mp4")
OUTPUT_PATH = Path("calibrations/field_calibration.json")
FRAME_TIME_SECONDS = 10.0

FIELD_LENGTH = 105.0
FIELD_WIDTH = 65.0
CENTER_X = FIELD_LENGTH / 2.0
CENTER_Y = FIELD_WIDTH / 2.0
R = 9.15

# Orden muy concreto para ESTA vista:
LABELS = [
    "1 CENTRO exacto del circulo",
    "2 Circulo + linea central: lado LEJANO (arriba)",
    "3 Circulo + linea central: lado CERCANO (abajo)",
    "4 Borde del circulo hacia la porteria IZQUIERDA",
    "5 Borde del circulo hacia la porteria DERECHA",
]

# Coordenadas reales aproximadas sobre campo 105 x 65.
FIELD_POINTS = np.array([
    [CENTER_X, CENTER_Y],
    [CENTER_X, CENTER_Y - R],
    [CENTER_X, CENTER_Y + R],
    [CENTER_X - R, CENTER_Y],
    [CENTER_X + R, CENTER_Y],
], dtype=np.float32)

points = []
WINDOW = "APP PELOTA - Calibracion circulo central"


def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"No encuentro {VIDEO_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_no = int(FRAME_TIME_SECONDS * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("No pude leer el frame.")

    h, w = frame.shape[:2]
    scale = min(1.0, 1500.0 / w)
    shown = cv2.resize(frame, (int(w*scale), int(h*scale))) if scale < 1 else frame.copy()

    def redraw():
        canvas = shown.copy()
        for i, (ox, oy) in enumerate(points):
            p = (int(ox*scale), int(oy*scale))
            cv2.circle(canvas, p, 8, (0,255,255), -1)
            cv2.putText(canvas, str(i+1), (p[0]+10,p[1]-8),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (0,255,255), 2)

        cv2.rectangle(canvas, (5,5), (1490,105), (0,0,0), -1)
        current = LABELS[len(points)] if len(points) < 5 else "LISTO - pulsa S para guardar"
        cv2.putText(canvas, current, (20,40), cv2.FONT_HERSHEY_SIMPLEX,
                    .72, (255,255,255), 2)
        cv2.putText(canvas, "U deshacer | R reiniciar | S guardar | Q salir",
                    (20,78), cv2.FONT_HERSHEY_SIMPLEX, .60, (255,255,255), 2)
        cv2.imshow(WINDOW, canvas)

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 5:
            ox = int(round(x/scale))
            oy = int(round(y/scale))
            points.append((ox,oy))
            print(f"{LABELS[len(points)-1]} -> ({ox}, {oy})")
            redraw()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(1500, shown.shape[1]), min(900, shown.shape[0]))
    cv2.setMouseCallback(WINDOW, mouse)
    redraw()

    print("\nMarca SOLO el circulo central.")
    print("El programa te dira cada punto.")
    print("NO necesitas ver todo el campo.\n")

    while True:
        k = cv2.waitKey(30) & 0xff
        if k in (ord("q"), 27):
            break
        if k == ord("u") and points:
            points.pop(); redraw()
        elif k == ord("r"):
            points.clear(); redraw()
        elif k == ord("s"):
            if len(points) != 5:
                print("Necesito los 5 puntos.")
                continue

            img = np.array(points, dtype=np.float32)
            H, mask = cv2.findHomography(img, FIELD_POINTS, method=0)
            if H is None:
                print("No se pudo calcular la calibracion. Pulsa R y repite.")
                continue

            OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "version": 4,
                "reference_field_length_m": FIELD_LENGTH,
                "reference_field_width_m": FIELD_WIDTH,
                "dimensions_are_estimated": True,
                "metric_ready": True,
                "calibration_type": "center_circle_5_points",
                "frame_time_seconds": FRAME_TIME_SECONDS,
                "image_points": img.tolist(),
                "field_points_m": FIELD_POINTS.tolist(),
                "homography_image_to_field": H.tolist(),
                "note": "Escala estimada usando campo 105x65 y circulo central reglamentario r=9.15m. Valida para la vista calibrada; el paneo de camara se compensara en el siguiente paso."
            }
            with OUTPUT_PATH.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print("\nGUARDADO:", OUTPUT_PATH)
            print("Calibracion base creada.")
            print("Ahora cierra la ventana y NO ejecutes main.py todavia.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
