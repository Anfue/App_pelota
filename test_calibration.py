import cv2
import json
import numpy as np
from pathlib import Path

VIDEO = Path("input_videos/08fd33_4.mp4")
CALIBRATION = Path("calibrations/field_calibration.json")
OUTPUT = Path("output_videos/calibration_check.mp4")

def main():
    if not VIDEO.exists():
        raise FileNotFoundError(f"No encuentro {VIDEO}")
    if not CALIBRATION.exists():
        raise FileNotFoundError(f"No encuentro {CALIBRATION}")

    with CALIBRATION.open("r", encoding="utf-8") as f:
        data = json.load(f)

    H = np.asarray(data["homography_image_to_field"], dtype=np.float64)
    Hinv = np.linalg.inv(H)

    length = float(data.get("reference_field_length_m", 105.0))
    width = float(data.get("reference_field_width_m", 65.0))

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(OUTPUT), fourcc, fps, (w, h))

    # Solo dibujamos referencias cercanas al centro.
    # Así comprobamos la calibración SIN calcular aún velocidad/distancia.
    field_lines = []

    # Línea de medio campo
    field_lines.append(((length/2, 0), (length/2, width)))

    # Círculo central
    circle = []
    for a in np.linspace(0, 2*np.pi, 100):
        circle.append((
            length/2 + 9.15*np.cos(a),
            width/2 + 9.15*np.sin(a)
        ))

    def field_to_image(points):
        arr = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        img = cv2.perspectiveTransform(arr, Hinv).reshape(-1, 2)
        return np.round(img).astype(int)

    mid = field_to_image([field_lines[0][0], field_lines[0][1]])
    circ = field_to_image(circle)

    frame_num = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # IMPORTANTE:
        # Esta referencia está calibrada en el frame de 10 s.
        # En otros momentos puede desplazarse si la cámara panea.
        # Precisamente este vídeo nos permitirá medir cuánto hay que compensar.
        cv2.line(frame, tuple(mid[0]), tuple(mid[1]), (255,255,255), 3)
        cv2.polylines(frame, [circ.reshape(-1,1,2)], True, (255,255,255), 3)

        cv2.rectangle(frame, (15,15), (880,85), (0,0,0), -1)
        cv2.putText(frame, "PRUEBA CALIBRACION - NO SON ESTADISTICAS",
                    (30,48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)
        cv2.putText(frame, "Comprueba si linea y circulo blancos siguen las lineas reales.",
                    (30,76), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,255), 2)

        out.write(frame)
        frame_num += 1

    cap.release()
    out.release()

    print("")
    print("PRUEBA TERMINADA")
    print(f"Video creado: {OUTPUT}")
    print("NO ejecutes main.py todavia.")
    print("Abre calibration_check.mp4 y dime si las lineas blancas se separan al moverse la camara.")

if __name__ == "__main__":
    main()
