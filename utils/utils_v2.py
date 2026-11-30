#utils_v2.py
import numpy as np
import cv2


def get_center_of_bbox(bbox):
    """Devuelve el centro (x, y) de una caja delimitadora."""
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def get_bbox_width(bbox):
    """Devuelve el ancho de una caja delimitadora."""
    x1, _, x2, _ = bbox
    return int(x2 - x1)


def get_foot_position(bbox):
    """Devuelve la posición del 'pie' de un jugador (punto inferior central del bbox)."""
    x1, y1, x2, y2 = bbox
    foot_x = int((x1 + x2) / 2)
    foot_y = int(y2)
    return (foot_x, foot_y)


def measure_distance(p1, p2):
    """Distancia euclidiana entre dos puntos."""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def read_video(video_path):
    """Generador que lee el video frame a frame (sin cargarlo entero en memoria)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"No se pudo abrir el video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame  # 👈 devuelve cada frame en lugar de acumularlos en una lista

    cap.release()


def save_video(frames, output_path, fps=25):
    """Guarda un vídeo a partir de una lista de frames."""
    if not frames:
        print("⚠️ No hay frames para guardar.")
        return

    h, w, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in frames:
        out.write(frame)
    out.release()
    print(f"💾 Vídeo guardado en: {output_path}")
