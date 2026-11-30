# utils/utils.py
import cv2
from tqdm import tqdm
import os
import math

# --------------------------
# Video IO
# --------------------------

def read_video(path):
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise IOError(f"No se pudo abrir el video: {path}")

    frames = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"El vídeo no contiene frames: {path}")

    return frames


def save_video(frames, path, fps=25, codec='XVID'):
    if len(frames) == 0:
        raise ValueError("No hay frames para guardar")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames[0].shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))

    for f in tqdm(frames, desc="Guardando vídeo"):
        out.write(f)
    out.release()


# --------------------------
# Geometry / BBox utils
# --------------------------

def get_center_of_bbox(bbox):
    """
    bbox: [x1,y1,x2,y2]
    returns: (x_center, y_center) as ints
    """
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))


def get_bbox_width(bbox):
    x1, _, x2, _ = bbox
    return int(abs(x2 - x1))


def get_foot_position(bbox):
    """
    Devuelve una aproximación a la posición de los pies:
    centro-x y y2 (parte inferior del bbox)
    """
    x1, y1, x2, y2 = bbox
    x_center = int((x1 + x2) / 2)
    return (x_center, int(y2))


def measure_distance(p1, p2):
    """
    Distancia euclídea 2D entre dos puntos (x,y)
    """
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def measure_xy_distance(p1, p2):
    """
    Devuelve delta-x y delta-y (p2 - p1)
    Útil para estimación de movimiento de cámara.
    """
    return (p2[0] - p1[0], p2[1] - p1[1])