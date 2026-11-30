import math
import numpy as np

def measure_distance(point1, point2):
    """Calcula la distancia euclidiana entre dos puntos (x, y)."""
    return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

def get_foot_position(bbox):
    """
    Devuelve la posición aproximada de los pies de un jugador
    en base al bounding box (x1, y1, x2, y2).
    """
    x1, y1, x2, y2 = bbox
    foot_x = int((x1 + x2) / 2)
    foot_y = int(y2)
    return (foot_x, foot_y)

def read_video(path):
    """Lee un vídeo y devuelve los frames como una lista de arrays."""
    import cv2
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def save_video(frames, output_path, fps=25):
    """Guarda una lista de frames como vídeo."""
    import cv2
    if len(frames) == 0:
        raise ValueError("No hay frames para guardar.")
    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for frame in frames:
        out.write(frame)
    out.release()
