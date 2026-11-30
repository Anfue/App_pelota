# utils/utils.py
import cv2
from tqdm import tqdm
import os

def read_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"No se pudo abrir el video: {path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame  # ✅ Devuelve un frame cada vez (generador)
    cap.release()


def save_video(frames, path, fps=25):
    if len(frames) == 0:
        raise ValueError("No hay frames para guardar")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for f in tqdm(frames, desc="Guardando vídeo"):
        out.write(f)
    out.release()
