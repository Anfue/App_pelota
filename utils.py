# utils.py
import cv2
from tqdm import tqdm
import os

def read_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir vídeo: {path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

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
