# main2.py
import cv2
import torch
import os
import sys
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO  # ✅ usamos la API moderna

from trackers.tracker2 import Tracker
from utils.video_utils import read_video, save_video

# --- Configuración ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "input_videos", "08fd33_4.mp4")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8l.pt")
OUTPUT_PATH = os.path.join(BASE_DIR, "output_videos", "output.mp4")

def main():
    print("🔹 Cargando modelo YOLOv8...")
    model = YOLO(MODEL_PATH)
    print("✅ Modelo YOLOv8 cargado correctamente.")
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("❌ No se pudo abrir el vídeo de entrada.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (width, height)
    )

    print("🎥 Procesando frames...")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for _ in tqdm(range(frame_count), desc="Analizando vídeo"):
        ret, frame = cap.read()
        if not ret:
            break

        # Detectamos objetos
        results = model(frame, verbose=False)
        annotated = results[0].plot()
        out.write(annotated)

    cap.release()
    out.release()
    print(f"✅ Vídeo procesado guardado en: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
