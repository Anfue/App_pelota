#main3.py

import os
import warnings
import cv2
import sys
warnings.filterwarnings("ignore", category=FutureWarning)

from trackers.tracker2 import Tracker
from team_assigner.team_assigner import TeamAssigner
from player_ball_assigner.player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator.camera_movement_estimator import CameraMovementEstimator
from view_transformer.view_transformer import ViewTransformer
from speed_and_distance_estimator.speed_and_distance_estimator import SpeedAndDistance_Estimator
from utils.utils_v2 import read_video  # ✅ solo necesitamos leer frame a frame

VIDEO_PATH = r"E:\App pelota2\input_videos\08fd33_4.mp4"
OUTPUT_PATH = r"E:\App pelota2\output_videos\08fd33_4_output.mp4"
MODEL_PATH = r"E:\App pelota2\yolov8l.pt"
STUBS_PATH = r"E:\App pelota2\stubs"

def print_progress_bar(current, total, length=40):
    """Muestra una barra de progreso en consola."""
    percent = int((current / total) * 100)
    filled = int(length * current // total)
    bar = "█" * filled + "-" * (length - filled)
    sys.stdout.write(f"\r➡️ Procesando: |{bar}| {percent}% ({current}/{total} frames)")
    sys.stdout.flush()

def main():
    print("=== Inicio del análisis del partido ===")

    # 1️⃣ Detectar FPS y total de frames automáticamente
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    print(f"🎞️ FPS detectado: {fps:.2f} | Total de frames: {total_frames}")

    # 2️⃣ Inicializar componentes
    tracker = Tracker(model_path=MODEL_PATH)
    frames_gen = read_video(VIDEO_PATH)
    first_frame = next(frames_gen, None)

    if first_frame is None:
        print("❌ No se pudo leer ningún frame del vídeo.")
        return

    h, w, _ = first_frame.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (w, h))

    camera_estimator = CameraMovementEstimator(first_frame)
    transformer = ViewTransformer()
    team_assigner = TeamAssigner()
    player_ball_assigner = PlayerBallAssigner()
    speed_estimator = SpeedAndDistance_Estimator()

    print("✅ Componentes inicializados correctamente.\n")

    # 3️⃣ Procesar frame a frame (sin guardar todo en memoria)
    out.write(first_frame)
    frame_count = 1
    print_progress_bar(frame_count, total_frames)

    for frame in frames_gen:
        frame_count += 1
        processed_frame = frame  # aquí irá tu lógica de procesamiento
        out.write(processed_frame)

        if frame_count % 10 == 0 or frame_count == total_frames:
            print_progress_bar(frame_count, total_frames)

    # 4️⃣ Finalizar
    out.release()
    print("\n✅ Vídeo completo procesado y guardado en:")
    print(f"   {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
