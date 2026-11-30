import cv2
from pathlib import Path

INPUT_VIDEO = Path("input_videos/partido_completo.mp4")
OUTPUT_VIDEO = Path("input_videos/prueba_balon_2min.mp4")
START_SECONDS = 136
DURATION_SECONDS = 120

def main():
    if not INPUT_VIDEO.exists():
        print(f"ERROR: no encuentro {INPUT_VIDEO}")
        return
    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        print("ERROR: no se pudo abrir el partido.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        fps = 25.0
    start_frame = int(round(START_SECONDS * fps))
    frames_to_write = int(round(DURATION_SECONDS * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    print("Extrayendo prueba del balon: 02:16 -> 04:16")
    written = 0
    while written < frames_to_write:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()
    print("")
    print("PRUEBA CREADA")
    print(f"Duracion: {written / fps:.1f} s")
    print(f"Frames: {written}")
    print(f"Archivo: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
