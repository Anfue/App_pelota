"""Diagnostico visual YOLO frente a ByteTrack en los segundos 48-52."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default=r'input_videos\08fd33_4.mp4')
    p.add_argument('--model', default=r'models\best.pt')
    p.add_argument('--start', type=float, default=48)
    p.add_argument('--end', type=float, default=52)
    p.add_argument('--output', default=r'matches\diagnostico_jugadores')
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f'No se puede abrir el video: {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))
    start_frame, end_frame = int(args.start * fps), int(args.end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    model = YOLO(args.model)
    tracker = sv.ByteTrack(track_activation_threshold=.25, lost_track_buffer=60,
                           minimum_matching_threshold=.75, frame_rate=round(fps))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output / 'comparacion_yolo_bytetrack.mp4'), fourcc, fps, (w * 2, h))
    if not writer.isOpened():
        raise RuntimeError('No se puede crear el video de diagnostico')
    with open(output / 'detecciones.csv', 'w', newline='', encoding='utf-8') as fh:
        csvwriter = csv.writer(fh)
        csvwriter.writerow(['segundo', 'fase', 'clase', 'confianza', 'track_id', 'x1', 'y1', 'x2', 'y2'])
        for frame_index in range(start_frame, end_frame):
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, conf=.01, verbose=False)[0]
            names = result.names
            left, right = frame.copy(), frame.copy()
            xy, cf, ci = [], [], []
            for box in result.boxes:
                cls = int(box.cls[0].item())
                name = names.get(cls, str(cls))
                if name not in ('player', 'goalkeeper', 'referee'):
                    continue
                conf = float(box.conf[0].item())
                coords = box.xyxy[0].cpu().numpy().astype(float)
                x1, y1, x2, y2 = map(int, coords)
                csvwriter.writerow([round(frame_index/fps, 3), 'YOLO', name, round(conf, 4), '', *map(lambda x: round(x, 1), coords)])
                color = (0, 255, 0) if conf >= {'player':.25, 'goalkeeper':.20, 'referee':.25}[name] else (0, 165, 255)
                cv2.rectangle(left, (x1,y1), (x2,y2), color, 2)
                cv2.putText(left, f'{name[:2]} {conf:.2f}', (x1,max(18,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
                if color == (0,255,0):
                    xy.append(coords)
                    cf.append(conf)
                    ci.append(cls)
            det = sv.Detections(xyxy=np.asarray(xy, dtype=np.float32),
                                confidence=np.asarray(cf, dtype=np.float32),
                                class_id=np.asarray(ci, dtype=int)) if xy else sv.Detections.empty()
            tracked = tracker.update_with_detections(det)
            for d in tracked:
                coords = d[0]
                cls = int(d[3]); tid = d[4]
                if tid is None:
                    continue
                name = names.get(cls, str(cls))
                x1,y1,x2,y2 = map(int, coords)
                cv2.rectangle(right, (x1,y1), (x2,y2), (255,255,0), 2)
                cv2.putText(right, f'ID {int(tid)} {name[:2]}', (x1,max(18,y1-5)), cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),2)
                csvwriter.writerow([round(frame_index/fps,3), 'ByteTrack', name, round(float(d[2]),4), int(tid), *map(lambda x: round(float(x),1), coords)])
            cv2.putText(left, 'YOLO: verde=aceptado, naranja=descartado', (15,30), cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.putText(right, 'ByteTrack: IDs tecnicos', (15,30), cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            writer.write(np.hstack([left,right]))
            if (frame_index-start_frame) % 30 == 0:
                print(f'Procesando {frame_index/fps:.1f}s...')
    writer.release()
    cap.release()
    print('LISTO:', output / 'comparacion_yolo_bytetrack.mp4')
    print('CSV:', output / 'detecciones.csv')
    print('Nota: este diagnostico NO ejecuta el gestor de identidades persistentes.')

if __name__ == '__main__':
    main()
