"""Local diagnostic: rank candidate action windows by ball motion, not goals."""
import argparse, csv, math
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='input_videos/partido_completo.mp4')
    p.add_argument('--start',type=float,default=2940)
    p.add_argument('--duration',type=float,default=120)
    p.add_argument('--model',default='models/best.pt')
    p.add_argument('--output',default='matches/prueba_eventos_local')
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(a.input)
    if not cap.isOpened(): raise RuntimeError('No se pudo abrir el video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0: raise RuntimeError('FPS invalido')
    model=YOLO(a.model); step=max(1,round(fps/5)); first=round(a.start*fps); end=min(round((a.start+a.duration)*fps),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.set(cv2.CAP_PROP_POS_FRAMES,first); rows=[]; prev=None
    for i in range(first,end):
        if not cap.grab(): break
        if (i-first)%step: continue
        ok,frame=cap.retrieve()
        if not ok: break
        r=model.predict(frame,conf=.01,verbose=False)[0]; h,w=frame.shape[:2]
        balls=[]
        for b in r.boxes:
            if r.names[int(b.cls.item())]=='ball':
                x1,y1,x2,y2=b.xyxy[0].cpu().tolist(); balls.append((float(b.conf.item()),(x1+x2)/2/w,(y1+y2)/2/h))
        t=i/fps; c=x=y=None; motion=None
        if balls:
            c,x,y=max(balls)
            if c>=.10:
                if prev and t-prev[0]<=.45: motion=math.hypot(x-prev[1],y-prev[2])/(t-prev[0])
                prev=(t,x,y)
            else: prev=None
        else: prev=None
        rows.append(dict(time=round(t,3),confidence=c,x=x,y=y,motion=motion))
        if len(rows)%100==0: print(f'Procesado {t-a.start:.1f} s',flush=True)
    cap.release()
    with (out/'balon.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=['time','confidence','x','y','motion']); wr.writeheader(); wr.writerows(rows)
    windows=[]
    for s in np.arange(a.start,a.start+a.duration-10+1e-6,5):
        rr=[r for r in rows if s<=r['time']<s+10]; mm=[r['motion'] for r in rr if r['motion'] is not None]
        if len(mm)>=5: windows.append((float(np.percentile(mm,75))*len(mm)/len(rr),float(s),len(mm)))
    windows.sort(reverse=True); chosen=[]
    for score,s,n in windows:
        if any(abs(s-q[1])<10 for q in chosen): continue
        chosen.append((score,s,n))
        if len(chosen)==5: break
    with (out/'candidatos.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f); wr.writerow(['inicio_s','fin_s','score_movimiento','muestras_validas'])
        for score,s,n in chosen:
            wr.writerow([s,s+10,round(score,5),n]); print(f'Candidato {s/60:.2f} min ({s:.0f}-{s+10:.0f} s), score {score:.4f}')
    print('Resultados:',out.resolve(), '| No se ha enviado nada a internet.')

if __name__=='__main__': main()
