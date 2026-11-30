import cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO
VIDEO=Path('input_videos/prueba_balon_2min.mp4'); OUTPUT=Path('output_videos/ball_tracker_v3_check.mp4'); CONF=0.01
def center(b): return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=float)
def main():
 cap=cv2.VideoCapture(str(VIDEO))
 if not cap.isOpened(): print('ERROR: no encuentro',VIDEO); return
 fps=cap.get(cv2.CAP_PROP_FPS) or 25; w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 OUTPUT.parent.mkdir(parents=True,exist_ok=True); out=cv2.VideoWriter(str(OUTPUT),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h)); model=YOLO('models/best.pt')
 last=None; velocity=None; missing=999; real=pred=empty=raw=0
 while True:
  ok,frame=cap.read()
  if not ok: break
  result=model.predict(frame,conf=CONF,verbose=False)[0]; candidates=[]
  if result.boxes is not None:
   for box in result.boxes:
    cid=int(box.cls[0].item())
    if result.names.get(cid,'')!='ball': continue
    c=float(box.conf[0].item()); b=box.xyxy[0].cpu().numpy().astype(float); candidates.append((b,c)); raw+=1
  chosen=None
  if candidates:
   if last is None or missing>=25: chosen=max(candidates,key=lambda x:x[1])
   else:
    predicted=last+(velocity if velocity is not None else 0)*min(missing+1,4); scored=[]
    for b,c in candidates:
     d=float(np.linalg.norm(center(b)-predicted)); scored.append((d-c*220,d,b,c))
    scored.sort(key=lambda x:x[0]); _,dist,b,c=scored[0]; limit=220+missing*90
    if dist<=limit: chosen=(b,c)
    elif missing>=5:
     strongest=max(candidates,key=lambda x:x[1])
     if strongest[1]>=0.03: chosen=strongest
  if chosen is not None:
   b,c=chosen; new=center(b)
   if last is not None:
    v=new-last
    if np.linalg.norm(v)<250: velocity=v if velocity is None else .75*velocity+.25*v
    else: velocity=None
   last=new; missing=0; real+=1; x1,y1,x2,y2=map(int,b); cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),3); cv2.putText(frame,f'REAL {c:.2f}',(x1,max(25,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
  else:
   missing+=1
   if last is not None and velocity is not None and missing<=8:
    last=last+velocity; pred+=1; x,y=map(int,last); cv2.circle(frame,(x,y),10,(0,255,255),3); cv2.putText(frame,'PREDICHO',(x+12,y),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
   else: empty+=1
  out.write(frame)
 cap.release(); out.release(); print('\n========================================'); print('RESULTADO BALL TRACKER V3'); print('========================================'); print(f'Frames: {total}'); print(f'Candidatos YOLO: {raw}'); print(f'Balon REAL aceptado: {real} ({real/total*100:.1f}%)'); print(f'Balon predicho: {pred}'); print(f'Sin balon: {empty} ({empty/total*100:.1f}%)'); print(f'Video: {OUTPUT}'); print('========================================')
if __name__=='__main__': main()
