"""Local experimental action ranking. No external API calls."""
import argparse, csv, math, json
from pathlib import Path
import cv2
import numpy as np



def camera_transform(prev, gray, mask):
    pts = cv2.goodFeaturesToTrack(prev, 350, .01, 7, mask=mask)
    if pts is None or len(pts)<12: return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    if nxt is None or st is None: return None
    good = st.ravel()==1
    if good.sum()<12: return None
    M, inliers = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M is None or inliers is None or inliers.sum()<12 or inliers.mean()<.45: return None
    return M


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def rank_windows(windows, keys, width=20):
    weights=np.array([.45,.20,.10,.15,.10]); scales=[]
    for j in range(len(keys)):
        v=[q[1][j] for q in windows if q[1][j] is not None]
        scales.append(np.percentile(v,[5,95]) if v else (0,0))
    ranked=[]
    for start,vals,cov in windows:
        parts=[]; effective=[]
        for j,v in enumerate(vals):
            lo,hi=scales[j]; w=weights[j]*min(1,cov[j]/.35) if v is not None and hi-lo>1e-9 else 0
            z=float(np.clip((v-lo)/(hi-lo),0,1)) if w else 0
            if j==4 and w: z=1-z
            parts.append(w*z); effective.append(w)
        total=sum(effective); score=sum(parts)/max(.35,total) if total>=.15 else 0
        ranked.append(dict(inicio_s=start,fin_s=start+width,score=round(score,5),**{k:round(v,6) if v is not None else None for k,v in zip(keys,vals)},**{k+'_coverage':round(v,3) for k,v in zip(keys,cov)}))
    return sorted(ranked,key=lambda r:r['score'],reverse=True)

def select_candidates(ranked,limit,threshold,video_end,start,end,short=()):
    # Preserve strong 20-second anchors; reserve a fifth of the budget for short bursts.
    chosen=[]
    def add(r):
        s=max(0,r['inicio_s']-5); e=min(video_end,r['fin_s']+5)
        if e<=s or any(s<q['clip_fin_s'] and e>q['clip_inicio_s'] for q in chosen): return False
        chosen.append(dict(r,clip_inicio_s=s,clip_fin_s=e)); return True
    eligible=[r for r in ranked if r['score']>=threshold and r['score']>0]
    bins=max(1,min(limit//2,math.ceil((end-start)/300)))
    for i in range(bins):
        lo=start+(end-start)*i/bins; hi=start+(end-start)*(i+1)/bins
        for r in eligible:
            if lo<=r['inicio_s']<hi and add(r): break
    reserve=min(limit//5, max(0,limit-len(chosen)))
    for r in eligible:
        if len(chosen)>=limit-reserve: break
        add(r)
    for r in short:
        if len(chosen)>=limit: break
        add(r)
    for r in eligible:
        if len(chosen)>=limit: break
        add(r)
    # Extend each anchor forward, stopping at the next anchor. Never merge into long clips.
    chosen.sort(key=lambda r:r['clip_inicio_s'])
    for i,r in enumerate(chosen):
        boundary=chosen[i+1]['clip_inicio_s'] if i+1<len(chosen) else video_end
        r['clip_fin_s']=min(boundary,video_end,r['clip_fin_s']+25)
    return sorted(chosen,key=lambda r:r['score'],reverse=True)

def build_windows(rows,start,width,stride,keys):
    times=np.array([r['time'] for r in rows]); windows=[]
    for s in np.arange(start,rows[-1]['time']-width+.2,stride):
        lo,hi=np.searchsorted(times,[s,s+width]); rr=rows[lo:hi]; vals=[]; coverage=[]
        for k in keys:
            v=[r[k] for r in rr if r[k] is not None]; coverage.append(len(v)/max(1,len(rr)))
            vals.append(float(np.percentile(v,25 if k=='spread' else 75)) if len(v)>=3 else None)
        windows.append((float(s),vals,coverage))
    return rank_windows(windows,keys,width)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='input_videos/partido_completo.mp4')
    p.add_argument('--start',type=float,default=2940)
    p.add_argument('--duration',type=float,default=120)
    p.add_argument('--model',default='models/best.pt')
    p.add_argument('--output',default='matches/prueba_eventos_local_v4_2')
    p.add_argument('--device',default='auto')
    p.add_argument('--min-score',type=float,default=.30)
    p.add_argument('--clips-per-minute',type=float,default=.65)
    p.add_argument('--max-clips',type=int,default=50)
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--reuse-indicators',type=Path,help='Recalcular ranking sin YOLO a partir de CSV V3')
    a=p.parse_args()
    if not 0<=a.min_score<=1 or a.clips_per_minute<=0 or a.max_clips<1: p.error('Parametros de seleccion invalidos')
    if a.start<0 or a.duration<20: p.error('Inicio >=0 y duracion >=20')
    out=Path(a.output)
    if out.exists() and any(out.iterdir()): p.error('La carpeta de salida no esta vacia; usa otro --output')
    out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(a.input)
    if not cap.isOpened(): raise RuntimeError('No se pudo abrir el video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0: raise RuntimeError('FPS invalido')
    step=max(1,round(fps/8)); first=round(a.start*fps)
    end=min(round((a.start+a.duration)*fps),int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if a.reuse_indicators:
        cap.release()
        with a.reuse_indicators.open(encoding='utf-8-sig',newline='') as f:
            rows=[{k:float(v) if v else None for k,v in r.items()} for r in csv.DictReader(f)]
        rows=[r for r in rows if a.start<=r['time']<end/fps]
    else:
        from ultralytics import YOLO
        import torch
        if a.device=='auto': a.device='0' if torch.cuda.is_available() else 'cpu'
        print('Dispositivo:',a.device,flush=True)
        model=YOLO(a.model)
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        rows=[]; prev=None; prev_mask=None; prev_players=[]; prev_ball=None; prev_t=None
        try:
            for i in range(first,end):
                if not cap.grab(): break
                if (i-first)%step: continue
                ok,frame=cap.retrieve()
                if not ok: break
                t=i/fps; h,w=frame.shape[:2]; sw=640; sh=max(1,round(h*sw/w)); diag=math.hypot(sw,sh)
                gray=cv2.cvtColor(cv2.resize(frame,(sw,sh)),cv2.COLOR_BGR2GRAY)
                mask=np.full(gray.shape,255,np.uint8); players=[]; balls=[]
                r=model.predict(frame,conf=.01,imgsz=a.imgsz,device=a.device,verbose=False)[0]
                for b in r.boxes:
                    name=r.names[int(b.cls.item())]; c=float(b.conf.item()); x1,y1,x2,y2=b.xyxy[0].cpu().tolist()
                    x1,x2=x1*sw/w,x2*sw/w; y1,y2=y1*sh/h,y2*sh/h
                    if name in ('player','goalkeeper','referee') and c>=.10:
                        cv2.rectangle(mask,(max(0,int(x1)-5),max(0,int(y1)-5)),(min(sw-1,int(x2)+5),min(sh-1,int(y2)+5)),0,-1)
                        if name!='referee': players.append(((x1+x2)/2,y2))
                    elif name=='ball' and c>=.05: balls.append((c,(x1+x2)/2,(y1+y2)/2))
                ball=max(balls) if balls else None
                cam=zoom=motion=bmotion=None; matches=0
                if prev is not None:
                    dt=t-prev_t; M=camera_transform(prev,gray,prev_mask)
                    if M is not None:
                        center=np.array([sw/2,sh/2]); cam=float(np.linalg.norm(M[:,:2]@center+M[:,2]-center)/diag/dt)
                        zoom=abs(math.log(max(1e-6,math.hypot(M[0,0],M[1,0]))))/dt
                        if prev_players and players:
                            old=np.asarray(prev_players)@M[:,:2].T+M[:,2]; new=np.asarray(players)
                            d=np.linalg.norm(old[:,None,:]-new[None,:,:],axis=2)
                            pairs=[]
                            for j in range(len(old)):
                                k=int(d[j].argmin())
                                if int(d[:,k].argmin())==j and d[j,k]<diag*.06: pairs.append(d[j,k]/diag/dt)
                            matches=len(pairs)
                            if matches>=3: motion=float(np.percentile(pairs,75))
                        if ball and prev_ball:
                            pred=M[:,:2]@np.array(prev_ball[1:])+M[:,2]
                            speed=float(np.linalg.norm(np.array(ball[1:])-pred)/diag/dt)
                            if speed<2: bmotion=speed
                spread=None
                if len(players)>=5:
                    arr=np.asarray(players); spread=float(np.median(np.linalg.norm(arr-np.median(arr,axis=0),axis=1))/diag)
                rows.append(dict(time=round(t,3),players=len(players),ball_conf=ball[0] if ball else None,camera=cam,zoom=zoom,player_motion=motion,player_matches=matches,ball_motion=bmotion,spread=spread))
                prev,prev_mask,prev_players,prev_ball,prev_t=gray,mask,players,ball,t
                if len(rows)%160==0: print(f'Procesado {t-a.start:.1f} s',flush=True)
        finally: cap.release()
    if not rows: raise RuntimeError('Sin fotogramas')
    write_csv(out/'indicadores.csv',rows,list(rows[0]))
    # Rank relative to the observed interval, not a trained event classifier.
    keys=['player_motion','camera','zoom','ball_motion','spread']; weights=[.45,.20,.10,.15,.10]
    ranked=build_windows(rows,a.start,20,5,keys)
    short=sorted([r for width in (5,10) for r in build_windows(rows,a.start,width,2.5,keys) if r['score']>=max(.65,a.min_score)],key=lambda r:r['score'],reverse=True)
    fields=['inicio_s','fin_s','score']+keys+[k+'_coverage' for k in keys]
    write_csv(out/'ventanas.csv',ranked,fields)
    write_csv(out/'ventanas_cortas.csv',short,fields)
    chosen=[]
    limit=min(a.max_clips,max(1,math.ceil((end-first)/fps/60*a.clips_per_minute)))
    video_end=end/fps
    # Allow context beyond the analysis interval, but never beyond the video.
    cap=cv2.VideoCapture(a.input)
    if not cap.isOpened(): raise RuntimeError('No se pudo reabrir el video')
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_end=total/fps
    chosen=select_candidates(ranked,limit,a.min_score,video_end,a.start,end/fps,short)
    clips=out/'clips'; clips.mkdir(exist_ok=True)
    exported=[]
    try:
        for j,r in enumerate(chosen,1):
            start=max(0,round(r['clip_inicio_s']*fps)); stop=min(total,start+round((r['clip_fin_s']-r['clip_inicio_s'])*fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES,start)
            name=f'jugada_{j:03d}_{start/fps:.0f}s.mp4'; path=clips/name
            w,h=int(cap.get(3)),int(cap.get(4))
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            n=0
            try:
                if not writer.isOpened(): raise RuntimeError('No se pudo crear '+str(path))
                for _ in range(stop-start):
                    ok,frame=cap.read()
                    if not ok: break
                    writer.write(frame); n+=1
            finally: writer.release()
            if n!=stop-start or n==0:
                path.unlink(missing_ok=True)
                raise RuntimeError('Extraccion incompleta: '+name)
            r.update(clip_inicio_s=round(start/fps,3),clip_fin_s=round((start+n)/fps,3),duracion_s=round(n/fps,3),archivo='clips/'+name)
            exported.append(r)
            def fmt(t): return f'{int(t//60):02d}:{int(t%60):02d}'
            print(f"Candidato {fmt(r['inicio_s'])} - {fmt(r['fin_s'])} | score {r['score']:.3f} | clip {fmt(r['clip_inicio_s'])} - {fmt(r['clip_fin_s'])}",flush=True)
    finally:
        cap.release()
        write_csv(out/'candidatos.csv',exported,fields+['clip_inicio_s','clip_fin_s','duracion_s','archivo'])
        summary=dict(segundos_analizados=round(rows[-1]['time']-rows[0]['time'],3),candidatos=len(exported),limite_clips=limit,min_score=a.min_score,segundos_clips=round(sum(r['duracion_s'] for r in exported),3),solicitudes_gemini_estimadas=len(exported),solicitudes_gemini_reales=0)
        (out/'resumen.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Resultados:',out.resolve(),'| Sin llamadas a Gemini')

if __name__=='__main__': main()
