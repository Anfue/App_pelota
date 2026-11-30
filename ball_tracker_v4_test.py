from ultralytics import YOLO
import supervision as sv
import numpy as np
import pandas as pd
import cv2
from utils import get_center_of_bbox, get_bbox_width, get_foot_position

class TrackerV3:
    def __init__(self, model_path, conf=0.01, batch_size=20):
        self.model=YOLO(model_path); self.conf=conf; self.batch_size=batch_size
        self.person_tracker=sv.ByteTrack(track_activation_threshold=.15,lost_track_buffer=90,minimum_matching_threshold=.70,frame_rate=30)
        self.last_ball_center=None; self.last_ball_bbox=None; self.ball_velocity=None; self.ball_missing=999

    @staticmethod
    def _center(b): return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2],dtype=float)

    def detect_frames(self,frames):
        out=[]
        for i in range(0,len(frames),self.batch_size):
            out += self.model.predict(frames[i:i+self.batch_size],conf=self.conf,verbose=False)
        return out

    def _choose_ball(self,cands):
        if not cands: return None
        if self.last_ball_center is None or self.ball_missing>=25:
            return max(cands,key=lambda x:x[1])
        pred=self.last_ball_center.copy()
        if self.ball_velocity is not None: pred += self.ball_velocity*min(self.ball_missing+1,4)
        scored=[]
        for b,c in cands:
            d=float(np.linalg.norm(self._center(b)-pred)); scored.append((d-c*220,d,b,c))
        scored.sort(key=lambda x:x[0]); _,d,b,c=scored[0]
        if d <= 220+self.ball_missing*90: return b,c
        if self.ball_missing>=5:
            strong=max(cands,key=lambda x:x[1])
            if strong[1]>=.03: return strong
        return None

    def _accept_ball(self,b):
        new=self._center(b)
        if self.last_ball_center is not None:
            v=new-self.last_ball_center
            if np.linalg.norm(v)<250:
                self.ball_velocity=v if self.ball_velocity is None else .75*self.ball_velocity+.25*v
            else: self.ball_velocity=None
        self.last_ball_center=new; self.last_ball_bbox=np.array(b,dtype=float); self.ball_missing=0

    def get_object_tracks(self,frames,read_from_stub=False,stub_path=None):
        detections=self.detect_frames(frames)
        tracks={"players":[],"referees":[],"ball":[]}
        real=predicted=raw=0
        for result in detections:
            tracks['players'].append({}); tracks['referees'].append({}); tracks['ball'].append({})
            fi=len(tracks['players'])-1; names=result.names
            xy=[]; cf=[]; ci=[]; balls=[]
            if result.boxes is not None:
                for box in result.boxes:
                    cid=int(box.cls[0].item()); name=names.get(cid,''); conf=float(box.conf[0].item()); b=box.xyxy[0].cpu().numpy().astype(float)
                    thresholds={'ball':.01,'player':.10,'goalkeeper':.10,'referee':.15}
                    if conf < thresholds.get(name,1): continue
                    if name=='ball': balls.append((b,conf)); raw+=1
                    elif name in ('player','goalkeeper','referee'): xy.append(b); cf.append(conf); ci.append(cid)
            det=sv.Detections(xyxy=np.asarray(xy,dtype=np.float32),confidence=np.asarray(cf,dtype=np.float32),class_id=np.asarray(ci,dtype=int)) if xy else sv.Detections.empty()
            tracked=self.person_tracker.update_with_detections(det)
            for d in tracked:
                b=d[0].tolist(); conf=float(d[2]) if d[2] is not None else None; cid=int(d[3]); tid=d[4]
                if tid is None: continue
                tid=int(tid); name=names.get(cid,'')
                if name in ('player','goalkeeper'):
                    tracks['players'][fi][tid]={'bbox':b,'is_goalkeeper':name=='goalkeeper','detection_confidence':conf}
                elif name=='referee': tracks['referees'][fi][tid]={'bbox':b,'detection_confidence':conf}
            chosen=self._choose_ball(balls)
            if chosen is not None:
                b,c=chosen; self._accept_ball(b); real+=1
                tracks['ball'][fi][1]={'bbox':b.tolist(),'track_id':1,'conf':c,'interpolated':False,'predicted':False}
            else:
                self.ball_missing+=1
                if self.last_ball_bbox is not None and self.ball_velocity is not None and self.ball_missing<=8:
                    pb=self.last_ball_bbox.copy(); pb[[0,2]]+=self.ball_velocity[0]; pb[[1,3]]+=self.ball_velocity[1]
                    self.last_ball_bbox=pb; self.last_ball_center=self._center(pb); predicted+=1
                    tracks['ball'][fi][1]={'bbox':pb.tolist(),'track_id':None,'conf':None,'interpolated':True,'predicted':True}
        print(f"BALON V3 | candidatos {raw} | real {real}/{len(frames)} | predicho {predicted}")
        return tracks

    def interpolate_ball_positions(self,balls,max_gap=5):
        rows=[]; originals=[]
        for f in balls:
            e=f.get(1); rows.append(e['bbox'] if e else [np.nan]*4); originals.append(e)
        df=pd.DataFrame(rows,columns=['x1','y1','x2','y2']); it=df.interpolate(method='linear',limit_area='inside'); detected=df.notna().all(axis=1).to_numpy()
        i=0
        while i<len(df):
            if detected[i]: i+=1; continue
            s=i
            while i<len(df) and not detected[i]: i+=1
            if i-s>max_gap: it.iloc[s:i]=np.nan
        out=[]
        for n,row in enumerate(it.to_numpy()):
            if np.isnan(row).any(): out.append({})
            elif originals[n] is not None:
                e=originals[n].copy(); e['bbox']=row.tolist(); out.append({1:e})
            else: out.append({1:{'bbox':row.tolist(),'track_id':None,'conf':None,'interpolated':True,'predicted':False}})
        return out

    def add_position_to_tracks(self,tracks):
        for obj,frames in tracks.items():
            for f in frames:
                for _,e in f.items(): e['position']=get_center_of_bbox(e['bbox']) if obj=='ball' else get_foot_position(e['bbox'])

    def draw_ellipse(self,frame,bbox,color,tid=None):
        y=int(bbox[3]); x,_=get_center_of_bbox(bbox); w=max(1,get_bbox_width(bbox)); color=tuple(int(v) for v in color)
        cv2.ellipse(frame,(x,y),(w,max(1,int(.35*w))),0,-45,235,color,2)
        if tid is not None: cv2.putText(frame,str(tid),(x-10,y+25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),2)
        return frame
    def draw_triangle(self,frame,bbox,color):
        y=int(bbox[1]); x,_=get_center_of_bbox(bbox); pts=np.array([[x,y],[x-10,y-20],[x+10,y-20]])
        cv2.drawContours(frame,[pts],0,color,cv2.FILLED); cv2.drawContours(frame,[pts],0,(0,0,0),2); return frame
    def draw_annotations(self,frames,tracks,team_control):
        out=[]
        for i,src in enumerate(frames):
            f=src.copy()
            for tid,p in tracks['players'][i].items():
                f=self.draw_ellipse(f,p['bbox'],p.get('team_color',(128,128,128)),tid)
                if p.get('has_ball'): f=self.draw_triangle(f,p['bbox'],(0,0,255))
            for _,r in tracks['referees'][i].items(): f=self.draw_ellipse(f,r['bbox'],(0,255,255))
            for _,b in tracks['ball'][i].items(): f=self.draw_triangle(f,b['bbox'],(0,255,255) if b.get('predicted') else (0,255,0))
            out.append(f)
        return out
