import cv2
from pathlib import Path
from ultralytics import YOLO

VIDEO=Path("input_videos/prueba_balon_2min.mp4")
MODEL=Path("models/best.pt")
OUTPUT=Path("output_videos/ball_candidates_check.mp4")
YOLO_CONF=0.01

def main():
    if not VIDEO.exists():
        print("ERROR: no encuentro", VIDEO); return
    cap=cv2.VideoCapture(str(VIDEO))
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    out=cv2.VideoWriter(str(OUTPUT),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    model=YOLO(str(MODEL))
    frames_ball=0; candidates=0; confs=[]; processed=0
    print("Analizando candidatos BALL sin filtro del tracker...")
    while True:
        ok,frame=cap.read()
        if not ok: break
        result=model.predict(frame,conf=YOLO_CONF,verbose=False)[0]
        found=0
        if result.boxes is not None:
            for box in result.boxes:
                cid=int(box.cls[0].item())
                if result.names.get(cid,"")!="ball": continue
                conf=float(box.conf[0].item())
                x1,y1,x2,y2=box.xyxy[0].cpu().numpy().astype(int).tolist()
                found+=1; candidates+=1; confs.append(conf)
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)
                cv2.putText(frame,f"BALL {conf:.2f}",(x1,max(25,y1-8)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
        if found: frames_ball+=1
        cv2.putText(frame,f"Candidatos BALL: {found}",(25,45),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
        out.write(frame); processed+=1
        if processed%300==0 and total:
            print(f"{processed}/{total} ({processed/total*100:.1f}%)")
    cap.release(); out.release()
    pct=frames_ball/processed*100 if processed else 0
    avg=sum(confs)/len(confs) if confs else 0
    mx=max(confs) if confs else 0
    print("\n========================================")
    print("RESULTADO DIAGNOSTICO BALON")
    print("========================================")
    print(f"Frames analizados: {processed}")
    print(f"Frames con candidato BALL: {frames_ball} ({pct:.1f}%)")
    print(f"Candidatos BALL totales: {candidates}")
    print(f"Confianza media: {avg:.3f}")
    print(f"Confianza maxima: {mx:.3f}")
    print(f"Video: {OUTPUT}")
    print("========================================")
    print("Pasame estas lineas y ball_candidates_check.mp4")

if __name__=="__main__":
    main()
