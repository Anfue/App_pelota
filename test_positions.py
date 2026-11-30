import cv2
import json
import numpy as np
from pathlib import Path
from camera_movement_estimator import CameraMovementEstimator

VIDEO=Path("input_videos/08fd33_4.mp4")
CAL=Path("calibrations/field_calibration.json")
OUT=Path("output_videos/positions_check.mp4")

def main():
    cap=cv2.VideoCapture(str(VIDEO))
    fps=cap.get(cv2.CAP_PROP_FPS) or 50.0
    frames=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        frames.append(f)
    cap.release()

    est=CameraMovementEstimator(frames[0])
    transforms=est.get_camera_movement(frames,fps=fps)

    with CAL.open("r",encoding="utf-8") as f:
        d=json.load(f)
    Hif=np.asarray(d["homography_image_to_field"],dtype=np.float32)

    out=OUT
    out.parent.mkdir(parents=True,exist_ok=True)
    h,w=frames[0].shape[:2]
    wr=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))

    # Centro del campo: proyectamos REF -> FRAME para comprobar visualmente.
    field_center=np.array([[[52.5,32.5]]],dtype=np.float32)
    Hfi=np.linalg.inv(Hif).astype(np.float32)
    center_ref=cv2.perspectiveTransform(field_center,Hfi)

    for i,frame in enumerate(frames):
        f=frame.copy()
        p=cv2.perspectiveTransform(center_ref,transforms[i].astype(np.float32))[0,0]
        cv2.circle(f,(int(p[0]),int(p[1])),12,(255,255,255),3)
        cv2.putText(f,"CENTRO DEL CAMPO SEGUIDO",(25,45),
                    cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
        wr.write(f)
    wr.release()
    print("PRUEBA TERMINADA")
    print("Creado:",OUT)
    print("NO ejecutes main.py todavia.")
    print("Pasame positions_check.mp4")

if __name__=="__main__":
    main()
