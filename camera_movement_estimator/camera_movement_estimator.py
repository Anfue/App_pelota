import cv2
import json
import numpy as np
from pathlib import Path

class CameraMovementEstimator:
    """
    Movimiento de cámara basado en una imagen de referencia calibrada.
    Devuelve una homografía REF -> FRAME por cada frame.
    """
    def __init__(self, frame=None,
                 calibration_path="calibrations/field_calibration.json"):
        self.calibration_path = Path(calibration_path)
        self.reference_time_seconds = 10.0
        if self.calibration_path.exists():
            with self.calibration_path.open("r", encoding="utf-8") as f:
                d=json.load(f)
            self.reference_time_seconds=float(d.get("frame_time_seconds",10.0))

        self.detector=cv2.SIFT_create(nfeatures=5000)
        self.matcher=cv2.BFMatcher(cv2.NORM_L2)

        self._ref_gray = None
        self._ref_mask = None
        self._ref_kp = None
        self._ref_des = None

    def set_reference_frame(self, frame):
        if frame is None:
            raise ValueError("El frame de referencia no puede ser None.")
        self._ref_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._ref_mask = self._mask(self._ref_gray)
        self._ref_kp, self._ref_des = self.detector.detectAndCompute(
            self._ref_gray, self._ref_mask
        )
        if self._ref_des is None:
            raise RuntimeError("No hay rasgos suficientes en el frame de referencia.")

    def _mask(self, gray):
        h,w=gray.shape
        mask=np.zeros_like(gray)
        cv2.rectangle(mask,(0,int(h*.30)),(w-1,h-1),255,-1)
        return mask

    def _estimate(self, ref_gray, gray, ref_kp, ref_des, mask):
        kp,des=self.detector.detectAndCompute(gray,mask)
        if des is None or ref_des is None:
            return None,0
        pairs=self.matcher.knnMatch(ref_des,des,k=2)
        good=[]
        for pair in pairs:
            if len(pair)==2 and pair[0].distance < .72*pair[1].distance:
                good.append(pair[0])
        if len(good)<10:
            return None,len(good)
        src=np.float32([ref_kp[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst=np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H,inliers=cv2.findHomography(src,dst,cv2.RANSAC,4.0)
        nin=int(inliers.sum()) if inliers is not None else 0
        if H is None or nin<8:
            return None,nin
        return H,nin

    def get_camera_movement(self, frames, read_from_stub=False, stub_path=None, fps=50.0):
        if not frames:
            return []
        if self._ref_gray is None:
            ref_no=min(max(int(self.reference_time_seconds*fps),0),len(frames)-1)
            self.set_reference_frame(frames[ref_no])

        ref_gray = self._ref_gray
        mask = self._ref_mask
        ref_kp = self._ref_kp
        ref_des = self._ref_des

        transforms=[]
        last=np.eye(3,dtype=np.float64)
        for frame in frames:
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            H,_=self._estimate(ref_gray,gray,ref_kp,ref_des,mask)
            if H is not None:
                last=H
            transforms.append(last.copy())
        return transforms

    def add_adjust_positions_to_tracks(self, tracks, camera_movement_per_frame):
        # Convierte posiciones del frame actual a coordenadas de la imagen
        # de referencia, usando la inversa de REF -> FRAME.
        for obj, object_tracks in tracks.items():
            for frame_num, frame_tracks in enumerate(object_tracks):
                if frame_num >= len(camera_movement_per_frame):
                    continue
                H=camera_movement_per_frame[frame_num]
                try:
                    inv=np.linalg.inv(H)
                except np.linalg.LinAlgError:
                    inv=np.eye(3)
                for _,info in frame_tracks.items():
                    p=info.get("position")
                    if p is None:
                        continue
                    arr=np.array([[[float(p[0]),float(p[1])]]],dtype=np.float32)
                    q=cv2.perspectiveTransform(arr,inv.astype(np.float32))[0,0]
                    info["position_adjusted"]=(float(q[0]),float(q[1]))

    def draw_camera_movement(self, frames, camera_movement_per_frame):
        # No ensuciamos el vídeo final con números de movimiento.
        return frames
