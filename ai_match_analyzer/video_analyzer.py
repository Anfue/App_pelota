import argparse
import os
import time
from pathlib import Path
import tempfile
import cv2
from google import genai

ROOT = Path(__file__).resolve().parent.parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=ROOT/'input_videos'/'08fd33_4.mp4')
    p.add_argument('--start', type=float, default=48)
    p.add_argument('--duration', type=float, default=10)
    p.add_argument('--model', default='gemini-3.5-flash')
    a = p.parse_args()
    if not os.environ.get('GEMINI_API_KEY'):
        raise SystemExit('Falta GEMINI_API_KEY en esta ventana de CMD.')
    if a.start < 0 or a.duration <= 0 or a.duration > 30:
        raise SystemExit('Inicio >= 0 y duracion entre 0 y 30 segundos.')
    cap = cv2.VideoCapture(str(a.input))
    if not cap.isOpened():
        raise SystemExit(f'No se puede abrir {a.input}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release(); raise SystemExit('FPS no valido')
    out = ROOT/'matches'/'prueba_ia'
    out.mkdir(parents=True, exist_ok=True)
    clip = out/'jugada.mp4'
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    n = 0
    try:
        if not writer.isOpened(): raise RuntimeError('No se puede crear el clip')
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(a.start*fps))
        for _ in range(round(a.duration*fps)):
            ok, frame = cap.read()
            if not ok: break
            writer.write(frame); n += 1
    finally:
        cap.release(); writer.release()
    if not n: raise SystemExit('No se han extraido fotogramas.')
    print(f'Clip local: {clip} ({n/fps:.1f} s)')
    print('Se enviara este clip a Google Gemini. Comprueba autorizacion, privacidad y cuota gratuita del proyecto.')
    if input('Escribe SI para autorizar el envio: ').strip().upper() != 'SI': return
    client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    remote = None
    try:
        remote = client.files.upload(file=clip)
        for _ in range(120):
            state = getattr(remote.state, 'name', str(remote.state))
            if state == 'ACTIVE': break
            if state == 'FAILED': raise RuntimeError('Gemini no pudo procesar el clip')
            time.sleep(2)
            remote = client.files.get(name=remote.name)
        else: raise TimeoutError('Tiempo de procesamiento agotado')
        prompt = f'''Analiza esta secuencia de futbol como asistente de un entrenador. El clip comienza en el segundo {a.start} del video original. Responde en castellano. Describe cronologicamente solo acciones visibles, con tiempos relativos al clip aproximados. Identifica equipos por colores solo si son distinguibles. Separa hechos observados, posibles aciertos, posibles errores tacticos, recomendaciones y limitaciones. No inventes dorsales, identidades, resultado, posesion, pases ni trayectoria del balon si no se distinguen. No atribuyas culpa individual sin evidencia. Indica certeza alta, media o baja por observacion y explica por que. Si el balon no se ve, dilo. No confundas una hipotesis tactica con un hecho.'''
        response = client.models.generate_content(model=a.model, contents=[remote,prompt])
        report = response.text
        if not report: raise RuntimeError('Respuesta sin texto')
        (out/'informe_ia.txt').write_text(report, encoding='utf-8')
        print(report)
        print('Informe:', out/'informe_ia.txt')
    finally:
        if remote is not None:
            try: client.files.delete(name=remote.name)
            except Exception as e: print('Aviso: no se pudo eliminar el archivo remoto:', e)

if __name__ == '__main__':
    main()
