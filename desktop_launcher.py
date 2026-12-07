import os, sys, subprocess, webbrowser, time, urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import simpledialog
root=Path(__file__).resolve().parent
if not os.environ.get('GEMINI_API_KEY'):
    window=tk.Tk(); window.withdraw()
    key=simpledialog.askstring('APP PELOTA','Clave Gemini para esta sesion (opcional). Obtener en https://aistudio.google.com/apikey',show='*',parent=window)
    window.destroy()
    if key and key.strip(): os.environ['GEMINI_API_KEY']=key.strip()
url='http://127.0.0.1:5000/'
try:
    urllib.request.urlopen(url,timeout=1).close()
except Exception: pass
else:
    print('Puerto 5000 ocupado. Cierra el servidor anterior antes de iniciar.')
    sys.exit(1)
p=subprocess.Popen([sys.executable,str(root/'web/app.py')],cwd=root)
try:
    for _ in range(60):
        if p.poll() is not None: sys.exit(1)
        try:
            urllib.request.urlopen(url,timeout=1).close(); webbrowser.open(url); break
        except Exception: time.sleep(0.5)
    else: print('Servidor no disponible. Revisa la consola.'); sys.exit(1)
    print('APP PELOTA activo. Cierra esta ventana para detenerlo.')
    p.wait()
finally:
    if p.poll() is None: p.terminate(); p.wait()
