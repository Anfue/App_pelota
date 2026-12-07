import os,sys,time,threading,webbrowser,urllib.request
from pathlib import Path
import multiprocessing
if __name__ == '__main__':
    multiprocessing.freeze_support()
    root=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
    os.chdir(root)
    sys.path.insert(0,str(Path(__file__).resolve().parent/'web'))
    if len(sys.argv)>1 and sys.argv[1]=='--detector':
        sys.argv.pop(1)
        from ai_match_analyzer.event_detector_v4_2 import main
        main()
        sys.exit(0)
    import tkinter as tk
    from tkinter import simpledialog
    os.environ.pop('GEMINI_API_KEY',None)
    w=tk.Tk(); w.withdraw()
    key=simpledialog.askstring('APP PELOTA','Pega tu clave Gemini (opcional). Obtener en https://aistudio.google.com/apikey',show='*',parent=w)
    w.destroy()
    if key and key.strip(): os.environ['GEMINI_API_KEY']=key.strip()
    from web.app import app
    from werkzeug.serving import make_server
    server=make_server('127.0.0.1',5000,app,threaded=True)
    print('APP PELOTA activo. Cierra esta ventana para salir.',flush=True)
    threading.Timer(1,lambda:webbrowser.open('http://127.0.0.1:5000/')).start()
    server.serve_forever()
