from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_file, abort
from clip_ai import media, analyze, thumbnail
import time
import sqlite3
from datetime import datetime, timezone
import shutil, hashlib, math
from report_ai import generate
import csv, json, subprocess, sys, uuid, threading, re, os

ROOT=Path(sys.executable).resolve().parent if getattr(sys,"frozen",False) else Path(__file__).resolve().parent.parent
def detector_command():
    if getattr(sys,"frozen",False): return [sys.executable,"--detector"]
    return [sys.executable,"-u",str(ROOT/"ai_match_analyzer/event_detector_v4_2.py")]
MATCHES=ROOT/'matches'; MATCHES.mkdir(exist_ok=True)
app=Flask(__name__)
lock=threading.Lock(); active={}
json_lock=threading.RLock(); live_status={}

def read(p,default):
    with json_lock:
        try: return json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError): return default

def write(p,data):
    with json_lock:
        tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
            for i in range(8):
                try: tmp.replace(p); return
                except PermissionError:
                    if i==7: raise
                    time.sleep(0.05*(i+1))
        finally:
            try: tmp.unlink(missing_ok=True)
            except OSError: pass

def report(d,**data):
    live_status[d.name]=data
    try: write(d/'web_status.json',data)
    except OSError as e: print('Aviso guardando progreso:',e,flush=True)

def original(d):
    return next((p for p in d.glob('original.*') if p.is_file() and not p.is_symlink() and p.suffix.lower() in {'.mp4','.mov','.avi','.mkv','.m4v','.webm'}),None)

def folder(jid):
    if not re.fullmatch(r'[\w-]+',jid): abort(404)
    p=MATCHES/jid
    if not p.is_dir() or p.resolve().parent!=MATCHES.resolve(): abort(404)
    return p

def status(d):
    s=live_status.get(d.name) or read(d/'web_status.json',{})
    if s.get('state')=='running' and d.name not in active:
        return dict(state='error',progress=0,message='Servidor reiniciado; comprueba el registro del análisis.')
    if s: return s
    if (d/'resumen.json').is_file() and (d/'candidatos.csv').is_file(): return dict(state='done',progress=100,message='Resultados disponibles')
    return dict(state='unknown',progress=0,message='Sin resultados completos todavía')

def clips(d):
    try:
        with (d/'candidatos.csv').open(encoding='utf-8-sig',newline='') as f:
            return [r for r in csv.DictReader(f) if re.fullmatch(r'clips/jugada_\d+_\d+s\.mp4',r.get('archivo','')) and (d/r['archivo']).is_file()]
    except OSError: return []

def worker(d,video):
    try:
        import cv2
        cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS); n=cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
        if fps<=0 or n<=0: raise ValueError('No se puede leer la duración del vídeo')
        duration=n/fps
        output=d/("detector_output_"+uuid.uuid4().hex)
        report(d,state="running",progress=0,message="Detectando jugadas")
        cmd=detector_command()+['--input',str(video),'--start','0','--duration',str(duration),'--output',str(output)]
        with (d/'analysis.log').open('a',encoding='utf-8') as log:
            with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'}) as p:
                for line in p.stdout:
                    log.write(line); log.flush()
                    m=re.search(r'Procesado ([\d.]+) s',line)
                    if m: report(d,state='running',progress=min(90,round(float(m[1])/duration*90,1)),message='Detectando jugadas')
                    elif line.startswith('Candidato'): report(d,state='running',progress=95,message='Extrayendo clips')
                if p.wait()!=0: raise RuntimeError('El detector terminó con error. Consulta analysis.log.')
        for name in ('clips','indicadores.csv','ventanas.csv','ventanas_cortas.csv','candidatos.csv','resumen.json'):
            if (d/name).exists(): (d/name).replace(d/(name+'.backup.'+uuid.uuid4().hex))
            (output/name).replace(d/name)
        if not (d/'resumen.json').exists(): raise RuntimeError('No se generó el resumen')
        report(d,state='done',progress=100,message='Análisis local terminado')
    except Exception as e: report(d,state='error',progress=0,message=str(e))
    finally:
        with lock: active.pop(d.name,None)

@app.get('/original/<jid>')
def full_video(jid):
    p=original(folder(jid))
    if not p: abort(404)
    return send_file(p,conditional=True)

@app.get('/')
def index(): return render_template('index.html')

@app.get('/api/matches')
def matches():
    out=[]
    for d in MATCHES.iterdir():
        if d.is_dir() and ((d/'resumen.json').exists() or (d/'web_status.json').exists() or d.name.startswith('prueba_eventos_local_v3') or d.name=='prueba_partido_completo'):
            out.append(dict(id=d.name,category=read(d/'match.json',{}).get('category',''),title=read(d/'match.json',{}).get('title',d.name.replace('_',' ')),status=status(d),summary=read(d/'resumen.json',{}),size=folder_size(d),created=d.stat().st_mtime))
    return jsonify(sorted(out,key=lambda x:x['title']))

@app.get('/api/matches/<jid>')
def detail(jid):
    d=folder(jid); return jsonify(title=read(d/'match.json',{}).get('title',d.name),can_retry=bool(original(d)) and status(d)['state'] in ('error','unknown'),status=status(d),summary=read(d/'resumen.json',{}),clips=clips(d),notes=read(d/'web_notes.json',{}),ai=read(d/'web_ai.json',{}),ai_status=ai_status(d),usage=read(d/'web_usage.json',{'requests':0}),key_ready=bool(os.getenv('GEMINI_API_KEY')), report_info=report_info(d), has_original=bool(original(d)), size=folder_size(d), category=read(d/'match.json',{}).get('category',''), teams=teams(d), expansion=expansion_info(d), has_indicators=(d/'indicadores.csv').is_file(), goals=goal_info(d))

@app.post('/api/matches/<jid>/notes')
def notes(jid):
    d=folder(jid); data=request.get_json() or {}; name=data.get('archivo');
    if name not in [r['archivo'] for r in clips(d)]: abort(400)
    with lock:
        allnotes=read(d/'web_notes.json',{}); allnotes[name]={'note':str(data.get('note',''))[:2000],'category':str(data.get('category',''))[:80],'side':data.get('side','Pendiente') if data.get('side') in ('Pendiente','A favor','En contra') else 'Pendiente','shared':bool(data.get('shared')),'keeper':bool(data.get('keeper'))}; write(d/'web_notes.json',allnotes)
    return jsonify(ok=True)

@app.get('/video/<jid>/<name>')
def video(jid,name):
    d=folder(jid)
    if 'clips/'+name not in [r['archivo'] for r in clips(d)]: abort(404)
    try: target,_=media(d/'clips'/name)
    except Exception: return jsonify(error='No se pudo convertir el vídeo. Comprueba FFmpeg y espacio en disco.'),500
    return send_file(target,conditional=True,mimetype='video/mp4')

@app.post('/api/upload')
def upload():
    f=request.files.get('video'); ext=Path(f.filename or '').suffix.lower() if f else ''
    if ext not in {'.mp4','.mov','.avi','.mkv','.m4v','.webm'}: return jsonify(error='Selecciona un vídeo compatible'),400
    with lock:
        if active or ai_active or report_active: return jsonify(error='Ya hay un análisis en ejecución desde la web'),409
        jid=str(uuid.uuid4()); d=MATCHES/jid; d.mkdir(); active[jid]=True
    try:
        video=d/('original'+ext); f.save(video)
        write(d/'match.json',dict(title=request.form.get('title','').strip()[:120] or f.filename, teams=clean_teams(request.form)))
        write(d/'web_status.json',dict(state='running',progress=0,message='Preparando vídeo'))
        threading.Thread(target=worker,args=(d,video),daemon=True).start()
    except Exception:
        with lock: active.pop(jid,None)
        raise
    return jsonify(job_id=jid)

@app.post('/api/matches/<jid>/retry')
def retry(jid):
    d=folder(jid)
    with lock:
        if active or ai_active or report_active: return jsonify(error='Hay otro análisis en ejecución'),409
        video=original(d)
        if not video or status(d)['state'] not in ('error','unknown') or (d/'resumen.json').exists() or clips(d):
            return jsonify(error='No se puede reintentar este partido sin riesgo de sobrescribir resultados'),400
        active[jid]=True
        report(d,state='running',progress=0,message='Preparando vídeo guardado')
        try: threading.Thread(target=worker,args=(d,video),daemon=True).start()
        except Exception:
            active.pop(jid,None); report(d,state='error',progress=0,message='No se pudo iniciar el detector'); raise
    return jsonify(ok=True)

@app.get('/poster/<jid>/<name>')
def poster(jid,name):
    d=folder(jid)
    if 'clips/'+name not in [r['archivo'] for r in clips(d)]: abort(404)
    try: p=thumbnail(d/'clips'/name)
    except Exception: abort(500)
    return send_file(p,conditional=True)

ai_active=set()

def ai_status(d):
    s=read(d/'web_ai_status.json',{})
    if s.get('state')=='running' and d.name not in ai_active:
        return dict(state='error',message='Análisis interrumpido por reinicio. Comprueba cuota antes de repetir.')
    return s


def ai_worker(d,names):
    try:
        for i,name in enumerate(names):
            write(d/'web_ai_status.json',dict(state='running',message=f'Analizando {i+1}/{len(names)}'))
            def stage(message):
                write(d/'web_ai_status.json',dict(state='running',message=f'{i+1}/{len(names)}: {message}'))
            stage('Preparando vídeo')
            target,_=media(d/name)
            def count():
                u=read(d/'web_usage.json',{'requests':0}); u['requests']+=1; write(d/'web_usage.json',u)
            result=analyze(target,os.getenv('GEMINI_MODEL','gemini-3.5-flash-lite'),count,stage,teams(d))
            cache=read(d/'web_ai.json',{}); cache[name]=result; write(d/'web_ai.json',cache)
            if i+1<len(names): time.sleep(5)
        write(d/'web_ai_status.json',dict(state='done',message='Análisis IA terminado'))
    except Exception as e:
        write(d/'web_ai_status.json',dict(state='error',message='Error de IA: '+type(e).__name__+'; '+re.sub(r'AIza[\w-]+','[clave oculta]',str(e))[:500]+'; sin reintento automático.'))
    finally:
        with lock: ai_active.discard(d.name)

@app.post('/api/matches/<jid>/ai')
def start_ai(jid):
    d=folder(jid); data=request.get_json() or {}
    if data.get('authorized') is not True: return jsonify(error='Confirma autorización de tratamiento externo'),400
    if not os.getenv('GEMINI_API_KEY'): return jsonify(error='Falta GEMINI_API_KEY en el CMD del servidor'),400
    with lock:
        if ai_active or active or report_active: return jsonify(error='Hay otro análisis en ejecución'),409
        cache=read(d/'web_ai.json',{}); names=[r['archivo'] for r in clips(d) if r['archivo'] not in cache and read(d/'web_notes.json',{}).get(r['archivo'],{}).get('category')!='Sin relevancia' and (data.get('archivo') is None or r['archivo']==data.get('archivo'))]
        if not names: return jsonify(error='No hay clips pendientes'),400
        names=names[:50]
        ai_active.add(d.name); write(d/'web_ai_status.json',dict(state='running',message='Preparando clips'))
        threading.Thread(target=ai_worker,args=(d,names),daemon=True).start()
    return jsonify(ok=True,count=len(names))

report_active=set()

def folder_size(d):
    total=0
    for root, dirs, names in os.walk(d):
        for name in names:
            try: total+=(Path(root)/name).stat().st_size
            except OSError: pass
    return total

@app.get('/api/storage')
def storage():
    return jsonify(free=shutil.disk_usage(MATCHES).free)

def payload(d):
    cache=read(d/'web_ai.json',{}); notes=read(d/'web_notes.json',{})
    rows=[]
    for r in clips(d):
        name=r['archivo']; n=notes.get(name,{})
        if n.get('category')=='Sin relevancia' and not n.get('note','').strip(): continue
        rows.append(dict(clip=name,inicio=r.get('clip_inicio_s'),fin=r.get('clip_fin_s'),analisis=cache.get(name),entrenador={k:v for k,v in n.items() if k in ('note','category','side','keeper')}))
    return dict(contexto=teams(d),goles_confirmados=goal_info(d),jugadas=rows,total_clips=len(clips(d)))

def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def report_info(d):
    saved=read(d/'web_report.json',{}); data=payload(d)
    return dict(saved=saved, running=d.name in report_active, ready=any(x['analisis'] or x['entrenador'].get('note') for x in data['jugadas']) and status(d).get('state')=='done', stale=bool(saved) and saved.get('fingerprint')!=fingerprint(data), error=read(d/'web_report_error.json',{}).get('error',''))

@app.post('/api/matches/<jid>/report')
def start_report(jid):
    d=folder(jid); req=request.get_json() or {}
    if req.get('authorized') is not True or not os.getenv('GEMINI_API_KEY'): return jsonify(error='Se requiere autorización y clave Gemini'),400
    with lock:
        if active or ai_active or report_active: return jsonify(error='Hay un análisis en ejecución'),409
        info=report_info(d)
        if not info['ready']: return jsonify(error='Analiza todas las jugadas primero'),400
        if info['saved'] and not req.get('regenerate'): return jsonify(error='Ya existe un informe'),409
        data=payload(d); report_active.add(jid); write(d/'web_report_error.json',{})
    def run():
        try:
            def count():
                u=read(d/'web_usage.json',{'requests':0}); u['requests']+=1; write(d/'web_usage.json',u)
            result=generate(data,count); result.update(fingerprint=fingerprint(data),created=time.strftime('%Y-%m-%d %H:%M'),clips=len(data['jugadas']), snapshot=data); old=read(d/'web_report.json',{});
            if old: write(d/('web_report_previous_'+str(time.time_ns())+'.json'),old)
            write(d/'web_report.json',result)
        except Exception as e: write(d/'web_report_error.json',{'error':'Error de informe: '+type(e).__name__+'; sin reintento automático.'})
        finally:
            with lock: report_active.discard(jid)
    threading.Thread(target=run,daemon=True).start()
    return jsonify(ok=True)

@app.post('/api/matches/<jid>/manage')
def manage(jid):
    d=folder(jid); req=request.get_json() or {}; action=req.get('action')
    with lock:
        if active or ai_active or report_active: return jsonify(error='Espera a que terminen los análisis'),409
        if action=='rename':
            title=str(req.get('title','')).strip()[:120]
            if not title: return jsonify(error='Nombre vacío'),400
            meta=read(d/'match.json',{}); meta.update(title=title,category=str(req.get('category',''))[:80]); write(d/'match.json',meta)
        elif action=='teams':
            meta=read(d/'match.json',{}); meta['teams']=clean_teams(req); write(d/'match.json',meta)
        elif action=='original':
            if req.get('confirm') is not True or status(d).get('state')!='done' or not clips(d): return jsonify(error='Solo se permite liberar vídeos de partidos terminados con clips'),400
            p=original(d)
            if p: p.unlink()
        elif action=='delete':
            if req.get('confirm') is not True or d.is_symlink(): return jsonify(error='Confirmación necesaria'),400
            try: shutil.rmtree(d)
            except OSError: return jsonify(error='No se pudo completar el borrado; cierra los vídeos y revisa la carpeta'),409
            live_status.pop(jid,None)
        else: return jsonify(error='Acción desconocida'),400
    return jsonify(ok=True)

def clean_teams(data):
    result={k:str(data.get(k,'')).strip()[:100] for k in ('local','visitor','local_color','visitor_color')}
    result['ours']=data.get('ours') if data.get('ours') in ('local','visitor') else ''
    for k in ('local_goals','visitor_goals'):
        v=str(data.get(k,'')).strip(); result[k]=int(v) if v.isdigit() and len(v)<=2 else None
    return result

def teams(d):
    return read(d/'match.json',{}).get('teams',{})

@app.post('/api/matches/<jid>/manual')
def manual(jid):
    d=folder(jid); req=request.get_json() or {}
    try:
        t=float(req['time']); before=float(req.get('before',20)); after=float(req.get('after',10))
        if not all(map(math.isfinite,(t,before,after))) or t<0 or not 0<=before<=40 or not 1<=after<=30: raise ValueError()
    except (ValueError,TypeError,KeyError): return jsonify(error='Tiempo inválido'),400
    with lock:
        if active or ai_active or report_active: return jsonify(error='Espera a que terminen los análisis'),409
        source=original(d)
        if not source or status(d).get('state')!='done': return jsonify(error='Se requiere el vídeo original y análisis terminado'),400
        active[jid]=True
    target=None; committed=False
    try:
        import cv2, imageio_ffmpeg
        cap=cv2.VideoCapture(str(source)); fps=cap.get(cv2.CAP_PROP_FPS); n=cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
        if fps<=0 or n<=0 or t>=n/fps: return jsonify(error='Momento fuera del vídeo'),400
        start=max(0,t-before); end=min(n/fps,t+after)
        if end-start<2: return jsonify(error='Clip demasiado corto'),400
        path=d/'candidatos.csv'
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f); fields=list(reader.fieldnames or []); rows=list(reader)
        idx=max([int(m[1]) for r in rows if (m:=re.fullmatch(r'clips/jugada_(\d+)_\d+s\.mp4',r.get('archivo','')))] or [0])+1
        name=f'jugada_{idx:03d}_{start:.0f}s.mp4'; target=d/'clips'/name; target.parent.mkdir(exist_ok=True)
        if target.exists(): raise RuntimeError('Nombre de clip ocupado')
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-n','-ss',str(start),'-i',str(source),'-t',str(end-start),'-an','-c:v','libx264','-preset','veryfast','-crf','23','-pix_fmt','yuv420p',str(target)],check=True,capture_output=True,timeout=300)
        if not target.is_file() or not target.stat().st_size: raise RuntimeError('Clip vacío')
        row=dict(archivo='clips/'+name,inicio_s=start,fin_s=end,clip_inicio_s=start,clip_fin_s=end,duracion_s=end-start,score='',origen='manual')
        fields=list(dict.fromkeys(fields+list(row))); tmp=path.with_suffix('.manual.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows+[row])
        tmp.replace(path); committed=True
        notes=read(d/'web_notes.json',{}); notes[row['archivo']]=dict(category=str(req.get('category','Sin clasificar'))[:80],side=req.get('side') if req.get('side') in ('A favor','En contra') else 'Pendiente',note='Añadida manualmente',shared=False,keeper=False); write(d/'web_notes.json',notes)
        summary=read(d/'resumen.json',{}); summary.update(candidatos=len(rows)+1,segundos_clips=sum(float(r.get('duracion_s') or 0) for r in rows+[row]),solicitudes_gemini_estimadas=len(rows)+1); write(d/'resumen.json',summary)
        return jsonify(ok=True)
    except Exception as e:
        if target and not committed: target.unlink(missing_ok=True)
        return jsonify(error='Error al añadir jugada: '+type(e).__name__),500
    finally:
        with lock: active.pop(jid,None)


MODES={'fast':(.40,25,.5),'complete':(.30,50,.65),'deep':(.25,80,1.0)}

def expansion_info(d):
    info=read(d/'web_expansion.json',{})
    if info.get('state')=='running' and d.name not in active:
        return dict(state='error',message='Ampliación interrumpida. Puedes repetirla.')
    return info

def interval(row):
    a,b=float(row['clip_inicio_s']),float(row['clip_fin_s'])
    if not math.isfinite(a) or not math.isfinite(b) or a<0 or b<=a: raise ValueError('Intervalo inválido')
    return a,b

def merge_expansion(d,out):
    path=d/'candidatos.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); fields=list(reader.fieldnames or []); rows=list(reader)
    with (out/'candidatos.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); fields=list(dict.fromkeys(fields+list(reader.fieldnames or [])+['origen'])); new=list(reader)
    intervals=[interval(r) for r in rows]; added=[]; copied=[]
    idx=max([int(m[1]) for r in rows if (m:=re.fullmatch(r'clips/jugada_(\d+)_\d+s\.mp4',r.get('archivo','')))] or [0])
    tmp=d/('candidatos.'+uuid.uuid4().hex+'.tmp'); committed=False
    try:
        for r in new:
            a,b=interval(r)
            if any(a >= x-2 and b <= y+2 for x,y in intervals): continue
            # Preserve extensions with at least 8 seconds of previously unseen context.
            covered=[]
            for x,y in sorted(intervals):
                lo,hi=max(a,x),min(b,y)
                if hi<=lo: continue
                if covered and lo<=covered[-1][1]: covered[-1][1]=max(covered[-1][1],hi)
                else: covered.append([lo,hi])
            if covered and b-a-sum(y-x for x,y in covered)<8: continue
            if not re.fullmatch(r'clips/jugada_\d+_\d+s\.mp4',r['archivo']): raise ValueError('Nombre inválido')
            src=out/r['archivo']
            if not src.is_file() or not src.stat().st_size: raise ValueError('Clip vacío')
            while True:
                idx+=1; name=f'clips/jugada_{idx:03d}_{a:.0f}s.mp4'; dest=d/name
                if not dest.exists(): break
            copied.append(dest); shutil.copy2(src,dest)
            added.append(dict(r,archivo=name,origen='v4.2')); intervals.append((a,b))
        if not added: return 0
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows+added)
        tmp.replace(path); committed=True
        summary=read(d/'resumen.json',{}); summary.update(candidatos=len(rows)+len(added),segundos_clips=sum(b-a for a,b in intervals),solicitudes_gemini_estimadas=len(rows)+len(added)); write(d/'resumen.json',summary)
        return len(added)
    finally:
        tmp.unlink(missing_ok=True)
        if not committed:
            for p in copied: p.unlink(missing_ok=True)

def expansion_worker(d,video,mode,reuse):
    out=d/('expansion_'+uuid.uuid4().hex)
    def update(**kw): write(d/'web_expansion.json',kw)
    try:
        import cv2
        cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS); n=cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
        if fps<=0 or n<=0: raise ValueError('Vídeo inválido')
        duration=n/fps; threshold,limit,rate=MODES[mode]
        cmd=detector_command()+['--input',str(video),'--start','0','--duration',str(duration),'--min-score',str(threshold),'--max-clips',str(limit),'--clips-per-minute',str(rate),'--output',str(out)]
        if reuse: cmd+=['--reuse-indicators',str(d/'indicadores.csv')]
        count=0
        with (d/'expansion.log').open('a',encoding='utf-8') as log:
            with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
                for line in proc.stdout:
                    log.write(line); log.flush()
                    if line.startswith('Candidato'): count+=1; update(state='running',message=f'Extrayendo candidatos: {count}')
                    elif line.startswith('Procesado'): update(state='running',message=line.strip())
                if proc.wait(): raise RuntimeError('Detector falló; consulta expansion.log')
        with lock:
            added=merge_expansion(d,out)
            if not reuse:
                for name in ('indicadores.csv','ventanas.csv','ventanas_cortas.csv'):
                    tmp=d/(name+'.'+uuid.uuid4().hex+'.tmp'); shutil.copy2(out/name,tmp); tmp.replace(d/name)
        update(state='done',message=f'Ampliación terminada: {added} clips nuevos',added=added)
        shutil.rmtree(out,ignore_errors=True)
    except Exception as e: update(state='error',message=str(e))
    finally:
        with lock: active.pop(d.name,None)

@app.post('/api/matches/<jid>/expand')
def expand(jid):
    d=folder(jid); req=request.get_json() or {}; mode=req.get('mode'); reuse=req.get('reuse') is True
    with lock:
        if active or ai_active or report_active: return jsonify(error='Hay otro análisis en ejecución'),409
        video=original(d)
        if mode not in MODES or not video or status(d).get('state')!='done' or not (d/'candidatos.csv').is_file(): return jsonify(error='Se requiere partido terminado y vídeo original'),400
        if reuse and not (d/'indicadores.csv').is_file(): return jsonify(error='No hay indicadores previos'),400
        if not getattr(sys,'frozen',False) and not (ROOT/'ai_match_analyzer/event_detector_v4_2.py').is_file(): return jsonify(error='Falta detector V4.2'),400
        active[jid]=True
        try:
            write(d/'web_expansion.json',dict(state='running',message='Preparando ampliación'))
            threading.Thread(target=expansion_worker,args=(d,video,mode,reuse),daemon=True).start()
        except Exception:
            active.pop(jid,None); raise
    return jsonify(ok=True)


def goal_info(d):
    rows=clips(d); result=[]
    for g in read(d/'web_goals.json',[]):
        t=g['time']; result.append(dict(g, covered=[r['archivo'] for r in rows if interval(r)[0]<=t<interval(r)[1]]))
    return result

@app.post('/api/matches/<jid>/goals')
def save_goals(jid):
    d=folder(jid); data=request.get_json() or {}; goals=data.get('goals')
    if not isinstance(goals,list) or len(goals)>100: return jsonify(error='Lista inválida'),400
    clean=[]
    try:
        for g in goals:
            t=float(g['time'])
            if not math.isfinite(t) or t<0: raise ValueError()
            clean.append(dict(time=t,official=str(g.get('official',''))[:20],label=str(g.get('label',''))[:120]))
    except (ValueError,TypeError,KeyError,AttributeError): return jsonify(error='Gol inválido'),400
    with lock: write(d/'web_goals.json',sorted(clean,key=lambda g:g['time']))
    return jsonify(ok=True,goals=goal_info(d))

# Local learning data stays inside the ignored matches directory.
def learning_db():
    db=sqlite3.connect(MATCHES/'learning.sqlite3',timeout=15)
    db.execute('CREATE TABLE IF NOT EXISTS examples (match_id TEXT, clip TEXT, revision INTEGER, data TEXT NOT NULL, PRIMARY KEY(match_id,clip,revision))')
    return db

@app.route('/api/learning',methods=['GET','POST'])
def learning():
    from contextlib import closing
    with closing(learning_db()) as db:
        if request.method=='POST':
            x=request.get_json(silent=True) or {}; d=folder(str(x.get('match_id','')))
            row=next((r for r in clips(d) if r['archivo']==x.get('clip')),None)
            if row is None: return jsonify(error='Clip no disponible'),400
            category=x.get('category'); allowed={'Gol','Ocasión de gol','Aproximación','Sin relevancia','Parada','Tarjeta amarilla','Tarjeta roja','Otra jugada'}
            if category not in allowed or x.get('confirmed') is not True: return jsonify(error='Selecciona una categoría y confirma la revisión'),400
            tags=x.get('tags',[])
            if not isinstance(tags,list) or any(not isinstance(t,str) for t in tags): return jsonify(error='Etiquetas inválidas'),400
            start,end=float(row['clip_inicio_s']),float(row['clip_fin_s'])
            instant=x.get('instant')
            if instant is not None:
                try: instant=float(instant)
                except (TypeError,ValueError): return jsonify(error='Segundo inválido'),400
                if not math.isfinite(instant) or not start<=instant<=end: return jsonify(error='El segundo debe estar dentro del clip'),400
            data=dict(match_id=d.name,clip=row['archivo'],start=start,end=end,instant=instant,category=category,tags=[t.strip()[:80] for t in tags[:20] if t.strip()],side=str(x.get('side','Pendiente'))[:30],note=str(x.get('note',''))[:2000],keeper=bool(x.get('keeper')),ai=read(d/'web_ai.json',{}).get(row['archivo']),clip_sha256=None,validated_at=datetime.now(timezone.utc).isoformat())
            h=hashlib.sha256()
            with (d/row['archivo']).open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
            data['clip_sha256']=h.hexdigest()
            with db:
                db.execute('BEGIN IMMEDIATE')
                rev=db.execute('SELECT COALESCE(MAX(revision),0)+1 FROM examples WHERE match_id=? AND clip=?',(d.name,row['archivo'])).fetchone()[0]
                data['revision']=rev
                db.execute('INSERT INTO examples VALUES (?,?,?,?)',(d.name,row['archivo'],rev,json.dumps(data,ensure_ascii=False)))
            return jsonify(ok=True,revision=rev)
        rows=[json.loads(r[0]) for r in db.execute('SELECT e.data FROM examples e JOIN (SELECT match_id,clip,MAX(revision) AS rev FROM examples GROUP BY match_id,clip) l ON e.match_id=l.match_id AND e.clip=l.clip AND e.revision=l.rev')]
        for r in rows:
            r['available']=(MATCHES/r['match_id']/r['clip']).is_file()
        return jsonify(examples=rows,revisions=db.execute('SELECT COUNT(*) FROM examples').fetchone()[0])

if __name__=='__main__': app.run(host='127.0.0.1',port=5000,debug=False,threaded=True)
