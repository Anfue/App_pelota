import argparse, json, shutil, time, subprocess
from pathlib import Path
import cv2
import numpy as np

from ball_tracker_v3_full import TrackerV3
from team_assigner import TeamAssigner
from analytics import PossessionAnalyzer

CHUNK_SIZE = 200
SAMPLE_SECONDS = 0.5


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--job-dir', required=True)
    args = ap.parse_args()

    input_path = Path(args.input).resolve()
    job_dir = Path(args.job_dir).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    status_path = job_dir / 'status.json'
    timeline_path = job_dir / 'timeline.json'
    summary_path = job_dir / 'summary.json'
    output_video = job_dir / 'analysis.mp4'

    def status(state, progress=0, message='', **extra):
        payload = {'state': state, 'progress': round(float(progress), 1), 'message': message}
        payload.update(extra)
        write_json(status_path, payload)

    try:
        status('starting', 0, 'Abriendo vídeo…')
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError('No se pudo abrir el vídeo.')

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps else 0

        writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        tracker = TrackerV3('models/best.pt', conf=0.01)
        team_assigner = TeamAssigner()
        possession = PossessionAnalyzer(max_ball_distance=80, keep_ball_distance=105, confirm_frames=4, max_free_frames=12, history_size=15)

        teams_ready = False
        processed = 0
        next_sample_frame = 0
        sample_step = max(1, int(round(fps * SAMPLE_SECONDS)))
        timeline = []
        touches = {}
        last_possessor = None
        started = time.time()

        status('processing', 0, 'Analizando partido…', fps=fps, total_frames=total_frames, duration=duration)

        while True:
            frames = []
            for _ in range(CHUNK_SIZE):
                ok, frame = cap.read()
                if not ok: break
                frames.append(frame)
            if not frames: break

            tracks = tracker.get_object_tracks(frames, read_from_stub=False, stub_path=None)
            tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'], max_gap=5)
            tracker.add_position_to_tracks(tracks)

            if not teams_ready:
                for local_i, players in enumerate(tracks['players']):
                    if len(players) >= 4:
                        try:
                            team_assigner.assign_team_color(frames[local_i], players)
                            teams_ready = True
                            break
                        except Exception:
                            pass

            controls = []
            for local_i, players in enumerate(tracks['players']):
                if teams_ready:
                    for pid, info in players.items():
                        if info.get('is_goalkeeper', False):
                            continue
                        team = team_assigner.get_player_team(frames[local_i], info['bbox'], pid)
                        info['team'] = team if team in (1,2) else 0
                        info['team_color'] = tuple(int(v) for v in team_assigner.team_colors[team]) if team in (1,2) else (128,128,128)
                    for pid, info in players.items():
                        if info.get('is_goalkeeper', False):
                            continue
                        # ya asignado arriba
                else:
                    for info in players.values():
                        info['team'] = 0; info['team_color'] = (128,128,128)

                ball = tracks['ball'][local_i].get(1)
                ball_bbox = ball.get('bbox') if ball else None
                result = possession.update(players, ball_bbox)
                possession.register_frame(result)
                pid = result.get('player_id')
                team = result.get('team')
                if pid is not None and pid in players:
                    players[pid]['has_ball'] = True
                if pid is not None and pid != last_possessor and result.get('status') in ('acquired','changed'):
                    touches[pid] = touches.get(pid, 0) + 1
                if pid is not None:
                    last_possessor = pid
                controls.append(team if team in (1,2) else 0)

                global_frame = processed + local_i
                if global_frame >= next_sample_frame:
                    pct = possession.get_possession_percentages()
                    visible = {}
                    for p_id, info in players.items():
                        visible[str(p_id)] = {
                            'player_id': p_id,
                            'team': info.get('team',0),
                            'is_goalkeeper': bool(info.get('is_goalkeeper',False)),
                            'has_ball': bool(info.get('has_ball',False)),
                            'touches': touches.get(p_id,0),
                            'speed_kmh': None,
                            'max_speed_kmh': None,
                            'distance_m': None,
                            'possession_seconds': None,
                        }
                    timeline.append({
                        'frame': global_frame,
                        'time': global_frame / fps,
                        'team_1_possession': pct.get(1,0),
                        'team_2_possession': pct.get(2,0),
                        'unknown_frames': possession.unknown_frames,
                        'players': visible,
                    })
                    next_sample_frame += sample_step

            annotated = tracker.draw_annotations(frames, tracks, np.asarray(controls))
            for f in annotated: writer.write(f)
            processed += len(frames)
            progress = processed / total_frames * 100 if total_frames else 0

            # Guardado incremental: si se interrumpe, conservamos los datos ya calculados.
            write_json(timeline_path, {'sample_interval': SAMPLE_SECONDS, 'timeline': timeline})
            elapsed = max(0.1, time.time() - started)
            eta = elapsed * (100-progress) / max(progress,0.1)
            status('processing', progress, 'Analizando partido…', processed_frames=processed, total_frames=total_frames, eta_seconds=round(eta))

            del frames, annotated, tracks

        cap.release(); writer.release()

        # OpenCV escribe MPEG-4/mp4v. Chrome puede no reproducirlo.
        # Convertimos el resultado final a H.264 + faststart para la web.
        web_video = job_dir / 'analysis_web.mp4'
        ffmpeg = shutil.which('ffmpeg')
        if ffmpeg:
            cmd = [
                ffmpeg, '-y', '-i', str(output_video),
                '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                str(web_video)
            ]
            conv = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if conv.returncode == 0 and web_video.exists() and web_video.stat().st_size > 0:
                output_video.unlink(missing_ok=True)
                web_video.replace(output_video)
            else:
                print('AVISO: ffmpeg no pudo convertir analysis.mp4 a H.264')
                print(conv.stderr[-1500:] if conv.stderr else '')
        else:
            print('AVISO: ffmpeg no está instalado/en PATH. analysis.mp4 seguirá en mp4v.')

        pct = possession.get_possession_percentages()
        summary = {
            'source_name': input_path.name,
            'fps': fps, 'frames': total_frames, 'duration': duration,
            'team_1_possession': pct.get(1,0), 'team_2_possession': pct.get(2,0),
            'note': 'Posesión experimental: revisar asignación equipo/jugador antes de usarla como dato definitivo.'
        }
        write_json(summary_path, summary)
        write_json(timeline_path, {'sample_interval': SAMPLE_SECONDS, 'timeline': timeline})
        status('done', 100, 'Análisis terminado.', summary=summary)
    except Exception as e:
        status('error', 0, f'{type(e).__name__}: {e}')
        raise

if __name__ == '__main__':
    main()
