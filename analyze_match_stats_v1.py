import argparse, json, shutil, time, subprocess, csv, math
from pathlib import Path
import cv2
import numpy as np

from ball_tracker_v3_full import TrackerV3
from team_assigner import TeamAssigner
from analytics import PossessionAnalyzer
from player_identity_manager import PlayerIdentityManager
from auto_zoom import AutoZoom
from camera_movement_estimator import CameraMovementEstimator
from field_calibration.field_calibrator import FieldCalibrator

CHUNK_SIZE = 200
SAMPLE_SECONDS = 0.5


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def filter_outside_pitch_metric(tracks, calibrator, margin_m=2.0):
    removed = 0
    kept_without_metric = 0
    for players in tracks.get("players", []):
        for tid in list(players.keys()):
            info = players[tid]
            p = info.get("position_adjusted", info.get("position"))
            field_p = calibrator.transform_point(p)
            if field_p is None:
                kept_without_metric += 1
                continue
            x, y = field_p
            info["position_transformed"] = (float(x), float(y))
            info["metric_position_valid"] = True
            inside = (-margin_m <= x <= calibrator.field_length + margin_m and
                      -margin_m <= y <= calibrator.field_width + margin_m)
            if not inside:
                del players[tid]
                removed += 1
    return removed, kept_without_metric


def remap_players_to_persistent_ids(tracks):
    """
    La clave del diccionario deja de ser el track_id temporal de ByteTrack
    y pasa a ser player_id persistente.
    """
    for i, players in enumerate(tracks.get("players", [])):
        stable = {}
        for track_id, info in players.items():
            player_id = int(info.get("player_id", track_id))
            info["track_id"] = int(track_id)
            stable[player_id] = info
        tracks["players"][i] = stable


def convert_h264(path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not path.exists():
        return

    temp = path.with_name(path.stem + "_web.mp4")
    cmd = [
        ffmpeg, "-y", "-i", str(path),
        "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(temp)
    ]
    conv = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if conv.returncode == 0 and temp.exists() and temp.stat().st_size > 0:
        path.unlink(missing_ok=True)
        temp.replace(path)
    else:
        print("AVISO: no se pudo convertir a H.264:", path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--job-dir", required=True)
    args = ap.parse_args()

    input_path = Path(args.input).resolve()
    job_dir = Path(args.job_dir).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)

    status_path = job_dir / "status.json"
    timeline_path = job_dir / "timeline.json"
    summary_path = job_dir / "summary.json"
    players_csv_path = job_dir / "players.csv"
    output_video = job_dir / "analysis.mp4"
    autozoom_video = job_dir / "autozoom.mp4"

    def status(state, progress=0, message="", **extra):
        payload = {"state": state, "progress": round(float(progress), 1), "message": message}
        payload.update(extra)
        write_json(status_path, payload)

    try:
        status("starting", 0, "Abriendo vídeo…")
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError("No se pudo abrir el vídeo.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps else 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        analysis_writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
        zoom_writer = cv2.VideoWriter(str(autozoom_video), fourcc, fps, (width, height))

        tracker = TrackerV3("models/best.pt", conf=0.01)
        team_assigner = TeamAssigner()
        calibrator = FieldCalibrator("calibrations/field_calibration.json")
        camera_estimator = CameraMovementEstimator(
            calibration_path="calibrations/field_calibration.json"
        )
        reference_frame_no = int(round(camera_estimator.reference_time_seconds * fps))
        current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, reference_frame_no)
        ok_ref, reference_frame = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        if not ok_ref:
            raise RuntimeError("No se pudo leer el frame de referencia de la calibración.")
        camera_estimator.set_reference_frame(reference_frame)

        # Identidad PERSISTE entre bloques.
        identity_manager = PlayerIdentityManager(
            fps=fps,
            max_missing_seconds=3.0,
            max_distance_pixels=220,
            team_mismatch_penalty=350,
            # La clase goalkeeper fluctúa; no debe romper la identidad.
            goalkeeper_mismatch_penalty=80
        )

        possession = PossessionAnalyzer(
            max_ball_distance=80,
            keep_ball_distance=105,
            confirm_frames=4,
            max_free_frames=12,
            history_size=15
        )

        # Dos estados independientes pero con la misma lógica:
        # uno para vídeo limpio y otro para vídeo analítico.
        zoom_clean = AutoZoom(fps=fps, min_zoom=1.00, max_zoom=1.65)
        zoom_analysis = AutoZoom(fps=fps, min_zoom=1.00, max_zoom=1.65)

        teams_ready = False
        processed = 0
        next_sample_frame = 0
        sample_step = max(1, int(round(fps * SAMPLE_SECONDS)))
        timeline = []
        touches = {}
        last_possessor = None
        started = time.time()
        total_outside_removed = 0

        # Estadisticas fisicas persistentes por PLAYER ID.
        physical_stats = {}
        last_metric_sample = {}
        speed_sample_frames = max(1, int(round(fps * 0.50)))
        max_plausible_speed_kmh = 40.0

        status("processing", 0, "Analizando partido…",
               fps=fps, total_frames=total_frames, duration=duration)

        while True:
            frames = []
            for _ in range(CHUNK_SIZE):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            if not frames:
                break

            tracks = tracker.get_object_tracks(frames, read_from_stub=False, stub_path=None)
            tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"], max_gap=5)
            tracker.add_position_to_tracks(tracks)

            # 1) Compensar cámara y filtrar por límites métricos del terreno.
            camera_movement = camera_estimator.get_camera_movement(frames, fps=fps)
            camera_estimator.add_adjust_positions_to_tracks(tracks, camera_movement)
            removed, kept_without_metric = filter_outside_pitch_metric(
                tracks, calibrator, margin_m=2.0
            )
            total_outside_removed += removed

            # 2) Inicializar colores de equipos.
            if not teams_ready:
                for local_i, players in enumerate(tracks["players"]):
                    if len(players) >= 4:
                        try:
                            team_assigner.assign_team_color(frames[local_i], players)
                            teams_ready = True
                            break
                        except Exception:
                            pass

            # 3) Equipo provisional por track.
            for local_i, players in enumerate(tracks["players"]):
                if teams_ready:
                    for tid, info in players.items():
                        try:
                            team = team_assigner.get_player_team(
                                frames[local_i], info["bbox"], tid
                            )
                        except Exception:
                            team = 0
                        info["team"] = team if team in (1, 2) else 0
                        info["team_color"] = (
                            tuple(int(v) for v in team_assigner.team_colors[team])
                            if team in (1, 2) else (128, 128, 128)
                        )
                else:
                    for info in players.values():
                        info["team"] = 0
                        info["team_color"] = (128, 128, 128)

            # 4) ByteTrack ID -> PLAYER ID persistente.
            identity_manager.assign_identities(tracks, start_frame=processed)
            remap_players_to_persistent_ids(tracks)

            # 4b) Distancia y velocidad usando coordenadas metricas.
            for local_i, players in enumerate(tracks["players"]):
                global_frame = processed + local_i
                for player_id, info in players.items():
                    pos = info.get("position_transformed")
                    if pos is None:
                        continue

                    player_id = int(player_id)
                    x, y = float(pos[0]), float(pos[1])
                    st = physical_stats.setdefault(player_id, {
                        "player_id": player_id,
                        "team_votes": {1: 0, 2: 0},
                        "frames_seen": 0,
                        "distance_m": 0.0,
                        "speed_sum": 0.0,
                        "speed_samples": 0,
                        "max_speed_kmh": 0.0,
                        "rejected_jumps": 0,
                    })

                    team_now = info.get("team", 0)
                    if team_now in (1, 2):
                        st["team_votes"][int(team_now)] += 1
                    st["frames_seen"] += 1

                    previous = last_metric_sample.get(player_id)
                    if previous is None:
                        last_metric_sample[player_id] = (global_frame, x, y)
                        continue

                    prev_frame, px, py = previous
                    frame_gap = global_frame - prev_frame
                    if frame_gap < speed_sample_frames:
                        continue

                    dt = frame_gap / fps
                    distance = math.hypot(x - px, y - py)
                    speed_kmh = (distance / dt) * 3.6 if dt > 0 else 0.0

                    if 0.0 <= speed_kmh <= max_plausible_speed_kmh:
                        st["distance_m"] += distance
                        st["speed_sum"] += speed_kmh
                        st["speed_samples"] += 1
                        st["max_speed_kmh"] = max(st["max_speed_kmh"], speed_kmh)
                    else:
                        st["rejected_jumps"] += 1

                    last_metric_sample[player_id] = (global_frame, x, y)

            controls = []

            # 5) Posesión/touches y timeline ya usan PLAYER ID persistente.
            for local_i, players in enumerate(tracks["players"]):
                ball = tracks["ball"][local_i].get(1)
                ball_bbox = ball.get("bbox") if ball else None

                result = possession.update(players, ball_bbox)
                possession.register_frame(result)

                pid = result.get("player_id")
                team = result.get("team")

                if pid is not None and pid in players:
                    players[pid]["has_ball"] = True

                if (pid is not None and pid != last_possessor
                        and result.get("status") in ("acquired", "changed")):
                    touches[pid] = touches.get(pid, 0) + 1

                if pid is not None:
                    last_possessor = pid

                controls.append(team if team in (1, 2) else 0)

                global_frame = processed + local_i
                if global_frame >= next_sample_frame:
                    pct = possession.get_possession_percentages()
                    visible = {}

                    for player_id, info in players.items():
                        visible[str(player_id)] = {
                            "player_id": int(player_id),
                            "track_id": info.get("track_id"),
                            "team": info.get("team", 0),
                            "is_goalkeeper": bool(info.get("is_goalkeeper", False)),
                            "has_ball": bool(info.get("has_ball", False)),
                            "touches": touches.get(player_id, 0),
                            "speed_kmh": None,
                            "max_speed_kmh": None,
                            "distance_m": None,
                            "possession_seconds": None,
                        }

                    timeline.append({
                        "frame": global_frame,
                        "time": global_frame / fps,
                        "team_1_possession": pct.get(1, 0),
                        "team_2_possession": pct.get(2, 0),
                        "unknown_frames": possession.unknown_frames,
                        "players": visible,
                    })
                    next_sample_frame += sample_step

            # 6) Dibujar IDs persistentes.
            annotated = tracker.draw_annotations(frames, tracks, np.asarray(controls))

            # 7) AUTOZOOM real:
            # analysis.mp4 = anotaciones + zoom
            # autozoom.mp4 = vídeo limpio + zoom
            zoomed_analysis = zoom_analysis.apply(annotated, tracks)
            zoomed_clean = zoom_clean.apply(frames, tracks)

            for f in zoomed_analysis:
                analysis_writer.write(f)
            for f in zoomed_clean:
                zoom_writer.write(f)

            processed += len(frames)
            progress = processed / total_frames * 100 if total_frames else 0

            write_json(timeline_path, {
                "sample_interval": SAMPLE_SECONDS,
                "timeline": timeline
            })

            elapsed = max(0.1, time.time() - started)
            eta = elapsed * (100 - progress) / max(progress, 0.1)
            status(
                "processing", progress, "Analizando partido…",
                processed_frames=processed,
                total_frames=total_frames,
                eta_seconds=round(eta)
            )

            print(
                f"Bloque | {progress:.1f}% | "
                f"fuera de campo eliminados: {removed} | "
                f"sin métrica: {kept_without_metric} | "         
                f"PLAYER IDs: {len(identity_manager.players)}"
            )

            del frames, annotated, zoomed_analysis, zoomed_clean, tracks

        cap.release()
        analysis_writer.release()
        zoom_writer.release()

        convert_h264(output_video)
        convert_h264(autozoom_video)

        # Guardar players.csv
        player_rows = []
        for player_id in sorted(physical_stats):
            st = physical_stats[player_id]
            votes = st["team_votes"]
            team = 0
            if votes[1] or votes[2]:
                team = 1 if votes[1] >= votes[2] else 2
            avg_speed = st["speed_sum"] / st["speed_samples"] if st["speed_samples"] else 0.0

            player_rows.append({
                "player_id": player_id,
                "team": team,
                "detected_seconds": round(st["frames_seen"] / fps, 2),
                "distance_m": round(st["distance_m"], 1),
                "avg_speed_kmh": round(avg_speed, 2),
                "max_speed_kmh": round(st["max_speed_kmh"], 2),
                "touches": int(touches.get(player_id, 0)),
                "rejected_speed_jumps": int(st["rejected_jumps"]),
            })

        with players_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            fieldnames = [
                "player_id", "team", "detected_seconds", "distance_m",
                "avg_speed_kmh", "max_speed_kmh", "touches",
                "rejected_speed_jumps"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(player_rows)

        pct = possession.get_possession_percentages()
        summary = {
            "source_name": input_path.name,
            "fps": fps,
            "frames": total_frames,
            "duration": duration,
            "team_1_possession": pct.get(1, 0),
            "team_2_possession": pct.get(2, 0),
            "persistent_player_ids": len(identity_manager.players),
            "identity_reconnections": len(identity_manager.merges),
            "outside_pitch_detections_removed": total_outside_removed,
            "players_csv": "players.csv",
            "players_with_physical_stats": len(player_rows),
            "analysis_video": "analysis.mp4",
            "autozoom_video": "autozoom.mp4",
            "note": (
                "PLAYER ID es una identidad persistente experimental, no el dorsal. "
                "Posesión/equipos siguen en validación."
            )
        }

        write_json(summary_path, summary)
        write_json(timeline_path, {
            "sample_interval": SAMPLE_SECONDS,
            "timeline": timeline
        })
        status("done", 100, "Análisis terminado.", summary=summary)

    except Exception as e:
        status("error", 0, f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
