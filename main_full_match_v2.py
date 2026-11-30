import cv2
import numpy as np
from pathlib import Path

from ball_tracker_v3_full import TrackerV3
from team_assigner import TeamAssigner
from analytics import PossessionAnalyzer

# ============================================================
# APP PELOTA - PARTIDO COMPLETO / STREAMING V2 + BALL V3
# ============================================================
# Pon tu partido con este nombre:
INPUT_VIDEO = Path("input_videos/partido_completo.mp4")

OUTPUT_VIDEO = Path("output_videos/partido_completo_analizado.mp4")

# Solo se mantienen estos frames en RAM.
CHUNK_SIZE = 200


def main():
    if not INPUT_VIDEO.exists():
        print("")
        print("ERROR: no encuentro:")
        print(INPUT_VIDEO)
        print("")
        print("Copia tu partido a input_videos y llámalo:")
        print("partido_completo.mp4")
        return

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir el partido.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration_min = total_frames / fps / 60.0 if fps > 0 else 0

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    tracker = TrackerV3(
        "models/best.pt",
        conf=0.01
    )

    # Muy importante:
    # estos objetos viven durante TODO el partido.
    # No se reinician al cambiar de bloque.
    team_assigner = TeamAssigner()

    possession = PossessionAnalyzer(
        max_ball_distance=80,
        keep_ball_distance=105,
        confirm_frames=4,
        max_free_frames=12,
        history_size=15
    )

    teams_ready = False
    processed = 0
    chunk_number = 0

    print("")
    print("==========================================")
    print("APP PELOTA - PARTIDO COMPLETO")
    print("==========================================")
    print(f"FPS: {fps:.2f}")
    print(f"Frames: {total_frames}")
    print(f"Duracion aproximada: {duration_min:.1f} min")
    print(f"RAM: bloques de {CHUNK_SIZE} frames")
    print("==========================================")
    print("")

    while True:
        frames = []

        for _ in range(CHUNK_SIZE):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)

        if not frames:
            break

        chunk_number += 1

        # ----------------------------------------------------
        # YOLO + ByteTrack.
        # El mismo Tracker se conserva entre bloques.
        # ----------------------------------------------------
        tracks = tracker.get_object_tracks(
            frames,
            read_from_stub=False,
            stub_path=None
        )

        tracks["ball"] = tracker.interpolate_ball_positions(
            tracks["ball"],
            max_gap=5
        )

        tracker.add_position_to_tracks(tracks)

        # ----------------------------------------------------
        # Inicializar colores de equipos cuando encontremos
        # un frame con suficientes jugadores.
        # ----------------------------------------------------
        if not teams_ready:
            for local_i, player_dict in enumerate(tracks["players"]):
                if len(player_dict) >= 4:
                    try:
                        team_assigner.assign_team_color(
                            frames[local_i],
                            player_dict
                        )
                        teams_ready = True
                        print("Equipos inicializados.")
                        break
                    except Exception:
                        pass

        team_control_chunk = []

        # ----------------------------------------------------
        # Equipos + posesión frame a frame.
        # ----------------------------------------------------
        for local_i, player_dict in enumerate(tracks["players"]):

            if teams_ready:
                # Jugadores de campo
                for player_id, info in player_dict.items():
                    if info.get("is_goalkeeper", False):
                        continue

                    team = team_assigner.get_player_team(
                        frames[local_i],
                        info["bbox"],
                        player_id
                    )

                    if team in (1, 2):
                        info["team"] = team
                        info["team_color"] = tuple(
                            int(v) for v in team_assigner.team_colors[team]
                        )
                    else:
                        info["team"] = 0
                        info["team_color"] = (128, 128, 128)

                # Porteros: por ahora gris si no hay método disponible.
                for player_id, info in player_dict.items():
                    if not info.get("is_goalkeeper", False):
                        continue

                    team = None
                    if hasattr(team_assigner, "get_goalkeeper_team"):
                        try:
                            team = team_assigner.get_goalkeeper_team(
                                player_id,
                                info["bbox"],
                                player_dict
                            )
                        except Exception:
                            team = None

                    if team in (1, 2):
                        info["team"] = team
                        info["team_color"] = tuple(
                            int(v) for v in team_assigner.team_colors[team]
                        )
                    else:
                        info["team"] = 0
                        info["team_color"] = (128, 128, 128)

            else:
                for _, info in player_dict.items():
                    info["team"] = 0
                    info["team_color"] = (128, 128, 128)

            ball_entry = tracks["ball"][local_i].get(1)
            ball_bbox = ball_entry.get("bbox") if ball_entry else None

            result = possession.update(
                player_dict,
                ball_bbox
            )
            possession.register_frame(result)

            assigned_player = result.get("player_id")
            team_in_control = result.get("team")

            if (
                assigned_player is not None
                and assigned_player in player_dict
            ):
                player_dict[assigned_player]["has_ball"] = True

            team_control_chunk.append(
                team_in_control if team_in_control in (1, 2) else 0
            )

        team_control_chunk = np.asarray(team_control_chunk)

        # ----------------------------------------------------
        # Dibujar SOLO este bloque y escribirlo inmediatamente.
        # No acumulamos vídeo procesado en RAM.
        # ----------------------------------------------------
        annotated = tracker.draw_annotations(
            frames,
            tracks,
            team_control_chunk
        )

        for frame in annotated:
            writer.write(frame)

        processed += len(frames)

        pct = (
            processed / total_frames * 100.0
            if total_frames > 0 else 0.0
        )
        current_min = processed / fps / 60.0

        print(
            f"Bloque {chunk_number} | "
            f"{current_min:.1f}/{duration_min:.1f} min | "
            f"{pct:.1f}%"
        )

        # Liberar explícitamente el bloque grande.
        del frames
        del annotated
        del tracks

    cap.release()
    writer.release()

    percentages = possession.get_possession_percentages()

    print("")
    print("==========================================")
    print("PARTIDO COMPLETO FINALIZADO")
    print("==========================================")
    print(f"Equipo 1: {percentages.get(1, 0):.2f}%")
    print(f"Equipo 2: {percentages.get(2, 0):.2f}%")
    print("Video:")
    print(OUTPUT_VIDEO)
    print("==========================================")
    print("")
    print("IMPORTANTE:")
    print("Streaming V2 + Ball Tracker V3 finalizado.")
    print("Todavia NO calcula velocidad/distancia ni AutoZoom.")
    print("Eso se añadira después sin volver a cargar todo el partido en RAM.")


if __name__ == "__main__":
    main()
