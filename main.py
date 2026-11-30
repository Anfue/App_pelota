#main.py
from utils import (read_video,save_video,convert_video_for_web)
from trackers import Tracker
import numpy as np
from player_identity_manager import PlayerIdentityManager
from auto_zoom import AutoZoom
from analytics import (PossessionAnalyzer,PlayerStatsManager,TimelineExporter)
from team_assigner import TeamAssigner
#from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator
import cv2

def main():

    # =========================================================
    # 1. READ VIDEO
    # =========================================================

    input_video_path = 'input_videos/08fd33_4.mp4'
    output_video_path = 'output_videos/output_video.avi'
    cap = cv2.VideoCapture(
        input_video_path
    )

    video_fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    cap.release()

    if video_fps <= 0:
        video_fps = 25

    print(
        f"FPS del vídeo: "
        f"{video_fps:.2f}"
    )   
    print("1/10 - Cargando vídeo...")

    video_frames = read_video(input_video_path)

    print(f"Vídeo cargado correctamente: {len(video_frames)} frames")


    # =========================================================
    # 2. INITIALIZE TRACKER
    # =========================================================

    print("2/10 - Inicializando YOLO + ByteTrack...")

    tracker = Tracker(
        'models/best.pt',
        conf=0.05
    )


    # =========================================================
    # 3. DETECT AND TRACK OBJECTS
    # =========================================================

    print("3/10 - Detectando jugadores, árbitros y balón...")

    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=False,   # poner True cuando el stub ya sea válido
        stub_path='stubs/track_stubs.pkl'
    )


    # =========================================================
    # 4. INTERPOLATE BALL POSITIONS
    # =========================================================

    print("4/10 - Interpolando posiciones del balón...")

    tracks["ball"] = tracker.interpolate_ball_positions(
        tracks["ball"]
    )


    # =========================================================
    # 5. ADD BASE POSITIONS
    # =========================================================

    print("5/10 - Calculando posiciones de jugadores y balón...")

    tracker.add_position_to_tracks(tracks)


    # =========================================================
    # 6. CAMERA MOVEMENT ESTIMATION
    # =========================================================

    print("6/10 - Calculando movimiento de cámara...")

    camera_movement_estimator = CameraMovementEstimator(
        video_frames[0]
    )

    camera_movement_per_frame = (
        camera_movement_estimator.get_camera_movement(
            video_frames,
            read_from_stub=False,   # poner True cuando el stub sea válido
            stub_path='stubs/camera_movement_stub.pkl'
        )
    )

    camera_movement_estimator.add_adjust_positions_to_tracks(
        tracks,
        camera_movement_per_frame
    )


    # =========================================================
    # 7. VIEW TRANSFORMATION
    # =========================================================

    print("7/10 - Transformando posiciones al terreno de juego...")

    view_transformer = ViewTransformer()

    view_transformer.add_transformed_position_to_tracks(
        tracks
    )


    # =========================================================
    # 8. SPEED AND DISTANCE
    # =========================================================

    print("8/10 - Calculando velocidad y distancia...")

    speed_and_distance_estimator = (
        SpeedAndDistance_Estimator(
            frame_rate=video_fps
        )
    )

    speed_and_distance_estimator.add_speed_and_distance_to_tracks(
        tracks
    )


    # =========================================================
    # 9. ASSIGN TEAMS
    # =========================================================

    print("9/10 - Identificando equipos...")

    team_assigner = TeamAssigner()

    team_assigner.assign_team_color(
        video_frames[0],
        tracks['players'][0]
    )

    for frame_num, player_track in enumerate(
        tracks['players']
    ):

        # =====================================================
        # PASADA 1:
        # JUGADORES DE CAMPO
        # =====================================================

        for player_id, track in (
            player_track.items()
        ):

            if track.get(
                "is_goalkeeper",
                False
            ):
                continue


            team = (
                team_assigner.get_player_team(
                    video_frames[frame_num],
                    track['bbox'],
                    player_id
                )
            )


            if team is not None:

                track['team'] = team

                track['team_color'] = (
                    team_assigner.team_colors[
                        team
                    ]
                )

            else:

                track['team'] = 0

                track['team_color'] = (
                    128,
                    128,
                    128
                )


        # =====================================================
        # PASADA 2:
        # PORTEROS
        # =====================================================

        for player_id, track in (
            player_track.items()
        ):

            if not track.get(
                "is_goalkeeper",
                False
            ):
                continue


            team = (
                team_assigner.get_goalkeeper_team(
                    player_id,
                    track['bbox'],
                    player_track
                )
            )


            if team is not None:

                track['team'] = team

                track['team_color'] = (
                    team_assigner.team_colors[
                        team
                    ]
                )

            else:

                track['team'] = 0

                # Portero todavía no asignado
                track['team_color'] = (
                    128,
                    128,
                    128
                )

    # =========================================================
    # 9B. PLAYER IDENTITY RECONCILIATION
    # =========================================================

    print(
        "9B/10 - Reconciliando identidades de jugadores..."
    )

    player_identity_manager = PlayerIdentityManager(
        fps=video_fps,
        max_missing_seconds=2.0,
        max_distance_pixels=180
    )

    tracks = (
        player_identity_manager.assign_identities(
            tracks
        )
    )
    
    # =========================================================
    # 10. BALL POSSESSION
    # =========================================================

    print("10/10 - Calculando posesión del balón...")

    possession_analyzer = PossessionAnalyzer(
        max_ball_distance=80,
        keep_ball_distance=105,
        confirm_frames=4,
        max_free_frames=12,
        history_size=15
    )

    team_ball_control = []

    for frame_num, player_track in enumerate(tracks['players']):

        # -----------------------------------------
        # Obtener balón del frame
        # -----------------------------------------

        ball_entry = tracks['ball'][frame_num].get(1, None)

        if ball_entry is not None:
            ball_bbox = ball_entry.get('bbox', None)
        else:
            ball_bbox = None


        # -----------------------------------------
        # Analizar posesión
        # -----------------------------------------

        possession_result = possession_analyzer.update(
            player_track,
            ball_bbox
        )


        # -----------------------------------------
        # Registrar estadística
        # -----------------------------------------

        possession_analyzer.register_frame(
            possession_result
        )


        # -----------------------------------------
        # Obtener jugador y equipo poseedor
        # -----------------------------------------

        assigned_player = possession_result.get(
            "player_id"
        )

        team_in_control = possession_result.get(
            "team"
        )


        # -----------------------------------------
        # Marcar jugador con balón
        # -----------------------------------------

        if (
            assigned_player is not None
            and assigned_player in tracks['players'][frame_num]
        ):

            tracks['players'][frame_num][assigned_player][
                'has_ball'
            ] = True


        # -----------------------------------------
        # Guardar control del equipo
        # -----------------------------------------

        if team_in_control in (1, 2):
            team_ball_control.append(team_in_control)
        else:
            # 0 = posesión desconocida
            team_ball_control.append(0)


    team_ball_control = np.array(
        team_ball_control
    )

    
    # =========================================================
    # POSSESSION RESULTS
    # =========================================================

    possession_percentages = (
        possession_analyzer.get_possession_percentages()
    )

    print()
    print("========================================")
    print("RESULTADO DE POSESIÓN")
    print("========================================")

    print(
        f"Equipo 1: "
        f"{possession_percentages[1]:.2f}%"
    )

    print(
        f"Equipo 2: "
        f"{possession_percentages[2]:.2f}%"
    )

    print(
        f"Frames sin posesión conocida: "
        f"{possession_analyzer.unknown_frames}"
    )

    print("========================================")
    print()

    # =========================================================
    # 11. PLAYER STATISTICS
    # =========================================================

    print(
        "Generando estadísticas por jugador..."
    )

    player_stats_manager = (
        PlayerStatsManager(
            fps=video_fps
        )
    )


    player_stats_manager.analyze_tracks(
        tracks
    )


    player_stats = (
        player_stats_manager.export_csv(
            "output_stats/player_stats.csv"
        )
    )


    print()
    print(
        "========================================"
    )
    print(
        "ESTADÍSTICAS DE JUGADORES"
    )
    print(
        "========================================"
    )


    for player in player_stats:

        print(
            f"ID {player['player_id']:>3} | "
            f"Equipo {player['team']} | "
            f"{'POR' if player['is_goalkeeper'] else 'JUG'} | "
            f"{player['distance_m']:>7.2f} m | "
            f"Vmax {player['max_speed_kmh']:>6.2f} km/h | "
            f"Toques {player['touches']}"
        )


    print(
        "========================================"
    )

    print(
        "CSV generado en: "
        "output_stats/player_stats.csv"
    )

    print()
    # =========================================================
    # TIMELINE PARA LA WEB
    # =========================================================

    print("Generando línea temporal para la web...")

    timeline_exporter = TimelineExporter(
        fps=video_fps,
        sample_interval=0.10
    )

    timeline_exporter.export(
        tracks=tracks,
        team_ball_control=team_ball_control,
        output_path="output_stats/match_timeline.json"
    )

    print(
        "Timeline generado en: "
        "output_stats/match_timeline.json"
    )
    # =========================================================
    # 12. AUTO ZOOM
    # =========================================================

    print("Generando vídeo con autozoom...")

    auto_zoom = AutoZoom(
        fps=video_fps,
        min_zoom=1.00,
        max_zoom=1.75,
        center_tau=0.35,
        zoom_tau=0.50,
        nearby_player_radius=350,
        ball_weight=0.70,
        lost_ball_open_after=10
    )

    auto_zoom_frames = auto_zoom.apply(
        video_frames,
        tracks
    )

    save_video(
        auto_zoom_frames,
        'output_videos/output_autozoom.avi',
        fps=video_fps
    )
    
    convert_video_for_web(
        "output_videos/output_autozoom.avi",
        "output_videos/output_autozoom.mp4"
    )
    print(
        "Vídeo autozoom generado en: "
        "output_videos/output_autozoom.avi"
    )
    # =========================================================
    # DRAW OUTPUT
    # =========================================================

    print("Generando vídeo de salida...")

    # Dibujar jugadores, árbitros, balón y posesión
    output_video_frames = tracker.draw_annotations(
        video_frames,
        tracks,
        team_ball_control
    )

    # Dibujar movimiento de cámara
    output_video_frames = (
        camera_movement_estimator.draw_camera_movement(
            output_video_frames,
            camera_movement_per_frame
        )
    )

    # Dibujar velocidad y distancia
    output_video_frames = (
        speed_and_distance_estimator.draw_speed_and_distance(
            output_video_frames,
            tracks
        )
    )


    # =========================================================
    # SAVE VIDEO
    # =========================================================

    print("Guardando vídeo...")

    save_video(
        output_video_frames,
        output_video_path,
        fps=video_fps
    )
    convert_video_for_web(
        output_video_path,
        "output_videos/output_video.mp4"
    )
    print()
    print("========================================")
    print("ANÁLISIS FINALIZADO")
    print("========================================")
    print(f"Vídeo generado en: {output_video_path}")


if __name__ == '__main__':
    main()