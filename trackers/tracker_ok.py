# trackers/tracker.py

from ultralytics import YOLO
import supervision as sv

import pickle
import os
import sys

import numpy as np
import pandas as pd
import cv2

sys.path.append('../')

from utils import (
    get_center_of_bbox,
    get_bbox_width,
    get_foot_position
)


class Tracker:

    def __init__(
        self,
        model_path,
        conf=0.10,
        batch_size=20,
        class_conf=None
    ):
        """
        conf:
            Confianza mínima usada por YOLO para devolver candidatos.

        class_conf:
            Después aplicamos un umbral diferente a cada clase.

            Es importante porque:
            - el balón es pequeño y necesita umbral bajo
            - jugadores/referees admiten umbral más alto
        """

        self.model = YOLO(model_path)

        self.tracker = sv.ByteTrack()

        self.conf = conf
        self.batch_size = batch_size

        if class_conf is None:

            self.class_conf = {
                "ball": 0.10,
                "player": 0.30,
                "goalkeeper": 0.25,
                "referee": 0.30
            }

        else:

            self.class_conf = class_conf


    # =========================================================
    # POSICIONES
    # =========================================================

    def add_position_to_tracks(
        self,
        tracks
    ):

        for object_name, object_tracks in tracks.items():

            for frame_num, track in enumerate(
                object_tracks
            ):

                for track_id, track_info in (
                    track.items()
                ):

                    bbox = track_info.get(
                        "bbox"
                    )

                    if (
                        bbox is None
                        or len(bbox) != 4
                    ):
                        continue


                    if object_name == "ball":

                        position = (
                            get_center_of_bbox(
                                bbox
                            )
                        )

                    else:

                        position = (
                            get_foot_position(
                                bbox
                            )
                        )


                    tracks[
                        object_name
                    ][
                        frame_num
                    ][
                        track_id
                    ][
                        "position"
                    ] = position


    # =========================================================
    # INTERPOLACIÓN DEL BALÓN
    # =========================================================

    def interpolate_ball_positions(
        self,
        ball_positions,
        max_gap=5
    ):
        """
        Interpola únicamente pérdidas CORTAS del balón.

        Ejemplo:

        detectado
        perdido 3 frames
        detectado

        -> interpolamos.

        Pero:

        detectado
        perdido 40 frames
        detectado

        -> NO inventamos 40 posiciones.

        max_gap:
            máximo número de frames consecutivos que
            estamos dispuestos a reconstruir.
        """

        rows = []

        originals = []


        for frame in ball_positions:

            if (
                1 in frame
                and "bbox" in frame[1]
            ):

                rows.append(
                    frame[1]["bbox"]
                )

                originals.append(
                    frame[1]
                )

            else:

                rows.append([
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan
                ])

                originals.append(
                    None
                )


        df = pd.DataFrame(
            rows,
            columns=[
                "x1",
                "y1",
                "x2",
                "y2"
            ]
        )


        # -----------------------------------------------------
        # Primero calculamos interpolación teórica
        # -----------------------------------------------------

        interpolated = df.interpolate(
            method="linear",
            limit_area="inside"
        )


        # -----------------------------------------------------
        # Encontrar huecos consecutivos
        # -----------------------------------------------------

        detected_mask = (
            df.notna().all(axis=1)
        ).to_numpy()


        frame_count = len(df)

        i = 0


        while i < frame_count:

            if detected_mask[i]:

                i += 1
                continue


            gap_start = i


            while (
                i < frame_count
                and not detected_mask[i]
            ):

                i += 1


            gap_end = i

            gap_length = (
                gap_end - gap_start
            )


            # Si el hueco es demasiado grande,
            # anulamos la interpolación.
            if gap_length > max_gap:

                interpolated.iloc[
                    gap_start:gap_end
                ] = np.nan


        # -----------------------------------------------------
        # Reconstruir estructura tracks["ball"]
        # -----------------------------------------------------

        result = []


        for frame_num, row in enumerate(
            interpolated.to_numpy()
        ):

            # Sigue sin conocerse balón
            if np.isnan(row).any():

                result.append({})

                continue


            # Era una detección REAL
            if originals[frame_num] is not None:

                original = originals[
                    frame_num
                ].copy()

                original["bbox"] = (
                    row.tolist()
                )

                original[
                    "interpolated"
                ] = False

                result.append({
                    1: original
                })


            # Ha sido reconstruido
            else:

                result.append({
                    1: {
                        "bbox": row.tolist(),
                        "track_id": None,
                        "conf": None,
                        "interpolated": True
                    }
                })


        return result


    # =========================================================
    # DETECCIÓN YOLO
    # =========================================================

    def detect_frames(
        self,
        frames
    ):

        detections = []


        for i in range(
            0,
            len(frames),
            self.batch_size
        ):

            detections_batch = (
                self.model.predict(
                    frames[
                        i:i + self.batch_size
                    ],
                    conf=self.conf
                )
            )


            detections += (
                detections_batch
            )


        return detections


    # =========================================================
    # FILTRADO POR CLASE
    # =========================================================

    def _filter_detections(
        self,
        detections,
        class_names
    ):
        """
        YOLO se ejecuta con umbral bajo para no perder el balón.

        Después filtramos cada clase con su propio umbral.
        """

        if len(detections) == 0:
            return detections


        mask = []


        for index, class_id in enumerate(
            detections.class_id
        ):

            class_id = int(
                class_id
            )


            class_name = (
                class_names.get(
                    class_id,
                    ""
                )
            )


            confidence = 1.0


            if (
                detections.confidence
                is not None
            ):

                confidence = float(
                    detections.confidence[
                        index
                    ]
                )


            threshold = (
                self.class_conf.get(
                    class_name,
                    1.0
                )
            )


            mask.append(
                confidence >= threshold
            )


        mask = np.array(
            mask,
            dtype=bool
        )


        return detections[mask]


    # =========================================================
    # VALIDACIÓN DEL STUB
    # =========================================================

    def _stub_is_compatible(
        self,
        tracks,
        expected_frames
    ):

        if not isinstance(
            tracks,
            dict
        ):
            return False


        if not all(
            key in tracks
            for key in (
                "players",
                "referees",
                "ball"
            )
        ):
            return False


        if (
            len(
                tracks.get(
                    "players",
                    []
                )
            )
            != expected_frames
        ):

            return False


        # -----------------------------------------------------
        # Comprobamos que sea un stub de la NUEVA versión
        # que conserva is_goalkeeper.
        # -----------------------------------------------------

        found_player = False


        for frame in tracks[
            "players"
        ]:

            for _, player in (
                frame.items()
            ):

                found_player = True

                if (
                    "is_goalkeeper"
                    not in player
                ):

                    return False


            if found_player:
                break


        return True


    # =========================================================
    # TRACKING PRINCIPAL
    # =========================================================

    def get_object_tracks(
        self,
        frames,
        read_from_stub=False,
        stub_path=None
    ):

        # -----------------------------------------------------
        # Intentar leer stub
        # -----------------------------------------------------

        if (
            read_from_stub
            and stub_path is not None
            and os.path.exists(
                stub_path
            )
        ):

            try:

                with open(
                    stub_path,
                    "rb"
                ) as f:

                    tracks = pickle.load(
                        f
                    )


                if self._stub_is_compatible(
                    tracks,
                    len(frames)
                ):

                    print(
                        "Stub de tracking válido: "
                        f"{len(frames)} frames"
                    )

                    return tracks


                print(
                    "⚠️ El stub existe pero pertenece "
                    "a una versión anterior o no coincide "
                    "con este vídeo."
                )

                print(
                    "Se recalculará el tracking."
                )


            except Exception as error:

                print(
                    "⚠️ No se pudo leer el stub:"
                )

                print(error)

                print(
                    "Se recalculará el tracking."
                )


        # -----------------------------------------------------
        # YOLO
        # -----------------------------------------------------

        detections = (
            self.detect_frames(
                frames
            )
        )


        tracks = {
            "players": [],
            "referees": [],
            "ball": []
        }


        last_ball_track_id = None

        frames_with_real_ball = 0

        total_player_tracks = set()


        # =====================================================
        # FRAME A FRAME
        # =====================================================

        for frame_num, detection in enumerate(
            detections
        ):

            class_names = (
                detection.names
            )


            class_names_inv = {
                value: key
                for key, value
                in class_names.items()
            }


            # -------------------------------------------------
            # Ultralytics -> Supervision
            # -------------------------------------------------

            detections_sv = (
                sv.Detections.from_ultralytics(
                    detection
                )
            )


            # -------------------------------------------------
            # Confianza diferente por clase
            # -------------------------------------------------

            detections_sv = (
                self._filter_detections(
                    detections_sv,
                    class_names
                )
            )


            # -------------------------------------------------
            # IMPORTANTE:
            #
            # NO convertimos goalkeeper -> player.
            #
            # ByteTrack conserva su clase.
            #
            # Después nosotros guardamos ambos dentro de
            # tracks["players"], pero manteniendo:
            #
            # is_goalkeeper = True / False
            # -------------------------------------------------


            detections_tracked = (
                self.tracker.update_with_detections(
                    detections_sv
                )
            )


            tracks[
                "players"
            ].append({})

            tracks[
                "referees"
            ].append({})

            tracks[
                "ball"
            ].append({})


            ball_candidates = []


            # =================================================
            # PROCESAR TRACKS
            # =================================================

            for tracked_detection in (
                detections_tracked
            ):

                bbox = (
                    tracked_detection[
                        0
                    ].tolist()
                )


                confidence = (
                    float(
                        tracked_detection[2]
                    )
                    if tracked_detection[2]
                    is not None
                    else None
                )


                class_id = int(
                    tracked_detection[3]
                )


                track_id = (
                    tracked_detection[4]
                )


                if track_id is None:
                    continue


                track_id = int(
                    track_id
                )


                class_name = (
                    class_names.get(
                        class_id,
                        ""
                    )
                )


                # =============================================
                # JUGADOR DE CAMPO
                # =============================================

                if class_name == "player":

                    tracks[
                        "players"
                    ][
                        frame_num
                    ][
                        track_id
                    ] = {

                        "bbox": bbox,

                        "is_goalkeeper": False,

                        "detection_confidence":
                            confidence
                    }


                    total_player_tracks.add(
                        track_id
                    )


                # =============================================
                # PORTERO
                # =============================================

                elif (
                    class_name
                    == "goalkeeper"
                ):

                    tracks[
                        "players"
                    ][
                        frame_num
                    ][
                        track_id
                    ] = {

                        "bbox": bbox,

                        "is_goalkeeper": True,

                        "detection_confidence":
                            confidence
                    }


                    total_player_tracks.add(
                        track_id
                    )


                # =============================================
                # ÁRBITRO
                # =============================================

                elif (
                    class_name
                    == "referee"
                ):

                    tracks[
                        "referees"
                    ][
                        frame_num
                    ][
                        track_id
                    ] = {

                        "bbox": bbox,

                        "detection_confidence":
                            confidence
                    }


                # =============================================
                # BALÓN
                # =============================================

                elif class_name == "ball":

                    ball_candidates.append(
                        (
                            track_id,
                            confidence,
                            bbox
                        )
                    )


            # =================================================
            # ESCOGER UN ÚNICO BALÓN
            # =================================================

            if ball_candidates:

                chosen = None


                # ---------------------------------------------
                # Preferencia 1:
                # mismo track del balón anterior
                # ---------------------------------------------

                if (
                    last_ball_track_id
                    is not None
                ):

                    for candidate in (
                        ball_candidates
                    ):

                        (
                            candidate_id,
                            candidate_conf,
                            candidate_bbox
                        ) = candidate


                        if (
                            candidate_id
                            == last_ball_track_id
                        ):

                            chosen = candidate

                            break


                # ---------------------------------------------
                # Preferencia 2:
                # mayor confianza
                # ---------------------------------------------

                if chosen is None:

                    chosen = max(
                        ball_candidates,
                        key=lambda item:
                            (
                                item[1]
                                if item[1]
                                is not None
                                else 0
                            )
                    )


                (
                    ball_track_id,
                    ball_confidence,
                    ball_bbox
                ) = chosen


                last_ball_track_id = (
                    ball_track_id
                )


                tracks[
                    "ball"
                ][
                    frame_num
                ][1] = {

                    "bbox":
                        ball_bbox,

                    "track_id":
                        ball_track_id,

                    "conf":
                        ball_confidence,

                    "interpolated":
                        False
                }


                frames_with_real_ball += 1


        # =====================================================
        # INFORME DE CALIDAD
        # =====================================================

        total_frames = len(
            frames
        )


        if total_frames > 0:

            ball_percentage = (
                frames_with_real_ball
                /
                total_frames
                *
                100
            )

        else:

            ball_percentage = 0


        print()
        print(
            "========================================"
        )
        print(
            "CALIDAD DEL TRACKING"
        )
        print(
            "========================================"
        )

        print(
            f"Frames del vídeo: "
            f"{total_frames}"
        )

        print(
            f"Balón detectado realmente: "
            f"{frames_with_real_ball} "
            f"({ball_percentage:.1f}%)"
        )

        print(
            f"IDs de jugadores creados: "
            f"{len(total_player_tracks)}"
        )

        print(
            "========================================"
        )
        print()


        # =====================================================
        # GUARDAR STUB
        # =====================================================

        if stub_path is not None:

            os.makedirs(
                os.path.dirname(
                    stub_path
                ),
                exist_ok=True
            )


            with open(
                stub_path,
                "wb"
            ) as f:

                pickle.dump(
                    tracks,
                    f
                )


        return tracks


    # =========================================================
    # DIBUJAR JUGADORES
    # =========================================================

    def draw_ellipse(
        self,
        frame,
        bbox,
        color,
        track_id=None
    ):

        y2 = int(
            bbox[3]
        )


        x_center, _ = (
            get_center_of_bbox(
                bbox
            )
        )


        width = (
            get_bbox_width(
                bbox
            )
        )


        color = tuple(
            int(value)
            for value in color
        )


        cv2.ellipse(
            frame,
            center=(
                x_center,
                y2
            ),
            axes=(
                max(
                    1,
                    int(width)
                ),
                max(
                    1,
                    int(
                        0.35
                        *
                        width
                    )
                )
            ),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4
        )


        if track_id is not None:

            rectangle_width = 40
            rectangle_height = 20


            x1_rect = (
                x_center
                -
                rectangle_width // 2
            )

            x2_rect = (
                x_center
                +
                rectangle_width // 2
            )


            y1_rect = (
                y2
                -
                rectangle_height // 2
                +
                15
            )

            y2_rect = (
                y2
                +
                rectangle_height // 2
                +
                15
            )


            cv2.rectangle(
                frame,
                (
                    int(x1_rect),
                    int(y1_rect)
                ),
                (
                    int(x2_rect),
                    int(y2_rect)
                ),
                color,
                cv2.FILLED
            )


            text = str(
                track_id
            )


            (
                text_width,
                _
            ), _ = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )


            text_x = int(
                x_center
                -
                text_width / 2
            )


            cv2.putText(
                frame,
                text,
                (
                    text_x,
                    int(
                        y1_rect
                        +
                        15
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )


        return frame


    # =========================================================
    # TRIÁNGULO
    # =========================================================

    def draw_triangle(
        self,
        frame,
        bbox,
        color
    ):

        y = int(
            bbox[1]
        )


        x, _ = (
            get_center_of_bbox(
                bbox
            )
        )


        triangle_points = (
            np.array([
                [x, y],
                [x - 10, y - 20],
                [x + 10, y - 20]
            ])
        )


        cv2.drawContours(
            frame,
            [triangle_points],
            0,
            color,
            cv2.FILLED
        )


        cv2.drawContours(
            frame,
            [triangle_points],
            0,
            (0, 0, 0),
            2
        )


        return frame


    # Mantenemos el nombre antiguo por compatibilidad
    def draw_traingle(
        self,
        frame,
        bbox,
        color
    ):

        return self.draw_triangle(
            frame,
            bbox,
            color
        )


    # =========================================================
    # POSESIÓN EN PANTALLA
    # =========================================================

    def draw_team_ball_control(
        self,
        frame,
        frame_num,
        team_ball_control
    ):

        height, width = (
            frame.shape[:2]
        )


        # Panel adaptable a distintas resoluciones
        panel_width = 520
        panel_height = 120

        margin = 30


        x1 = max(
            0,
            width
            -
            panel_width
            -
            margin
        )

        y1 = max(
            0,
            height
            -
            panel_height
            -
            margin
        )


        x2 = min(
            width,
            x1
            +
            panel_width
        )

        y2 = min(
            height,
            y1
            +
            panel_height
        )


        overlay = (
            frame.copy()
        )


        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            -1
        )


        cv2.addWeighted(
            overlay,
            0.4,
            frame,
            0.6,
            0,
            frame
        )


        control_until_frame = (
            team_ball_control[
                :frame_num + 1
            ]
        )


        team_1_frames = (
            control_until_frame[
                control_until_frame == 1
            ].shape[0]
        )


        team_2_frames = (
            control_until_frame[
                control_until_frame == 2
            ].shape[0]
        )


        denominator = (
            team_1_frames
            +
            team_2_frames
        )


        if denominator == 0:

            team_1 = 0.0
            team_2 = 0.0

        else:

            team_1 = (
                team_1_frames
                /
                denominator
            )

            team_2 = (
                team_2_frames
                /
                denominator
            )


        cv2.putText(
            frame,
            (
                "Team 1 Ball Control: "
                f"{team_1 * 100:.2f}%"
            ),
            (
                x1 + 25,
                y1 + 45
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 0),
            2
        )


        cv2.putText(
            frame,
            (
                "Team 2 Ball Control: "
                f"{team_2 * 100:.2f}%"
            ),
            (
                x1 + 25,
                y1 + 90
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 0),
            2
        )


        return frame


    # =========================================================
    # ANOTACIONES FINALES
    # =========================================================

    def draw_annotations(
        self,
        video_frames,
        tracks,
        team_ball_control
    ):

        output_video_frames = []


        for frame_num, frame in enumerate(
            video_frames
        ):

            frame = frame.copy()


            player_dict = (
                tracks[
                    "players"
                ][frame_num]
            )

            ball_dict = (
                tracks[
                    "ball"
                ][frame_num]
            )

            referee_dict = (
                tracks[
                    "referees"
                ][frame_num]
            )


            # ---------------------------------------------
            # JUGADORES Y PORTEROS
            # ---------------------------------------------

            for track_id, player in (
                player_dict.items()
            ):

                color = player.get(
                    "team_color",
                    (128, 128, 128)
                )


                frame = (
                    self.draw_ellipse(
                        frame,
                        player["bbox"],
                        color,
                        track_id
                    )
                )


                if player.get(
                    "has_ball",
                    False
                ):

                    frame = (
                        self.draw_triangle(
                            frame,
                            player["bbox"],
                            (0, 0, 255)
                        )
                    )


            # ---------------------------------------------
            # ÁRBITROS
            # ---------------------------------------------

            for _, referee in (
                referee_dict.items()
            ):

                frame = (
                    self.draw_ellipse(
                        frame,
                        referee["bbox"],
                        (0, 255, 255)
                    )
                )


            # ---------------------------------------------
            # BALÓN
            # ---------------------------------------------

            for _, ball in (
                ball_dict.items()
            ):

                # Balón detectado/interpolado
                # se dibuja igual por ahora.
                frame = (
                    self.draw_triangle(
                        frame,
                        ball["bbox"],
                        (0, 255, 0)
                    )
                )


            frame = (
                self.draw_team_ball_control(
                    frame,
                    frame_num,
                    team_ball_control
                )
            )


            output_video_frames.append(
                frame
            )


        return output_video_frames