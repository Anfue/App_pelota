# trackers/tracker.py

from ultralytics import YOLO
import supervision as sv

import pickle
import os
import sys

import numpy as np
import pandas as pd
import cv2

sys.path.append("../")

from utils import (
    get_center_of_bbox,
    get_bbox_width,
    get_foot_position
)


class Tracker:

    def __init__(
        self,
        model_path,
        conf=0.05,
        batch_size=20,
        class_conf=None
    ):

        self.model = YOLO(model_path)

        # -----------------------------------------------------
        # ByteTrack SOLO para personas.
        #
        # No queremos que el pequeño e intermitente balón
        # condicione el tracking de jugadores.
        # -----------------------------------------------------

        self.person_tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=60,
            minimum_matching_threshold=0.75,
            frame_rate=30
        )

        self.conf = conf
        self.batch_size = batch_size

        if class_conf is None:
            self.class_conf = {
                "ball": 0.05,
                "player": 0.25,
                "goalkeeper": 0.20,
                "referee": 0.25
            }
        else:
            self.class_conf = class_conf

        # Estado temporal del balón
        self.last_ball_bbox = None
        self.last_ball_center = None
        self.last_ball_velocity = None
        self.ball_missing_frames = 0

        # No reconstruiremos eternamente un balón perdido.
        self.max_ball_prediction_frames = 8


    # =========================================================
    # POSICIONES
    # =========================================================

    def add_position_to_tracks(self, tracks):

        for object_name, object_tracks in tracks.items():

            for frame_num, track in enumerate(object_tracks):

                for track_id, track_info in track.items():

                    bbox = track_info.get("bbox")

                    if bbox is None or len(bbox) != 4:
                        continue

                    if object_name == "ball":
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)

                    tracks[
                        object_name
                    ][frame_num][track_id]["position"] = position


    # =========================================================
    # INTERPOLACIÓN DEL BALÓN
    # =========================================================

    def interpolate_ball_positions(
        self,
        ball_positions,
        max_gap=5
    ):

        rows = []
        originals = []

        for frame in ball_positions:

            if 1 in frame and "bbox" in frame[1]:

                rows.append(frame[1]["bbox"])
                originals.append(frame[1])

            else:

                rows.append([
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan
                ])

                originals.append(None)

        df = pd.DataFrame(
            rows,
            columns=["x1", "y1", "x2", "y2"]
        )

        interpolated = df.interpolate(
            method="linear",
            limit_area="inside"
        )

        detected_mask = (
            df.notna().all(axis=1).to_numpy()
        )

        i = 0

        while i < len(df):

            if detected_mask[i]:
                i += 1
                continue

            gap_start = i

            while i < len(df) and not detected_mask[i]:
                i += 1

            gap_end = i
            gap_length = gap_end - gap_start

            if gap_length > max_gap:

                interpolated.iloc[
                    gap_start:gap_end
                ] = np.nan

        result = []

        for frame_num, row in enumerate(
            interpolated.to_numpy()
        ):

            if np.isnan(row).any():

                result.append({})
                continue

            if originals[frame_num] is not None:

                original = originals[frame_num].copy()

                original["bbox"] = row.tolist()
                original["interpolated"] = False

                result.append({
                    1: original
                })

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
    # YOLO
    # =========================================================

    def detect_frames(self, frames):

        detections = []

        for i in range(
            0,
            len(frames),
            self.batch_size
        ):

            results = self.model.predict(
                frames[
                    i:i + self.batch_size
                ],
                conf=self.conf,
                verbose=False
            )

            detections.extend(results)

        return detections


    # =========================================================
    # FILTRO POR CLASE
    # =========================================================

    def _passes_threshold(
        self,
        class_name,
        confidence
    ):

        threshold = self.class_conf.get(
            class_name,
            1.0
        )

        return confidence >= threshold


    # =========================================================
    # DISTANCIA ENTRE CENTROS
    # =========================================================

    @staticmethod
    def _center(bbox):

        return np.array([
            (bbox[0] + bbox[2]) / 2.0,
            (bbox[1] + bbox[3]) / 2.0
        ])


    # =========================================================
    # SELECCIONAR BALÓN
    # =========================================================

    def _select_ball_candidate(
        self,
        candidates
    ):

        if not candidates:
            return None

        # -----------------------------------------------------
        # Si nunca hemos visto balón:
        # usamos el candidato con mayor confianza.
        # -----------------------------------------------------

        if self.last_ball_center is None:

            return max(
                candidates,
                key=lambda item: item["confidence"]
            )

        # -----------------------------------------------------
        # Predecir dónde debería estar el balón.
        # -----------------------------------------------------

        predicted_center = self.last_ball_center.copy()

        if self.last_ball_velocity is not None:

            predicted_center = (
                predicted_center
                +
                self.last_ball_velocity
            )

        best_candidate = None
        best_score = float("inf")

        for candidate in candidates:

            center = self._center(
                candidate["bbox"]
            )

            distance = np.linalg.norm(
                center - predicted_center
            )

            confidence = candidate[
                "confidence"
            ]

            # Distancia temporal + pequeña recompensa
            # a detecciones de mayor confianza.
            score = (
                distance
                -
                confidence * 60.0
            )

            if score < best_score:

                best_score = score
                best_candidate = candidate

        # -----------------------------------------------------
        # Evitar teletransportes absurdos.
        #
        # El límite aumenta ligeramente si llevamos varios
        # frames sin ver el balón.
        # -----------------------------------------------------

        maximum_distance = (
            180
            +
            self.ball_missing_frames * 35
        )

        candidate_center = self._center(
            best_candidate["bbox"]
        )

        if (
            np.linalg.norm(
                candidate_center - predicted_center
            )
            > maximum_distance
        ):

            return None

        return best_candidate


    # =========================================================
    # ACTUALIZAR ESTADO DEL BALÓN
    # =========================================================

    def _update_ball_state(
        self,
        bbox
    ):

        new_center = self._center(bbox)

        if self.last_ball_center is not None:

            velocity = (
                new_center
                -
                self.last_ball_center
            )

            if self.last_ball_velocity is None:

                self.last_ball_velocity = velocity

            else:

                # Suavizado para evitar que una detección
                # ruidosa cambie completamente la trayectoria.
                self.last_ball_velocity = (
                    0.70 * self.last_ball_velocity
                    +
                    0.30 * velocity
                )

        self.last_ball_center = new_center
        self.last_ball_bbox = np.array(
            bbox,
            dtype=float
        )

        self.ball_missing_frames = 0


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
        # STUB
        # -----------------------------------------------------

        if (
            read_from_stub
            and stub_path is not None
            and os.path.exists(stub_path)
        ):

            try:

                with open(stub_path, "rb") as f:
                    tracks = pickle.load(f)

                if (
                    isinstance(tracks, dict)
                    and len(
                        tracks.get("players", [])
                    ) == len(frames)
                    and "ball" in tracks
                    and "referees" in tracks
                ):

                    print(
                        "Stub de tracking válido: "
                        f"{len(frames)} frames"
                    )

                    return tracks

            except Exception as error:

                print(
                    "No se pudo utilizar el stub:",
                    error
                )

        # -----------------------------------------------------
        # DETECCIÓN
        # -----------------------------------------------------

        detections = self.detect_frames(frames)

        tracks = {
            "players": [],
            "referees": [],
            "ball": []
        }

        total_player_tracks = set()

        frames_with_real_ball = 0
        frames_with_predicted_ball = 0

        player_detections_total = 0
        goalkeeper_detections_total = 0
        referee_detections_total = 0
        raw_ball_candidates_total = 0

        # =====================================================
        # FRAME A FRAME
        # =====================================================

        for frame_num, result in enumerate(detections):

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            class_names = result.names

            # -------------------------------------------------
            # Primero separamos personas y balón.
            # -------------------------------------------------

            person_xyxy = []
            person_conf = []
            person_class = []

            ball_candidates = []

            boxes = result.boxes

            if boxes is not None:

                for box in boxes:

                    class_id = int(
                        box.cls[0].item()
                    )

                    class_name = class_names.get(
                        class_id,
                        ""
                    )

                    confidence = float(
                        box.conf[0].item()
                    )

                    bbox = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                        .astype(float)
                    )

                    if not self._passes_threshold(
                        class_name,
                        confidence
                    ):
                        continue

                    if class_name in (
                        "player",
                        "goalkeeper",
                        "referee"
                    ):

                        person_xyxy.append(bbox)
                        person_conf.append(confidence)
                        person_class.append(class_id)

                        if class_name == "player":
                            player_detections_total += 1

                        elif class_name == "goalkeeper":
                            goalkeeper_detections_total += 1

                        else:
                            referee_detections_total += 1

                    elif class_name == "ball":

                        raw_ball_candidates_total += 1

                        ball_candidates.append({
                            "bbox": bbox,
                            "confidence": confidence
                        })

            # =================================================
            # PERSONAS -> BYTETRACK
            # =================================================

            if person_xyxy:

                person_detections = sv.Detections(
                    xyxy=np.array(
                        person_xyxy,
                        dtype=np.float32
                    ),
                    confidence=np.array(
                        person_conf,
                        dtype=np.float32
                    ),
                    class_id=np.array(
                        person_class,
                        dtype=int
                    )
                )

            else:

                person_detections = sv.Detections.empty()

            tracked_people = (
                self.person_tracker.update_with_detections(
                    person_detections
                )
            )

            # -------------------------------------------------
            # Guardar personas.
            # -------------------------------------------------

            for detection in tracked_people:

                bbox = detection[0].tolist()

                confidence = (
                    float(detection[2])
                    if detection[2] is not None
                    else None
                )

                class_id = int(
                    detection[3]
                )

                track_id = detection[4]

                if track_id is None:
                    continue

                track_id = int(track_id)

                class_name = class_names.get(
                    class_id,
                    ""
                )

                if class_name in (
                    "player",
                    "goalkeeper"
                ):

                    is_goalkeeper = (
                        class_name == "goalkeeper"
                    )

                    tracks[
                        "players"
                    ][frame_num][track_id] = {

                        "bbox": bbox,

                        "is_goalkeeper":
                            is_goalkeeper,

                        "detection_confidence":
                            confidence
                    }

                    total_player_tracks.add(
                        track_id
                    )

                elif class_name == "referee":

                    tracks[
                        "referees"
                    ][frame_num][track_id] = {

                        "bbox": bbox,

                        "detection_confidence":
                            confidence
                    }

            # =================================================
            # BALÓN
            # =================================================

            chosen_ball = (
                self._select_ball_candidate(
                    ball_candidates
                )
            )

            if chosen_ball is not None:

                bbox = chosen_ball[
                    "bbox"
                ].tolist()

                confidence = chosen_ball[
                    "confidence"
                ]

                self._update_ball_state(
                    bbox
                )

                tracks[
                    "ball"
                ][frame_num][1] = {

                    "bbox": bbox,

                    "track_id": 1,

                    "conf": confidence,

                    "interpolated": False,

                    "predicted": False
                }

                frames_with_real_ball += 1

            else:

                self.ball_missing_frames += 1

                # ---------------------------------------------
                # Predicción corta.
                #
                # Esto NO cuenta como detección real.
                # Solo ayuda a mantener continuidad visual.
                # ---------------------------------------------

                if (
                    self.last_ball_bbox is not None
                    and self.last_ball_velocity is not None
                    and self.ball_missing_frames
                    <= self.max_ball_prediction_frames
                ):

                    dx = float(
                        self.last_ball_velocity[0]
                    )

                    dy = float(
                        self.last_ball_velocity[1]
                    )

                    predicted_bbox = (
                        self.last_ball_bbox.copy()
                    )

                    predicted_bbox[
                        [0, 2]
                    ] += dx

                    predicted_bbox[
                        [1, 3]
                    ] += dy

                    self.last_ball_bbox = (
                        predicted_bbox
                    )

                    self.last_ball_center = (
                        self._center(
                            predicted_bbox
                        )
                    )

                    tracks[
                        "ball"
                    ][frame_num][1] = {

                        "bbox":
                            predicted_bbox.tolist(),

                        "track_id": None,

                        "conf": None,

                        "interpolated": True,

                        "predicted": True
                    }

                    frames_with_predicted_ball += 1

        # =====================================================
        # INFORME DE CALIDAD
        # =====================================================

        total_frames = len(frames)

        if total_frames:

            real_ball_percentage = (
                frames_with_real_ball
                / total_frames
                * 100.0
            )

            usable_ball_percentage = (
                (
                    frames_with_real_ball
                    +
                    frames_with_predicted_ball
                )
                / total_frames
                * 100.0
            )

        else:

            real_ball_percentage = 0.0
            usable_ball_percentage = 0.0

        print()
        print(
            "========================================"
        )
        print("CALIDAD DEL TRACKING V2")
        print(
            "========================================"
        )

        print(
            f"Frames del vídeo: "
            f"{total_frames}"
        )

        print(
            f"Detecciones player YOLO: "
            f"{player_detections_total}"
        )

        print(
            f"Detecciones goalkeeper YOLO: "
            f"{goalkeeper_detections_total}"
        )

        print(
            f"Detecciones referee YOLO: "
            f"{referee_detections_total}"
        )

        print(
            f"Candidatos de balón YOLO: "
            f"{raw_ball_candidates_total}"
        )

        print(
            f"Balón REAL seleccionado: "
            f"{frames_with_real_ball} "
            f"({real_ball_percentage:.1f}%)"
        )

        print(
            f"Balón predicho en huecos cortos: "
            f"{frames_with_predicted_ball}"
        )

        print(
            f"Frames con balón utilizable: "
            f"{frames_with_real_ball + frames_with_predicted_ball} "
            f"({usable_ball_percentage:.1f}%)"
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

            directory = os.path.dirname(
                stub_path
            )

            if directory:
                os.makedirs(
                    directory,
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
    # DIBUJAR ELIPSE
    # =========================================================

    def draw_ellipse(
        self,
        frame,
        bbox,
        color,
        track_id=None
    ):

        y2 = int(bbox[3])

        x_center, _ = (
            get_center_of_bbox(
                bbox
            )
        )

        width = get_bbox_width(
            bbox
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
                max(1, int(width)),
                max(
                    1,
                    int(0.35 * width)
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
                - rectangle_width // 2
            )

            x2_rect = (
                x_center
                + rectangle_width // 2
            )

            y1_rect = (
                y2
                - rectangle_height // 2
                + 15
            )

            y2_rect = (
                y2
                + rectangle_height // 2
                + 15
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

            text = str(track_id)

            (text_width, _), _ = (
                cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    2
                )
            )

            text_x = int(
                x_center
                - text_width / 2
            )

            cv2.putText(
                frame,
                text,
                (
                    text_x,
                    int(y1_rect + 15)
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

        y = int(bbox[1])

        x, _ = get_center_of_bbox(
            bbox
        )

        triangle_points = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20]
        ])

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

        height, width = frame.shape[:2]

        panel_width = 520
        panel_height = 120
        margin = 30

        x1 = max(
            0,
            width - panel_width - margin
        )

        y1 = max(
            0,
            height - panel_height - margin
        )

        x2 = min(
            width,
            x1 + panel_width
        )

        y2 = min(
            height,
            y1 + panel_height
        )

        overlay = frame.copy()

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
                / denominator
            )

            team_2 = (
                team_2_frames
                / denominator
            )

        cv2.putText(
            frame,
            (
                "Team 1 Ball Control: "
                f"{team_1 * 100:.2f}%"
            ),
            (x1 + 25, y1 + 45),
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
            (x1 + 25, y1 + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 0),
            2
        )

        return frame


    # =========================================================
    # ANOTACIONES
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
                tracks["players"][frame_num]
            )

            ball_dict = (
                tracks["ball"][frame_num]
            )

            referee_dict = (
                tracks["referees"][frame_num]
            )

            # Jugadores
            for track_id, player in (
                player_dict.items()
            ):

                color = player.get(
                    "team_color",
                    (128, 128, 128)
                )

                frame = self.draw_ellipse(
                    frame,
                    player["bbox"],
                    color,
                    track_id
                )

                if player.get(
                    "has_ball",
                    False
                ):

                    frame = self.draw_triangle(
                        frame,
                        player["bbox"],
                        (0, 0, 255)
                    )

            # Árbitros
            for _, referee in (
                referee_dict.items()
            ):

                frame = self.draw_ellipse(
                    frame,
                    referee["bbox"],
                    (0, 255, 255)
                )

            # Balón
            for _, ball in (
                ball_dict.items()
            ):

                if ball.get(
                    "predicted",
                    False
                ):

                    # Amarillo = posición predicha
                    ball_color = (
                        0,
                        255,
                        255
                    )

                else:

                    # Verde = detección real
                    ball_color = (
                        0,
                        255,
                        0
                    )

                frame = self.draw_triangle(
                    frame,
                    ball["bbox"],
                    ball_color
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