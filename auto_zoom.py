# auto_zoom/auto_zoom.py

import cv2
import numpy as np
import math


class AutoZoom:
    """
    Autozoom virtual para partidos de fútbol.

    La analítica se hace SIEMPRE sobre el vídeo original.
    Este módulo únicamente genera una versión visual recortada
    y reescalada al final del procesamiento.

    El encuadre usa:
        - posición del balón
        - jugadores cercanos al balón
        - suavizado temporal
        - zoom más fuerte cuando la acción está lejos
        - apertura progresiva cuando se pierde el balón
    """

    def __init__(
        self,
        fps=25,
        min_zoom=1.00,
        max_zoom=1.75,
        center_tau=0.35,
        zoom_tau=0.50,
        nearby_player_radius=350,
        ball_weight=0.70,
        lost_ball_open_after=45,
        center_deadzone=70,
        zoom_hold_seconds=1.5
    ):

        self.fps = max(float(fps), 1.0)

        self.min_zoom = float(min_zoom)
        self.max_zoom = float(max_zoom)

        self.center_tau = float(center_tau)
        self.zoom_tau = float(zoom_tau)

        self.nearby_player_radius = float(
            nearby_player_radius
        )

        self.ball_weight = float(ball_weight)

        self.lost_ball_open_after = int(
            lost_ball_open_after
        )

        # V6: evita el baile de cámara.
        self.center_deadzone = float(center_deadzone)
        self.zoom_hold_frames = max(1, int(round(float(zoom_hold_seconds) * self.fps)))
        self.zoom_state = "medium"
        self.pending_zoom_state = self.zoom_state
        self.pending_zoom_frames = 0

        # Estado temporal
        self.current_center = None
        self.current_zoom = self.min_zoom

        self.last_valid_ball_center = None
        self.frames_without_ball = 0


    # =========================================================
    # UTILIDADES
    # =========================================================

    @staticmethod
    def _bbox_center(bbox):

        if bbox is None or len(bbox) != 4:
            return None

        x1, y1, x2, y2 = bbox

        return np.array([
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0
        ], dtype=np.float32)


    @staticmethod
    def _distance(point_a, point_b):

        if point_a is None or point_b is None:
            return float("inf")

        return float(
            np.linalg.norm(
                point_a - point_b
            )
        )


    def _smoothing_alpha(self, tau):

        """
        Suavizado independiente de los FPS.

        Así funciona parecido en vídeos de 25, 30 o 50 fps.
        """

        if tau <= 0:
            return 1.0

        dt = 1.0 / self.fps

        return 1.0 - math.exp(
            -dt / tau
        )


    # =========================================================
    # BALÓN
    # =========================================================

    def _get_ball_center(
        self,
        ball_frame
    ):

        if ball_frame is None:
            return None

        ball = ball_frame.get(
            1
        )

        if ball is None:
            return None

        bbox = ball.get(
            "bbox"
        )

        if bbox is None:
            return None

        return self._bbox_center(
            bbox
        )


    # =========================================================
    # CENTRO DE LA ACCIÓN
    # =========================================================

    def _get_action_center(
        self,
        ball_center,
        players_frame
    ):

        """
        El balón manda, pero añadimos información de
        los jugadores cercanos para que la cámara no
        quede excesivamente pegada al balón.
        """

        if ball_center is None:
            return None


        nearby_players = []


        for _, player in players_frame.items():

            bbox = player.get(
                "bbox"
            )

            player_center = (
                self._bbox_center(
                    bbox
                )
            )

            if player_center is None:
                continue


            distance = self._distance(
                ball_center,
                player_center
            )


            if (
                distance
                <= self.nearby_player_radius
            ):

                nearby_players.append(
                    player_center
                )


        # Si no hay jugadores próximos,
        # seguimos directamente el balón.
        if not nearby_players:

            return ball_center.copy()


        players_center = np.mean(
            nearby_players,
            axis=0
        )


        # Mezcla:
        #
        # 70% balón
        # 30% jugadores próximos
        #
        action_center = (
            self.ball_weight
            *
            ball_center
            +
            (
                1.0
                -
                self.ball_weight
            )
            *
            players_center
        )


        return action_center


    # =========================================================
    # ZOOM OBJETIVO
    # =========================================================

    def _get_target_zoom(
        self,
        ball_center,
        frame_width,
        frame_height
    ):
        """V6: zoom por estados estables con histéresis."""
        if ball_center is None:
            return self.current_zoom

        y = float(ball_center[1]) / max(float(frame_height), 1.0)
        y = float(np.clip(y, 0.0, 1.0))

        zoom_levels = {
            "wide": float(np.clip(1.12, self.min_zoom, self.max_zoom)),
            "medium": float(np.clip(1.28, self.min_zoom, self.max_zoom)),
            "tight": float(np.clip(1.42, self.min_zoom, self.max_zoom)),
        }

        if self.zoom_state == "tight":
            candidate = "medium" if y > 0.43 else "tight"
        elif self.zoom_state == "wide":
            candidate = "medium" if y < 0.67 else "wide"
        else:
            if y < 0.30:
                candidate = "tight"
            elif y > 0.78:
                candidate = "wide"
            else:
                candidate = "medium"

        if candidate != self.zoom_state:
            if candidate == self.pending_zoom_state:
                self.pending_zoom_frames += 1
            else:
                self.pending_zoom_state = candidate
                self.pending_zoom_frames = 1
            if self.pending_zoom_frames >= self.zoom_hold_frames:
                self.zoom_state = candidate
                self.pending_zoom_state = candidate
                self.pending_zoom_frames = 0
        else:
            self.pending_zoom_state = self.zoom_state
            self.pending_zoom_frames = 0

        return zoom_levels[self.zoom_state]


    # =========================================================
    # SUAVIZADO
    # =========================================================

    def _smooth_center(
        self,
        target_center
    ):

        if target_center is None:

            return self.current_center


        if self.current_center is None:

            self.current_center = (
                target_center.copy()
            )

            return self.current_center


        delta = target_center - self.current_center
        distance = float(np.linalg.norm(delta))

        # V6: zona muerta para no perseguir cada pequeño movimiento.
        if distance <= self.center_deadzone:
            return self.current_center

        alpha = self._smoothing_alpha(
            self.center_tau
        )

        direction = delta / max(distance, 1e-6)
        effective_target = target_center - direction * self.center_deadzone

        self.current_center = (
            self.current_center
            +
            alpha
            *
            (
                effective_target
                -
                self.current_center
            )
        )


        return self.current_center


    def _smooth_zoom(
        self,
        target_zoom
    ):

        alpha = self._smoothing_alpha(
            self.zoom_tau
        )


        self.current_zoom = (
            self.current_zoom
            +
            alpha
            *
            (
                target_zoom
                -
                self.current_zoom
            )
        )


        self.current_zoom = float(
            np.clip(
                self.current_zoom,
                self.min_zoom,
                self.max_zoom
            )
        )


        return self.current_zoom


    # =========================================================
    # CROP
    # =========================================================

    def _crop_and_resize(
        self,
        frame,
        center,
        zoom
    ):

        frame_height, frame_width = (
            frame.shape[:2]
        )


        if center is None:

            center = np.array([
                frame_width / 2.0,
                frame_height / 2.0
            ])


        # Cuanto mayor es zoom,
        # menor es la ventana que recortamos.
        crop_width = int(
            frame_width
            /
            max(
                zoom,
                1.0
            )
        )


        crop_height = int(
            frame_height
            /
            max(
                zoom,
                1.0
            )
        )


        # Mantener exactamente el ratio original.
        aspect_ratio = (
            frame_width
            /
            frame_height
        )


        crop_height = int(
            crop_width
            /
            aspect_ratio
        )


        if crop_height > frame_height:

            crop_height = frame_height

            crop_width = int(
                crop_height
                *
                aspect_ratio
            )


        crop_width = max(
            2,
            min(
                crop_width,
                frame_width
            )
        )

        crop_height = max(
            2,
            min(
                crop_height,
                frame_height
            )
        )


        center_x = float(
            center[0]
        )

        center_y = float(
            center[1]
        )


        half_width = (
            crop_width
            /
            2.0
        )

        half_height = (
            crop_height
            /
            2.0
        )


        # -----------------------------------------------------
        # Evitar salirnos del frame
        # -----------------------------------------------------

        center_x = np.clip(
            center_x,
            half_width,
            frame_width
            -
            half_width
        )


        center_y = np.clip(
            center_y,
            half_height,
            frame_height
            -
            half_height
        )


        x1 = int(
            round(
                center_x
                -
                half_width
            )
        )

        y1 = int(
            round(
                center_y
                -
                half_height
            )
        )


        x2 = (
            x1
            +
            crop_width
        )

        y2 = (
            y1
            +
            crop_height
        )


        # Corrección final de seguridad
        if x1 < 0:
            x1 = 0
            x2 = crop_width

        if y1 < 0:
            y1 = 0
            y2 = crop_height

        if x2 > frame_width:
            x2 = frame_width
            x1 = frame_width - crop_width

        if y2 > frame_height:
            y2 = frame_height
            y1 = frame_height - crop_height


        crop = frame[
            y1:y2,
            x1:x2
        ]


        if crop.size == 0:

            return frame.copy()


        # Volvemos a resolución original
        zoomed_frame = cv2.resize(
            crop,
            (
                frame_width,
                frame_height
            ),
            interpolation=cv2.INTER_LINEAR
        )


        return zoomed_frame


    # =========================================================
    # GENERAR VÍDEO AUTOZOOM
    # =========================================================

    def apply(
        self,
        video_frames,
        tracks
    ):

        """
        Devuelve una lista de frames con autozoom.

        IMPORTANTE:
        video_frames deben ser los frames ORIGINALES,
        no los frames que ya contienen las anotaciones.
        """

        output_frames = []


        total_frames = len(
            video_frames
        )


        for frame_num in range(
            total_frames
        ):

            frame = video_frames[
                frame_num
            ]


            frame_height, frame_width = (
                frame.shape[:2]
            )


            # ---------------------------------------------
            # BALÓN
            # ---------------------------------------------

            if (
                frame_num
                <
                len(
                    tracks.get(
                        "ball",
                        []
                    )
                )
            ):

                ball_frame = (
                    tracks[
                        "ball"
                    ][frame_num]
                )

            else:

                ball_frame = {}


            ball_center = (
                self._get_ball_center(
                    ball_frame
                )
            )


            # ---------------------------------------------
            # JUGADORES
            # ---------------------------------------------

            if (
                frame_num
                <
                len(
                    tracks.get(
                        "players",
                        []
                    )
                )
            ):

                players_frame = (
                    tracks[
                        "players"
                    ][frame_num]
                )

            else:

                players_frame = {}


            # =============================================
            # BALÓN DETECTADO
            # =============================================

            if ball_center is not None:

                self.frames_without_ball = 0

                self.last_valid_ball_center = (
                    ball_center.copy()
                )


                target_center = (
                    self._get_action_center(
                        ball_center,
                        players_frame
                    )
                )


                target_zoom = (
                    self._get_target_zoom(
                        ball_center,
                        frame_width,
                        frame_height
                    )
                )


            # =============================================
            # BALÓN PERDIDO
            # =============================================

            else:

                self.frames_without_ball += 1


                # Durante una pérdida breve mantenemos
                # el último lugar conocido.
                if (
                    self.last_valid_ball_center
                    is not None
                    and
                    self.frames_without_ball
                    <=
                    self.lost_ball_open_after
                ):

                    target_center = (
                        self.last_valid_ball_center
                    )

                    target_zoom = (
                        self.current_zoom
                    )


                else:

                    # Si lo perdemos durante más tiempo,
                    # abrimos progresivamente el plano.
                    target_center = (
                        self.current_center
                    )

                    target_zoom = (
                        self.min_zoom
                    )


            # ---------------------------------------------
            # SUAVIZAR MOVIMIENTO
            # ---------------------------------------------

            smooth_center = (
                self._smooth_center(
                    target_center
                )
            )


            smooth_zoom = (
                self._smooth_zoom(
                    target_zoom
                )
            )


            # ---------------------------------------------
            # CROP + RESIZE
            # ---------------------------------------------

            zoomed_frame = (
                self._crop_and_resize(
                    frame,
                    smooth_center,
                    smooth_zoom
                )
            )


            output_frames.append(
                zoomed_frame
            )


        return output_frames