import math
from collections import deque


class PossessionAnalyzer:
    """
    Analizador temporal de posesión.

    Objetivos:
    - Evitar cambios de posesión por ruido frame a frame.
    - Asociar el balón principalmente con los pies del jugador.
    - Mantener brevemente la posesión cuando el balón está libre
      o desaparece.
    - Exigir varios frames para confirmar un cambio de jugador.
    - Separar:
        * jugador poseedor
        * equipo poseedor
        * balón libre / desconocido
    """

    def __init__(
        self,
        max_ball_distance=80,
        keep_ball_distance=105,
        confirm_frames=4,
        max_free_frames=12,
        history_size=15
    ):
        # Distancia máxima para adquirir posesión
        self.max_ball_distance = max_ball_distance

        # Distancia algo mayor para conservar una posesión existente
        self.keep_ball_distance = keep_ball_distance

        # Frames consecutivos necesarios para confirmar cambio
        self.confirm_frames = confirm_frames

        # Frames durante los que mantenemos la última posesión
        # si temporalmente no podemos asociar el balón
        self.max_free_frames = max_free_frames

        self.current_player = None
        self.current_team = None

        self.candidate_player = None
        self.candidate_team = None
        self.candidate_frames = 0

        self.free_frames = 0

        self.history = deque(maxlen=history_size)

        self.team_possession_frames = {
            1: 0,
            2: 0
        }

        self.unknown_frames = 0


    # ---------------------------------------------------------
    # GEOMETRÍA
    # ---------------------------------------------------------

    @staticmethod
    def _distance(point1, point2):
        return math.sqrt(
            (point1[0] - point2[0]) ** 2
            +
            (point1[1] - point2[1]) ** 2
        )


    @staticmethod
    def _ball_center(ball_bbox):
        x1, y1, x2, y2 = ball_bbox

        return (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )


    @staticmethod
    def _player_foot_points(player_bbox):
        """
        Devuelve tres puntos en la parte inferior del jugador:
        pie izquierdo, centro y pie derecho.
        """

        x1, y1, x2, y2 = player_bbox

        width = x2 - x1

        left_foot = (
            x1 + width * 0.20,
            y2
        )

        center_foot = (
            (x1 + x2) / 2,
            y2
        )

        right_foot = (
            x2 - width * 0.20,
            y2
        )

        return (
            left_foot,
            center_foot,
            right_foot
        )


    def _distance_ball_to_player(
        self,
        ball_position,
        player_bbox
    ):
        feet = self._player_foot_points(
            player_bbox
        )

        return min(
            self._distance(
                ball_position,
                foot
            )
            for foot in feet
        )


    # ---------------------------------------------------------
    # BUSCAR JUGADOR MÁS PROBABLE
    # ---------------------------------------------------------

    def _find_closest_player(
        self,
        players,
        ball_bbox
    ):

        if ball_bbox is None:
            return None, None, float("inf")

        ball_position = self._ball_center(
            ball_bbox
        )

        best_player = None
        best_team = None
        best_distance = float("inf")


        for player_id, player in players.items():

            bbox = player.get("bbox")

            if bbox is None:
                continue

            team = player.get("team", 0)

            # No usamos jugadores cuyo equipo
            # todavía no conocemos
            if team not in (1, 2):
                continue


            distance = self._distance_ball_to_player(
                ball_position,
                bbox
            )


            if distance < best_distance:

                best_distance = distance
                best_player = player_id
                best_team = team


        return (
            best_player,
            best_team,
            best_distance
        )


    # ---------------------------------------------------------
    # CONFIRMAR CAMBIO
    # ---------------------------------------------------------

    def _set_candidate(
        self,
        player_id,
        team
    ):

        if (
            player_id == self.candidate_player
            and team == self.candidate_team
        ):

            self.candidate_frames += 1

        else:

            self.candidate_player = player_id
            self.candidate_team = team
            self.candidate_frames = 1


    def _clear_candidate(self):

        self.candidate_player = None
        self.candidate_team = None
        self.candidate_frames = 0


    def _confirm_candidate(self):

        self.current_player = (
            self.candidate_player
        )

        self.current_team = (
            self.candidate_team
        )

        self.free_frames = 0

        self._clear_candidate()


    # ---------------------------------------------------------
    # PROCESAR FRAME
    # ---------------------------------------------------------

    def update(
        self,
        players,
        ball_bbox
    ):
        """
        Procesa un frame.

        Devuelve:

        {
            "player_id": ...,
            "team": ...,
            "status": ...,
            "distance": ...
        }

        status puede ser:

        acquired
        maintained
        pending
        grace
        unknown
        changed
        """

        (
            closest_player,
            closest_team,
            closest_distance
        ) = self._find_closest_player(
            players,
            ball_bbox
        )


        # =====================================================
        # NO HAY CANDIDATO CERCANO
        # =====================================================

        if (
            closest_player is None
            or closest_distance > self.max_ball_distance
        ):

            self._clear_candidate()

            if self.current_team in (1, 2):

                self.free_frames += 1

                if (
                    self.free_frames
                    <= self.max_free_frames
                ):

                    result = {
                        "player_id": self.current_player,
                        "team": self.current_team,
                        "status": "grace",
                        "distance": closest_distance
                    }

                    self.history.append(result)

                    return result


            # Hemos perdido la posesión
            self.current_player = None
            self.current_team = None

            result = {
                "player_id": None,
                "team": None,
                "status": "unknown",
                "distance": closest_distance
            }

            self.history.append(result)

            return result


        # =====================================================
        # TODAVÍA NO TENEMOS POSEEDOR
        # =====================================================

        if self.current_player is None:

            self._set_candidate(
                closest_player,
                closest_team
            )

            if (
                self.candidate_frames
                >= self.confirm_frames
            ):

                self._confirm_candidate()

                result = {
                    "player_id": self.current_player,
                    "team": self.current_team,
                    "status": "acquired",
                    "distance": closest_distance
                }

            else:

                result = {
                    "player_id": None,
                    "team": None,
                    "status": "pending",
                    "distance": closest_distance
                }

            self.history.append(result)

            return result


        # =====================================================
        # MISMO JUGADOR
        # =====================================================

        if closest_player == self.current_player:

            if (
                closest_distance
                <= self.keep_ball_distance
            ):

                self.free_frames = 0
                self._clear_candidate()

                result = {
                    "player_id": self.current_player,
                    "team": self.current_team,
                    "status": "maintained",
                    "distance": closest_distance
                }

                self.history.append(result)

                return result


        # =====================================================
        # POSIBLE CAMBIO DE JUGADOR
        # =====================================================

        self._set_candidate(
            closest_player,
            closest_team
        )


        if (
            self.candidate_frames
            >= self.confirm_frames
        ):

            old_team = self.current_team

            self._confirm_candidate()

            status = (
                "changed"
                if old_team != self.current_team
                else "acquired"
            )

            result = {
                "player_id": self.current_player,
                "team": self.current_team,
                "status": status,
                "distance": closest_distance
            }

            self.history.append(result)

            return result


        # Mientras esperamos confirmación,
        # conservamos la posesión anterior.

        result = {
            "player_id": self.current_player,
            "team": self.current_team,
            "status": "pending",
            "distance": closest_distance
        }

        self.history.append(result)

        return result


    # ---------------------------------------------------------
    # REGISTRAR POSESIÓN
    # ---------------------------------------------------------

    def register_frame(self, result):

        team = result.get("team")

        if team in (1, 2):

            self.team_possession_frames[team] += 1

        else:

            self.unknown_frames += 1


    # ---------------------------------------------------------
    # RESULTADOS
    # ---------------------------------------------------------

    def get_possession_percentages(self):

        team_1 = self.team_possession_frames[1]
        team_2 = self.team_possession_frames[2]

        total = team_1 + team_2

        if total == 0:

            return {
                1: 0.0,
                2: 0.0
            }


        return {
            1: (team_1 / total) * 100,
            2: (team_2 / total) * 100
        }


    def reset(self):

        self.current_player = None
        self.current_team = None

        self.candidate_player = None
        self.candidate_team = None
        self.candidate_frames = 0

        self.free_frames = 0

        self.history.clear()

        self.team_possession_frames = {
            1: 0,
            2: 0
        }

        self.unknown_frames = 0