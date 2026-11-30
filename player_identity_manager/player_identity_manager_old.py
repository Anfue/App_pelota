#player_identity_manager/player_identity_manager.py
from collections import defaultdict
import math
import numpy as np


class PlayerIdentityManager:
    """
    Convierte los track_id temporales de ByteTrack en player_id
    más persistentes.

    IMPORTANTE:
    player_id NO es todavía el dorsal real.

    Ejemplo:
        ByteTrack 79  -> PLAYER 7
        ByteTrack 335 -> PLAYER 7
        ByteTrack 714 -> PLAYER 7

    El objetivo es que desapariciones cortas del tracker no creen
    automáticamente un "jugador nuevo" en estadísticas.
    """

    def __init__(
        self,
        fps=25,
        max_missing_seconds=2.0,
        max_distance_pixels=180,
        team_mismatch_penalty=500,
        goalkeeper_mismatch_penalty=1000
    ):

        self.fps = max(float(fps), 1.0)

        self.max_missing_frames = int(
            max_missing_seconds * self.fps
        )

        self.max_distance_pixels = float(
            max_distance_pixels
        )

        self.team_mismatch_penalty = float(
            team_mismatch_penalty
        )

        self.goalkeeper_mismatch_penalty = float(
            goalkeeper_mismatch_penalty
        )

        self.next_player_id = 1

        # player_id -> información histórica
        self.players = {}

        # track_id ByteTrack -> player_id persistente
        self.track_to_player = {}

        # Para diagnóstico
        self.merges = []

        self.identity_history = defaultdict(list)


    # =========================================================
    # POSICIÓN
    # =========================================================

    @staticmethod
    def _get_position(track):

        position = track.get("position")

        if position is not None:
            return (
                float(position[0]),
                float(position[1])
            )

        bbox = track.get("bbox")

        if bbox is None or len(bbox) != 4:
            return None

        x1, y1, x2, y2 = bbox

        # Pie del jugador
        return (
            float((x1 + x2) / 2.0),
            float(y2)
        )


    # =========================================================
    # DISTANCIA
    # =========================================================

    @staticmethod
    def _distance(p1, p2):

        if p1 is None or p2 is None:
            return float("inf")

        return math.hypot(
            p1[0] - p2[0],
            p1[1] - p2[1]
        )


    # =========================================================
    # NUEVA IDENTIDAD
    # =========================================================

    def _create_identity(
        self,
        track_id,
        track,
        frame_num
    ):

        player_id = self.next_player_id
        self.next_player_id += 1

        position = self._get_position(track)

        self.players[player_id] = {

            "player_id": player_id,

            "last_track_id": track_id,

            "last_position": position,

            "previous_position": None,

            "velocity": (0.0, 0.0),

            "last_frame": frame_num,

            "team": track.get("team", 0),

            "is_goalkeeper": track.get(
                "is_goalkeeper",
                False
            ),

            "track_ids": {track_id},

            "frames_seen": 1
        }

        self.track_to_player[
            track_id
        ] = player_id

        return player_id


    # =========================================================
    # PREDECIR POSICIÓN
    # =========================================================

    def _predict_position(
        self,
        identity,
        frame_num
    ):

        last_position = identity[
            "last_position"
        ]

        if last_position is None:
            return None

        missing_frames = max(
            0,
            frame_num - identity["last_frame"]
        )

        vx, vy = identity.get(
            "velocity",
            (0.0, 0.0)
        )

        # No extrapolamos indefinidamente.
        prediction_frames = min(
            missing_frames,
            int(self.fps * 0.5)
        )

        return (
            last_position[0]
            + vx * prediction_frames,

            last_position[1]
            + vy * prediction_frames
        )


    # =========================================================
    # COSTE DE ASOCIACIÓN
    # =========================================================

    def _association_cost(
        self,
        identity,
        track,
        frame_num
    ):

        frames_missing = (
            frame_num
            - identity["last_frame"]
        )

        if frames_missing < 0:
            return float("inf")

        if (
            frames_missing
            > self.max_missing_frames
        ):
            return float("inf")

        current_position = (
            self._get_position(track)
        )

        predicted_position = (
            self._predict_position(
                identity,
                frame_num
            )
        )

        distance = self._distance(
            current_position,
            predicted_position
        )

        # Permitimos algo más de desplazamiento cuanto más
        # tiempo ha estado desaparecido.
        dynamic_max_distance = (
            self.max_distance_pixels
            +
            min(
                frames_missing,
                self.max_missing_frames
            ) * 2.0
        )

        if distance > dynamic_max_distance:
            return float("inf")

        cost = distance

        # -----------------------------------------------------
        # EQUIPO
        # -----------------------------------------------------

        old_team = identity.get(
            "team",
            0
        )

        new_team = track.get(
            "team",
            0
        )

        if (
            old_team in (1, 2)
            and new_team in (1, 2)
            and old_team != new_team
        ):
            cost += self.team_mismatch_penalty

        # -----------------------------------------------------
        # PORTERO
        # -----------------------------------------------------

        old_goalkeeper = bool(
            identity.get(
                "is_goalkeeper",
                False
            )
        )

        new_goalkeeper = bool(
            track.get(
                "is_goalkeeper",
                False
            )
        )

        if old_goalkeeper != new_goalkeeper:
            cost += self.goalkeeper_mismatch_penalty

        return cost


    # =========================================================
    # ACTUALIZAR IDENTIDAD
    # =========================================================

    def _update_identity(
        self,
        player_id,
        track_id,
        track,
        frame_num
    ):

        identity = self.players[
            player_id
        ]

        new_position = self._get_position(
            track
        )

        old_position = identity.get(
            "last_position"
        )

        frame_difference = max(
            1,
            frame_num - identity["last_frame"]
        )

        if (
            new_position is not None
            and old_position is not None
        ):

            measured_velocity = (

                (
                    new_position[0]
                    - old_position[0]
                )
                / frame_difference,

                (
                    new_position[1]
                    - old_position[1]
                )
                / frame_difference
            )

            old_velocity = identity.get(
                "velocity",
                (0.0, 0.0)
            )

            # Suavizado
            identity["velocity"] = (

                0.70 * old_velocity[0]
                + 0.30 * measured_velocity[0],

                0.70 * old_velocity[1]
                + 0.30 * measured_velocity[1]
            )

        identity[
            "previous_position"
        ] = old_position

        identity[
            "last_position"
        ] = new_position

        identity[
            "last_frame"
        ] = frame_num

        identity[
            "last_track_id"
        ] = track_id

        identity[
            "frames_seen"
        ] += 1

        identity[
            "track_ids"
        ].add(track_id)

        team = track.get(
            "team",
            0
        )

        if team in (1, 2):
            identity["team"] = team

        if track.get(
            "is_goalkeeper",
            False
        ):
            identity[
                "is_goalkeeper"
            ] = True

        self.track_to_player[
            track_id
        ] = player_id


    # =========================================================
    # PROCESAR TODOS LOS TRACKS
    # =========================================================

    def assign_identities(
        self,
        tracks,
        start_frame=0
    ):

        player_frames = tracks.get(
            "players",
            []
        )

        for local_frame_num, frame_players in enumerate(
            player_frames
        ):

            # Número de frame GLOBAL del partido.
            # Evita que cada bloque de 200 vuelva a empezar en frame 0.
            frame_num = int(start_frame) + int(local_frame_num)

            # Evita asignar dos tracks simultáneos
            # al mismo jugador persistente.
            identities_used_this_frame = set()

            for track_id, track in (
                frame_players.items()
            ):

                # ---------------------------------------------
                # Track ByteTrack que ya conocemos
                # ---------------------------------------------

                if track_id in self.track_to_player:

                    player_id = (
                        self.track_to_player[
                            track_id
                        ]
                    )

                    self._update_identity(
                        player_id,
                        track_id,
                        track,
                        frame_num
                    )

                    identities_used_this_frame.add(
                        player_id
                    )

                    track[
                        "player_id"
                    ] = player_id

                    self.identity_history[
                        player_id
                    ].append(
                        (frame_num, track_id)
                    )

                    continue

                # ---------------------------------------------
                # Track nuevo: buscar identidad desaparecida
                # ---------------------------------------------

                best_player_id = None
                best_cost = float("inf")

                for player_id, identity in (
                    self.players.items()
                ):

                    if (
                        player_id
                        in identities_used_this_frame
                    ):
                        continue

                    # No fusionamos con una identidad cuyo
                    # track anterior sigue presente en este frame.
                    previous_track = identity.get(
                        "last_track_id"
                    )

                    if (
                        previous_track
                        in frame_players
                    ):
                        continue

                    cost = self._association_cost(
                        identity,
                        track,
                        frame_num
                    )

                    if cost < best_cost:

                        best_cost = cost
                        best_player_id = (
                            player_id
                        )

                # ---------------------------------------------
                # Reutilizar identidad
                # ---------------------------------------------

                if (
                    best_player_id is not None
                    and np.isfinite(best_cost)
                ):

                    old_track = self.players[
                        best_player_id
                    ][
                        "last_track_id"
                    ]

                    self._update_identity(
                        best_player_id,
                        track_id,
                        track,
                        frame_num
                    )

                    track[
                        "player_id"
                    ] = best_player_id

                    identities_used_this_frame.add(
                        best_player_id
                    )

                    self.identity_history[
                        best_player_id
                    ].append(
                        (frame_num, track_id)
                    )

                    if old_track != track_id:

                        self.merges.append({

                            "frame":
                                frame_num,

                            "old_track":
                                old_track,

                            "new_track":
                                track_id,

                            "player_id":
                                best_player_id,

                            "cost":
                                round(
                                    best_cost,
                                    2
                                )
                        })

                # ---------------------------------------------
                # Jugador completamente nuevo
                # ---------------------------------------------

                else:

                    player_id = (
                        self._create_identity(
                            track_id,
                            track,
                            frame_num
                        )
                    )

                    track[
                        "player_id"
                    ] = player_id

                    identities_used_this_frame.add(
                        player_id
                    )

                    self.identity_history[
                        player_id
                    ].append(
                        (frame_num, track_id)
                    )

        self._print_report()

        return tracks


    # =========================================================
    # INFORME
    # =========================================================

    def _print_report(self):

        byte_tracks = set()

        for identity in self.players.values():

            byte_tracks.update(
                identity["track_ids"]
            )

        print()
        print(
            "========================================"
        )
        print(
            "IDENTIDAD DE JUGADORES"
        )
        print(
            "========================================"
        )

        print(
            f"Track IDs ByteTrack observados: "
            f"{len(byte_tracks)}"
        )

        print(
            f"Identidades persistentes creadas: "
            f"{len(self.players)}"
        )

        print(
            f"Reconexiones realizadas: "
            f"{len(self.merges)}"
        )

        print(
            "========================================"
        )

        if self.merges:

            print(
                "Ejemplos de reconexiones:"
            )

            for merge in self.merges[:15]:

                print(
                    f"Track "
                    f"{merge['old_track']} -> "
                    f"{merge['new_track']} "
                    f"= PLAYER "
                    f"{merge['player_id']} "
                    f"(frame "
                    f"{merge['frame']}, "
                    f"coste "
                    f"{merge['cost']})"
                )

        print(
            "========================================"
        )
        print()