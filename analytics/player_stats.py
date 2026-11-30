# analytics/player_stats.py

import csv
import os
from collections import defaultdict


class PlayerStatsManager:
    """
    Agrega estadísticas por track_id.

    IMPORTANTE:
    De momento las estadísticas corresponden al ID interno
    generado por ByteTrack.

    Más adelante añadiremos reconciliación/ReID para unir
    diferentes track_id que pertenezcan al mismo jugador real.
    """

    def __init__(self, fps):

        self.fps = fps

        self.stats = {}

        # Para contar un nuevo "toque" cuando el jugador
        # pasa de no tener balón a tenerlo.
        self.previous_has_ball = defaultdict(
            lambda: False
        )


    # =========================================================
    # CREAR JUGADOR
    # =========================================================

    def _create_player(self, player_id):

        self.stats[player_id] = {

            "player_id": player_id,

            "team_votes": {
                1: 0,
                2: 0
            },

            "goalkeeper_frames": 0,

            "frames_seen": 0,

            "first_frame": None,
            "last_frame": None,

            "distance_m": 0.0,

            "max_speed_kmh": 0.0,

            "speed_sum": 0.0,
            "speed_samples": 0,

            "possession_frames": 0,

            "touches": 0
        }


    # =========================================================
    # ANALIZAR TRACKS
    # =========================================================

    def analyze_tracks(self, tracks):

        players = tracks.get(
            "players",
            []
        )


        for frame_num, frame_players in enumerate(
            players
        ):

            current_has_ball = set()


            for player_id, track in (
                frame_players.items()
            ):

                if player_id not in self.stats:

                    self._create_player(
                        player_id
                    )


                stat = self.stats[
                    player_id
                ]


                # ---------------------------------------------
                # Frames visible
                # ---------------------------------------------

                stat[
                    "frames_seen"
                ] += 1


                if stat[
                    "first_frame"
                ] is None:

                    stat[
                        "first_frame"
                    ] = frame_num


                stat[
                    "last_frame"
                ] = frame_num


                # ---------------------------------------------
                # Equipo
                # ---------------------------------------------

                team = track.get(
                    "team",
                    0
                )


                if team in (1, 2):

                    stat[
                        "team_votes"
                    ][team] += 1


                # ---------------------------------------------
                # Portero
                # ---------------------------------------------

                if track.get(
                    "is_goalkeeper",
                    False
                ):

                    stat[
                        "goalkeeper_frames"
                    ] += 1


                # ---------------------------------------------
                # Distancia
                # ---------------------------------------------

                distance = track.get(
                    "distance"
                )


                if distance is not None:

                    # distance ya es acumulativa dentro
                    # de SpeedAndDistanceEstimator.
                    stat[
                        "distance_m"
                    ] = max(
                        stat["distance_m"],
                        float(distance)
                    )


                # ---------------------------------------------
                # Velocidad
                # ---------------------------------------------

                speed = track.get(
                    "speed"
                )


                if speed is not None:

                    speed = float(speed)

                    stat[
                        "max_speed_kmh"
                    ] = max(
                        stat[
                            "max_speed_kmh"
                        ],
                        speed
                    )


                    stat[
                        "speed_sum"
                    ] += speed


                    stat[
                        "speed_samples"
                    ] += 1


                # ---------------------------------------------
                # Posesión
                # ---------------------------------------------

                has_ball = track.get(
                    "has_ball",
                    False
                )


                if has_ball:

                    current_has_ball.add(
                        player_id
                    )


                    stat[
                        "possession_frames"
                    ] += 1


                    # Nuevo episodio de contacto/posesión
                    if not self.previous_has_ball[
                        player_id
                    ]:

                        stat[
                            "touches"
                        ] += 1


            # ---------------------------------------------
            # Actualizar estado de posesión para siguiente frame
            # ---------------------------------------------

            all_known_ids = list(
                self.previous_has_ball.keys()
            )


            for player_id in all_known_ids:

                self.previous_has_ball[
                    player_id
                ] = (
                    player_id
                    in current_has_ball
                )


            for player_id in current_has_ball:

                self.previous_has_ball[
                    player_id
                ] = True


    # =========================================================
    # RESULTADOS
    # =========================================================

    def get_summary(self):

        summary = []


        for player_id, stat in (
            self.stats.items()
        ):

            # ---------------------------------------------
            # Equipo predominante
            # ---------------------------------------------

            votes = stat[
                "team_votes"
            ]


            if (
                votes[1] == 0
                and votes[2] == 0
            ):

                team = 0

            elif votes[1] >= votes[2]:

                team = 1

            else:

                team = 2


            # ---------------------------------------------
            # Portero
            # ---------------------------------------------

            is_goalkeeper = (

                stat[
                    "goalkeeper_frames"
                ]
                >
                stat[
                    "frames_seen"
                ] * 0.5

            )


            # ---------------------------------------------
            # Velocidad media
            # ---------------------------------------------

            if (
                stat[
                    "speed_samples"
                ] > 0
            ):

                avg_speed = (

                    stat[
                        "speed_sum"
                    ]
                    /
                    stat[
                        "speed_samples"
                    ]

                )

            else:

                avg_speed = 0.0


            # ---------------------------------------------
            # Tiempo visible
            # ---------------------------------------------

            seconds_seen = (

                stat[
                    "frames_seen"
                ]
                /
                self.fps

            )


            # ---------------------------------------------
            # Tiempo posesión
            # ---------------------------------------------

            possession_seconds = (

                stat[
                    "possession_frames"
                ]
                /
                self.fps

            )


            summary.append({

                "player_id":
                    player_id,

                "team":
                    team,

                "is_goalkeeper":
                    is_goalkeeper,

                "seconds_seen":
                    round(
                        seconds_seen,
                        2
                    ),

                "distance_m":
                    round(
                        stat[
                            "distance_m"
                        ],
                        2
                    ),

                "max_speed_kmh":
                    round(
                        stat[
                            "max_speed_kmh"
                        ],
                        2
                    ),

                "avg_speed_kmh":
                    round(
                        avg_speed,
                        2
                    ),

                "touches":
                    stat[
                        "touches"
                    ],

                "possession_seconds":
                    round(
                        possession_seconds,
                        2
                    ),

                "first_frame":
                    stat[
                        "first_frame"
                    ],

                "last_frame":
                    stat[
                        "last_frame"
                    ]
            })


        # Ordenamos primero por equipo y después por ID
        summary.sort(
            key=lambda item: (
                item["team"],
                item["player_id"]
            )
        )


        return summary


    # =========================================================
    # EXPORTAR CSV
    # =========================================================

    def export_csv(
        self,
        output_path
    ):

        summary = (
            self.get_summary()
        )


        os.makedirs(
            os.path.dirname(
                output_path
            ),
            exist_ok=True
        )


        fieldnames = [

            "player_id",
            "team",
            "is_goalkeeper",

            "seconds_seen",

            "distance_m",

            "max_speed_kmh",
            "avg_speed_kmh",

            "touches",
            "possession_seconds",

            "first_frame",
            "last_frame"
        ]


        with open(
            output_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )


            writer.writeheader()

            writer.writerows(
                summary
            )


        return summary