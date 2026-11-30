#team_assigner/team_assigner.py
# team_assigner/team_assigner.py

from sklearn.cluster import KMeans
from collections import defaultdict
import numpy as np
import math


class TeamAssigner:

    def __init__(self):

        self.team_colors = {}

        self.kmeans = None

        # Votos temporales para jugadores de campo
        self.player_team_votes = defaultdict(
            lambda: {
                1: 0,
                2: 0
            }
        )

        # Los porteros sí pueden guardarse una vez
        # la asignación espacial sea suficientemente clara
        self.goalkeeper_team_dict = {}


    # =========================================================
    # COLOR
    # =========================================================

    def get_clustering_model(self, image):

        if image is None or image.size == 0:
            return None

        if (
            len(image.shape) != 3
            or image.shape[2] != 3
        ):
            return None

        image_2d = image.reshape(-1, 3)

        if len(image_2d) < 2:
            return None

        kmeans = KMeans(
            n_clusters=2,
            init="k-means++",
            n_init=10,
            random_state=42
        )

        kmeans.fit(image_2d)

        return kmeans


    def get_player_color(self, frame, bbox):

        frame_height, frame_width = (
            frame.shape[:2]
        )

        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))

        x2 = min(
            frame_width,
            int(bbox[2])
        )

        y2 = min(
            frame_height,
            int(bbox[3])
        )

        if x2 <= x1 or y2 <= y1:
            return None

        image = frame[
            y1:y2,
            x1:x2
        ]

        if (
            image is None
            or image.size == 0
        ):
            return None

        height = image.shape[0]

        if height < 2:
            return None


        # Nos interesa principalmente el torso
        top_half_image = image[
            0:max(1, height // 2),
            :
        ]

        if top_half_image.size == 0:
            return None


        kmeans = self.get_clustering_model(
            top_half_image
        )

        if kmeans is None:
            return None


        labels = kmeans.labels_

        try:

            clustered_image = labels.reshape(
                top_half_image.shape[0],
                top_half_image.shape[1]
            )

        except ValueError:

            return None


        corner_clusters = [
            clustered_image[0, 0],
            clustered_image[0, -1],
            clustered_image[-1, 0],
            clustered_image[-1, -1]
        ]


        non_player_cluster = max(
            set(corner_clusters),
            key=corner_clusters.count
        )

        player_cluster = (
            1 - non_player_cluster
        )

        return (
            kmeans.cluster_centers_[
                player_cluster
            ]
        )


    # =========================================================
    # APRENDER COLORES DE LOS DOS EQUIPOS
    # =========================================================

    def assign_team_color(
        self,
        frame,
        player_detections
    ):

        player_colors = []


        for _, player in (
            player_detections.items()
        ):

            # MUY IMPORTANTE:
            # los porteros no entran en los clusters
            if player.get(
                "is_goalkeeper",
                False
            ):
                continue


            bbox = player.get("bbox")

            if bbox is None:
                continue


            color = self.get_player_color(
                frame,
                bbox
            )

            if color is not None:
                player_colors.append(color)


        if len(player_colors) < 2:

            raise ValueError(
                "No hay suficientes jugadores "
                "de campo válidos para identificar "
                "los dos equipos."
            )


        player_colors = np.array(
            player_colors
        )


        self.kmeans = KMeans(
            n_clusters=2,
            init="k-means++",
            n_init=10,
            random_state=42
        )

        self.kmeans.fit(
            player_colors
        )


        self.team_colors[1] = (
            self.kmeans.cluster_centers_[0]
        )

        self.team_colors[2] = (
            self.kmeans.cluster_centers_[1]
        )


    # =========================================================
    # JUGADORES DE CAMPO
    # =========================================================

    def get_player_team(
        self,
        frame,
        player_bbox,
        player_id
    ):

        player_color = (
            self.get_player_color(
                frame,
                player_bbox
            )
        )

        if player_color is None:
            return None

        if self.kmeans is None:
            return None


        team_id = (
            self.kmeans.predict(
                player_color.reshape(1, -1)
            )[0]
            + 1
        )


        # Añadimos voto
        self.player_team_votes[
            player_id
        ][team_id] += 1


        votes = (
            self.player_team_votes[
                player_id
            ]
        )


        # Gana el equipo que tenga
        # más evidencia histórica
        if votes[1] >= votes[2]:
            return 1

        return 2


    # =========================================================
    # PORTEROS
    # =========================================================

    @staticmethod
    def _foot_position(bbox):

        x1, y1, x2, y2 = bbox

        return (
            (x1 + x2) / 2,
            y2
        )


    @staticmethod
    def _distance(p1, p2):

        return math.hypot(
            p1[0] - p2[0],
            p1[1] - p2[1]
        )


    def get_goalkeeper_team(
        self,
        goalkeeper_id,
        goalkeeper_bbox,
        players_in_frame,
        k_neighbours=5
    ):

        # Si ya tenemos una asignación
        # suficientemente estable, reutilizarla
        if (
            goalkeeper_id
            in self.goalkeeper_team_dict
        ):

            return (
                self.goalkeeper_team_dict[
                    goalkeeper_id
                ]
            )


        goalkeeper_position = (
            self._foot_position(
                goalkeeper_bbox
            )
        )


        candidates = []


        for player_id, player in (
            players_in_frame.items()
        ):

            if player_id == goalkeeper_id:
                continue

            if player.get(
                "is_goalkeeper",
                False
            ):
                continue


            team = player.get(
                "team",
                0
            )

            if team not in (1, 2):
                continue


            bbox = player.get("bbox")

            if bbox is None:
                continue


            player_position = (
                self._foot_position(
                    bbox
                )
            )


            distance = self._distance(
                goalkeeper_position,
                player_position
            )


            candidates.append(
                (
                    distance,
                    team
                )
            )


        if not candidates:

            return None


        # Jugadores de campo más cercanos
        candidates.sort(
            key=lambda x: x[0]
        )

        neighbours = candidates[
            :k_neighbours
        ]


        scores = {
            1: 0.0,
            2: 0.0
        }


        for distance, team in neighbours:

            # Cuanto más cerca,
            # mayor peso tiene el voto
            weight = 1.0 / max(
                distance,
                1.0
            )

            scores[team] += weight


        if (
            scores[1] == 0
            and scores[2] == 0
        ):
            return None


        team = (
            1
            if scores[1] >= scores[2]
            else 2
        )


        # Guardamos asociación del track del portero
        self.goalkeeper_team_dict[
            goalkeeper_id
        ] = team


        return team