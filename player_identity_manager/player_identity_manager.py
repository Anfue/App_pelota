# player_identity_manager_v3.py
# V3 - identidad persistente con posicion compensada por camara
from collections import defaultdict
import math
import numpy as np


class PlayerIdentityManager:
    """
    Convierte track_id temporales de ByteTrack en player_id persistentes.

    V3:
    - Prioriza position_adjusted (compensada por movimiento de camara).
    - Asociacion GLOBAL por frame para evitar que el orden de los tracks
      "robe" una identidad a otro jugador.
    - Equipo y portero se tratan como pistas suaves, no como verdades absolutas.
    - Conserva compatibilidad con el analizador actual.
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
        self.max_missing_frames = max(1, int(max_missing_seconds * self.fps))
        self.max_distance_pixels = float(max_distance_pixels)

        # En V3 limitamos estas penalizaciones: una clasificacion puntual
        # de equipo/portero no debe romper una identidad espacial coherente.
        self.team_mismatch_penalty = min(float(team_mismatch_penalty), 90.0)
        self.goalkeeper_mismatch_penalty = min(float(goalkeeper_mismatch_penalty), 45.0)

        self.next_player_id = 1
        self.players = {}
        self.track_to_player = {}
        self.merges = []
        self.identity_history = defaultdict(list)

    # ---------------------------------------------------------
    # POSICION
    # ---------------------------------------------------------
    @staticmethod
    def _get_position(track):
        # CLAVE V3: usar primero coordenadas compensadas por camara.
        for key in ("position_adjusted", "position"):
            position = track.get(key)
            if position is not None:
                try:
                    return (float(position[0]), float(position[1]))
                except (TypeError, ValueError, IndexError):
                    pass

        bbox = track.get("bbox")
        if bbox is None or len(bbox) != 4:
            return None

        x1, y1, x2, y2 = bbox
        return (float((x1 + x2) / 2.0), float(y2))

    @staticmethod
    def _distance(p1, p2):
        if p1 is None or p2 is None:
            return float("inf")
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    # ---------------------------------------------------------
    # IDENTIDAD
    # ---------------------------------------------------------
    def _create_identity(self, track_id, track, frame_num):
        player_id = self.next_player_id
        self.next_player_id += 1

        team = track.get("team", 0)
        goalkeeper = bool(track.get("is_goalkeeper", False))

        self.players[player_id] = {
            "player_id": player_id,
            "last_track_id": track_id,
            "last_position": self._get_position(track),
            "previous_position": None,
            "velocity": (0.0, 0.0),
            "last_frame": frame_num,
            "team": team if team in (1, 2) else 0,
            "team_votes": defaultdict(int),
            "is_goalkeeper": goalkeeper,
            "goalkeeper_votes": 1 if goalkeeper else 0,
            "non_goalkeeper_votes": 0 if goalkeeper else 1,
            "track_ids": {track_id},
            "frames_seen": 1,
        }

        if team in (1, 2):
            self.players[player_id]["team_votes"][team] += 1

        self.track_to_player[track_id] = player_id
        return player_id

    def _predict_position(self, identity, frame_num):
        last_position = identity.get("last_position")
        if last_position is None:
            return None

        missing_frames = max(0, frame_num - identity["last_frame"])
        vx, vy = identity.get("velocity", (0.0, 0.0))

        # Extrapolacion corta: despues pesa mas la ultima posicion fiable.
        prediction_frames = min(missing_frames, max(1, int(self.fps * 0.35)))

        return (
            last_position[0] + vx * prediction_frames,
            last_position[1] + vy * prediction_frames,
        )

    def _association_cost(self, identity, track, frame_num):
        frames_missing = frame_num - identity["last_frame"]

        if frames_missing < 0 or frames_missing > self.max_missing_frames:
            return float("inf")

        current_position = self._get_position(track)
        predicted_position = self._predict_position(identity, frame_num)
        distance = self._distance(current_position, predicted_position)

        # Ventana creciente, pero controlada. El anterior +2 px/frame
        # llegaba a hacerse demasiado grande.
        dynamic_max_distance = (
            self.max_distance_pixels
            + min(frames_missing, int(self.fps * 1.5)) * 1.25
        )

        if distance > dynamic_max_distance:
            return float("inf")

        cost = distance

        old_team = identity.get("team", 0)
        new_team = track.get("team", 0)
        if old_team in (1, 2) and new_team in (1, 2) and old_team != new_team:
            # Solo penalizacion suave. La ropa puede clasificarse mal un frame.
            cost += self.team_mismatch_penalty

        old_goalkeeper = bool(identity.get("is_goalkeeper", False))
        new_goalkeeper = bool(track.get("is_goalkeeper", False))
        if old_goalkeeper != new_goalkeeper:
            # Aun mas suave: YOLO puede alternar player/goalkeeper.
            cost += self.goalkeeper_mismatch_penalty

        return cost

    def _update_identity(self, player_id, track_id, track, frame_num):
        identity = self.players[player_id]

        new_position = self._get_position(track)
        old_position = identity.get("last_position")
        frame_difference = max(1, frame_num - identity["last_frame"])

        if new_position is not None and old_position is not None:
            measured_velocity = (
                (new_position[0] - old_position[0]) / frame_difference,
                (new_position[1] - old_position[1]) / frame_difference,
            )
            old_velocity = identity.get("velocity", (0.0, 0.0))

            # Si hubo un hueco grande, confiamos menos en esa velocidad medida.
            alpha = 0.30 if frame_difference <= max(2, int(self.fps * 0.25)) else 0.12
            identity["velocity"] = (
                (1.0 - alpha) * old_velocity[0] + alpha * measured_velocity[0],
                (1.0 - alpha) * old_velocity[1] + alpha * measured_velocity[1],
            )

        identity["previous_position"] = old_position
        identity["last_position"] = new_position
        identity["last_frame"] = frame_num
        identity["last_track_id"] = track_id
        identity["frames_seen"] += 1
        identity["track_ids"].add(track_id)

        # Equipo por votos, no por el ultimo frame.
        team = track.get("team", 0)
        if team in (1, 2):
            identity["team_votes"][team] += 1
            votes = identity["team_votes"]
            identity["team"] = 1 if votes[1] >= votes[2] else 2

        # Portero por historial, no por una unica deteccion.
        if bool(track.get("is_goalkeeper", False)):
            identity["goalkeeper_votes"] += 1
        else:
            identity["non_goalkeeper_votes"] += 1

        g = identity["goalkeeper_votes"]
        ng = identity["non_goalkeeper_votes"]
        # Una vez hay evidencia razonable de portero, no lo hacemos fluctuar.
        if g >= 2 and g >= max(2, int(0.20 * (g + ng))):
            identity["is_goalkeeper"] = True

        self.track_to_player[track_id] = player_id

    # ---------------------------------------------------------
    # PROCESADO
    # ---------------------------------------------------------
    def assign_identities(self, tracks, start_frame=0):
        player_frames = tracks.get("players", [])

        for local_frame_num, frame_players in enumerate(player_frames):
            frame_num = int(start_frame) + int(local_frame_num)
            identities_used_this_frame = set()

            # 1) Tracks ByteTrack ya conocidos: mantienen su PLAYER ID.
            new_track_ids = []
            for track_id, track in frame_players.items():
                if track_id in self.track_to_player:
                    player_id = self.track_to_player[track_id]
                    self._update_identity(
                        player_id, track_id, track, frame_num
                    )
                    identities_used_this_frame.add(player_id)
                    track["player_id"] = player_id
                    self.identity_history[player_id].append((frame_num, track_id))
                else:
                    new_track_ids.append(track_id)

            if not new_track_ids:
                continue

            # 2) Crear TODAS las parejas posibles antes de decidir.
            # Así el orden del diccionario no decide qué jugador se queda
            # con una identidad antigua.
            candidates = []

            for track_id in new_track_ids:
                track = frame_players[track_id]

                for player_id, identity in self.players.items():
                    if player_id in identities_used_this_frame:
                        continue

                    previous_track = identity.get("last_track_id")
                    if previous_track in frame_players:
                        continue

                    cost = self._association_cost(identity, track, frame_num)

                    if np.isfinite(cost):
                        candidates.append((cost, track_id, player_id))

            # Mejor pareja primero.
            candidates.sort(key=lambda x: x[0])

            assigned_tracks = set()

            for cost, track_id, player_id in candidates:
                if track_id in assigned_tracks:
                    continue
                if player_id in identities_used_this_frame:
                    continue

                track = frame_players[track_id]
                old_track = self.players[player_id]["last_track_id"]

                self._update_identity(
                    player_id, track_id, track, frame_num
                )

                track["player_id"] = player_id
                assigned_tracks.add(track_id)
                identities_used_this_frame.add(player_id)
                self.identity_history[player_id].append((frame_num, track_id))

                if old_track != track_id:
                    self.merges.append({
                        "frame": frame_num,
                        "old_track": old_track,
                        "new_track": track_id,
                        "player_id": player_id,
                        "cost": round(float(cost), 2),
                    })

            # 3) Solo lo que no ha podido reconectarse crea PLAYER nuevo.
            for track_id in new_track_ids:
                if track_id in assigned_tracks:
                    continue

                track = frame_players[track_id]
                player_id = self._create_identity(
                    track_id, track, frame_num
                )
                track["player_id"] = player_id
                identities_used_this_frame.add(player_id)
                self.identity_history[player_id].append((frame_num, track_id))

        self._print_report()
        return tracks

    # ---------------------------------------------------------
    # INFORME
    # ---------------------------------------------------------
    def _print_report(self):
        byte_tracks = set()
        for identity in self.players.values():
            byte_tracks.update(identity["track_ids"])

        print()
        print("========================================")
        print("IDENTIDAD DE JUGADORES - V3_CAMERA_COMPENSATED")
        print("========================================")
        print(f"Track IDs ByteTrack observados: {len(byte_tracks)}")
        print(f"Identidades persistentes creadas: {len(self.players)}")
        print(f"Reconexiones realizadas: {len(self.merges)}")
        print("========================================")

        if self.merges:
            print("Ejemplos de reconexiones:")
            for merge in self.merges[-15:]:
                print(
                    f"Track {merge['old_track']} -> {merge['new_track']} "
                    f"= PLAYER {merge['player_id']} "
                    f"(frame {merge['frame']}, coste {merge['cost']})"
                )

        print("========================================")
        print()
