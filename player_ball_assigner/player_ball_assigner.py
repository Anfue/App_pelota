# player_ball_assigner/player_ball_assigner.py
import sys
sys.path.append('../')
from utils import get_center_of_bbox, measure_distance


class PlayerBallAssigner:
    """
    Asigna el balón a un jugador con estabilidad temporal.
    - Mantiene el último jugador con balón (prev_assigned_player)
    - Exige continuidad (min_frames_to_confirm) para cambiar
    - Usa histeresis: es más fácil mantener que cambiar
    """

    def __init__(
        self,
        max_player_ball_distance=70,
        hysteresis_multiplier=0.85,     # más bajo = más fácil mantener al mismo jugador
        min_frames_to_confirm=3,        # frames seguidos para confirmar cambio
        cooldown_frames=5               # tras un cambio confirmado, evita cambios inmediatos
    ):
        self.max_player_ball_distance = max_player_ball_distance
        self.hysteresis_multiplier = hysteresis_multiplier
        self.min_frames_to_confirm = min_frames_to_confirm
        self.cooldown_frames = cooldown_frames

        self.prev_assigned_player = -1
        self._candidate_player = -1
        self._candidate_count = 0
        self._cooldown = 0

    def reset(self):
        """Útil si procesas varios vídeos con el mismo objeto."""
        self.prev_assigned_player = -1
        self._candidate_player = -1
        self._candidate_count = 0
        self._cooldown = 0

    def _player_ball_distance(self, player_bbox, ball_position):
        # Distancia al pie izq y der (es lo que ya haces)
        left_foot = (player_bbox[0], player_bbox[3])
        right_foot = (player_bbox[2], player_bbox[3])
        return min(
            measure_distance(left_foot, ball_position),
            measure_distance(right_foot, ball_position),
        )

    def assign_ball_to_player(self, players, ball_bbox):
        """
        Devuelve:
          - player_id asignado
          - o -1 si nadie está en rango razonable
        """
        if ball_bbox is None or len(ball_bbox) != 4 or len(players) == 0:
            # Si no hay balón o no hay jugadores, bajamos contadores
            self._candidate_player = -1
            self._candidate_count = 0
            self.prev_assigned_player = -1 if self._cooldown == 0 else self.prev_assigned_player
            if self._cooldown > 0:
                self._cooldown -= 1
            return -1

        ball_position = get_center_of_bbox(ball_bbox)

        # 1) Encuentra el jugador más cercano dentro del umbral
        best_player = -1
        best_dist = 1e18

        for player_id, player in players.items():
            bbox = player.get('bbox', None)
            if bbox is None or len(bbox) != 4:
                continue

            dist = self._player_ball_distance(bbox, ball_position)
            if dist < self.max_player_ball_distance and dist < best_dist:
                best_dist = dist
                best_player = player_id

        # Si nadie está cerca, devolvemos -1 (balón en el aire / no controlado)
        if best_player == -1:
            self._candidate_player = -1
            self._candidate_count = 0
            if self._cooldown > 0:
                self._cooldown -= 1
            else:
                self.prev_assigned_player = -1
            return -1

        # 2) Histeresis: si el balón ya estaba asignado, favorecemos mantener
        if self.prev_assigned_player != -1 and self.prev_assigned_player in players:
            prev_bbox = players[self.prev_assigned_player].get('bbox', None)
            if prev_bbox is not None:
                prev_dist = self._player_ball_distance(prev_bbox, ball_position)

                # Umbral más permisivo para mantener al mismo jugador
                keep_threshold = self.max_player_ball_distance / max(self.hysteresis_multiplier, 1e-6)

                if prev_dist < keep_threshold:
                    # Si el candidato nuevo no mejora "claramente", mantenemos el anterior
                    # (evita parpadeos cuando están pegados)
                    if best_player != self.prev_assigned_player and best_dist > prev_dist * 0.95:
                        best_player = self.prev_assigned_player

        # 3) Cooldown: si acabamos de cambiar, no permitimos cambios inmediatos
        if self._cooldown > 0:
            self._cooldown -= 1
            return self.prev_assigned_player if self.prev_assigned_player != -1 else best_player

        # 4) Confirmación por continuidad
        if best_player == self.prev_assigned_player:
            # Se mantiene: reseteamos candidato
            self._candidate_player = -1
            self._candidate_count = 0
            return best_player

        # Si cambia, lo tratamos como "candidato" y exigimos N frames seguidos
        if best_player != self._candidate_player:
            self._candidate_player = best_player
            self._candidate_count = 1
        else:
            self._candidate_count += 1

        if self._candidate_count >= self.min_frames_to_confirm:
            # cambio confirmado
            self.prev_assigned_player = self._candidate_player
            self._candidate_player = -1
            self._candidate_count = 0
            self._cooldown = self.cooldown_frames
            return self.prev_assigned_player

        # mientras no se confirme, mantenemos el anterior (si existe)
        return self.prev_assigned_player if self.prev_assigned_player != -1 else best_player