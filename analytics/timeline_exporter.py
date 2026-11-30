import json
import os
from collections import defaultdict

class TimelineExporter:
    def __init__(self, fps, sample_interval=0.25):
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.sample_interval = max(float(sample_interval), 0.10)
        self.sample_every_frames = max(1, round(self.fps * self.sample_interval))

    @staticmethod
    def _team_from_votes(votes):
        if votes[1] == 0 and votes[2] == 0:
            return 0
        return 1 if votes[1] >= votes[2] else 2

    def build(self, tracks, team_ball_control):
        players_frames = tracks.get('players', [])
        total_frames = len(players_frames)
        state = defaultdict(lambda: {
            'team_votes': {1: 0, 2: 0},
            'goalkeeper_frames': 0,
            'frames_seen': 0,
            'possession_frames': 0,
            'touches': 0,
            'max_speed_kmh': 0.0,
            'distance_m': 0.0,
            'last_has_ball': False,
        })
        known_team_1 = 0
        known_team_2 = 0
        timeline = []

        for frame_num in range(total_frames):
            frame_players = players_frames[frame_num]
            current_ids = set(frame_players.keys())

            if frame_num < len(team_ball_control):
                control = int(team_ball_control[frame_num])
                if control == 1:
                    known_team_1 += 1
                elif control == 2:
                    known_team_2 += 1

            for player_id, track in frame_players.items():
                s = state[int(player_id)]
                s['frames_seen'] += 1
                team = int(track.get('team', 0) or 0)
                if team in (1, 2):
                    s['team_votes'][team] += 1
                if track.get('is_goalkeeper', False):
                    s['goalkeeper_frames'] += 1
                speed = track.get('speed')
                if speed is not None:
                    s['max_speed_kmh'] = max(s['max_speed_kmh'], float(speed))
                distance = track.get('distance')
                if distance is not None:
                    s['distance_m'] = max(s['distance_m'], float(distance))
                has_ball = bool(track.get('has_ball', False))
                if has_ball:
                    s['possession_frames'] += 1
                    if not s['last_has_ball']:
                        s['touches'] += 1
                s['last_has_ball'] = has_ball

            for player_id, s in state.items():
                if player_id not in current_ids:
                    s['last_has_ball'] = False

            if not (frame_num % self.sample_every_frames == 0 or frame_num == total_frames - 1):
                continue

            denom = known_team_1 + known_team_2
            if denom:
                possession_1 = known_team_1 / denom * 100.0
                possession_2 = known_team_2 / denom * 100.0
            else:
                possession_1 = possession_2 = 0.0

            sample_players = {}
            for player_id, track in frame_players.items():
                s = state[int(player_id)]
                team = self._team_from_votes(s['team_votes'])
                is_goalkeeper = s['goalkeeper_frames'] > (s['frames_seen'] * 0.5) if s['frames_seen'] else False
                current_speed = track.get('speed') or 0.0
                sample_players[str(player_id)] = {
                    'player_id': int(player_id),
                    'team': team,
                    'is_goalkeeper': bool(is_goalkeeper),
                    'visible': True,
                    'speed_kmh': round(float(current_speed), 2),
                    'max_speed_kmh': round(float(s['max_speed_kmh']), 2),
                    'distance_m': round(float(s['distance_m']), 2),
                    'touches': int(s['touches']),
                    'possession_seconds': round(float(s['possession_frames']) / self.fps, 2),
                    'has_ball': bool(track.get('has_ball', False)),
                }

            timeline.append({
                'frame': frame_num,
                'time': round(frame_num / self.fps, 3),
                'team_1_possession': round(possession_1, 2),
                'team_2_possession': round(possession_2, 2),
                'unknown_frames': frame_num + 1 - denom,
                'players': sample_players,
            })

        return {
            'fps': self.fps,
            'duration': round(total_frames / self.fps, 3) if self.fps else 0,
            'sample_interval': self.sample_interval,
            'total_frames': total_frames,
            'timeline': timeline,
        }

    def export(self, tracks, team_ball_control, output_path):
        data = self.build(tracks, team_ball_control)
        folder = os.path.dirname(output_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return data
