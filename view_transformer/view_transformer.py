from field_calibration import FieldCalibrator

class ViewTransformer:
    """Adaptador compatible con el pipeline actual."""
    def __init__(self, calibration_path="calibrations/field_calibration.json"):
        self.calibrator = FieldCalibrator(calibration_path)

    def transform_point(self, point):
        return self.calibrator.transform_point(point)

    def add_transformed_position_to_tracks(self, tracks):
        return self.calibrator.add_transformed_positions_to_tracks(tracks)
