"""Calibrated rod-bottom coordinates relative to the Point-LIO IMU origin."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np


class WinchKinematics:
    def __init__(self, calibration):
        self.delta_max = float(calibration['delta_max_m'])
        self.v_max = float(calibration['v_max_m_s'])
        self.coefficients = np.asarray(calibration['coefficients'], dtype=float)
        self.first = np.polynomial.polynomial.polyder(self.coefficients, axis=0) / self.delta_max
        self.second = np.polynomial.polynomial.polyder(self.first, axis=0) / self.delta_max

    def _evaluate(self, delta, coefficients):
        scaled = np.asarray(delta) / self.delta_max
        # Polynomial axes come first in polyval; callers index the rods last.
        return np.moveaxis(np.polynomial.polynomial.polyval(scaled, coefficients), (0, 1), (-2, -1))

    def tip_positions_body(self, delta):
        return self._evaluate(delta, self.coefficients)

    def tip_center_body(self, delta):
        return self.tip_positions_body(delta).mean(axis=-2)

    def dtip_ddelta(self, delta):
        return self._evaluate(delta, self.first)

    def d2tip_ddelta2(self, delta):
        return self._evaluate(delta, self.second)

    def gap_width(self, delta):
        tips = self.tip_positions_body(delta)
        return np.abs(tips[..., 1, 1] - tips[..., 0, 1])

    def dgap_ddelta(self, delta):
        tips = self.tip_positions_body(delta)
        slopes = self.dtip_ddelta(delta)
        return np.sign(tips[..., 1, 1] - tips[..., 0, 1]) * (slopes[..., 1, 1] - slopes[..., 0, 1])


@lru_cache(maxsize=1)
def default_kinematics():
    name = 'joint_opt_winch_calibration.json'
    pkg_root = Path(__file__).resolve().parents[2]
    candidates = (pkg_root / 'config' / name,
                  pkg_root / 'Results' / name)
    for source in candidates:
        if source.is_file():
            return WinchKinematics(json.loads(source.read_text()))
    import rospkg
    source = Path(rospkg.RosPack().get_path('grab_sim2real')) / 'config' / name
    return WinchKinematics(json.loads(source.read_text()))
