"""Calibrated rod-bottom coordinates relative to the body control origin."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


class WinchKinematics:
    def __init__(self, calibration):
        self.delta_max = float(calibration['delta_max_m'])
        self.v_max = float(calibration['v_max_m_s'])
        self.coefficients = np.asarray(calibration['coefficients'], dtype=float).copy()
        self.first = np.polynomial.polynomial.polyder(self.coefficients, axis=0) / self.delta_max
        self.second = np.polynomial.polynomial.polyder(self.first, axis=0) / self.delta_max

    def with_overrides(self, *, delta_max_m: float | None = None,
                       v_max_m_s: float | None = None,
                       origin_offset_body_m=(0.0, 0.0, 0.0)) -> WinchKinematics:
        """Return a new WinchKinematics adjusted for real stroke/speed and FCU->winch-origin offset.

        `joint_opt_winch_calibration.json` expresses jaw tip coordinates in the
        `lidar_imu` frame (`p_tip^L(delta)`). When PX4 / mocap tracks a body control
        origin `B` with translation `t_BL = origin_offset_body_m` (vector from `B` to
        the calibration origin `L` in body frame), `p_tip^B(delta) = t_BL + p_tip^L(delta)`.
        """
        coeffs = self.coefficients.copy()
        offset = np.asarray(origin_offset_body_m, dtype=float).reshape(3)
        if not np.all(np.isfinite(offset)):
            raise ValueError('origin_offset_body_m must be finite')
        coeffs[0] = coeffs[0] + offset[None, :]
        return WinchKinematics({
            'delta_max_m': float(self.delta_max if delta_max_m is None else delta_max_m),
            'v_max_m_s': float(self.v_max if v_max_m_s is None else v_max_m_s),
            'coefficients': coeffs.tolist(),
        })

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
