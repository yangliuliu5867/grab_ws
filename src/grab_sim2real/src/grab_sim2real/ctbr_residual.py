"""Four-channel, no-DOB residual policy."""
import json
from pathlib import Path

import numpy as np

from .thrust_residual import THRUST_LIMIT, corrected_thrust

VERSION = 'nmpc_ctbr_residual_v1'
RATE_LIMIT = .35
OBS_SIZE = 26
OBS_SIZE_V2 = 48


def load_policy(checkpoint, dt):
    import torch

    checkpoint = Path(checkpoint)
    metadata = json.loads(checkpoint.with_suffix('.json').read_text())
    if (metadata.get('version') not in ('nmpc_ctbr_fixed_full_episode_v1', 'nmpc_ctbr_fixed_full_episode_v2')
            or metadata.get('observer_mode') != 'none'
            or not np.isclose(metadata.get('control_dt_s', 0.), dt)):
        raise ValueError('Checkpoint must match the four-channel no-DOB CTBR policy and control period')
    actor = torch.jit.load(str(checkpoint), map_location='cpu').eval()

    size = OBS_SIZE_V2 if metadata['version'].endswith('_v2') else OBS_SIZE
    if metadata.get('observation_size', size) != size:
        raise ValueError('Checkpoint observation schema is inconsistent')
    encoder = AdaptiveHistory(dt) if size == OBS_SIZE_V2 else None

    @torch.inference_mode()
    def predict(features):
        features = np.asarray(features, dtype=np.float32)
        if encoder is not None and features.shape == (OBS_SIZE,):
            features = encoder(features)
        if features.shape != (size,) or not np.isfinite(features).all():
            raise ValueError('Invalid CTBR observation')
        return actor(torch.from_numpy(features[None]))[0].numpy()

    predict.reset = encoder.reset if encoder is not None else lambda: None
    predict.observation_size = size
    return predict


def observation(p, v, rotation, gyro, reference, baseline, residual, acceleration, loaded):
    rp, rv, ra, yaw, yaw_rate = reference
    desired_z = ra + [0., 0., 9.8015]
    desired_z /= max(np.linalg.norm(desired_z), 1e-6)
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.])
    values = np.r_[(rp-p)/.1, (rv-v)/.5, rotation.T @ desired_z - [0., 0., 1.],
                   (rotation.T @ heading)[1], gyro, (baseline[0]-9.8015)/5., baseline[1:],
                   residual / [THRUST_LIMIT, RATE_LIMIT, RATE_LIMIT, RATE_LIMIT],
                   acceleration/5., float(loaded), yaw_rate].astype(np.float32)
    return np.clip(values, -10., 10.)


def apply(controller, throttle, rates, action, previous):
    action = np.asarray(action, dtype=float)
    if action.shape != (4,) or not np.all(np.isfinite(action)):
        raise ValueError('Expected four finite CTBR residual actions')
    action = np.clip(action, -1., 1.)
    thrust = np.clip(previous[0] + .12*action[0], -THRUST_LIMIT, THRUST_LIMIT)
    throttle, applied = corrected_thrust(controller, throttle, thrust / THRUST_LIMIT)
    command = np.clip(rates + RATE_LIMIT*action[1:], *controller.p.w_limit)
    return throttle, command, np.r_[applied, command-rates]


class AdaptiveHistory:
    """Causal, per-episode v2 encoder; uses measured signals, never true mass.

    Integrals are in SI units and bounded; conditional integration prevents
    windup when the preceding residual is saturated in the same direction.
    Two delayed error/proprioception vectors span 40 ms at the deployed rate.
    """
    def __init__(self, dt=.02):
        if not np.isfinite(dt) or dt <= 0.:
            raise ValueError('Positive finite control period required')
        self.dt = dt
        self.reset()

    def reset(self):
        self.integral = np.zeros(6)
        self.history = np.zeros((2, 6))
        self.disturbance = np.zeros(3)
        self.load = 0.

    def __call__(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.shape != (OBS_SIZE,) or not np.isfinite(x).all():
            raise ValueError('Expected 26 finite base features')
        error = x[:6] * np.array([.1]*3 + [.5]*3)
        saturated = np.abs(x[17:21]) >= .98
        # Body-rate limits can obstruct position correction on any world axis.
        blocked = np.r_[np.full(3, saturated[1:].any()), np.full(3, saturated.any())]
        increment = self.dt * error
        allow = ~blocked | (increment*self.integral < 0.)
        self.integral = np.clip(self.integral + increment*allow, -.25, .25)
        alpha = 1.-np.exp(-self.dt/.25)
        self.disturbance += alpha*(x[21:24]-self.disturbance)
        self.load += alpha*(float(x[24])-self.load)
        result = np.r_[x, self.integral/.25, self.history.ravel(), self.disturbance, self.load]
        self.history[1] = self.history[0]
        self.history[0] = x[:6]
        return np.clip(result, -10., 10.).astype(np.float32)
