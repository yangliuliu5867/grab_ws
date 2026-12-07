"""Measured-state thrust disturbance observation and bounded NMPC correction."""
import numpy as np

THRUST_LIMIT = 3.0  # m/s^2 collective acceleration residual
INCREMENT_LIMIT = .12  # m/s^2 per 20 ms control cycle
THRUST_OBSERVATIONS = ('height_error', 'vertical_velocity_error', 'vertical_acceleration',
                       'ndob_vertical', 'baseline_collective', 'previous_residual',
                       'load_confirmed', 'reference_vertical_velocity', 'reference_vertical_acceleration',
                       'body_vertical_cosine')


def transient_weight(elapsed, start, end):
    if not np.isfinite(elapsed) or not 0. <= start < end:
        raise ValueError('Invalid thrust transient timing')
    return float(np.clip((end-elapsed)/(end-start), 0., 1.))


def incremental_thrust_action(action, observation):
    """Accumulate the PPO delta from the previous *applied* correction."""
    if observation[6] <= .5:
        return 0.
    return float(np.clip(observation[5] + np.clip(action, -1., 1.) * INCREMENT_LIMIT / THRUST_LIMIT,
                         -1., 1.))


def thrust_observation(position, velocity, rotation, reference_position, reference_velocity,
                       reference_acceleration, vertical_acceleration, ndob, baseline_collective,
                       previous_residual, load_confirmed):
    values = np.asarray([
        (reference_position[2] - position[2]) / .1,
        (reference_velocity[2] - velocity[2]) / .5,
        vertical_acceleration / 5., ndob[2] / 6., (baseline_collective - 9.8015) / 5.,
        previous_residual / THRUST_LIMIT, float(load_confirmed), reference_velocity[2] / .5,
        reference_acceleration[2] / 3., rotation[2, 2]], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError('Nonfinite thrust residual observation')
    return np.clip(values, -10., 10.)


def corrected_thrust(nmpc, baseline_throttle, normalized_action):
    """Apply a bounded collective correction, keeping the NDOB input consistent.

    Returns normalized unidirectional throttle and the applied acceleration
    correction. NMPC's own state/reference/optimizer and estimates are preserved.
    """
    normalized_action = float(normalized_action)
    if not np.isfinite(normalized_action):
        raise ValueError('Nonfinite thrust residual action')
    scale = float(nmpc.thr_est.thr_to_acc)
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('Invalid NMPC thrust mapping')
    baseline = float(nmpc.collective_acc)
    if not np.isfinite(baseline) or not 0. <= baseline_throttle <= 1.:
        raise ValueError('Invalid NMPC thrust command')
    correction = np.clip(normalized_action, -1., 1.) * THRUST_LIMIT
    # ThrEst's conversion is linear. Bound the final issued command, not just
    # its delta from a baseline throttle that might already be saturated.
    low, high = nmpc.p.acc_z_limit
    collective = float(np.clip(baseline + correction, low, min(high, scale)))
    throttle = collective / scale
    nmpc.collective_acc = collective
    nmpc.throttle_cmd = throttle
    return throttle, collective - float(np.clip(baseline, low, min(high, scale)))


class ThrustResidualPolicy:
    def __init__(self, checkpoint):
        import json
        from pathlib import Path
        import torch

        metadata = json.loads(Path(checkpoint).with_suffix('.json').read_text())
        if (metadata.get('version') != 'nmpc_thrust_step_residual_v1'
                or tuple(metadata.get('observations', ())) != THRUST_OBSERVATIONS
                or metadata.get('acceleration_limit') != THRUST_LIMIT
                or metadata.get('hover_thrust') != .47 or metadata.get('analytic_payload') is not False):
            raise ValueError('Thrust actor metadata does not match the NMPC thrust interface')
        self.observer_mode = metadata.get('observer_mode', 'ndob')
        if self.observer_mode not in ('none', 'ndob'):
            raise ValueError('Unknown thrust actor observer mode')
        self.incremental = metadata.get('output') == 'normalized collective acceleration increment'
        if self.incremental and (self.observer_mode != 'none' or metadata.get('increment_limit') != INCREMENT_LIMIT
                                 or metadata.get('transient_window_s') is not None):
            raise ValueError('Invalid incremental thrust actor contract')
        self.actor = torch.jit.load(str(checkpoint), map_location='cpu').eval()
        self.transient = metadata.get('transient_window_s')
        if self.transient is not None:
            if len(self.transient) != 2:
                raise ValueError('Invalid thrust transient metadata')
            transient_weight(0., *self.transient)
        self.reset_episode()

    def reset_episode(self):
        self.load_time = None
        self.last_time = None

    def action_at(self, observation, time_s):
        if not np.isfinite(time_s) or (self.last_time is not None and time_s < self.last_time):
            raise ValueError('Thrust policy requires monotonic control time; reset between episodes')
        self.last_time = time_s
        value = self(observation)
        if observation[6] <= .5:
            return 0.
        if self.load_time is None:
            self.load_time = time_s
        return value if self.transient is None else value * transient_weight(
            time_s-self.load_time, *self.transient)

    def __call__(self, observation):
        import torch
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (len(THRUST_OBSERVATIONS),) or not np.all(np.isfinite(observation)):
            raise ValueError('Invalid thrust residual observation')
        with torch.no_grad():
            result = self.actor(torch.from_numpy(observation).unsqueeze(0)).numpy().ravel()
        if result.shape != (1,) or not np.all(np.isfinite(result)):
            raise ValueError('Invalid thrust residual output')
        if getattr(self, 'incremental', False):
            return incremental_thrust_action(result[0], observation)
        return float(np.clip(result[0], -1., 1.))
