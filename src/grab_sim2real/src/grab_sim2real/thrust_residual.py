"""Collective acceleration limits and bounded NMPC thrust correction."""
import numpy as np

THRUST_LIMIT = 3.0  # m/s^2 collective acceleration residual
INCREMENT_LIMIT = .12  # m/s^2 per 20 ms control cycle


def corrected_thrust(nmpc, baseline_throttle, normalized_action):
    """Apply a bounded collective acceleration correction.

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
