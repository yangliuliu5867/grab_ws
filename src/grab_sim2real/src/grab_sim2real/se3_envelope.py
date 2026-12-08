"""Flatness attitude and conservative oriented-box separation margins.

Positive separation certifies disjoint convex envelopes. Face normals from
both boxes are used; omitting edge cross axes can reject safe poses but never
accept intersecting boxes. This is a discrete-time certificate only.
"""
from itertools import product
import numpy as np

SIGNS = np.array(list(product((-1., 1.), repeat=3)))
BARE_ENVELOPE = np.array([[.39, .39, .40], [.39, .39, .24]])


def flat_rotation(acceleration, yaw, gravity=9.8015):
    z = np.asarray(acceleration, dtype=float) + [0., 0., gravity]
    norm = np.linalg.norm(z)
    if norm < 1e-8:
        raise ValueError('Flatness attitude is undefined at zero thrust')
    z /= norm
    x = np.array([np.cos(yaw), np.sin(yaw), 0.])
    y = np.cross(z, x)
    if np.linalg.norm(y) < 1e-8:
        raise ValueError('Flatness heading is parallel to thrust')
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, z), y, z))


def separation(position, rotation, boxes, envelope=BARE_ENVELOPE):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 2, 3)
    if not len(boxes):
        return np.inf
    below, above = np.asarray(envelope)
    vertices = position + ((above-below)/2. + SIGNS*(above+below)/2.) @ rotation.T
    axes = np.vstack((np.eye(3), rotation.T))
    # Additional edge-cross-edge axes complete the OBB/AABB separating-axis test.
    cross = np.cross(np.eye(3)[:, None], rotation.T[None]).reshape(-1, 3)
    cross = cross[np.linalg.norm(cross, axis=1) > 1e-8]
    axes = np.vstack((axes, cross/np.linalg.norm(cross, axis=1)[:, None]))
    p = vertices @ axes.T
    obstacle_vertices = boxes[:, :1] + (SIGNS[None]+1.)/2.*(boxes[:, 1:]-boxes[:, :1])
    q = obstacle_vertices @ axes.T
    gaps = np.maximum(p.min(axis=0)-q.max(axis=1), q.min(axis=1)-p.max(axis=0))
    return float(gaps.max(axis=1).min())


def curve_separation(plan, boxes, envelope=BARE_ENVELOPE, samples=401):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 2, 3)
    if not len(boxes):
        return np.inf
    return min(separation(p, flat_rotation(a, yaw), boxes, envelope)
               for p, _, a, yaw, _ in (plan.sample(t) for t in np.linspace(0., plan.end_time, samples)))
