"""Bridge between DUMPRO cameras and ToFu geometry.

Uses ToFu's own ray tracing (tofu.geom.CamLOS1D through a tofu Config) to find,
for each camera pixel, which plasma-facing component its line of sight hits
and how far away. This is what turns 2D dust tracks into 3D: every detection
is a line of sight, and wall hits give 3D anchor points.
"""
from __future__ import annotations

import numpy as np

from ._camera import CamParams, rays


def load_config(name):
    """tofu.load_config wrapper (imported lazily to keep tofu.dumpro.v2 light)."""
    import tofu as tf
    return tf.load_config(name)


def vessel_polygon(config, which=0):
    """(R, Z) polygon of the `which`-th vessel ('Ves') structure of a ToFu Config."""
    ves = [s for s in config.lStruct if s.Id.Cls == "Ves"]
    if not ves:
        raise ValueError("config has no vessel structure")
    P = ves[which].Poly
    return np.asarray(P[0]), np.asarray(P[1])


def struct_names(config):
    return [f"{s.Id.Cls}_{s.Id.Name}" for s in config.lStruct]


def start_inside(C, D, r_port):
    """Move ray starts to where they first cross R = r_port.

    A camera behind a port sits outside the first wall; its rays enter the
    vessel through the port opening. Starting the rays at R = r_port (just
    inside the wall) stands in for the port.
    """
    C = np.asarray(C, float)
    R_c = np.hypot(C[0], C[1])
    if r_port is None or R_c <= r_port:
        return np.repeat(C[None, :], len(D), 0)
    a = D[:, 0] ** 2 + D[:, 1] ** 2
    b = 2 * (C[0] * D[:, 0] + C[1] * D[:, 1])
    c = R_c ** 2 - r_port ** 2
    disc = np.maximum(b ** 2 - 4 * a * c, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (-b - np.sqrt(disc)) / (2 * a)
    t0 = np.where(np.isfinite(t0) & (t0 > 0), t0, 0.0)
    return C[None, :] + t0[:, None] * D


def trace(config, C, D, r_port=None, exp="Exp"):
    """Trace rays from C along unit directions D (N,3) with ToFu.

    Returns
    -------
    dist : (N,) distance from C to the first hit [m] (NaN if none)
    struct : (N,) index of the structure hit (in config.lStruct)
    occur : (N,) toroidal occurrence of that structure
    points : (N, 3) hit points [m]
    """
    import tofu as tf
    D = np.asarray(D, float)
    S = start_inside(C, D, r_port)
    cam = tf.geom.CamLOS1D(dgeom=(S.T, D.T), config=config, Name="dumpro",
                           Diag="Vis", Exp=exp, strict=False)
    g = cam.dgeom
    k = np.asarray(g["kOut"], float)
    dist = k + np.linalg.norm(S - np.asarray(C)[None, :], axis=1)
    pts = np.asarray(C)[None, :] + dist[:, None] * D
    return dist, np.asarray(g["indout"][0]), np.asarray(g["indout"][1]), pts


def render(config, p: CamParams, shape, step=4, r_port=None, per_occurrence=()):
    """Label and distance images of what the camera sees (every `step` px).

    per_occurrence : structure-name substrings for which each toroidal
        occurrence gets its own label (e.g. ('Bumper', 'IC', 'LH')).
    """
    H, W = shape
    vv, uu = np.mgrid[0:H:step, 0:W:step]
    C, D = rays(p, np.c_[uu.ravel(), vv.ravel()])
    dist, si, oi, _ = trace(config, C, D, r_port=r_port)
    names = struct_names(config)
    per = np.array([any(k in n for k in per_occurrence) for n in names])
    lab = np.where(per[np.clip(si, 0, len(names) - 1)] & (si >= 0), si * 1000 + oi, si * 1000)
    return lab.reshape(uu.shape), dist.reshape(uu.shape)


def boundaries(lab, dist, rel_jump=0.08):
    """Boolean image of component boundaries and depth discontinuities."""
    b = np.zeros(lab.shape, bool)
    d = np.nan_to_num(dist, nan=1e3)
    for dy, dx in ((0, 1), (1, 0)):
        l2 = np.roll(np.roll(lab, -dy, 0), -dx, 1)
        d2 = np.roll(np.roll(d, -dy, 0), -dx, 1)
        b |= (lab != l2) | (np.abs(d - d2) > rel_jump * np.minimum(d, d2))
    b[-1, :] = b[:, -1] = False
    return b
