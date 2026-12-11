"""Single-camera 3D reconstruction of dust tracks.

Model: constant velocity in 3D over the (short) track,
    X(t) = C + lam * (Y0 + W t)
where C is the camera centre. For any lam > 0 the projected image track is the
same (central projection), so the image fixes Y0 and W up to the scale lam
(5 parameters), and lam must come from an anchor:
    * 'wall_end' / 'wall_start': that end of the track lies on the first wall
      (dust hitting, or released from, a surface)
    * 'point': the track passes through a known 3D point (e.g. an injector)
    * 'inside': no anchor; returns the range of lam keeping the whole track
      inside the vessel (bounds on distance and speed)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ._camera import CamParams, _basis, project, rays, intersect_wall, _inside


def fit_shape(p: CamParams, uv, t):
    """Fit unit-scale line Y0 + W t (|Y0| = 1) to an image track. Returns Y0, W, rms."""
    uv, t = np.asarray(uv, float), np.asarray(t, float)
    t = t - t[0]
    C, D = rays(p, uv)
    # initial guess: rays of first and last points at unit and unit distance
    y0 = D[0]
    w = (D[-1] - D[0]) / max(t[-1], 1e-9)

    def res(x):
        Y0 = x[:3] / np.linalg.norm(x[:3])
        W = x[3:]
        X = C + (Y0[None, :] + W[None, :] * t[:, None])
        return (project(p, X) - uv).ravel()

    r = least_squares(res, np.r_[y0, w])
    Y0 = r.x[:3] / np.linalg.norm(r.x[:3])
    return Y0, r.x[3:], float(np.sqrt(np.mean(r.fun ** 2)))


def scale_from_anchor(p, Y0, W, t, R_poly, Z_poly, anchor="wall_end", point=None):
    C, _ = _basis(p)
    t = np.asarray(t, float) - t[0]
    if anchor in ("wall_end", "wall_start"):
        tt = t[-1] if anchor == "wall_end" else 0.0
        d = Y0 + W * tt
        dist = np.linalg.norm(d)
        th, _ = intersect_wall(C, (d / dist)[None, :], R_poly, Z_poly)
        return float(th[0] / dist)
    if anchor == "point":
        # closest approach of the scaled line to the point, along the start ray
        def res(l):
            X = C + l * (Y0[None, :] + W[None, :] * t[:, None])
            return [np.min(np.linalg.norm(X - point, axis=1))]
        return float(least_squares(res, [2.0], bounds=(0.05, 50)).x[0])
    raise ValueError(anchor)


def scale_range_inside(p, Y0, W, t, R_poly, Z_poly, lam_max=10.0, n=400):
    """Range of lam for which every track point is inside the vessel."""
    C, _ = _basis(p)
    t = np.asarray(t, float) - t[0]
    lams = np.linspace(0.02, lam_max, n)
    ok = []
    for l in lams:
        X = C + l * (Y0[None, :] + W[None, :] * t[:, None])
        R, Z = np.hypot(X[:, 0], X[:, 1]), X[:, 2]
        ok.append(all(_inside(r, z, R_poly, Z_poly) for r, z in zip(R, Z)))
    ok = np.array(ok)
    if not ok.any():
        return np.nan, np.nan
    return float(lams[ok].min()), float(lams[ok].max())
