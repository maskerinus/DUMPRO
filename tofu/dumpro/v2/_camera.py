"""Pinhole camera with radial distortion, and ray tracing against an
axisymmetric first wall given as a poloidal (R, Z) polygon (e.g. ToFu's
KSTAR-V0 / COMPASS / MAST / TS vessel outlines).

Conventions
-----------
Machine frame: x = R cos(phi), y = R sin(phi), z = Z, in metres.
Camera pose:  position (R_cam, Z_cam) at phi = phi_cam, and a viewing
direction set by
    yaw   : angle of the optical axis in the horizontal plane, measured from
            the inward radial direction (-e_R) towards +e_phi  [deg]
            (0 = looking at the centre column, 90 = looking toroidally)
    pitch : elevation of the optical axis above the horizontal  [deg]
    roll  : rotation of the image about the optical axis  [deg]
Image:  u to the right, v down, principal point (cu, cv), focal length f [px],
radial distortion r_d = r_u * (1 + k1 * r_u^2) in normalised coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class CamParams:
    R: float = 2.4
    Z: float = 0.0
    phi: float = 0.0
    yaw: float = 60.0
    pitch: float = 0.0
    roll: float = 0.0
    f: float = 300.0
    cu: float = 320.0
    cv: float = 320.0
    k1: float = 0.0

    def as_vector(self, keys):
        return np.array([getattr(self, k) for k in keys], float)

    def with_vector(self, keys, vec):
        d = asdict(self)
        d.update({k: float(v) for k, v in zip(keys, vec)})
        return CamParams(**d)


def _basis(p: CamParams):
    """Camera centre C and rotation matrix rows (e_u, e_v, e_axis) in machine frame."""
    ph = np.radians(p.phi)
    eR = np.array([np.cos(ph), np.sin(ph), 0.0])
    ePhi = np.array([-np.sin(ph), np.cos(ph), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    C = p.R * eR + p.Z * ez
    yw, pt, rl = np.radians([p.yaw, p.pitch, p.roll])
    horiz = -np.cos(yw) * eR + np.sin(yw) * ePhi
    axis = np.cos(pt) * horiz + np.sin(pt) * ez
    # image 'right' and 'down' before roll
    right = np.cross(axis, ez)
    right /= np.linalg.norm(right)
    down = np.cross(axis, right)
    eu = np.cos(rl) * right + np.sin(rl) * down
    ev = -np.sin(rl) * right + np.cos(rl) * down
    return C, np.vstack([eu, ev, axis])


def project(p: CamParams, pts):
    """3D points (N,3) -> pixels (N,2); NaN for points behind the camera."""
    C, M = _basis(p)
    q = (np.asarray(pts, float) - C) @ M.T          # camera coords (u, v, depth)
    with np.errstate(invalid="ignore", divide="ignore"):
        x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    r2 = x * x + y * y
    d = 1 + p.k1 * r2
    uv = np.c_[p.cu + p.f * x * d, p.cv + p.f * y * d]
    uv[q[:, 2] <= 1e-6] = np.nan
    if p.k1 < 0:            # barrel model folds back beyond r^2 = -1/(3 k1)
        uv[r2 > -1.0 / (3.0 * p.k1)] = np.nan
    return uv


def rays(p: CamParams, uv):
    """Pixels (N,2) -> camera centre C and unit ray directions (N,3)."""
    C, M = _basis(p)
    uv = np.asarray(uv, float)
    xd, yd = (uv[:, 0] - p.cu) / p.f, (uv[:, 1] - p.cv) / p.f
    x, y = xd.copy(), yd.copy()
    for _ in range(20):                               # invert distortion
        d = 1 + p.k1 * (x * x + y * y)
        x, y = xd / d, yd / d
    v = np.c_[x, y, np.ones_like(x)] @ M
    return C, v / np.linalg.norm(v, axis=1, keepdims=True)


def _intersect_all(C, D, R_poly, Z_poly, t_min=1e-6):
    """All intersections of rays C + t D with the axisymmetric polygon surface.

    Each polygon segment sweeps a conical frustum (or a flat annulus, or a
    cylinder); intersections reduce to a quadratic in t.
    """
    D = np.atleast_2d(D)
    N = len(D)
    T, S = [], []
    Rp = np.r_[R_poly, R_poly[0]]
    Zp = np.r_[Z_poly, Z_poly[0]]
    cx, cy, cz = C
    dx, dy, dz = D[:, 0], D[:, 1], D[:, 2]
    for k in range(len(Rp) - 1):
        R1, R2, Z1, Z2 = Rp[k], Rp[k + 1], Zp[k], Zp[k + 1]
        if abs(Z2 - Z1) < 1e-9:                       # flat annulus at Z1
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (Z1 - cz) / dz
            with np.errstate(invalid="ignore"):
                Rh = np.hypot(cx + t * dx, cy + t * dy)
            ok = (t > t_min) & (Rh >= min(R1, R2)) & (Rh <= max(R1, R2))
            cand = [np.where(ok, t, np.inf)]
        else:
            # R(z) = a + b z on this segment; (x^2 + y^2) = (a + b z)^2
            b = (R2 - R1) / (Z2 - Z1)
            a = R1 - b * Z1
            # z = cz + t dz ; R = a + b cz + b dz t = A0 + A1 t
            A0, A1 = a + b * cz, b * dz
            qa = dx * dx + dy * dy - A1 * A1
            qb = 2 * (cx * dx + cy * dy - A0 * A1)
            qc = cx * cx + cy * cy - A0 * A0
            disc = qb * qb - 4 * qa * qc
            sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
            with np.errstate(divide="ignore", invalid="ignore"):
                ts = [(-qb - sq) / (2 * qa), (-qb + sq) / (2 * qa)]
            cand = []
            for t in ts:
                z = cz + t * dz
                Rh = A0 + A1 * t
                s = (z - Z1) / (Z2 - Z1)
                ok = (t > t_min) & (s >= 0) & (s <= 1) & (Rh > 0)
                cand.append(np.where(ok & np.isfinite(t), t, np.inf))
        for t in cand:
            T.append(t)
            S.append(np.full(N, k))
    return np.array(T), np.array(S)           # (n_candidates, N)


def _inside(R, Z, R_poly, Z_poly):
    from matplotlib.path import Path
    return Path(np.c_[R_poly, Z_poly]).contains_point((R, Z))


def intersect_wall(C, D, R_poly, Z_poly, t_min=0.02):
    """First wall hit along rays C + t D (t in m, inf if none) and segment index.

    If the camera sits outside the vessel (behind a port), the first crossing
    is the ray entering the vessel through the port and is skipped.
    """
    T, S = _intersect_all(C, D, R_poly, Z_poly, t_min=t_min)
    order = np.argsort(T, axis=0)
    Ts = np.take_along_axis(T, order, 0)
    Ss = np.take_along_axis(S, order, 0)
    k = 1 if not _inside(np.hypot(C[0], C[1]), C[2], R_poly, Z_poly) else 0
    k = min(k, len(Ts) - 1)
    t, seg = Ts[k], Ss[k].copy()
    seg[~np.isfinite(t)] = -1
    return t, seg


def visible(p: CamParams, pts, R_poly, Z_poly, tol=0.02):
    """True where a 3D point is not hidden behind the wall from the camera."""
    pts = np.asarray(pts, float)
    C, _ = _basis(p)
    v = pts - C
    dist = np.linalg.norm(v, axis=1)
    t, _ = intersect_wall(C, v / dist[:, None], R_poly, Z_poly)
    return t >= dist - tol


def wireframe(R_poly, Z_poly, n_phi=720, meridians_deg=np.arange(0, 360, 22.5)):
    """3D polylines: toroidal rings at every polygon vertex + poloidal cuts."""
    lines = []
    ph = np.radians(np.linspace(0, 360, n_phi, endpoint=False))
    for R, Z in zip(R_poly, Z_poly):
        lines.append(("ring", np.c_[R * np.cos(ph), R * np.sin(ph), np.full_like(ph, Z)]))
    Rp, Zp = np.r_[R_poly, R_poly[0]], np.r_[Z_poly, Z_poly[0]]
    s = np.linspace(0, 1, 30)
    for m in np.radians(meridians_deg):
        pts = []
        for k in range(len(Rp) - 1):
            R = Rp[k] + s * (Rp[k + 1] - Rp[k]); Z = Zp[k] + s * (Zp[k + 1] - Zp[k])
            pts.append(np.c_[R * np.cos(m), R * np.sin(m), Z])
        lines.append(("meridian", np.vstack(pts)))
    return lines


def silhouettes(p: CamParams, R_poly, Z_poly, n=60):
    """Silhouette curves of every polygon segment's surface, seen from the camera.

    For an axisymmetric surface R(z), the line of sight grazes the surface where
        cos(phi - phi_cam) = (R - (z - Z_cam) dR/dz) / R_cam
    (for flat annuli, where dz = 0, silhouettes are degenerate and skipped).
    Returns {segment index: list of (N,3) arrays}, visible parts only.
    """
    Rp, Zp = np.r_[R_poly, R_poly[0]], np.r_[Z_poly, Z_poly[0]]
    phc = np.radians(p.phi)
    out = {}
    for k in range(len(Rp) - 1):
        R1, R2, Z1, Z2 = Rp[k], Rp[k + 1], Zp[k], Zp[k + 1]
        if abs(Z2 - Z1) < 1e-9:
            continue
        s = np.linspace(0, 1, n)
        z = Z1 + s * (Z2 - Z1)
        R = R1 + s * (R2 - R1)
        dRdz = (R2 - R1) / (Z2 - Z1)
        arg = (R - (z - p.Z) * dRdz) / p.R
        ok = np.abs(arg) <= 1
        curves = []
        for sign in (+1, -1):
            ph = phc + sign * np.arccos(np.clip(arg, -1, 1))
            pts = np.c_[R * np.cos(ph), R * np.sin(ph), z][ok]
            if len(pts) < 2:
                continue
            # points ON the surface: nudge outward-from-camera slightly for visibility test
            vis = visible(p, pts, R_poly, Z_poly, tol=0.03)
            pts = pts.copy(); pts[~vis] = np.nan
            curves.append(pts)
        out[k] = curves
    return out
