"""Synthetic dust movies with known ground truth, for tests and benchmarks."""
from __future__ import annotations

import numpy as np


def synthetic_movie(nt=60, ny=240, nx=320, n_dust=5, n_hits=0, seed=0,
                    radius=(2, 5), speed=3.0, background=20, noise=4.0):
    """Bright dust blobs moving on straight lines over a noisy background.

    Parameters
    ----------
    n_hits : int
        Number of single-frame, single-pixel 'sensor hits' per frame
        (mimicking neutron/gamma hits), to test robustness.

    Returns
    -------
    frames : (nt, ny, nx) uint8
    truth : dict with 'pos' (nt, n_dust, 2) [x, y] px (NaN when absent)
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(30, nx - 30, n_dust)
    y0 = rng.uniform(30, ny - 30, n_dust)
    vx = rng.uniform(-speed, speed, n_dust)
    vy = rng.uniform(-speed, speed, n_dust)
    rad = rng.integers(radius[0], radius[1], n_dust)
    t_on = rng.integers(0, nt // 3, n_dust)
    t_off = t_on + rng.integers(nt // 2, nt, n_dust)
    yy, xx = np.mgrid[0:ny, 0:nx]
    base = np.full((ny, nx), float(background))
    base[-40:] = background + 70                    # static bright structure
    frames = np.empty((nt, ny, nx), np.uint8)
    pos = np.full((nt, n_dust, 2), np.nan)
    for t in range(nt):
        img = base + rng.normal(0, noise, (ny, nx))
        for k in range(n_dust):
            if t_on[k] <= t < t_off[k]:
                x = x0[k] + vx[k] * (t - t_on[k])
                y = y0[k] + vy[k] * (t - t_on[k])
                if 0 <= x < nx and 0 <= y < ny:
                    pos[t, k] = (x, y)
                    img[(xx - x) ** 2 + (yy - y) ** 2 <= rad[k] ** 2] = 255
        if n_hits:
            hy, hx = rng.integers(0, ny, n_hits), rng.integers(0, nx, n_hits)
            img[hy, hx] = 255
        frames[t] = np.clip(img, 0, 255).astype(np.uint8)
    return frames, dict(pos=pos, radius=rad)
