"""Dust detection for tokamak camera movies.

Pipeline per frame t:
    1. background B_t = median of frames t-w..t+w (t excluded)
    2. noise map  S_t = 1.4826 * MAD of the same window (per pixel), floored
    3. gain g_t   = robust ratio frame/background (global brightness changes)
    4. residual   R_t = (F_t - g_t * B_t) / (g_t * S_t)   [in units of sigma]
    5. seeds R > k_seed, grown by hysteresis to R > k_grow, masked
    6. connected components -> shape features -> dust / plasma classification

All arrays are kept in memory; nothing is written to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import cv2
except ImportError:          # OpenCV is optional for the rest of tofu.dumpro.v2
    cv2 = None


def _require_cv2():
    if cv2 is None:
        raise ImportError("tofu.dumpro.v2 detection needs OpenCV: "
                          "pip install opencv-python-headless")


@dataclass
class DetectParams:
    half_window: int = 7          # background window = 2*half_window frames
    sigma_floor: float = 1.5      # minimum noise (8-bit quantisation + compression)
    k_seed: float = 6.0           # seed threshold [sigma]
    k_grow: float = 3.0           # hysteresis threshold [sigma]
    min_peak_counts: float = 12.0 # seed must also exceed this in raw counts
    area_min: int = 3             # px
    area_max: int = 600           # px
    width_max: float = 8.0        # px, FWHM of the bright core across its axis
    max_sagitta: float = 2.0      # px, bending allowed for elongated cores
    min_local_contrast: float = 0.35  # peak must stand above surroundings in all directions
    overlay_frac: float = 0.005   # overlay pixels: bright (>200) in >0.5% of frames
    overlay_border: float = 0.12  # overlays only searched in this border fraction
    extra_mask: np.ndarray | None = field(default=None, repr=False)


# ----------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------
def overlay_mask(frames: np.ndarray, p: DetectParams, step: int = 5) -> np.ndarray:
    """Pixels covered by burned-in text, timestamps or colour bars.

    Overlay text is (near-)saturated, made of thin strokes on a darker
    background, and sits in the image borders. Changing digits and static
    labels both show up as 'thin and bright in a few % of frames'. Bright
    vessel structures are broad, so a white top-hat filter rejects them, and
    only small boxes (text lines, colour bars) are accepted.
    """
    _require_cv2()
    nt, H, W = frames.shape
    sub = frames[::step]
    frac = np.zeros((H, W), np.float32)
    mx = np.zeros((H, W), np.uint8)
    for k in range(0, len(sub), 50):
        chunk = np.asarray(sub[k:k + 50])
        frac += (chunk > 170).sum(0)
        np.maximum(mx, chunk.max(0), out=mx)
    frac /= len(sub)
    thin = cv2.morphologyEx(mx, cv2.MORPH_TOPHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))) > 80
    cand = (frac > p.overlay_frac) & thin
    border = np.zeros((H, W), bool)
    bh, bw = int(p.overlay_border * H), int(p.overlay_border * W)
    border[:bh] = border[-bh:] = True
    border[:, :bw] = border[:, -bw:] = True
    m = (cand & border).astype(np.uint8)
    # overall scene brightness over time (to test whether a box follows the plasma)
    glob = np.asarray(sub.reshape(len(sub), -1).mean(1), dtype=np.float64) \
        if isinstance(sub, np.ndarray) else None
    # merge characters into text lines, keep only line- or bar-shaped boxes
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 11)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros((H, W), bool)
    pad = 8
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if min(w, h) > 45 or w * h > 0.06 * H * W:
            continue          # too big to be text or a colour bar
        # text keeps its brightness whatever the plasma does; vessel
        # structures brighten and dim with the scene
        px = (lab[y:y + h, x:x + w] == k) & cand[y:y + h, x:x + w]
        if px.sum() >= 3 and glob is not None and np.std(glob) > 0:
            ts = np.asarray(sub[:, y:y + h, x:x + w], dtype=np.float32)[:, px].mean(1)
            if np.std(ts) > 0 and np.corrcoef(ts, glob)[0, 1] > 0.6:
                continue
        out[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad] = True
    return out


# ----------------------------------------------------------------------------
# Background, noise, residual
# ----------------------------------------------------------------------------
def residual_frame(frames: np.ndarray, t: int, p: DetectParams):
    """Return residual in sigma units, the gain, and the background."""
    nt = frames.shape[0]
    w = p.half_window
    lo, hi = max(0, t - w), min(nt, t + w + 1)
    idx = [i for i in range(lo, hi) if i != t]
    # keep window size constant at the edges
    while len(idx) < 2 * w and (idx[0] > 0 or idx[-1] < nt - 1):
        if idx[0] > 0:
            idx.insert(0, idx[0] - 1)
        if len(idx) < 2 * w and idx[-1] < nt - 1:
            idx.append(idx[-1] + 1)
    stack = np.asarray(frames[idx], dtype=np.float32)
    bg = np.median(stack, axis=0)
    sig = 1.4826 * np.median(np.abs(stack - bg), axis=0)
    np.maximum(sig, p.sigma_floor, out=sig)
    f = np.asarray(frames[t], dtype=np.float32)
    ok = bg > np.percentile(bg, 20)
    g = float(np.median(f[ok] / np.maximum(bg[ok], 1.0))) if ok.any() else 1.0
    g = min(max(g, 0.2), 5.0)
    res = (f - g * bg) / (np.sqrt(g) * sig)
    return res, g, bg, f


def _hysteresis(res, mask, p):
    seeds = (res > p.k_seed) & mask
    grow = ((res > p.k_grow) & mask).astype(np.uint8)
    n, lab = cv2.connectedComponents(grow, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seeds])] = True
    keep[0] = False
    return keep[lab], lab


# ----------------------------------------------------------------------------
# Component features
# ----------------------------------------------------------------------------
DET_FIELDS = ("frame", "x", "y", "area", "core_area", "length", "width",
              "angle", "sagitta", "local_contrast", "peak_sigma",
              "peak_counts", "flux", "is_dust", "reason",
              "bx0", "by0", "bx1", "by1")          # bounding box [px], inclusive


def _shape(ys, xs, wts):
    """Weighted centroid, major-axis angle, length, FWHM width, sagitta."""
    wsum = wts.sum()
    cx, cy = (xs * wts).sum() / wsum, (ys * wts).sum() / wsum
    dx, dy = xs - cx, ys - cy
    cxx = (wts * dx * dx).sum() / wsum
    cyy = (wts * dy * dy).sum() / wsum
    cxy = (wts * dx * dy).sum() / wsum
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    u = dx * np.cos(ang) + dy * np.sin(ang)
    v = -dx * np.sin(ang) + dy * np.cos(ang)
    length = u.max() - u.min() + 1.0
    sagitta = 0.0
    if length > 6 and len(u) >= 6:
        # bending of the core: fit v = a + b u + c u^2, sagitta = |c| (L/2)^2
        c2 = np.polyfit(u, v, 2, w=np.sqrt(wts))[0]
        sagitta = abs(c2) * (length / 2) ** 2
        v = v - np.polyval(np.polyfit(u, v, 2, w=np.sqrt(wts)), u)
    width = 2.355 * np.sqrt((wts * v * v).sum() / wsum) + 1.0
    return cx, cy, length, width, np.degrees(ang), sagitta


def _local_contrast(f, cx, cy, radius, peak):
    """(peak - brightest surrounding sector) / (peak - darkest sector).

    ~1 for an isolated dot or streak, <=0 for the edge of a bright structure.
    """
    H, W = f.shape
    r0, r1 = radius, radius + 3
    y0, y1 = int(max(cy - r1, 0)), int(min(cy + r1 + 1, H))
    x0, x1 = int(max(cx - r1, 0)), int(min(cx + r1 + 1, W))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - cx, yy - cy)
    ring = (rr >= r0) & (rr < r1)
    if ring.sum() < 8:
        return 0.0
    th = np.arctan2(yy - cy, xx - cx)[ring]
    vals = f[y0:y1, x0:x1][ring]
    sect = np.floor((th + np.pi) / (np.pi / 4)).astype(int) % 8
    means = np.array([vals[sect == k].mean() for k in range(8) if (sect == k).any()])
    return float((peak - means.max()) / (peak - means.min() + 1e-6))


def detect_frame(frames, t, p: DetectParams, mask: np.ndarray):
    res, g, bg, f = residual_frame(frames, t, p)
    keep, lab = _hysteresis(res, mask, p)
    if not keep.any():
        return []
    labs = np.unique(lab[keep])
    exc_img = f - g * bg
    out = []
    for L in labs:
        ys, xs = np.nonzero(lab == L)
        area = len(xs)
        exc = exc_img[ys, xs]
        peak_counts = float(exc.max())
        # bright core: pixels above half of the peak excess
        core = exc >= 0.5 * peak_counts
        cy_, cx_ = ys[core].astype(float), xs[core].astype(float)
        cx, cy, length, width, ang, sag = _shape(cy_, cx_, exc[core])
        ipk = int(np.argmax(exc))
        lc = _local_contrast(f, xs[ipk], ys[ipk], length / 2 + 2,
                             float(f[ys[ipk], xs[ipk]]))
        reason = ""
        if area < p.area_min:
            reason = "small"
        elif core.sum() > p.area_max:
            reason = "large"
        elif peak_counts < p.min_peak_counts:
            reason = "faint"
        elif width > p.width_max:
            reason = "wide"
        elif length > 3 * width and sag > max(p.max_sagitta, 0.5 * width):
            reason = "curved"
        elif lc < p.min_local_contrast:
            reason = "edge"
        out.append(dict(frame=t, x=cx, y=cy, area=area, core_area=int(core.sum()),
                        length=length, width=width, angle=ang, sagitta=sag,
                        local_contrast=lc, peak_sigma=float(res[ys, xs].max()),
                        peak_counts=peak_counts, flux=float(exc.sum()),
                        is_dust=(reason == ""), reason=reason,
                        bx0=int(xs.min()), by0=int(ys.min()),
                        bx1=int(xs.max()), by1=int(ys.max())))
    return out


def detect(frames: np.ndarray, p: DetectParams | None = None,
           frame_range=None, verb=True):
    """Run detection on all (or a range of) frames. Returns dict of arrays."""
    _require_cv2()
    p = p or DetectParams()
    nt, H, W = frames.shape
    mask = ~overlay_mask(frames, p)
    if p.extra_mask is not None:
        mask &= p.extra_mask.astype(bool)
    rng = range(nt) if frame_range is None else range(*frame_range)
    rows = []
    for t in rng:
        rows += detect_frame(frames, t, p, mask)
        if verb and (t % 100 == 0):
            print(f"  frame {t}/{nt}: {len(rows)} objects so far", flush=True)
    table = {k: np.array([r[k] for r in rows]) for k in DET_FIELDS} if rows else \
        {k: np.array([]) for k in DET_FIELDS}
    table["mask"] = mask
    return table
