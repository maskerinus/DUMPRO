"""Multi-frame dust tracking for dense, fast-moving particles.

Frame-to-frame nearest-neighbour or Hungarian linking fails when particles move
farther per frame than their typical separation (common for fast tokamak
cameras). Here tracks are:
    1. seeded from triplets (t-1, t, t+1) consistent with constant velocity,
    2. extended forwards/backwards by predicting the next position from the
       recent motion, with a tight gate and up to `max_gap` missed frames,
    3. built greedily from the best seeds, each detection used at most once.
Track quality is reported by the residual of a quadratic (constant
acceleration) fit, so ballistic dust and chance alignments can be separated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrackParams:
    v_max: float = 30.0      # px/frame, largest plausible displacement
    tol_seed: float = 3.5     # px, triplet constant-velocity tolerance
    tol_seed_rel: float = 0.15  # extra tolerance per px of step
    tol_ext: float = 4.0      # px, extension gate
    tol_ext_rel: float = 0.15
    max_gap: int = 1          # missed frames allowed inside a track
    min_points: int = 4       # shortest track kept
    max_rms: float = 2.0      # px, local (5-point) quadratic-fit residual ...
    max_rms_rel: float = 0.1  # ... plus this fraction of the median step
    max_turn: float = 35.0    # deg, largest direction change between steps
    elong_min: float = 1.8    # length/width above which a detection is a streak
    max_dangle: float = 25.0  # deg, streak orientation vs direction of motion
    seed_min_peak: float = 40.0  # counts; only bright detections may seed tracks
    storm_factor: float = 5.0    # frames with > storm_factor x median strong
    storm_min: int = 100         # detections (and > storm_min) are 'hit storms'
    # particles seen in only 1-2 frames (fast dust: one long streak per exposure)
    add_streaks: bool = True
    streak_min_len: float = 10.0  # px, streak length
    streak_elong: float = 3.0     # length / width
    streak_min_peak: float = 40.0 # counts
    pair_v_max: float = 40.0      # px/frame between two streaks of one particle
    pair_max_dangle: float = 15.0 # deg: the two streaks and the step must be parallel
    pair_len_ratio: float = 1.6   # the two streaks must have similar lengths
    pair_step_over_len: tuple = (0.7, 4.0)  # step / streak length (exposure duty cycle)


def _by_frame(frame, x, y):
    order = np.argsort(frame, kind="stable")
    frames = frame[order]
    uniq, start = np.unique(frames, return_index=True)
    stop = np.r_[start[1:], len(frames)]
    lut = {int(f): order[a:b] for f, a, b in zip(uniq, start, stop)}
    return lut


def _orient_ok(i, step_vec, E, ANG, p):
    """A streak must point along the direction of motion."""
    if E[i] < p.elong_min or np.hypot(*step_vec) < 3:
        return True
    a_mov = np.degrees(np.arctan2(step_vec[1], step_vec[0]))
    d = abs((a_mov - ANG[i] + 90) % 180 - 90)
    return d < p.max_dangle


def _seeds(lut, X, used, p, E, ANG, strong):
    seeds = []
    for t in sorted(lut):
        for g1 in (1, 2):
            for g2 in (1, 2):
                if (g1 + g2 > 3) or t - g1 not in lut or t + g2 not in lut:
                    continue
                ia, ib, ic = lut[t - g1], lut[t], lut[t + g2]
                A, B, C = X[ia], X[ib], X[ic]
                dab = np.hypot(A[:, None, 0] - B[None, :, 0],
                               A[:, None, 1] - B[None, :, 1])
                for j in range(len(ib)):
                    cand = np.nonzero(dab[:, j] < p.v_max * g1)[0]
                    if not len(cand):
                        continue
                    pred = B[j] + (B[j] - A[cand]) * (g2 / g1)
                    dc = np.hypot(pred[:, None, 0] - C[None, :, 0],
                                  pred[:, None, 1] - C[None, :, 1])
                    order = np.argsort(dc, axis=None)
                    for flat in order[:20]:
                        k_a, k_c = np.unravel_index(flat, dc.shape)
                        step = dab[cand[k_a], j] / g1
                        tol = (p.tol_seed + p.tol_seed_rel * step) * \
                            (1 + 0.5 * (g1 + g2 - 2))
                        if dc[k_a, k_c] >= tol:
                            if dc[k_a, k_c] > p.tol_seed + p.tol_seed_rel * p.v_max * 2:
                                break
                            continue
                        ii = (ia[cand[k_a]], ib[j], ic[k_c])
                        if not all(strong[i] for i in ii):
                            continue
                        va = B[j] - A[cand[k_a]]
                        if not all(_orient_ok(i, va, E, ANG, p) for i in ii):
                            continue
                        seeds.append((dc[k_a, k_c] / tol + 0.3 * (g1 + g2 - 2),) + ii)
    seeds.sort(key=lambda s: s[0])
    return seeds


def _predict(pts, ts, t_new):
    """Constant velocity from the last two points (acceleration if >=4 points)."""
    pts, ts = np.asarray(pts), np.asarray(ts, float)
    if len(pts) >= 4:
        tt = ts[-4:]
        cx = np.polyfit(tt, pts[-4:, 0], 2)
        cy = np.polyfit(tt, pts[-4:, 1], 2)
        return np.array([np.polyval(cx, t_new), np.polyval(cy, t_new)])
    v = (pts[-1] - pts[-2]) / (ts[-1] - ts[-2])
    return pts[-1] + v * (t_new - ts[-1])


def _extend(track, lut, X, F, used, p, direction, E, ANG):
    while True:
        idx = track if direction > 0 else track[::-1]
        pts, ts = X[idx], F[idx]
        last_t = ts[-1]
        step = np.hypot(*(pts[-1] - pts[-2])) / abs(ts[-1] - ts[-2])
        found = None
        for gap in range(0, p.max_gap + 1):
            t_new = last_t + direction * (gap + 1)
            if t_new not in lut:
                continue
            cand = [i for i in lut[t_new] if not used[i]]
            if not cand:
                continue
            q = _predict(pts, ts, t_new)
            d = np.hypot(X[cand, 0] - q[0], X[cand, 1] - q[1])
            tol = (p.tol_ext + p.tol_ext_rel * step) * (1 + 0.5 * gap)
            for k in np.argsort(d):
                if d[k] >= tol:
                    break
                new_step = X[cand[k]] - pts[-1]
                old_step = pts[-1] - pts[-2]
                if np.hypot(*new_step) > 3 and np.hypot(*old_step) > 3:
                    dturn = np.degrees(np.arctan2(new_step[1], new_step[0])
                                       - np.arctan2(old_step[1], old_step[0]))
                    if abs((dturn + 180) % 360 - 180) > p.max_turn:
                        continue
                if _orient_ok(cand[k], new_step, E, ANG, p):
                    found = cand[k]
                    break
            if found is not None:
                break
        if found is None:
            return track
        used[found] = True
        track = track + [found] if direction > 0 else [found] + track


def _quality(pts, ts):
    """Largest RMS residual of quadratic fits over sliding 5-point windows."""
    n = len(pts)
    if n < 3:
        return np.inf
    if n == 3:                    # constant velocity through 3 points
        r = []
        for k in range(2):
            c = np.polyfit(ts, pts[:, k], 1)
            r.append(pts[:, k] - np.polyval(c, ts))
        return float(np.sqrt(np.mean(np.square(r)) * 2))
    win = min(5, n)
    worst = 0.0
    for a in range(0, n - win + 1):
        sl = slice(a, a + win)
        r = []
        for k in range(2):
            c = np.polyfit(ts[sl], pts[sl, k], 2)
            r.append(pts[sl, k] - np.polyval(c, ts[sl]))
        worst = max(worst, float(np.sqrt(np.mean(np.square(r)) * 2)))
    return worst


def _max_turn(pts):
    st = np.diff(pts, axis=0)
    big = np.hypot(*st.T) > 3
    st = st[big]
    if len(st) < 2:
        return 0.0
    ang = np.degrees(np.arctan2(st[:, 1], st[:, 0]))
    return float(np.max(np.abs((np.diff(ang) + 180) % 360 - 180)))


def track(det: dict, p: TrackParams | None = None, only_dust=True):
    """Build tracks from a detection table. Returns (track_id array, summary)."""
    p = p or TrackParams()
    sel = det["is_dust"].astype(bool) if only_dust else np.ones(len(det["x"]), bool)
    rows = np.nonzero(sel)[0]
    F = det["frame"][rows].astype(int)
    X = np.c_[det["x"][rows], det["y"][rows]].astype(float)
    lut = _by_frame(F, X[:, 0], X[:, 1])
    E = (det["length"][rows] / np.maximum(det["width"][rows], 1.0)).astype(float)
    ANG = det["angle"][rows].astype(float)
    used = np.zeros(len(rows), bool)
    tracks = []
    strong = det["peak_counts"][rows] >= p.seed_min_peak
    # hit storms (e.g. hard X-ray bursts at disruptions): too dense to track
    fr_all = np.unique(F)
    n_strong = np.array([strong[F == f].sum() for f in fr_all])
    lim = max(p.storm_min, p.storm_factor * max(np.median(n_strong), 1.0))
    storm = set(fr_all[n_strong > lim].tolist())
    strong &= ~np.isin(F, list(storm))
    for f in storm:                       # nothing in a storm frame can be used
        used[lut[f]] = True
    for _score, a, b, c in _seeds(lut, X, used, p, E, ANG, strong):
        if used[a] or used[b] or used[c]:
            continue
        used[[a, b, c]] = True
        tr = [a, b, c]
        tr = _extend(tr, lut, X, F, used, p, +1, E, ANG)
        tr = _extend(tr, lut, X, F, used, p, -1, E, ANG)
        pts_tr, ts_tr = X[tr], F[tr].astype(float)
        rms = _quality(pts_tr, ts_tr)
        med_step = np.median(np.hypot(*np.diff(pts_tr, axis=0).T))
        if (len(tr) >= p.min_points and rms <= p.max_rms + p.max_rms_rel * med_step
                and _max_turn(pts_tr) <= p.max_turn):
            tracks.append(tr)
        else:
            used[tr] = False          # release all points: they may belong elsewhere
    kinds = ["track"] * len(tracks)
    if p.add_streaks:
        L = det["length"][rows].astype(float)
        streak = (~used & (E >= p.streak_elong) & (L >= p.streak_min_len)
                  & (det["peak_counts"][rows] >= p.streak_min_peak)
                  & ~np.isin(F, list(storm)))
        idx = np.nonzero(streak)[0]
        # pairs: two streaks in consecutive frames, both pointing along the step
        cand = []
        for i in idx:
            for j in idx:
                if F[j] != F[i] + 1:
                    continue
                st = X[j] - X[i]
                dd = np.hypot(*st)
                Lm = 0.5 * (L[i] + L[j])
                if dd > p.pair_v_max or not (p.pair_step_over_len[0] * Lm <= dd <= p.pair_step_over_len[1] * Lm):
                    continue
                if max(L[i], L[j]) > p.pair_len_ratio * min(L[i], L[j]):
                    continue
                a_st = np.degrees(np.arctan2(st[1], st[0]))
                ok = all(abs((a_st - ANG[q] + 90) % 180 - 90) < p.pair_max_dangle for q in (i, j))
                if ok:
                    cand.append((dd, i, j))
        for _dd, i, j in sorted(cand):
            if not used[i] and not used[j]:
                used[[i, j]] = True
                tracks.append([i, j]); kinds.append("pair")
        for i in idx:
            if not used[i]:
                used[i] = True
                tracks.append([i]); kinds.append("streak")
    tid = np.full(len(det["x"]), -1)
    summary = []
    for k, tr in enumerate(tracks):
        tid[rows[tr]] = k
        pts, ts = X[tr], F[tr].astype(float)
        v = np.hypot(*np.diff(pts, axis=0).T) / np.diff(ts) if len(tr) > 1 else np.array([np.nan])
        summary.append(dict(track_id=k, kind=kinds[k], n=len(tr), t0=int(ts[0]), t1=int(ts[-1]),
                            speed_px_per_frame=float(np.median(v)),
                            rms=_quality(pts, ts) if len(tr) >= 3 else np.nan))
    return tid, summary, sorted(storm)
