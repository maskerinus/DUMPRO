"""Whole-video particle counting and red-box annotation.

A dust particle seen in many frames is ONE particle: particles are counted as
tracks (output of `track`), not as per-frame clusters. Detections that never
join a track (mostly single-frame sensor hits) are reported separately.
"""
from __future__ import annotations

import subprocess

import numpy as np

from ._detect import _require_cv2, cv2

RED = (0, 0, 255)      # BGR
GREY = (150, 150, 150)


def count_particles(det: dict, tid: np.ndarray, fps: float | None = None):
    """Count distinct particles in the whole video.

    Returns
    -------
    summary : dict
        n_particles      : number of distinct tracked particles
        n_detections     : detections belonging to those particles
        n_untracked_dust : dust-like detections in no track (unconfirmed;
                           mostly sensor hits or very short-lived dust)
        particles        : list of per-particle dicts (id, first/last frame,
                           n detections, path length [px], median speed
                           [px/frame and px/s if fps given], median area [px],
                           union bounding box)
    """
    tid = np.asarray(tid)
    ids = np.unique(tid[tid >= 0])
    parts = []
    for k in ids:
        m = np.nonzero(tid == k)[0]
        o = m[np.argsort(det["frame"][m])]
        x, y, f = det["x"][o], det["y"][o], det["frame"][o].astype(float)
        steps = np.hypot(np.diff(x), np.diff(y))
        v = steps / np.maximum(np.diff(f), 1)
        kind = "track" if len(o) >= 3 else ("pair" if len(o) == 2 else "streak")
        d = dict(id=int(k), kind=kind, first_frame=int(f[0]), last_frame=int(f[-1]),
                 n_detections=len(o), path_length_px=float(steps.sum()),
                 speed_px_per_frame=float(np.median(v)) if len(v) else 0.0,
                 median_area_px=float(np.median(det["area"][o])),
                 box=(int(det["bx0"][o].min()), int(det["by0"][o].min()),
                      int(det["bx1"][o].max()), int(det["by1"][o].max())))
        if fps:
            d["speed_px_per_s"] = d["speed_px_per_frame"] * fps
        parts.append(d)
    dust = det["is_dust"].astype(bool)
    kinds = [p["kind"] for p in parts]
    return dict(n_particles=len(ids), n_tracks=kinds.count("track"),
                n_pairs=kinds.count("pair"), n_single_streaks=kinds.count("streak"),
                n_detections=int((tid >= 0).sum()),
                n_untracked_dust=int((dust & (tid < 0)).sum()), particles=parts)


def _to_bgr(img, lo, hi):
    g = np.clip((img.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def annotate_video(frames, det, tid, out_path, frame_range=None, fps_out=20,
                   pad=4, show_untracked=False, trail=False, scale=1):
    """Write a movie with a red box + ID around every tracked particle in each frame.

    Header shows: frame, particles in view, particles seen so far, total.
    `.mp4` is written as H.264 through ffmpeg (plays in browsers); any other
    extension uses OpenCV's VideoWriter (MJPG).
    """
    _require_cv2()
    nt, H, W = frames.shape
    t0, t1 = frame_range if frame_range is not None else (0, nt)
    tid = np.asarray(tid)
    total = len(np.unique(tid[tid >= 0]))
    sample = np.asarray(frames[t0:t1:max(1, (t1 - t0) // 50)])
    lo, hi = np.percentile(sample, 1), np.percentile(sample, 99.8)
    Wo, Ho = W * scale, H * scale
    if out_path.endswith(".mp4"):
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{Wo}x{Ho}", "-r", str(fps_out), "-i", "-", "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20", out_path],
            stdin=subprocess.PIPE)
        write = lambda im: proc.stdin.write(im.tobytes())
    else:
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"MJPG"), fps_out, (Wo, Ho))
        write = vw.write
    seen = set()
    by_frame = {}
    for i in np.nonzero((det["frame"] >= t0) & (det["frame"] < t1))[0]:
        by_frame.setdefault(int(det["frame"][i]), []).append(i)
    for t in range(t0, t1):
        im = _to_bgr(np.asarray(frames[t]), lo, hi)
        if scale != 1:
            im = cv2.resize(im, (Wo, Ho), interpolation=cv2.INTER_NEAREST)
        in_view = 0
        for i in by_frame.get(t, []):
            k = int(tid[i])
            if k < 0 and not (show_untracked and det["is_dust"][i]):
                continue
            col = RED if k >= 0 else GREY
            x0 = (int(det["bx0"][i]) - pad) * scale; y0 = (int(det["by0"][i]) - pad) * scale
            x1 = (int(det["bx1"][i]) + pad) * scale; y1 = (int(det["by1"][i]) + pad) * scale
            cv2.rectangle(im, (x0, y0), (x1, y1), col, 1)
            if k >= 0:
                in_view += 1
                seen.add(k)
                cv2.putText(im, f"#{k}", (x1 + 2, max(y0 + 8, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35 * scale, RED, 1, cv2.LINE_AA)
                if trail:
                    m = np.nonzero((tid == k) & (det["frame"] <= t))[0]
                    if len(m) > 1:
                        o = m[np.argsort(det["frame"][m])]
                        pts = np.c_[det["x"][o], det["y"][o]] * scale
                        cv2.polylines(im, [pts.astype(np.int32)], False, RED, 1, cv2.LINE_AA)
        txt = f"frame {t}   in view: {in_view}   seen so far: {len(seen)}   total in video: {total}"
        cv2.rectangle(im, (0, 0), (Wo, 18 * scale), (0, 0, 0), -1)
        cv2.putText(im, txt, (5, 13 * scale), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
        write(im)
    if out_path.endswith(".mp4"):
        proc.stdin.close(); proc.wait()
    else:
        vw.release()
    return out_path


def annotate_overview(frames, det, tid, out_path, frame_range=None, color=RED,
                      dot_radius=2, label=False, title=None):
    """One superimposed image for the whole video: for every particle, its
    cluster centres are marked as dots and joined by a line (no boxes)."""
    _require_cv2()
    nt, H, W = frames.shape
    t0, t1 = frame_range if frame_range is not None else (0, nt)
    step = max(1, (t1 - t0) // 400)
    s = np.asarray(frames[t0:t1:step]).astype(np.float32)
    mov = s.max(0) - np.median(s, 0)
    im = _to_bgr(mov, 0, np.percentile(mov, 99.7))
    summ = count_particles(det, tid)
    for p in summ["particles"]:
        if p["last_frame"] < t0 or p["first_frame"] >= t1:
            continue
        m = np.nonzero(tid == p["id"])[0]
        o = m[np.argsort(det["frame"][m])]
        pts = np.round(np.c_[det["x"][o], det["y"][o]]).astype(np.int32)
        if len(o) == 1:                       # single-frame streak: draw the streak itself
            i = o[0]; a = np.radians(det["angle"][i]); h = det["length"][i] / 2
            dx, dy = h * np.cos(a), h * np.sin(a)
            cv2.line(im, (int(det["x"][i] - dx), int(det["y"][i] - dy)),
                     (int(det["x"][i] + dx), int(det["y"][i] + dy)), color, 1, cv2.LINE_AA)
        cv2.polylines(im, [pts], False, color, 1, cv2.LINE_AA)
        for q in pts:
            cv2.circle(im, (int(q[0]), int(q[1])), dot_radius, color, -1, cv2.LINE_AA)
        if label:
            cv2.putText(im, f"#{p['id']}", (int(pts[0][0]) + 4, int(pts[0][1]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1, cv2.LINE_AA)
    lines = [title] if title else [f"particles in video: {summ['n_particles']}",
                                   f"tracks {summ['n_tracks']}, pairs {summ['n_pairs']}, "
                                   f"single-frame streaks {summ['n_single_streaks']}"]
    fs = 0.45 if W >= 500 else 0.35
    cv2.rectangle(im, (0, 0), (W, 16 * len(lines) + 4), (0, 0, 0), -1)
    for k, ln in enumerate(lines):
        cv2.putText(im, ln, (5, 13 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, im)
    return summ


def annotate_frame(frames, det, tid, t, out_path, pad=4, show_untracked=False, scale=1):
    """A single frame with a red box (and ID) around every particle in it."""
    _require_cv2()
    tid = np.asarray(tid)
    img = np.asarray(frames[t])
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.8)
    im = _to_bgr(img, lo, hi)
    H, W = img.shape
    if scale != 1:
        im = cv2.resize(im, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
    n = 0
    for i in np.nonzero(det["frame"] == t)[0]:
        k = int(tid[i])
        if k < 0 and not (show_untracked and det["is_dust"][i]):
            continue
        col = RED if k >= 0 else GREY
        x0 = (int(det["bx0"][i]) - pad) * scale; y0 = (int(det["by0"][i]) - pad) * scale
        x1 = (int(det["bx1"][i]) + pad) * scale; y1 = (int(det["by1"][i]) + pad) * scale
        cv2.rectangle(im, (x0, y0), (x1, y1), col, 1)
        if k >= 0:
            n += 1
            cv2.putText(im, f"#{k}", (x1 + 2, max(y0 + 8, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * scale, RED, 1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (im.shape[1], 18 * scale), (0, 0, 0), -1)
    cv2.putText(im, f"frame {t}   particles in this frame: {n}", (5, 13 * scale),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, im)
    return n
