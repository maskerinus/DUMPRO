"""Tests for tofu.dumpro.v2 on synthetic data (no real movies needed)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from tofu.dumpro import v2

# simple axisymmetric 'vessel': rectangle R in [1.0, 2.0], Z in [-1, 1]
R_POLY = np.array([1.0, 1.0, 2.0, 2.0])
Z_POLY = np.array([1.0, -1.0, -1.0, 1.0])


def test_camera_roundtrip():
    p = v2.CamParams(R=2.4, Z=0.1, yaw=55, pitch=-5, roll=3, f=300, k1=-0.1)
    X = np.array([[1.5, 0.8, 0.3]])
    C, D = v2.rays(p, v2.project(p, X))
    v = (X[0] - C) / np.linalg.norm(X[0] - C)
    assert np.linalg.norm(np.cross(v, D[0])) < 1e-8


def test_intersect_inner_wall():
    for Rc in (1.8, 2.5):            # camera inside, and behind a port
        t, seg = v2.intersect_wall(np.array([Rc, 0, 0]), np.array([[-1.0, 0, 0]]),
                                   R_POLY, Z_POLY)
        assert abs((Rc - t[0]) - 1.0) < 1e-9


def test_detect_recall_with_sensor_hits():
    frames, truth = v2.synthetic_movie(nt=40, n_dust=5, n_hits=30, seed=1)
    det = v2.detect(frames, v2.DetectParams(), verb=False)
    pos = truth["pos"]
    hits = total = 0
    for t in range(len(frames)):
        p = pos[t][~np.isnan(pos[t, :, 0])]
        m = (det["frame"] == t) & det["is_dust"]
        if len(p) == 0:
            continue
        total += len(p)
        if m.any():
            d = np.hypot(p[:, None, 0] - det["x"][m][None], p[:, None, 1] - det["y"][m][None])
            hits += (d.min(1) < 4).sum()
    assert hits / total > 0.9


def test_tracks_follow_particles():
    frames, truth = v2.synthetic_movie(nt=50, n_dust=5, n_hits=30, seed=2)
    det = v2.detect(frames, v2.DetectParams(), verb=False)
    tid, summary, storms = v2.track(det, v2.TrackParams())
    assert storms == []
    pos = truth["pos"]
    # each tracked particle's detections should sit in (mostly) one track
    for k in range(pos.shape[1]):
        ids = []
        for t in range(len(frames)):
            if np.isnan(pos[t, k, 0]):
                continue
            d = np.hypot(det["x"] - pos[t, k, 0], det["y"] - pos[t, k, 1])
            m = (det["frame"] == t) & (d < 4)
            if m.any():
                ids.append(tid[np.nonzero(m)[0][0]])
        ids = [i for i in ids if i >= 0]
        if len(ids) >= 6:
            vals, cnt = np.unique(ids, return_counts=True)
            assert cnt.max() / len(ids) > 0.8
    # sensor hits must not form tracks
    assert len(summary) <= pos.shape[1] + 1


def test_recon3d_wall_anchor():
    p = v2.CamParams(R=2.3, Z=0.0, yaw=50, pitch=0, roll=0, f=400, cu=320, cv=320)
    C, D = v2.rays(p, np.array([[300.0, 330.0]]))
    th, _ = v2.intersect_wall(C, D, R_POLY, Z_POLY)
    X_end = C + th[0] * D[0]
    v = np.array([0.0, 20.0, 5.0])                 # m/s
    t = np.arange(10) / 200.0
    X = X_end[None, :] - v[None, :] * (t[-1] - t)[:, None]
    uv = v2.project(p, X)
    Y0, W, rms = v2.fit_shape(p, uv, t)
    lam = v2.scale_from_anchor(p, Y0, W, t, R_POLY, Z_POLY, "wall_end")
    assert rms < 1e-3
    assert abs(np.linalg.norm(lam * W) - np.linalg.norm(v)) / np.linalg.norm(v) < 0.02


def test_tofu_trace_west():
    tf = pytest.importorskip("tofu")
    try:
        conf = v2.load_config("WEST")
    except Exception:
        pytest.skip("WEST config unavailable")
    p = v2.CamParams(R=3.3, Z=0.0, yaw=-40, pitch=5, roll=-7, f=760, cu=400, cv=300)
    C, D = v2.rays(p, np.array([[400.0, 300.0], [100.0, 100.0]]))
    dist, si, oi, pts = v2.trace(conf, C, D, r_port=3.25)
    assert np.isfinite(dist[0]) and dist[0] > 0.5
    assert si[0] >= 0


def test_count_particles_and_annotate(tmp_path):
    frames, truth = v2.synthetic_movie(nt=50, n_dust=5, n_hits=30, seed=2)
    det = v2.detect(frames, v2.DetectParams(), verb=False)
    tid, _, _ = v2.track(det, v2.TrackParams())
    c = v2.count_particles(det, tid, fps=100.0)
    n_true = int((np.sum(~np.isnan(truth["pos"][..., 0]), axis=0) >= 6).sum())
    assert abs(c["n_particles"] - n_true) <= 1          # each particle counted once
    assert all(p["box"][0] <= p["box"][2] for p in c["particles"])
    out = v2.annotate_video(frames, det, tid, str(tmp_path / "a.avi"))
    import os
    assert os.path.getsize(out) > 0
    summ = v2.annotate_overview(frames, det, tid, str(tmp_path / "o.png"))
    assert summ["n_particles"] == c["n_particles"]
    t_busy = int(np.bincount(det["frame"][tid >= 0]).argmax())
    n = v2.annotate_frame(frames, det, tid, t_busy, str(tmp_path / "f.png"))
    assert n >= 1 and os.path.getsize(tmp_path / "f.png") > 0
