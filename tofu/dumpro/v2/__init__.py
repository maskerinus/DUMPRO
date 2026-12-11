"""DUMPRO v2: dust detection, tracking and single-camera 3D reconstruction.

Pipeline
--------
frames, meta = load_video(path)                    # (nt, ny, nx) uint8
det = detect(frames, DetectParams())               # per-frame detections
tid, summary, storms = track(det, TrackParams())   # multi-frame tracks
counts = count_particles(det, tid)                 # distinct particles in the video
annotate_video(frames, det, tid, "out.mp4")        # video: red box per particle
annotate_frame(frames, det, tid, 940, "f940.png")   # one frame: red boxes
annotate_overview(frames, det, tid, "all.png")       # superimposed: centres + red lines
# 3D: calibrate a CamParams against a ToFu Config, then
Y0, W, rms = fit_shape(cam, uv, t)                 # 3D line up to a scale
lam = scale_from_anchor(cam, Y0, W, t, R, Z, "wall_end")

Geometry comes from ToFu: load_config('WEST'), trace(config, C, D), render().
See README.md in this folder for status, results and open issues.
"""
from ._detect import DetectParams, detect, detect_frame, overlay_mask
from ._track import TrackParams, track
from ._camera import (CamParams, project, rays, intersect_wall, visible,
                      wireframe, silhouettes)
from ._recon3d import fit_shape, scale_from_anchor, scale_range_inside
from ._io import load_video
from ._synthetic import synthetic_movie
from ._annotate import count_particles, annotate_video, annotate_overview, annotate_frame
from ._tofu_geom import (load_config, vessel_polygon, struct_names, trace,
                         render, boundaries, start_inside)

__all__ = [
    "DetectParams", "detect", "detect_frame", "overlay_mask",
    "TrackParams", "track",
    "CamParams", "project", "rays", "intersect_wall", "visible", "wireframe",
    "silhouettes",
    "fit_shape", "scale_from_anchor", "scale_range_inside",
    "load_video", "synthetic_movie",
    "count_particles", "annotate_video", "annotate_overview", "annotate_frame",
    "load_config", "vessel_polygon", "struct_names", "trace", "render",
    "boundaries", "start_inside",
]
