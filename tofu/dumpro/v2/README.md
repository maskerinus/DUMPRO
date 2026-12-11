# tofu.dumpro.v2 — dust detection, tracking and single-camera 3D

New implementation of DUMPRO (DUst Movie PROcessing) inside ToFu. The 2021
code in `tofu/dumpro/` (`_core.py`, `image_comp/`, `video_comp/`, ...) is left
untouched; v2 lives here until it replaces it.

Goal: track dust in fast-camera movies and reconstruct as much 3D information
as possible **from a single camera**, using ToFu's machine geometry
(`tofu.load_config(...)`) and ray tracing (`tofu.geom.CamLOS1D`).

## Modules

| module | content |
|---|---|
| `_io.py` | `load_video`: video file or image folder -> `(nt, ny, nx)` uint8 array |
| `_detect.py` | background (moving median), per-pixel noise map, gain correction, overlay-text mask, hysteresis threshold, core-based shape features, local-contrast test |
| `_track.py` | multi-frame tracker: seeds from bright, constant-velocity triplets; extension with prediction; streak orientation must match motion; turn limit; local smoothness; hit-storm frames skipped |
| `_camera.py` | pinhole + radial distortion camera (`CamParams`), projection, pixel rays, ray tracing against an axisymmetric (R, Z) wall, analytic silhouettes |
| `_tofu_geom.py` | bridge to ToFu: trace pixel rays through a ToFu `Config` (component + distance per pixel), render label/boundary images for calibration |
| `_recon3d.py` | single-camera 3D: track shape up to a scale (`fit_shape`), scale from anchors (`scale_from_anchor`: wall end/start, known point), bounds from "inside the vessel" (`scale_range_inside`) |
| `_annotate.py` | whole-video particle count (`count_particles`: one particle = one track); video with a red box + ID on each particle per frame (`annotate_video`); single frame with red boxes (`annotate_frame`); superimposed whole-video image with each particle's cluster centres joined by a red line, no boxes (`annotate_overview`) |
| `_synthetic.py` | synthetic movies with ground truth (+ sensor hits) for tests |
| `tests/` | pytest suite on synthetic data, plus a ToFu WEST tracing test |

Dependencies: numpy, scipy; OpenCV (`opencv-python-headless`) for video I/O
and detection; ToFu for geometry. Camera / 3D modules import without OpenCV.

## Quick start

```python
from tofu.dumpro import v2
frames, meta = v2.load_video("KSTAR_003723_tv01.avi")
det = v2.detect(frames, v2.DetectParams())
tid, summary, storm_frames = v2.track(det, v2.TrackParams())
counts = v2.count_particles(det, tid, fps=207)          # distinct particles in the video
v2.annotate_video(frames, det, tid, "annotated.mp4")    # video: red box + ID per particle
v2.annotate_frame(frames, det, tid, 1007, "frame.png")   # one frame: red boxes
v2.annotate_overview(frames, det, tid, "all_particles.png")  # superimposed: centres + red lines
```

Counts are of *confirmed* particles (tracks of >= 4 detections); dust seen
for fewer frames, or missed by the tracker, is not counted, so the total is a
lower bound. `annotate_video(..., show_untracked=True)` draws grey boxes on
unconfirmed detections.

`meta['fps_header']` is usually the *playback* rate. Use the real camera rate
(often printed in the overlay) for velocities.

## Findings so far (Nov-Dec 2026)

Clips: COMPASS, JET, KSTAR (TV1, TV2), MAST, Tore Supra, WEST.

* Most "particles" in the old output were **sensor hits** (neutron/gamma):
  tiny, single-frame specks over the whole image (~30 of ~50 detections per
  frame on KSTAR 3723). Real dust appears as **short streaks** pointing along
  the motion. Disruptions produce **hit storms** (800-1270 hits/frame on
  KSTAR 3723 frames 1062-1067).
* 2021 code: blur + fixed threshold 127 lost 73% of particles; the tracker
  forced every cluster to link to the previous frame (no distance limit, no
  track births), so all trajectories grew from the first particle
  (`figures/synthetic_2021_tracker_bug.png`).
* 2025 single script: good tracker idea (Hungarian, gating), but per-tile
  min-max normalisation turns camera noise into ~1300 detections/frame
  (`figures/script2025_detections.png`).
* v2 tracks vs frame-shuffled chance level (local 20-frame blocks):
  KSTAR 3723 93 vs 12, KSTAR 13101 25 vs 0, JET 25 vs 1, COMPASS 18 vs 3,
  MAST 13 vs 0. TS 43493 (runaway spray, radial geometry) 142 vs 84: by eye
  the tracks follow real fragments, but the chance test is not valid for
  radially structured sprays.
* Camera settings read from overlays/timestamps: KSTAR TV1 ~207 fps; KSTAR TV2
  210 fps, 500 us; Tore Supra 43493 Phantom v7 2000 fps, 495 us; WEST 54364
  Phantom v7 4700 fps, 209 us; WEST 54535 450 fps, 1000 us.

## Whole-video particle counts

One particle is counted once, whatever the number of frames it is seen in.
Three kinds of particle are counted:

* **tracks**: seen in >= 3 frames, linked by the multi-frame tracker;
* **pairs**: two parallel streaks of similar length in consecutive frames,
  spaced consistently with the exposure (one particle seen twice);
* **single-frame streaks**: fast dust crossing the view during one exposure
  (long, straight, bright streak; not part of a track or pair).

| clip | particles | tracks (chance) | pairs (chance) | single-frame streaks |
|---|---|---|---|---|
| KSTAR 3723 (TV1, 1470 frames, ~207 fps) | 471 | 100 (12) | 26 (11) | 345 |
| KSTAR 13101 (TV2 injection, 101 frames, 210 fps) | 30 | 26 | 0 | 4 |
| Tore Supra 43493 (runaway, 242 frames, 2000 fps) | 196 | 148 | 13 | 35 |

"Chance" = the same tracker on frames shuffled in 20-frame blocks. Single-
frame streaks cannot be tested that way; by eye ~75% of a random sample are
clean isolated streaks, the rest are doubtful (plasma structure, merged dots).
KSTAR 3723 hit storm (frames 1062-1067) is excluded. Tore Supra 43493 needs
its burned-in text band masked (`DetectParams(extra_mask=...)`, rows >= 208).

Outputs: superimposed image (cluster centres joined by red lines, single
streaks drawn along their length, no boxes), single frames and videos with a
red box + ID per particle.

## Single-camera 3D

* One camera gives each track's 3D shape and direction; the distance (one
  scale per track) needs an anchor. For constant-velocity or constant-
  acceleration motion the image is exactly invariant to scaling about the
  camera centre.
* Anchors from the video itself: wall start/end/bounce, common source points
  (fountains, injector, runaway impact), occlusion behind structures;
  "inside the vessel" alone bounds the distance within a factor ~2.5-3.
* Gravity is not usable on WEST 54364 post-termination dust: the observed
  bending is ~10x what gravity can give and points in all directions.
* Synthetic test (KSTAR geometry, 210 fps, 0.7 px noise, wall-anchored):
  perfect calibration -> speed 1.6% (p90 6%), direction 1.2 deg, position
  1.5 cm; with the current KSTAR TV2 calibration uncertainty -> speed 7.8%
  (p90 35%), position 24 cm.
* KSTAR TV2 calibrated from ToFu's KSTAR outline (centre-column and outer-wall
  silhouettes): R = 3.09 +- 0.09 m, yaw 39 +- 1.6 deg, pitch 1.2 deg,
  f = 626 +- 28 px, k1 = -0.2 (`figures/KSTAR_TV2_calibration.png`).
* WEST: ToFu's WEST config (1293 components) traces pixel rays at ~30k
  rays/s. Automatic edge matching does not converge (plasma edges dominate;
  camera toroidal angle unknown). Needs point correspondences or the CEA
  calibration. WEST 54364 shows three post-termination dust fountains
  (sources near pixels (224, 303), (213, 503), (346, 519)).

## Open issues

1. WEST camera calibration (point correspondences / existing Calcam file).
2. Tracker tuning for 4700 fps WEST (slow movers; chance test needs a
   different null model; stationary hot spots to be separated).
3. Single-frame long streaks are not tracked (they still carry speed and
   direction).
4. Automatic overlay mask imperfect on MAST / Tore Supra: allow a per-camera
   mask.
5. Run 3D reconstruction on real tracks (KSTAR 13101 injection, WEST 54364
   fountains, TS 43493 spray).
