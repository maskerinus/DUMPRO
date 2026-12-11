"""Reading camera movies into memory as a (nt, ny, nx) uint8 grey-scale array."""
from __future__ import annotations

import os

import numpy as np


def load_video(path, frame_range=None, step=1):
    """Read a video file (.avi, .mp4, .mpg, ...) or a folder of images.

    Parameters
    ----------
    path : str
        Video file, or directory of image files (sorted by name).
    frame_range : (int, int), optional
        Keep frames [start, stop).
    step : int
        Keep every `step`-th frame.

    Returns
    -------
    frames : np.ndarray, uint8, shape (nt, ny, nx)
    meta : dict  ('fps_header', 'n_header', 'source')

    Notes
    -----
    The frame rate stored in a video header is often the *playback* rate
    (e.g. 5 fps for a 4700 fps Phantom movie). Use the camera's real frame
    rate, e.g. from the burned-in overlay text, for any velocity.
    """
    from ._detect import _require_cv2, cv2
    _require_cv2()
    start, stop = frame_range if frame_range is not None else (0, None)
    frames = []
    if os.path.isdir(path):
        names = sorted(f for f in os.listdir(path)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")))
        names = names[start:stop:step]
        for n in names:
            frames.append(cv2.imread(os.path.join(path, n), cv2.IMREAD_GRAYSCALE))
        meta = dict(fps_header=None, n_header=len(names), source=path)
    else:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"cannot open video {path}")
        meta = dict(fps_header=cap.get(cv2.CAP_PROP_FPS),
                    n_header=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), source=path)
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok or (stop is not None and i >= stop):
                break
            if i >= start and (i - start) % step == 0:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr)
            i += 1
        cap.release()
    if not frames:
        raise IOError(f"no frames read from {path}")
    return np.asarray(frames, dtype=np.uint8), meta
