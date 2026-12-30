"""Make a synthetic beating-ventricle video, so anyone can try the tool.

The video is computer-generated. It contains no patient data and says nothing
about accuracy on real echocardiograms.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_demo_video(
    path: str | Path,
    number_of_frames: int = 100,
    frames_per_beat: int = 32,
    first_ed_frame: int = 10,
    fps: float = 30.0,
    size: int = 112,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Write the video and return its true (ED frames, ES frames)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] / size
    distance = np.hypot((xx - 0.5) / 0.8, (yy - 0.52) / 1.15)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (size, size))
    if not writer.isOpened():
        raise OSError(f"OpenCV could not create {path}")
    for frame in range(number_of_frames):
        phase = 2 * np.pi * (frame - first_ed_frame) / frames_per_beat
        radius = 0.24 + 0.06 * np.cos(phase)  # largest at ED, smallest at ES
        image = np.full((size, size), 60.0)
        image[distance < radius + 0.09] = 170.0
        image[distance < radius] = 25.0
        image = cv2.GaussianBlur(image, (0, 0), size / 20)  # soft, echo-like borders
        image += random.normal(0, 5, image.shape)
        gray = np.clip(image, 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()

    half = frames_per_beat // 2
    ed = list(range(first_ed_frame, number_of_frames, frames_per_beat))
    es = list(range(first_ed_frame + half, number_of_frames, frames_per_beat))
    return ed, es
