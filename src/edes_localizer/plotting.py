"""Draw the selected signal, its peaks and troughs, and the frames themselves."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .method import Localization, _to_gray

PEAK = "#B4530A"
TROUGH = "#1F5FA8"
LINE = "#4D4D4D"


def make_figure(
    result: Localization,
    frames: Optional[np.ndarray] = None,
    title: Optional[str] = None,
    ed_frame: Optional[int] = None,
    es_frame: Optional[int] = None,
):
    """Return a matplotlib figure.

    With ``frames``, the strongest peak and trough frames are shown beside the
    signal, so you can see which one has the larger ventricle (ED).
    """
    from matplotlib.figure import Figure

    show_frames = frames is not None and bool(result.peaks) and bool(result.troughs)
    fig = Figure(figsize=(10, 3.4) if show_frames else (7, 3.4), layout="constrained")
    if show_frames:
        grid = fig.add_gridspec(1, 3, width_ratios=[2.6, 1, 1])
        ax = fig.add_subplot(grid[0])
    else:
        ax = fig.add_subplot()

    ax.plot(result.signal, color=LINE, linewidth=1.3, zorder=1)
    ax.scatter(
        result.peaks, result.signal[result.peaks],
        marker="^", s=46, color=PEAK, zorder=3, label="Peak",
    )
    ax.scatter(
        result.troughs, result.signal[result.troughs],
        marker="v", s=46, color=TROUGH, zorder=3, label="Trough",
    )
    if ed_frame is not None:
        ax.axvline(ed_frame, color="black", linestyle="--", linewidth=1, zorder=0, label="Expert ED")
    if es_frame is not None:
        ax.axvline(es_frame, color="black", linestyle=":", linewidth=1.4, zorder=0, label="Expert ES")
    ax.margins(x=0.03, y=0.08)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Selected component (z-score)")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=4, frameon=False)

    if show_frames:
        gray = _to_gray(frames)
        peak, trough, _ = result.strongest_pair()
        for column, (name, frame, color) in enumerate(
            [("Peak", peak, PEAK), ("Trough", trough, TROUGH)], start=1
        ):
            image = fig.add_subplot(grid[column])
            image.imshow(gray[frame], cmap="gray", vmin=0, vmax=255)
            image.set_title(f"{name}: frame {frame}", fontsize=11, color=color)
            image.set_xticks([])
            image.set_yticks([])
    return fig


def save_plot(result: Localization, path: str | Path, **kwargs) -> Path:
    """Save :func:`make_figure` as a picture and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_figure(result, **kwargs).savefig(path, dpi=150, bbox_inches="tight")
    return path
