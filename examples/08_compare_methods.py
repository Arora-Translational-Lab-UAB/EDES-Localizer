"""Example 8: compare the published method with the five baselines in the paper.

    pip install scikit-learn        # for LLE and Isomap

    python 08_compare_methods.py                                  # demo video
    python 08_compare_methods.py my_echo.avi --ed 12 --es 28      # your video and expert frames
    python 08_compare_methods.py my_echo.avi --roi 24 14 88 94    # choose the cavity box

Methods:
    SVD                the published method
    LLE, Isomap        replace the SVD step; every later step is the same
    ROI brightness     mean brightness inside a fixed box over the LV cavity
    Global brightness  mean brightness of the whole frame
    Motion             mean absolute difference between neighboring frames

The baselines are written from their description in the paper, to show how each
one works. They are not the scripts that produced the paper's tables, and one
video cannot tell you which method is better.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from scipy.stats import zscore

from edes_localizer import localize
from edes_localizer.demo import make_demo_video
from edes_localizer.method import (
    _choose_distinct_gt_guided,
    _to_gray,
    choose_pc,
    detect_peaks_and_troughs,
    load_video_frames,
)

PROMINENCE = 0.6
NEIGHBORS = 10

# The cavity boxes in the paper, by frame size (width, height): x1, y1, x2, y2.
PAPER_ROI = {(112, 112): (24, 14, 88, 94), (800, 600): (200, 70, 430, 360)}


def roi_brightness(gray, box):
    x1, y1, x2, y2 = box
    return gray[:, y1:y2, x1:x2].mean(axis=(1, 2))


def global_brightness(gray):
    return gray.mean(axis=(1, 2))


def motion(gray):
    """One value fewer than there are frames: value 0 is frame 1 minus frame 0."""
    return np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))


def embedding(gray, model):
    """LLE or Isomap in place of the SVD, then the same z-score and signal choice."""
    components = model.fit_transform(gray.reshape(len(gray), -1).astype(np.float32))
    signals = [np.nan_to_num(zscore(components[:, i])) for i in range(components.shape[1])]
    best, *_ = choose_pc(signals, torch.device("cpu"))
    return signals[best]


def main():
    parser = argparse.ArgumentParser(description="Compare methods on one video.")
    parser.add_argument("video", nargs="?")
    parser.add_argument("--ed", type=int, help="expert ED frame")
    parser.add_argument("--es", type=int, help="expert ES frame")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument(
        "--raw", action="store_true",
        help="do not z-score the brightness and motion signals (pixel values are 0 to 1)",
    )
    args = parser.parse_args()

    if args.video is None:
        args.video = "example_output/demo.avi"
        ed, es = make_demo_video(args.video)
        args.ed, args.es = ed[1], es[1]

    frames, _ = load_video_frames(args.video)
    gray = _to_gray(frames)
    height, width = gray.shape[1:]

    # name -> (signal, frame number of the signal's first value)
    signals = {"SVD (published)": (localize(frames, prominence=PROMINENCE).signal, 0)}

    try:
        from sklearn.manifold import Isomap, LocallyLinearEmbedding
    except ImportError:
        print("LLE and Isomap skipped. To include them: pip install scikit-learn")
    else:
        lle = LocallyLinearEmbedding(n_neighbors=NEIGHBORS, n_components=3, random_state=0)
        signals["LLE"] = (embedding(gray, lle), 0)
        signals["Isomap"] = (embedding(gray, Isomap(n_neighbors=NEIGHBORS, n_components=3)), 0)

    # Pixel values from 0 to 1. This only matters with --raw: a prominence of 0.6 is
    # then larger than any beat, so only the highest and lowest points are detected.
    scaled = gray.astype(np.float32) / 255
    simple = {"Global brightness": (global_brightness(scaled), 0), "Motion": (motion(scaled), 1)}
    box = args.roi or PAPER_ROI.get((width, height))
    if box:
        simple = {"ROI brightness": (roi_brightness(scaled, box), 0), **simple}
    else:
        print(f"ROI brightness skipped: no box for {width} x {height} frames. Use --roi X1 Y1 X2 Y2")
    for name, (signal, first) in simple.items():
        signals[name] = (signal if args.raw else np.nan_to_num(zscore(signal)), first)

    have_labels = args.ed is not None and args.es is not None
    print(f"{'Method':<18} {'Count':>5}" + (f" {'ED error':>9} {'ES error':>9}" if have_labels else "")
          + "  Detected frames")

    fig = Figure(figsize=(8, 1.45 * len(signals) + 0.6), layout="constrained")
    axes = fig.subplots(len(signals), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (name, (signal, first)) in zip(axes, signals.items()):
        peaks, troughs = detect_peaks_and_troughs(signal, PROMINENCE)
        candidates = sorted(first + i for i in set(peaks + troughs))
        errors = ""
        if have_labels and candidates:
            near_ed, near_es = _choose_distinct_gt_guided(candidates, args.ed, args.es)
            errors = f" {near_ed - args.ed:>+9d} {near_es - args.es:>+9d}"
        elif have_labels:
            errors = f" {'none':>9} {'none':>9}"
        print(f"{name:<18} {len(candidates):>5}{errors}  {candidates}")

        x = first + np.arange(len(signal))
        ax.plot(x, signal, color="#4D4D4D", linewidth=1.3, zorder=1)
        ax.scatter(x[peaks], signal[peaks], marker="^", s=34, color="#B4530A", zorder=3, label="Peak")
        ax.scatter(x[troughs], signal[troughs], marker="v", s=34, color="#1F5FA8", zorder=3, label="Trough")
        if have_labels:
            ax.axvline(args.ed, color="black", linestyle="--", linewidth=1, zorder=0, label="Expert ED")
            ax.axvline(args.es, color="black", linestyle=":", linewidth=1.4, zorder=0, label="Expert ES")
        ax.set_title(f"{name}: {len(candidates)} detected frames", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.02, y=0.15)
    axes[-1].set_xlabel("Frame")
    fig.supylabel("Signal (ROI, global and motion not z-scored)" if args.raw else "Signal (z-score)", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)

    picture = Path("example_output/08_compare_methods.png")
    picture.parent.mkdir(exist_ok=True)
    fig.savefig(picture, dpi=150)
    if have_labels:
        print("Errors are in frames, to the nearest detected frame. Read them together with Count:")
        print("a method that detects many frames gets a small error by chance.")
    print("Picture saved:", picture)


if __name__ == "__main__":
    main()
