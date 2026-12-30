"""Build ED/ES frame labels from the public EchoNet-Dynamic files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .batch import normalize_echonet_filename


def _traced_area(rows: pd.DataFrame) -> float:
    """Area of one left-ventricle tracing (shoelace formula).

    The first row of a tracing is the long axis; the others are the short-axis
    chords whose two ends lie on the ventricle border.
    """
    chords = rows.iloc[1:]
    x = np.concatenate((chords["X1"].to_numpy(), chords["X2"].to_numpy()[::-1]))
    y = np.concatenate((chords["Y1"].to_numpy(), chords["Y2"].to_numpy()[::-1]))
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def echonet_labels(echonet_dir: str | Path) -> pd.DataFrame:
    """Read VolumeTracings.csv and return FileName, ED_Frame and ES_Frame.

    Each video has two traced frames. The one with the larger traced area is ED.
    Videos without two traced frames are left out.
    """
    tracings = pd.read_csv(Path(echonet_dir) / "VolumeTracings.csv")
    missing = [c for c in ["FileName", "X1", "Y1", "X2", "Y2", "Frame"] if c not in tracings]
    if missing:
        raise KeyError(f"VolumeTracings.csv is missing columns: {missing}")

    rows = []
    for name, video in tracings.groupby("FileName", sort=True):
        areas = {int(frame): _traced_area(rows_) for frame, rows_ in video.groupby("Frame")}
        if len(areas) != 2:
            continue
        rows.append({
            "FileName": normalize_echonet_filename(name),
            "ED_Frame": max(areas, key=areas.get),
            "ES_Frame": min(areas, key=areas.get),
        })
    return pd.DataFrame(rows, columns=["FileName", "ED_Frame", "ES_Frame"])
