"""Example 7: read a DICOM file.

    pip install "pydicom>=3.0.1" pylibjpeg pylibjpeg-libjpeg

    python 07_dicom.py                # a small ultrasound sample that comes with pydicom
    python 07_dicom.py my_echo.dcm    # your file

The paper used video files, so DICOM input has not been validated there.
"""

import sys

import numpy as np
import pydicom

from edes_localizer import localize

path = sys.argv[1] if len(sys.argv) > 1 else pydicom.examples.get_path("ybr_color")

ds = pydicom.dcmread(path)
frames = pydicom.pixels.pixel_array(ds)  # (frames, height, width) or (frames, height, width, 3)
if frames.ndim == 4:
    frames = frames[..., ::-1]  # RGB -> BGR
fps = float(ds.get("CineRate") or 1000 / float(ds.FrameTime))

result = localize(np.ascontiguousarray(frames), fps=fps)
print("Array shape:  ", frames.shape, "at", round(fps, 1), "frames per second")
print("Peak frames:  ", result.peaks)
print("Trough frames:", result.troughs)
