"""Example 6: use frames you already have in memory.

    python 06_numpy_array.py my_frames.npy 50     # a saved array and its frame rate
"""

import sys

import numpy as np

from edes_localizer import localize

if len(sys.argv) != 3:
    sys.exit("Usage: python 06_numpy_array.py my_frames.npy frame_rate")
frames, fps = np.load(sys.argv[1]), float(sys.argv[2])

# Shape: (frames, height, width), or (frames, height, width, 3) in OpenCV's
# blue-green-red order. If your colors are red-green-blue, use frames[..., ::-1].
print("Array shape:  ", frames.shape)

result = localize(frames, fps=fps)
print("Peak frames:  ", result.peaks)
print("Trough frames:", result.troughs)
print("Peak times:   ", [f"{frame / result.fps:.2f} s" for frame in result.peaks])
