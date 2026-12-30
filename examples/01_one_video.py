"""Example 1: find the candidate ED and ES frames in one video.

    python 01_one_video.py my_echo.avi
"""

import sys

from edes_localizer import localize
from edes_localizer.method import load_video_frames
from edes_localizer.plotting import save_plot

if len(sys.argv) != 2:
    sys.exit("Usage: python 01_one_video.py my_echo.avi")
video = sys.argv[1]

result = localize(video)  # the published settings

print("Peak frames:  ", result.peaks)
print("Trough frames:", result.troughs)
print("Signal used:   component", result.selected_component + 1, "-", result.selection_reason)

# One group is ED and the other is ES. Open the picture to see which is which:
# the frame with the larger left ventricle is ED.
frames, _ = load_video_frames(video)
picture = save_plot(result, "example_output/01_one_video.png", frames=frames, title=video)
print("Picture saved: ", picture)
