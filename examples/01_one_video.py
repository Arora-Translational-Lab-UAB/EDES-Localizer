"""Example 1: find the candidate ED and ES frames in one video.

    python 01_one_video.py                 # uses a made-up demo video
    python 01_one_video.py my_echo.avi     # uses your video
"""

import sys

from edes_localizer import localize
from edes_localizer.demo import make_demo_video
from edes_localizer.method import load_video_frames
from edes_localizer.plotting import save_plot

if len(sys.argv) > 1:
    video = sys.argv[1]
else:
    video = "example_output/demo.avi"
    make_demo_video(video)

result = localize(video)  # the published settings

print("Peak frames:  ", result.peaks)
print("Trough frames:", result.troughs)
print("Signal used:   component", result.selected_component + 1, "-", result.selection_reason)

# One group is ED and the other is ES. Open the picture to see which is which:
# the frame with the larger left ventricle is ED.
frames, _ = load_video_frames(video)
picture = save_plot(result, "example_output/01_one_video.png", frames=frames, title=video)
print("Picture saved: ", picture)
