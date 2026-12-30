"""Example 5: see what the prominence and padding settings do.

    python 05_change_the_settings.py
    python 05_change_the_settings.py my_echo.avi

The published settings are prominence 0.6 with padding. The others are the
sensitivity analyses in the paper.
"""

import sys

from edes_localizer import localize
from edes_localizer.demo import make_demo_video

if len(sys.argv) > 1:
    video = sys.argv[1]
else:
    video = "example_output/demo.avi"
    make_demo_video(video)
    print("The demo signal is so clean that prominence makes no difference here.")
    print("Try a real echo to see its effect.")
    print()

print("Prominence  Padding  Count  Detected frames")
for pad in (True, False):
    for prominence in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        result = localize(video, prominence=prominence, pad=pad)
        note = "  <- published" if pad and prominence == 0.6 else ""
        print(
            f"{prominence:<10}  {'yes' if pad else 'no':<7}  {len(result.candidates):<5}  "
            f"{result.candidates}{note}"
        )
