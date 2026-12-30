"""Example 5: see what the prominence and padding settings do.

    python 05_change_the_settings.py my_echo.avi

The published settings are prominence 0.6 with padding. The others are the
sensitivity analyses in the paper.
"""

import sys

from edes_localizer import localize

if len(sys.argv) != 2:
    sys.exit("Usage: python 05_change_the_settings.py my_echo.avi")
video = sys.argv[1]

print("Prominence  Padding  Count  Detected frames")
for pad in (True, False):
    for prominence in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        result = localize(video, prominence=prominence, pad=pad)
        note = "  <- published" if pad and prominence == 0.6 else ""
        print(
            f"{prominence:<10}  {'yes' if pad else 'no':<7}  {len(result.candidates):<5}  "
            f"{result.candidates}{note}"
        )
