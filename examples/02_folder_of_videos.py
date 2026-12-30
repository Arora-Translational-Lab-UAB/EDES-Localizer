"""Example 2: process a whole folder of videos that have no labels.

    python 02_folder_of_videos.py                # uses made-up demo videos
    python 02_folder_of_videos.py my_videos/     # uses your folder

The same from the command line:
    edes-localizer run my_videos/ -o results
"""

import sys

from edes_localizer import run_videos
from edes_localizer.demo import make_demo_video

if len(sys.argv) > 1:
    folder = sys.argv[1]
else:
    folder = "example_output/02_videos"
    make_demo_video(f"{folder}/patient_a.avi", seed=1)
    make_demo_video(f"{folder}/patient_b.avi", frames_per_beat=24, seed=2)

# Writes results.csv and one picture per video. A broken video gets a row with
# Status = ERROR and the reason, and the rest still run.
results = run_videos([folder], "example_output/02_results")
print(results[["Video", "Status", "Peak_Frames", "Trough_Frames"]].to_string(index=False))
