"""Example 2: process a whole folder of videos that have no labels.

    python 02_folder_of_videos.py my_videos/

The same from the command line:
    edes-localizer run my_videos/ -o results
"""

import sys

from edes_localizer import run_videos

if len(sys.argv) != 2:
    sys.exit("Usage: python 02_folder_of_videos.py my_videos/")
folder = sys.argv[1]

# Writes results.csv and one picture per video. A broken video gets a row with
# Status = ERROR and the reason, and the rest still run.
results = run_videos([folder], "example_output/02_results")
print(results[["Video", "Status", "Peak_Frames", "Trough_Frames"]].to_string(index=False))
