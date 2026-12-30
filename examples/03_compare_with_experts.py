"""Example 3: measure the error against expert ED and ES frames, as in the paper.

Each expert frame is compared with the nearest detected frame ("gt_guided").

    python 03_compare_with_experts.py                          # made-up demo videos
    python 03_compare_with_experts.py labels.csv my_videos/    # your labels and videos

The same from the command line:
    edes-localizer evaluate --labels labels.csv --videos my_videos/ -o report.xlsx
"""

import sys

import pandas as pd

from edes_localizer import process_csv
from edes_localizer.batch import summarize
from edes_localizer.demo import make_demo_video

if len(sys.argv) > 2:
    labels, folder = sys.argv[1:3]
else:
    folder = "example_output/03_videos"
    rows = []
    for i in range(3):
        ed, es = make_demo_video(f"{folder}/patient_{i}.avi", first_ed_frame=8 + 2 * i, seed=i)
        rows.append({"FileName": f"patient_{i}.avi", "ED_Frame": ed[1], "ES_Frame": es[1], "FPS": 30})
    labels = "example_output/03_labels.csv"
    pd.DataFrame(rows).to_csv(labels, index=False)

report = "example_output/03_report.xlsx"
results = process_csv(labels, report, video_directory=folder)

# Always look at the number of detected frames next to the error: detecting
# more frames makes the nearest one closer by chance.
summary = summarize(results).set_index("Metric")["Value"]
print()
print("Videos that worked:       ", int(summary["Videos_Successful"]), "of", int(summary["Videos_Total"]))
print("Mean absolute error, ED:  ", round(summary["EDV_Absolute_Error_Frames_Mean"], 2), "frames")
print("Mean absolute error, ES:  ", round(summary["ESV_Absolute_Error_Frames_Mean"], 2), "frames")
print("Detected frames per video:", round(summary["Candidate_Count_Mean"], 1))
