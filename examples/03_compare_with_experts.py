"""Example 3: measure the error against expert ED and ES frames, as in the paper.

Each expert frame is compared with the nearest detected frame ("gt_guided").

    python 03_compare_with_experts.py labels.csv my_videos/

labels_example.csv shows what the label table looks like.

The same from the command line:
    edes-localizer evaluate --labels labels.csv --videos my_videos/ -o report.xlsx
"""

import sys

from edes_localizer import process_csv
from edes_localizer.batch import summarize

if len(sys.argv) != 3:
    sys.exit("Usage: python 03_compare_with_experts.py labels.csv my_videos/")
labels, folder = sys.argv[1:]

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
