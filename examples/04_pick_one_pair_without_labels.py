"""Example 4: pick one ED and one ES frame when you have no expert labels.

    python 04_pick_one_pair_without_labels.py                             # demo video
    python 04_pick_one_pair_without_labels.py my_echo.avi                 # step 1
    python 04_pick_one_pair_without_labels.py my_echo.avi --peak-is ES    # step 2

Step 1 finds the strongest peak and trough and saves a picture of both frames.
Look at it: the frame with the larger left ventricle is ED. In step 2 you tell
the script what the peak was, and it names every detected frame.
"""

import argparse

from edes_localizer import localize
from edes_localizer.demo import make_demo_video
from edes_localizer.method import load_video_frames
from edes_localizer.plotting import save_plot

parser = argparse.ArgumentParser()
parser.add_argument("video", nargs="?")
parser.add_argument("--peak-is", choices=["ED", "ES"])
args = parser.parse_args()

video = args.video
if video is None:
    video = "example_output/demo.avi"
    make_demo_video(video)
    args.peak_is = args.peak_is or "ED"  # known, because we made this video

result = localize(video)
peak, trough, details = result.strongest_pair()
print(f"Strongest pair: peak at frame {peak}, trough at frame {trough}")
print(f"They are {details['Independent_Pair_Gap_ms']:.0f} ms apart")

frames, _ = load_video_frames(video)
picture = save_plot(result, "example_output/04_pair.png", frames=frames, title=video)

if args.peak_is is None:
    print(f"Open {picture} and see which frame has the larger left ventricle (ED).")
    print("Then run this again with --peak-is ED or --peak-is ES.")
else:
    peaks_are_ed = args.peak_is == "ED"
    print("ED frame:", peak if peaks_are_ed else trough)
    print("ES frame:", trough if peaks_are_ed else peak)
    print("All ED-associated frames:", result.peaks if peaks_are_ed else result.troughs)
    print("All ES-associated frames:", result.troughs if peaks_are_ed else result.peaks)
