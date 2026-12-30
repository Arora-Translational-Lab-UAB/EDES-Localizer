# All features

- [What it can do](#what-it-can-do)
- [`edes-localizer demo`](#edes-localizer-demo)
- [`edes-localizer run`](#edes-localizer-run): videos without labels
- [`edes-localizer evaluate`](#edes-localizer-evaluate): compare with expert frames
- [`edes-localizer echonet-labels`](#edes-localizer-echonet-labels)
- [Method options](#method-options)
- [Python](#python)
- [Common problems](#common-problems)

In this software, frame numbers start at 0. In the Excel report, `EDV` and `ESV` mean the ED and ES **frame
numbers**, not volumes.

## What it can do

| Feature | How |
|---|---|
| One video, a folder, or a text list of videos | `run` |
| AVI, MP4, MOV, MKV, M4V, WMV, MPG | all commands; the video must be readable by OpenCV |
| Any frame size, frame rate or length | automatic |
| Contrast and non-contrast videos | automatic, nothing to set |
| NumPy arrays and DICOM | [Python](#python) |
| A picture of the signal and the two strongest frames | `run`, or `save_plot` in Python |
| Error against expert frames, in frames and ms | `evaluate` |
| Pick one peak and one trough without labels | `run`, or `evaluate --prediction-mode independent` |
| Labels from CSV or Excel, column names found automatically | `evaluate` |
| Frame rates and splits from EchoNet's `FileList.csv` | `evaluate --filelist ... --split ...` |
| Make EchoNet frame labels | `echonet-labels` |
| Split a large job over several computers | `evaluate --start-index ... --end-index ...` |
| Save as it goes, so a stopped job keeps its results | `evaluate --checkpoint-every ...` |
| Carry on when a video is broken, and say why | `run` and `evaluate` |
| GPU used when there is one | automatic, or `--device` |
| Timing, GPU memory and software versions recorded | `evaluate` |

`edes-localizer --help` and `edes-localizer COMMAND --help` list the options in the terminal.
`edes-localizer --version` prints the version.

## `edes-localizer demo`

Makes a synthetic beating-heart video with known ED and ES frames, runs the method, and says whether it
worked.

| Option | Meaning | Default |
|---|---|---|
| `-o`, `--output DIR` | where to save the video and picture | `edes_demo` |
| `--device NAME` | `cuda`, `cuda:0` or `cpu` | GPU if there is one |

## `edes-localizer run`

```bash
edes-localizer run echo1.avi echo2.mp4
edes-localizer run my_videos/ -o results
edes-localizer run list.txt -o results     # one video path per line; lines starting with # are skipped
```

| Option | Meaning | Default |
|---|---|---|
| `-o`, `--output DIR` | results folder | `edes_results` |
| `--fps FPS` | frame rate, if the one stored in the video is wrong | read from the video |
| `--no-plots` | write only `results.csv` | pictures are made |

The [method options](#method-options) also apply. The frame rate never changes which peaks and troughs are
detected. It only affects which pair is called strongest.

**`results.csv`**

| Column | Meaning |
|---|---|
| `Video`, `Status`, `Error` | the video, `OK` or `ERROR`, and the reason |
| `Number_Of_Frames`, `FPS` | read from the video |
| `Peak_Frames`, `Trough_Frames` | all detected frames. One group is ED, the other ES |
| `Strongest_Peak_Frame`, `Strongest_Trough_Frame` | the pair with the largest signal difference, 0.10 to 1.50 s apart when possible |
| `Selected_Component` | which of the three signals was used (1, 2 or 3) |
| `Selection_Reason` | [the rule that decided](METHOD.md#step-5-which-of-the-three-signals-is-kept) |
| `Plot` | file name of the picture |

## `edes-localizer evaluate`

```bash
edes-localizer evaluate --labels labels.csv --videos my_videos/ -o report.xlsx
```

**The label table** is `.csv` or `.xlsx`. Upper and lower case do not matter.

| Needed | Accepted column names |
|---|---|
| Video name, or full path | `FileName`, `File_Name`, `AVI_File`; or `Video_Path`, `AVI_Path`, `Path` |
| Expert ED frame | `ED_Frame`, `EDV_frame`, `EDV_frames`, `EDV`, `GT_EDV`, `Ground_Truth_EDV` |
| Expert ES frame | `ES_Frame`, `ESV_frame`, `ESV_frames`, `ESV`, `GT_ESV`, `Ground_Truth_ESV` |
| Frame rate (optional) | `FPS`, `FPS_CineRate`, `CineRate`, `Frame_Rate` |

The file extension can be left out of the video name. All your other columns are copied to the report.

| Option | Meaning | Default |
|---|---|---|
| `--labels FILE`, `--input-csv FILE` | the label table (required) | |
| `--videos DIR`, `--video-directory DIR` | the video folder; not needed if the table has full paths | |
| `-o`, `--output-excel FILE` | the report | `edes_evaluation.xlsx` |
| `--prediction-mode MODE` | `gt_guided` or `independent`, explained below | `gt_guided` |
| `--evaluation-fps FPS` | frame rate for the extra `Standardized` columns | 30 |
| `--checkpoint-every N` | save every N videos; 0 turns it off | 500 |
| `--start-index N`, `--end-index N` | process only these rows; the first row is 0 and the end row is not included | all |
| `--filelist FILE` | EchoNet's `FileList.csv`, for true frame rates | |
| `--split NAME` | `TRAIN`, `VAL` or `TEST`; needs `--filelist` | all |
| `--video-path-column`, `--file-name-column`, `--fps-column` | your column names, if not found automatically | |
| `--ed-column` or `--gt-edv-column`, `--es-column` or `--gt-esv-column` | the same, for the expert frames | |

The [method options](#method-options) also apply.

**The two prediction modes**

| Mode | How the ED and ES frames are chosen | Needs labels |
|---|---|---|
| `gt_guided` | the detected frame nearest to each expert frame. This gives the localization errors in the paper | yes |
| `independent` | the strongest peak and trough pair. The peak goes in the ED column and the trough in the ES column **by convention only**; they may be swapped | no |

**The report** has three sheets.

`Video_Results`, one row per video:

| Columns | Meaning |
|---|---|
| `Processing_Status`, `Processing_Error`, `Processing_Traceback`, `Processing_Started_UTC` | `OK` or `ERROR`, the reason, and the start time |
| `Predicted_EDV_Frame`, `Predicted_ESV_Frame` | the chosen frames |
| `Prediction_Mode`, `Prediction_Uses_Ground_Truth`, `Peak_Prominence`, `Endpoint_Padding` | the settings used |
| `Selected_PC_Zero_Based`, `PC_Selection_Reason`, `FFT_Dominance_Scores_JSON`, `Zero_Crossing_Variance_JSON` | which signal was kept (0, 1 or 2), and the scores of all three |
| `Peak_Count`, `Trough_Count`, `Candidate_Count`, `Peak_Frames_JSON`, `Trough_Frames_JSON`, `Candidate_Frames_JSON` | all detected frames |
| `GT_EDV_Frame`, `EDV_Signed_Error_Frames`, `EDV_Absolute_Error_Frames`, `EDV_Within_1_Frame`, `EDV_Within_2_Frames` | the expert ED frame and the error in frames |
| `EDV_Signed_Error_ms_Using_Input_FPS`, `EDV_Absolute_Error_ms_Using_Input_FPS` | the error in ms at the video's own frame rate, as in the paper |
| `EDV_Absolute_Error_ms_Standardized` | the error in ms with every frame counted as 33.3 ms (30 FPS). Do not compare this with the paper |
| `GT_ESV_Frame` and the other `ESV_` columns | the same for ES |
| `Independent_Pair_Amplitude_Z`, `Independent_Pair_Gap_Frames`, `Independent_Pair_Gap_ms` | `independent` mode only: the signal difference and distance of the pair |
| `Input_FPS_Provided`, `Analysis_FPS`, `FPS_Source`, `Standardized_Evaluation_FPS`, `Video_Duration_s` | frame rates and length |
| `Video_Load_Time_s`, `Total_Computation_Time_s`, `Throughput_Frames_Per_s`, `Peak_GPU_Memory_MB` | speed and memory |
| `Resolved_Video_Path`, and the columns starting with `Video_` | the file that was read, its size and frame count |
| Columns starting with `FileList_` | with `--filelist`: checks of the frame rate and frame count against EchoNet's list |
| `Device`, `GPU_Name`, `Platform`, and the columns ending in `_Version` | computer and software |

`Run_Summary` has the number of videos that worked and failed, and the mean, median, SD and IQR of the
errors and speed. `Methods_Environment` has the settings and software versions, ready for a methods section.

## `edes-localizer echonet-labels`

Makes the expert frame table from EchoNet-Dynamic's `VolumeTracings.csv`. The traced frame with the larger
area is ED. Videos without exactly two traced frames are left out.

| Option | Meaning | Default |
|---|---|---|
| `--echonet-dir DIR` | the EchoNet-Dynamic folder (required) | |
| `-o`, `--output FILE` | the table to write | `echonet_labels.csv` |

## Method options

For `run` and `evaluate`. **Leave these alone to get the published method.**

| Option | Meaning | Default |
|---|---|---|
| `--peak-prominence P`, `--prominence P` | how far a peak must stand out from the signal around it. Lower finds more frames | 0.6 |
| `--no-padding` | do not pad the two ends of the signal | padded |
| `--device NAME` | `cuda`, `cuda:0` or `cpu` | GPU if there is one |

## Python

```python
from edes_localizer import localize
from edes_localizer.plotting import save_plot

result = localize("my_echo.avi")

result.peaks, result.troughs      # detected frames
result.candidates                 # both groups together
result.signal                     # the selected signal (z-scores)
result.components                 # all three signals
result.selected_component         # 0, 1 or 2
result.selection_reason
result.strongest_pair()           # (peak, trough, details), no labels needed
result.nearest_to(ed_frame=12, es_frame=28)   # nearest detected frames to expert frames

save_plot(result, "result.png")
```

**Settings:** `localize(video, fps=None, prominence=0.6, pad=True, number_of_pcs=3, device=None)`

**Many videos:** `run_videos([...], "results")` and `process_csv("labels.csv", "report.xlsx", video_directory="videos")`
do the same as the commands.

**NumPy array:** pass an array of shape (frames, height, width), or (frames, height, width, 3) in OpenCV's
blue-green-red order. Give the frame rate too.

```python
result = localize(array, fps=50)
```

**DICOM:** install the reader with `pip install "pydicom>=3.0.1" pylibjpeg pylibjpeg-libjpeg`, then:

```python
import numpy as np
import pydicom
from edes_localizer import localize

ds = pydicom.dcmread("echo.dcm")
frames = pydicom.pixels.pixel_array(ds)      # (frames, height, width[, 3])
if frames.ndim == 4:
    frames = frames[..., ::-1]               # RGB -> BGR
fps = float(ds.get("CineRate") or 1000 / float(ds.FrameTime))
result = localize(np.ascontiguousarray(frames), fps=fps)
```

The paper used video files, so DICOM input has not been validated there.

## Common problems

**`edes-localizer: command not found`** Use `python -m edes_localizer` instead, for example
`python -m edes_localizer demo`. If that fails too, the environment you installed into is not active.

**`OpenCV could not open video`** The file is damaged or in a format OpenCV cannot read. Convert it:
`ffmpeg -i input.wmv -c:v mjpeg -q:v 2 output.avi`.

**The first or last frame is always in the list.** This is expected; see
[why the ends are padded](METHOD.md#step-6-why-the-ends-are-padded).

**ED and ES look swapped.** Also expected; see [what the method does not do](METHOD.md#what-the-method-does-not-do).

**The errors in ms look wrong.** Check `FPS_Source` in the report. If it says
`OpenCV_video_metadata_fallback`, the frame rate came from the video file, which is sometimes wrong. Add an
`FPS` column to your table.

**Out of GPU memory.** Add `--device cpu`.
