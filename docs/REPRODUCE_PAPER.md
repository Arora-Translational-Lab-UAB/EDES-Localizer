# Reproduce the paper on EchoNet-Dynamic

You need the EchoNet-Dynamic dataset from [Stanford](https://echonet.github.io/dynamic/). Unzip it, so that
the folder contains `Videos/`, `FileList.csv` and `VolumeTracings.csv`.

**1. Make the expert ED/ES frame labels**

```bash
edes-localizer echonet-labels --echonet-dir EchoNet-Dynamic -o echonet_labels.csv
```

Each video has two traced frames. The one with the larger traced area is labelled ED.

> Do not use `FileList.csv` as the label table. Its `EDV` and `ESV` columns are volumes in mL, not frame
> numbers. The program stops with an explanation if you try.

**2. Run the published method**

```bash
edes-localizer evaluate --labels echonet_labels.csv --videos EchoNet-Dynamic/Videos \
    --filelist EchoNet-Dynamic/FileList.csv -o echonet_all.xlsx
```

`--filelist` matters: it supplies each video's true frame rate, which the errors in ms depend on.

**3. Compare the `Run_Summary` sheet with the paper**

| Row in `Run_Summary` | Paper, all 10,024 videos |
|---|---|
| `EDV_Absolute_Error_Frames_Mean` | 3.25 |
| `ESV_Absolute_Error_Frames_Mean` | 3.50 |
| `EDV_Signed_Error_ms_Using_Input_FPS_Mean` and `_SD` | −19.56 ± 102.51 |
| `ESV_Signed_Error_ms_Using_Input_FPS_Mean` and `_SD` | 21.18 ± 158.29 |

## The other analyses

| Analysis | Add to the command in step 2 | Paper |
|---|---|---|
| Test split (n = 1,276) | `--split TEST` | MAE 3.19 (ED), 3.50 (ES) frames |
| No padding | `--no-padding` | 8.98 ± 148.96 ms (ED), 52.52 ± 214.51 ms (ES) |
| Prominence sweep | `--peak-prominence 0.1`, then 0.2, up to 0.9 | Supplementary Figure S2 |

Give each run its own `-o` file name, or it will replace the last one.

[Example 8](../examples/08_compare_methods.py) shows how the baseline methods work on one video, but it is not
the script behind the paper's baseline tables. The ejection-fraction model is not part of this package. The
UAB cohort is not public.
