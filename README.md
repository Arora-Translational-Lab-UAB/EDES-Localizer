# EDES-Localizer

[![tests](https://github.com/Arora-Translational-Lab-UAB/EDES-Localizer/actions/workflows/tests.yml/badge.svg)](https://github.com/Arora-Translational-Lab-UAB/EDES-Localizer/actions/workflows/tests.yml)
[![paper](https://img.shields.io/badge/paper-10.1093%2Fehjdh%2Fztag199-blue)](https://doi.org/10.1093/ehjdh/ztag199)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arora-Translational-Lab-UAB/EDES-Localizer/blob/main/examples/quickstart.ipynb)

Finds the end-diastolic (ED) and end-systolic (ES) frames in echocardiography videos. It works on
contrast (ultrasound-enhancing agent) and non-contrast videos, and needs no labels, no training and
no model weights.

This is the code for:

> Patel SA, Kummaragunta N, Yerabolu KR, et al. **Manual annotation-free cardiac phase localization in
> ultrasound-enhancing agent and non-contrast echocardiograms.** *European Heart Journal – Digital
> Health* 2026;7(10):ztag199. [doi:10.1093/ehjdh/ztag199](https://doi.org/10.1093/ehjdh/ztag199)

![The selected signal with its peaks and troughs, and the matching frames](docs/images/demo_result.png)

*Output for the built-in demo, which is a computer-generated video.*

## Read this first

The method returns **peaks** and **troughs**. One group is ED and the other is ES, but the method
**cannot tell you which is which**, and it can differ from video to video. Look at the saved picture:
the frame with the larger left ventricle is ED.

For research use only. This is not a medical device.

## Install

You need Python 3.10 or newer. In a terminal:

```bash
pip install https://github.com/Arora-Translational-Lab-UAB/EDES-Localizer/archive/refs/heads/main.zip
```

This also installs everything it depends on ([requirements.txt](requirements.txt)). Then check that it works:

```bash
edes-localizer demo
```

The last line should say `OK: EDES-Localizer is installed and working.`

<details>
<summary>Use a separate environment (recommended if you have other Python projects)</summary>

With conda:

```bash
conda create -n edes python=3.12
conda activate edes
```

Without conda:

```bash
python -m venv edes
source edes/bin/activate        # Windows: edes\Scripts\activate
```

Then run the `pip install` line above.
</details>

<details>
<summary>GPU or no GPU?</summary>

A GPU is optional. If PyTorch finds an NVIDIA GPU, it is used automatically. If you have no GPU and use
Linux, install the much smaller CPU version of PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
</details>

## Pick the way that suits you

| I want to… | Use |
|---|---|
| try it in the browser, nothing to install | [Colab notebook](https://colab.research.google.com/github/Arora-Translational-Lab-UAB/EDES-Localizer/blob/main/examples/quickstart.ipynb) |
| run it on my videos without writing code | [`edes-localizer run`](#run-it-on-your-videos) |
| measure the error against expert frames | [`edes-localizer evaluate`](#compare-with-expert-frames) |
| call it from my own Python code | [`localize()`](#use-it-from-python) |
| start from a working script | [Eight examples](examples/README.md), one for each way of using it |
| copy one file into my project | [`method.py`](src/edes_localizer/method.py), which has the whole method and needs nothing else from this repository |

### Run it on your videos

```bash
edes-localizer run my_echo.avi             # one video
edes-localizer run my_videos/ -o results   # every video in a folder
```

You get `results.csv` with the peak and trough frames, and one picture per video. Frame numbers start at 0.

### Compare with expert frames

Make a table (`.csv` or `.xlsx`) like [this example](examples/labels_example.csv):

| FileName | ED_Frame | ES_Frame | FPS |
|---|---|---|---|
| patient_001.avi | 12 | 28 | 30 |

```bash
edes-localizer evaluate --labels labels.csv --videos my_videos/ -o report.xlsx
```

The Excel report has one row per video, a summary sheet, and the software versions used.

### Use it from Python

```python
from edes_localizer import localize

result = localize("my_echo.avi")
print(result.peaks)    # for example [10, 42, 74, 99]
print(result.troughs)  # for example [0, 26, 58, 90]
```

## Documentation

- [Examples you can run](examples/README.md)
- [All features, options and output columns](docs/FEATURES.md), with answers to common problems
- [How the method works](docs/METHOD.md)
- [Reproduce the paper on EchoNet-Dynamic](docs/REPRODUCE_PAPER.md)
- [What changed from the earlier version](CHANGELOG.md)

## Results in the paper

Mean absolute error (MAE) on EchoNet-Dynamic, in frames:

| Videos | ED | ES |
|---|---|---|
| All usable videos (n = 10,024) | 3.25 | 3.50 |
| Test split (n = 1,276) | 3.19 | 3.50 |

In the UAB contrast cohort (n = 1,267), the mean error was −27.00 ± 152.80 ms for ED and
−14.88 ± 212.88 ms for ES.

Each error is the distance from the expert frame to the **nearest** detected frame, so the expert label is
used to pick which detected frame to score. See [How errors are measured](docs/METHOD.md#how-errors-are-measured).

## Data

No patient data is in this repository. [EchoNet-Dynamic](https://echonet.github.io/dynamic/) is available
from Stanford under its own terms. The UAB data are not public; see the data availability statement in the paper.

## Cite

Please cite the paper above. GitHub's **Cite this repository** button gives APA and BibTeX.

## License and help

Code: [MIT License](LICENSE). Questions and bug reports:
[open an issue](https://github.com/Arora-Translational-Lab-UAB/EDES-Localizer/issues). Please never attach
patient videos or identifiers to an issue.
