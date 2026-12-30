# Examples

Every script runs as it is. Without a file name it makes a synthetic demo video, so you can try it before
using your own data. Results go to a folder called `example_output`.

First [install the package](../README.md#install) and download the examples: on the repository page, click
**Code**, then **Download ZIP**. Unzip it, open a terminal in the `examples` folder, and run for example:

```bash
python 01_one_video.py
python 01_one_video.py my_echo.avi
```

| Example | What it shows |
|---|---|
| [quickstart.ipynb](quickstart.ipynb) | The basics in a notebook. [Open it in Colab](https://colab.research.google.com/github/Arora-Translational-Lab-UAB/EDES-Localizer/blob/main/examples/quickstart.ipynb) |
| [01_one_video.py](01_one_video.py) | One video: detected frames and a picture |
| [02_folder_of_videos.py](02_folder_of_videos.py) | A whole folder of videos without labels |
| [03_compare_with_experts.py](03_compare_with_experts.py) | Error against expert frames, as in the paper (`gt_guided`) |
| [04_pick_one_pair_without_labels.py](04_pick_one_pair_without_labels.py) | One ED and one ES frame without labels (`independent`), and how to tell which is ED |
| [05_change_the_settings.py](05_change_the_settings.py) | The effect of prominence and padding |
| [06_numpy_array.py](06_numpy_array.py) | Frames already in memory |
| [07_dicom.py](07_dicom.py) | DICOM files. Needs `pip install "pydicom>=3.0.1" pylibjpeg pylibjpeg-libjpeg` |
| [08_compare_methods.py](08_compare_methods.py) | SVD (published) next to LLE, Isomap, ROI brightness, global brightness and motion. Needs `pip install scikit-learn` |
| [labels_example.csv](labels_example.csv) | A label table to copy for example 3 |

## The same without Python code

```bash
edes-localizer demo                                                      # check the installation
edes-localizer run my_echo.avi                                           # one video
edes-localizer run my_videos/ -o results                                 # a folder
edes-localizer run my_videos/ --no-plots                                 # the table only
edes-localizer evaluate --labels labels.csv --videos my_videos/          # compare with experts
edes-localizer evaluate --labels labels.csv --videos my_videos/ --prediction-mode independent
edes-localizer evaluate --labels labels.csv --videos my_videos/ --no-padding
edes-localizer evaluate --labels labels.csv --videos my_videos/ --peak-prominence 0.5
edes-localizer evaluate --labels labels.csv --videos my_videos/ --start-index 0 --end-index 500
```

For EchoNet-Dynamic, see [Reproduce the paper](../docs/REPRODUCE_PAPER.md).

## Copy one file instead of installing

Copy [`method.py`](../src/edes_localizer/method.py) next to your script and install what it needs with
`pip install numpy scipy opencv-python-headless torch`. Then:

```python
from method import localize

result = localize("my_echo.avi")
print(result.peaks, result.troughs)
```
