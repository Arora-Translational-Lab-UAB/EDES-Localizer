# Changelog

## 1.0.0

Rewritten to match the published paper
([doi:10.1093/ehjdh/ztag199](https://doi.org/10.1093/ehjdh/ztag199)).

### The method, compared with 0.1.0

| | 0.1.0 (conference abstract) | 1.0.0 (published paper) |
|---|---|---|
| Cropping | YOLO, fixed box or full frame | none, full frame |
| Before the SVD | robust PCA | nothing, SVD on the original frames |
| Choosing the signal | zero-crossing variance, then FFT | the same |
| Peaks and troughs | prominence 0.6, padded ends | the same |

### New

- `pip install` brings in every dependency. No YOLO, no model weights.
- Commands: `edes-localizer demo`, `run`, `evaluate` and `echonet-labels`.
- `localize()` for Python, a Colab notebook, and a single file to copy (`method.py`).
- Eight example scripts that run without any data of your own.
- A picture for each video, and an Excel report with summary and software versions.
- Videos that fail are listed with the reason. 0.1.0 left them out without a message.
- Reads MP4, MOV and other formats as well as AVI.
- Stops if EchoNet's `FileList.csv` is used as frame labels, because its `EDV` and `ESV` are volumes.
- Automatic tests on Linux, Windows and macOS.

### Removed

- Robust PCA, YOLO cropping and `weights/UAB.pt`. The published method does not use them.
- The `edvesv` package and `scripts/run_edvesv.py`, replaced by the commands above.

To get the old code, choose the tag `v0.1.0` on the repository page.

## 0.1.0

Code for the American Heart Association conference abstract
([doi:10.1161/circ.152.suppl_3.4373195](https://www.ahajournals.org/doi/10.1161/circ.152.suppl_3.4373195)).
