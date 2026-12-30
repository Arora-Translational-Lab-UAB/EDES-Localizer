"""Run every example script the way a user would, on synthetic test videos."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edes_localizer.method import load_video_frames
from synthetic import make_test_video

EXAMPLES = Path(__file__).parents[1] / "examples"
SCRIPTS = sorted(p.name for p in EXAMPLES.glob("*.py"))


def _run(script, folder, *arguments):
    return subprocess.run(
        [sys.executable, str(EXAMPLES / script), *map(str, arguments)],
        cwd=folder, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def _output(script, folder, *arguments):
    out = _run(script, folder, *arguments)
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("examples")
    video = root / "videos" / "echo.avi"
    ed, es = make_test_video(video)
    pd.DataFrame({"FileName": ["echo.avi"], "ED_Frame": [ed[1]], "ES_Frame": [es[1]]}).to_csv(
        root / "labels.csv", index=False
    )
    np.save(root / "frames.npy", load_video_frames(video)[0])
    return root, video, ed[1], es[1]


def test_scripts_run(data, tmp_path):
    root, video, ed, es = data
    _output("01_one_video.py", tmp_path, video)
    _output("02_folder_of_videos.py", tmp_path, video.parent)
    report = _output("03_compare_with_experts.py", tmp_path, root / "labels.csv", video.parent)
    assert "1 of 1" in report
    assert "<- published" in _output("05_change_the_settings.py", tmp_path, video)
    _output("06_numpy_array.py", tmp_path, root / "frames.npy", 30)


def test_naming_the_peak_swaps_ed_and_es(data, tmp_path):
    script, video = "04_pick_one_pair_without_labels.py", data[1]
    assert "--peak-is ED" in _output(script, tmp_path, video)
    if_ed = _output(script, tmp_path, video, "--peak-is", "ED")
    if_es = _output(script, tmp_path, video, "--peak-is", "ES")
    assert if_ed.split("ED frame: ")[1].split()[0] == if_es.split("ES frame: ")[1].split()[0]


def test_dicom(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    assert "Peak frames" in _output("07_dicom.py", tmp_path, pydicom.examples.get_path("ybr_color"))


def test_method_comparison(data, tmp_path):
    pytest.importorskip("sklearn")
    _, video, ed, es = data
    output = _output("08_compare_methods.py", tmp_path, video, "--ed", ed, "--es", es)
    rows = {line[:18].strip(): line[18:].split()[:3] for line in output.splitlines()}
    assert abs(int(rows["SVD (published)"][1])) <= 1
    assert abs(int(rows["SVD (published)"][2])) <= 1
    assert {"LLE", "Isomap", "ROI brightness", "Global brightness", "Motion"} <= set(rows)

    raw = _output("08_compare_methods.py", tmp_path, video, "--raw")
    counts = {line[:18].strip(): line[18:].split()[0] for line in raw.splitlines() if line[18:].split()}
    assert counts["ROI brightness"] == counts["Global brightness"] == counts["Motion"] == "2"


@pytest.mark.parametrize("script", SCRIPTS)
def test_no_file_name_gives_a_usage_message(script, tmp_path):
    pytest.importorskip("pydicom")
    out = _run(script, tmp_path)
    assert out.returncode != 0
    assert "usage" in out.stderr.lower()
    assert "Traceback" not in out.stderr


def test_every_example_is_listed():
    text = (EXAMPLES / "README.md").read_text("utf-8")
    for path in EXAMPLES.iterdir():
        if path.suffix in {".py", ".ipynb", ".csv"}:
            assert f"({path.name})" in text, f"{path.name} is missing from examples/README.md"
