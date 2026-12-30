"""Run every example script exactly as a new user would, with no arguments."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"
EXTRA = {"07_dicom.py": "pydicom", "08_compare_methods.py": "sklearn"}


def _run(script, folder, *arguments):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(
        [sys.executable, str(EXAMPLES / script), *arguments],
        cwd=folder, capture_output=True, text=True, encoding="utf-8", env=env,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.mark.parametrize("script", sorted(p.name for p in EXAMPLES.glob("*.py")))
def test_example_runs(script, tmp_path):
    if script in EXTRA:
        pytest.importorskip(EXTRA[script])
    _run(script, tmp_path)


def test_every_example_is_listed():
    text = (EXAMPLES / "README.md").read_text("utf-8")
    for path in EXAMPLES.iterdir():
        if path.suffix in {".py", ".ipynb", ".csv"}:
            assert f"({path.name})" in text, f"{path.name} is missing from examples/README.md"


def test_comparison_finds_the_known_frames_with_the_published_method(tmp_path):
    pytest.importorskip("sklearn")
    output = _run("08_compare_methods.py", tmp_path)
    rows = {line[:18].strip(): line[18:].split()[:3] for line in output.splitlines()}
    assert abs(int(rows["SVD (published)"][1])) <= 1
    assert abs(int(rows["SVD (published)"][2])) <= 1
    assert {"LLE", "Isomap", "ROI brightness", "Global brightness", "Motion"} <= set(rows)

    raw = _run("08_compare_methods.py", tmp_path, "--raw")
    counts = {line[:18].strip(): line[18:].split()[0] for line in raw.splitlines() if line[18:].split()}
    assert counts["ROI brightness"] == counts["Global brightness"] == counts["Motion"] == "2"


def test_naming_the_peak_swaps_ed_and_es(tmp_path):
    ed = _run("04_pick_one_pair_without_labels.py", tmp_path, "--peak-is", "ED")
    es = _run("04_pick_one_pair_without_labels.py", tmp_path, "--peak-is", "ES")
    frame = {name: text.split(f"{key} frame: ")[1].split()[0]
             for name, text, key in [("a", ed, "ED"), ("b", es, "ES")]}
    assert frame["a"] == frame["b"]
