import shutil
import subprocess
import sys

import numpy as np
import pytest

from edes_localizer import localize, method
from synthetic import make_test_video


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "beating.avi"
    ed, es = make_test_video(path)
    return path, ed, es


def test_finds_every_true_frame(video):
    path, ed, es = video
    candidates = localize(path).candidates
    for truth in ed + es:
        assert min(abs(c - truth) for c in candidates) <= 1


def test_ed_and_es_fall_in_opposite_groups(video):
    path, ed, es = video
    result = localize(path)
    ed_group = result.peaks if min(abs(p - ed[1]) for p in result.peaks) <= 1 else result.troughs
    es_group = result.troughs if ed_group is result.peaks else result.peaks
    assert all(min(abs(c - t) for c in ed_group) <= 1 for t in ed)
    assert all(min(abs(c - t) for c in es_group) <= 1 for t in es)


def test_defaults_are_the_published_settings(video):
    result = localize(video[0])
    assert result.prominence == 0.6
    assert result.padded is True
    assert len(result.components) == 3


def test_padding_makes_the_end_frames_eligible():
    signal = np.array([2.0, 0.0, 1.5, -1.0, 0.0])
    assert method.detect_peaks_and_troughs(signal, 0.6) == ([0, 2, 4], [1, 3])
    assert method.detect_peaks_and_troughs(signal, 0.6, pad=False) == ([2], [1, 3])


def test_flipping_the_sign_swaps_peaks_and_troughs():
    signal = np.sin(np.linspace(0, 20, 90))
    peaks, troughs = method.detect_peaks_and_troughs(signal)
    assert method.detect_peaks_and_troughs(-signal) == (troughs, peaks)


def test_component_rule_prefers_lowest_zero_crossing_variance():
    import torch

    t = np.arange(120)
    regular = np.sin(2 * np.pi * t / 30 + 0.4)
    noise = np.random.default_rng(0).normal(size=120)
    best, _, scores, reason = method.choose_pc([noise, regular, noise[::-1].copy()], torch.device("cpu"))
    assert best == 1
    assert reason == "minimum_ZC_variance"
    assert scores[1] == 0


def test_nearest_to_returns_two_different_frames(video):
    path, ed, es = video
    result = localize(path)
    found_ed, found_es = result.nearest_to(ed[1], es[1])
    assert abs(found_ed - ed[1]) <= 1
    assert abs(found_es - es[1]) <= 1
    same_ed, same_es = result.nearest_to(ed[1], ed[1])
    assert same_ed != same_es


def test_strongest_pair_is_a_peak_and_a_trough(video):
    result = localize(video[0])
    peak, trough, details = result.strongest_pair()
    assert peak in result.peaks
    assert trough in result.troughs
    assert 0.1 <= details["Independent_Pair_Gap_ms"] / 1000 <= 1.5


def test_array_input_matches_file_input(video):
    frames, _ = method.load_video_frames(video[0])
    assert localize(frames, fps=30).candidates == localize(video[0]).candidates
    gray = method._to_gray(frames)
    assert localize(gray, fps=30).candidates == localize(video[0]).candidates


def test_clear_errors(tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    with pytest.raises((OSError, ValueError)):
        localize(bad)
    with pytest.raises(OSError):
        localize(tmp_path / "missing.avi")
    with pytest.raises(ValueError, match="shape"):
        localize(np.zeros((10, 10)))


def test_method_file_works_when_copied_alone(tmp_path, video):
    shutil.copy(method.__file__, tmp_path / "method.py")
    code = f"from method import localize; print(localize({str(video[0])!r}).candidates)"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(localize(video[0]).candidates)
