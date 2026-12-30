import numpy as np
import pandas as pd
import pytest

from edes_localizer import PipelineConfig, process_csv, run_videos
from edes_localizer.cli import build_parser, main
from edes_localizer.demo import make_demo_video
from edes_localizer.echonet import echonet_labels


def _tracing(name, frame, radius):
    """An EchoNet-style tracing: the long axis first, then chords."""
    rows = [(name, 56, 56 - radius, 56, 56 + radius, frame)]
    for y in np.linspace(-0.9 * radius, 0.9 * radius, 20):
        half = np.sqrt(radius**2 - y**2)
        rows.append((name, 56 - half, 56 + y, 56 + half, 56 + y, frame))
    return rows


@pytest.fixture(scope="module")
def echonet(tmp_path_factory):
    """A tiny made-up folder laid out like EchoNet-Dynamic."""
    root = tmp_path_factory.mktemp("echonet")
    tracings, files = [], []
    for i, (split, fps) in enumerate([("TRAIN", 50), ("TEST", 60), ("TEST", 25)]):
        name = f"0X{i}ABC"
        ed, es = make_demo_video(root / "Videos" / f"{name}.avi", first_ed_frame=8 + i, seed=i)
        # Real files list either frame first, so mix the order.
        order = [(ed[1], 30), (es[1], 20)] if i % 2 else [(es[1], 20), (ed[1], 30)]
        for frame, radius in order:
            tracings += _tracing(f"{name}.avi", frame, radius)
        files.append((name, 55.0, 40.2, 90.7, 112, 112, fps, 100, split))
    pd.DataFrame(tracings, columns=["FileName", "X1", "Y1", "X2", "Y2", "Frame"]).to_csv(
        root / "VolumeTracings.csv", index=False
    )
    pd.DataFrame(files, columns=[
        "FileName", "EF", "ESV", "EDV", "FrameHeight", "FrameWidth", "FPS", "NumberOfFrames", "Split",
    ]).to_csv(root / "FileList.csv", index=False)
    echonet_labels(root).to_csv(root / "labels.csv", index=False)
    return root


def test_echonet_labels_use_the_larger_tracing_as_ed(echonet):
    labels = pd.read_csv(echonet / "labels.csv")
    assert labels["ED_Frame"].tolist() == [40, 41, 42]
    assert labels["ES_Frame"].tolist() == [56, 57, 58]


def test_evaluate_workbook(echonet, tmp_path):
    out = tmp_path / "out" / "report.xlsx"
    results = process_csv(
        echonet / "labels.csv", out,
        video_directory=echonet / "Videos", filelist_path=echonet / "FileList.csv",
        config=PipelineConfig(checkpoint_every=2),
    )
    assert (results["Processing_Status"] == "OK").all()
    assert (results["EDV_Absolute_Error_Frames"] <= 1).all()
    assert results["Analysis_FPS"].tolist() == [50, 60, 25]  # FileList, not the 30 in the AVI
    assert results["FileList_Frame_Count_Match"].all()
    expected = results["ESV_Signed_Error_Frames"] * 1000 / results["Analysis_FPS"]
    assert np.allclose(results["ESV_Signed_Error_ms_Using_Input_FPS"], expected)

    sheets = pd.read_excel(out, sheet_name=None)
    assert list(sheets) == ["Video_Results", "Run_Summary", "Methods_Environment"]
    summary = sheets["Run_Summary"].set_index("Metric")["Value"]
    assert summary["Videos_Successful"] == 3
    assert summary["EDV_Absolute_Error_Frames_Mean"] == pytest.approx(
        results["EDV_Absolute_Error_Frames"].mean()
    )
    assert [p.name for p in out.parent.iterdir()] == ["report.xlsx"]


def test_split_and_row_range(echonet, tmp_path):
    common = dict(
        input_csv=echonet / "labels.csv", output_excel=tmp_path / "r.xlsx",
        video_directory=echonet / "Videos", filelist_path=echonet / "FileList.csv",
    )
    assert process_csv(**common, split="test")["FileName"].tolist() == ["0X1ABC", "0X2ABC"]
    assert process_csv(**common, start_index=1, end_index=2)["FileName"].tolist() == ["0X1ABC"]


def test_failed_videos_are_reported_not_dropped(echonet, tmp_path):
    folder = tmp_path / "videos"
    make_demo_video(folder / "good one.avi")
    (folder / "broken.avi").write_bytes(b"not a video")
    table = tmp_path / "labels.xlsx"
    pd.DataFrame({
        "FileName": ["GOOD ONE", "broken.avi", "missing", "good one"],
        "ED_Frame": [42, 1, 1, None],
        "ES_Frame": [58, 2, 2, 58],
    }).to_excel(table, index=False)
    results = process_csv(table, tmp_path / "r.xlsx", video_directory=folder)
    assert results["Processing_Status"].tolist() == ["OK", "ERROR", "ERROR", "ERROR"]
    assert "No video named 'missing'" in results["Processing_Error"][2]


def test_video_path_column_and_independent_mode_need_no_labels(echonet, tmp_path):
    table = tmp_path / "videos.csv"
    pd.DataFrame({"Video_Path": [echonet / "Videos" / "0X0ABC.avi"]}).to_csv(table, index=False)
    config = PipelineConfig(prediction_mode="independent")
    results = process_csv(table, tmp_path / "r.xlsx", config=config)
    assert results["Processing_Status"].tolist() == ["OK"]
    assert not results["Prediction_Uses_Ground_Truth"].any()
    with pytest.raises(KeyError, match="gt_edv"):
        process_csv(table, tmp_path / "r.xlsx")


def test_volume_table_is_rejected(echonet, tmp_path):
    with pytest.raises(ValueError, match="volumes in mL"):
        process_csv(echonet / "FileList.csv", tmp_path / "r.xlsx", video_directory=echonet / "Videos")


def test_run_videos(echonet, tmp_path):
    listing = tmp_path / "list.txt"
    listing.write_text(f"# a comment\n\n{echonet / 'Videos' / '0X0ABC.avi'}\nmissing.avi\n")
    results = run_videos([echonet / "Videos", listing], tmp_path / "out")
    assert results["Status"].tolist() == ["OK"] * 4 + ["ERROR"]
    assert len(list((tmp_path / "out").glob("*.png"))) == 4
    assert not any("ED" in c.split("_") or "ES" in c.split("_") for c in results.columns)


def test_command_line(echonet, tmp_path, capsys):
    assert main(["demo", "-o", str(tmp_path / "demo")]) == 0
    assert main(["run", str(tmp_path / "demo"), "-o", str(tmp_path / "run"), "--no-plots"]) == 0
    assert main(["echonet-labels", "--echonet-dir", str(echonet), "-o", str(tmp_path / "l.csv")]) == 0
    evaluate = [
        "evaluate", "--labels", str(tmp_path / "l.csv"), "--videos", str(echonet / "Videos"),
        "--filelist", str(echonet / "FileList.csv"), "-o", str(tmp_path / "e.xlsx"),
    ]
    assert main([*evaluate, "--split", "TEST", "--no-padding"]) == 0
    assert not pd.read_excel(tmp_path / "e.xlsx")["Endpoint_Padding"].any()
    capsys.readouterr()
    assert main([*evaluate, "--split", "NOPE"]) == 2
    assert "No videos in split" in capsys.readouterr().err


def test_published_settings_are_the_command_line_defaults():
    args = build_parser().parse_args(["evaluate", "--labels", "x.csv"])
    assert args.peak_prominence == 0.6
    assert args.no_padding is False
    assert args.prediction_mode == "gt_guided"
