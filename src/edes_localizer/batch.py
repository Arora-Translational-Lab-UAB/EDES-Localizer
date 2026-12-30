"""Run the method over many videos and write the results to Excel or CSV."""

from __future__ import annotations

import gc
import json
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import torch

from .method import (
    DEFAULT_NUMBER_OF_PCS,
    DEFAULT_PROMINENCE,
    Localization,
    _safe_float,
    environment_metadata,
    load_video_frames,
    localize,
)

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg")

# In these tables "EDV" and "ESV" mean the ED and ES *frame numbers*, not volumes.
DEFAULT_COLUMN_ALIASES = {
    "video_path": ["AVI_Path", "AVI path", "Video_Path", "video_path", "Path"],
    "fps": ["FPS_CineRate", "FPS", "fps", "CineRate", "Frame_Rate"],
    "gt_edv": [
        "ED_Frame", "EDV_frames", "EDV_frame", "EDV", "GT_EDV", "Ground_Truth_EDV",
    ],
    "gt_esv": [
        "ES_Frame", "ESV_frames", "ESV_frame", "ESV", "GT_ESV", "Ground_Truth_ESV",
    ],
    "file_name": ["File_Name", "FileName", "AVI_File", "filename"],
}


@dataclass
class PipelineConfig:
    """Settings for a batch run. The defaults are the published settings."""

    peak_prominence: float = DEFAULT_PROMINENCE
    number_of_pcs: int = DEFAULT_NUMBER_OF_PCS
    pad: bool = True
    prediction_mode: str = "gt_guided"
    evaluation_fps: float = 30.0
    checkpoint_every: int = 500


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _python_scalar(value: Any) -> Any:
    """Convert NumPy/Torch scalars to values safe for Excel and JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value) and value.numel() == 1:
        return value.detach().cpu().item()
    return value


def _safe_int(value: Any) -> Optional[int]:
    numeric = _safe_float(value)
    return int(round(numeric)) if np.isfinite(numeric) else None


def normalize_echonet_filename(value: Any) -> str:
    """Normalize EchoNet identifiers for reliable joins."""
    name = str(value).strip()
    if name.lower().endswith(".avi"):
        name = name[:-4]
    return name.upper()


def resolve_column(
    df: pd.DataFrame,
    logical_name: str,
    explicit_name: Optional[str] = None,
    required: bool = True,
) -> Optional[str]:
    """Find a column by its usual names, ignoring case and stray spaces."""
    if explicit_name:
        if explicit_name not in df.columns:
            raise KeyError(f"Column {explicit_name!r} is not in the input table.")
        return explicit_name

    normalized = {str(c).strip().lower(): str(c) for c in df.columns}
    for alias in DEFAULT_COLUMN_ALIASES[logical_name]:
        if alias.strip().lower() in normalized:
            return normalized[alias.strip().lower()]
    if required:
        raise KeyError(
            f"Could not find the {logical_name!r} column. Accepted names: "
            + ", ".join(DEFAULT_COLUMN_ALIASES[logical_name])
            + ". Your table has: "
            + ", ".join(map(str, df.columns))
        )
    return None


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table type {suffix!r}. Use .csv or .xlsx.")


def load_echonet_filelist(filelist_path: str | Path) -> pd.DataFrame:
    """Load EchoNet-Dynamic's FileList.csv (frame rate, frame count, split)."""
    filelist = pd.read_csv(filelist_path)
    required = ["FileName", "FPS", "NumberOfFrames"]
    missing = [c for c in required if c not in filelist.columns]
    if missing:
        raise KeyError(
            f"FileList.csv is missing required columns: {missing}. "
            f"Available columns: {list(filelist.columns)}"
        )
    filelist = filelist.copy()
    filelist["FileName"] = filelist["FileName"].map(normalize_echonet_filename)
    filelist["FPS"] = pd.to_numeric(filelist["FPS"], errors="coerce")
    filelist["NumberOfFrames"] = pd.to_numeric(filelist["NumberOfFrames"], errors="coerce")
    return filelist.drop_duplicates(subset=["FileName"], keep="first")


def _reject_volume_table(df: pd.DataFrame, edv_col: str, esv_col: str) -> None:
    """Stop if EchoNet's FileList.csv is used as the label table.

    Its EDV and ESV columns are volumes in mL. Read as frame numbers they would
    give believable but meaningless errors.
    """
    columns = {str(c).strip().lower() for c in df.columns}
    if edv_col.lower() == "edv" and esv_col.lower() == "esv" and {"ef", "framewidth"} <= columns:
        raise ValueError(
            "This looks like EchoNet-Dynamic's FileList.csv. Its EDV and ESV columns are "
            "volumes in mL, not frame numbers. Make a frame-label table first with:\n"
            "  edes-localizer echonet-labels --echonet-dir PATH/TO/EchoNet-Dynamic -o labels.csv"
        )


class _VideoFolder:
    """Find videos by name, with or without extension, ignoring case."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise NotADirectoryError(f"Video folder not found: {self.directory}")
        self.by_name: dict[str, list[Path]] = {}
        self.by_stem: dict[str, list[Path]] = {}
        for path in sorted(self.directory.iterdir()):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                self.by_name.setdefault(path.name.lower(), []).append(path)
                self.by_stem.setdefault(path.stem.lower(), []).append(path)

    def find(self, value: Any) -> Path:
        name = str(value).strip()
        exact = self.directory / name
        if exact.is_file():
            return exact
        matches = self.by_name.get(name.lower()) or self.by_stem.get(name.lower()) or []
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(p.name for p in matches)
            raise ValueError(f"{name!r} matches more than one video: {names}")
        raise FileNotFoundError(f"No video named {name!r} in {self.directory}")


# ---------------------------------------------------------------------------
# One video, with timing and errors
# ---------------------------------------------------------------------------


def _error_columns(
    label: str, predicted: int, truth: int, fps: float, evaluation_fps: float
) -> dict[str, Any]:
    signed = predicted - truth
    has_fps = np.isfinite(fps) and fps > 0
    return {
        f"GT_{label}_Frame": truth,
        f"{label}_Signed_Error_Frames": signed,
        f"{label}_Absolute_Error_Frames": abs(signed),
        # The paper reports time errors at each video's own frame rate.
        f"{label}_Signed_Error_ms_Using_Input_FPS": signed * 1000.0 / fps if has_fps else np.nan,
        f"{label}_Absolute_Error_ms_Using_Input_FPS": (
            abs(signed) * 1000.0 / fps if has_fps else np.nan
        ),
        # Every frame counted as 1000 / evaluation_fps ms, whatever the video.
        f"{label}_Absolute_Error_ms_Standardized": (
            abs(signed) * 1000.0 / evaluation_fps if evaluation_fps > 0 else np.nan
        ),
        f"{label}_Within_1_Frame": abs(signed) <= 1,
        f"{label}_Within_2_Frames": abs(signed) <= 2,
    }


def predict_video(
    video_path: str | Path,
    fps: float = np.nan,
    gt_edv: Optional[int] = None,
    gt_esv: Optional[int] = None,
    config: Optional[PipelineConfig] = None,
    device: Optional[str | torch.device] = None,
) -> dict[str, Any]:
    """Run one video and return one row of the results workbook."""
    config = config or PipelineConfig()
    if config.prediction_mode not in ("gt_guided", "independent"):
        raise ValueError("prediction_mode must be 'gt_guided' or 'independent'.")
    if config.prediction_mode == "gt_guided" and (gt_edv is None or gt_esv is None):
        raise ValueError("gt_guided mode requires both the expert ED and ES frames.")

    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    started_wall = time.perf_counter()
    started_utc = pd.Timestamp.now(tz="UTC").isoformat()
    if selected_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(selected_device)

    frames, video_meta = load_video_frames(video_path)
    fps_from_input = fps
    if not np.isfinite(fps) or fps <= 0:
        fps = _safe_float(video_meta.get("Video_OpenCV_FPS"))
        fps_source = "OpenCV_video_metadata_fallback"
    else:
        fps_source = "FileList_or_input_table"
    load_finished = time.perf_counter()

    found: Localization = localize(
        frames,
        fps=fps,
        prominence=config.peak_prominence,
        pad=config.pad,
        number_of_pcs=config.number_of_pcs,
        device=selected_device,
    )
    extra: dict[str, Any] = {}
    if config.prediction_mode == "gt_guided":
        predicted_edv, predicted_esv = found.nearest_to(gt_edv, gt_esv)
    else:
        predicted_edv, predicted_esv, extra = found.strongest_pair()

    total_seconds = time.perf_counter() - started_wall
    n = found.number_of_frames
    result: dict[str, Any] = {
        "Processing_Status": "OK",
        "Processing_Error": "",
        "Processing_Started_UTC": started_utc,
        "Predicted_EDV_Frame": predicted_edv,
        "Predicted_ESV_Frame": predicted_esv,
        "Prediction_Mode": config.prediction_mode,
        "Prediction_Uses_Ground_Truth": config.prediction_mode == "gt_guided",
        "Peak_Prominence": config.peak_prominence,
        "Endpoint_Padding": config.pad,
        "Selected_PC_Zero_Based": found.selected_component,
        "PC_Selection_Reason": found.selection_reason,
        "Peak_Count": len(found.peaks),
        "Trough_Count": len(found.troughs),
        "Candidate_Count": len(found.candidates),
        "Peak_Frames_JSON": json.dumps(found.peaks),
        "Trough_Frames_JSON": json.dumps(found.troughs),
        "Candidate_Frames_JSON": json.dumps(found.candidates),
        "FFT_Dominance_Scores_JSON": json.dumps(found.fft_dominance),
        "Zero_Crossing_Variance_JSON": json.dumps(found.zero_crossing_variance, allow_nan=True),
        "Input_FPS_Provided": fps_from_input,
        "Analysis_FPS": fps,
        "FPS_Source": fps_source,
        "Standardized_Evaluation_FPS": config.evaluation_fps,
        "Video_Duration_s": n / fps if np.isfinite(fps) and fps > 0 else np.nan,
        "Video_Load_Time_s": load_finished - started_wall,
        "Total_Computation_Time_s": total_seconds,
        "Throughput_Frames_Per_s": n / total_seconds if total_seconds > 0 else np.nan,
        "Peak_GPU_Memory_MB": (
            torch.cuda.max_memory_allocated(selected_device) / (1024**2)
            if selected_device.type == "cuda"
            else np.nan
        ),
        **video_meta,
        **environment_metadata(selected_device),
        "Pandas_Version": pd.__version__,
        **extra,
    }
    if gt_edv is not None:
        result.update(_error_columns("EDV", predicted_edv, gt_edv, fps, config.evaluation_fps))
    if gt_esv is not None:
        result.update(_error_columns("ESV", predicted_esv, gt_esv, fps, config.evaluation_fps))
    return {key: _python_scalar(value) for key, value in result.items()}


# ---------------------------------------------------------------------------
# Many videos with expert labels -> Excel workbook
# ---------------------------------------------------------------------------

SUMMARY_COLUMNS = [
    "EDV_Signed_Error_ms_Using_Input_FPS",
    "ESV_Signed_Error_ms_Using_Input_FPS",
    "EDV_Signed_Error_Frames",
    "ESV_Signed_Error_Frames",
    "EDV_Absolute_Error_Frames",
    "ESV_Absolute_Error_Frames",
    "EDV_Absolute_Error_ms_Using_Input_FPS",
    "ESV_Absolute_Error_ms_Using_Input_FPS",
    "EDV_Absolute_Error_ms_Standardized",
    "ESV_Absolute_Error_ms_Standardized",
    "Candidate_Count",
    "Total_Computation_Time_s",
    "Throughput_Frames_Per_s",
]

ENVIRONMENT_COLUMNS = [
    "Prediction_Mode", "Prediction_Uses_Ground_Truth", "Peak_Prominence", "Endpoint_Padding",
    "Standardized_Evaluation_FPS", "Device", "GPU_Name", "Python_Version", "Platform",
    "Torch_Version", "CUDA_Runtime_Version", "cuDNN_Version", "OpenCV_Version",
    "NumPy_Version", "Pandas_Version", "SciPy_Version",
]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, median, SD and IQR of the error and timing columns."""
    status = results.get("Processing_Status", pd.Series(dtype=str))
    ok = results[status == "OK"]
    rows: list[tuple[str, Any]] = [
        ("Videos_Total", len(results)),
        ("Videos_Successful", len(ok)),
        ("Videos_Failed", len(results) - len(ok)),
    ]
    for column in SUMMARY_COLUMNS:
        if column in ok:
            values = pd.to_numeric(ok[column], errors="coerce")
            rows.extend([
                (f"{column}_Mean", values.mean()),
                (f"{column}_Median", values.median()),
                (f"{column}_SD", values.std()),
                (f"{column}_IQR", values.quantile(0.75) - values.quantile(0.25)),
            ])
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _write_excel(records: list[dict[str, Any]], output_excel: Path) -> None:
    output_excel.parent.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    # Write beside the target, then swap, so a stopped job never leaves a broken file.
    partial = output_excel.with_name(f"~{output_excel.stem}.partial.xlsx")
    with pd.ExcelWriter(partial, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Video_Results", index=False)
        summarize(results).to_excel(writer, sheet_name="Run_Summary", index=False)
        columns = [c for c in ENVIRONMENT_COLUMNS if c in results.columns]
        if columns and len(results):
            results[columns].dropna(how="all").drop_duplicates().to_excel(
                writer, sheet_name="Methods_Environment", index=False
            )
    os.replace(partial, output_excel)


def _release_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def process_csv(
    input_csv: str | Path,
    output_excel: str | Path,
    config: Optional[PipelineConfig] = None,
    video_path_column: Optional[str] = None,
    fps_column: Optional[str] = None,
    gt_edv_column: Optional[str] = None,
    gt_esv_column: Optional[str] = None,
    file_name_column: Optional[str] = None,
    video_directory: Optional[str | Path] = None,
    filelist_path: Optional[str | Path] = None,
    split: Optional[str] = None,
    start_index: Optional[int] = None,
    end_index: Optional[int] = None,
    device: Optional[str] = None,
) -> pd.DataFrame:
    """Process every row of a label table and write an Excel workbook.

    A video that fails gets a row with ``Processing_Status = "ERROR"`` and the
    reason; the run carries on.
    """
    config = config or PipelineConfig()
    output_excel = Path(output_excel)
    if output_excel.suffix.lower() != ".xlsx":
        raise ValueError(f"The output file must end in .xlsx, got {output_excel.name!r}.")

    df = read_table(input_csv)
    path_col = resolve_column(df, "video_path", video_path_column, required=False)
    name_col = resolve_column(df, "file_name", file_name_column, required=path_col is None)
    needs_labels = config.prediction_mode == "gt_guided"
    edv_col = resolve_column(df, "gt_edv", gt_edv_column, required=needs_labels)
    esv_col = resolve_column(df, "gt_esv", gt_esv_column, required=needs_labels)
    if edv_col and esv_col:
        _reject_volume_table(df, edv_col, esv_col)
    if path_col is None and video_directory is None:
        raise ValueError(
            "Say where the videos are: give a video folder, or a Video_Path column in the table."
        )
    if split and filelist_path is None:
        raise ValueError("Choosing a split needs EchoNet's FileList.csv.")

    if filelist_path is not None:
        if name_col is None:
            raise ValueError("Using FileList.csv requires a filename column such as FileName.")
        filelist = load_echonet_filelist(filelist_path)
        keep = ["FileName", "FPS", "NumberOfFrames"]
        if split:
            if "Split" not in filelist.columns:
                raise KeyError("FileList.csv has no Split column.")
            wanted = filelist["Split"].astype(str).str.strip().str.upper() == split.strip().upper()
            if not wanted.any():
                raise ValueError(f"No videos in split {split!r}.")
            names = set(filelist.loc[wanted, "FileName"])
            df = df[df[name_col].map(normalize_echonet_filename).isin(names)].copy()
        filelist = filelist[keep].rename(columns={
            "FileName": "_edes_key", "FPS": "_edes_fps", "NumberOfFrames": "_edes_frames",
        })
        df["_edes_key"] = df[name_col].map(normalize_echonet_filename)
        df = df.merge(filelist, how="left", on="_edes_key", validate="many_to_one")
        df = df.drop(columns=["_edes_key"])
        missing_fps = int(df["_edes_fps"].isna().sum())
        if missing_fps:
            print(
                f"WARNING: {missing_fps} rows have no frame rate in FileList.csv; "
                "the frame rate stored in the video is used instead.",
                flush=True,
            )
        fps_col = "_edes_fps"
    else:
        fps_col = resolve_column(df, "fps", fps_column, required=False)

    if start_index is not None or end_index is not None:
        df = df.iloc[start_index:end_index]
    if df.empty:
        raise ValueError("No rows left to process.")

    folder = _VideoFolder(video_directory) if path_col is None else None
    records: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(df.iterrows(), start=1):
        original = {
            str(k): _python_scalar(v) for k, v in row.items() if not str(k).startswith("_edes_")
        }
        video_value = str(row[path_col] if path_col else row[name_col]).strip()
        fps = _safe_float(row[fps_col]) if fps_col is not None else np.nan
        gt_edv = _safe_int(row[edv_col]) if edv_col else None
        gt_esv = _safe_int(row[esv_col]) if esv_col else None
        expected_frames = _safe_int(row["_edes_frames"]) if "_edes_frames" in row.index else None

        print(f"[{position}/{len(df)}] {video_value}", flush=True)
        video_path: Optional[Path] = None
        try:
            video_path = Path(video_value) if path_col else folder.find(video_value)
            result = predict_video(video_path, fps, gt_edv, gt_esv, config, device)
        except Exception as error:  # one bad video must not stop the batch
            result = {
                "Processing_Status": "ERROR",
                "Processing_Error": f"{type(error).__name__}: {error}",
                "Processing_Traceback": traceback.format_exc(limit=8),
                "Input_FPS_Provided": fps,
                "GT_EDV_Frame": gt_edv,
                "GT_ESV_Frame": gt_esv,
                "Prediction_Mode": config.prediction_mode,
                "Prediction_Uses_Ground_Truth": config.prediction_mode == "gt_guided",
            }
            print(f"  ERROR: {result['Processing_Error']}", flush=True)
        else:
            print(
                f"  EDV {gt_edv} -> {result['Predicted_EDV_Frame']}; "
                f"ESV {gt_esv} -> {result['Predicted_ESV_Frame']}; "
                f"{result['Total_Computation_Time_s']:.2f} s",
                flush=True,
            )
        result["Resolved_Video_Path"] = str(video_path) if video_path else ""
        if filelist_path is not None:
            decoded = result.get("Video_Decoded_Frame_Count")
            known = expected_frames is not None and decoded is not None
            result["FileList_FPS"] = fps
            result["FileList_NumberOfFrames"] = expected_frames
            result["FileList_vs_OpenCV_FPS_Difference"] = fps - result.get(
                "Video_OpenCV_FPS", np.nan
            )
            result["FileList_vs_Decoded_Frame_Count_Difference"] = (
                decoded - expected_frames if known else np.nan
            )
            result["FileList_Frame_Count_Match"] = decoded == expected_frames if known else np.nan

        records.append({**original, **result})
        if config.checkpoint_every > 0 and position % config.checkpoint_every == 0:
            _write_excel(records, output_excel)
            print(f"  Checkpoint saved: {output_excel}", flush=True)
        _release_memory()

    _write_excel(records, output_excel)
    print(f"Completed. Results saved to: {output_excel}", flush=True)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Videos without labels -> CSV
# ---------------------------------------------------------------------------


def find_videos(inputs: Iterable[str | Path]) -> list[Path]:
    """Expand files, folders and .txt lists into a list of video paths."""
    videos: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            videos.extend(
                p for p in sorted(path.iterdir())
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
        elif path.suffix.lower() == ".txt" and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    videos.append(Path(line))
        else:
            videos.append(path)
    return videos


def run_videos(
    inputs: Iterable[str | Path],
    output_dir: str | Path,
    fps: Optional[float] = None,
    config: Optional[PipelineConfig] = None,
    plots: bool = True,
    device: Optional[str] = None,
) -> pd.DataFrame:
    """Localize candidate frames in videos that have no expert labels.

    Writes ``results.csv`` and one picture per video. The columns say "peak" and
    "trough", not ED and ES, because the method cannot tell which is which.
    """
    config = config or PipelineConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = find_videos(inputs)
    if not videos:
        raise ValueError("No videos found.")

    rows: list[dict[str, Any]] = []
    for position, path in enumerate(videos, start=1):
        print(f"[{position}/{len(videos)}] {path}", flush=True)
        row: dict[str, Any] = {"Video": str(path), "Status": "OK", "Error": ""}
        try:
            frames, metadata = load_video_frames(path)
            video_fps = _safe_float(fps)
            if not np.isfinite(video_fps):
                video_fps = _safe_float(metadata["Video_OpenCV_FPS"])
            found = localize(
                frames,
                fps=video_fps,
                prominence=config.peak_prominence,
                pad=config.pad,
                number_of_pcs=config.number_of_pcs,
                device=device,
            )
            row.update({
                "Number_Of_Frames": found.number_of_frames,
                "FPS": video_fps,
                "Peak_Frames": " ".join(map(str, found.peaks)),
                "Trough_Frames": " ".join(map(str, found.troughs)),
                "Strongest_Peak_Frame": None,
                "Strongest_Trough_Frame": None,
                "Selected_Component": found.selected_component + 1,
                "Selection_Reason": found.selection_reason,
            })
            if found.peaks and found.troughs:
                row["Strongest_Peak_Frame"], row["Strongest_Trough_Frame"], _ = (
                    found.strongest_pair()
                )
            if plots:
                from .plotting import save_plot

                picture = output_dir / f"{position:05d}_{path.stem}.png"
                save_plot(found, picture, frames=frames, title=path.name)
                row["Plot"] = picture.name
            print(f"  peaks {found.peaks}  troughs {found.troughs}", flush=True)
        except Exception as error:  # one bad video must not stop the batch
            row.update({"Status": "ERROR", "Error": f"{type(error).__name__}: {error}"})
            print(f"  ERROR: {row['Error']}", flush=True)
        rows.append(row)
        _release_memory()

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "results.csv", index=False)
    print(f"Completed. Results saved to: {output_dir / 'results.csv'}", flush=True)
    return results
