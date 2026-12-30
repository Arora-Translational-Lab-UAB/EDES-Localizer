"""The published EDES-Localizer method, in one self-contained file.

This file is all you need to run the method: copy it into your own project if
you prefer not to install the package. It needs numpy, scipy, opencv and torch.

    from method import localize          # copied file
    from edes_localizer import localize  # installed package

    result = localize("echo.avi")
    print(result.peaks, result.troughs)

Steps (Patel et al., Eur Heart J Digit Health 2026;7:ztag199):
    1. read every frame as grayscale, at native resolution
    2. reshape the video to a (frames x pixels) matrix
    3. SVD; keep the first three left singular vectors
    4. z-score each of the three
    5. keep one: lowest zero-crossing variance, ties broken by FFT dominance
    6. pad both ends of that signal, then find peaks and troughs
       (prominence 0.6)

The peaks and troughs are the ED- and ES-associated frames. The sign of a
singular vector is arbitrary, so the method does NOT tell you whether the peaks
are ED and the troughs ES, or the other way round.

All frame numbers are zero-based: the first frame of a video is frame 0.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import scipy
import torch
from scipy.signal import find_peaks
from scipy.stats import zscore

DEFAULT_PROMINENCE = 0.6
DEFAULT_NUMBER_OF_PCS = 3


# ---------------------------------------------------------------------------
# Published method. These functions are the study code; please do not edit them.
# To experiment, change the arguments of localize() instead.
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_video_frames(video_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a video and return BGR frames plus OpenCV-reported metadata."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise OSError(f"OpenCV could not open video: {video_path}")

    reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    reported_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    reported_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError(f"No readable frames found in: {video_path}")

    array = np.stack(frames, axis=0)
    metadata = {
        "Video_OpenCV_FPS": reported_fps,
        "Video_OpenCV_Frame_Count": reported_frame_count,
        "Video_Decoded_Frame_Count": int(array.shape[0]),
        "Video_Width": int(array.shape[2]),
        "Video_Height": int(array.shape[1]),
        "Video_OpenCV_Width": reported_width,
        "Video_OpenCV_Height": reported_height,
        "Video_File_Size_Bytes": int(video_path.stat().st_size),
    }
    return array, metadata


def compute_fft_dominance_torch(signal: torch.Tensor) -> float:
    signal = signal - torch.mean(signal)
    fft_values = torch.fft.fft(signal)[: len(signal) // 2]
    power = torch.abs(fft_values) ** 2
    total_energy = torch.sum(power)
    if len(power) <= 1 or float(total_energy) == 0.0:
        return 0.0
    return float((torch.max(power[1:]) / total_energy).detach().cpu())


def zero_crossing_variance(signal: np.ndarray) -> float:
    try:
        signal = signal - np.mean(signal)
        n = len(signal)
        fft_values = np.fft.fft(signal)[: n // 2]
        if len(fft_values) <= 1:
            return np.nan
        dominant_index = int(np.argmax(np.abs(fft_values[1:])) + 1)
        period_frames = n // dominant_index
        if period_frames < 2:
            return np.nan
        number_of_cycles = n // period_frames
        counts = []
        for cycle_index in range(number_of_cycles):
            cycle = signal[
                cycle_index * period_frames : (cycle_index + 1) * period_frames
            ]
            cycle = cycle - np.mean(cycle)
            counts.append(int(np.sum(np.diff(np.sign(cycle)) != 0)))
        return float(np.var(counts)) if len(counts) >= 2 else np.nan
    except (ValueError, FloatingPointError):
        return np.nan


def choose_pc(pc_signals: list[np.ndarray], device: torch.device) -> tuple[int, list[float], list[float], str]:
    fft_scores = [
        compute_fft_dominance_torch(torch.as_tensor(pc, device=device, dtype=torch.float32))
        for pc in pc_signals
    ]
    zc_scores = [zero_crossing_variance(pc) for pc in pc_signals]
    zc_array = np.asarray(zc_scores, dtype=float)
    valid_modes = np.flatnonzero(~np.isnan(zc_array))

    if len(valid_modes) == 0:
        best = int(np.argmax(fft_scores))
        return best, fft_scores, zc_scores, "FFT_fallback_no_valid_ZC"

    valid_zc = zc_array[valid_modes]
    minimum = np.min(valid_zc)
    tied_modes = valid_modes[np.flatnonzero(valid_zc == minimum)]
    if len(tied_modes) == 1:
        return int(tied_modes[0]), fft_scores, zc_scores, "minimum_ZC_variance"

    tied_fft = np.asarray(fft_scores)[tied_modes]
    best = int(tied_modes[int(np.argmax(tied_fft))])
    return best, fft_scores, zc_scores, "ZC_tie_broken_by_FFT"


def detect_peaks_and_troughs(
    signal: np.ndarray, prominence: float = 0.6, pad: bool = True
) -> tuple[list[int], list[int]]:
    """Find peaks and troughs.

    ``pad=True`` is the published method. find_peaks can never return the first
    or last sample, so one sample is added at each end (-inf for peaks, +inf for
    troughs) to make those frames eligible. ``pad=False`` is the sensitivity
    analysis in the paper (Supplementary Table S4), not the main method.
    """
    if not pad:
        peaks_raw, _ = find_peaks(signal, prominence=prominence)
        troughs_raw, _ = find_peaks(-signal, prominence=prominence)
        return [int(i) for i in peaks_raw], [int(i) for i in troughs_raw]

    padded_peak = np.concatenate(([-np.inf], signal, [-np.inf]))
    padded_trough = np.concatenate(([np.inf], signal, [np.inf]))
    peaks_raw, _ = find_peaks(padded_peak, prominence=prominence)
    troughs_raw, _ = find_peaks(-padded_trough, prominence=prominence)
    peaks = [int(i - 1) for i in peaks_raw if 0 <= i - 1 < len(signal)]
    troughs = [int(i - 1) for i in troughs_raw if 0 <= i - 1 < len(signal)]
    return peaks, troughs


def _choose_distinct_gt_guided(
    candidates: Iterable[int], gt_edv: int, gt_esv: int
) -> tuple[int, int]:
    """Exactly reproduce the original ground-truth-guided candidate selection."""
    candidates = sorted(set(int(c) for c in candidates))
    if not candidates:
        raise ValueError("No peak or trough candidates were detected.")
    edv_order = sorted(candidates, key=lambda c: abs(c - gt_edv))
    esv_order = sorted(candidates, key=lambda c: abs(c - gt_esv))
    for edv in edv_order:
        for esv in esv_order:
            if edv != esv:
                return edv, esv
    return edv_order[0], esv_order[0]


def _choose_independent(
    signal: np.ndarray,
    peaks: list[int],
    troughs: list[int],
    fps: float,
) -> tuple[int, int, dict[str, Any]]:
    """Choose the strongest plausible peak/trough pair without reading GT.

    The PC sign is arbitrary, so this endpoint detector reports an unordered
    phase pair. It labels the peak EDV and trough ESV only by convention. A
    separately validated polarity/segmentation rule is required before this can
    be claimed as physiological EDV-versus-ESV classification.
    """
    if not peaks or not troughs:
        raise ValueError("Independent mode needs at least one peak and one trough.")
    min_gap = max(1, int(round(0.10 * fps))) if np.isfinite(fps) and fps > 0 else 1
    max_gap = max(min_gap, int(round(1.50 * fps))) if np.isfinite(fps) and fps > 0 else len(signal)
    pairs = []
    for peak in peaks:
        for trough in troughs:
            gap = abs(peak - trough)
            if min_gap <= gap <= max_gap:
                amplitude = abs(float(signal[peak] - signal[trough]))
                edge_distance = min(peak, trough, len(signal) - 1 - peak, len(signal) - 1 - trough)
                pairs.append((amplitude, edge_distance, peak, trough, gap))
    if not pairs:
        for peak in peaks:
            for trough in troughs:
                pairs.append((abs(float(signal[peak] - signal[trough])), 0, peak, trough, abs(peak - trough)))
    amplitude, _, peak, trough, gap = max(pairs, key=lambda x: (x[0], x[1]))
    return peak, trough, {
        "Independent_Pair_Amplitude_Z": amplitude,
        "Independent_Pair_Gap_Frames": gap,
        "Independent_Pair_Gap_ms": 1000.0 * gap / fps if np.isfinite(fps) and fps > 0 else np.nan,
    }


def environment_metadata(device: torch.device) -> dict[str, Any]:
    return {
        "Device": str(device),
        "GPU_Name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "Python_Version": platform.python_version(),
        "Platform": platform.platform(),
        "Torch_Version": torch.__version__,
        "CUDA_Runtime_Version": torch.version.cuda or "NA",
        "cuDNN_Version": torch.backends.cudnn.version() or "NA",
        "OpenCV_Version": cv2.__version__,
        "NumPy_Version": np.__version__,
        "SciPy_Version": scipy.__version__,
    }


# ---------------------------------------------------------------------------
# Convenience layer: one function and one result object around the steps above.
# ---------------------------------------------------------------------------


@dataclass
class Localization:
    """Result for one video. Frame numbers are zero-based."""

    peaks: list[int]
    troughs: list[int]
    signal: np.ndarray
    components: list[np.ndarray]
    selected_component: int
    selection_reason: str
    fft_dominance: list[float]
    zero_crossing_variance: list[float]
    number_of_frames: int
    fps: float
    prominence: float
    padded: bool

    @property
    def candidates(self) -> list[int]:
        """All ED- and ES-associated frames (peaks and troughs), sorted."""
        return sorted(set(self.peaks + self.troughs))

    def nearest_to(self, ed_frame: int, es_frame: int) -> tuple[int, int]:
        """Detected frames nearest to known ED and ES frames.

        This is the ground-truth-guided matching the paper uses to measure
        error. It needs expert labels, so it is not an independent prediction.
        """
        return _choose_distinct_gt_guided(self.candidates, ed_frame, es_frame)

    def strongest_pair(self) -> tuple[int, int, dict[str, Any]]:
        """One (peak, trough) pair chosen without labels.

        The pair has the largest signal difference among pairs 0.10 to 1.50 s
        apart. It does not say which of the two frames is ED. The localization
        errors in the paper come from nearest_to(), not from this pair.
        """
        return _choose_independent(self.signal, self.peaks, self.troughs, self.fps)


def _to_gray(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.ndim == 4 and frames.shape[-1] == 3:
        return np.asarray([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames])
    if frames.ndim == 4 and frames.shape[-1] == 1:
        return frames[..., 0]
    if frames.ndim == 3:
        return frames
    raise ValueError(
        "Frames must have shape (frames, height, width) or "
        f"(frames, height, width, 3) in BGR order; got {frames.shape}."
    )


def localize(
    video: str | Path | np.ndarray,
    fps: Optional[float] = None,
    prominence: float = DEFAULT_PROMINENCE,
    pad: bool = True,
    number_of_pcs: int = DEFAULT_NUMBER_OF_PCS,
    device: Optional[str | torch.device] = None,
) -> Localization:
    """Run the published method on one video. The defaults are the paper's.

    video   Path to a video OpenCV can read (AVI, MP4, MOV, ...), or an array of
            shape (frames, height, width) or (frames, height, width, 3) in BGR.
    fps     Frame rate. Read from the video file when left out. It never affects
            which frames are detected, only times in ms and strongest_pair().
    device  "cuda", "cuda:0" or "cpu". Default: the GPU if there is one.
    """
    fps = _safe_float(fps)
    if isinstance(video, (str, Path)):
        frames, metadata = load_video_frames(video)
        if not np.isfinite(fps) or fps <= 0:
            fps = _safe_float(metadata["Video_OpenCV_FPS"])
    else:
        frames = video

    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gray_sequence = _to_gray(frames)
    number_of_frames = gray_sequence.shape[0]
    matrix = torch.as_tensor(
        gray_sequence.reshape(number_of_frames, -1).astype(np.float32),
        device=selected_device,
    )

    with torch.inference_mode():
        u, _, _ = torch.linalg.svd(matrix, full_matrices=False)
        pc_count = min(number_of_pcs, u.shape[1])
        pc_signals = []
        for index in range(pc_count):
            standardized = zscore(u[:, index].detach().cpu().numpy())
            pc_signals.append(np.nan_to_num(standardized, nan=0.0, posinf=0.0, neginf=0.0))
        if not pc_signals:
            raise ValueError("SVD returned no principal components.")
        best_pc, fft_scores, zc_scores, selection_reason = choose_pc(pc_signals, selected_device)
        best_signal = pc_signals[best_pc]

    peaks, troughs = detect_peaks_and_troughs(best_signal, prominence, pad=pad)
    return Localization(
        peaks=peaks,
        troughs=troughs,
        signal=best_signal,
        components=pc_signals,
        selected_component=best_pc,
        selection_reason=selection_reason,
        fft_dominance=fft_scores,
        zero_crossing_variance=zc_scores,
        number_of_frames=number_of_frames,
        fps=fps,
        prominence=prominence,
        padded=pad,
    )
