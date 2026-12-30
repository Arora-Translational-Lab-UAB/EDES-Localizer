"""EDES-Localizer: annotation-free ED/ES frame localization in echocardiography."""

from .batch import PipelineConfig, predict_video, process_csv, run_videos
from .method import Localization, localize

__version__ = "1.0.0"
__all__ = [
    "Localization",
    "PipelineConfig",
    "localize",
    "predict_video",
    "process_csv",
    "run_videos",
]
