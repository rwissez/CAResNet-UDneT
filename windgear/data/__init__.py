"""数据层：读取、质量检测、切窗、划分。"""
from windgear.data.mat_io import load_signal, list_recordings
from windgear.data.quality import check_signal, quality_report
from windgear.data.windowing import make_windows, WindowedSet
from windgear.data.dataset import build_datasets, make_loader

__all__ = [
    "load_signal",
    "list_recordings",
    "check_signal",
    "quality_report",
    "make_windows",
    "WindowedSet",
    "build_datasets",
    "make_loader",
]
