"""WindGear Industrial Gearbox Intelligent Diagnostic Workstation modules."""
from __future__ import annotations

from pathlib import Path

SHOWCASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SHOWCASE_DIR.parent
BUNDLE_DIR = REPO_ROOT / "phase4_targeted_repair" / "model_bundle_v2"
RUNTIME_DIR = SHOWCASE_DIR / "runtime"
DEFAULT_DB_PATH = RUNTIME_DIR / "windgear_history.db"
REPORTS_DIR = RUNTIME_DIR / "reports"
RETAINED_SIGNALS_DIR = RUNTIME_DIR / "retained_signals"
LEGACY_RUNS_DIR = RUNTIME_DIR / "runs"

CLASSES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
CLASS_LABELS_ZH = {
    "healthy": "健康 (healthy)",
    "broken": "断齿 (broken)",
    "missing_tooth": "缺齿 (missing_tooth)",
    "root_crack": "齿根裂纹 (root_crack)",
    "wear": "磨损 (wear)",
}
CLASS_COLORS = {
    "healthy": "#1b9e77",
    "broken": "#d95f02",
    "missing_tooth": "#e7298a",
    "root_crack": "#7570b3",
    "wear": "#e6ab02",
}
ACTION_COLORS = {
    "ACCEPT": "#1b9e77",
    "REASSESS": "#d97706",
    "HUMAN_REVIEW": "#dc2626",
}
