"""WindGear: 不确定性感知的风电齿轮箱故障诊断。

模块划分
--------
data         : 数据读取、质量检测、切窗、划分、仿真数据生成
models       : CNN1D / ResNet1D / CAResNet(PyTorch 复现)
uncertainty  : 温度缩放、预测熵/MSP、阈值决策、校准与评价指标
service      : 统一推理接口 DiagnosisService（供 Streamlit 平台调用）
train / evaluate / experiment : 训练、评估、多模型多种子实验编排
"""

__version__ = "0.2.0"

# matplotlib 默认把字体缓存写到用户目录，在受限沙箱/后台任务里可能卡住。
# 统一改到项目内目录，必须在 import matplotlib 之前设置。
import os as _os
from pathlib import Path as _Path

_MPL_DIR = _Path(__file__).resolve().parent.parent / "outputs" / ".mplconfig"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
_os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))
_os.environ.setdefault("MPLBACKEND", "Agg")

CLASS_NAMES = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]
CLASS_NAMES_ZH = {
    "healthy": "正常",
    "broken": "断齿",
    "missing_tooth": "缺齿",
    "root_crack": "齿根裂纹",
    "wear": "磨损",
}
