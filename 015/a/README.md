# 015/A：物理映射有效性

`python 015/a/validate.py` 以原文件为单位检验训练文件确定的缺齿物理边界，以及七项映射特征相对训练参考的距离。输出 `outputs/file_evidence.csv`、`summary.csv` 和协议。该阶段只验证现有 WT 几何的跨速度/工况稳定性；新增独立工件后需使用 `015/physics_mapping.py` 先重提阶次，并按工件 ID 重新报告。

40 文件协议：先运行 `python 015/a/extract_split.py`，再运行 `python 015/a/validate.py --audit 015/a/outputs_40/audit/files.csv --output 015/a/outputs_40/validation`。训练 20 文件确定参考和边界，calib 5/5、test 5/5、test_ood 10/10 原文件在缺齿边界正确一侧；这是缺齿筛查结果，并不代表五分类准确率。

新提取器还记录名义转速 ±1% 对七项物理特征的影响。该敏感性描述映射对速度误差的稳定程度，不能直接当作错误概率；只有真实转速测量误差可用时，才能把扰动范围设成相应工件的物理不确定性。
