"""把 presentation_materials 与各阶段 README 解析成前端用的 defense.json。

    python showcase/build_data.py

只读不写仓库里的其它内容；输出 showcase/data/defense.json（可提交）。
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAT = ROOT / "presentation_materials"
OUT = HERE / "data" / "defense.json"

KPI = [
    {"key": "test40", "label": "40-file 协议 · test", "value": "64.9%",
     "note": "CAResNet 波形基线", "tone": "base"},
    {"key": "ood40", "label": "40-file 协议 · OOD", "value": "56.0%",
     "note": "工况 2，跨工况", "tone": "base"},
    {"key": "route", "label": "021 类条件路由 · OOD 窗口", "value": "81.7%",
     "note": "24 窗口/文件，探索性", "tone": "new"},
    {"key": "wear", "label": "wear recall（物理分支）", "value": "66.7%",
     "note": "波形基线 0%", "tone": "new"},
]

PHASES = [
    ("一 · 基线与不确定性改造", "001", "004",
     "先把 CAResNet 跑通、加上温度校准与熵；再试 UDNet 的重建 / FEM / 学习型门控。"),
    ("二 · 特征修正与偏移诊断", "005", "010",
     "类别条件对齐、边界联合优化、可追溯三阶段；并审计特征可分性与工况偏移。"),
    ("三 · 物理引导分支", "011", "019",
     "时域 + 阶次包络双分支、物理阶次审计、三频带证据；最后用工况 2 少样本适配。"),
    ("四 · 融合、路由与工程化", "020", "023",
     "转速/阶次跟踪、物理引导双分支与类条件路由、记录级决策接口、healthy 专项。"),
]


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


def stage_titles() -> list[dict]:
    out = []
    for d in sorted(ROOT.iterdir()):
        if not (d.is_dir() and re.fullmatch(r"\d{3}", d.name)):
            continue
        p = d / "README.md"
        if not p.exists():
            continue
        lines = [l.strip() for l in read_text(p).splitlines() if l.strip()]
        title = ""
        for l in lines:
            if l.startswith("#"):
                title = l.lstrip("#").strip()
                break
        title = re.sub(r"^\d{3}\s*[:：]\s*", "", title)
        out.append({"id": d.name, "title": title})
    return out


def metrics_rows() -> list[dict]:
    p = MAT / "02_汇总表" / "汇报核心指标.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    keep = ("实验", "协议", "划分", "方法", "指标", "值", "n_files", "n_windows", "证据级别")
    return [{k: r.get(k, "") for k in keep} for r in rows]


def charts() -> list[dict]:
    d = MAT / "03_图表"
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.png")):
        stem = p.stem
        num, _, rest = stem.partition("_")
        out.append({"file": p.name, "num": num, "title": rest.replace("_", " · ")})
    return out


def qa_pairs() -> list[dict]:
    text = read_text(MAT / "00_汇报稿件" / "答辩问答.md")
    out, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("##"):
            if cur:
                out.append(cur)
            q = re.sub(r"^#+\s*\d+[.、]\s*", "", s).strip()
            cur = {"q": q, "a": ""}
        elif cur is not None and s:
            cur["a"] = (cur["a"] + " " + s).strip()
    if cur:
        out.append(cur)
    return out


def bullets_between(text: str, start: str) -> list[str]:
    """取某个 "## 标题" 之后到下一个 "##" 之前的 "- " 列表项。"""
    out, on = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("##"):
            on = start in s
            continue
        if on and s.startswith("- "):
            out.append(s[2:].strip())
    return out


def main() -> None:
    scope = read_text(MAT / "04_口径说明" / "可讲与不可讲的结论.md")
    limits_text = read_text(MAT / "04_口径说明" / "数据协议与限制.md")
    script = read_text(MAT / "00_汇报稿件" / "中文讲述稿.md")

    stages = stage_titles()
    by_id = {s["id"]: s for s in stages}
    phases = []
    for name, lo, hi, note in PHASES:
        items = [dict(by_id[i], status="") for i in sorted(by_id) if lo <= i <= hi]
        phases.append({"name": name, "note": note, "stages": items})

    data = {
        "kpis": KPI,
        "phases": phases,
        "metrics": metrics_rows(),
        "charts": charts(),
        "qa": qa_pairs(),
        "can_say": bullets_between(scope, "可以讲"),
        "cannot_say": bullets_between(scope, "不可讲"),
        "limits": [l for l in (x.strip() for x in limits_text.splitlines())
                   if l.startswith("-")][:0] or [
            l[2:].strip() for l in limits_text.splitlines() if l.strip().startswith("- ")
        ],
        "protocol": {
            "data": "WT-Planetary 40 条原始记录，5 类故障 × 工况 1/2 × 20/25/30/35 Hz",
            "main": "工况 1 的 20 条训练；工况 2 的 20 Hz 5 条校准、25 Hz 5 条 test、30/35 Hz 10 条 OOD",
            "history": "另有 25-file 历史协议（工况 1 内 20/25 训练、30 校准、35 test），不能与 40-file 混比",
            "unit": "统计独立单位是原始文件；窗口来自同一记录，不是独立样本",
        },
        "script": [p.strip() for p in script.split("\n\n") if p.strip() and not p.startswith("#")],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  stages {len(stages)} | metrics {len(data['metrics'])} | charts {len(data['charts'])}"
          f" | qa {len(data['qa'])} | can_say {len(data['can_say'])}")


if __name__ == "__main__":
    main()
