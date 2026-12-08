#!/usr/bin/env bash
# 风电齿轮箱诊断 · 答辩展示（macOS / Linux）
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  风电齿轮箱诊断 · 答辩展示"
echo "============================================================"

PY=python3
command -v $PY >/dev/null 2>&1 || PY=python
command -v $PY >/dev/null 2>&1 || {
  echo "[错误] 没有找到 python3，请先安装 Python 3.10+"
  exit 1
}

$PY -c 'import sys; assert sys.version_info >= (3,10), sys.version' || {
  echo "[错误] 需要 Python 3.10 以上"
  exit 1
}

echo "[1/2] 检查依赖（第一次会下载，可能需要几分钟）..."
$PY -m pip install -q -r showcase/requirements.txt || {
  echo "[提示] 安装失败，可改用镜像："
  echo "    $PY -m pip install -r showcase/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple"
  exit 1
}

echo "[2/2] 启动前端..."
exec $PY showcase/run.py
