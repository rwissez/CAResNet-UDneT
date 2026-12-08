@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   风电齿轮箱诊断 · 答辩展示
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 没有找到 python。
  echo 请先安装 Python 3.10 或更高版本，安装时勾选 "Add Python to PATH"：
  echo     https://www.python.org/downloads/
  echo.
  pause
  exit /b 1
)

python -c "import sys; assert sys.version_info >= (3,10), sys.version" 2>nul
if errorlevel 1 (
  echo [错误] Python 版本太低，需要 3.10 以上。当前版本：
  python --version
  pause
  exit /b 1
)

echo [1/2] 检查依赖（第一次会下载，可能需要几分钟）...
python -m pip install -q -r showcase\requirements.txt
if errorlevel 1 (
  echo.
  echo [提示] 依赖安装失败，可以试试国内镜像：
echo     python -m pip install -r showcase\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  echo.
  pause
  exit /b 1
)

echo [2/2] 启动前端...
echo.
python showcase\run.py

echo.
echo 应用已退出。若上面有红色报错，把窗口内容截图发给负责人。
pause
