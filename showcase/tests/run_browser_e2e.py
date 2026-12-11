"""End-to-end Playwright browser acceptance test for the 6-page WindGear Workstation."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

SHOWCASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SHOWCASE_DIR.parent
SCREEN_DIR = SHOWCASE_DIR / "screenshots_workstation"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def _wait_for_port(port: int, timeout: float = 45.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit did not start on port {port} within {timeout}s")


def _assert_no_exceptions(page, stage: str) -> None:
    cnt = page.locator('[data-testid="stException"]').count()
    if cnt > 0:
        txt = page.locator('[data-testid="stException"]').first.inner_text()
        raise AssertionError(f"Streamlit exception on {stage}: {txt}")


def _nav(page, label: str, heading: str) -> None:
    page.locator('section[data-testid="stSidebar"]').get_by_text(label, exact=True).click()
    page.get_by_role("heading", name=heading).wait_for(timeout=30000)
    page.wait_for_timeout(1200)
    _assert_no_exceptions(page, label)


def main() -> None:
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    port = 8509
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        [sys.executable, str(SHOWCASE_DIR / "run.py"), "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_port(port, timeout=45.0)
        url = f"http://127.0.0.1:{port}"
        with sync_playwright() as pw:
            launch_kwargs = {"headless": True}
            if Path(CHROME_EXE).exists():
                launch_kwargs["executable_path"] = CHROME_EXE
            browser = pw.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 980})
            page_errors = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(url, wait_until="domcontentloaded")
            try:
                page.get_by_role("heading", name="诊断总览 (Diagnostic Dashboard)").wait_for(timeout=30000)
            except Exception:
                page.screenshot(path=str(SCREEN_DIR / "failure_init.png"), full_page=True)
                print("BODY:", page.inner_text("body")[:1500], flush=True)
                raise
            (SCREEN_DIR / "failure_init.png").unlink(missing_ok=True)
            page.wait_for_timeout(1200)
            _assert_no_exceptions(page, "initial_dashboard")

            # Page 2: Online Diagnosis — upload W2_25_10s_real.npy and run real inference
            _nav(page, "2. 在线诊断 (Online Diagnosis)", "在线诊断 (Online Diagnosis)")
            page.get_by_text("上传自定义振动文件 (.MAT / .NPY / .NPZ / .CSV)", exact=True).click()
            npy_sample = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy"
            page.locator('input[type="file"]').set_input_files(str(npy_sample))
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="执行真实后端诊断").click()
            page.get_by_text("已写入 SQLite 诊断历史", exact=False).wait_for(timeout=120000)
            page.wait_for_timeout(1500)
            _assert_no_exceptions(page, "online_diagnosis_after_run")
            assert "wear" in page.content().lower()
            assert "ACCEPT" in page.content()
            page.screenshot(path=str(SCREEN_DIR / "02_online_diagnosis.png"), full_page=True)
            print("Page 2 Online Diagnosis E2E: OK", flush=True)

            # Page 3: Signal Analysis — linked suspicious window jump & charts
            _nav(page, "3. 信号分析 (Signal Analysis)", "信号分析 (Signal Analysis)")
            page.get_by_role("button", name="跳转最大预测熵窗口").click()
            page.wait_for_timeout(1800)
            _assert_no_exceptions(page, "signal_analysis_after_jump")
            plot_count = page.locator("div.js-plotly-plot").count()
            assert plot_count >= 5, f"Expected >=5 Plotly charts on Signal Analysis, got {plot_count}"
            page.screenshot(path=str(SCREEN_DIR / "03_signal_analysis.png"), full_page=True)
            print(f"Page 3 Signal Analysis E2E ({plot_count} Plotly charts): OK", flush=True)

            # Page 4: Trustworthiness & Agent — check decision rules & save human review
            _nav(page, "4. 可信度与智能体 (Trustworthiness & Agent)", "可信度与智能体决策 (Trustworthiness & Agent)")
            assert "null (不可辨识)" in page.content()
            page.locator("textarea").fill("Playwright E2E verified: wear sidebands consistent with backend decision.")
            page.get_by_role("button", name="保存人工复核记录").click()
            page.get_by_text("人工复核标注已写入 SQLite 历史库", exact=False).wait_for(timeout=15000)
            page.wait_for_timeout(1000)
            _assert_no_exceptions(page, "trustworthiness_agent_after_review")
            page.screenshot(path=str(SCREEN_DIR / "04_trustworthiness_agent.png"), full_page=True)
            print("Page 4 Trustworthiness & Agent E2E: OK", flush=True)

            # Page 5: Diagnostic History — check table, export button, comparison
            _nav(page, "5. 诊断历史 (Diagnostic History)", "诊断历史 (Diagnostic History)")
            page.get_by_role("button", name="导出结构化 JSON 报告").wait_for(timeout=15000)
            page.wait_for_timeout(1200)
            _assert_no_exceptions(page, "diagnostic_history")
            page.screenshot(path=str(SCREEN_DIR / "05_diagnostic_history.png"), full_page=True)
            print("Page 5 Diagnostic History E2E: OK", flush=True)

            # Page 6: Model & System — check bundle version & experimental speed warning
            _nav(page, "6. 模型与系统 (Model & System)", "模型与系统 (Model & System)")
            assert "2.0.0" in page.content()
            assert "HIGH_SPEED_EXPERIMENTAL_REGIME" in page.content()
            page.wait_for_timeout(1000)
            _assert_no_exceptions(page, "model_system")
            page.screenshot(path=str(SCREEN_DIR / "06_model_system.png"), full_page=True)
            print("Page 6 Model & System E2E: OK", flush=True)

            # Return to Page 1 Dashboard — capture populated dashboard screenshot
            _nav(page, "1. 诊断总览 (Dashboard)", "诊断总览 (Diagnostic Dashboard)")
            page.wait_for_timeout(1500)
            _assert_no_exceptions(page, "dashboard_populated")
            page.screenshot(path=str(SCREEN_DIR / "01_dashboard.png"), full_page=True)
            print("Page 1 Dashboard E2E: OK", flush=True)

            if page_errors:
                raise AssertionError(f"Browser JS page errors detected: {page_errors}")
            browser.close()
    finally:
        proc.terminate()
        try:
            out_s, err_s = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out_s, err_s = proc.communicate()
        if out_s:
            print("STREAMLIT STDOUT:", out_s[-1000:], flush=True)
        if err_s:
            print("STREAMLIT STDERR:", err_s[-1000:], flush=True)


if __name__ == "__main__":
    main()
