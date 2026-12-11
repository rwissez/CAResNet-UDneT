"""Final desktop (1600x960) Playwright acceptance suite on port 8502 for WindGear Workstation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

SHOWCASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SHOWCASE_DIR.parent
RUNTIME_DIR = SHOWCASE_DIR / "runtime"
SCREEN_DIR = SHOWCASE_DIR / "screenshots_final"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def _clean_runtime_for_canonical_acceptance() -> None:
    """Remove temporary E2E test records while preserving frozen showcase/runtime/runs."""
    db_path = RUNTIME_DIR / "windgear_history.db"
    if db_path.exists():
        db_path.unlink()
    reports_dir = RUNTIME_DIR / "reports"
    if reports_dir.exists():
        for p in reports_dir.glob("*.json"):
            p.unlink()
    retained_dir = RUNTIME_DIR / "retained_signals"
    if retained_dir.exists():
        for p in retained_dir.iterdir():
            if p.is_file():
                p.unlink()


def _wait_for_port(port: int, timeout: float = 45.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit did not start on port {port} within {timeout}s")


def _wait_streamlit_idle(page, timeout: int = 20000) -> None:
    """Wait for Streamlit's top-right status spinner/running indicator to finish."""
    page.wait_for_timeout(350)
    try:
        status = page.locator('[data-testid="stStatusWidget"]')
        if status.count() > 0:
            status.first.wait_for(state="hidden", timeout=timeout)
    except Exception:
        pass
    page.wait_for_timeout(300)


def _assert_no_exceptions(page, stage: str) -> None:
    cnt = page.locator('[data-testid="stException"]').count()
    if cnt > 0:
        txt = page.locator('[data-testid="stException"]').first.inner_text()
        raise AssertionError(f"Streamlit exception on {stage}: {txt}")


def _assert_no_inference_error(page, stage: str) -> None:
    err_loc = page.locator('[data-testid="stAlert"]').filter(has_text="后端推理失败")
    if err_loc.count() > 0:
        raise AssertionError(f"Inference error alert on {stage}: {err_loc.first.inner_text()}")


def _nav(page, label: str, heading: str) -> None:
    page.locator('section[data-testid="stSidebar"]').get_by_text(label, exact=True).click()
    page.get_by_role("heading", name=heading).wait_for(timeout=30000)
    _wait_streamlit_idle(page)
    _assert_no_exceptions(page, label)


def _ensure_new_diag_expander_open(page) -> None:
    exp = page.locator('[data-testid="stExpander"]').filter(has_text="运行新诊断").first
    exp.wait_for(state="visible", timeout=15000)
    radio_loc = page.get_by_text("1. 信号输入方式", exact=True)
    if radio_loc.count() == 0 or not radio_loc.first.is_visible():
        exp.locator("summary").first.click()
        radio_loc.first.wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(400)


def _select_selectbox_option(page, label_substr: str, option_substr: str) -> None:
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label_substr).first
    box.locator('[role="combobox"]').first.click()
    page.wait_for_timeout(350)
    opt = page.locator(
        f'ul[role="listbox"] li:has-text("{option_substr}"), '
        f'[data-testid="stSelectboxVirtualDropdown"] [role="option"]:has-text("{option_substr}"), '
        f'[role="listbox"] [role="option"]:has-text("{option_substr}")'
    ).first
    opt.wait_for(state="visible", timeout=10000)
    opt.click()
    _wait_streamlit_idle(page)


def _get_process_rss_mb(pid: int) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Id {pid}).WorkingSet64 / 1MB",
            ],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out), 1)
    except Exception:
        return None


def _run_browser_checks(
    page,
    url: str,
    server_pid: int,
    results_summary: dict[str, object],
    page_errors: list[str],
) -> None:
    # 1. Initial empty Dashboard check
    page.goto(url, wait_until="domcontentloaded")
    page.get_by_role("heading", name="诊断总览 (Diagnostic Dashboard)").wait_for(timeout=30000)
    _wait_streamlit_idle(page)
    _assert_no_exceptions(page, "initial_dashboard")

    # 2. Online Diagnosis — negative validation check + 3 canonical real inferences
    _nav(page, "2. 在线诊断 (Online Diagnosis)", "在线诊断 (Online Diagnosis)")

    # 2a. Invalid speed validation check (speed_hz = 0)
    speed_input = page.get_by_label("输入轴转速 speed_hz / Hz（必填 > 0）")
    speed_input.fill("0")
    speed_input.press("Enter")
    _wait_streamlit_idle(page)
    assert page.get_by_text("必须提供大于 0 的转速 speed_hz", exact=False).is_visible()
    assert page.get_by_role("button", name="执行真实后端诊断").is_disabled()
    print("Invalid speed_hz=0 guard verified.", flush=True)

    # 2b. Record 1: Upload W2_25_10s_real.npy with speed=25, fs=48000
    speed_input.fill("25")
    speed_input.press("Enter")
    _wait_streamlit_idle(page)
    page.get_by_text("上传自定义振动文件 (.MAT / .NPY / .NPZ / .CSV)", exact=True).click()
    _wait_streamlit_idle(page)
    npy_sample = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy"
    page.locator('input[type="file"]').set_input_files(str(npy_sample))
    _wait_streamlit_idle(page)
    t0 = time.time()
    page.get_by_role("button", name="执行真实后端诊断").click()
    page.get_by_role("heading", name=re.compile(r"W2_25_10s_real\.npy")).wait_for(timeout=90000)
    _wait_streamlit_idle(page)
    _assert_no_exceptions(page, "online_W2_25_10s_real")
    _assert_no_inference_error(page, "online_W2_25_10s_real")
    t_npy = round(time.time() - t0, 2)
    txt1 = page.inner_text('[data-testid="stMain"]')
    assert "磨损 (wear)" in txt1 or "wear" in txt1.lower()
    assert "ACCEPT" in txt1
    results_summary["W2_25_10s_real.npy"] = {"ui_elapsed_sec": t_npy, "server_rss_mb": _get_process_rss_mb(server_pid)}
    print(f"Record 1 W2_25_10s_real.npy OK in {t_npy}s", flush=True)

    # 2c. Record 2: Run W2_25.MAT from verified local samples
    _ensure_new_diag_expander_open(page)
    page.get_by_text("选择本机验证样本（批处理文件）", exact=True).click()
    _wait_streamlit_idle(page)
    _ensure_new_diag_expander_open(page)
    _select_selectbox_option(page, "选择本地测试记录", "W2_25.MAT")
    _ensure_new_diag_expander_open(page)
    t0 = time.time()
    page.get_by_role("button", name="执行真实后端诊断").click()
    page.get_by_role("heading", name=re.compile(r"W2_25\.MAT")).wait_for(timeout=150000)
    _wait_streamlit_idle(page)
    _assert_no_exceptions(page, "online_W2_25_MAT")
    _assert_no_inference_error(page, "online_W2_25_MAT")
    t_w2 = round(time.time() - t0, 2)
    txt2 = page.inner_text('[data-testid="stMain"]')
    assert "磨损 (wear)" in txt2
    assert "ACCEPT" in txt2
    assert "重评估: 是" in txt2
    results_summary["W2_25.MAT"] = {"ui_elapsed_sec": t_w2, "server_rss_mb": _get_process_rss_mb(server_pid)}
    print(f"Record 2 W2_25.MAT OK in {t_w2}s", flush=True)

    # 2d. Record 3: Run R2_45.MAT (45 Hz high-speed experimental regime)
    _ensure_new_diag_expander_open(page)
    _select_selectbox_option(page, "选择本地测试记录", "R2_45.MAT")
    _ensure_new_diag_expander_open(page)
    t0 = time.time()
    page.get_by_role("button", name="执行真实后端诊断").click()
    page.get_by_role("heading", name=re.compile(r"R2_45\.MAT")).wait_for(timeout=150000)
    _wait_streamlit_idle(page)
    _assert_no_exceptions(page, "online_R2_45_MAT")
    _assert_no_inference_error(page, "online_R2_45_MAT")
    t_r2 = round(time.time() - t0, 2)
    txt3 = page.inner_text('[data-testid="stMain"]')
    assert "齿根裂纹 (root_crack)" in txt3
    assert "ACCEPT" in txt3
    assert "HIGH_SPEED_EXPERIMENTAL_REGIME" in txt3
    results_summary["R2_45.MAT"] = {"ui_elapsed_sec": t_r2, "server_rss_mb": _get_process_rss_mb(server_pid)}
    page.screenshot(path=str(SCREEN_DIR / "02_online_diagnosis.png"), full_page=True)
    print(f"Record 3 R2_45.MAT OK in {t_r2}s -> saved 02_online_diagnosis.png", flush=True)

    # 3. Signal Analysis — switch to W2_25.MAT (cached in RAM) & verify jump button updates slider!
    _nav(page, "3. 信号分析 (Signal Analysis)", "信号分析 (Signal Analysis)")
    _select_selectbox_option(page, "选择要检视的诊断记录", "W2_25.MAT")
    slider_before = page.locator('[role="slider"]').first.get_attribute("aria-valuenow")
    page.get_by_role("button", name="跳转最大预测熵窗口").click()
    _wait_streamlit_idle(page)
    page.wait_for_timeout(1200)
    _assert_no_exceptions(page, "signal_analysis_after_jump")
    slider_after = page.locator('[role="slider"]').first.get_attribute("aria-valuenow")
    assert int(slider_after) > 0 and slider_after != slider_before, (
        f"Expected slider jump from {slider_before} to >0 argmax entropy window, got {slider_after}"
    )
    plot_count = page.locator("div.js-plotly-plot").count()
    assert plot_count >= 5, f"Expected >=5 Plotly charts on Signal Analysis, got {plot_count}"
    page.screenshot(path=str(SCREEN_DIR / "03_signal_analysis.png"), full_page=True)
    results_summary["signal_analysis"] = {
        "slider_before": slider_before,
        "slider_after": slider_after,
        "plot_count": plot_count,
    }
    print(f"Page 3 Signal Analysis OK (jump {slider_before} -> {slider_after}, {plot_count} plots) -> saved 03_signal_analysis.png", flush=True)

    # 4. Trustworthiness & Agent — inspect W2_25.MAT before/after 16-rev comparison & save human review
    _nav(page, "4. 可信度与智能体 (Trustworthiness & Agent)", "可信度与智能体决策 (Trustworthiness & Agent)")
    txt4 = page.inner_text('[data-testid="stMain"]')
    assert "null (不可辨识)" in txt4
    assert "8 转初始状态 vs 16 转物理重评估对比" in txt4
    assert page.locator('[data-testid="stDataFrame"]').count() >= 3
    page.locator("textarea").fill("Final acceptance check: 16-rev reassessment resolved wear probability consistently with sideband evidence.")
    page.get_by_role("button", name="保存人工复核记录").click()
    page.get_by_text("人工复核标注已写入 SQLite 历史库", exact=False).wait_for(timeout=15000)
    _wait_streamlit_idle(page)
    _assert_no_exceptions(page, "trustworthiness_agent_after_review")
    page.screenshot(path=str(SCREEN_DIR / "04_trustworthiness_agent.png"), full_page=True)
    print("Page 4 Trustworthiness & Agent OK -> saved 04_trustworthiness_agent.png", flush=True)

    # 5. Diagnostic History — verify 3 records, JSON download export, selecting R2_45.MAT
    _nav(page, "5. 诊断历史 (Diagnostic History)", "诊断历史 (Diagnostic History)")
    page.get_by_role("button", name="导出结构化 JSON 报告").wait_for(timeout=15000)
    with page.expect_download(timeout=15000) as dl_info:
        page.get_by_role("button", name="导出结构化 JSON 报告").click()
    dl = dl_info.value
    exported = json.loads(Path(dl.path()).read_text(encoding="utf-8"))
    assert "backend_report" in exported and "frontend_metadata" in exported and "human_review" in exported
    _select_selectbox_option(page, "选择一条历史报告", "R2_45.MAT")
    page.screenshot(path=str(SCREEN_DIR / "05_diagnostic_history.png"), full_page=True)
    print("Page 5 Diagnostic History & JSON export OK -> saved 05_diagnostic_history.png", flush=True)

    # 6. Model & System — inspect bundle version, tables, high-speed disclaimer
    _nav(page, "6. 模型与系统 (Model & System)", "模型与系统 (Model & System)")
    txt6 = page.inner_text('[data-testid="stMain"]')
    assert "2.0.0" in txt6
    assert "HIGH_SPEED_EXPERIMENTAL_REGIME" in txt6
    assert "40–55 Hz" in txt6
    _assert_no_exceptions(page, "model_system")
    page.screenshot(path=str(SCREEN_DIR / "06_model_system.png"), full_page=True)
    print("Page 6 Model & System OK -> saved 06_model_system.png", flush=True)

    # 7. Dashboard — verify populated 3-record summary & capture 01_dashboard.png
    _nav(page, "1. 诊断总览 (Dashboard)", "诊断总览 (Diagnostic Dashboard)")
    page.wait_for_timeout(1200)
    _assert_no_exceptions(page, "dashboard_final")
    metrics_1 = page.locator('[data-testid="stMetricValue"]').all_inner_texts()
    assert metrics_1[0].strip() == "3", f"Expected 3 records on Dashboard, got {metrics_1}"
    assert int(metrics_1[1].strip()) >= 2, f"Expected >=2 reassessed records, got {metrics_1}"
    assert metrics_1[3].strip() == "1", f"Expected 1 high-speed record (>35Hz), got {metrics_1}"
    results_summary["dashboard_metrics"] = metrics_1
    page.screenshot(path=str(SCREEN_DIR / "01_dashboard.png"), full_page=True)
    print(f"Page 1 Final Dashboard OK ({metrics_1}) -> saved 01_dashboard.png", flush=True)

    if page_errors:
        raise AssertionError(f"Browser JS errors detected: {page_errors}")


def main() -> None:
    _clean_runtime_for_canonical_acceptance()
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in SCREEN_DIR.glob("*.png"):
        old_png.unlink()

    port = 8502
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUNTIME_DIR / "streamlit_acceptance.log"
    log_f = log_path.open("w", encoding="utf-8", errors="replace")

    proc = subprocess.Popen(
        [sys.executable, str(SHOWCASE_DIR / "run.py"), "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    results_summary: dict[str, object] = {}
    try:
        _wait_for_port(port, timeout=45.0)
        url = f"http://127.0.0.1:{port}"
        with sync_playwright() as pw:
            launch_kwargs = {"headless": True}
            if Path(CHROME_EXE).exists():
                launch_kwargs["executable_path"] = CHROME_EXE
            browser = pw.chromium.launch(**launch_kwargs)
            context = browser.new_context(viewport={"width": 1600, "height": 960}, accept_downloads=True)
            page = context.new_page()
            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            try:
                _run_browser_checks(page, url, proc.pid, results_summary, page_errors)
            except Exception:
                try:
                    page.screenshot(path=str(SCREEN_DIR / "debug_failure.png"), full_page=True)
                    print("DEBUG_FAILURE_BODY:", page.inner_text("body")[:2500], flush=True)
                except Exception:
                    pass
                raise
            finally:
                browser.close()
        print("ACCEPTANCE_SUMMARY:", json.dumps(results_summary, ensure_ascii=False), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        if log_txt:
            print("STREAMLIT LOG TAIL:\n" + log_txt[-2000:], flush=True)


if __name__ == "__main__":
    main()
