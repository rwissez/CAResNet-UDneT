"""Browser smoke test for the operational UI on http://127.0.0.1:8503."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import numpy as np
from scipy.io import savemat
from diagnosis_platform import RUNS

HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screenshots"
SCREEN.mkdir(exist_ok=True)
before = {p.name for p in RUNS.glob("*.json")} if RUNS.exists() else set()

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True,
                                executable_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    page = browser.new_page(viewport={"width": 1440, "height": 980})
    page.goto("http://127.0.0.1:8503", wait_until="domcontentloaded")
    page.get_by_role("heading", name="诊断工作台").wait_for(timeout=30000)
    assert page.locator('[data-testid="stException"]').count() == 0
    page.get_by_role("button", name="开始诊断").click()
    page.get_by_role("button", name="导出完整诊断 JSON").wait_for(timeout=60000)
    assert page.locator('[data-testid="stException"]').count() == 0
    page.screenshot(path=str(SCREEN / "10_运营诊断工作台.png"), full_page=True)
    print("workspace inference: OK", flush=True)
    page.get_by_text("上传文件", exact=True).first.click()
    mat_file = HERE / ".qa_signal.mat"
    savemat(mat_file, {"vibration": np.vstack([np.sin(np.arange(8192)/30),
                                                 np.cos(np.arange(8192)/30)])})
    try:
        page.locator('input[type="file"]').set_input_files(str(mat_file))
        page.get_by_role("button", name="开始诊断").click()
        page.get_by_role("button", name="导出完整诊断 JSON").wait_for(timeout=60000)
        assert page.locator('[data-testid="stException"]').count() == 0
        print("MAT upload: OK", flush=True)
    finally:
        mat_file.unlink(missing_ok=True)
    for label, heading in [("实时监测", "实时监测"), ("智能 Agent", "智能诊断 Agent"),
                           ("告警中心", "告警中心"), ("诊断历史", "诊断历史"),
                           ("研究成果", "实验结果"), ("模型与系统", "模型与系统管理")]:
        page.locator('section[data-testid="stSidebar"]').get_by_text(label, exact=True).click()
        page.get_by_role("heading", name=heading).wait_for(timeout=30000)
        assert page.locator('[data-testid="stException"]').count() == 0, label
        if label == "实时监测":
            page.get_by_role("button", name="播放", exact=True).click()
            page.wait_for_timeout(1200)
            page.get_by_role("button", name="暂停", exact=True).click()
            assert page.locator('[data-testid="stException"]').count() == 0
        print(label, "OK", flush=True)
    page.screenshot(path=str(SCREEN / "11_运营模型管理.png"), full_page=True)
    browser.close()
for path in RUNS.glob("*.json"):
    if path.name not in before:
        path.unlink()
