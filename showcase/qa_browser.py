"""Browser acceptance check for the local research platform."""
from pathlib import Path

from playwright.sync_api import sync_playwright
import numpy as np
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screenshots"
SCREEN.mkdir(exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    page.goto("http://127.0.0.1:8502", wait_until="domcontentloaded")
    page.get_by_text("Trustworthy Gearbox", exact=False).first.wait_for(timeout=30000)
    pages = ["项目概览", "研究与技术", "实验结果", "系统架构", "诊断工作台", "智能体决策", "文档资源"]
    titles = ["Trustworthy Gearbox", "研究与技术", "实验结果", "系统架构", "交互式诊断工作台", "智能体决策中心", "文档与资源"]
    for idx, name in enumerate(pages):
        page.locator('section[data-testid="stSidebar"]').get_by_text(name, exact=True).click()
        page.wait_for_timeout(1500)
        page.locator("h1").filter(has_text=titles[idx]).first.wait_for(timeout=30000)
        assert page.locator('[data-testid="stException"]').count() == 0, name
        page.screenshot(path=str(SCREEN / f"{idx+1:02d}_{name}.png"), full_page=True)
        print(f"page {name}: OK", flush=True)

    page.locator('section[data-testid="stSidebar"]').get_by_text("实验结果", exact=True).click()
    page.get_by_text("Phase 2.5 E1 分类", exact=True).first.wait_for(timeout=10000)
    assert page.locator('[data-testid="stException"]').count() == 0
    for label in ("Phase 2.5 E2 不确定性", "Phase 2.5 E3 校准", "Phase 2.5 E3 记录聚合"):
        page.get_by_text(label, exact=True).first.click()
        page.wait_for_timeout(700)
        assert page.locator('[data-testid="stException"]').count() == 0, label
    print("results filters: OK", flush=True)

    page.locator('section[data-testid="stSidebar"]').get_by_text("诊断工作台", exact=True).click()
    page.locator("h1").filter(has_text="交互式诊断工作台").wait_for(timeout=30000)
    page.get_by_role("button", name="运行 M5 诊断").click()
    page.get_by_text("下载诊断 JSON").wait_for(timeout=60000)
    assert page.locator('[data-testid="stException"]').count() == 0
    with page.expect_download(timeout=15000) as download:
        page.get_by_text("下载诊断 JSON").click()
    assert download.value.suggested_filename == "m5_diagnosis.json"
    page.screenshot(path=str(SCREEN / "08_诊断结果.png"), full_page=True)
    print("M5 example inference and JSON export: OK", flush=True)

    page.get_by_text("上传信号", exact=True).first.click()
    page.locator('input[type="file"]').set_input_files(str(HERE / "assets/demo_data/healthy__N1_35.npy"))
    page.get_by_role("button", name="运行 M5 诊断").click()
    page.get_by_text("下载诊断 JSON").wait_for(timeout=60000)
    assert page.locator('[data-testid="stException"]').count() == 0
    print("NPY upload and inference: OK", flush=True)

    mat_file = HERE / ".qa_signal.mat"
    savemat(mat_file, {"vibration": np.sin(np.arange(8192, dtype=np.float32) / 30)})
    try:
        page.locator('input[type="file"]').set_input_files(str(mat_file))
        page.get_by_role("button", name="运行 M5 诊断").click()
        page.get_by_text("下载诊断 JSON").wait_for(timeout=60000)
        assert page.locator('[data-testid="stException"]').count() == 0
        print("MAT upload and inference: OK", flush=True)
    finally:
        mat_file.unlink(missing_ok=True)

    mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
    mobile.goto("http://127.0.0.1:8502", wait_until="domcontentloaded")
    mobile.locator("h1").filter(has_text="Trustworthy Gearbox").wait_for(timeout=30000)
    mobile.screenshot(path=str(SCREEN / "09_移动端.png"), full_page=True)
    print("mobile screenshot: OK", flush=True)
    browser.close()
