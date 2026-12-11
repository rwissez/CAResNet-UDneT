"""WindGear AI — Industrial Gearbox Intelligent Diagnostic Workstation."""
from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from workstation.backend_service import get_system_metadata  # noqa: E402
from workstation.pages import (  # noqa: E402
    dashboard,
    diagnostic_history,
    model_system,
    online_diagnosis,
    signal_analysis,
    trustworthiness_agent,
)
from workstation.report_store import ReportStore  # noqa: E402

st.set_page_config(
    page_title="WindGear Workstation · 齿轮箱智能诊断工作站",
    page_icon="⚙️",
    layout="wide",
)

st.markdown(
    """<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*=css] { font-family: 'DM Sans', 'Microsoft YaHei', sans-serif; }
    .block-container { max-width: 1440px; padding-top: 1.4rem; padding-bottom: 3rem; }
    section[data-testid=stSidebar] { background: #0f172a; color: #e2e8f0; }
    section[data-testid=stSidebar] * { color: #e2e8f0; }
    section[data-testid=stSidebar] code { background: #1e293b !important; color: #7dd3fc !important; padding: 1px 5px; border-radius: 4px; }
    div[data-testid="stMetricValue"] { font-size: 1.55rem; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_store() -> ReportStore:
    store = ReportStore()
    store.import_legacy_final_runs()
    return store


PAGES = {
    "1. 诊断总览 (Dashboard)": dashboard.render,
    "2. 在线诊断 (Online Diagnosis)": online_diagnosis.render,
    "3. 信号分析 (Signal Analysis)": signal_analysis.render,
    "4. 可信度与智能体 (Trustworthiness & Agent)": trustworthiness_agent.render,
    "5. 诊断历史 (Diagnostic History)": diagnostic_history.render,
    "6. 模型与系统 (Model & System)": model_system.render,
}


def main() -> None:
    store = get_store()
    sys_meta = get_system_metadata()

    with st.sidebar:
        st.markdown("## ⚙️ WindGear Workstation")
        st.caption("可信风电齿轮箱智能诊断工作站")

        if "page" not in st.session_state or st.session_state.page not in PAGES:
            st.session_state.page = "1. 诊断总览 (Dashboard)"

        selected = st.radio(
            "工作区导航",
            list(PAGES.keys()),
            key="page",
            label_visibility="collapsed",
        )
        st.divider()

        active_id = st.session_state.get("active_run_id")
        if active_id:
            meta_row = store.get_record_meta(active_id)
            if meta_row:
                st.caption(
                    f"**当前活动记录**\n\n"
                    f"- 文件：`{meta_row['upload_name']}`\n"
                    f"- 预测：`{meta_row['predicted_class']}`\n"
                    f"- 决策：`{meta_row['final_action']}`\n"
                    f"- ID：`{active_id}`"
                )
        else:
            st.caption("当前尚无活动诊断记录")

        st.divider()
        st.caption(
            f"引擎 `v{sys_meta['bundle_version']}` · 适配器 `v{sys_meta['adapter_version']}`\n\n"
            f"设备：`{sys_meta['compute_device']}`\n\n"
            "注：高转速 (>35 Hz) 属于实验性工况"
        )

    PAGES[selected](store)


if __name__ == "__main__":
    main()
