from __future__ import annotations

import streamlit as st


DEFAULT_RESOURCE_STATE = {
    "BERT Mask Pipeline": {"已加载": "否", "说明": "尚未触发"},
    "GPT-2 Generation Pipeline": {"已加载": "否", "说明": "尚未触发"},
    "GPT-2 Perplexity Model": {"已加载": "否", "说明": "尚未触发"},
    "RNN Session State": {"已加载": "否", "说明": "尚未训练"},
}


def ensure_resource_registry() -> None:
    if "resource_status" not in st.session_state:
        st.session_state["resource_status"] = DEFAULT_RESOURCE_STATE.copy()


def set_resource_status(name: str, ready: bool, detail: str) -> None:
    ensure_resource_registry()
    st.session_state["resource_status"][name] = {"已加载": "是" if ready else "否", "说明": detail}


def sync_rnn_status() -> None:
    ensure_resource_registry()
    trained = "rnn_bundle" in st.session_state and st.session_state["rnn_bundle"] is not None
    st.session_state["resource_status"]["RNN Session State"] = {
        "已加载": "是" if trained else "否",
        "说明": "模型已训练并保存在会话中" if trained else "尚未训练",
    }


def get_resource_rows() -> list[dict[str, str]]:
    sync_rnn_status()
    rows = []
    for name, meta in st.session_state["resource_status"].items():
        rows.append({"资源": name, "已加载": meta["已加载"], "说明": meta["说明"]})
    return rows
