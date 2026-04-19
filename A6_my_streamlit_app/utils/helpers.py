from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils.caching import ensure_resource_registry


ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
DATA_DIR = ROOT_DIR / "data"


def inject_css() -> None:
    for css_name in ("style.css", "style_refined.css"):
        css_path = ASSETS_DIR / css_name
        if css_path.exists():
            st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    ensure_resource_registry()
    st.session_state.setdefault("rnn_bundle", None)
    st.session_state.setdefault("rnn_loss_history", [])
    st.session_state.setdefault("rnn_generated_text", "")
    st.session_state.setdefault("ngram_last_result", None)
    st.session_state.setdefault("ngram_last_error", "")
    st.session_state.setdefault("bert_results", None)
    st.session_state.setdefault("bert_error", "")
    st.session_state.setdefault("gpt2_generation_result", None)
    st.session_state.setdefault("gpt2_generation_error", "")
    st.session_state.setdefault("ppl_result_df", None)
    st.session_state.setdefault("ppl_error", "")


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def get_library_status() -> pd.DataFrame:
    rows = []
    modules = [
        ("streamlit", "Streamlit"),
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("nltk", "NLTK"),
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
    ]
    for module_name, label in modules:
        rows.append(
            {
                "组件": label,
                "状态": "可用" if _module_available(module_name) else "缺失",
                "说明": "导入正常" if _module_available(module_name) else "当前环境未安装",
            }
        )
    return pd.DataFrame(rows)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def load_demo_sentences() -> list[str]:
    demo_path = DATA_DIR / "demo_sentences.txt"
    if not demo_path.exists():
        return []
    return [line.strip() for line in demo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
