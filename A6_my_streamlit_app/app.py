from __future__ import annotations

import streamlit as st

from pages.tab1_ngram import render_ngram_tab
from pages.tab2_rnn import render_rnn_tab
from pages.tab3_pretrained_compare import render_pretrained_tab
from pages.tab4_perplexity import render_perplexity_tab
from utils.helpers import init_session_state, inject_css


st.set_page_config(
    page_title="语言模型训练与对比分析平台",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_header() -> None:
    st.markdown(
        """
        <header class="header">
          <div class="header-left">
            <div class="logo">LM</div>
            <span class="header-name">语言模型训练与对比分析平台</span>
          </div>
          <div class="header-right">
            <span class="pill">教学演示版</span>
            <span class="pill light">Streamlit</span>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero">
          <div class="hero-pill">交互式实验平台</div>
          <h1 class="hero-title">语言模型<br>训练与对比分析</h1>
          <p class="hero-sub">
            集成统计语言模型、RNN 训练、预训练模型对比与困惑度评价的教学实验平台
          </p>
          <div class="hero-modules">
            <span class="module-chip">n-gram 统计模型</span>
            <span class="module-chip">RNN/LSTM 训练</span>
            <span class="module-chip">BERT vs GPT-2</span>
            <span class="module-chip">困惑度评价</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_css()
    init_session_state()
    render_header()
    render_hero()

    tabs = st.tabs(
        [
            "n-gram 统计模型",
            "RNN 语言模型",
            "预训练模型对比",
            "困惑度评价",
        ]
    )

    with tabs[0]:
        render_ngram_tab()
    with tabs[1]:
        render_rnn_tab()
    with tabs[2]:
        render_pretrained_tab()
    with tabs[3]:
        render_perplexity_tab()


if __name__ == "__main__":
    main()
