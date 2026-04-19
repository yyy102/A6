from __future__ import annotations

import streamlit as st

from models.ngram_model import (
    compare_smoothed_vs_unsmoothed,
    load_corpus,
    summarize_corpus,
    token_frequency_table,
    top_ngram_table,
)
from utils.plotting import probability_summary_frame


DEFAULT_SENTENCE = "language models can learn patterns from text"
DEFAULT_CORPUS = (
    "Language models estimate how likely a sentence is by studying repeated word patterns in a corpus. "
    "A small dataset can already reveal which words tend to appear together. "
    "Smoothing methods are useful because real test sentences often contain events that never appeared in training."
)


def render_ngram_tab() -> None:
    st.markdown(
        """
        <div class="mod-header">
          <div class="mod-icon blue">📊</div>
          <div class="mod-meta">
            <h2>n-gram 统计语言模型</h2>
            <p>构建 Bigram/Trigram 模型，统计词频与 n-gram 计数，并通过复选框切换是否启用 Add-one 平滑。</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("ngram_corpus_text", DEFAULT_CORPUS)
    st.session_state.setdefault("ngram_sentence", DEFAULT_SENTENCE)
    st.session_state.setdefault("ngram_smoothing", False)
    left, right = st.columns([1.0, 1.2], gap="large")

    with left:
        with st.form("ngram_form"):
            custom_text = st.text_area(
                "语料输入",
                key="ngram_corpus_text",
                height=220,
                placeholder="直接修改这里的默认段落即可自定义输入。",
            )
            n_value = st.selectbox(
                "n-gram 类型",
                options=[2, 3],
                format_func=lambda n: "Bigram" if n == 2 else "Trigram",
            )
            smoothing_enabled = st.checkbox(
                "开启 Add-one / Laplace Smoothing",
                key="ngram_smoothing",
            )
            test_sentence = st.text_input("测试句子", key="ngram_sentence")
            submitted = st.form_submit_button(
                "计算概率 / 输出结果",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            try:
                corpus_bundle = load_corpus(source="custom", custom_text=custom_text)
                corpus_stats = summarize_corpus(corpus_bundle, n_value)
                comparison = compare_smoothed_vs_unsmoothed(test_sentence, corpus_bundle, n_value)
                selected_key = "smoothed" if smoothing_enabled else "unsmoothed"
                st.session_state["ngram_last_result"] = {
                    "bundle": corpus_bundle,
                    "stats": corpus_stats,
                    "comparison": comparison,
                    "prob_frame": probability_summary_frame(comparison, smoothing=smoothing_enabled),
                    "n_value": n_value,
                    "smoothing_enabled": smoothing_enabled,
                    "selected_key": selected_key,
                }
                st.session_state["ngram_last_error"] = ""
            except ValueError as exc:
                st.session_state["ngram_last_result"] = None
                st.session_state["ngram_last_error"] = str(exc)

    with right:
        if st.session_state.get("ngram_last_error"):
            st.error(st.session_state["ngram_last_error"])
            return

        result = st.session_state.get("ngram_last_result")
        if not result:
            st.info("配置语料、n-gram 类型、平滑选项和测试句子后，点击“计算概率 / 输出结果”。")
            return

        corpus_bundle = result["bundle"]
        comparison = result["comparison"]
        corpus_stats = result["stats"]
        n_value = result["n_value"]
        smoothing_enabled = result["smoothing_enabled"]
        selected_label = "Add-one smoothing" if smoothing_enabled else "未平滑"

        st.markdown("#### 计算结果")
        c1, c2, c3 = st.columns(3)
        c1.metric("Token 数", corpus_stats["token_count"])
        c2.metric("词表大小", corpus_stats["vocab_size"])
        c3.metric(f"{n_value}-gram 数", corpus_stats["ngram_count"])
        st.caption(corpus_stats["description"])

        st.markdown("#### 句子概率结果")
        st.caption(f"当前计算方式：{selected_label}")
        st.dataframe(result["prob_frame"], use_container_width=True, hide_index=True)

        if not smoothing_enabled and comparison["unsmoothed"]["unseen_count"] > 0:
            st.warning(
                f"未平滑结果中检测到 {comparison['unsmoothed']['unseen_count']} 个未见 n-gram，"
                "联合概率会退化为 0。"
            )

    result = st.session_state.get("ngram_last_result")
    if not result:
        return

    corpus_bundle = result["bundle"]
    comparison = result["comparison"]
    smoothing_enabled = result["smoothing_enabled"]
    selected_key = result["selected_key"]
    selected_label = "Add-one 平滑分解" if smoothing_enabled else "未平滑分解"

    st.markdown("#### n-gram 统计与中间过程")
    table_col1, table_col2 = st.columns(2, gap="large")
    with table_col1:
        st.dataframe(token_frequency_table(corpus_bundle["token_counts"]), use_container_width=True, hide_index=True)
    with table_col2:
        st.dataframe(top_ngram_table(corpus_bundle["ngram_counts"]), use_container_width=True, hide_index=True)

    st.markdown(f"##### {selected_label}")
    st.dataframe(comparison[selected_key]["steps"], use_container_width=True, hide_index=True)
