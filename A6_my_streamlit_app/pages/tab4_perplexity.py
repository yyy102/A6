from __future__ import annotations

import streamlit as st

from models.perplexity_model import batch_evaluate_ppl, perplexity_runtime_status
from utils.caching import set_resource_status
from utils.helpers import load_demo_sentences


DEFAULT_PPL_TEXT = "\n".join(load_demo_sentences())


def render_perplexity_tab() -> None:
    st.markdown(
        """
        <div class="mod-header">
          <div class="mod-icon orange">📉</div>
          <div class="mod-meta">
            <h2>困惑度（Perplexity）批量评价</h2>
            <p>基于 GPT-2 计算多条句子的交叉熵损失与 PPL = exp(Loss)，PPL 越低表示模型越容易预测该句子。</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runtime_ok, runtime_msg = perplexity_runtime_status()
    if not runtime_ok:
        st.error(runtime_msg)
        return

    st.session_state.setdefault("ppl_input_text", DEFAULT_PPL_TEXT)

    raw_text = st.text_area(
        "多句输入（一行一句）",
        key="ppl_input_text",
        height=220,
        placeholder="直接修改这里的默认段落即可自定义输入。",
    )

    if st.button("计算 GPT-2 困惑度", type="primary", key="ppl_run"):
        try:
            result_df = batch_evaluate_ppl(raw_text)
            st.session_state["ppl_result_df"] = result_df
            st.session_state["ppl_error"] = ""
            set_resource_status("GPT-2 Perplexity Model", True, "已缓存或已成功加载")
        except Exception as exc:
            st.session_state["ppl_result_df"] = None
            st.session_state["ppl_error"] = str(exc)
            set_resource_status("GPT-2 Perplexity Model", False, str(exc))

    st.info("PPL 越低，表示模型越容易预测该句子的下一个 token；PPL 越高，表示该句子对模型更“意外”。")

    if st.session_state.get("ppl_error"):
        st.error(f"PPL 计算失败：{st.session_state['ppl_error']}")
    elif st.session_state.get("ppl_result_df") is not None:
        result_df = st.session_state["ppl_result_df"]
        st.dataframe(result_df, use_container_width=True, hide_index=True)
        best_row = result_df.loc[result_df["PPL"].idxmin()]
        worst_row = result_df.loc[result_df["PPL"].idxmax()]
        st.success(f"最低 PPL 句子：{best_row['句子']}")
        st.warning(f"最高 PPL 句子：{worst_row['句子']}")
