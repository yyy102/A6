from __future__ import annotations

import pandas as pd
import streamlit as st

from models.pretrained_model import (
    transformers_runtime_status,
    run_bert_mask_prediction,
    run_gpt2_generation,
)
from utils.caching import set_resource_status


DEFAULT_MASK_TEXT = "Deep learning models can [MASK] rich contextual patterns."
DEFAULT_PROMPT = (
    "Language models are useful in classrooms because they can generate examples, compare continuations, "
    "and help students understand how token prediction works in practice."
)


def render_pretrained_tab() -> None:
    st.markdown(
        """
        <div class="mod-header">
          <div class="mod-icon purple">🤖</div>
          <div class="mod-meta">
            <h2>预训练模型对比：BERT vs GPT-2</h2>
            <p>对比 Encoder-only 双向掩码语言模型（BERT）与 Decoder-only 单向自回归语言模型（GPT-2）的输入、输出与核心机制差异。</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runtime_ok, runtime_msg = transformers_runtime_status()
    if not runtime_ok:
        st.error(runtime_msg)
        return

    st.session_state.setdefault("bert_mask_text", DEFAULT_MASK_TEXT)
    st.session_state.setdefault("gpt2_prompt_text", DEFAULT_PROMPT)

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("#### BERT · Masked LM")
        mask_text = st.text_area("输入包含 [MASK] 的句子", key="bert_mask_text", height=160)
        if st.button("运行 BERT Top-k 预测", key="bert_run"):
            try:
                st.session_state["bert_results"] = run_bert_mask_prediction(mask_text)
                st.session_state["bert_error"] = ""
                set_resource_status("BERT Mask Pipeline", True, "已缓存或已成功加载")
            except Exception as exc:
                st.session_state["bert_results"] = None
                st.session_state["bert_error"] = str(exc)
                set_resource_status("BERT Mask Pipeline", False, str(exc))

        if st.session_state.get("bert_error"):
            st.error(f"BERT 推理失败：{st.session_state['bert_error']}")
        elif st.session_state.get("bert_results"):
            st.dataframe(pd.DataFrame(st.session_state["bert_results"]), use_container_width=True, hide_index=True)

    with right:
        st.markdown("#### GPT-2 · Causal LM")
        prompt = st.text_area("输入 Prompt", key="gpt2_prompt_text", height=160)
        max_new_tokens = st.slider("max_new_tokens", min_value=10, max_value=80, value=24, step=2)
        if st.button("运行 GPT-2 续写", key="gpt2_run"):
            try:
                st.session_state["gpt2_generation_result"] = run_gpt2_generation(prompt=prompt, max_new_tokens=max_new_tokens)
                st.session_state["gpt2_generation_error"] = ""
                set_resource_status("GPT-2 Generation Pipeline", True, "已缓存或已成功加载")
            except Exception as exc:
                st.session_state["gpt2_generation_result"] = None
                st.session_state["gpt2_generation_error"] = str(exc)
                set_resource_status("GPT-2 Generation Pipeline", False, str(exc))

        if st.session_state.get("gpt2_generation_error"):
            st.error(f"GPT-2 推理失败：{st.session_state['gpt2_generation_error']}")
        elif st.session_state.get("gpt2_generation_result"):
            st.text_area("生成结果", value=st.session_state["gpt2_generation_result"]["full_text"], height=220)

    st.markdown("#### 机制对比")
    compare_df = pd.DataFrame(
        [
            {"维度": "输入机制", "BERT": "句子中包含 [MASK]，同时利用左右上下文", "GPT-2": "给定左侧 prompt，逐 token 自回归生成"},
            {"维度": "上下文方向", "BERT": "双向编码", "GPT-2": "单向因果掩码"},
            {"维度": "典型任务", "BERT": "填空、分类、抽取", "GPT-2": "续写、开放生成"},
            {"维度": "输出形式", "BERT": "Top-k 候选词与分数", "GPT-2": "连续自然语言文本"},
        ]
    )
    st.dataframe(compare_df, use_container_width=True, hide_index=True)
