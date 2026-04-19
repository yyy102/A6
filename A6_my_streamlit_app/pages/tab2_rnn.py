from __future__ import annotations

import pandas as pd
import streamlit as st

from models.rnn_model import generate_text, torch_runtime_status, train_rnn_model
from utils.helpers import set_global_seed
from utils.plotting import loss_history_frame


DEFAULT_RNN_TEXT = (
    "Language modeling is a sequence prediction problem. "
    "A character level recurrent network learns local spelling, rhythm, and short context. "
    "With a small corpus it will repeat patterns, drift, and expose its limitations in a visible way."
)


def render_rnn_tab() -> None:
    st.markdown(
        """
        <div class="mod-header">
          <div class="mod-icon green">🔁</div>
          <div class="mod-meta">
            <h2>从零训练 RNN 语言模型</h2>
            <p>使用 PyTorch 字符级 RNN/LSTM，配置超参数后启动训练，观察 Loss 曲线，并在训练完成后基于 Seed 生成文本。</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runtime_ok, runtime_msg = torch_runtime_status()
    if not runtime_ok:
        st.error(runtime_msg)
        return

    st.session_state.setdefault("rnn_train_text", DEFAULT_RNN_TEXT)
    st.session_state.setdefault("rnn_seed_text", "Language ")

    top_left, top_right = st.columns([1.2, 1.0], gap="large")
    with top_left:
        train_text = st.text_area("训练语料", key="rnn_train_text", height=220)

    with top_right:
        model_type = st.selectbox("模型类型", options=["RNN", "LSTM"])
        hidden_size = st.slider("Hidden Size", min_value=32, max_value=256, value=96, step=32)
        epochs = st.slider("Epochs", min_value=5, max_value=80, value=20, step=5)
        learning_rate = st.slider("Learning Rate", min_value=0.001, max_value=0.05, value=0.01, step=0.001, format="%.3f")
        seq_len = st.slider("Sequence Length", min_value=8, max_value=64, value=24, step=4)
        random_seed = st.number_input("随机种子", min_value=0, max_value=9999, value=42, step=1)

    progress_bar = st.progress(0)
    status_box = st.empty()

    if st.button("开始训练", type="primary", key="rnn_start_train"):
        if len(train_text.strip()) < 60:
            st.warning("训练语料过短，建议至少输入 60 个字符以上的文本。")
        else:
            set_global_seed(int(random_seed))

            def progress_callback(epoch: int, total: int, loss_value: float, history: list[float]) -> None:
                progress_bar.progress(epoch / total)
                status_box.info(f"Epoch {epoch}/{total} · Loss = {loss_value:.4f}")

            with st.spinner("正在训练字符级语言模型..."):
                bundle = train_rnn_model(
                    text=train_text,
                    hidden_size=hidden_size,
                    epochs=epochs,
                    lr=learning_rate,
                    model_type=model_type,
                    seq_len=seq_len,
                    progress_callback=progress_callback,
                )
            st.session_state["rnn_bundle"] = bundle
            st.session_state["rnn_loss_history"] = bundle["loss_history"]
            st.success("训练完成，模型已保存在当前会话状态中。")

    if st.session_state.get("rnn_loss_history"):
        st.markdown("#### Loss 历史")
        st.line_chart(loss_history_frame(st.session_state["rnn_loss_history"]))

    st.markdown("#### 文本生成")
    seed_col, gen_col = st.columns([1.2, 0.8], gap="large")
    with seed_col:
        seed_text = st.text_input("Seed", key="rnn_seed_text")
    with gen_col:
        gen_length = st.slider("生成长度", min_value=40, max_value=300, value=120, step=20)

    if st.button("生成文本", key="rnn_generate"):
        bundle = st.session_state.get("rnn_bundle")
        if not bundle:
            st.warning("请先完成训练，再进行文本生成。")
        else:
            st.session_state["rnn_generated_text"] = generate_text(bundle=bundle, seed=seed_text, length=gen_length)

    if st.session_state.get("rnn_generated_text"):
        st.code(st.session_state["rnn_generated_text"], language="text")

    bundle = st.session_state.get("rnn_bundle")
    if bundle:
        st.markdown("#### 当前模型状态")
        summary = pd.DataFrame(
            [
                {"字段": "模型类型", "值": bundle["model_type"]},
                {"字段": "词表大小", "值": bundle["vocab_size"]},
                {"字段": "Hidden Size", "值": bundle["hidden_size"]},
                {"字段": "Sequence Length", "值": bundle["seq_len"]},
                {"字段": "最终 Loss", "值": f"{bundle['loss_history'][-1]:.4f}"},
            ]
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
