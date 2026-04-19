from __future__ import annotations

import math
import os

import pandas as pd
import streamlit as st


def perplexity_runtime_status() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:
        return False, f"GPT-2 PPL 计算依赖不可用：{exc}"
    return True, "GPT-2 PPL 运行依赖已就绪。"


def _hf_kwargs() -> dict[str, bool]:
    local_only = os.getenv("HF_LOCAL_FILES_ONLY", "0") == "1"
    return {"local_files_only": local_only}


@st.cache_resource(show_spinner=False)
def load_gpt2_model_and_tokenizer(model_name: str = "gpt2"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = _hf_kwargs()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    _ = torch
    return model, tokenizer


def compute_sentence_loss(text: str, model, tokenizer) -> dict[str, float | int | str]:
    import torch

    encoded = tokenizer(text, return_tensors="pt")
    if int(encoded["input_ids"].shape[1]) < 2:
        raise ValueError(f"句子过短，无法计算稳定的 PPL：{text}")

    with torch.no_grad():
        outputs = model(**encoded, labels=encoded["input_ids"])
    loss_value = float(outputs.loss.item())
    ppl_value = math.exp(min(loss_value, 20))
    return {
        "句子": text,
        "Token 数": int(encoded["input_ids"].shape[1]),
        "Loss": round(loss_value, 4),
        "PPL": round(ppl_value, 4),
        "备注": "PPL 越低越容易预测",
    }


def batch_evaluate_ppl(raw_text: str) -> pd.DataFrame:
    sentences = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not sentences:
        raise ValueError("请至少输入一句待评估文本。")

    model, tokenizer = load_gpt2_model_and_tokenizer()
    rows = []
    for idx, sentence in enumerate(sentences, start=1):
        row = {"ID": idx}
        row.update(compute_sentence_loss(sentence, model, tokenizer))
        rows.append(row)
    return pd.DataFrame(rows)
