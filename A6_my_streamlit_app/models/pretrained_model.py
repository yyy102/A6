from __future__ import annotations

import os

import streamlit as st


def transformers_runtime_status() -> tuple[bool, str]:
    try:
        import transformers  # noqa: F401
    except Exception as exc:
        return False, f"Transformers 不可用：{exc}"
    return True, "Transformers 已就绪。"


def _hf_kwargs() -> dict[str, bool]:
    local_only = os.getenv("HF_LOCAL_FILES_ONLY", "0") == "1"
    return {"local_files_only": local_only}


@st.cache_resource(show_spinner=False)
def load_fill_mask_pipeline(model_name: str = "bert-base-uncased"):
    from transformers import AutoModelForMaskedLM, AutoTokenizer, pipeline

    kwargs = _hf_kwargs()
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    model = AutoModelForMaskedLM.from_pretrained(model_name, **kwargs)
    return pipeline("fill-mask", model=model, tokenizer=tokenizer)


@st.cache_resource(show_spinner=False)
def load_gpt2_generation_pipeline(model_name: str = "gpt2"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    kwargs = _hf_kwargs()
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return generator


def run_bert_mask_prediction(text: str, top_k: int = 5) -> list[dict[str, str | float]]:
    if "[MASK]" not in text:
        raise ValueError("BERT 输入中需要包含 [MASK] 占位符。")

    pipe = load_fill_mask_pipeline()
    outputs = pipe(text, top_k=top_k)
    results: list[dict[str, str | float]] = []
    for item in outputs:
        results.append(
            {
                "候选词": item["token_str"].strip(),
                "score": round(float(item["score"]), 6),
                "补全后句子": item["sequence"],
            }
        )
    return results


def run_gpt2_generation(prompt: str, max_new_tokens: int = 20) -> dict[str, str]:
    if not prompt.strip():
        raise ValueError("GPT-2 prompt 不能为空。")

    generator = load_gpt2_generation_pipeline()
    tokenizer = generator.tokenizer
    outputs = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.9,
        top_p=0.92,
        num_return_sequences=1,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    continuation = outputs[0]["generated_text"]
    return {
        "prompt": prompt,
        "continuation": continuation,
        "full_text": f"{prompt}{continuation}",
    }
