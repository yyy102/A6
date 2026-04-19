from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from utils.text_preprocess import preprocess_text


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_CORPUS_PATH = DATA_DIR / "sample_corpus.txt"


def _build_corpus_bundle(text: str, source_name: str) -> dict[str, Any]:
    tokens = preprocess_text(text)
    if len(tokens) < 6:
        raise ValueError("语料过短，至少需要能够切分出若干 token 才能构建 n-gram 统计。")

    return {
        "source": source_name,
        "text": text,
        "tokens": tokens,
        "token_counts": Counter(tokens),
    }


def load_corpus(source: str, custom_text: str = "") -> dict[str, Any]:
    if source == "custom":
        if not custom_text.strip():
            raise ValueError("请输入语料文本。")
        return _build_corpus_bundle(custom_text, "手动输入语料")

    return _build_corpus_bundle(SAMPLE_CORPUS_PATH.read_text(encoding="utf-8"), "内置示例语料")


def _pad_tokens(tokens: list[str], n: int) -> list[str]:
    return ["<s>"] * (n - 1) + tokens + ["</s>"]


def build_ngram_counts(tokens: list[str], n: int) -> tuple[Counter, Counter]:
    padded = _pad_tokens(tokens, n)
    ngram_counts: Counter = Counter()
    context_counts: Counter = Counter()
    for idx in range(len(padded) - n + 1):
        ngram = tuple(padded[idx : idx + n])
        context = tuple(ngram[:-1])
        ngram_counts[ngram] += 1
        context_counts[context] += 1
    return ngram_counts, context_counts


def summarize_corpus(bundle: dict[str, Any], n: int) -> dict[str, Any]:
    ngram_counts, _ = build_ngram_counts(bundle["tokens"], n)
    bundle["ngram_counts"] = ngram_counts
    return {
        "token_count": len(bundle["tokens"]),
        "vocab_size": len(bundle["token_counts"]),
        "ngram_count": len(ngram_counts),
        "description": f"当前使用 {bundle['source']}，支持观察 {n}-gram 统计、句子概率与平滑对比。",
    }


def compute_sentence_probability(
    sentence: str,
    ngram_counts: Counter,
    context_counts: Counter,
    vocab_size: int,
    n: int,
    smoothing: bool = False,
) -> dict[str, Any]:
    tokens = preprocess_text(sentence)
    if not tokens:
        raise ValueError("测试句子不能为空。")

    padded = _pad_tokens(tokens, n)
    steps: list[dict[str, Any]] = []
    joint_probability = 1.0
    log_probability = 0.0
    unseen_count = 0

    for idx in range(len(padded) - n + 1):
        ngram = tuple(padded[idx : idx + n])
        context = tuple(ngram[:-1])
        n_count = ngram_counts.get(ngram, 0)
        c_count = context_counts.get(context, 0)

        if smoothing:
            probability = (n_count + 1) / (c_count + vocab_size)
        else:
            probability = 0.0 if c_count == 0 or n_count == 0 else n_count / c_count

        if probability == 0.0:
            unseen_count += 1
            joint_probability = 0.0
            log_probability = float("-inf")
        elif joint_probability != 0.0:
            joint_probability *= probability
            log_probability += math.log(probability)

        steps.append(
            {
                "context": " ".join(context),
                "next_token": ngram[-1],
                "count(context)": c_count,
                "count(ngram)": n_count,
                "probability": 0.0 if probability == 0.0 else round(probability, 8),
                "status": "未见事件" if n_count == 0 else "已见事件",
            }
        )

    return {
        "sentence": sentence,
        "joint_probability": joint_probability,
        "log_probability": log_probability,
        "unseen_count": unseen_count,
        "steps": pd.DataFrame(steps),
    }


def compare_smoothed_vs_unsmoothed(sentence: str, bundle: dict[str, Any], n: int) -> dict[str, Any]:
    ngram_counts, context_counts = build_ngram_counts(bundle["tokens"], n)
    vocab_size = len(bundle["token_counts"])
    bundle["ngram_counts"] = ngram_counts

    unsmoothed = compute_sentence_probability(sentence, ngram_counts, context_counts, vocab_size, n, smoothing=False)
    smoothed = compute_sentence_probability(sentence, ngram_counts, context_counts, vocab_size, n, smoothing=True)
    return {"unsmoothed": unsmoothed, "smoothed": smoothed}


def token_frequency_table(token_counts: Counter, limit: int = 20) -> pd.DataFrame:
    rows = [{"token": token, "count": count} for token, count in token_counts.most_common(limit)]
    return pd.DataFrame(rows)


def top_ngram_table(ngram_counts: Counter, limit: int = 20) -> pd.DataFrame:
    rows = [{"n-gram": " ".join(ngram), "count": count} for ngram, count in ngram_counts.most_common(limit)]
    return pd.DataFrame(rows)
