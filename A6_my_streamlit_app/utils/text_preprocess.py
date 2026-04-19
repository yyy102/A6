from __future__ import annotations

import re


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]")


def preprocess_text(text: str) -> list[str]:
    normalized = " ".join(text.strip().split()).lower()
    return TOKEN_PATTERN.findall(normalized)
