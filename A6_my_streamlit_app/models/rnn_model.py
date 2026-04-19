from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover - graceful fallback for missing torch
    torch = None
    nn = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


if nn is not None:
    class CharRNNModel(nn.Module):
        def __init__(self, vocab_size: int, hidden_size: int) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
            self.proj = nn.Linear(hidden_size, vocab_size)

        def forward(self, x: torch.Tensor, hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            embedded = self.embedding(x)
            output, hidden = self.rnn(embedded, hidden)
            return self.proj(output), hidden


    class CharLSTMModel(nn.Module):
        def __init__(self, vocab_size: int, hidden_size: int) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.rnn = nn.LSTM(hidden_size, hidden_size, batch_first=True)
            self.proj = nn.Linear(hidden_size, vocab_size)

        def forward(
            self,
            x: torch.Tensor,
            hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            embedded = self.embedding(x)
            output, hidden = self.rnn(embedded, hidden)
            return self.proj(output), hidden
else:
    class CharRNNModel:  # pragma: no cover - used only when torch is missing
        pass


    class CharLSTMModel:  # pragma: no cover - used only when torch is missing
        pass


def torch_runtime_status() -> tuple[bool, str]:
    if torch is None or nn is None:
        return False, f"PyTorch 不可用：{TORCH_IMPORT_ERROR}"
    return True, "PyTorch 已就绪。"


def _ensure_torch() -> None:
    ok, message = torch_runtime_status()
    if not ok:
        raise RuntimeError(message)


def build_char_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    symbols = sorted(set(text))
    char2idx = {char: idx for idx, char in enumerate(symbols)}
    idx2char = {idx: char for char, idx in char2idx.items()}
    return char2idx, idx2char


def encode_text(text: str, char2idx: dict[str, int]) -> list[int]:
    return [char2idx[char] for char in text if char in char2idx]


def create_sequence_dataset(encoded_text: list[int], seq_len: int) -> tuple[list[list[int]], list[list[int]]]:
    features: list[list[int]] = []
    labels: list[list[int]] = []
    for idx in range(len(encoded_text) - seq_len):
        features.append(encoded_text[idx : idx + seq_len])
        labels.append(encoded_text[idx + 1 : idx + seq_len + 1])
    return features, labels


def train_rnn_model(
    text: str,
    hidden_size: int,
    epochs: int,
    lr: float,
    model_type: str,
    seq_len: int,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    _ensure_torch()
    if len(text.strip()) < seq_len + 2:
        raise ValueError("训练文本长度不足，请提供更长的语料或调小 sequence length。")

    char2idx, idx2char = build_char_vocab(text)
    encoded = encode_text(text, char2idx)
    features, labels = create_sequence_dataset(encoded, seq_len)
    if not features:
        raise ValueError("训练样本为空，请增加语料长度。")

    x_tensor = torch.tensor(features, dtype=torch.long)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    vocab_size = len(char2idx)
    model = CharLSTMModel(vocab_size, hidden_size) if model_type == "LSTM" else CharRNNModel(vocab_size, hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    batch_size = min(64, len(x_tensor))
    loss_history: list[float] = []

    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(len(x_tensor))
        epoch_loss = 0.0
        batches = 0

        for offset in range(0, len(x_tensor), batch_size):
            batch_idx = permutation[offset : offset + batch_size]
            xb = x_tensor[batch_idx]
            yb = y_tensor[batch_idx]
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits.reshape(-1, vocab_size), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        loss_history.append(avg_loss)
        if progress_callback is not None:
            progress_callback(epoch + 1, epochs, avg_loss, loss_history)

    return {
        "model": model.eval(),
        "char2idx": char2idx,
        "idx2char": idx2char,
        "loss_history": loss_history,
        "model_type": model_type,
        "hidden_size": hidden_size,
        "seq_len": seq_len,
        "vocab_size": vocab_size,
    }


def generate_text(bundle: dict[str, Any], seed: str, length: int, temperature: float = 0.9) -> str:
    _ensure_torch()
    model = bundle["model"]
    char2idx = bundle["char2idx"]
    idx2char = bundle["idx2char"]
    available_seed = "".join(char for char in seed if char in char2idx)
    if not available_seed:
        available_seed = next(iter(char2idx))

    model.eval()
    generated = available_seed
    hidden = None
    seed_ids = [char2idx[char] for char in available_seed]

    with torch.no_grad():
        for char_id in seed_ids[:-1]:
            _, hidden = model(torch.tensor([[char_id]], dtype=torch.long), hidden)

        current_id = seed_ids[-1]
        for _ in range(length):
            logits, hidden = model(torch.tensor([[current_id]], dtype=torch.long), hidden)
            next_logits = logits[0, -1] / temperature
            probs = torch.softmax(next_logits, dim=-1)
            current_id = int(torch.multinomial(probs, num_samples=1).item())
            generated += idx2char[current_id]

    return generated
