# src/dataset.py
from pathlib import Path
import re
import numpy as np
import torch
from torch.utils.data import Dataset


def load_raw_text(path: str | Path, encoding: str = "utf-8") -> str:
    path = Path(path)
    return path.read_text(encoding=encoding)


def preprocess_text(raw_text: str) -> str:
    text = raw_text

    # відрізаємо шапку до *** (якщо є)
    marker = "***"
    idx = text.find(marker)
    if idx != -1:
        text = text[idx + len(marker):]

    text = text.strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)

    text = text.replace("’", "'").replace("`", "'")

    text = text.lower()
    return text


def build_vocab(text: str):
    chars = sorted(list(set(text)))
    char2idx = {ch: i for i, ch in enumerate(chars)}
    idx2char = {i: ch for ch, i in char2idx.items()}
    return chars, char2idx, idx2char


def encode_text(text: str, char2idx: dict) -> np.ndarray:
    return np.array([char2idx[ch] for ch in text], dtype=np.int64)


class CharDataset(Dataset):
    def __init__(self, encoded_text: np.ndarray, seq_len: int = 100):
        self.data = encoded_text
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.data) - self.seq_len

    def __getitem__(self, idx: int):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
