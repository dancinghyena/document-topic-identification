from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from .data import tokenize

CellName = Literal["rnn", "lstm", "gru"]


class RecurrentClassifier(nn.Module):
    """Shared encoder for vanilla RNN, LSTM, and GRU topic classifiers."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
        cell: CellName = "lstm",
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.cell = cell
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(token_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        max_len = outputs.size(1)
        lengths = lengths.to(outputs.device)
        mask = (torch.arange(max_len, device=outputs.device)[None, :] < lengths[:, None]).unsqueeze(-1).float()
        pooled = (outputs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.dropout(pooled))


class RNNClassifier(RecurrentClassifier):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["cell"] = "rnn"
        super().__init__(*args, **kwargs)


class LSTMClassifier(RecurrentClassifier):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["cell"] = "lstm"
        super().__init__(*args, **kwargs)


class GRUClassifier(RecurrentClassifier):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["cell"] = "gru"
        super().__init__(*args, **kwargs)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
        max_len: int = 40,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(embed_dim, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        pad_mask = token_ids == self.pad_idx
        x = self.embedding(token_ids) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_encoding(x)
        encoded = self.encoder(self.dropout(x), src_key_padding_mask=pad_mask)
        mask = (~pad_mask).unsqueeze(-1).float()
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.dropout(pooled))


class DiscreteHMM:
    """First-order discrete HMM with Baum-Welch training and a log-space forward pass."""

    def __init__(self, n_states: int, n_symbols: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.n_states = n_states
        self.n_symbols = n_symbols
        self.start = self._normalize(rng.random(n_states) + 0.1)
        self.trans = self._normalize(rng.random((n_states, n_states)) + 0.1)
        self.emit = self._normalize(rng.random((n_states, n_symbols)) + 0.1)

    @staticmethod
    def _normalize(matrix: np.ndarray, axis: int = -1) -> np.ndarray:
        return matrix / matrix.sum(axis=axis, keepdims=True)

    def _forward(self, seq: list[int]) -> tuple[np.ndarray, float]:
        t_len = len(seq)
        log_alpha = np.full((t_len, self.n_states), -np.inf)
        log_start = np.log(self.start + 1e-12)
        log_trans = np.log(self.trans + 1e-12)
        log_emit = np.log(self.emit + 1e-12)
        log_alpha[0] = log_start + log_emit[:, seq[0]]
        for t in range(1, t_len):
            log_alpha[t] = log_emit[:, seq[t]] + np.logaddexp.reduce(
                log_alpha[t - 1][:, None] + log_trans, axis=0
            )
        log_prob = float(np.logaddexp.reduce(log_alpha[-1]))
        return log_alpha, log_prob

    def _backward(self, seq: list[int]) -> np.ndarray:
        t_len = len(seq)
        log_beta = np.zeros((t_len, self.n_states))
        log_trans = np.log(self.trans + 1e-12)
        log_emit = np.log(self.emit + 1e-12)
        for t in range(t_len - 2, -1, -1):
            log_beta[t] = np.logaddexp.reduce(
                log_trans + log_emit[:, seq[t + 1]] + log_beta[t + 1],
                axis=1,
            )
        return log_beta

    def score(self, seq: list[int]) -> float:
        if not seq:
            return -1e9
        return self._forward(seq)[1]

    def fit(self, sequences: list[list[int]], n_iter: int = 15) -> "DiscreteHMM":
        sequences = [seq if seq else [0] for seq in sequences]
        for _ in range(n_iter):
            start_acc = np.zeros(self.n_states)
            trans_acc = np.zeros_like(self.trans)
            emit_acc = np.zeros_like(self.emit) + 1e-2
            log_trans = np.log(self.trans + 1e-12)
            log_emit = np.log(self.emit + 1e-12)
            for seq in sequences:
                log_alpha, log_prob = self._forward(seq)
                log_beta = self._backward(seq)
                log_gamma = log_alpha + log_beta - log_prob
                gamma = np.exp(log_gamma)
                start_acc += gamma[0]
                for t in range(len(seq)):
                    emit_acc[:, seq[t]] += gamma[t]
                for t in range(len(seq) - 1):
                    log_xi = (
                        log_alpha[t][:, None]
                        + log_trans
                        + log_emit[:, seq[t + 1]]
                        + log_beta[t + 1]
                        - log_prob
                    )
                    trans_acc += np.exp(log_xi)
            self.start = self._normalize(start_acc + 1e-2)
            self.trans = self._normalize(trans_acc + 1e-2)
            self.emit = self._normalize(emit_acc)
        return self


class HMMTopicClassifier:
    """One discrete HMM per topic; assign the topic with the highest P(document | topic)."""

    def __init__(self, n_states: int = 3, n_iter: int = 12, random_state: int = 42) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self.token_to_id: dict[str, int] = {}
        self.classes_: list[str] = []
        self.models: dict[str, DiscreteHMM] = {}

    def _build_vocab(self, texts: list[str]) -> None:
        vocab = sorted({token for text in texts for token in tokenize(text)})
        self.token_to_id = {token: i for i, token in enumerate(vocab)}
        self.token_to_id.setdefault("<unk>", len(self.token_to_id))

    def _encode(self, text: str) -> list[int]:
        unk = self.token_to_id["<unk>"]
        return [self.token_to_id.get(token, unk) for token in tokenize(text)] or [unk]

    def fit(self, texts: list[str], labels: list[str]) -> "HMMTopicClassifier":
        self._build_vocab(texts)
        self.classes_ = sorted(set(labels))
        n_symbols = len(self.token_to_id)
        by_class: dict[str, list[list[int]]] = {label: [] for label in self.classes_}
        for text, label in zip(texts, labels):
            by_class[label].append(self._encode(text))
        for i, label in enumerate(self.classes_):
            model = DiscreteHMM(self.n_states, n_symbols, seed=self.random_state + i)
            model.fit(by_class[label], n_iter=self.n_iter)
            self.models[label] = model
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        scores = np.zeros((len(texts), len(self.classes_)))
        for i, text in enumerate(texts):
            seq = self._encode(text)
            for j, label in enumerate(self.classes_):
                scores[i, j] = self.models[label].score(seq)
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(np.clip(scores, -50, 50))
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[str]:
        probs = self.predict_proba(texts)
        return [self.classes_[int(np.argmax(row))] for row in probs]
