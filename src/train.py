from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .data import ReviewDataset, TOPICS
from .models import HMMTopicClassifier


@dataclass
class TrainResult:
    name: str
    accuracy: float
    report: str
    confusion: list[list[int]]
    model: object


def train_neural_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 12,
    lr: float = 1e-3,
) -> TrainResult:
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        for token_ids, lengths, labels in train_loader:
            token_ids = token_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    y_true, y_pred = evaluate_neural(model, test_loader, device)
    return _pack_result(name, y_true, y_pred, model)


@torch.no_grad()
def evaluate_neural(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    model.eval()
    y_true, y_pred = [], []
    for token_ids, lengths, labels in loader:
        token_ids = token_ids.to(device)
        lengths = lengths.to(device)
        logits = model(token_ids, lengths)
        preds = logits.argmax(dim=1).cpu().tolist()
        y_true.extend(labels.tolist())
        y_pred.extend(preds)
    return y_true, y_pred


def train_hmm(
    train_pairs: list[tuple[str, str]],
    test_pairs: list[tuple[str, str]],
    n_states: int = 3,
) -> TrainResult:
    model = HMMTopicClassifier(n_states=n_states)
    model.fit([text for text, _ in train_pairs], [topic for _, topic in train_pairs])
    pred_names = model.predict([text for text, _ in test_pairs])
    y_true = [TOPICS.index(topic) for _, topic in test_pairs]
    y_pred = [TOPICS.index(name) for name in pred_names]
    return _pack_result("HMM", y_true, y_pred, model)


def _pack_result(name: str, y_true: list[int], y_pred: list[int], model: object) -> TrainResult:
    return TrainResult(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        report=classification_report(
            y_true,
            y_pred,
            labels=list(range(len(TOPICS))),
            target_names=TOPICS,
            zero_division=0,
        ),
        confusion=confusion_matrix(y_true, y_pred, labels=list(range(len(TOPICS)))).tolist(),
        model=model,
    )


def make_loaders(
    train_ds: ReviewDataset,
    test_ds: ReviewDataset,
    batch_size: int = 16,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def format_confusion(matrix: list[list[int]]) -> str:
    header = "true\\pred".ljust(22) + "".join(topic[:10].rjust(12) for topic in TOPICS)
    lines = [header]
    array = np.array(matrix)
    for i, topic in enumerate(TOPICS):
        row = topic[:20].ljust(22) + "".join(str(int(v)).rjust(12) for v in array[i])
        lines.append(row)
    return "\n".join(lines)
