from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

PAD, UNK, EOS = "<pad>", "<unk>", "<eos>"
TOPICS = [
    "Product Quality",
    "Shipping & Delivery",
    "Customer Service",
    "Pricing",
    "Packaging",
]


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return [tok for tok in text.split() if tok]


def generate_extra_reviews() -> list[tuple[str, str]]:
    """Template reviews so the neural models have enough examples to learn topics."""
    extras: list[tuple[str, str]] = []
    quality_pos = ["durable", "solid", "premium", "reliable", "sturdy", "well made"]
    quality_neg = ["flimsy", "cheap", "fragile", "defective", "poorly made", "worn"]
    parts = ["frame", "casing", "stitching", "hinge", "battery", "finish"]
    for adj in quality_pos:
        for part in parts[:3]:
            extras.append((f"The {part} is {adj} and the overall product quality is excellent.", "Product Quality"))
    for adj in quality_neg:
        extras.append((f"This item is {adj} and the product quality disappointed me.", "Product Quality"))

    ship_pos = ["fast", "on time", "early", "prompt", "reliable", "next day"]
    ship_neg = ["late", "delayed", "lost", "misrouted", "stuck", "missing"]
    for word in ship_pos:
        extras.append((f"Shipping was {word} and delivery to my door was smooth.", "Shipping & Delivery"))
        extras.append((f"The courier was {word} and I received the parcel without issues.", "Shipping & Delivery"))
    for word in ship_neg:
        extras.append((f"The shipment was {word} and delivery took far too long.", "Shipping & Delivery"))

    service_pos = ["helpful", "polite", "responsive", "knowledgeable", "patient", "professional"]
    service_neg = ["rude", "unhelpful", "slow", "dismissive", "unavailable", "scripted"]
    for word in service_pos:
        extras.append((f"Customer service was {word} and they resolved my ticket quickly.", "Customer Service"))
        extras.append((f"The support agent was {word} during the entire call.", "Customer Service"))
    for word in service_neg:
        extras.append((f"The customer service team was {word} and never solved my problem.", "Customer Service"))

    price_pos = ["affordable", "fair", "reasonable", "a bargain", "good value", "worth it"]
    price_neg = ["overpriced", "expensive", "a rip off", "too costly", "inflated", "not worth it"]
    for word in price_pos:
        extras.append((f"The price is {word} compared with similar products.", "Pricing"))
        extras.append((f"I paid a {word} amount and there were no hidden fees.", "Pricing"))
    for word in price_neg:
        extras.append((f"This is {word} for what you actually get.", "Pricing"))

    pack_pos = ["secure", "protective", "neat", "sturdy", "well padded", "gift ready"]
    pack_neg = ["crushed", "flimsy", "torn", "soaked", "loose", "unsealed"]
    for word in pack_pos:
        extras.append((f"The packaging was {word} and the item arrived undamaged.", "Packaging"))
        extras.append((f"I liked the {word} box and the inner wrapping.", "Packaging"))
    for word in pack_neg:
        extras.append((f"The packaging was {word} so the contents were at risk.", "Packaging"))
    return extras


def load_reviews(csv_path: str | Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with open(csv_path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            text = (row.get("text") or "").strip()
            topic = (row.get("topic") or "").strip()
            if text and topic in TOPICS:
                rows.append((text, topic))
    rows.extend(generate_extra_reviews())
    if not rows:
        raise ValueError(f"No labeled reviews found in {csv_path}")
    return rows


class Vocab:
    def __init__(self, tokens: list[str], min_freq: int = 1) -> None:
        counts = Counter(tokens)
        self.itos = [PAD, UNK, EOS]
        for token, freq in counts.most_common():
            if freq >= min_freq and token not in {PAD, UNK, EOS}:
                self.itos.append(token)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        ids = [self.stoi.get(token, self.stoi[UNK]) for token in tokens]
        ids = ids[: max_len - 1] + [self.stoi[EOS]]
        if len(ids) < max_len:
            ids = ids + [self.stoi[PAD]] * (max_len - len(ids))
        return ids


class ReviewDataset(Dataset):
    def __init__(
        self,
        pairs: list[tuple[str, str]],
        vocab: Vocab,
        max_len: int,
        topic_to_id: dict[str, int],
    ) -> None:
        self.pairs = pairs
        self.vocab = vocab
        self.max_len = max_len
        self.topic_to_id = topic_to_id

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        text, topic = self.pairs[index]
        tokens = tokenize(text)
        ids = self.vocab.encode(tokens, self.max_len)
        length = min(len(tokens) + 1, self.max_len)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(self.topic_to_id[topic], dtype=torch.long),
        )


@dataclass
class DataBundle:
    train_pairs: list[tuple[str, str]]
    test_pairs: list[tuple[str, str]]
    vocab: Vocab
    topic_to_id: dict[str, int]
    id_to_topic: dict[int, str]
    max_len: int


def stratified_split(
    pairs: list[tuple[str, str]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    rng = torch.Generator().manual_seed(seed)
    by_topic: dict[str, list[tuple[str, str]]] = {topic: [] for topic in TOPICS}
    for pair in pairs:
        by_topic[pair[1]].append(pair)

    train, test = [], []
    for topic in TOPICS:
        items = by_topic[topic]
        order = torch.randperm(len(items), generator=rng).tolist()
        n_test = max(1, int(round(len(items) * test_ratio)))
        test_idx = set(order[:n_test])
        for i, item in enumerate(items):
            (test if i in test_idx else train).append(item)
    return train, test


def prepare_splits(
    csv_path: str | Path,
    max_len: int = 40,
    min_freq: int = 1,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> DataBundle:
    pairs = load_reviews(csv_path)
    train_pairs, test_pairs = stratified_split(pairs, test_ratio=test_ratio, seed=seed)
    tokens = [token for text, _ in train_pairs for token in tokenize(text)]
    vocab = Vocab(tokens, min_freq=min_freq)
    topic_to_id = {topic: i for i, topic in enumerate(TOPICS)}
    id_to_topic = {i: topic for topic, i in topic_to_id.items()}
    return DataBundle(
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        vocab=vocab,
        topic_to_id=topic_to_id,
        id_to_topic=id_to_topic,
        max_len=max_len,
    )
