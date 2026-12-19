from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data import ReviewDataset, TOPICS, prepare_splits, tokenize
from src.models import (
    GRUClassifier,
    LSTMClassifier,
    RNNClassifier,
    TransformerClassifier,
)
from src.train import format_confusion, make_loaders, train_hmm, train_neural_model

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "reviews.csv"
CHECKPOINT_DIR = ROOT / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Document Analysis: topic identification for customer reviews."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train RNN, LSTM, GRU, Transformer, and HMM.")
    train.add_argument("--epochs", type=int, default=18)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--max-len", type=int, default=40)
    train.add_argument("--embed-dim", type=int, default=64)
    train.add_argument("--hidden-dim", type=int, default=64)

    predict = sub.add_parser("predict", help="Label a document with each trained model.")
    predict.add_argument("--text", type=str, required=True)
    predict.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "bundle.pt"))
    return parser.parse_args()


def build_neural_models(vocab_size: int, num_classes: int, args: argparse.Namespace) -> dict:
    shared = dict(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        pad_idx=0,
    )
    return {
        "RNN": RNNClassifier(**shared, hidden_dim=args.hidden_dim),
        "LSTM": LSTMClassifier(**shared, hidden_dim=args.hidden_dim),
        "GRU": GRUClassifier(**shared, hidden_dim=args.hidden_dim),
        "Transformer": TransformerClassifier(
            **shared,
            num_heads=4,
            num_layers=2,
            ff_dim=args.hidden_dim * 2,
            max_len=args.max_len,
        ),
    }


def command_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_splits(DATA_PATH, max_len=args.max_len)
    print(f"Device: {device}")
    print(f"Train reviews: {len(data.train_pairs)} | Test reviews: {len(data.test_pairs)}")
    print(f"Vocabulary size: {len(data.vocab)}")
    print(f"Topics: {', '.join(TOPICS)}\n")

    train_ds = ReviewDataset(data.train_pairs, data.vocab, data.max_len, data.topic_to_id)
    test_ds = ReviewDataset(data.test_pairs, data.vocab, data.max_len, data.topic_to_id)
    train_loader, test_loader = make_loaders(train_ds, test_ds, batch_size=args.batch_size)

    results = []
    neural_state = {}
    for name, model in build_neural_models(len(data.vocab), len(TOPICS), args).items():
        print(f"Training {name}...")
        result = train_neural_model(
            name,
            model,
            train_loader,
            test_loader,
            device,
            epochs=args.epochs,
        )
        results.append(result)
        neural_state[name] = result.model.cpu().state_dict()
        print(f"  {name} accuracy: {result.accuracy:.3f}")

    print("Training HMM...")
    hmm_result = train_hmm(data.train_pairs, data.test_pairs)
    results.append(hmm_result)
    print(f"  HMM accuracy: {hmm_result.accuracy:.3f}\n")

    print("=" * 72)
    print("Topic identification comparison")
    print("=" * 72)
    for result in results:
        print(f"\n{result.name}  accuracy={result.accuracy:.3f}")
        print(result.report)
        print(format_confusion(result.confusion))

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    bundle_path = CHECKPOINT_DIR / "bundle.pt"
    torch.save(
        {
            "vocab_itos": data.vocab.itos,
            "max_len": data.max_len,
            "topic_to_id": data.topic_to_id,
            "id_to_topic": data.id_to_topic,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "neural_state": neural_state,
            "hmm": hmm_result.model,
        },
        bundle_path,
    )
    summary = {result.name: round(result.accuracy, 4) for result in results}
    (CHECKPOINT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoints to {bundle_path}")
    print("Accuracy summary:", summary)


def command_predict(args: argparse.Namespace) -> None:
    bundle_path = Path(args.checkpoint)
    if not bundle_path.exists():
        raise SystemExit("No checkpoint found. Run `python main.py train` first.")

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    from src.data import Vocab

    vocab = Vocab([])
    vocab.itos = bundle["vocab_itos"]
    vocab.stoi = {token: i for i, token in enumerate(vocab.itos)}
    max_len = bundle["max_len"]
    id_to_topic = {int(k): v for k, v in bundle["id_to_topic"].items()}
    num_classes = len(id_to_topic)
    fake_args = argparse.Namespace(
        embed_dim=bundle["embed_dim"],
        hidden_dim=bundle["hidden_dim"],
        max_len=max_len,
    )
    models = build_neural_models(len(vocab), num_classes, fake_args)
    for name, model in models.items():
        model.load_state_dict(bundle["neural_state"][name])
        model.eval()

    tokens = tokenize(args.text)
    ids = torch.tensor([vocab.encode(tokens, max_len)], dtype=torch.long)
    length = torch.tensor([min(len(tokens) + 1, max_len)], dtype=torch.long)

    print(f"Document: {args.text}\n")
    with torch.no_grad():
        for name, model in models.items():
            logits = model(ids, length)
            probs = torch.softmax(logits, dim=1)[0]
            pred = int(probs.argmax().item())
            print(f"{name:12} -> {id_to_topic[pred]:<22}  confidence={probs[pred]:.3f}")

    hmm_model = bundle["hmm"]
    hmm_name = hmm_model.predict([args.text])[0]
    hmm_prob = hmm_model.predict_proba([args.text])[0]
    hmm_id = hmm_model.classes_.index(hmm_name)
    print(f"{'HMM':12} -> {hmm_name:<22}  confidence={hmm_prob[hmm_id]:.3f}")


def main() -> None:
    args = parse_args()
    if args.command == "train":
        command_train(args)
    elif args.command == "predict":
        command_predict(args)


if __name__ == "__main__":
    main()
