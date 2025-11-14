import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from src.dataset import (
    load_raw_text,
    preprocess_text,
    build_vocab,
    encode_text,
    CharDataset,
)
from src.model import CharRNN
from src.utils import clip_gradients


def get_device():
    if torch.backends.mps.is_available():
        print("Using Apple MPS")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("Using CUDA")
        return torch.device("cuda")
    print("Using CPU")
    return torch.device("cpu")


def train_epoch(model, loader, optimizer, criterion, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out, _ = model(x)
        loss = criterion(out.view(-1, out.size(-1)), y.view(-1))
        loss.backward()

        if max_grad_norm is not None:
            clip_gradients(model, max_norm=max_grad_norm)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out, _ = model(x)
            loss = criterion(out.view(-1, out.size(-1)), y.view(-1))
            total_loss += loss.item()

    return total_loss / len(loader)


def main(args):
    device = get_device()

    data_path = Path(args.data_path)
    assert data_path.exists(), f"Dataset not found: {data_path}"

    print(f"Loading raw text from {data_path}...")
    raw_text = load_raw_text(data_path)
    print(f"Raw length: {len(raw_text)} characters")

    print("Preprocessing text...")
    text = preprocess_text(raw_text)
    print(f"Processed length: {len(text)} characters")

    print("Building vocabulary...")
    chars, char2idx, idx2char = build_vocab(text)
    vocab_size = len(chars)
    print(f"Vocab size: {vocab_size}")

    print("Encoding text...")
    encoded = encode_text(text, char2idx)

    # train/val split
    split_idx = int(len(encoded) * args.train_split)
    train_encoded = encoded[:split_idx]
    val_encoded = encoded[split_idx:]

    print(f"Train chars: {len(train_encoded)}, Val chars: {len(val_encoded)}")

    train_ds = CharDataset(train_encoded, seq_len=args.seq_len)
    val_ds = CharDataset(val_encoded, seq_len=args.seq_len)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=True
    )

    print(f"Train batches per epoch: {len(train_loader)}")
    print(f"Val batches per epoch:   {len(val_loader)}")

    model = CharRNN(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device, max_grad_norm=args.max_grad_norm
        )
        val_loss = eval_epoch(model, val_loader, criterion, device)
        elapsed = time.time() - start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"- train={train_loss:.4f}  val={val_loss:.4f}  time={elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = ckpt_dir / "char_rnn_best.pt"
            print(f"  ↳ saving best model to {ckpt_path} (val={val_loss:.4f})")

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab": {
                        "chars": chars,
                        "char2idx": char2idx,
                        "idx2char": idx2char,
                    },
                    "config": {
                        "embed_dim": args.embed_dim,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                        "seq_len": args.seq_len,
                    },
                    "history": history,
                },
                ckpt_path,
            )

    final_ckpt = ckpt_dir / "char_rnn_last.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab": {
                "chars": chars,
                "char2idx": char2idx,
                "idx2char": idx2char,
            },
            "config": {
                "embed_dim": args.embed_dim,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "seq_len": args.seq_len,
            },
            "history": history,
        },
        final_ckpt,
    )
    print(f"Training finished. Last model saved to {final_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CharRNN on Ukrainian text")

    parser.add_argument(
        "--data_path",
        type=str,
        default="../data/tini-zabutyh-predkivtxt.txt",
        help="Path to training text file",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Where to save model checkpoints",
    )
    parser.add_argument("--seq_len", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--train_split", type=float, default=0.9)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    args = parser.parse_args()
    main(args)
