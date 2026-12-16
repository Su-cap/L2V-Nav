"""Train a Verification Scheduler from precomputed X/Y cache files."""

import argparse
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def load_dataset(path):
    files = sorted(path.glob("*.pt")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No .pt cache files found in {path}")

    inputs, labels = [], []
    for file in files:
        cache = torch.load(file, map_location="cpu", weights_only=True)
        if not isinstance(cache, dict) or not {"X", "Y"} <= cache.keys():
            raise ValueError(f"{file}: expected a dictionary containing X and Y")
        x, y = cache["X"], cache["Y"]
        if not torch.is_tensor(x) or x.ndim != 3 or x.shape[1:] != (5, 2):
            raise ValueError(f"{file}: X must have shape [N, 5, 2]")
        if not torch.is_tensor(y) or y.shape not in {(len(x),), (len(x), 1)}:
            raise ValueError(f"{file}: Y must have shape [N] or [N, 1]")
        x, y = x.float(), y.reshape(-1).float()
        if not torch.isfinite(x).all() or not ((y == 0) | (y == 1)).all():
            raise ValueError(f"{file}: X must be finite and Y must contain only 0 or 1")
        inputs.append(x)
        labels.append(y)

    return TensorDataset(torch.cat(inputs), torch.cat(labels))


def build_scheduler():
    # Match the deployed Scheduler without importing the navigation stack.
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(10, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


def train_epoch(model, batches, optimizer, criterion, device):
    model.train()
    loss_sum, sample_count = 0.0, 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        sample_count += len(y)
    return loss_sum / sample_count


def save_weights(model, output, overwrite):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        weights = {key: value.cpu() for key, value in model.state_dict().items()}
        torch.save(weights, temporary)
        if overwrite:
            temporary.replace(output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True,
        help="One .pt file or a directory of .pt files. Each file contains X and Y tensors.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("ckpt/verification_scheduler.pth")
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--positive-weight", type=float,
        help="BCE weight for positive labels. Defaults to the negative-to-positive ratio.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file.")
    args = parser.parse_args()

    if not args.data.exists():
        parser.error(f"Cache path does not exist: {args.data}")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Choose --output or explicitly pass --overwrite.")
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use positive epochs, batch size, and learning rate.")
    if args.positive_weight is not None and (
        not math.isfinite(args.positive_weight) or args.positive_weight <= 0
    ):
        parser.error("--positive-weight must be finite and positive.")

    torch.manual_seed(args.seed)
    dataset = load_dataset(args.data)
    positives = int(dataset.tensors[1].sum().item())
    negatives = len(dataset) - positives
    if not positives or not negatives:
        parser.error("Y must contain both positive and negative labels.")
    positive_weight = (
        args.positive_weight if args.positive_weight is not None else negatives / positives
    )
    device = torch.device(args.device)
    batches = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = build_scheduler().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], device=device))

    print(f"Training configuration: {vars(args)}", flush=True)
    print(
        f"Samples: {len(dataset)} | positive: {positives} | negative: {negatives}"
        f" | positive weight: {positive_weight:.4f}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, batches, optimizer, criterion, device)
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | loss {loss:.6f}", flush=True)

    save_weights(model, args.output, args.overwrite)
    print(f"Saved Scheduler weights to {args.output}", flush=True)


if __name__ == "__main__":
    main()
