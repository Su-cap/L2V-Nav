"""Train the Style-Layout Comparator from wireframe-conditioned Gibson images."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.style_layout_comparator import StyleLayoutComparator


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    source_id: str
    style: str


class QuadrupletDataset(Dataset):
    def __init__(self, root, transform, count, seed):
        self.transform = transform
        self.count = count
        self.random = random.Random(seed)
        self.by_source = defaultdict(list)
        self.by_style = defaultdict(list)

        for directory in sorted(root.iterdir()):
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                source_id, separator, _ = path.stem.partition("__")
                if path.suffix.lower() not in IMAGE_SUFFIXES or not (separator and source_id):
                    continue
                sample = Sample(path, source_id, directory.name)
                self.by_source[source_id].append(sample)
                self.by_style[sample.style].append(sample)

        sources_by_style = {
            style: {sample.source_id for sample in images}
            for style, images in self.by_style.items()
        }
        self.anchors = {}
        self.negative_styles = {}
        for source_id, images in self.by_source.items():
            if len({sample.style for sample in images}) < 2:
                continue
            other_source_styles = [
                style for style, sources in sources_by_style.items()
                if len(sources) > 1 or source_id not in sources
            ]
            anchors = [
                sample for sample in images
                if len(sources_by_style[sample.style]) > 1
                and any(style != sample.style for style in other_source_styles)
            ]
            if anchors:
                self.anchors[source_id] = anchors
                self.negative_styles[source_id] = other_source_styles

        if not self.anchors:
            raise ValueError(f"No valid style/layout quadruplets found under {root}")
        self.anchor_sources = list(self.anchors)
        self.resample()

    def resample(self):
        rng = self.random
        self.quadruplets = []
        for _ in range(self.count):
            source_id = rng.choice(self.anchor_sources)
            anchor = rng.choice(self.anchors[source_id])
            style_positive = rng.choice([
                sample for sample in self.by_style[anchor.style]
                if sample.source_id != source_id
            ])
            layout_positive = rng.choice([
                sample for sample in self.by_source[source_id]
                if sample.style != anchor.style
            ])
            negative_styles = self.negative_styles[source_id]
            negative_style = layout_positive.style
            if negative_style not in negative_styles:
                negative_style = rng.choice([
                    style for style in negative_styles if style != anchor.style
                ])
            negative = rng.choice([
                sample for sample in self.by_style[negative_style]
                if sample.source_id != source_id
            ])
            self.quadruplets.append((anchor, style_positive, layout_positive, negative))

    def __len__(self):
        return len(self.quadruplets)

    def __getitem__(self, index):
        images = []
        for sample in self.quadruplets[index]:
            with Image.open(sample.path) as image:
                images.append(self.transform(image.convert("RGB")))
        return tuple(images)


def train_epoch(model, batches, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    sample_count = 0
    for batch in batches:
        batch_size = batch[0].size(0)
        inputs = torch.cat(batch, dim=0).to(device)
        optimizer.zero_grad()
        style, layout = model(inputs)
        style_anchor, style_pos, style_other, style_neg = style.split(batch_size)
        layout_anchor, layout_other, layout_pos, layout_neg = layout.split(batch_size)
        loss = (
            criterion(style_anchor, style_pos, style_other)
            + criterion(style_anchor, style_pos, style_neg)
            + criterion(layout_anchor, layout_pos, layout_other)
            + criterion(layout_anchor, layout_pos, layout_neg)
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_size
        sample_count += batch_size
    return total_loss / sample_count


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
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("ckpt/style_layout_comparator.pth")
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--quadruplets-per-epoch", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output file.")
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        parser.error(f"Data directory does not exist: {args.data_dir}")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Choose --output or explicitly pass --overwrite.")
    if args.epochs < 1 or args.batch_size < 1 or args.quadruplets_per_epoch < args.batch_size:
        parser.error("Use positive epochs and batch size, with at least one batch of quadruplets.")
    if args.image_size < 16 or args.workers < 0 or args.lr <= 0 or args.margin <= 0:
        parser.error("Use image size >= 16, workers >= 0, and a positive learning rate and margin.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    size = args.image_size
    transform = transforms.Compose([
        transforms.Resize((size + 16, size + 16)),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
        transforms.ToTensor(),
    ])
    dataset = QuadrupletDataset(args.data_dir, transform, args.quadruplets_per_epoch, args.seed)
    batches = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True
    )
    model = StyleLayoutComparator(feature_dim=256).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.TripletMarginLoss(margin=args.margin, p=2)
    lr_schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)

    print(f"Training configuration: {vars(args)}", flush=True)
    print(f"Eligible anchor sources: {len(dataset.anchor_sources)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, batches, optimizer, criterion, device)
        lr_schedule.step()
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | loss {loss:.6f}", flush=True)
        if epoch % 5 == 0 and epoch < args.epochs:
            dataset.resample()

    save_weights(model, args.output, args.overwrite)
    print(f"Saved Comparator weights to {args.output}", flush=True)


if __name__ == "__main__":
    main()
