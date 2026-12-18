"""Train and evaluate ResNet-50 on the official NABirds split."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_DATASET = Path("/kaggle/input/datasets/shrutidoshi94/nabirds/nabirds")
# Set to False in the staged Kaggle source after verifying the first smoke run.
KAGGLE_SMOKE = True
RECIPES = {
    "head-only": {"fc": 1.0},
    "layer4-head": {"layer4": 0.5, "fc": 1.0},
    "layer3-layer4-head": {"layer3": 0.1, "layer4": 0.5, "fc": 1.0},
}
VAL_FRACTION = 0.1
WARMUP_EPOCHS = 2
PATIENCE = 3
LOSS_MIN_DELTA = 1e-4
MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 1e-4
SMOKE_BATCHES = 4


def parse_args():
    on_kaggle = KAGGLE_WORKING.is_dir()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=os.environ.get(
        "NABIRDS_DATASET_PATH", str(KAGGLE_DATASET) if on_kaggle else None
    ))
    parser.add_argument("--output-dir", type=Path, default=(
        KAGGLE_WORKING / "nabirds-run" if on_kaggle else Path("nabirds-run")
    ), help="New directory for this run's artifacts")
    parser.add_argument("--recipe", choices=RECIPES, default="layer3-layer4-head")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", dest="smoke")
    mode.add_argument("--full", action="store_false", dest="smoke")
    parser.set_defaults(smoke=on_kaggle and KAGGLE_SMOKE)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Use random initialization for offline smoke tests")
    args = parser.parse_args()
    if args.dataset_path is None:
        parser.error("set --dataset-path or NABIRDS_DATASET_PATH")
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive, workers nonnegative")
    if args.no_pretrained and not args.smoke:
        parser.error("--no-pretrained is only available with smoke mode")
    return args


def load_splits(root, seed):
    if root == KAGGLE_DATASET and not (root / "images.txt").is_file():
        root = Path("/kaggle/input/nabirds/nabirds")
    if not (root / "images").is_dir():
        raise FileNotFoundError(f"NABirds images/ directory missing under {root}")
    tables = {
        "images": ["image_id", "path"],
        "image_class_labels": ["image_id", "class_id"],
        "bounding_boxes": ["image_id", "x", "y", "w", "h"],
        "train_test_split": ["image_id", "is_train"],
    }
    frames = [
        pd.read_csv(root / f"{file}.txt", sep=r"\s+", header=None, names=columns)
        for file, columns in tables.items()
    ]
    data = frames[0]
    for frame in frames[1:]:
        data = data.merge(frame, on="image_id", validate="one_to_one")
    if any(len(frame) != len(data) for frame in frames) or not data["is_train"].isin([0, 1]).all():
        raise ValueError("NABirds metadata must agree on image IDs and use official 0/1 split flags")

    class_ids = sorted(map(int, data["class_id"].unique()))
    class_to_idx = {class_id: idx for idx, class_id in enumerate(class_ids)}
    data["label"] = data["class_id"].map(class_to_idx)
    names = {}
    for line in (root / "classes.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            class_id, name = line.split(maxsplit=1)
            names[int(class_id)] = name
    label_map = [
        {"index": idx, "class_id": class_id, "name": names[class_id]}
        for class_id, idx in class_to_idx.items()
    ]
    train, val = train_test_split(
        data[data["is_train"] == 1], test_size=VAL_FRACTION,
        random_state=seed, stratify=data.loc[data["is_train"] == 1, "label"],
    )
    test = data[data["is_train"] == 0]
    if test.empty:
        raise ValueError("The official test split is empty")
    return root, (train, val, test), label_map


class NABirdsDataset(Dataset):
    def __init__(self, rows, image_dir, transform):
        self.rows = rows.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(self.image_dir / row["path"]) as image:
            image = image.convert("RGB")
        left = max(0, int(row["x"]))
        top = max(0, int(row["y"]))
        right = min(image.width, int(row["x"] + row["w"]))
        bottom = min(image.height, int(row["y"] + row["h"]))
        if right > left and bottom > top:
            image = image.crop((left, top, right, bottom))
        return self.transform(image), int(row["label"])


def pad_to_square(image):
    size = max(image.size)
    padded = Image.new("RGB", (size, size))
    padded.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return padded


def make_loaders(root, splits, args, device):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Lambda(pad_to_square), transforms.Resize(256),
        transforms.CenterCrop(224), transforms.ToTensor(), normalize,
    ])
    train, val, test = splits
    counts = train["label"].value_counts()
    weights = train["label"].map(1 / counts).to_numpy(copy=True)
    sampler = WeightedRandomSampler(weights, len(train), replacement=True)
    probe = pd.concat([
        group.sample(n=min(len(group), 6), random_state=args.seed)
        for _, group in train.groupby("label")
    ])
    options = dict(batch_size=args.batch_size, num_workers=args.workers,
                   pin_memory=device.type == "cuda")
    return (
        DataLoader(NABirdsDataset(train, root / "images", train_transform),
                   sampler=sampler, **options),
        DataLoader(NABirdsDataset(probe, root / "images", eval_transform), **options),
        DataLoader(NABirdsDataset(val, root / "images", eval_transform), **options),
        DataLoader(NABirdsDataset(test, root / "images", eval_transform), **options),
    )


def build_model(num_classes, recipe, weights):
    model = models.resnet50(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.split(".", 1)[0] in recipe)
    return model


def train_epoch(model, loader, criterion, optimizer, device, max_batches):
    model.train()
    # Frozen stages must keep their running mean and variance fixed as well.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
            module.eval()

    loss_sum = correct = total = 0
    for step, (images, labels) in enumerate(islice(loader, max_batches), start=1):
        images, labels = images.to(device), labels.to(device)
        other = torch.randperm(len(labels), device=device)
        ratio = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        optimizer.zero_grad()
        logits = model(ratio * images + (1 - ratio) * images[other])
        loss = ratio * criterion(logits, labels) + (1 - ratio) * criterion(logits, labels[other])
        loss.backward()
        optimizer.step()
        total += len(labels)
        loss_sum += loss.item() * len(labels)
        correct += logits.argmax(1).eq(labels).sum().item()
        if step % 100 == 0:
            print(f"  batch {step}/{len(loader)}  mixup loss={loss_sum / total:.4f}", flush=True)
    return loss_sum / total, correct / total


@torch.inference_mode()
def evaluate(model, loader, criterion, device, max_batches):
    model.eval()
    loss_sum = top1 = top5 = total = 0
    for images, labels in islice(loader, max_batches):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total += len(labels)
        loss_sum += criterion(logits, labels).item() * len(labels)
        hits = logits.topk(min(5, logits.shape[1]), dim=1).indices.eq(labels[:, None])
        top1 += hits[:, 0].sum().item()
        top5 += hits.any(dim=1).sum().item()
    return {"loss": loss_sum / total, "top1": top1 / total, "top5": top5 / total,
            "images": total}


def make_scheduler(optimizer, epochs):
    if epochs <= WARMUP_EPOCHS:
        return torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=epochs
        )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - WARMUP_EPOCHS
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[WARMUP_EPOCHS]
    )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    device = torch.device(device_name)
    if KAGGLE_WORKING.is_dir() and args.device == "auto" and device.type != "cuda":
        raise RuntimeError("CUDA is unavailable in Kaggle. Check the job's GPU accelerator.")

    root, splits, label_map = load_splits(args.dataset_path, args.seed)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    train, probe, val, test = make_loaders(root, splits, args, device)
    recipe = RECIPES[args.recipe]
    weights = None if args.no_pretrained else models.ResNet50_Weights.IMAGENET1K_V1
    model = build_model(len(label_map), recipe, weights).to(device)
    epochs = 1 if args.smoke else args.epochs
    limit = SMOKE_BATCHES if args.smoke else None
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW([
        {"params": getattr(model, name).parameters(), "lr": args.lr * factor}
        for name, factor in recipe.items()
    ], weight_decay=WEIGHT_DECAY)
    scheduler = make_scheduler(optimizer, epochs)
    split_sizes = dict(zip(("train", "validation", "test"), map(len, splits)))
    write_json(output / "run_config.json", {
        **vars(args), "dataset_path": str(root.resolve()), "output_dir": str(output),
        "device": str(device), "torch_version": torch.__version__,
        "epochs": epochs, "max_batches_per_split": limit, "split_sizes": split_sizes,
        "num_classes": len(label_map), "initial_weights": weights.name if weights else None,
        "trainable_modules": list(recipe), "lr_multipliers": recipe,
        "frozen_batchnorm": "eval", "val_fraction": VAL_FRACTION,
        "warmup_epochs": min(WARMUP_EPOCHS, epochs), "patience": PATIENCE,
        "loss_min_delta": LOSS_MIN_DELTA, "mixup_alpha": MIXUP_ALPHA,
        "label_smoothing": LABEL_SMOOTHING, "weight_decay": WEIGHT_DECAY,
    })
    write_json(output / "label_map.json", label_map)
    print(f"{args.recipe} on {device}, smoke={args.smoke}, splits={split_sizes}", flush=True)

    history = []
    best_top1 = -1.0
    best_loss = float("inf")
    stale_epochs = 0
    stopped_early = False
    checkpoint = output / "best_model.pth"
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        loss, acc = train_epoch(model, train, criterion, optimizer, device, limit)
        val_metrics = evaluate(model, val, criterion, device, limit)
        probe_metrics = evaluate(model, probe, criterion, device, limit)
        history.append({
            "epoch": epoch, "train_loss": loss, "train_mixup_top1": acc,
            "train_clean_top1": probe_metrics["top1"],
            "val_loss": val_metrics["loss"], "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"], "val_images": val_metrics["images"],
            "elapsed_s": round(time.monotonic() - started),
        })
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        print(f"Epoch {epoch}/{epochs}: val loss={val_metrics['loss']:.4f}, "
              f"val top-1={val_metrics['top1']:.4f}", flush=True)
        if val_metrics["top1"] > best_top1:
            best_top1 = val_metrics["top1"]
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        if val_metrics["loss"] < best_loss - LOSS_MIN_DELTA:
            best_loss = val_metrics["loss"]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                stopped_early = True
                break
        if epoch < epochs:
            scheduler.step()

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = evaluate(model, test, criterion, device, limit)
    write_json(output / "final_test_metrics.json", {
        **metrics, "best_val_top1": best_top1, "best_epoch": best_epoch,
        "num_epochs_ran": len(history), "stopped_early": stopped_early,
        "smoke": args.smoke, "full_test_split": metrics["images"] == split_sizes["test"],
    })
    print(f"Test metrics: {metrics}. Artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
