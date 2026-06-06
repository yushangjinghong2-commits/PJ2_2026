from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models import CifarCNN, MODEL_CONFIGS, count_parameters


CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


EXPERIMENTS = {
    "small": {
        "model": "small",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 5e-4,
        "description": "fewer filters: 32/64/128",
    },
    "baseline": {
        "model": "baseline",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 5e-4,
        "description": "default filters: 64/128/256, ReLU, BatchNorm, Dropout",
    },
    "wide": {
        "model": "wide",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 5e-4,
        "description": "more filters: 96/192/384",
    },
    "leaky_relu": {
        "model": "leaky_relu",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 5e-4,
        "description": "activation changed from ReLU to LeakyReLU",
    },
    "adam": {
        "model": "baseline",
        "optimizer": "adam",
        "lr": 1e-3,
        "weight_decay": 5e-4,
        "label_smoothing": 0.0,
        "description": "optimizer changed from SGD to Adam",
    },
    "label_smoothing": {
        "model": "baseline",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 5e-4,
        "label_smoothing": 0.1,
        "description": "loss changed to CrossEntropyLoss with label_smoothing=0.1",
    },
    "no_weight_decay": {
        "model": "baseline",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 0.0,
        "label_smoothing": 0.0,
        "description": "regularization ablation: weight_decay=0",
    },
    "no_batch_norm": {
        "model": "no_batch_norm",
        "optimizer": "sgd",
        "lr": 0.1,
        "weight_decay": 5e-4,
        "label_smoothing": 0.0,
        "description": "module ablation: no BatchNorm",
    },
}

for experiment in EXPERIMENTS.values():
    experiment.setdefault("label_smoothing", 0.0)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    data_root = Path(args.data_root)
    train_set = datasets.CIFAR10(root=data_root, train=True, download=args.download, transform=train_transform)
    test_set = datasets.CIFAR10(root=data_root, train=False, download=args.download, transform=test_transform)

    if args.subset_train:
        train_set = Subset(train_set, range(min(args.subset_train, len(train_set))))
    if args.subset_test:
        test_set = Subset(test_set, range(min(args.subset_test, len(test_set))))

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def build_optimizer(
    name: str,
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    epochs: int = 0,
    phase: str = "train",
    progress_interval: int = 50,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0

    batches = len(loader)
    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

        should_print = progress_interval > 0 and (
            batch_idx == 1 or batch_idx == batches or batch_idx % progress_interval == 0
        )
        if should_print:
            avg_loss = total_loss / total
            avg_acc = correct / total
            prefix = f"epoch {epoch:03d}/{epochs} {phase}"
            print(
                f"\r{prefix} batch {batch_idx:04d}/{batches:04d} "
                f"loss={avg_loss:.4f} acc={avg_acc:.4f}",
                end="",
                flush=True,
            )

    if progress_interval > 0:
        print()

    return total_loss / total, correct / total


@torch.no_grad()
def confusion_matrix(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    matrix = np.zeros((10, 10), dtype=np.int64)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1).cpu().numpy()
        labels_np = labels.numpy()
        for target, pred in zip(labels_np, preds):
            matrix[target, pred] += 1
    return matrix


def save_history_plot(history: list[dict[str, float]], output_path: Path, title: str) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["test_loss"] for row in history], label="test")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [row["train_acc"] for row in history], label="train")
    axes[1].plot(epochs, [row["test_acc"] for row in history], label="test")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_confusion_plot(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10), CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CIFAR10_CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_filter_plot(model: CifarCNN, output_path: Path) -> None:
    conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    weights = conv.weight.detach().cpu()
    n_filters = min(16, weights.shape[0])
    fig, axes = plt.subplots(4, 4, figsize=(5, 5))
    for idx, ax in enumerate(axes.flat):
        if idx < n_filters:
            filt = weights[idx]
            filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
            ax.imshow(filt.permute(1, 2, 0).numpy())
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_csv(rows: list[dict[str, object]], path: Path, fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_one_experiment(
    name: str,
    args: argparse.Namespace,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, object]:
    exp = EXPERIMENTS[name]
    model_config = MODEL_CONFIGS[exp["model"]]
    model = CifarCNN(model_config).to(device)
    label_smoothing = exp.get("label_smoothing", args.label_smoothing)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = build_optimizer(exp["optimizer"], model, exp["lr"], exp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    exp_dir = Path(args.output_dir) / name
    exp_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    start_time = time.time()
    params = count_parameters(model)

    print(f"\n[{name}] {exp['description']}")
    print(f"parameters: {params:,}")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            epoch=epoch,
            epochs=args.epochs,
            phase="train",
            progress_interval=args.progress_interval,
        )
        test_loss, test_acc = run_epoch(
            model,
            test_loader,
            criterion,
            device,
            epoch=epoch,
            epochs=args.epochs,
            phase="test ",
            progress_interval=args.progress_interval,
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.time() - epoch_start,
        }
        history.append(row)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "experiment": name,
                    "model_config": model_config.__dict__,
                    "state_dict": model.state_dict(),
                    "test_acc": test_acc,
                    "epoch": epoch,
                },
                exp_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} "
            f"best_acc={best_acc:.4f} patience={epochs_without_improvement}/{args.patience}"
        )

        if args.patience > 0 and epoch >= args.min_epochs:
            if epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping at epoch {epoch}: "
                    f"test accuracy did not improve for {args.patience} epochs. "
                    f"Best epoch was {best_epoch} with test_acc={best_acc:.4f}."
                )
                break

    write_csv(
        history,
        exp_dir / "history.csv",
        ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "lr", "seconds"],
    )
    save_history_plot(history, exp_dir / "curves.png", title=name)
    save_confusion_plot(confusion_matrix(model, test_loader, device), exp_dir / "confusion_matrix.png")
    save_filter_plot(model, exp_dir / "first_layer_filters.png")

    total_seconds = time.time() - start_time
    summary = {
        "experiment": name,
        "description": exp["description"],
        "model": exp["model"],
        "optimizer": exp["optimizer"],
        "lr": exp["lr"],
        "weight_decay": exp["weight_decay"],
        "label_smoothing": label_smoothing,
        "activation": model_config.activation,
        "channels": "/".join(str(c) for c in model_config.channels),
        "batch_norm": model_config.use_batch_norm,
        "dropout": model_config.dropout,
        "parameters": params,
        "best_epoch": best_epoch,
        "best_test_acc": best_acc,
        "best_test_error": 1.0 - best_acc,
        "total_seconds": total_seconds,
    }
    with (exp_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 1 CIFAR-10 experiments")
    parser.add_argument(
        "--experiment",
        choices=[*EXPERIMENTS.keys(), "all"],
        default="baseline",
        help="Experiment to run. Use all for report-ready comparisons.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="task1_outputs")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing.")
    parser.add_argument("--subset-train", type=int, default=0, help="Use a small train subset for smoke tests.")
    parser.add_argument("--subset-test", type=int, default=0, help="Use a small test subset for smoke tests.")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=50,
        help="Print progress every N batches. Use 0 to disable batch progress.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stop after N epochs without test accuracy improvement. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=30,
        help="Do not early stop before this many epochs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")

    train_loader, test_loader = build_loaders(args)
    experiment_names = list(EXPERIMENTS.keys()) if args.experiment == "all" else [args.experiment]
    summaries = [
        train_one_experiment(name, args, train_loader, test_loader, device)
        for name in experiment_names
    ]

    summary_path = Path(args.output_dir) / "summary.csv"
    write_csv(
        summaries,
        summary_path,
        [
            "experiment",
            "description",
            "model",
            "optimizer",
            "lr",
            "weight_decay",
            "label_smoothing",
            "activation",
            "channels",
            "batch_norm",
            "dropout",
            "parameters",
            "best_epoch",
            "best_test_acc",
            "best_test_error",
            "total_seconds",
        ],
    )
    print(f"\nsummary saved to {summary_path}")


if __name__ == "__main__":
    main()
