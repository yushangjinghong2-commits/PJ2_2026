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

from models import build_model, count_parameters


MODEL_NAMES = ("vgg_a", "vgg_a_bn")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    train_ops: list[object] = []
    if args.augment:
        train_ops.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    train_ops.extend([transforms.ToTensor(), normalize])

    train_set = datasets.CIFAR10(
        root=args.data_root,
        train=True,
        download=False,
        transform=transforms.Compose(train_ops),
    )
    test_set = datasets.CIFAR10(
        root=args.data_root,
        train=False,
        download=False,
        transform=transforms.Compose([transforms.ToTensor(), normalize]),
    )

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


def make_optimizer(model: nn.Module, lr: float, optimizer_name: str) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if optimizer_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def classifier_grad_vector(model: nn.Module) -> torch.Tensor:
    grads = []
    for param in model.classifier[-1].parameters():
        if param.grad is not None:
            grads.append(param.grad.detach().flatten().cpu())
    if not grads:
        return torch.empty(0)
    return torch.cat(grads)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    record_steps: bool = False,
    epoch: int = 0,
    epochs: int = 0,
    phase: str = "train",
    progress_interval: int = 50,
) -> tuple[float, float, list[float], list[float]]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0
    step_losses: list[float] = []
    grad_change: list[float] = []
    prev_grad: torch.Tensor | None = None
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
                if record_steps:
                    step_losses.append(float(loss.item()))
                    grad = classifier_grad_vector(model)
                    if prev_grad is not None and grad.numel() > 0:
                        grad_change.append(float(torch.norm(grad - prev_grad).item()))
                    prev_grad = grad
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

        should_print = progress_interval > 0 and (
            batch_idx == 1 or batch_idx == batches or batch_idx % progress_interval == 0
        )
        if should_print:
            print(
                f"\r{phase} epoch {epoch:03d}/{epochs} batch {batch_idx:04d}/{batches:04d} "
                f"loss={total_loss / total:.4f} acc={correct / total:.4f}",
                end="",
                flush=True,
            )
    if progress_interval > 0:
        print()
    return total_loss / total, correct / total, step_losses, grad_change


def write_csv(rows: list[dict[str, object]], path: Path, fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def train_model(
    model_name: str,
    lr: float,
    args: argparse.Namespace,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    run_name: str,
    record_steps: bool = False,
) -> dict[str, object]:
    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, lr, args.optimizer)
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    all_step_losses: list[float] = []
    all_grad_changes: list[float] = []
    best_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    start = time.time()

    print(f"\n[{run_name}] model={model_name} lr={lr} optimizer={args.optimizer}")
    print(f"parameters: {count_parameters(model):,}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, step_losses, grad_changes = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            record_steps=record_steps,
            epoch=epoch,
            epochs=args.epochs,
            phase="train",
            progress_interval=args.progress_interval,
        )
        test_loss, test_acc, _, _ = run_epoch(
            model,
            test_loader,
            criterion,
            device,
            None,
            record_steps=False,
            epoch=epoch,
            epochs=args.epochs,
            phase="test ",
            progress_interval=args.progress_interval,
        )
        if record_steps:
            all_step_losses.extend(step_losses)
            all_grad_changes.extend(grad_changes)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "lr": lr,
                    "best_acc": best_acc,
                    "best_epoch": best_epoch,
                },
                out_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} test_loss={test_loss:.4f} "
            f"test_acc={test_acc:.4f} best_acc={best_acc:.4f} "
            f"patience={epochs_without_improvement}/{args.patience}"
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
        out_dir / "history.csv",
        ["epoch", "train_loss", "train_acc", "test_loss", "test_acc"],
    )
    save_history_plot(history, out_dir / "curves.png", run_name)

    if record_steps:
        write_csv(
            [{"step": i + 1, "loss": loss} for i, loss in enumerate(all_step_losses)],
            out_dir / "step_losses.csv",
            ["step", "loss"],
        )
        write_csv(
            [{"step": i + 1, "grad_change": val} for i, val in enumerate(all_grad_changes)],
            out_dir / "grad_changes.csv",
            ["step", "grad_change"],
        )

    summary = {
        "run_name": run_name,
        "model_name": model_name,
        "optimizer": args.optimizer,
        "lr": lr,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_test_acc": best_acc,
        "best_test_error": 1.0 - best_acc,
        "total_seconds": time.time() - start,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def plot_compare(output_dir: Path) -> None:
    histories = {}
    for model_name in MODEL_NAMES:
        path = output_dir / f"compare_{model_name}" / "history.csv"
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                histories[model_name] = list(csv.DictReader(handle))

    if len(histories) != 2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model_name, rows in histories.items():
        epochs = [int(row["epoch"]) for row in rows]
        axes[0].plot(epochs, [float(row["train_loss"]) for row in rows], label=f"{model_name} train")
        axes[0].plot(epochs, [float(row["test_loss"]) for row in rows], linestyle="--", label=f"{model_name} test")
        axes[1].plot(epochs, [float(row["test_acc"]) for row in rows], label=model_name)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("test accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle("VGG-A vs VGG-A with BatchNorm")
    fig.tight_layout()
    fig.savefig(output_dir / "vgg_bn_comparison.png", dpi=160)
    plt.close(fig)


def plot_landscape(output_dir: Path, learning_rates: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name in MODEL_NAMES:
        loss_curves = []
        for lr in learning_rates:
            path = output_dir / f"landscape_{model_name}_lr_{lr:g}" / "step_losses.csv"
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            loss_curves.append([float(row["loss"]) for row in rows])

        if not loss_curves:
            continue
        min_len = min(len(curve) for curve in loss_curves)
        arr = np.array([curve[:min_len] for curve in loss_curves])
        steps = np.arange(1, min_len + 1)
        min_curve = arr.min(axis=0)
        max_curve = arr.max(axis=0)
        mean_curve = arr.mean(axis=0)
        ax.plot(steps, mean_curve, label=f"{model_name} mean")
        ax.fill_between(steps, min_curve, max_curve, alpha=0.18)

    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.set_title("Loss landscape proxy across learning rates")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_landscape_comparison.png", dpi=160)
    plt.close(fig)


def plot_gradient_changes(output_dir: Path, learning_rates: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name in MODEL_NAMES:
        curves = []
        for lr in learning_rates:
            path = output_dir / f"landscape_{model_name}_lr_{lr:g}" / "grad_changes.csv"
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            curves.append([float(row["grad_change"]) for row in rows])
        if not curves:
            continue
        min_len = min(len(curve) for curve in curves)
        arr = np.array([curve[:min_len] for curve in curves])
        ax.plot(np.arange(1, min_len + 1), arr.mean(axis=0), label=model_name)
    ax.set_xlabel("training step")
    ax.set_ylabel("mean gradient change")
    ax.set_title("Gradient change proxy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "gradient_change_comparison.png", dpi=160)
    plt.close(fig)


def parse_lrs(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 2 BatchNorm experiments")
    parser.add_argument("--mode", choices=["compare", "landscape", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--landscape-epochs",
        type=int,
        default=0,
        help="Epochs for each loss-landscape run. Use 0 to reuse --epochs.",
    )
    parser.add_argument("--learning-rates", default="0.001,0.002,0.0001,0.0005")
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="task2_outputs")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--progress-interval", type=int, default=50)
    parser.add_argument("--subset-train", type=int, default=0)
    parser.add_argument("--subset-test", type=int, default=0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stop after N epochs without test accuracy improvement. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=10,
        help="Do not early stop before this many epochs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.landscape_epochs <= 0:
        args.landscape_epochs = args.epochs
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader = build_loaders(args)
    learning_rates = parse_lrs(args.learning_rates)
    summaries: list[dict[str, object]] = []

    print(f"device: {device}")
    print(
        f"settings: epochs={args.epochs}, landscape_epochs={args.landscape_epochs}, "
        f"min_epochs={args.min_epochs}, patience={args.patience}"
    )

    if args.mode in ("compare", "all"):
        for model_name in MODEL_NAMES:
            summaries.append(
                train_model(
                    model_name,
                    lr=learning_rates[0],
                    args=args,
                    train_loader=train_loader,
                    test_loader=test_loader,
                    device=device,
                    run_name=f"compare_{model_name}",
                    record_steps=False,
                )
            )
        plot_compare(out_dir)

    if args.mode in ("landscape", "all"):
        old_epochs = args.epochs
        args.epochs = args.landscape_epochs
        for model_name in MODEL_NAMES:
            for lr in learning_rates:
                summaries.append(
                    train_model(
                        model_name,
                        lr=lr,
                        args=args,
                        train_loader=train_loader,
                        test_loader=test_loader,
                        device=device,
                        run_name=f"landscape_{model_name}_lr_{lr:g}",
                        record_steps=True,
                    )
                )
        args.epochs = old_epochs
        plot_landscape(out_dir, learning_rates)
        plot_gradient_changes(out_dir, learning_rates)

    if summaries:
        write_csv(
            summaries,
            out_dir / "summary.csv",
            [
                "run_name",
                "model_name",
                "optimizer",
                "lr",
                "parameters",
                "best_epoch",
                "best_test_acc",
                "best_test_error",
                "total_seconds",
            ],
        )

    print(f"\nTask 2 outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
