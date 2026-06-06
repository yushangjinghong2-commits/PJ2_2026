# Task 1: CIFAR-10 Classification

This folder contains a complete implementation for Project 2 Task 1.

## What It Does

- Trains a CNN on CIFAR-10.
- Includes the required network components: fully connected layers, 2D convolution, 2D pooling, and activations.
- Includes BatchNorm and Dropout as extra optimization modules.
- Runs comparison experiments for filters, activation, optimizer, regularization, and BatchNorm.
- Saves model weights, training curves, confusion matrix, first-layer filter visualization, and CSV summaries.

## Quick Smoke Test

Run a tiny subset first to make sure the environment works:

```powershell
python task1\train_task1.py --experiment baseline --epochs 1 --subset-train 512 --subset-test 256 --download
```

## Full Baseline

```powershell
python task1\train_task1.py --experiment baseline --epochs 50 --download
```

## Report-Ready Experiments

```powershell
python task1\train_task1.py --experiment all --epochs 50 --download
```

For a stronger final result, increase to `--epochs 100`.

## Outputs

By default, outputs are saved under `task1_outputs/`:

- `summary.csv`: comparison table for all experiments.
- `<experiment>/best_model.pt`: best model weights.
- `<experiment>/history.csv`: per-epoch loss and accuracy.
- `<experiment>/curves.png`: loss and accuracy curves.
- `<experiment>/confusion_matrix.png`: final confusion matrix.
- `<experiment>/first_layer_filters.png`: visualization of first convolution filters.

## Suggested Report Table

Use `task1_outputs/summary.csv` to report:

- experiment name
- channels / activation / optimizer / weight decay
- parameter count
- best test accuracy
- best test error
- training time

The best model is usually expected from `baseline`, `wide`, or `adam`, depending on training time and GPU.
