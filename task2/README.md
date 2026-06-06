# Task 2: Batch Normalization

This folder implements the Batch Normalization experiments required by Project 2.

## Smoke Test

```powershell
python task2\train_task2.py --mode all --epochs 1 --landscape-epochs 1 --subset-train 256 --subset-test 128 --data-root data --progress-interval 1
```

## VGG-A vs VGG-A + BN

```powershell
python task2\train_task2.py --mode compare --epochs 30 --data-root data --progress-interval 50
```

Outputs:

- `task2_outputs/compare_vgg_a/history.csv`
- `task2_outputs/compare_vgg_a_bn/history.csv`
- `task2_outputs/vgg_bn_comparison.png`

## Loss Landscape Experiment

```powershell
python task2\train_task2.py --mode landscape --epochs 1000 --data-root data --progress-interval 50 --min-epochs 30 --patience 20
```

Default learning rates follow the project handout:

```text
0.001, 0.002, 0.0001, 0.0005
```

Outputs:

- `task2_outputs/loss_landscape_comparison.png`
- `task2_outputs/gradient_change_comparison.png`
- `task2_outputs/landscape_<model>_lr_<lr>/step_losses.csv`
- `task2_outputs/landscape_<model>_lr_<lr>/grad_changes.csv`

## Full Task 2 Run

```powershell
python task2\train_task2.py --mode all --epochs 1000 --data-root data --progress-interval 50 --min-epochs 30 --patience 20
```

Use the generated figures and `task2_outputs/summary.csv` in the report.
