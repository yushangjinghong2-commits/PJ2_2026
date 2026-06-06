$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$experiments = @(
    "baseline",
    "small",
    "leaky_relu",
    "adam",
    "no_weight_decay",
    "label_smoothing"
)

foreach ($experiment in $experiments) {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Running Task 1 experiment: $experiment"
    Write-Host "============================================================"

    python task1\train_task1.py `
        --experiment $experiment `
        --epochs 1000 `
        --data-root data `
        --progress-interval 50 `
        --min-epochs 80 `
        --patience 30
}

Write-Host ""
Write-Host "All Task 1 experiments finished. Summary: task1_outputs\summary.csv"
