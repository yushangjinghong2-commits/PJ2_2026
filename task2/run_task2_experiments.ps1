$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

python task2\train_task2.py `
    --mode all `
    --epochs 1000 `
    --landscape-epochs 1000 `
    --data-root data `
    --progress-interval 50 `
    --min-epochs 30 `
    --patience 20

Write-Host ""
Write-Host "Task 2 experiments finished. Outputs: task2_outputs"
