$models = @(
    "gpt-oss:20b",
    "qwen3:8b",
    "gemma3:27b",
    "llama3.1:8b"
)

$seeds = @("42", "43", "44", "45", "46")
$seedArg = $seeds -join ","
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"

foreach ($model in $models) {
    $safeModel = $model.Replace(":", "_").Replace("/", "_")
    $logPath = "paper/results/run_gis_${safeModel}_${timestamp}.log"
    Write-Host ("Running GIS batch for " + $model + " -> " + $logPath)
    python paper/experiment_paper.py --run --gis-only --model $model --seeds $seedArg *>> $logPath
}
