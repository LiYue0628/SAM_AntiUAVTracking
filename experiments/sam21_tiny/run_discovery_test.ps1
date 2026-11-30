param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Data,
    [Parameter(Mandatory = $true)][int]$Grid,
    [Parameter(Mandatory = $true)][double]$Quality
)

$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = (Resolve-Path (Join-Path $PSScriptRoot '..\..\.local-deps\sam21-eval')).Path
$outDir = Join-Path $PSScriptRoot 'outputs\discovery512'
$motionPath = Join-Path $PSScriptRoot 'outputs\test512\background_motion.json'
$statusPath = Join-Path $outDir 'status.txt'
New-Item -ItemType Directory -Path $outDir -Force | Out-Null
try {
    Set-Content -LiteralPath $statusPath -Value 'running inference'
    & $Python -u (Join-Path $PSScriptRoot 'run_discovery.py') --data $Data --out (Join-Path $outDir 'predictions') --image-size 512 --grid $Grid --quality $Quality
    if ($LASTEXITCODE -ne 0) { throw "Inference exited with code $LASTEXITCODE" }
    Set-Content -LiteralPath $statusPath -Value 'scoring'
    $motionArgs = if (Test-Path -LiteralPath $motionPath) { @('--motion', $motionPath) } else { @() }
    & $Python -u (Join-Path $PSScriptRoot 'evaluate_discovery.py') --data $Data --out $outDir @motionArgs
    if ($LASTEXITCODE -ne 0) { throw "Evaluation exited with code $LASTEXITCODE" }
    Set-Content -LiteralPath $statusPath -Value 'rendering'
    & $Python -u (Join-Path $PSScriptRoot 'visualize.py') --data $Data --out $outDir --automatic
    if ($LASTEXITCODE -ne 0) { throw "Visualization exited with code $LASTEXITCODE" }
    Set-Content -LiteralPath $statusPath -Value 'complete'
} catch {
    Set-Content -LiteralPath $statusPath -Value "failed: $_"
    throw
}
