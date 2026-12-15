# Round 3 tracking ablations on validation (10 seq x 300 frames), each on top of the round-2 combined setup.
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
while (-not (Test-Path outputs\r3_candidates\done.txt)) { Start-Sleep 60 }
$base = @('--decoder', 'experiments\sam21_tiny\weights\ft512_decoder_20261128.pt',
          '--box-head', 'experiments\sam21_tiny\weights\box_head_20261202.pt', '--max-misses', '30')
$fix = @('dedup', 'stage2', 'suppress', 'merge_obs', 'age', 'kf')
$runs = [ordered]@{
  'r3_low'      = @('--fix') + $fix + @('low', '--low-quality', '0.35')
  'r3_motion'   = @('--fix') + $fix + @('motion')
  'r3_tracks'   = @('--fix') + $fix + @('--prompts', 'tracks')
  'r3_spots128' = @('--fix') + $fix + @('--prompts', 'spots', '--spot-k', '128')
}
foreach ($name in $runs.Keys) {
  if (Test-Path "outputs\val_r2_$name\done.txt") { continue }
  $args_ = $base + $runs[$name]
  & pwsh -NoProfile -File .\run_val_round2.ps1 $name @args_
}
'done' | Out-File outputs\r3_queue_done.txt
