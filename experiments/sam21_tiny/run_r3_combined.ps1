# Round 3: both effective prompt sources together, on top of the round-2 combined setup.
Set-Location $PSScriptRoot
$a = @('--decoder', 'experiments\sam21_tiny\weights\ft512_decoder_20261128.pt',
       '--box-head', 'experiments\sam21_tiny\weights\box_head_20261202.pt', '--max-misses', '30',
       '--fix', 'dedup', 'stage2', 'suppress', 'merge_obs', 'age', 'kf', '--prompts', 'spots', 'tracks', '--spot-k', '128')
& pwsh -NoProfile -File .\run_val_round2.ps1 r3_spots_tracks @a
