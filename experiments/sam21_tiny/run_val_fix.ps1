# Validation re-runs with association fixes (10 sequences x first 300 frames, diagnostics on).
$ErrorActionPreference = 'Continue'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
$py = 'D:\anaconda\envs\MOTIP\python.exe'
$data = 'D:\1A_liyue\code\CVPR_spilt_data_sampled_large\val'
$ft = @('--quality', '0.55', '--score', 'iou_obj', '--decoder', 'experiments\sam21_tiny\outputs\ft512_v2\decoder_last.pt')
$all = @('--fix', 'dedup', 'stage2', 'suppress', 'merge', 'age')
$runs = @(
  @{ out = 'experiments\sam21_tiny\outputs\val_fix_ft512_all'; extra = $ft + $all },
  @{ out = 'experiments\sam21_tiny\outputs\val_fix_ft512_dedup'; extra = $ft + @('--fix', 'dedup') },
  @{ out = 'experiments\sam21_tiny\outputs\val_fix_pretrained_all'; extra = @('--quality', '0.55') + $all }
)
foreach ($r in $runs) {
  New-Item -ItemType Directory -Force "$($r.out)\predictions" | Out-Null
  & $py experiments/sam21_tiny/run_discovery.py --data $data --out "$($r.out)\predictions" --grid 48 --max-frames 300 --diagnostics @($r.extra) *>> "$($r.out)\run.log"
  & $py experiments/sam21_tiny/evaluate_discovery.py --data $data --out $r.out --allow-truncated *>> "$($r.out)\eval.log"
  Push-Location experiments\sam21_tiny
  & $py analyze_id_breaks.py --data $data --pred "..\..\$($r.out)\predictions" --out "..\..\$($r.out)\id_breaks" *>> "..\..\$($r.out)\analysis.log"
  Pop-Location
  'done' | Out-File "$($r.out)\done.txt"
}
