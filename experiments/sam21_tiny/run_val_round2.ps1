# Round-2 ablations on validation (10 sequences x first 300 frames, fine-tuned decoder).
# Usage: pwsh -File run_val_round2.ps1 <name> <extra args...>
param([Parameter(Mandatory)][string]$Name, [Parameter(ValueFromRemainingArguments)][string[]]$Extra)
$ErrorActionPreference = 'Continue'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
$py = 'D:\anaconda\envs\MOTIP\python.exe'
$data = 'D:\1A_liyue\code\CVPR_spilt_data_sampled_large\val'
$out = "experiments\sam21_tiny\outputs\val_r2_$Name"
New-Item -ItemType Directory -Force "$out\predictions" | Out-Null
& $py experiments/sam21_tiny/run_discovery.py --data $data --out "$out\predictions" --grid 48 --max-frames 300 `
  --quality 0.55 --score iou_obj --diagnostics @Extra *>> "$out\run.log"
& $py experiments/sam21_tiny/evaluate_discovery.py --data $data --out $out --allow-truncated *>> "$out\eval.log"
Push-Location experiments\sam21_tiny
& $py analyze_id_breaks.py --data $data --pred "..\..\$out\predictions" --out "..\..\$out\id_breaks" *>> "..\..\$out\analysis.log"
Pop-Location
'done' | Out-File "$out\done.txt"
