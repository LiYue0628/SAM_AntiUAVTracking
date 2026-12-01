# Test set (20 sequences, full length): fine-tuned detection decoder + all association fixes.
# Resumable: sequences with a finished .txt/.json are skipped by run_discovery.py.
$ErrorActionPreference = 'Continue'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
$py = 'D:\anaconda\envs\MOTIP\python.exe'
$data = 'D:\1A_liyue\code\CVPR_spilt_data_sampled_large\test'
$out = 'experiments\sam21_tiny\outputs\test_final_ft512_fix'
New-Item -ItemType Directory -Force "$out\predictions" | Out-Null
& $py experiments/sam21_tiny/run_discovery.py --data $data --out "$out\predictions" --grid 48 --quality 0.55 `
  --score iou_obj --decoder experiments\sam21_tiny\weights\ft512_decoder_20261128.pt `
  --fix dedup stage2 suppress merge age --diagnostics *>> "$out\run.log"
& $py experiments/sam21_tiny/evaluate_discovery.py --data $data --out $out *>> "$out\eval.log"
Push-Location experiments\sam21_tiny
& $py analyze_id_breaks.py --data $data --pred "..\..\$out\predictions" --out "..\..\$out\id_breaks" *>> "..\..\$out\analysis.log"
Pop-Location
'done' | Out-File "$out\done.txt"
