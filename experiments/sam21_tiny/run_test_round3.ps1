# Test set (20 sequences, full length): final round-3 configuration, frozen before this run.
# Resumable: finished sequences are skipped by run_discovery.py.
$ErrorActionPreference = 'Continue'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
$py = 'D:\anaconda\envs\MOTIP\python.exe'
$data = 'D:\1A_liyue\code\CVPR_spilt_data_sampled_large\test'
$out = 'experiments\sam21_tiny\outputs\test_round3_final'
$off = 'experiments\sam21_tiny\outputs\test_round3_final_offline'
New-Item -ItemType Directory -Force "$out\predictions", $off | Out-Null
& $py experiments/sam21_tiny/run_discovery.py --data $data --out "$out\predictions" --grid 48 --quality 0.55 `
  --score iou_obj --decoder experiments\sam21_tiny\weights\ft512_decoder_20261128.pt `
  --box-head experiments\sam21_tiny\weights\box_head_20261202.pt `
  --fix dedup stage2 suppress merge_obs age kf --max-misses 30 `
  --prompts spots tracks --spot-k 128 --diagnostics *>> "$out\run.log"
& $py experiments/sam21_tiny/evaluate_discovery.py --data $data --out $out *>> "$out\eval.log"
Push-Location experiments\sam21_tiny
& $py analyze_id_breaks.py --data $data --pred "..\..\$out\predictions" --out "..\..\$out\id_breaks" *>> "..\..\$out\analysis.log"
Pop-Location
# Offline variant (uses future frames; reported separately)
& $py experiments/sam21_tiny/postprocess_tracks.py --pred "$out\predictions" --out "$off\predictions" `
  --max-gap 8 --min-length 20 *>> "$off\post.log"
& $py experiments/sam21_tiny/evaluate_discovery.py --data $data --out $off *>> "$off\eval.log"
'done' | Out-File "$out\done.txt"
