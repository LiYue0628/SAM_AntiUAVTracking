# Round 3 item 1: single-frame candidate P/R/F1 with extra prompts (fine-tuned decoder + box head only).
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$env:PYTHONPATH = (Resolve-Path '..\..\.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
$py = 'D:\anaconda\envs\MOTIP\python.exe'
$common = @('--decoder', 'weights\ft512_decoder_20261128.pt', '--box-head', 'weights\box_head_20261202.pt', '--last-only')
$runs = @(
  @('g48', '--grid', '48'),
  @('g48_spots128', '--grid', '48', '--prompts', 'spots', '--spot-k', '128'),
  @('g48_spots256', '--grid', '48', '--prompts', 'spots', '--spot-k', '256'),
  @('g64', '--grid', '64')
)
New-Item -ItemType Directory -Force outputs\r3_candidates | Out-Null
foreach ($r in $runs) {
  $name = $r[0]; $extra = $r[1..($r.Length-1)]
  & $py eval_candidates.py --out "results\val_candidates_r3_$name.csv" @common @extra *> "outputs\r3_candidates\$name.log"
}
'done' | Out-File outputs\r3_candidates\done.txt
