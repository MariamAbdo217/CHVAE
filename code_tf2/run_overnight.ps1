# run_overnight.ps1: everything still needed for the final results, one run after the other.
# Run from code_tf2:   powershell -ExecutionPolicy Bypass -File .\run_overnight.ps1
# Progress: results_overnight\progress.txt   Logs: results_overnight\logs\
# A run that crashes is logged and the script goes on with the next one.
$ErrorActionPreference = 'Continue'
$env:TF_CPP_MIN_LOG_LEVEL = '3'
$ALL = 'baseline,filter,rank,action,topk,diverse'
New-Item -ItemType Directory -Force -Path results_overnight\logs | Out-Null
$progress = 'results_overnight\progress.txt'

# name, arguments, seed
$runs = @(
  # 1. HELOC with the better-trained generator (50 epochs), replaces the old unusable HELOC results
  @('heloc_gat_full_s619', "--data heloc --dep_model gat_full --epochs 50 --methods $ALL --out_dir results_final\heloc", 619),
  @('heloc_linear_s619',   "--data heloc --dep_model linear_lingam --epochs 50 --methods baseline,filter,rank --out_dir results_final\heloc", 619),
  @('heloc_stable_s619',   "--data heloc --dep_model stable_gat --epochs 50 --methods filter,rank --out_dir results_final\heloc", 619),
  # 2. two more seeds, so we can report a mean and a standard deviation
  @('synthetic_gat_full_s1', "--data synthetic --dep_model gat_full --methods $ALL --out_dir results_seeds\seed1\synthetic", 1),
  @('synthetic_linear_s1',   "--data synthetic --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_seeds\seed1\synthetic", 1),
  @('gmsc_gat_full_s1',      "--data gmsc --dep_model gat_full --methods $ALL --out_dir results_seeds\seed1\gmsc", 1),
  @('gmsc_linear_s1',        "--data gmsc --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_seeds\seed1\gmsc", 1),
  @('heloc_gat_full_s1',     "--data heloc --dep_model gat_full --epochs 50 --methods $ALL --out_dir results_seeds\seed1\heloc", 1),
  @('synthetic_gat_full_s2', "--data synthetic --dep_model gat_full --methods $ALL --out_dir results_seeds\seed2\synthetic", 2),
  @('synthetic_linear_s2',   "--data synthetic --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_seeds\seed2\synthetic", 2),
  @('gmsc_gat_full_s2',      "--data gmsc --dep_model gat_full --methods $ALL --out_dir results_seeds\seed2\gmsc", 2),
  @('gmsc_linear_s2',        "--data gmsc --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_seeds\seed2\gmsc", 2),
  @('heloc_gat_full_s2',     "--data heloc --dep_model gat_full --epochs 50 --methods $ALL --out_dir results_seeds\seed2\heloc", 2)
)

foreach ($r in $runs) {
  $name = $r[0]; $a = $r[1]; $seed = $r[2]
  $log = "results_overnight\logs\$name.txt"
  "=== $(Get-Date -Format HH:mm:ss) start $name" | Tee-Object -FilePath $progress -Append
  $t0 = Get-Date
  $cmd = "python run_baseline.py $a --seed $seed --max_step 100"
  cmd /c "$cmd > $log 2>&1"
  $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
  if ($LASTEXITCODE -eq 0) { $s = 'OK' } else { $s = "FAILED (exit $LASTEXITCODE) - see $log" }
  "    $(Get-Date -Format HH:mm:ss) $name $s after $min min" | Tee-Object -FilePath $progress -Append
}

# figures from the new HELOC results
"=== $(Get-Date -Format HH:mm:ss) make_figures" | Tee-Object -FilePath $progress -Append
cmd /c "python make_figures.py > results_overnight\logs\make_figures.txt 2>&1"
"=== all done $(Get-Date -Format HH:mm:ss)" | Tee-Object -FilePath $progress -Append
