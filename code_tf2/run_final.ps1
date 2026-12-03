# run_final.ps1: every final-delivery experiment, one after the other.
# Run from code_tf2:   powershell -ExecutionPolicy Bypass -File .\run_final.ps1
# Results go to results_final\<dataset>\ ; one log per run in results_final\logs\ ; progress in results_final\progress.txt
# A run that crashes is logged and the script goes on with the next one.
$ErrorActionPreference = 'Continue'
$env:TF_CPP_MIN_LOG_LEVEL = '3'
$ALL = 'baseline,filter,rank,action,topk,diverse'
New-Item -ItemType Directory -Force -Path results_final\logs | Out-Null
$progress = 'results_final\progress.txt'

$runs = @(
  # name                          arguments
  @('synthetic_gat_full',   "--data synthetic --dep_model gat_full --methods $ALL --out_dir results_final\synthetic"),
  @('synthetic_linear',     "--data synthetic --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_final\synthetic"),
  @('synthetic_daggnn',     "--data synthetic --dep_model daggnn_gat --methods filter,rank --out_dir results_final\synthetic"),
  @('synthetic_stable',     "--data synthetic --dep_model stable_gat --methods filter,rank --out_dir results_final\synthetic"),
  @('gmsc_gat_full',        "--data gmsc --dep_model gat_full --methods $ALL --out_dir results_final\gmsc"),
  @('gmsc_linear',          "--data gmsc --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_final\gmsc"),
  @('gmsc_stable',          "--data gmsc --dep_model stable_gat --methods filter,rank --out_dir results_final\gmsc"),
  @('heloc_gat_full',       "--data heloc --dep_model gat_full --methods $ALL --out_dir results_final\heloc"),
  @('heloc_linear',         "--data heloc --dep_model linear_lingam --methods baseline,filter,rank --out_dir results_final\heloc"),
  @('heloc_stable',         "--data heloc --dep_model stable_gat --methods filter,rank --out_dir results_final\heloc"),
  @('synthetic_mlp',        "--data synthetic --dep_model gat_full --clf mlp --methods baseline,filter,rank,action,diverse --out_dir results_final\synthetic_mlp")
)

foreach ($r in $runs) {
  $name, $a = $r[0], $r[1]
  $log = "results_final\logs\$name.txt"
  "=== $(Get-Date -Format HH:mm:ss) start $name" | Tee-Object -FilePath $progress -Append
  $t0 = Get-Date
  $cmd = "python run_baseline.py $a --seed 619 --max_step 100"
  cmd /c "$cmd > $log 2>&1"
  $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
  if ($LASTEXITCODE -eq 0) { $s = 'OK' } else { $s = "FAILED (exit $LASTEXITCODE) - see $log" }
  "    $(Get-Date -Format HH:mm:ss) $name $s after $min min" | Tee-Object -FilePath $progress -Append
}
"=== all runs finished $(Get-Date -Format HH:mm:ss). Next: python make_figures.py" | Tee-Object -FilePath $progress -Append
