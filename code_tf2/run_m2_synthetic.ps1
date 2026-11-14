# =====================================================================================
# run_m2_synthetic.ps1: runs Milestone 2 so far (DAG-GNN graph + GAT), saves the results
# -------------------------------------------------------------------------------------
# Two datasets, chosen with -Data:
#
#   -Data synthetic  (default)  synthetic_credit_clean.csv, where the TRUE graph is known
#       1. DagGnn.py --synthetic         DAG-GNN vs DirectLiNGAM against the true graph (SHD, TPR, FDR)
#       2. Dependency.py --graph daggnn  GAT on the graph DAG-GNN learned
#       3. Dependency.py --graph true    GAT on the true graph (best case)
#       4. Dependency.py --graph full    GAT on the fully connected graph (no graph learning)
#       -> results in code_tf2\results_m2_gnn\
#
#   -Data gmsc / -Data heloc  a real dataset (same train/test split as run_baseline.py)
#       1. DagGnn.py --dataset <d>                  DAG-GNN graph next to the DirectLiNGAM graph (no true graph exists)
#       2. Dependency.py --dataset <d> --graph daggnn   GAT on that DAG-GNN graph (reuses the graph from step 1)
#       3. Dependency.py --dataset <d> --graph full     GAT on the fully connected graph
#       -> results in code_tf2\results_m2_gnn_gmsc\ or code_tf2\results_m2_gnn_heloc\
#       data files: ..\data\givme\give_me_*.csv  or  ..\data\heloc\heloc_*.csv
#
# Files per step:  <name>.txt = the clean tables,  <name>_log.txt = TensorFlow warnings / errors
#
# How to run (from the code_tf2 folder, with the .venv active):
#   powershell -ExecutionPolicy Bypass -File .\run_m2_synthetic.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_m2_synthetic.ps1 -Data gmsc
#   powershell -ExecutionPolicy Bypass -File .\run_m2_synthetic.ps1 -Data heloc
# Optional: -Regenerate first rebuilds the synthetic CSVs with synthetic_credit.py (needs pandas)
# =====================================================================================
param(
    [ValidateSet("synthetic", "gmsc", "heloc")][string]$Data = "synthetic",
    [string]$SynDir = "..\data\synthetic_data",   # folder with the synthetic CSVs
    [int]$Seed = 619,
    [switch]$Regenerate
)

$ErrorActionPreference = "Continue"     # TensorFlow writes warnings to stderr; they must not stop the script
$env:TF_CPP_MIN_LOG_LEVEL = "2"         # hide most TensorFlow info messages
$env:PYTHONIOENCODING = "utf-8"

# ---- 1. Checks before running anything ----
python -c "import tensorflow" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "TensorFlow not found. Activate the environment first: ..\.venv\Scripts\Activate.ps1" -ForegroundColor Red
    exit 1
}

# One helper: run a python command, tables -> <name>.txt, warnings -> <name>_log.txt
function Run-Step($out, $name, $pyArgs) {
    Write-Host "`n=== $name  (python $($pyArgs -join ' '))" -ForegroundColor Cyan
    $t0 = Get-Date
    python @pyArgs 2> "$out\${name}_log.txt" | Out-File -Encoding utf8 "$out\$name.txt"
    $code = $LASTEXITCODE
    $sec = [int]((Get-Date) - $t0).TotalSeconds
    if ($code -ne 0) {
        Write-Host "FAILED (exit $code) after $sec s. Open $out\${name}_log.txt for the error." -ForegroundColor Red
    } else {
        Write-Host "done in $sec s -> $out\$name.txt" -ForegroundColor Green
    }
}

if ($Data -eq "synthetic") {
    # ---- 2a. Synthetic data ----
    if (-not (Test-Path $SynDir)) {
        Write-Host "Folder '$SynDir' not found. Run again with: -SynDir `"path\to\your\synthetic folder`"" -ForegroundColor Red
        exit 1
    }
    if ($Regenerate) {
        Write-Host "Regenerating the synthetic CSVs with synthetic_credit.py ..."
        Push-Location $SynDir
        python synthetic_credit.py
        Pop-Location
    }
    $csv = Join-Path $SynDir "synthetic_credit_clean.csv"
    $adj = Join-Path $SynDir "true_adjacency.csv"
    foreach ($f in @($csv, $adj)) {
        if (-not (Test-Path $f)) { Write-Host "Missing file: $f" -ForegroundColor Red; exit 1 }
    }
    $out = "results_m2_gnn"
    New-Item -ItemType Directory -Force -Path $out | Out-Null

    Run-Step $out "graph_recovery_synthetic" @("DagGnn.py", "--synthetic", "--syn_csv", $csv, "--syn_adj", $adj, "--seed", $Seed, "--out_dir", $out)
    foreach ($g in @("daggnn", "true", "full")) {
        Run-Step $out "gat_synthetic_$g" @("Dependency.py", "--syn_csv", $csv, "--syn_adj", $adj, "--graph", $g, "--seed", $Seed, "--out_dir", $out)
    }

    Write-Host "`n=== SUMMARY (synthetic)" -ForegroundColor Cyan
    Select-String -Path "$out\graph_recovery_synthetic.txt" -Pattern "DirectLiNGAM:|DAG-GNN, threshold" | ForEach-Object { $_.Line }
    foreach ($g in @("daggnn", "true", "full")) {
        Write-Host "`n-- GAT on the '$g' graph"
        Select-String -Path "$out\gat_synthetic_$g.txt" -Pattern '^graph|^average|AUC of' | ForEach-Object { $_.Line }
    }
}
else {
    # ---- 2b. A real dataset (gmsc or heloc) ----
    $dir = @{ gmsc = "..\data\givme"; heloc = "..\data\heloc" }[$Data]
    $prefix = @{ gmsc = "give_me"; heloc = "heloc" }[$Data]
    foreach ($f in @("${prefix}_x.csv", "${prefix}_x_c.csv")) {
        if (-not (Test-Path (Join-Path $dir $f))) {
            Write-Host "Missing file: $(Join-Path $dir $f). Run the preprocessing script first (preprocessing\make_givme.py or make_heloc.py)." -ForegroundColor Red
            exit 1
        }
    }
    $out = "results_m2_gnn_$Data"
    New-Item -ItemType Directory -Force -Path $out | Out-Null

    # Step 1 learns the DAG-GNN graph and saves it; step 2 reuses that SAME graph (--A_file)
    Run-Step $out "graph_$Data" @("DagGnn.py", "--dataset", $Data, "--seed", $Seed, "--out_dir", $out)
    Run-Step $out "gat_${Data}_daggnn" @("Dependency.py", "--dataset", $Data, "--graph", "daggnn", "--A_file", "$out\daggnn_A_weighted.npy", "--seed", $Seed, "--out_dir", $out)
    Run-Step $out "gat_${Data}_full" @("Dependency.py", "--dataset", $Data, "--graph", "full", "--seed", $Seed, "--out_dir", $out)

    Write-Host "`n=== SUMMARY ($Data)" -ForegroundColor Cyan
    Select-String -Path "$out\graph_$Data.txt" -Pattern "edges at threshold" | ForEach-Object { $_.Line }
    foreach ($g in @("daggnn", "full")) {
        Write-Host "`n-- GAT on the '$g' graph"
        Select-String -Path "$out\gat_${Data}_$g.txt" -Pattern '^graph|^average|AUC of|rejects' | ForEach-Object { $_.Line }
    }
}
Write-Host "`nAll files are in code_tf2\$out\" -ForegroundColor Green
