# =============================================================================
# Batch LogProbs Processing Script
# =============================================================================
# Edit these variables to configure the batch job

# Input: Directory containing NPZ logprob files
$InputDirectory = ".\datasets\logprobs"

# Output: CSV file to store results
$OutputCSV = ".\logprobs.csv"

# Optimization configurations to test (script will run once for each config)
# Each config is a hashtable with:
#   - optimize: comma-separated parameters to optimize (or empty for eval-only)
#   - fixed: array of fixed params (e.g., @("min_p=0.1", "alpha=1.0"))
# Example:
# $OptimizeConfigs = @(
#     @{ optimize = "temperature,alpha,beta"; fixed = @("min_p=0.0") },
#     @{ optimize = "temperature"; fixed = @("min_p=0.1", "alpha=1.0", "beta=1.0") },
#     @{ optimize = "alpha,beta"; fixed = @("min_p=0.05", "temperature=1.0") },
#     @{ optimize = ""; fixed = @("min_p=0.0", "alpha=0.5", "beta=2.0") }  # eval-only
# )
$OptimizeConfigs = @(
    @{ optimize = "temperature,alpha,beta"; fixed = @("min_p=0.0") },
    @{ optimize = "temperature,alpha,beta"; fixed = @("min_p=0.05") },
    @{ optimize = "temperature,alpha,beta"; fixed = @("min_p=0.10") },
    @{ optimize = "temperature,alpha,beta"; fixed = @("min_p=0.20") },
    @{ optimize = "temperature"; fixed = @("min_p=0.0") }
    @{ optimize = "temperature"; fixed = @("min_p=0.05") }
    @{ optimize = "temperature"; fixed = @("min_p=0.10") }
    @{ optimize = "temperature"; fixed = @("min_p=0.20") }
)

# Random seed for reproducibility (optional, leave empty for random)
$RandomSeed = ""

# Additional options: --eval-only to skip optimization, or other CLI options
$AdditionalOptions = ""

# =============================================================================

# Build seed string
$SeedStr = ""
if ($RandomSeed) {
    $SeedStr = "--seed $RandomSeed"
}

# Get all NPZ files in the input directory
$NPZFiles = Get-ChildItem -Path $InputDirectory -Filter "*.npz" -File

if ($NPZFiles.Count -eq 0) {
    Write-Host "No .npz files found in $InputDirectory" -ForegroundColor Red
    exit 1
}

$TotalConfigs = $OptimizeConfigs.Count
$TotalRuns = $NPZFiles.Count * $TotalConfigs

Write-Host "Found $($NPZFiles.Count) NPZ files to process" -ForegroundColor Cyan
Write-Host "Optimization configs: $TotalConfigs" -ForegroundColor Cyan
Write-Host "Total runs: $TotalRuns" -ForegroundColor Cyan
Write-Host "Output will be saved to: $OutputCSV" -ForegroundColor Cyan
Write-Host ""

# Initialize or clear the output CSV (only once at the start)
if (Test-Path $OutputCSV) {
    Remove-Item $OutputCSV
}

$ProcessedCount = 0
$FailedCount = 0

# Loop through each optimization config
foreach ($ConfigIdx in 0..($OptimizeConfigs.Count - 1)) {
    $Config = $OptimizeConfigs[$ConfigIdx]
    $OptimizeStr = $Config.optimize
    $ConfigFixedParams = $Config.fixed
    
    # Build config label for display
    $ConfigLabel = if ($OptimizeStr) { "optimize=$OptimizeStr" } else { "eval-only" }
    if ($ConfigFixedParams.Count -gt 0) {
        $ConfigLabel += ", fixed=$($ConfigFixedParams -join ',')"
    }
    
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "Config $($ConfigIdx + 1)/$TotalConfigs : $ConfigLabel" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
    
    # Build fixed params string
    $FixedParamsStr = ""
    if ($ConfigFixedParams.Count -gt 0) {
        $FixedParamsStr = ($ConfigFixedParams | ForEach-Object { "--fix $_" }) -join " "
    }
    
    # Build the optimize string
    $OptimizeCmdStr = if ($OptimizeStr) { "--optimize $OptimizeStr" } else { "" }
    
    foreach ($File in $NPZFiles) {
        $FileName = $File.Name
        $FilePath = $File.FullName
        
        $ProcessedCount++
        Write-Host "  [$ProcessedCount/$TotalRuns] $FileName" -ForegroundColor Yellow
        
        # Build the command
        $Cmd = "python -m scripts.analyze_logprobs_cli `"$FilePath`" $OptimizeCmdStr $FixedParamsStr $SeedStr $AdditionalOptions --export-csv `"$OutputCSV`" --append  --n-random-starts 9"
        
        # Execute the command
        Invoke-Expression $Cmd
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "    Success" -ForegroundColor Green
        } else {
            $FailedCount++
            Write-Host "    Failed (exit code: $LASTEXITCODE)" -ForegroundColor Red
        }
    }
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Batch processing complete!" -ForegroundColor Cyan
Write-Host "  Total runs: $TotalRuns" -ForegroundColor Cyan
Write-Host "  Successful: $($TotalRuns - $FailedCount)" -ForegroundColor Green
if ($FailedCount -gt 0) {
    Write-Host "  Failed: $FailedCount" -ForegroundColor Red
}
Write-Host "  Results saved to: $OutputCSV" -ForegroundColor Cyan
