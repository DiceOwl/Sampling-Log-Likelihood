# =============================================================================
# Batch Parameter Sweep Script
# =============================================================================
# Edit these variables to configure the batch job

# Input: Directory containing NPZ logprob files
$InputDirectory = ".\datasets\logprobs"

# Output: Directory to save all plots
$OutputDirectory = ".\plots"

# Alpha values to test (Beta distribution alpha parameter)
$AlphaValues = @(1.0)

# Beta values to test (Beta distribution beta parameter)
$BetaValues = @(1.0)

# Temperature values to sweep (optional, leave empty for defaults)
# $Temperatures = "0.1,0.5,1.0,1.5,2.0"
$Temperatures = ""

# Min_p values to sweep (optional, leave empty for defaults)
# $MinPs = "0.0,0.05,0.1,0.2"
$MinPs = "0.0,0.05,0.1,0.2"

# Epsilon value for OOD detection (default: 0.01)
$Epsilon = ""

# Additional options: --no-ood to hide OOD lines, --csv-output to save CSV
$AdditionalOptions = ""

# =============================================================================

# Build temperature string
$TempStr = ""
if ($Temperatures) {
    $TempStr = "--temperatures `"$Temperatures`""
}

# Build min-p string
$MinPStr = ""
if ($MinPs) {
    $MinPStr = "--min-ps `"$MinPs`""
}

# Build epsilon string
$EpsilonStr = ""
if ($Epsilon) {
    $EpsilonStr = "--epsilon $Epsilon"
}

# Create output directory if it doesn't exist
if (-not (Test-Path $OutputDirectory)) {
    New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
}

# Get all NPZ files in the input directory
$NPZFiles = Get-ChildItem -Path $InputDirectory -Filter "*.npz" -File

if ($NPZFiles.Count -eq 0) {
    Write-Host "No .npz files found in $InputDirectory" -ForegroundColor Red
    exit 1
}

$TotalAlphaBetaCombos = $AlphaValues.Count * $BetaValues.Count
$TotalRuns = $NPZFiles.Count * $TotalAlphaBetaCombos

Write-Host "Found $($NPZFiles.Count) NPZ files to process" -ForegroundColor Cyan
Write-Host "Alpha values: $($AlphaValues -join ', ')" -ForegroundColor Cyan
Write-Host "Beta values: $($BetaValues -join ', ')" -ForegroundColor Cyan
Write-Host "Alpha/Beta combinations: $TotalAlphaBetaCombos" -ForegroundColor Cyan
Write-Host "Total runs: $TotalRuns" -ForegroundColor Cyan
Write-Host "Output will be saved to: $OutputDirectory" -ForegroundColor Cyan
Write-Host ""

$ProcessedCount = 0
$FailedCount = 0

# Loop through each alpha/beta combination
foreach ($Alpha in $AlphaValues) {
    foreach ($Beta in $BetaValues) {
        Write-Host "========================================" -ForegroundColor Cyan
        Write-Host "Configuration: alpha=$Alpha, beta=$Beta" -ForegroundColor Cyan
        Write-Host "========================================" -ForegroundColor Cyan
        
        foreach ($File in $NPZFiles) {
            $FileName = $File.Name
            $FilePath = $File.FullName
            
            $ProcessedCount++
            Write-Host "  [$ProcessedCount/$TotalRuns] $FileName (alpha=$Alpha, beta=$Beta)" -ForegroundColor Yellow
            
            # Build the command
            $Cmd = "python -m scripts.param_sweep `"$FilePath`" --alpha $Alpha --beta $Beta --output-dir `"$OutputDirectory`" $TempStr $MinPStr $EpsilonStr $AdditionalOptions"
            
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
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Batch processing complete!" -ForegroundColor Cyan
Write-Host "  Total runs: $TotalRuns" -ForegroundColor Cyan
Write-Host "  Successful: $($TotalRuns - $FailedCount)" -ForegroundColor Green
if ($FailedCount -gt 0) {
    Write-Host "  Failed: $FailedCount" -ForegroundColor Red
}
Write-Host "  Plots saved to: $OutputDirectory" -ForegroundColor Cyan
