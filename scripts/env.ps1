# Source this file in PowerShell before running the project:
#   . .\scripts\env.ps1
# It selects the CUDA torch build first and falls back to the bundled CPU build.
$root = Split-Path -Parent $PSScriptRoot
$cuda = Join-Path $root ".pylibs_cuda"
$base = Join-Path $root ".pylibs"
if (Test-Path (Join-Path $cuda "torch")) {
    $env:PYTHONPATH = "$cuda;$base"
} else {
    $env:PYTHONPATH = "$base"
}
$env:MPLCONFIGDIR = Join-Path $root "outputs\.mplconfig"
Write-Host "PYTHONPATH=$env:PYTHONPATH"
