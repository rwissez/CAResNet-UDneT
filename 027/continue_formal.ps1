param(
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][int]$BProcessId
)

$ErrorActionPreference = 'Stop'
$python = 'C:\Users\34748\anaconda3\python.exe'
$runner = Join-Path $PSScriptRoot 'run_027.py'
$status = Join-Path $Output 'formal_status.txt'

try {
    'Waiting for B' | Set-Content -LiteralPath $status
    while (Get-Process -Id $BProcessId -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 5
    }
    $b = Get-Content -LiteralPath (Join-Path $Output 'B_selection.json') -Raw | ConvertFrom-Json
    $bDir = Join-Path $Output $b.tag
    foreach ($file in @('full.pt', 'calib.csv', 'test.csv', 'test_ood.csv')) {
        if (-not (Test-Path -LiteralPath (Join-Path $bDir $file))) {
            throw "B artifact missing: $bDir\$file"
        }
    }

    'Running C' | Set-Content -LiteralPath $status
    & $python $runner --stage C --device cuda --epochs-bc 20 --output $Output
    if ($LASTEXITCODE -ne 0) { throw "C failed with exit code $LASTEXITCODE" }
    $c = Get-Content -LiteralPath (Join-Path $Output 'C_selection.json') -Raw | ConvertFrom-Json
    $cDir = Join-Path $Output $c.tag
    foreach ($file in @('full.pt', 'calib.csv', 'test.csv', 'test_ood.csv')) {
        if (-not (Test-Path -LiteralPath (Join-Path $cDir $file))) {
            throw "C artifact missing: $cDir\$file"
        }
    }

    $aSelection = Get-Content -LiteralPath (Join-Path $Output 'A/selection.json') -Raw | ConvertFrom-Json
    $aRow = Import-Csv -LiteralPath (Join-Path $Output 'A/pooling_comparison.csv') |
        Where-Object { $_.head -eq $aSelection.winner -or $_.name -eq $aSelection.winner } |
        Select-Object -First 1
    if (-not $aRow) { throw 'A selection row missing' }
    $candidates = @(
        [pscustomobject]@{ tag='A'; nll=[double]$aRow.group2_nll; macro_f1=[double]$aRow.group2_macro_f1 },
        [pscustomobject]@{ tag=$b.tag; nll=[double]$b.nll; macro_f1=[double]$b.macro_f1 },
        [pscustomobject]@{ tag=$c.tag; nll=[double]$c.nll; macro_f1=[double]$c.macro_f1 }
    )
    $best = $candidates | Sort-Object nll, @{Expression='macro_f1'; Descending=$true} | Select-Object -First 1
    $candidates | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Output 'ABC_wave_choice.json')
    $wave = Join-Path $Output $best.tag

    "Running D/E with $($best.tag)" | Set-Content -LiteralPath $status
    & $python $runner --stage E --device cuda --output $Output --wave $wave
    if ($LASTEXITCODE -ne 0) { throw "D/E failed with exit code $LASTEXITCODE" }
    if (-not (Test-Path -LiteralPath (Join-Path $Output 'metrics.json'))) { throw 'E metrics missing' }
    'Completed A-E' | Set-Content -LiteralPath $status
} catch {
    "FAILED: $($_.Exception.Message)" | Set-Content -LiteralPath $status
    throw
}
