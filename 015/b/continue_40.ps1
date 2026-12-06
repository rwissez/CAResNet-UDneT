param([Parameter(Mandatory=$true)][int]$PipelinePid)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$runDir = Join-Path $PSScriptRoot 'outputs_40'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$log = Join-Path $runDir 'continuation.log'
Set-Location -LiteralPath $repo
try {
    Wait-Process -Id $PipelinePid -ErrorAction SilentlyContinue
    $marker = Join-Path $runDir 'pipeline\completed.json'
    if (-not (Test-Path -LiteralPath $marker)) {
        '007 pipeline ended without completed.json; B was not launched.' | Set-Content -LiteralPath $log
        exit 1
    }
    & 'C:\Users\34748\anaconda3\python.exe' '015/b/train.py' `
        --source '015/b/outputs_40/pipeline' `
        --audit '015/a/outputs_40/audit' `
        --output '015/b/outputs_40/gate' *>> $log
    $LASTEXITCODE | Set-Content -LiteralPath (Join-Path $runDir 'gate_exit_code.txt')
} catch {
    $_ | Out-String | Set-Content -LiteralPath $log
    exit 1
}
