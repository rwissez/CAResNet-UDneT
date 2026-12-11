param([int]$ActivePid = 40060)

$ErrorActionPreference = 'Stop'
$study = $PSScriptRoot
$repo = Split-Path $study -Parent
$out = Join-Path $study 'outputs\scale_ladder'
$python = 'C:\Users\34748\anaconda3\python.exe'
$status = Join-Path $out 'overnight_status.txt'

function Set-Status([string]$message) {
    ('{0:u} {1}' -f (Get-Date), $message) | Set-Content -LiteralPath $status
}

try {
    Set-Status "Waiting for existing scale 2000 PID $ActivePid"
    while (Get-Process -Id $ActivePid -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 15
    }

    # A battery cannot reliably power the remaining GPU experiments overnight.
    Add-Type 'using System; using System.Runtime.InteropServices; public class ScalePower { [StructLayout(LayoutKind.Sequential)] public struct Status { public byte ACLineStatus; public byte BatteryFlag; public byte BatteryLifePercent; public byte SystemStatusFlag; public int BatteryLifeTime; public int BatteryFullLifeTime; } [DllImport("kernel32.dll")] public static extern bool GetSystemPowerStatus(out Status s); }'
    while ($true) {
        $power = New-Object ScalePower+Status
        if ([ScalePower]::GetSystemPowerStatus([ref]$power) -and $power.ACLineStatus -eq 1) { break }
        Set-Status 'Waiting for AC power before starting remaining scales'
        Start-Sleep -Seconds 30
    }

    $scales = @('2000', '4000', 'all_valid')
    $pending = @($scales | Where-Object { -not (Test-Path -LiteralPath (Join-Path $out "scale_$_\done.json")) })
    if ($pending.Count -eq 0) {
        Set-Status 'All requested scales already complete'
        exit 0
    }

    Set-Status "Running scales $($pending -join ', ')"
    $args = @('-u', (Join-Path $study 'run_scale_ladder.py'), '--scales') + $pending
    $proc = Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $repo -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput (Join-Path $out 'overnight.stdout.log') -RedirectStandardError (Join-Path $out 'overnight.stderr.log')
    if ($proc.ExitCode -ne 0) { throw "Scale runner exited with code $($proc.ExitCode)" }
    foreach ($scale in $scales) {
        if (-not (Test-Path -LiteralPath (Join-Path $out "scale_$scale\done.json"))) {
            throw "Missing completion marker for scale $scale"
        }
    }
    Set-Status 'Completed scales 2000, 4000, all_valid'
} catch {
    Set-Status "FAILED: $($_.Exception.Message)"
    throw
}
