param(
    [int]$WatchPid = 27196
)

$ErrorActionPreference = 'Stop'
$study = $PSScriptRoot
$repo = Split-Path $study -Parent
$out = Join-Path $study 'outputs\scale_ladder'
$python = 'C:\Users\34748\anaconda3\python.exe'
$lockPath = Join-Path $study 'outputs\overnight_controller.lock'
$statusPath = Join-Path $out 'controller_status.txt'
$logPath = Join-Path $out 'controller.log'
$monitorPath = Join-Path $out 'controller_monitor.csv'

New-Item -ItemType Directory -Force -Path (Split-Path $lockPath -Parent) | Out-Null
New-Item -ItemType Directory -Force -Path $out | Out-Null

# Acquire exclusive OS file lock so only one controller can ever execute.
try {
    $lockStream = [System.IO.File]::Open(
        $lockPath,
        [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None
    )
    $lockBytes = [System.Text.Encoding]::UTF8.GetBytes("PID=$PID STARTED=$(Get-Date -Format 'o') WATCH_PID=$WatchPid`r`n")
    $lockStream.SetLength(0)
    $lockStream.Write($lockBytes, 0, $lockBytes.Length)
    $lockStream.Flush()
} catch {
    "LOCK_HELD: another overnight controller holds $lockPath ($($_.Exception.Message))" | Add-Content -LiteralPath $logPath
    exit 2
}

function Write-Log([string]$msg) {
    $line = "{0:u} {1}" -f (Get-Date), $msg
    $line | Add-Content -LiteralPath $logPath
    $line | Set-Content -LiteralPath $statusPath
}

function Sample-SystemStats([string]$phase) {
    try {
        $pyCode = @"
import psutil, subprocess, datetime
from pathlib import Path
out = Path(r'$out')
m = psutil.virtual_memory()
s = psutil.swap_memory()
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip()
g_used, g_tot, g_util = [x.strip() for x in gpu.split(',')]
c4 = len(list((out / 'scale_4000' / 'checkpoints').glob('*.pt'))) if (out / 'scale_4000' / 'checkpoints').exists() else 0
ca = len(list((out / 'scale_all_valid' / 'checkpoints').glob('*.pt'))) if (out / 'scale_all_valid' / 'checkpoints').exists() else 0
ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
print(f'{ts},$phase,{m.used/1e9:.2f},{m.available/1e9:.2f},{s.used/1e9:.2f},{g_used},{g_util},{c4},{ca}')
"@
        $row = & $python -c $pyCode 2>$null
        if ($row) {
            $row | Add-Content -LiteralPath $monitorPath
        }
    } catch {}
}

try {
    if (-not (Test-Path -LiteralPath $monitorPath)) {
        "timestamp_utc,phase,ram_used_gb,ram_avail_gb,swap_used_gb,gpu_vram_mb,gpu_util_pct,ckpts_4000,ckpts_all_valid" | Set-Content -LiteralPath $monitorPath
    }

    Write-Log "Controller PID=$PID acquired exclusive lock; monitoring existing PID=$WatchPid"
    Sample-SystemStats "watch_existing"

    # Wait cleanly without interrupting existing healthy scale-ladder run (and its parent watcher if any)
    while ($WatchPid -gt 0 -and (Get-Process -Id $WatchPid -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 60
        Sample-SystemStats "watch_existing"
    }

    # Wait briefly if a parent watcher (continue_overnight.ps1) is mid-transition to all_valid
    Start-Sleep -Seconds 5
    while ($true) {
        $activePy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like "*run_scale_ladder.py*" }
        if (-not $activePy) { break }
        $pids = ($activePy | ForEach-Object { $_.ProcessId }) -join ','
        Write-Log "Waiting for active run_scale_ladder.py PID(s)=$pids to finish cleanly"
        Sample-SystemStats "watch_active_python"
        Start-Sleep -Seconds 60
    }

    # Verify AC power before launching any pending scales
    Add-Type 'using System; using System.Runtime.InteropServices; public class ControllerPower { [StructLayout(LayoutKind.Sequential)] public struct Status { public byte ACLineStatus; public byte BatteryFlag; public byte BatteryLifePercent; public byte SystemStatusFlag; public int BatteryLifeTime; public int BatteryFullLifeTime; } [DllImport("kernel32.dll")] public static extern bool GetSystemPowerStatus(out Status s); }'
    while ($true) {
        $pwr = New-Object ControllerPower+Status
        if ([ControllerPower]::GetSystemPowerStatus([ref]$pwr) -and $pwr.ACLineStatus -eq 1) { break }
        Write-Log 'Waiting for AC power before continuing pending scales'
        Start-Sleep -Seconds 30
    }

    # Run any incomplete scales without overwriting completed ones
    $allScales = @('300', '1000', '2000', '4000', 'all_valid')
    $pending = @($allScales | Where-Object { -not (Test-Path -LiteralPath (Join-Path $out "scale_$_\done.json")) })
    if ($pending.Count -gt 0) {
        Write-Log "Launching pending scales: $($pending -join ', ')"
        $pyArgs = @('-u', (Join-Path $study 'run_scale_ladder.py'), '--scales') + $pending
        $proc = Start-Process -FilePath $python -ArgumentList $pyArgs -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $out 'controller_scale.stdout.log') -RedirectStandardError (Join-Path $out 'controller_scale.stderr.log')
        while (-not $proc.HasExited) {
            Sample-SystemStats ("run_" + ($pending -join '_'))
            Start-Sleep -Seconds 60
        }
        $proc.Refresh()
        if ($proc.ExitCode -ne 0) {
            throw "run_scale_ladder.py failed with exit code $($proc.ExitCode)"
        }
    } else {
        Write-Log "All 5 scale_ladder scales already have done.json"
    }

    # Rebuild unified 5-scale SUMMARY.md / summary.csv (uses cached done.json instantaneously)
    Write-Log "Aggregating unified 5-scale summary"
    $aggProc = Start-Process -FilePath $python -ArgumentList @('-u', (Join-Path $study 'run_scale_ladder.py'), '--scales', '300', '1000', '2000', '4000', 'all_valid') -WorkingDirectory $repo -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput (Join-Path $out 'controller_agg.stdout.log') -RedirectStandardError (Join-Path $out 'controller_agg.stderr.log')
    if ($aggProc.ExitCode -ne 0) {
        throw "Summary aggregation exited with code $($aggProc.ExitCode)"
    }

    # Execute additional physics-only and reference-paper fusion baselines across all 5 scales
    Write-Log "Running extra baselines across all 5 scales"
    $ebProc = Start-Process -FilePath $python -ArgumentList @('-u', (Join-Path $study 'run_extra_baselines.py'), '--scales', '300', '1000', '2000', '4000', 'all_valid') -WorkingDirectory $repo -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput (Join-Path $out 'controller_extra.stdout.log') -RedirectStandardError (Join-Path $out 'controller_extra.stderr.log')
    if ($ebProc.ExitCode -ne 0) {
        throw "run_extra_baselines.py failed with exit code $($ebProc.ExitCode)"
    }

    # Final unit test regression check
    Write-Log "Running pytest 024..027 regression check"
    $ptProc = Start-Process -FilePath $python -ArgumentList @('-m', 'pytest', '024/tests', '025/tests', '026/tests', '027/tests', '-q') -WorkingDirectory $repo -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput (Join-Path $out 'controller_pytest.stdout.log') -RedirectStandardError (Join-Path $out 'controller_pytest.stderr.log')
    if ($ptProc.ExitCode -ne 0) {
        throw "pytest failed with exit code $($ptProc.ExitCode)"
    }

    Sample-SystemStats "completed"
    Write-Log "COMPLETED_ALL_TASKS_SUCCESSFULLY"
} catch {
    Write-Log "FAILED: $($_.Exception.Message)"
    exit 1
} finally {
    if ($lockStream) {
        $lockStream.Close()
        $lockStream.Dispose()
    }
    Remove-Item -LiteralPath $lockPath -ErrorAction SilentlyContinue
}
