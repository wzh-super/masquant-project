$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_VERBOSITY='error'
$python=(Resolve-Path '.venv/Scripts/python.exe').Path
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class CourseExperimentPower {
  [DllImport("kernel32.dll")] private static extern uint SetThreadExecutionState(uint state);
  public static void Hold() { SetThreadExecutionState(0x80000001u); }
  public static void Release() { SetThreadExecutionState(0x80000000u); }
}
'@
$ErrorActionPreference='Stop'
$completed=[System.Collections.Generic.HashSet[string]]::new()
[CourseExperimentPower]::Hold()
try {
    while ($true) {
        $jobs=Get-Content -Raw -Encoding UTF8 .cache/experiment-steps.json | ConvertFrom-Json
        $next=$jobs | Where-Object { -not $completed.Contains($_.id) } | Select-Object -First 1
        if (-not $next) { break }
        $arguments=[string[]]$next.argv
        Write-Output ('Experiment step ' + $next.id)
        [System.IO.File]::WriteAllText((Join-Path $PWD '.cache/current-step.txt'), $next.id)
        if ($next.kind -eq 'suite') {
            & $python -u scripts/run_suite.py @arguments
        } else {
            & $python -u @arguments
        }
        if ($LASTEXITCODE -ne 0) { throw ('Step failed ' + $next.id + ', exit ' + $LASTEXITCODE) }
        if ($next.kind -eq 'suite') {
            & $python scripts/report.py
            if ($LASTEXITCODE -ne 0) { throw 'Scoring report failed' }
        }
        $null=$completed.Add($next.id)
    }
    [System.IO.File]::WriteAllText((Join-Path $PWD '.cache/current-step.txt'),'completed')
} finally {
    [CourseExperimentPower]::Release()
}
