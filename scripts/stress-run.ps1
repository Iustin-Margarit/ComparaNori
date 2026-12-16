param(
  [Parameter(Mandatory = $true)][string]$File,
  [int]$RamBudgetMb = 0,
  [Parameter(Mandatory = $true)][string]$Out
)
# Phase 9.2 stress runner (see PLAN.md, 9.2): launches the smoke stress run and polls memory from outside every 500 ms.
# Usage: powershell -File scripts/stress-run.ps1 -File <abs .las> -Out <prefix> [-RamBudgetMb 2048]
# Make a test file with: cnori_bench --las-gen <millions> <path>. "available_mb" is WMI FreePhysicalMemory.
# Only Electron processes started after the launch are counted (never the user's own app).
$repo = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $env:APPDATA 'comparanori\cnori-cache'
$t0 = Get-Date
$argList = @('scripts/run-electron.mjs', '--smoke-test', "--stress-file=$File", '--force_high_performance_gpu')
if ($RamBudgetMb -gt 0) { $argList += "--ram-budget-mb=$RamBudgetMb" }
$p = Start-Process -FilePath 'node' -ArgumentList $argList -WorkingDirectory $repo -RedirectStandardOutput "$Out.stdout" -RedirectStandardError "$Out.stderr" -PassThru -WindowStyle Hidden
$null = $p.Handle  # keeps ExitCode readable after exit

$peak = @{}      # role -> max commit (bytes) seen
$minFree = [double]::MaxValue
$maxVram = 0
$maxCache = 0
$samples = 0
$series = New-Object System.Collections.Generic.List[string]
$series.Add('t_s,engine_commit_mb,engine_ws_mb,available_mb,cache_mb')
while (-not $p.HasExited) {
  $engCommit = 0; $engWs = 0; $sz = 0
  $procs = Get-CimInstance Win32_Process -Filter "Name='electron.exe'" | Where-Object { $_.CreationDate -ge $t0 }
  foreach ($w in $procs) {
    $cl = [string]$w.CommandLine
    $role = if ($cl -match '--type=renderer') { 'renderer' } elseif ($cl -match '--type=gpu-process') { 'gpu' } elseif ($cl -match '--type=utility' -and $cl -match 'node.mojom') { 'engine' } elseif ($cl -match '--type=') { 'other' } else { 'main' }
    $gp = Get-Process -Id $w.ProcessId -ErrorAction SilentlyContinue
    if ($gp) {
      if ($role -eq 'engine') { $engCommit = $gp.PagedMemorySize64; $engWs = $gp.WorkingSet64 }
      $c = [math]::Max($gp.PagedMemorySize64, $gp.PeakPagedMemorySize64)
      if (-not $peak.ContainsKey($role) -or $c -gt $peak[$role]) { $peak[$role] = $c }
    }
  }
  $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB
  if ($free -lt $minFree) { $minFree = $free }
  $v = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
  if ($v -and [int]$v -gt $maxVram) { $maxVram = [int]$v }
  if (Test-Path $cache) {
    $sz = (Get-ChildItem $cache -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    if ($sz -gt $maxCache) { $maxCache = $sz }
  }
  $series.Add([string]::Format([cultureinfo]::InvariantCulture, '{0:F1},{1},{2},{3},{4}', ((Get-Date) - $t0).TotalSeconds, [math]::Round($engCommit / 1MB), [math]::Round($engWs / 1MB), [math]::Round($free / 1MB), [math]::Round($sz / 1MB)))
  $samples++
  Start-Sleep -Milliseconds 500
}
$elapsed = ((Get-Date) - $t0).TotalSeconds
$res = [ordered]@{
  file = $File; ramBudgetMb = $RamBudgetMb; exitCode = $p.ExitCode; elapsedS = [math]::Round($elapsed, 1); samples = $samples
  peakCommitMB = @{}; minFreeRamMB = [math]::Round($minFree / 1MB); maxVramUsedMB = $maxVram; maxCacheMB = [math]::Round($maxCache / 1MB)
  cacheAfterMB = if (Test-Path $cache) { [math]::Round(((Get-ChildItem $cache -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum) / 1MB) } else { 0 }
}
foreach ($k in $peak.Keys) { $res.peakCommitMB[$k] = [math]::Round($peak[$k] / 1MB) }
$series | Set-Content -Encoding utf8 "$Out.series.csv"
$res | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 "$Out.mem.json"
Get-Content "$Out.mem.json"
