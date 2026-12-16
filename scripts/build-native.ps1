param(
  [ValidateSet("Release", "Debug", "RelWithDebInfo")]
  [string]$Config = "Release",
  [switch]$RunTests,
  [switch]$RunBenchmarks,
  [switch]$Clean
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$nativeDir = Join-Path $repoRoot "native"
$buildDir = Join-Path $nativeDir "build"

# Ensure CMake and Ninja are discoverable even if current shell hasn't refreshed PATH after winget
$extraPaths = @(
  "C:\Program Files\CMake\bin",
  (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links")
)
$ninjaPkg = Get-ChildItem (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages") -Directory -Filter "Ninja-build.Ninja*" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ninjaPkg) {
  $extraPaths += $ninjaPkg.FullName
}
foreach ($p in $extraPaths) {
  if (Test-Path $p) {
    if ($env:Path -notlike "*$p*") {
      $env:Path = "$p;$env:Path"
    }
  }
}

# Locate Visual Studio Build Tools via vswhere
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
  throw "vswhere.exe not found. Please install Visual Studio Build Tools with C++ workload."
}
$vsPath = & $vswhere -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vsPath) {
  $vsPath = & $vswhere -all -products * -property installationPath | Select-Object -First 1
}
$vsDevCmd = Join-Path $vsPath "Common7\Tools\VsDevCmd.bat"
if (-not (Test-Path $vsDevCmd)) {
  throw "VsDevCmd.bat not found at $vsDevCmd"
}

if ($Clean -and (Test-Path $buildDir)) {
  Write-Host "[native] Cleaning $buildDir..." -ForegroundColor Yellow
  Remove-Item -Recurse -Force $buildDir
}

$configBuildDir = Join-Path $buildDir $Config

# Import MSVC x64 developer environment into current PowerShell session
$envDump = cmd.exe /s /c "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 -no_logo && set"
foreach ($line in $envDump) {
  if ($line -match "^([^=]+)=(.*)$") {
    $name = $matches[1]
    $val = $matches[2]
    if ($name -ieq "PATH") {
      # Preserve our extra paths (cmake/ninja) at front
      $env:Path = "$($extraPaths -join ';');$val"
    } else {
      [System.Environment]::SetEnvironmentVariable($name, $val, "Process")
    }
  }
}

$cmakeExe = (Get-Command cmake -ErrorAction Stop).Source
$ninjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
$cacheFile = Join-Path $configBuildDir "CMakeCache.txt"
$generatorArgs = @()
if (-not (Test-Path $cacheFile)) {
  if ($ninjaCmd) {
    Write-Host "[native] Using CMake ($cmakeExe) + Ninja ($($ninjaCmd.Source)) [$Config]" -ForegroundColor Cyan
    $generatorArgs = @("-G", "Ninja")
  } else {
    Write-Host "[native] Using CMake ($cmakeExe) + NMake [$Config]" -ForegroundColor Cyan
    $generatorArgs = @("-G", "NMake Makefiles")
  }
} else {
  Write-Host "[native] Reusing existing CMake build in $configBuildDir [$Config]" -ForegroundColor Cyan
}

& $cmakeExe -S $nativeDir -B $configBuildDir @generatorArgs `
  "-DCMAKE_BUILD_TYPE=$Config" `
  "-DCNORI_REPO_ROOT=$repoRoot"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cmakeExe --build $configBuildDir --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[native] Build succeeded: $configBuildDir\cnori_native.node" -ForegroundColor Green

# H-25 (AGENTS §2a.7): no AVX-encoded function an ISA TU emits may be shareable with baseline code.
& node (Join-Path $repoRoot "scripts\check-isa-objects.mjs") $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($RunTests) {
  Write-Host "[native] Running Catch2 C++ unit & SIMD parity tests..." -ForegroundColor Cyan
  & ctest --test-dir $configBuildDir --output-on-failure
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($RunBenchmarks) {
  $benchExe = Join-Path $configBuildDir "cnori_bench.exe"
  if (Test-Path $benchExe) {
    Write-Host "[native] Running C++ micro-benchmarks..." -ForegroundColor Cyan
    & $benchExe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  } else {
    Write-Warning "Benchmark executable not found at $benchExe"
  }
}
