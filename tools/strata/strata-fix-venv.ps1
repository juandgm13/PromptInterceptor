<#
  strata-fix-venv.ps1 - Points a copied Strata Python environment (terminal\.venv) at this PC's Python.

  A venv's python.exe starts the base Python named in terminal\.venv\pyvenv.cfg ("home = ..."). When the Strata
  folder was prepared on another PC (offline install), that path usually contains the other PC's Windows user name
  and does not exist here, so START-HERE.bat finds no Python. Recreating the venv is not an option offline: setup
  also installed NVIDIA's CUDA libraries into it.

  This script finds a local Python of the same major.minor version, backs up pyvenv.cfg to pyvenv.cfg.bak, rewrites
  its home / executable / command lines and checks that the environment starts. Nothing else is changed; running
  it twice is harmless.

  Usage (normally through strata-fix-venv.bat):
    strata-fix-venv.bat -StrataDir C:\Strata
    strata-fix-venv.bat -StrataDir C:\Strata -Python "C:\Program Files\Python312\python.exe"
#>
[CmdletBinding()]
param(
    [string]$StrataDir = "",
    [string]$Python = ""
)

$ErrorActionPreference = "Continue"

function Find-StrataDir {
    $cands = @()
    if ($StrataDir) { $cands += $StrataDir }
    $cands += @((Get-Location).Path, (Join-Path (Get-Location).Path "Strata"), "C:\Strata",
                (Join-Path $env:USERPROFILE "Strata"),
                (Join-Path $env:USERPROFILE "Documents\Repositories\Strata"))
    foreach ($c in $cands) {
        if ($c -and (Test-Path (Join-Path $c "START-HERE.bat"))) { return (Resolve-Path $c).Path }
    }
    return $null
}

function Get-PyVersion([string]$exe) {
    # "3.12.10" for a python.exe, or $null when it does not run.
    try {
        $out = & $exe -c "import sys;print('%d.%d.%d' % sys.version_info[:3])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return "$out".Trim() }
    } catch {}
    return $null
}

# --- The venv ---

$repo = Find-StrataDir
if (-not $repo) {
    Write-Host "START-HERE.bat not found. Pass the Strata folder: -StrataDir C:\path\to\Strata" -ForegroundColor Red
    exit 1
}
$venv = Join-Path $repo "terminal\.venv"
if (-not (Test-Path (Join-Path $venv "pyvenv.cfg"))) { $venv = Join-Path $repo ".venv" }   # checkouts older than 0.2.16
$cfgPath = Join-Path $venv "pyvenv.cfg"
if (-not (Test-Path $cfgPath)) {
    Write-Host "No Python environment found ($repo\terminal\.venv\pyvenv.cfg). Nothing to fix." -ForegroundColor Red
    exit 1
}
Write-Host "Python environment: $venv"

$lines = @(Get-Content -Path $cfgPath)
$cfg = @{}
foreach ($l in $lines) {
    if ($l -match '^\s*([^=]+?)\s*=\s*(.*)$') { $cfg[$Matches[1].ToLower()] = $Matches[2] }
}
$version = $cfg["version"]
if (-not $version) { $version = $cfg["version_info"] }
if (-not $version) {
    Write-Host "pyvenv.cfg has no version line; pass the Python to use with -Python." -ForegroundColor Yellow
}
$want = $null
if ($version -match '^(\d+)\.(\d+)') { $want = "$($Matches[1]).$($Matches[2])" }
Write-Host "It was made with Python $version, from: $($cfg['home'])"

$oldExe = if ($cfg["home"]) { Join-Path $cfg["home"] "python.exe" } else { "" }
if ($oldExe -and (Test-Path $oldExe) -and -not $Python) {
    $have = Get-PyVersion $oldExe
    if ($have -and $want -and $have.StartsWith("$want.")) {
        Write-Host "That Python exists on this PC (Python $have). Nothing to fix." -ForegroundColor Green
        exit 0
    }
}

# --- A local Python of the same major.minor ---

$cands = @()
if ($Python) { $cands += $Python }
if ($want -and (Get-Command py -ErrorAction SilentlyContinue)) {
    try {
        $base = & py "-$want" -c "import sys;print(sys.base_prefix)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $base) { $cands += (Join-Path "$base".Trim() "python.exe") }
    } catch {}
}
if ($want) {
    $tag = $want -replace '\.', ''          # 3.12 -> 312
    $cands += @((Join-Path $env:LOCALAPPDATA "Programs\Python\Python$tag\python.exe"),
                (Join-Path $env:ProgramFiles "Python$tag\python.exe"),
                "C:\Python$tag\python.exe")
}
$cmd = Get-Command python -ErrorAction SilentlyContinue
if ($cmd -and $cmd.Source -notmatch 'WindowsApps') { $cands += $cmd.Source }   # not the Microsoft Store stub

$newExe = $null; $newVersion = $null
foreach ($c in $cands) {
    if (-not $c -or -not (Test-Path $c)) { continue }
    $v = Get-PyVersion $c
    if (-not $v) { continue }
    if ($want -and -not $v.StartsWith("$want.")) {
        Write-Host "  skipped $c (Python $v, the environment needs $want)" -ForegroundColor DarkGray
        continue
    }
    $newExe = (Resolve-Path $c).Path; $newVersion = $v; break
}
if (-not $newExe) {
    $need = if ($want) { $want } else { "the same version as the other PC" }
    Write-Host "No Python $need found on this PC. Install 64-bit Python $need (python.org installer, copied from the other PC)" -ForegroundColor Red
    Write-Host "and run this again, or pass its python.exe with -Python." -ForegroundColor Red
    exit 1
}
$newHome = Split-Path $newExe -Parent
Write-Host "Using Python $newVersion from: $newHome" -ForegroundColor Green

# --- Rewrite pyvenv.cfg (home, executable, command), keep everything else ---

Copy-Item -Path $cfgPath -Destination "$cfgPath.bak" -Force
$out = foreach ($l in $lines) {
    if ($l -match '^\s*home\s*=') { "home = $newHome" }
    elseif ($l -match '^\s*executable\s*=') { "executable = $newExe" }
    elseif ($l -match '^\s*command\s*=') { "command = $newExe -m venv $venv" }
    else { $l }
}
# A file without one of the lines keeps it missing, except home (the launcher needs it).
if (-not ($lines | Where-Object { $_ -match '^\s*home\s*=' })) { $out = @("home = $newHome") + @($out) }
# ASCII-safe: pyvenv.cfg is read as UTF-8 by Python; write without a BOM.
[System.IO.File]::WriteAllLines($cfgPath, [string[]]$out, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "pyvenv.cfg updated (backup: pyvenv.cfg.bak)."

# --- Check ---

$venvPy = Join-Path $venv "Scripts\python.exe"
try {
    $check = & $venvPy -c "import sys, numpy; print(sys.version.split()[0], 'numpy', numpy.__version__)" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "OK: the environment starts ($check)." -ForegroundColor Green
        Write-Host "Now run START-HERE.bat --setup ... as in the offline steps." -ForegroundColor Green
        exit 0
    }
    Write-Host "The environment still does not start:" -ForegroundColor Red
    Write-Host "$check"
} catch {
    Write-Host "The environment still does not start: $_" -ForegroundColor Red
}
Write-Host "To undo: copy pyvenv.cfg.bak over pyvenv.cfg." -ForegroundColor Yellow
exit 1
