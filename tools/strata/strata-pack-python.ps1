<#
  strata-pack-python.ps1 - Bundles the Python that Strata uses into the Strata folder (terminal\python), so the
  folder can be copied to a PC without internet that has no Python installed (or another version, or another
  Windows user name).

  Run it on the PC WITH internet, after the first setup (START-HERE.bat ... --no-start). It builds terminal\python
  from the base Python that terminal\.venv was made with plus every package of the venv (NVIDIA's CUDA libraries
  included), and copies setup's "already installed" stamp. Strata's START-HERE.bat uses terminal\python\python.exe
  before .venv when it exists (its ":bundled" branch), so the offline PC needs no Python at all.

  Nothing in .venv or in the installed Python is changed. Delete terminal\python to go back to .venv.

  Usage (normally through strata-pack-python.bat):
    strata-pack-python.bat -StrataDir C:\Strata
    strata-pack-python.bat -StrataDir C:\Strata -Force      -> rebuild an existing terminal\python
#>
[CmdletBinding()]
param(
    [string]$StrataDir = "",
    [switch]$Force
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

function Invoke-Robocopy([string]$from, [string]$to, [string[]]$extra) {
    # robocopy: exit codes 0-7 are success (files copied, extra files, ...), 8 or more is a failure.
    $args2 = @($from, $to, "/E", "/R:1", "/W:1", "/NFL", "/NDL", "/NJH", "/NJS", "/NP") + $extra
    & robocopy @args2 | Out-Null
    return $LASTEXITCODE
}

function Get-FolderSizeGB([string]$path) {
    try {
        $bytes = (Get-ChildItem -Path $path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        return [math]::Round([double]$bytes / 1GB, 2)
    } catch { return 0 }
}

# --- Strata folder and its venv ---

$repo = Find-StrataDir
if (-not $repo) {
    Write-Host "START-HERE.bat not found. Pass the Strata folder: -StrataDir C:\path\to\Strata" -ForegroundColor Red
    exit 1
}
$terminal = Join-Path $repo "terminal"
if (-not (Test-Path (Join-Path $terminal "setup.py"))) { $terminal = $repo }   # checkouts older than 0.2.16
$venv = Join-Path $terminal ".venv"
$cfgPath = Join-Path $venv "pyvenv.cfg"
if (-not (Test-Path $cfgPath)) {
    Write-Host "No Python environment in $venv. Run START-HERE.bat once first (with --no-start), then this script." -ForegroundColor Red
    exit 1
}
$cfg = @{}
foreach ($l in Get-Content -Path $cfgPath) {
    if ($l -match '^\s*([^=]+?)\s*=\s*(.*)$') { $cfg[$Matches[1].ToLower()] = $Matches[2].Trim() }
}
$baseHome = $cfg["home"]
$version = if ($cfg["version"]) { $cfg["version"] } else { $cfg["version_info"] }
if (-not $baseHome -or -not (Test-Path (Join-Path $baseHome "python.exe"))) {
    Write-Host "The Python that .venv was made with is not on this PC ($baseHome)." -ForegroundColor Red
    Write-Host "Run this script on the PC where START-HERE.bat set Strata up (the one with internet)." -ForegroundColor Red
    exit 1
}
$venvSite = Join-Path $venv "Lib\site-packages"
if (-not (Test-Path $venvSite)) {
    Write-Host "No packages found in $venvSite." -ForegroundColor Red
    exit 1
}
Write-Host "Strata folder:   $repo"
Write-Host "Python $version from: $baseHome"
Write-Host "Packages from:   $venvSite"

# --- Target ---

$target = Join-Path $terminal "python"
if (Test-Path $target) {
    if (-not $Force) {
        Write-Host "$target already exists. Add -Force to rebuild it." -ForegroundColor Yellow
        exit 1
    }
    Write-Host "Removing the old $target ..." -ForegroundColor Cyan
    Remove-Item -Path $target -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path $target) {
        Write-Host "Could not remove $target (is Strata running?). Stop it and try again." -ForegroundColor Red
        exit 1
    }
}

# --- 1. The base Python (python.exe, python3XX.dll, vcruntime, Lib, DLLs) ---

Write-Host "Copying Python ..." -ForegroundColor Cyan
$skip = @("/XD", "__pycache__", (Join-Path $baseHome "Doc"), (Join-Path $baseHome "tcl"),
          (Join-Path $baseHome "Lib\test"), (Join-Path $baseHome "Lib\idlelib"), (Join-Path $baseHome "Lib\site-packages"))
$rc = Invoke-Robocopy $baseHome $target $skip
if ($rc -ge 8) {
    Write-Host "Copying Python failed (robocopy exit code $rc)." -ForegroundColor Red
    exit 1
}

# --- 2. Strata's packages (the venv's site-packages, NVIDIA's CUDA libraries included) ---

Write-Host "Copying Strata's packages (this can take a minute: about 1 GB with the CUDA libraries) ..." -ForegroundColor Cyan
$targetSite = Join-Path $target "Lib\site-packages"
$rc = Invoke-Robocopy $venvSite $targetSite @("/XD", "__pycache__")
if ($rc -ge 8) {
    Write-Host "Copying the packages failed (robocopy exit code $rc)." -ForegroundColor Red
    exit 1
}

# --- 3. Setup's "already installed" stamp, so it never tries pip offline ---

foreach ($name in @(".strata-pip.json", ".strata-pip.json.os")) {
    $src = Join-Path $venv $name
    if (Test-Path $src) { Copy-Item -Path $src -Destination (Join-Path $target $name) -Force }
}

# --- 4. Check it the way START-HERE.bat's bundled branch runs it ---

$py = Join-Path $target "python.exe"
$saved = @{ NOUSER = $env:PYTHONNOUSERSITE; HOME = $env:PYTHONHOME; PATH = $env:PYTHONPATH }
$env:PYTHONNOUSERSITE = "1"; $env:PYTHONHOME = ""; $env:PYTHONPATH = ""
$check = & $py -c "import sys, numpy, jinja2, yaml, requests; print(sys.version.split()[0], 'at', sys.prefix)" 2>&1
$code = $LASTEXITCODE
$env:PYTHONNOUSERSITE = $saved.NOUSER; $env:PYTHONHOME = $saved.HOME; $env:PYTHONPATH = $saved.PATH

if ($code -ne 0) {
    Write-Host "The bundled Python does not start or misses packages:" -ForegroundColor Red
    Write-Host "$check"
    Write-Host "Delete $target and check that START-HERE.bat finished on this PC." -ForegroundColor Yellow
    exit 1
}

$size = Get-FolderSizeGB $target
Write-Host ""
Write-Host "OK: bundled Python $check ($size GB in $target)." -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Copy the whole $repo folder (and the Strata-data folder) to the PC without internet."
Write-Host "     That PC needs no Python: START-HERE.bat uses terminal\python\python.exe when it exists."
Write-Host "  2. There, run START-HERE.bat --setup ... with the offline variables (see docs/strata.md)."
Write-Host ""
Write-Host "Note: START-HERE.bat on THIS PC now uses the bundled Python too (same packages)." -ForegroundColor DarkGray
Write-Host "      Delete $target to go back to .venv; run this script again with -Force after a Strata update." -ForegroundColor DarkGray
exit 0
