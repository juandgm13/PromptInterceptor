<#
  start-strata-server.ps1 - Starts an already installed Strata model (after the first START-HERE.bat run),
  on this PC only (-Local) or on the local network (default), and opens the port in Windows Firewall.

  It runs the same command as the run-<model>.bat that START-HERE.bat wrote, with --host and --port
  added. The context, the model files and every other setting stay as setup saved them: to change
  them, run START-HERE.bat --setup again.

  Usage (normally through strata-launcher.bat):
    strata-launcher.bat                               -> network mode, port 8081; asks which model if several are installed
    strata-launcher.bat -Local                        -> this PC only, no firewall change
    strata-launcher.bat -StrataDir C:\Strata -Port 8081 -Model q2_0
    strata-launcher.bat -ApiKey mysecret              -> clients must send this key
#>
[CmdletBinding()]
param(
    [switch]$Local,
    [int]$Port = 8081,
    [string]$StrataDir = "",
    [string]$Model = "",
    [string]$ApiKey = ""
)

$ErrorActionPreference = "Stop"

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

function Test-PortInUse([int]$p) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $ar = $c.BeginConnect("127.0.0.1", $p, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(400) -and $c.Connected
        $c.Close(); return $ok
    } catch { return $false }
}

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    return (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

# --- Strata folder and run script ---

$repo = Find-StrataDir
if (-not $repo) {
    Write-Host "START-HERE.bat not found. Pass the Strata folder: -StrataDir C:\path\to\Strata" -ForegroundColor Red
    exit 1
}
Write-Host "Strata folder: $repo"

# Setup writes run-<model>.bat into terminal\ (0.2.16+); older checkouts had it in the root.
$scripts = @(Get-ChildItem -Path (Join-Path $repo "terminal"), $repo -Filter "run-*.bat" -File -ErrorAction SilentlyContinue |
             Sort-Object LastWriteTime -Descending)
if ($scripts.Count -eq 0) {
    Write-Host "No run-*.bat found. Run START-HERE.bat once first (it installs the model and writes it)." -ForegroundColor Red
    exit 1
}
if ($Model) {
    $runBat = $scripts | Where-Object { $_.BaseName -ieq "run-$Model" } | Select-Object -First 1
    if (-not $runBat) {
        Write-Host "run-$Model.bat not found. Installed: $(($scripts | ForEach-Object { $_.BaseName -replace '^run-','' }) -join ', ')" -ForegroundColor Red
        exit 1
    }
} elseif ($scripts.Count -eq 1) {
    $runBat = $scripts[0]
} else {
    # Several installed models: ask which one (Enter = 1, the most recently used).
    Write-Host "Several models are installed:" -ForegroundColor Cyan
    for ($i = 0; $i -lt $scripts.Count; $i++) {
        $name = $scripts[$i].BaseName -replace '^run-', ''
        $when = $scripts[$i].LastWriteTime.ToString("yyyy-MM-dd HH:mm")
        Write-Host ("  {0}. {1}   (last set up {2})" -f ($i + 1), $name, $when)
    }
    $runBat = $null
    while (-not $runBat) {
        $answer = "$(Read-Host "Model number [1] (q = quit)")".Trim()
        if ($answer -ieq "q") { exit 0 }
        if ($answer -eq "") { $answer = "1" }
        $n = 0
        if ([int]::TryParse($answer, [ref]$n) -and $n -ge 1 -and $n -le $scripts.Count) {
            $runBat = $scripts[$n - 1]
        } else {
            Write-Host "Type a number from 1 to $($scripts.Count)." -ForegroundColor Yellow
        }
    }
}
Write-Host "Using model: $($runBat.BaseName -replace '^run-','')  ($($runBat.FullName))" -ForegroundColor Green

# The line that starts the server: "<python>" "<...\serve\server.py>" "--engine" "strata" "--config" "<cfg>" "--port" "N" ["--open"]
$line = Get-Content $runBat.FullName | Where-Object { $_ -match 'server\.py' } | Select-Object -First 1
$cdLine = Get-Content $runBat.FullName | Where-Object { $_ -match '^\s*cd /d ' } | Select-Object -First 1
if (-not $line) {
    Write-Host "Could not read the server command from $($runBat.Name)." -ForegroundColor Red
    exit 1
}
$tokens = @([regex]::Matches($line, '"([^"]*)"') | ForEach-Object { $_.Groups[1].Value })
if ($tokens.Count -lt 2) {
    Write-Host "Unexpected command in $($runBat.Name): $line" -ForegroundColor Red
    exit 1
}
$python = $tokens[0]
$rest = New-Object System.Collections.Generic.List[string]
for ($i = 1; $i -lt $tokens.Count; $i++) {
    $t = $tokens[$i]
    if ($t -in @("--port", "--host", "--api-key")) { $i++; continue }   # replaced below
    if ($t -eq "--open") { continue }                                      # no browser on a server
    $rest.Add($t)
}

# --- Host and port ---

if ($Port -eq 8080) {
    Write-Host "Port 8080 is PromptInterceptor's default port. Use another one (e.g. -Port 8081)." -ForegroundColor Red
    exit 1
}
if ($Local) {
    $hostValue = "127.0.0.1"
    Write-Host "LOCAL mode (this PC only)" -ForegroundColor Yellow
} else {
    $hostValue = "0.0.0.0"
    Write-Host "NETWORK mode (reachable from the LAN)" -ForegroundColor Green
}
Write-Host "Port: $Port"

# --- Firewall (network mode only) ---

$ruleName = "Strata Server $Port"
if (-not $Local) {
    Write-Host "Checking the firewall rule..." -ForegroundColor Cyan
    $ruleExists = netsh advfirewall firewall show rule name="$ruleName" | Select-String -SimpleMatch $ruleName
    if ($ruleExists) {
        Write-Host "The firewall rule '$ruleName' already exists." -ForegroundColor Yellow
    } else {
        $netshArgs = "advfirewall firewall add rule name=`"$ruleName`" dir=in action=allow protocol=TCP localport=$Port"
        if (Test-Admin) {
            Write-Host "Creating the firewall rule..." -ForegroundColor Cyan
            Start-Process netsh -ArgumentList $netshArgs -Wait -NoNewWindow
        } else {
            Write-Host "Creating the firewall rule (Windows asks for administrator rights once)..." -ForegroundColor Cyan
            try {
                Start-Process netsh -ArgumentList $netshArgs -Verb RunAs -Wait -WindowStyle Hidden
            } catch {
                Write-Host "The firewall rule was not created (permission refused). Other PCs will not reach port $Port." -ForegroundColor Red
            }
        }
        if (netsh advfirewall firewall show rule name="$ruleName" | Select-String -SimpleMatch $ruleName) {
            Write-Host "Firewall rule '$ruleName' created." -ForegroundColor Green
        }
    }
    if (-not $ApiKey) {
        Write-Host "No API key: anyone on your network can use the model. Add -ApiKey <key> to require one." -ForegroundColor DarkYellow
    }
} else {
    Write-Host "Local mode: the firewall is not changed." -ForegroundColor DarkGray
}

# --- Addresses to connect to (network mode only) ---

if (-not $Local) {
    $ips = @()
    try {
        $ips = @(Get-NetIPConfiguration |
            Where-Object { $_.IPv4DefaultGateway -ne $null -and $_.NetAdapter.Status -eq "Up" } |
            ForEach-Object { $_.IPv4Address.IPAddress })
    } catch {}
    if (-not $ips) {
        $ips = @(Get-NetIPAddress -AddressFamily IPv4 |
            Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
            Select-Object -ExpandProperty IPAddress)
    }
    if ($ips) {
        Write-Host "Connect from other PCs to:" -ForegroundColor Green
        foreach ($ip in $ips) {
            Write-Host "  http://${ip}:$Port" -ForegroundColor White
        }
        Write-Host "  (PromptInterceptor launcher: Engine = Strata, Host = <IP>; or config.json target = http://<IP>:$Port)" -ForegroundColor DarkGray
    } else {
        Write-Host "Could not detect the network IP." -ForegroundColor Red
    }
}

# --- Already running? ---

if (Test-PortInUse $Port) {
    $health = $null
    try { $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 } catch {}
    if ($health -and $health.service -eq "strata") {
        Write-Host "Strata is already running on port $Port (model $($health.model)). Not starting it again." -ForegroundColor Yellow
        if (-not $Local) {
            Write-Host "The addresses above only work if that instance was started in network mode." -ForegroundColor DarkGray
        }
    } else {
        Write-Host "Port $Port is already used by another program. Pick another one with -Port." -ForegroundColor Red
    }
    exit 0
}

# --- Start the server ---

$serverArgs = @($rest) + @("--port", "$Port", "--host", $hostValue)
if ($ApiKey) { $serverArgs += @("--api-key", $ApiKey) }

if ($cdLine -match '^\s*cd /d "?([^"]+)"?\s*$') { Set-Location $Matches[1] }
Write-Host "Starting the Strata server (loading the model can take a few minutes)..." -ForegroundColor Green
Write-Host "  $python $(($serverArgs | ForEach-Object { if ($_ -eq $ApiKey -and $ApiKey) { '***' } else { $_ } }) -join ' ')" -ForegroundColor DarkGray
& $python @serverArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "The server stopped with exit code $LASTEXITCODE." -ForegroundColor Red
}
