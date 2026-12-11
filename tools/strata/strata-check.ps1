<#
  strata-check.ps1 - Checks whether this PC can run Strata (from source), suggests a
  model for the detected RAM and GPU and prints the START-HERE.bat command ready to
  copy. It installs and changes nothing.

  Usage (normally through strata-check.bat):
    strata-check.bat                       -> looks for START-HERE.bat here or in .\Strata
    strata-check.bat C:\Strata             -> the Strata repository folder
    strata-check.bat C:\Strata -DataDir E:\Strata-data -Save

  Test parameters (simulated hardware): -FakeRamGB 64 -FakeVramGB 24 -FakeGpuName "RTX 3090" -FakeOnline 0
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)][string]$StrataDir = "",
    [string]$DataDir = "",
    [int]$Port = 8081,
    [int]$ProxyPort = 8080,
    [int]$Context = 0,          # 0 = automatic: 131072, or 65536 on an 8-15 GB card
    [switch]$Save,
    [double]$FakeRamGB = -1,
    [double]$FakeVramGB = -1,
    [string]$FakeGpuName = "",
    [int]$FakeOnline = -1
)

$ErrorActionPreference = "Continue"
$script:Report = New-Object System.Collections.Generic.List[string]
$script:Missing = 0

function Out-Line([string]$text = "", [string]$color = "") {
    $script:Report.Add($text)
    if ($color) { Write-Host $text -ForegroundColor $color } else { Write-Host $text }
}
function Ok([string]$t)   { Out-Line "  [OK]      $t" "Green" }
function Warn([string]$t) { Out-Line "  [WARN]    $t" "Yellow" }
function Miss([string]$t) { $script:Missing++; Out-Line "  [MISSING] $t" "Red" }
function Info([string]$t) { Out-Line "  [INFO]    $t" "Gray" }
function Section([string]$t) { Out-Line ""; Out-Line "== $t ==" "Cyan" }

$IsWin = ($env:OS -eq "Windows_NT")

# ---------------------------------------------------------------- detection

function Get-RamGB {
    if ($FakeRamGB -ge 0) { return [double]$FakeRamGB }
    try {
        if ($IsWin) {
            $b = (Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory
        } else {
            $kb = (Get-Content /proc/meminfo | Select-String '^MemTotal:\s+(\d+)').Matches[0].Groups[1].Value
            $b = [double]$kb * 1024
        }
        return [math]::Round([double]$b / 1GB, 1)
    } catch { return 0 }
}

function Get-Gpus {
    # Returns objects @{Name; VramGB; Driver; Cc; Vendor}
    $list = @()
    if ($FakeVramGB -ge 0) {
        $name = $(if ($FakeGpuName) { $FakeGpuName } else { "Simulated GPU" })
        return ,@([pscustomobject]@{ Name = $name; VramGB = [double]$FakeVramGB; Driver = "simulated"; Cc = "8.6"; Vendor = "NVIDIA" })
    }
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            $rows = & nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits 2>$null
            foreach ($r in $rows) {
                $p = $r -split ',\s*'
                if ($p.Count -ge 2) {
                    $list += [pscustomobject]@{
                        Name = $p[0].Trim(); VramGB = [math]::Round([double]$p[1] / 1024, 1)
                        Driver = $(if ($p.Count -ge 3) { $p[2].Trim() } else { "?" })
                        Cc = $(if ($p.Count -ge 4) { $p[3].Trim() } else { "?" }); Vendor = "NVIDIA"
                    }
                }
            }
        } catch {}
    }
    if ($list.Count -eq 0 -and $IsWin) {
        try {
            foreach ($v in Get-CimInstance Win32_VideoController -ErrorAction Stop) {
                $vendor = "other"
                if ($v.Name -match 'AMD|Radeon') { $vendor = "AMD" } elseif ($v.Name -match 'Intel|Arc') { $vendor = "Intel" } elseif ($v.Name -match 'NVIDIA|GeForce|RTX') { $vendor = "NVIDIA" }
                # AdapterRAM is 32-bit: from 4 GB on it reports a wrong value, so it is not used to decide.
                $list += [pscustomobject]@{ Name = $v.Name; VramGB = 0; Driver = $v.DriverVersion; Cc = "-"; Vendor = $vendor }
            }
        } catch {}
    }
    return ,$list
}

function Test-Avx2 {
    if (-not $IsWin) {
        try { return [bool](Select-String -Path /proc/cpuinfo -Pattern '\bavx2\b' -Quiet) } catch { return $null }
    }
    try {
        Add-Type -Namespace StrataCheck -Name K32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint f);' -ErrorAction Stop
    } catch {}
    try { return [StrataCheck.K32]::IsProcessorFeaturePresent(40) } catch { return $null }   # 40 = PF_AVX2_INSTRUCTIONS_AVAILABLE
}

function Test-Online([string]$h) {
    if ($FakeOnline -ge 0) { return [bool]$FakeOnline }
    try {
        $req = [System.Net.WebRequest]::Create("https://$h/")
        $req.Method = "HEAD"; $req.Timeout = 6000
        $resp = $req.GetResponse(); $resp.Close(); return $true
    } catch [System.Net.WebException] {
        # An HTTP answer (404, 403...) also proves there is a connection.
        return ($null -ne $_.Exception.Response)
    } catch { return $false }
}

function Test-PortInUse([int]$p) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $ar = $c.BeginConnect("127.0.0.1", $p, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(400) -and $c.Connected
        $c.Close(); return $ok
    } catch { return $false }
}

function Get-PythonVersion {
    foreach ($candText in @("py -3", "python", "python3")) {
        $cand = @($candText -split ' ')
        $exe = $cand[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $args2 = @(); if ($cand.Count -gt 1) { $args2 += $cand[1] }
        $args2 += @("-c", "import sys,struct;print('%d.%d.%d %d' % (sys.version_info[:3] + (struct.calcsize('P')*8,)))")
        try {
            $o = & $exe @args2 2>$null
            if ($LASTEXITCODE -eq 0 -and $o) { return [pscustomobject]@{ Cmd = ($cand -join ' '); Text = "$o".Trim() } }
        } catch {}
    }
    return $null
}

function Find-StrataDir {
    $cands = @()
    if ($StrataDir) { $cands += $StrataDir }
    $cands += @((Get-Location).Path, (Join-Path (Get-Location).Path "Strata"), (Join-Path $PSScriptRoot "Strata"))
    if ($IsWin) { $cands += @("C:\Strata", (Join-Path $env:USERPROFILE "Strata")) }
    foreach ($c in $cands) {
        if ($c -and (Test-Path (Join-Path $c "START-HERE.bat"))) { return (Resolve-Path $c).Path }
    }
    return $null
}

# ---------------------------------------------------------------- model suggestion

function Get-Qwen4Build([double]$vram) {
    # Strata's terminal/strata_control/qwen4_fit.py (VRAM_BUILDS): Ultra from 30 GiB of VRAM, Balanced from 22,
    # Compact below (from 11.5 GiB it fits the card; with less its experts spill to RAM). The PLE n-gram table
    # (Q4 11.5 GB, Q8_0 21.8 GB when RAM allows) stays in RAM. Disk: build + PLE + MTP/vision/Loop files.
    if ($vram -ge 30) { return @{ Family = "qwen4-35b-a3b"; Model = "Ultra"; Extra = ""; Why = "Qwen4-35B-A3B Ultra (28.1 GB), made for a 32 GB card"; Disk = 55 } }
    if ($vram -ge 22) { return @{ Family = "qwen4-35b-a3b"; Model = "Balanced"; Extra = ""; Why = "Qwen4-35B-A3B Balanced (22.6 GB), made for a 24 GB card"; Disk = 50 } }
    if ($vram -ge 11.5) { return @{ Family = "qwen4-35b-a3b"; Model = "Compact"; Extra = ""; Why = "Qwen4-35B-A3B Compact (11.5 GB), made for a 12-16 GB card"; Disk = 40 } }
    return @{ Family = "qwen4-35b-a3b"; Model = "Compact"; Extra = ""; Why = "Qwen4-35B-A3B Compact (11.5 GB): on this card part of its experts go to RAM, slower"; Disk = 40 }
}

function Get-InklingBuild([double]$vram) {
    # Inkling-2-Mini SQ-20/15/10 is made for 24/16/12 GB of VRAM.
    if ($vram -ge 23) { return @{ Family = "inkling-2-mini"; Model = "SQ-20"; Extra = ""; Why = "Inkling-2-Mini SQ-20 (19.3 GB): fits entirely on a 24 GB GPU"; Disk = 25 } }
    if ($vram -ge 15) { return @{ Family = "inkling-2-mini"; Model = "SQ-15"; Extra = ""; Why = "Inkling-2-Mini SQ-15 (14.3 GB), made for 16 GB of VRAM"; Disk = 20 } }
    return @{ Family = "inkling-2-mini"; Model = "SQ-10"; Extra = ""; Why = "Inkling-2-Mini SQ-10 (10.5 GB), made for 12 GB of VRAM (hybrid mode with less)"; Disk = 16 }
}

function Get-Suggestion([double]$ram, [double]$vram) {
    # Strata's docs/MODELS.md: Qwen3.8-Flash-Next needs RAM >= experts + ~10 GB
    # (Q2_0 34 GB, IQ2_XS 35.5 GB, IQ3_S 50 GB); Unsloth's packs keep every expert in RAM with 16 GB to spare
    # (UD-Q4_K_XL ~88 GB, UD-Q5_K_XL ~108 GB, UD-Q6_K_XL ~118 GB: same quality as Q5, too tight on 128 GB).
    # With 48 GB of RAM or more the big Flash-Next stays first and Qwen4-35B-A3B (smaller, almost all on the GPU,
    # faster) is the alternative; with less RAM Qwen4-35B-A3B comes first and Inkling-2-Mini is the alternative.
    $q4 = Get-Qwen4Build $vram
    $q4Alt = @{ Family = $q4.Family; Model = $q4.Model; Extra = ""; Why = "$($q4.Why); a smaller model, almost all on the GPU, faster" }
    $main = $null; $disk = 0
    if ($ram -ge 120) {
        $main = @{ Family = "unsloth"; Model = "UD-Q5_K_XL"; Extra = ""; Why = "Unsloth 5-bit, close to Q8_0 (94.6% same top token); all experts (~108 GB) in RAM" }; $disk = 160
    } elseif ($ram -ge 100) {
        $main = @{ Family = "unsloth"; Model = "UD-Q4_K_XL"; Extra = ""; Why = "Unsloth 4-bit (93.1% same top token as Q8_0); all experts (~88 GB) in RAM" }; $disk = 115
    } elseif ($ram -ge 64) {
        $main = @{ Family = "qwen"; Model = "IQ3_S"; Extra = ""; Why = "Qwen3.8-Flash-Next, ISTA-DASLab's best pack (matches the full model on the published tests); 50 GB of experts in RAM" }; $disk = 85
    } elseif ($ram -ge 48) {
        $why = "Qwen3.8-Flash-Next, the fastest: experts (34 GB) in RAM, the hot ones on the GPU"
        if ($ram -ge 56) { $why += " (IQ2_XS also fits: a bit more quality, 35.5 GB of experts)" }
        $main = @{ Family = "qwen"; Model = "Q2_0"; Extra = ""; Why = $why }; $disk = 82
    }
    if ($main) { return @{ Main = $main; Alt = $q4Alt; Disk = [math]::Max($disk, $q4.Disk) } }

    $ink = Get-InklingBuild $vram
    if ($vram -ge 11.5 -and $ram -ge 24) {
        # Qwen4's build fits the card; the PLE table (11.5 GB) and the system fit in RAM.
        return @{ Main = @{ Family = $q4.Family; Model = $q4.Model; Extra = ""; Why = $q4.Why }
                  Alt = @{ Family = $ink.Family; Model = $ink.Model; Extra = ""; Why = "$($ink.Why); a smaller model" }
                  Disk = [math]::Max($q4.Disk, $ink.Disk) }
    }
    $alt = $null
    if ($ram -ge 24) { $alt = @{ Family = $q4.Family; Model = $q4.Model; Extra = ""; Why = $q4.Why } }
    return @{ Main = @{ Family = $ink.Family; Model = $ink.Model; Extra = ""; Why = $ink.Why }; Alt = $alt
              Disk = $(if ($alt) { [math]::Max($ink.Disk, $q4.Disk) } else { $ink.Disk }) }
}

function Format-Cmd($s, [string]$dataDir, [switch]$offline) {
    $ctx = ""
    if ($s.Family -in @("qwen", "unsloth", "qwen4-35b-a3b")) { $ctx = " --context $Context" }
    $extra = ""; if ($s.Extra) { $extra = " " + $s.Extra }
    $start = $(if ($offline) { "--setup " } else { "" })
    return "START-HERE.bat $start--family $($s.Family) --model $($s.Model)$ctx$extra --port $Port --data-dir `"$dataDir`""
}

# ---------------------------------------------------------------- report

Out-Line "Strata - requirements check for this PC (nothing is installed)" "Cyan"
Out-Line ("Date: " + (Get-Date -Format "yyyy-MM-dd HH:mm") + "   Computer: " + $env:COMPUTERNAME)

Section "System"
if ($IsWin) {
    if ([Environment]::Is64BitOperatingSystem) { Ok "64-bit Windows" } else { Miss "64-bit Windows (Strata does not run on 32-bit)" }
} else { Warn "Not Windows: this script is meant for Windows (on Linux use ./setup.sh --check)" }

$ram = Get-RamGB
if ($ram -ge 48) { Ok "RAM: $ram GB" } elseif ($ram -ge 24) { Warn "RAM: $ram GB (enough for Qwen4-35B-A3B and Inkling-2-Mini; Qwen3.8-Flash-Next only in low-RAM mode)" } else { Warn "RAM: $ram GB (low: Inkling-2-Mini only)" }

$avx2 = Test-Avx2
if ($avx2 -eq $true) { Ok "CPU with AVX2" } elseif ($avx2 -eq $false) { Miss "CPU without AVX2: the ready-made engines need it (see Strata's docs/OLDER_GPUS.md)" } else { Info "Could not check AVX2" }

Section "Graphics"
$gpus = Get-Gpus
$vram = 0; $gpuVendor = ""
if ($gpus.Count -eq 0) { Miss "No GPU found (nor nvidia-smi). Install the NVIDIA driver." }
foreach ($g in $gpus) {
    $line = "$($g.Name)"
    if ($g.VramGB -gt 0) { $line += "  $($g.VramGB) GB VRAM" }
    if ($g.Driver) { $line += "  driver $($g.Driver)" }
    if ($g.Cc -and $g.Cc -ne "-") { $line += "  compute $($g.Cc)" }
    if ($g.Vendor -eq "NVIDIA") {
        Ok $line
        $drv = $null
        try { $drv = [version]($g.Driver.Trim()) } catch {}
        if ($drv -and $drv -lt [version]"580.65") {
            Warn "NVIDIA driver $($g.Driver) is older than 580.65: the ready-made engine (CUDA 13) will not start. Update the driver (offline: bring the installer from another PC)"
        }
    } elseif ($g.Vendor -eq "AMD") { Warn "$line  (AMD: read Strata's docs/AMD_HIP.md; use --backend hip)" } else { Info $line }
    if ($g.VramGB -gt $vram) { $vram = $g.VramGB; $gpuVendor = $g.Vendor }
}
if ($gpus.Count -gt 0 -and $vram -eq 0) { Warn "Could not read the VRAM (no nvidia-smi). Assuming 0 GB for the suggestion." }
if ($gpus.Count -gt 1) { Info "Several GPUs: START-HERE.bat --gpus 0,1 uses them together (see Strata's docs/MULTI_GPU.md)" }

Section "Tools"
$py = Get-PythonVersion
if ($py) {
    $parts = $py.Text -split ' '
    $v = [version]($parts[0]); $bits = $parts[1]
    if ($v -ge [version]"3.10" -and $bits -eq "64") { Ok "Python $($parts[0]) 64-bit ($($py.Cmd))" }
    else { Miss "Python $($parts[0]) $bits-bit: 64-bit Python 3.10+ is needed" }
} else { Warn "Python not found. START-HERE.bat tries to install it with winget (needs internet); offline, install python-3.12.x-amd64.exe by hand" }

if (Get-Command git -ErrorAction SilentlyContinue) { Ok ("Git: " + ((& git --version) -join ' ')) } else { Warn "Git not found (only needed to clone and for UPDATE.bat; a source ZIP works too)" }

$vsOk = $false
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if ($IsWin -and (Test-Path $vswhere)) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property catalog_productLineVersion 2>$null
    if ($vs) { $vsOk = $true; Info "Visual Studio $vs with C++ (only needed to build the engine)" }
}
if (-not $vsOk) { Info "No Visual Studio C++: not needed when there is a ready-made engine for your GPU (the usual case)" }
if (Get-Command nvcc -ErrorAction SilentlyContinue) { Info ("CUDA toolkit: " + ((& nvcc --version | Select-String 'release') -join ' ')) } else { Info "No CUDA toolkit: not needed with the ready-made engine" }

Section "Network and ports"
$online = (Test-Online "huggingface.co") -and (Test-Online "github.com")
if ($online) { Ok "Internet: huggingface.co and github.com answer" } else { Warn "No internet (or blocked): follow the OFFLINE steps below" }
if (Test-PortInUse $Port) { Warn "Port $Port is already in use (Strata already running, or another program). Pick another with -Port" } else { Ok "Port $Port is free for Strata" }
if (Test-PortInUse $ProxyPort) { Info "Port $ProxyPort in use (probably PromptInterceptor): fine, Strata goes on $Port" } else { Info "Port $ProxyPort is free (PromptInterceptor will use it)" }
if ($Port -eq $ProxyPort) { Miss "Strata and PromptInterceptor cannot use the same port ($Port)" }

Section "Strata repository"
$repo = Find-StrataDir
if ($repo) { Ok "START-HERE.bat found in $repo" }
else { Warn "START-HERE.bat not found. Clone with: git clone https://github.com/Niko1221/Strata.git C:\Strata  (or pass the folder as the first argument)" ; $repo = "C:\Strata" }

$sugg = Get-Suggestion $ram $vram
# Strata needs a supported GPU: NVIDIA RTX 20-50 or a supported Radeon (Intel Arc is Linux-only).
$hasGpu = @($gpus | Where-Object { $_.Vendor -in @("NVIDIA", "AMD") }).Count -gt 0
$vramKnown = $vram -gt 0
# Context for the printed commands: -Context wins; otherwise 64K on an 8-15 GB card leaves it more room for experts.
if ($Context -le 0) {
    $Context = $(if ($vramKnown -and $vram -lt 15) { 65536 } else { 131072 })
}
if (-not $DataDir) {
    $DataDir = Join-Path (Split-Path $repo -Parent) "Strata-data"
}
$drive = $null
try { $drive = [System.IO.Path]::GetPathRoot($DataDir) } catch {}
if ($IsWin -and $drive) {
    try {
        $free = [math]::Round((New-Object System.IO.DriveInfo($drive)).AvailableFreeSpace / 1GB, 0)
        if ($free -ge $sugg.Disk + 10) { Ok "Free space on $drive : $free GB (~$($sugg.Disk) GB needed)" }
        else { Miss "Free space on $drive : $free GB; the suggested model needs ~$($sugg.Disk) GB (pick another drive with -DataDir)" }
    } catch { Info "Could not read the free space on $drive" }
}

# ---------------------------------------------------------------- suggestion

Section "Suggested model (RAM $ram GB, VRAM $vram GB)"
if (-not $hasGpu) {
    Miss "Strata needs a supported GPU (NVIDIA RTX 20-50 or a supported Radeon). No suggestion without one."
    Out-Line "  Install the GPU driver (nvidia-smi must work) and run this check again."
} else {
Out-Line ("  -> " + $sugg.Main.Family + " " + $sugg.Main.Model + ": " + $sugg.Main.Why) "White"
if ($sugg.Alt) { Out-Line ("     alternative: " + $sugg.Alt.Family + " " + $sugg.Alt.Model + " " + $sugg.Alt.Extra + ": " + $sugg.Alt.Why) }
if ($sugg.Main.Family -eq "unsloth" -or $sugg.Main.Model -eq "IQ3_S") {
    Out-Line "  Reference measured by Strata on a Radeon AI PRO R9700 32 GB, all experts in RAM (output tok/s: story / code;"
    Out-Line "  another card, not a guarantee):"
    Out-Line "      IQ3_S        75 / 95     (same top token as Q8_0: 87.7%)"
    Out-Line "      UD-Q4_K_XL   63 / 88     (93.1%)"
    Out-Line "      UD-Q5_K_XL   57-60 / 81-83   (94.6%)"
} elseif ($sugg.Main.Family -eq "qwen4-35b-a3b") {
    Out-Line "  Reference published by Strata's community (decode tok/s, prompt tok/s at 16K; another card, not a guarantee):"
    Out-Line "      Ultra        RTX 3090 24 GB (part in RAM)   ~92 / ~2065"
    Out-Line "      UD-Q4_K_XL   RTX 4070 12 GB                 ~133 / ~4580"
    Out-Line "  START-HERE.bat sets up pictures and the MTP draft layer, and picks the PLE table (Q4, or Q8_0 when RAM allows)."
} elseif ($sugg.Main.Family -eq "qwen") {
    Out-Line "  Reference measured by Strata on an RTX 3090 24 GB (prompt / output, tok/s, +-20%, not a guarantee):"
    Out-Line "      Q2_0     32K ~521/~130   128K ~495/~100   262K ~453/~85"
    Out-Line "      IQ2_XS   32K ~451/~103   128K ~430/~85    262K ~398/~78"
}
if ($gpuVendor -and $gpuVendor -ne "NVIDIA") { Warn "GPU ${gpuVendor}: check in Strata's guides that your card and this model are supported" }

# Qwen4-35B-A3B: the build is chosen for the card; with less VRAM than it was made for, experts go to RAM.
if ($sugg.Main.Family -eq "qwen4-35b-a3b") {
    if ($vram -ge 11.5) { Ok "GPU $vram GB: the $($sugg.Main.Model) build is made for this card; the PLE table (11.5-21.8 GB) stays in RAM." }
    else { Warn "GPU $vram GB: below 12 GB part of Compact's experts are held in RAM (slower)." }
}
# RAM decides which pack fits (the experts live in RAM); VRAM decides speed (the card caches the busiest experts).
if ($sugg.Main.Family -in @("qwen", "unsloth")) {
    if (-not $vramKnown) {
        Info "GPU memory unknown (no nvidia-smi): VRAM decides the speed. AMD: see Strata's docs/AMD_HIP.md."
    } elseif ($vram -ge 23) {
        Ok "GPU $vram GB: as the cards these speeds were measured on (24 GB); pictures are read on the GPU."
    } elseif ($vram -ge 15) {
        Info "GPU $vram GB: works, slower (Q2_0 at 128K: ~62 tok/s on an RTX 5060 Ti 16 GB vs ~100 on a 24 GB RTX 3090); pictures on the CPU."
    } elseif ($vram -ge 7.5) {
        Warn "GPU $vram GB: works (Strata ran it on 8 GB cards), noticeably slower. The commands use --context $Context to leave the card more room for experts."
    } else {
        Warn "GPU $vram GB: below what Strata measured for this model (8 GB). Prefer Inkling-2-Mini SQ-10: --family inkling-2-mini --model SQ-10"
    }
}
}

# ---------------------------------------------------------------- commands

if ($hasGpu) {
Section "Command (with internet)"
Out-Line "  cd /d `"$repo`""
Out-Line ("  " + (Format-Cmd $sugg.Main $DataDir))
if ($sugg.Alt) { Out-Line ("  alternative: " + (Format-Cmd $sugg.Alt $DataDir)) }
Out-Line "  START-HERE.bat downloads Python (if missing), the packages, the engine and the model (~$($sugg.Disk) GB) and starts it."
Out-Line "  To start it again later: the run-*.bat it leaves in the folder, or START-HERE.bat without arguments."

Section "OFFLINE steps (prepare on a PC with internet and copy)"
$usb = "E:\Strata-data"
Out-Line "  On the PC WITH internet (same repository path on both PCs, e.g. $repo):"
Out-Line "    1. cd /d `"$repo`""
Out-Line ("    2. " + ((Format-Cmd $sugg.Main $usb) -replace ' --port \d+', '') + " --no-start --yes")
Out-Line "       (E: = external disk with ~$($sugg.Disk + 10) GB free; --no-start downloads and prepares without starting)"
Out-Line "    3. Bundle Python into the Strata folder (from PromptInterceptor):"
Out-Line "         tools\strata\strata-pack-python.bat -StrataDir `"$repo`""
Out-Line "       (terminal\python: this PC's Python plus every package, NVIDIA's CUDA libraries included)"
Out-Line "       Copy to the disk the whole $repo folder and the NVIDIA driver installer (580.65 or newer)"
Out-Line "       for the GPU of the offline PC."
Out-Line "  On the PC WITHOUT internet (no Python install needed):"
Out-Line "    4. Install the NVIDIA driver."
Out-Line "    5. Copy the folder to $repo and connect the disk as E: (or copy Strata-data and change the path)."
Out-Line "    6. (Only if you skipped step 3: install the same Python 3.12 and run"
Out-Line "        tools\strata\strata-fix-venv.bat -StrataDir `"$repo`" once.)"
Out-Line "    7. In cmd, so that nothing tries to reach the internet:"
Out-Line "         set PIP_NO_INDEX=1"
Out-Line "         set HF_HUB_OFFLINE=1"
Out-Line "         set STRATA_OFFLINE=1"
Out-Line ("    8. " + (Format-Cmd $sugg.Main $usb -offline))
Out-Line "       (--setup reconfigures for THIS PC's RAM and GPU, e.g. experts in RAM with 64 GB)"
Out-Line "  A different GPU on each PC (e.g. RTX 3090 -> RTX 4090): the same engine works from RTX 20 to RTX 50."
Out-Line "  You only need to build it (--build, with Visual Studio 2022 C++ and the CUDA toolkit) if you switch"
Out-Line "  vendor (NVIDIA/AMD) or your GPU is older than the RTX 20 series."
Out-Line "  If the MTP layer is missing (Strata-data\mtp), add --mtp off (it works, a little slower)."
}

Section "Check and connect PromptInterceptor"
Out-Line "  curl http://127.0.0.1:$Port/health"
Out-Line "  curl http://127.0.0.1:$Port/v1/models"
Out-Line "  PromptInterceptor: in the launcher choose Engine 'Strata' with host 127.0.0.1:$Port"
Out-Line "  (or in prompt_interceptor\config.json: `"backend`": `"strata`", `"target`": `"http://127.0.0.1:$Port`")."

Out-Line ""
if ($script:Missing -gt 0) { Out-Line "Result: $($script:Missing) requirement(s) missing (marked [MISSING])." "Red" }
else { Out-Line "Result: nothing essential is missing." "Green" }

if ($Save) {
    $outFile = Join-Path (Get-Location).Path "strata-check.txt"
    $script:Report | Set-Content -Path $outFile -Encoding UTF8
    Write-Host "Report saved to $outFile"
}
