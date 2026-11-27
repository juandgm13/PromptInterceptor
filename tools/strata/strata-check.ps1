<#
  strata-check.ps1 - Comprueba si este PC puede usar Strata (desde el codigo fuente),
  sugiere un modelo segun la RAM y la GPU detectadas y escribe el comando de
  START-HERE.bat listo para copiar. No instala ni cambia nada.

  Uso (normalmente a traves de strata-check.bat):
    strata-check.bat                       -> busca START-HERE.bat aqui o en .\Strata
    strata-check.bat C:\Strata             -> carpeta del repo Strata
    strata-check.bat C:\Strata -DataDir E:\Strata-data -Save

  Parametros de prueba (simulan el hardware): -FakeRamGB 64 -FakeVramGB 24 -FakeGpuName "RTX 3090" -FakeOnline 0
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)][string]$StrataDir = "",
    [string]$DataDir = "",
    [int]$Port = 8081,
    [int]$ProxyPort = 8080,
    [int]$Context = 131072,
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
function Ok([string]$t)   { Out-Line "  [OK]     $t" "Green" }
function Warn([string]$t) { Out-Line "  [AVISO]  $t" "Yellow" }
function Miss([string]$t) { $script:Missing++; Out-Line "  [FALTA]  $t" "Red" }
function Info([string]$t) { Out-Line "  [INFO]   $t" "Gray" }
function Section([string]$t) { Out-Line ""; Out-Line "== $t ==" "Cyan" }

$IsWin = ($env:OS -eq "Windows_NT")

# ---------------------------------------------------------------- deteccion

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
    # Devuelve objetos @{Name; VramGB; Driver; Cc; Vendor}
    $list = @()
    if ($FakeVramGB -ge 0) {
        $name = $(if ($FakeGpuName) { $FakeGpuName } else { "GPU simulada" })
        return ,@([pscustomobject]@{ Name = $name; VramGB = [double]$FakeVramGB; Driver = "simulado"; Cc = "8.6"; Vendor = "NVIDIA" })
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
                $vendor = "otra"
                if ($v.Name -match 'AMD|Radeon') { $vendor = "AMD" } elseif ($v.Name -match 'Intel|Arc') { $vendor = "Intel" } elseif ($v.Name -match 'NVIDIA|GeForce|RTX') { $vendor = "NVIDIA" }
                # AdapterRAM es de 32 bits: con 4 GB o mas da un valor falso, por eso no se usa para decidir.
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
        # Una respuesta HTTP (404, 403...) tambien demuestra que hay conexion.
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

# ---------------------------------------------------------------- sugerencia de modelo

function Get-Suggestion([double]$ram, [double]$vram) {
    # Tabla de Strata docs/MODELS.md: Qwen3.8-Flash-Next necesita RAM >= expertos + ~10 GB
    # (Q2_0 34 GB, IQ2_XS 35.5 GB); Inkling-2-Mini SQ-20/15/10 esta hecho para 24/16/12 GB de VRAM.
    if ($ram -ge 48) {
        $alt = $null
        if ($ram -ge 56) { $alt = @{ Family = "qwen"; Model = "IQ2_XS"; Extra = ""; Why = "algo mas de calidad, algo menos de velocidad (expertos 35.5 GB en RAM)" } }
        return @{
            Main = @{ Family = "qwen"; Model = "Q2_0"; Extra = ""; Why = "Qwen3.8-Flash-Next, el mas rapido: expertos (34 GB) en RAM, lo caliente en la GPU" }
            Alt = $alt; Disk = 82
        }
    }
    if ($vram -ge 23) {
        $alt = $null
        if ($ram -ge 30) { $alt = @{ Family = "qwen"; Model = "Q2_0"; Extra = "--low-ram on"; Why = "modelo mas grande, pero lee expertos del SSD: bastante mas lento" } }
        return @{ Main = @{ Family = "inkling-2-mini"; Model = "SQ-20"; Extra = ""; Why = "Inkling-2-Mini SQ-20 (19.3 GB): cabe entero en una GPU de 24 GB" }; Alt = $alt; Disk = 25 }
    }
    if ($vram -ge 15) { return @{ Main = @{ Family = "inkling-2-mini"; Model = "SQ-15"; Extra = ""; Why = "Inkling-2-Mini SQ-15 (14.3 GB), hecho para 16 GB de VRAM" }; Alt = $null; Disk = 20 } }
    return @{ Main = @{ Family = "inkling-2-mini"; Model = "SQ-10"; Extra = ""; Why = "Inkling-2-Mini SQ-10 (10.5 GB), hecho para 12 GB de VRAM (con menos, modo hibrido)" }; Alt = $null; Disk = 16 }
}

function Format-Cmd($s, [string]$dataDir, [switch]$offline) {
    $ctx = ""
    if ($s.Family -eq "qwen") { $ctx = " --context $Context" }
    $extra = ""; if ($s.Extra) { $extra = " " + $s.Extra }
    $start = $(if ($offline) { "--setup " } else { "" })
    return "START-HERE.bat $start--family $($s.Family) --model $($s.Model)$ctx$extra --port $Port --data-dir `"$dataDir`""
}

# ---------------------------------------------------------------- informe

Out-Line "Strata - comprobacion de requisitos para este PC (no se instala nada)" "Cyan"
Out-Line ("Fecha: " + (Get-Date -Format "yyyy-MM-dd HH:mm") + "   Equipo: " + $env:COMPUTERNAME)

Section "Sistema"
if ($IsWin) {
    if ([Environment]::Is64BitOperatingSystem) { Ok "Windows de 64 bits" } else { Miss "Windows de 64 bits (Strata no funciona en 32 bits)" }
} else { Warn "No es Windows: este script esta pensado para Windows (en Linux usa ./setup.sh --check)" }

$ram = Get-RamGB
if ($ram -ge 48) { Ok "RAM: $ram GB" } elseif ($ram -ge 30) { Warn "RAM: $ram GB (Qwen3.8-Flash-Next solo en modo low-RAM)" } else { Warn "RAM: $ram GB (poca: modelos pequenos)" }

$avx2 = Test-Avx2
if ($avx2 -eq $true) { Ok "CPU con AVX2" } elseif ($avx2 -eq $false) { Miss "CPU sin AVX2: los motores precompilados lo necesitan (ver docs/OLDER_GPUS.md de Strata)" } else { Info "No se pudo comprobar AVX2" }

Section "Graficos"
$gpus = Get-Gpus
$vram = 0; $gpuVendor = ""
if ($gpus.Count -eq 0) { Miss "No se encontro una GPU (ni nvidia-smi). Instala el driver de NVIDIA." }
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
            Warn "Driver NVIDIA $($g.Driver) es anterior a 580.65: el motor precompilado (CUDA 13) no arrancara. Actualiza el driver (sin internet: lleva el instalador desde otro PC)"
        }
    } elseif ($g.Vendor -eq "AMD") { Warn "$line  (AMD: lee docs/AMD_HIP.md de Strata; usa --backend hip)" } else { Info $line }
    if ($g.VramGB -gt $vram) { $vram = $g.VramGB; $gpuVendor = $g.Vendor }
}
if ($gpus.Count -gt 0 -and $vram -eq 0) { Warn "No se pudo leer la VRAM (sin nvidia-smi). Se supone 0 GB para la sugerencia." }
if ($gpus.Count -gt 1) { Info "Varias GPU: START-HERE.bat --gpus 0,1 las usa juntas (ver docs/MULTI_GPU.md)" }

Section "Herramientas"
$py = Get-PythonVersion
if ($py) {
    $parts = $py.Text -split ' '
    $v = [version]($parts[0]); $bits = $parts[1]
    if ($v -ge [version]"3.10" -and $bits -eq "64") { Ok "Python $($parts[0]) de 64 bits ($($py.Cmd))" }
    else { Miss "Python $($parts[0]) $bits bits: hace falta 3.10+ de 64 bits" }
} else { Warn "Python no encontrado. START-HERE.bat intenta instalarlo con winget (necesita internet); sin internet instala python-3.12.x-amd64.exe a mano" }

if (Get-Command git -ErrorAction SilentlyContinue) { Ok ("Git: " + ((& git --version) -join ' ')) } else { Warn "Git no encontrado (solo hace falta para clonar y para UPDATE.bat; un ZIP del codigo tambien vale)" }

$vsOk = $false
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if ($IsWin -and (Test-Path $vswhere)) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property catalog_productLineVersion 2>$null
    if ($vs) { $vsOk = $true; Info "Visual Studio $vs con C++ (solo hace falta si hay que compilar el motor)" }
}
if (-not $vsOk) { Info "Sin Visual Studio C++: no hace falta si hay motor precompilado para tu GPU (lo normal)" }
if (Get-Command nvcc -ErrorAction SilentlyContinue) { Info ("CUDA toolkit: " + ((& nvcc --version | Select-String 'release') -join ' ')) } else { Info "Sin CUDA toolkit: no hace falta con el motor precompilado" }

Section "Red y puertos"
$online = (Test-Online "huggingface.co") -and (Test-Online "github.com")
if ($online) { Ok "Internet: huggingface.co y github.com responden" } else { Warn "Sin internet (o bloqueado): sigue los pasos SIN INTERNET de abajo" }
if (Test-PortInUse $Port) { Warn "El puerto $Port ya esta en uso (Strata ya corriendo u otro programa). Elige otro con -Port" } else { Ok "Puerto $Port libre para Strata" }
if (Test-PortInUse $ProxyPort) { Info "Puerto $ProxyPort en uso (probablemente PromptInterceptor): bien, Strata va en $Port" } else { Info "Puerto $ProxyPort libre (PromptInterceptor lo usara)" }
if ($Port -eq $ProxyPort) { Miss "Strata y PromptInterceptor no pueden usar el mismo puerto ($Port)" }

Section "Repositorio de Strata"
$repo = Find-StrataDir
if ($repo) { Ok "START-HERE.bat encontrado en $repo" }
else { Warn "No se encontro START-HERE.bat. Clona con: git clone https://github.com/Niko1221/Strata.git C:\Strata  (o pasa la carpeta como primer argumento)" ; $repo = "C:\Strata" }

$sugg = Get-Suggestion $ram $vram
if (-not $DataDir) {
    $DataDir = Join-Path (Split-Path $repo -Parent) "Strata-data"
}
$drive = $null
try { $drive = [System.IO.Path]::GetPathRoot($DataDir) } catch {}
if ($IsWin -and $drive) {
    try {
        $free = [math]::Round((New-Object System.IO.DriveInfo($drive)).AvailableFreeSpace / 1GB, 0)
        if ($free -ge $sugg.Disk + 10) { Ok "Espacio libre en $drive : $free GB (hacen falta ~$($sugg.Disk) GB)" }
        else { Miss "Espacio libre en $drive : $free GB; el modelo sugerido necesita ~$($sugg.Disk) GB (elige otra unidad con -DataDir)" }
    } catch { Info "No se pudo leer el espacio libre de $drive" }
}

# ---------------------------------------------------------------- sugerencia

Section "Modelo sugerido (RAM $ram GB, VRAM $vram GB)"
Out-Line ("  -> " + $sugg.Main.Family + " " + $sugg.Main.Model + ": " + $sugg.Main.Why) "White"
if ($sugg.Alt) { Out-Line ("     alternativa: " + $sugg.Alt.Family + " " + $sugg.Alt.Model + " " + $sugg.Alt.Extra + ": " + $sugg.Alt.Why) }
if ($sugg.Main.Family -eq "qwen") {
    Out-Line "  Referencia medida por Strata en una RTX 3090 24 GB (prompt / salida, tok/s, +-20%, no es una garantia):"
    Out-Line "      Q2_0     32K ~521/~130   128K ~495/~100   262K ~453/~85"
    Out-Line "      IQ2_XS   32K ~451/~103   128K ~430/~85    262K ~398/~78"
}
if ($gpuVendor -and $gpuVendor -ne "NVIDIA") { Warn "GPU ${gpuVendor}: comprueba en la guia de Strata que tu tarjeta y este modelo estan soportados" }

# ---------------------------------------------------------------- comandos

Section "Comando (con internet)"
Out-Line "  cd /d `"$repo`""
Out-Line ("  " + (Format-Cmd $sugg.Main $DataDir))
Out-Line "  START-HERE.bat descarga Python (si falta), los paquetes, el motor y el modelo (~$($sugg.Disk) GB) y lo arranca."
Out-Line "  Despues, para arrancarlo otra vez: el run-*.bat que deja en la carpeta, o START-HERE.bat sin argumentos."

Section "Pasos SIN INTERNET (preparar en un PC con internet y copiar)"
$usb = "E:\Strata-data"
Out-Line "  En el PC CON internet (misma ruta del repo en los dos PC, p.ej. $repo):"
Out-Line "    1. cd /d `"$repo`""
Out-Line ("    2. " + ((Format-Cmd $sugg.Main $usb) -replace ' --port \d+', '') + " --no-start --yes")
Out-Line "       (E: = disco externo con ~$($sugg.Disk + 10) GB libres; --no-start descarga y prepara sin arrancar)"
Out-Line "    3. terminal\.venv\Scripts\python.exe -m pip download -r terminal\requirements.txt -d E:\wheels"
Out-Line "    4. Copia al disco el instalador python-3.12.x-amd64.exe, la carpeta $repo entera y el instalador"
Out-Line "       del driver NVIDIA (580.65 o mas nuevo) para la GPU del PC sin internet."
Out-Line "  En el PC SIN internet:"
Out-Line "    5. Instala el driver NVIDIA y Python 3.12 en la MISMA ruta que en el otro PC (el .venv guarda rutas absolutas)."
Out-Line "    6. Copia la carpeta a $repo y conecta el disco como E: (o copia Strata-data y cambia la ruta)."
Out-Line "    7. En cmd, para que nada intente salir a internet:"
Out-Line "         set PIP_NO_INDEX=1"
Out-Line "         set PIP_FIND_LINKS=E:\wheels"
Out-Line "         set HF_HUB_OFFLINE=1"
Out-Line "         set STRATA_OFFLINE=1"
Out-Line ("    8. " + (Format-Cmd $sugg.Main $usb -offline))
Out-Line "       (--setup reconfigura para la RAM y GPU de ESTE PC, p.ej. expertos en RAM con 64 GB)"
Out-Line "  GPU distinta en cada PC (p.ej. RTX 3090 -> RTX 4090): el mismo motor sirve de RTX 20 a RTX 50."
Out-Line "  Solo hay que compilar (--build, con Visual Studio 2022 C++ y CUDA toolkit) si cambias de marca"
Out-Line "  (NVIDIA/AMD) o tu GPU es anterior a la RTX 20."
Out-Line "  Si falta la capa MTP (Strata-data\mtp), anade --mtp off (funciona, pero algo mas lento)."

Section "Comprobar y conectar con PromptInterceptor"
Out-Line "  curl http://127.0.0.1:$Port/health"
Out-Line "  curl http://127.0.0.1:$Port/v1/models"
Out-Line "  PromptInterceptor: en el launcher elige el servidor 'Strata' con host 127.0.0.1:$Port"
Out-Line "  (o en prompt_interceptor\config.json: `"backend`": `"strata`", `"target`": `"http://127.0.0.1:$Port`")."

Out-Line ""
if ($script:Missing -gt 0) { Out-Line "Resultado: faltan $($script:Missing) requisito(s) (marcados [FALTA])." "Red" }
else { Out-Line "Resultado: no falta nada imprescindible." "Green" }

if ($Save) {
    $outFile = Join-Path (Get-Location).Path "strata-check.txt"
    $script:Report | Set-Content -Path $outFile -Encoding UTF8
    Write-Host "Informe guardado en $outFile"
}
