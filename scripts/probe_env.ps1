<#
.SYNOPSIS
    Reproducible P00-T01 environment and hardware probe for FERRUM on Windows.
.DESCRIPTION
    Collects OS, CPU, host RAM, Rust toolchain, C/C++ compiler, CUDA Toolkit,
    NVIDIA profilers, and nvidia-smi outputs without modifying system state.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Continue"

# Ensure user cargo bin is visible if rustup was installed in the current session.
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $cargoBin) -and ($env:PATH -notlike "*$cargoBin*")) {
    $env:PATH = "$cargoBin;$env:PATH"
}

Write-Output "================ FERRUM P00-T01 ENVIRONMENT PROBE ================"
Write-Output ("Timestamp (UTC): {0}" -f (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"))

Write-Output "`n--- 1. Operating System ---"
$os = Get-CimInstance Win32_OperatingSystem
Write-Output ("Caption      : {0}" -f $os.Caption)
Write-Output ("Version      : {0} (Build {1})" -f $os.Version, $os.BuildNumber)
Write-Output ("Architecture : {0}" -f $os.OSArchitecture)

Write-Output "`n--- 2. CPU and Host RAM ---"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$cs = Get-CimInstance Win32_ComputerSystem
Write-Output ("CPU          : {0}" -f $cpu.Name)
Write-Output ("Cores/Threads: {0} / {1}" -f $cpu.NumberOfCores, $cpu.NumberOfLogicalProcessors)
Write-Output ("Total RAM    : {0:N2} GiB ({1} bytes)" -f ($cs.TotalPhysicalMemory / 1GB), $cs.TotalPhysicalMemory)

Write-Output "`n--- 3. Rust Toolchain ---"
if (Get-Command rustc -ErrorAction SilentlyContinue) {
    rustc -Vv
} else {
    Write-Output "rustc: NOT FOUND"
}
if (Get-Command cargo -ErrorAction SilentlyContinue) {
    cargo -V
    cargo clippy --version 2>&1
    rustfmt --version 2>&1
} else {
    Write-Output "cargo: NOT FOUND"
}

Write-Output "`n--- 4. Host C/C++ Compiler and Build Tools ---"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -property installationPath
    if ($vsPath) {
        Write-Output ("Visual Studio: {0}" -f $vsPath)
        $vcTools = Join-Path $vsPath "VC\Tools\MSVC"
        if (Test-Path $vcTools) {
            $latestToolset = Get-ChildItem $vcTools | Sort-Object Name -Descending | Select-Object -First 1
            $clPath = Join-Path $latestToolset.FullName "bin\Hostx64\x64\cl.exe"
            if (Test-Path $clPath) {
                Write-Output ("MSVC cl.exe  : {0}" -f $clPath)
                (& $clPath 2>&1 | Select-Object -First 1) | ForEach-Object { Write-Output ("MSVC Version : {0}" -f $_) }
            }
        }
    }
} else {
    Write-Output "Visual Studio: vswhere.exe not found"
}
if (Get-Command cmake -ErrorAction SilentlyContinue) {
    cmake --version | Select-Object -First 1
} else {
    Write-Output "cmake: NOT FOUND"
}

Write-Output "`n--- 5. CUDA Toolkit and Profilers ---"
if (Get-Command nvcc -ErrorAction SilentlyContinue) {
    nvcc --version
} else {
    Write-Output "nvcc: NOT FOUND"
}
if (Get-Command compute-sanitizer -ErrorAction SilentlyContinue) {
    compute-sanitizer --version 2>&1 | Select-Object -Last 1
} else {
    Write-Output "compute-sanitizer: NOT FOUND"
}
if (Get-Command ncu -ErrorAction SilentlyContinue) {
    ncu --version 2>&1 | Select-Object -Last 1
} else {
    Write-Output "ncu: NOT FOUND"
}
$nsys = Get-Command nsys -ErrorAction SilentlyContinue
if ($nsys) {
    & $nsys.Source --version 2>&1
} else {
    $nsysCandidate = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Systems*\target-windows-x64\nsys.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
    if ($nsysCandidate) {
        Write-Output ("nsys (not on PATH): {0}" -f $nsysCandidate.FullName)
        & $nsysCandidate.FullName --version 2>&1
    } else {
        Write-Output "nsys: NOT FOUND"
    }
}

Write-Output "`n--- 6. NVIDIA Driver and GPU (nvidia-smi) ---"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
    nvidia-smi
} else {
    Write-Output "nvidia-smi: NOT FOUND"
}

Write-Output "`n--- 7. Next Step ---"
Write-Output "Run 'cargo run -p ferrum-cli --features cuda -- doctor --json' for the CUDA Driver API manifest."
