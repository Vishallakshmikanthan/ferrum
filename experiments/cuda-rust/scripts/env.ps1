# Dot-source this script before building or running FERRUM P09 CUDA Rust experiments:
#   . .\experiments\cuda-rust\scripts\env.ps1

$depsRoot = Join-Path $env:LOCALAPPDATA "ferrum-cuda-rust-deps"
$llvmBin  = Join-Path $depsRoot "llvm\bin"
$ffiLib   = Join-Path $depsRoot "libffi\lib"
$ffiBin   = Join-Path $depsRoot "libffi\bin"

# Locate CUDA 13.5 toolkit (or fallback to $env:CUDA_PATH)
$cudaDir = if ($env:CUDA_PATH -and (Test-Path -LiteralPath $env:CUDA_PATH)) {
    $env:CUDA_PATH
} else {
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
}

# Locate MSVC & Windows 10/11 SDK headers/libs so bindgen (libclang) and lld-link work
# from any regular PowerShell without needing Developer PowerShell.
$msvcRoot = Get-ChildItem "C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
$sdkVer   = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\Include\*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty Name
$sdkInc   = if ($sdkVer) { "C:\Program Files (x86)\Windows Kits\10\Include\$sdkVer" } else { $null }
$sdkLib   = if ($sdkVer) { "C:\Program Files (x86)\Windows Kits\10\Lib\$sdkVer" } else { $null }

$incEntries = @("$cudaDir\include")
if ($msvcRoot) { $incEntries += "$msvcRoot\include" }
if ($sdkInc) {
    $incEntries += @("$sdkInc\ucrt", "$sdkInc\shared", "$sdkInc\um", "$sdkInc\winrt")
}
$incEntries = $incEntries | Where-Object { Test-Path -LiteralPath $_ }

$libEntries = @($ffiLib, "$cudaDir\lib\x64")
if ($msvcRoot) { $libEntries += "$msvcRoot\lib\x64" }
if ($sdkLib) { $libEntries += @("$sdkLib\ucrt\x64", "$sdkLib\um\x64") }
$libEntries = $libEntries | Where-Object { Test-Path -LiteralPath $_ }

$env:CUDA_PATH = $cudaDir
$env:CUDA_HOME = $cudaDir
$env:CUDA_TOOLKIT_PATH = $cudaDir
$env:LIBCLANG_PATH = $llvmBin
$env:CUDA_OXIDE_LLC = Join-Path $llvmBin "llc.exe"
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = Join-Path $llvmBin "lld-link.exe"
$env:LIBFFI_LIB_DIR = $ffiLib
$env:LIBFFI_BIN_DIR = $ffiBin
$env:INCLUDE = ($incEntries -join ";") + $(if ($env:INCLUDE) { ";$env:INCLUDE" } else { "" })
$env:LIB = ($libEntries -join ";") + $(if ($env:LIB) { ";$env:LIB" } else { "" })

# Pass MSVC + Windows SDK include directories explicitly to libclang/bindgen
$clangIncArgs = ($incEntries | ForEach-Object { "-isystem `"$_`"" }) -join " "
$env:BINDGEN_EXTRA_CLANG_ARGS = $clangIncArgs

$pathEntries = @(
    "$env:USERPROFILE\.cargo\bin",
    "$env:USERPROFILE\.elan\bin",
    "$cudaDir\bin\x64",
    "$cudaDir\bin",
    "$cudaDir\nvvm\bin\x64",
    "$cudaDir\nvvm\bin",
    $llvmBin,
    $ffiBin
)
if ($msvcRoot -and (Test-Path "$msvcRoot\bin\Hostx64\x64")) {
    $pathEntries += "$msvcRoot\bin\Hostx64\x64"
}
$env:PATH = (($pathEntries | Where-Object { Test-Path -LiteralPath $_ }) -join ";") + ";" + $env:PATH
