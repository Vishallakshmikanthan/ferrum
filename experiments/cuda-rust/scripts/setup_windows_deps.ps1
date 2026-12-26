# Provision SHA-256 verified Windows build dependencies for FERRUM Phase P09
# (Experimental NVIDIA CUDA Rust: cutile-rs v0.5.1 + cuda-oxide v0.5.0).
#
# Installs into $env:LOCALAPPDATA\ferrum-cuda-rust-deps (outside the git repo)
# and installs the pinned Rust 1.99.1 toolchain into rustup without changing the
# stable FERRUM 1.101.0 toolchain.
#
# Exact archives & SHA-256 digests match NVIDIA/cuda-rust/.github/workflows/windows.yml.

$ErrorActionPreference = "Stop"

$depsRoot = Join-Path $env:LOCALAPPDATA "ferrum-cuda-rust-deps"
$llvmDir  = Join-Path $depsRoot "llvm"
$ffiDir   = Join-Path $depsRoot "libffi"
$tmpDir   = Join-Path $depsRoot "tmp"
$sysTar   = Join-Path $env:SystemRoot "System32\tar.exe"

New-Item -ItemType Directory -Force -Path $llvmDir, "$ffiDir\lib", "$ffiDir\bin", $tmpDir | Out-Null

function Fetch-Verified {
    param(
        [string]$Url,
        [string]$Sha256,
        [string]$OutFile
    )
    if (Test-Path -LiteralPath $OutFile) {
        $existing = (Get-FileHash -Algorithm SHA256 -LiteralPath $OutFile).Hash.ToLowerInvariant()
        if ($existing -eq $Sha256.ToLowerInvariant()) {
            Write-Host "[OK] Cached archive verified: $OutFile"
            return
        }
        Remove-Item -Force -LiteralPath $OutFile
    }
    Write-Host "[DL] Fetching $Url ..."
    curl.exe -fSL --retry 3 --retry-all-errors -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $Url (exit $LASTEXITCODE)"
    }
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $OutFile).Hash.ToLowerInvariant()
    if ($actual -ne $Sha256.ToLowerInvariant()) {
        Remove-Item -Force -LiteralPath $OutFile -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for ${Url}: expected $Sha256, got $actual"
    }
    Write-Host "[OK] SHA-256 verified: $actual"
}

# 1. Prebuilt MSVC x64 libffi 3.8.2 (libffi-8.lib -> ffi.lib + libffi-8.dll)
if (-not (Test-Path -LiteralPath "$ffiDir\lib\ffi.lib") -or -not (Test-Path -LiteralPath "$ffiDir\bin\libffi-8.dll")) {
    $ffiZip = Join-Path $tmpDir "libffi-3.8.2-msvc.zip"
    $ffiTmp = Join-Path $tmpDir "libffi-extract"
    Fetch-Verified `
        -Url "https://github.com/libffi/libffi/releases/download/v3.8.2/libffi-3.8.2-x86-64bit-msvc-binaries.zip" `
        -Sha256 "1c1e4f611ea669209d40572188a46f08b176b0197f131f8e1461b85246b92016" `
        -OutFile $ffiZip
    if (Test-Path -LiteralPath $ffiTmp) { Remove-Item -Recurse -Force -LiteralPath $ffiTmp }
    Expand-Archive -LiteralPath $ffiZip -DestinationPath $ffiTmp -Force
    Copy-Item -LiteralPath "$ffiTmp\libffi-8.lib" -Destination "$ffiDir\lib\libffi-8.lib" -Force
    Copy-Item -LiteralPath "$ffiTmp\libffi-8.lib" -Destination "$ffiDir\lib\ffi.lib" -Force
    Copy-Item -LiteralPath "$ffiTmp\libffi-8.dll" -Destination "$ffiDir\bin\libffi-8.dll" -Force
    Remove-Item -Recurse -Force -LiteralPath $ffiZip, $ffiTmp
    Write-Host "[OK] Provisioned libffi 3.8.2 in $ffiDir"
} else {
    Write-Host "[OK] libffi 3.8.2 already provisioned in $ffiDir"
}

# 2. Official LLVM 23.1.6 Windows x64 MSVC (clang, libclang.dll, llc.exe, opt.exe, lld-link.exe)
if (-not (Test-Path -LiteralPath "$llvmDir\bin\libclang.dll") -or -not (Test-Path -LiteralPath "$llvmDir\bin\llc.exe")) {
    $llvmZst = Join-Path $tmpDir "clang-llvm-23.1.6-win64.tar.zst"
    Fetch-Verified `
        -Url "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.6/clang%2Bllvm-23.1.6-x86_64-pc-windows-msvc.tar.zst" `
        -Sha256 "7623f582089983c1cb51030cf1996514b19464e5669099571b399e8543770155" `
        -OutFile $llvmZst
    $llvmTar = Join-Path $tmpDir "clang-llvm-23.1.6-win64.tar"
    Write-Host "[EXT] Decompressing LLVM 23.1.6 (requires zstd --long=31 windowLog)..."
    if (Get-Command zstd.exe -ErrorAction SilentlyContinue) {
        zstd.exe -d --long=31 $llvmZst -o $llvmTar
    } elseif (Test-Path "C:\Python314\python.exe") {
        & "C:\Python314\python.exe" -c "import sys, shutil; from compression import zstd; opts={zstd.DecompressionParameter.window_log_max: 31}; fin=zstd.open(sys.argv[1],'rb',options=opts); fout=open(sys.argv[2],'wb'); shutil.copyfileobj(fin,fout,4*1024*1024); fin.close(); fout.close()" $llvmZst $llvmTar
    } else {
        throw "zstd.exe (with --long=31) or Python 3.14+ (compression.zstd) is required to decompress LLVM 23.1.6"
    }
    if ($LASTEXITCODE -ne 0) {
        throw "zstd decompression failed for LLVM archive (exit $LASTEXITCODE)"
    }
    Write-Host "[EXT] Extracting LLVM 23.1.6 tar..."
    & $sysTar -xf $llvmTar -C $llvmDir --strip-components=1
    if ($LASTEXITCODE -ne 0) {
        throw "tar extraction failed for LLVM archive (exit $LASTEXITCODE)"
    }
    Remove-Item -Force -LiteralPath $llvmZst, $llvmTar -ErrorAction SilentlyContinue
    Write-Host "[OK] Provisioned LLVM 23.1.6 in $llvmDir"
} else {
    Write-Host "[OK] LLVM 23.1.6 already provisioned in $llvmDir"
}

Remove-Item -Recurse -Force -LiteralPath $tmpDir -ErrorAction SilentlyContinue

# 3. Install pinned Rust 1.99.1 toolchain required by cuda-oxide v0.5.0
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
Write-Host "[RUST] Ensuring Rust 1.99.1 with rust-src, rustc-dev, llvm-tools, clippy, rustfmt..."
rustup toolchain install 1.99.1 --profile minimal --component rust-src,rustc-dev,llvm-tools,clippy,rustfmt
if ($LASTEXITCODE -ne 0) {
    throw "rustup toolchain install 1.99.1 failed (exit $LASTEXITCODE)"
}

Write-Host "[DONE] All P09 Windows dependencies provisioned successfully."
