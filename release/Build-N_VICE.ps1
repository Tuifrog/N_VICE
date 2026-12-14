# Build helper for the development source snapshot. Does not download dependencies
# except for Cargo's normal dependency/toolchain resolution.
param([switch]$ValidateMemory)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) {
    throw 'Close N_VICE and jaxe before building into the release directory.'
}
$previousValidation = $env:N_VICE_REQUIRE_VALIDATOR
$previousKernels = $env:N_VICE_TEST_KERNELS
Push-Location -LiteralPath $Root
try {
    $targetRoot = if ($env:CARGO_TARGET_DIR) {
        [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:CARGO_TARGET_DIR))
    } else { Join-Path $Root 'target' }
    if ($ValidateMemory) {
        $env:N_VICE_REQUIRE_VALIDATOR = '1'
        $env:N_VICE_TEST_KERNELS = (New-Item -ItemType Directory -Path (Join-Path $targetRoot ('nte2-probe-' + [Guid]::NewGuid().ToString('N')))).FullName
    }
    # Validate timing policy/patch code as well as shader and GPU crates.
    cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-loader -p jaxe-shader -p jaxe-gpu --lib
    if ($LASTEXITCODE -ne 0) { throw "Loader, translator or GPU tests failed: $LASTEXITCODE" }
    if ($ValidateMemory) {
        cargo run --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --example nte2-readback -- $env:N_VICE_TEST_KERNELS
        if ($LASTEXITCODE -ne 0) { throw "GPU readback failed: $LASTEXITCODE" }
    }
    cargo build --locked --release --target x86_64-pc-windows-msvc -p jaxe --bin N_VICE
    if ($LASTEXITCODE -ne 0) { throw "Cargo failed: $LASTEXITCODE" }
    $built = Join-Path $targetRoot 'x86_64-pc-windows-msvc\release\N_VICE.exe'
    if (-not (Test-Path -LiteralPath $built -PathType Leaf)) { throw "Missing executable: $built" }
    $bin = Join-Path $PSScriptRoot 'bin'
    New-Item -ItemType Directory -Path $bin -Force | Out-Null
    $oldPath = $env:PATH
    try {
        $env:PATH = "$bin;$oldPath"
        $probe = @(& $built opt-version)
        $probeExit = $LASTEXITCODE
    } finally {
        $env:PATH = $oldPath
    }
    if ($probeExit -ne 0 -or $probe -notcontains 'JAXE_OPT_VERSION=0.6.0-preview.76.2') {
        throw "Unexpected build identity: $probe"
    }
    # Prefer shader outputs compiled from this source tree over the bundled snapshot.
    $shaderSrc = Join-Path $Root 'target\shader-replace'
    $shaderDst = Join-Path $bin 'shader-replace'
    if (-not (Test-Path -LiteralPath $shaderSrc -PathType Container)) {
        throw "Missing compiled shader directory: $shaderSrc"
    }
    New-Item -ItemType Directory -Path $shaderDst -Force | Out-Null
    $shaderFiles = @(Get-ChildItem -LiteralPath $shaderSrc -File | Where-Object { $_.Extension -in '.dxil','.views','.interface' })
    if ($shaderFiles.Count -eq 0) { throw "No compiled shader files in $shaderSrc" }
    foreach ($shader in $shaderFiles) {
        Copy-Item -LiteralPath $shader.FullName -Destination (Join-Path $shaderDst $shader.Name) -Force
    }
    Copy-Item -LiteralPath $built -Destination (Join-Path $bin 'N_VICE.exe') -Force
    Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $bin 'N_VICE.exe')
} finally {
    if ($ValidateMemory) {
        $env:N_VICE_REQUIRE_VALIDATOR = $previousValidation
        $env:N_VICE_TEST_KERNELS = $previousKernels
    }
    Pop-Location
}
