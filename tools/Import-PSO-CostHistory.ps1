# Import measured recipe-key/score rows into the optional Hybrid history.
# This tool never touches blobs, game saves, or old Predictive sidecars.
[CmdletBinding()]
param(
    [string]$Seed,
    [string]$CacheDir
)
$ErrorActionPreference = 'Stop'
# Resolve defaults in the script body, after parameter binding.
if ([string]::IsNullOrWhiteSpace($Seed)) {
    $scriptDir = $PSScriptRoot
    if ([string]::IsNullOrWhiteSpace($scriptDir)) {
        $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    }
    if ([string]::IsNullOrWhiteSpace($scriptDir)) {
        throw 'Cannot resolve script directory. Supply -Seed explicitly.'
    }
    $Seed = Join-Path $scriptDir 'PSO-history-seed.txt'
}
if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw 'LOCALAPPDATA is unavailable. Supply -CacheDir explicitly.'
    }
    $CacheDir = Join-Path $env:LOCALAPPDATA 'jaxe\cache'
}
if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) {
    throw 'Close N_VICE and jaxe before importing the history.'
}
if (-not (Test-Path -LiteralPath $Seed -PathType Leaf)) { throw "Seed not found: $Seed" }
$dir = Join-Path $CacheDir 'pipelines'
$dst = Join-Path $dir 'opt-pso-hot-hybrid-v1.txt'
$scores = @{}
function Add-Scores([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return 0 }
    if ((Get-Item -LiteralPath $Path).Length -gt 512KB) { throw "History exceeds the 512 KiB limit: $Path" }
    $valid = 0
    foreach ($line in [IO.File]::ReadLines([IO.Path]::GetFullPath($Path))) {
        if ($line -match '^([0-9a-fA-F]{32}) ([0-9]{1,20})$') {
            $key = $Matches[1].ToLowerInvariant()
            $value = [long]0
            if ([long]::TryParse($Matches[2], [ref]$value) -and $value -gt 0) {
                $value = [Math]::Min([long]60000, $value)
                if (-not $scores.ContainsKey($key) -or $scores[$key] -lt $value) { $scores[$key] = $value }
                $valid++
            }
        }
    }
    return $valid
}
$imported = Add-Scores $Seed
if ($imported -eq 0) { throw 'Seed contains no valid history rows.' }
# Match the runtime's legacy fallback, while preserving existing Hybrid scores.
if (Test-Path -LiteralPath $dst -PathType Leaf) {
    [void](Add-Scores $dst)
} else {
    $oldMesh = Join-Path $dir 'opt-pso-hot-mesh-v1.txt'
    if (Test-Path -LiteralPath $oldMesh -PathType Leaf) {
        [void](Add-Scores $oldMesh)
    } else {
        [void](Add-Scores (Join-Path $dir 'opt-pso-hot-v1.txt'))
    }
}
$rows = @($scores.GetEnumerator() | Sort-Object -Property @{Expression='Value'; Descending=$true}, @{Expression='Key'; Descending=$false} | Select-Object -First 4096 | ForEach-Object { "$($_.Key) $($_.Value)" })
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$nonce = [Guid]::NewGuid().ToString('N')
$tmp = "$dst.tmp-$nonce"
$backup = "$dst.backup-$nonce"
try {
    [IO.File]::WriteAllLines($tmp, [string[]]$rows, [Text.Encoding]::ASCII)
    if (Test-Path -LiteralPath $dst -PathType Leaf) {
        [IO.File]::Replace($tmp, $dst, $backup)
        Write-Host "Previous Hybrid history backed up: $backup"
    } else {
        [IO.File]::Move($tmp, $dst)
    }
} finally {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue }
}
Write-Host "Imported valid rows: $imported; merged unique rows: $($rows.Count)"
Write-Host "Hybrid history: $dst"
