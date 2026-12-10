# Run from Developer PowerShell for VS (x64). Creates a fresh isolated synthetic dataset.
param([ValidateRange(8,1024)][int]$Count=128,
      [ValidateRange(1,5)][int]$Repeats=2,
      [ValidateRange(0,32)][int]$Adapter=0)
$ErrorActionPreference='Stop'
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw 'Open Developer PowerShell for VS (x64), then run this script again.' }
$root = Join-Path $PSScriptRoot ('pso-probe-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $root | Out-Null
$exe = Join-Path $root 'pso_probe.exe'
Push-Location $root
try {
    & cl.exe /nologo /std:c++20 /EHsc /O2 /W4 (Join-Path $PSScriptRoot 'pso_probe.cpp') "/Fe:$exe" /link d3d12.lib dxgi.lib d3dcompiler.lib
    if ($LASTEXITCODE -ne 0) { throw "Probe build failed: $LASTEXITCODE" }
    $blobs = Join-Path $root 'blobs'
    & $exe seed $Count 1 $Adapter $blobs (Join-Path $root 'seed.csv')
    if ($LASTEXITCODE -ne 0) { throw "Seed failed: $LASTEXITCODE" }
    $summary = @()
    for ($r=1; $r -le $Repeats; $r++) {
        $levels = if ($r % 2 -eq 1) { @(1,2,4,8) } else { @(8,4,2,1) }
        $modes = if ($r % 2 -eq 1) { @('cached','uncached') } else { @('uncached','cached') }
        foreach ($n in $levels) { foreach ($mode in $modes) {
            $csv = Join-Path $root "r$r-$mode-$n.csv"
            & $exe $mode $Count $n $Adapter $blobs $csv
            $exit = $LASTEXITCODE
            if ($exit -ne 0 -and $exit -ne 2) { throw "Probe failed: $exit. Results retained at $root" }
            $rows = @(Import-Csv -LiteralPath $csv)
            $ok = @($rows | Where-Object { [uint64]$_.hresult -lt 2147483648 })
            $times = @($ok | ForEach-Object { [long]$_.driver_us } | Sort-Object)
            $p50 = $null; $p95 = $null; $p99 = $null; $max = $null
            if ($times.Count) {
                $p50 = $times[[int][math]::Ceiling($times.Count*0.5)-1]
                $p95 = $times[[int][math]::Ceiling($times.Count*0.95)-1]
                $p99 = $times[[int][math]::Ceiling($times.Count*0.99)-1]
                $max = $times[-1]
            }
            $summary += [pscustomobject]@{ repeat=$r; mode=$mode; workers=$n; adapter=$Adapter; count=$rows.Count; failed=($rows.Count-$ok.Count); wall_us=$rows[0].wall_us; p50_us=$p50; p95_us=$p95; p99_us=$p99; max_us=$max }
            $summary | Export-Csv -LiteralPath (Join-Path $root 'summary.csv') -NoTypeInformation -Encoding UTF8
        }}
    }
    $summary | Format-Table -AutoSize
    Write-Host "Results: $root"
} finally { Pop-Location }
