# Initializes MSVC x64 if needed. DXC from a Windows SDK or explicit -Dxc.
param([ValidateRange(8,128)][int]$Count=32,[ValidateRange(1,5)][int]$Repeats=2,[ValidateRange(0,32)][int]$Adapter=0,[string]$Dxc='dxc.exe')
$ErrorActionPreference='Stop'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $install = $null
    if (Test-Path -LiteralPath $vswhere) {
        $install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
    }
    if (-not $install) { $install = Join-Path $env:ProgramFiles 'Microsoft Visual Studio\18\Community' }
    $launch = Join-Path $install 'Common7\Tools\Launch-VsDevShell.ps1'
    if (-not (Test-Path -LiteralPath $launch)) { throw 'MSVC not found. Install the C++ desktop workload or open x64 Developer PowerShell.' }
    & $launch -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
$cl=(Get-Command cl.exe -ErrorAction Stop).Source
if ($Dxc -eq 'dxc.exe' -and -not (Get-Command dxc.exe -ErrorAction SilentlyContinue)) {
    $sdk = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    if (Test-Path -LiteralPath $sdk) {
        $candidate = Get-ChildItem -LiteralPath $sdk -Filter dxc.exe -Recurse -File | Where-Object { $_.Directory.Name -eq 'x64' } | Sort-Object FullName -Descending | Select-Object -First 1
        if ($candidate) { $env:PATH = "$($candidate.DirectoryName);$env:PATH" }
    }
}
$dxcPath=(Get-Command $Dxc -ErrorAction Stop).Source
$root=Join-Path $here ('mesh-library-probe-'+(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $root | Out-Null
Push-Location $root
try {
    $exe=Join-Path $root 'mesh_library_probe.exe'
    & $cl /nologo /std:c++20 /EHsc /O2 /W4 (Join-Path $here 'mesh_library_probe.cpp') "/Fe:$exe" /link d3d12.lib dxgi.lib
    if($LASTEXITCODE -ne 0){throw 'C++ probe build failed'}
    $shader=Join-Path $here 'mesh_probe.hlsl'
    & $dxcPath -T ps_6_5 -E pixel_main -O3 -Fo (Join-Path $root 'pixel.dxil') $shader
    if($LASTEXITCODE -ne 0){throw 'DXC pixel build failed'}
    for($i=0;$i -lt $Count;$i++){
        $work=@(16,64,128,256)[$i%4]
        & $dxcPath -T ms_6_5 -E mesh_main -O3 -D "VARIANT=$($i+1)" -D "WORK=$work" -Fo (Join-Path $root "$i.dxil") $shader
        if($LASTEXITCODE -ne 0){throw "DXC mesh build failed at $i"}
    }
    & $exe seed $Count $Adapter $root (Join-Path $root 'seed.csv')
    if($LASTEXITCODE -ne 0){throw "Seed failed. Results: $root"}
    $summary=@()
    for($r=1;$r -le $Repeats;$r++){
        $modes=if($r%2){@('library','cached','uncached')}else{@('uncached','cached','library')}
        foreach($mode in $modes){
            $csv=Join-Path $root "r$r-$mode.csv"
            & $exe $mode $Count $Adapter $root $csv
            $exit=$LASTEXITCODE
            if($exit -ne 0 -and $exit -ne 2){throw "Probe failed. Results: $root"}
            $rows=@(Import-Csv -LiteralPath $csv)
            $ok=@($rows | Where-Object {[uint64]$_.hresult -lt 2147483648})
            $times=@($ok | ForEach-Object {[long]$_.driver_us} | Sort-Object)
            $p50=$null;$p95=$null;$max=$null
            if($times.Count){$p50=$times[[int][math]::Ceiling($times.Count*0.5)-1];$p95=$times[[int][math]::Ceiling($times.Count*0.95)-1];$max=$times[-1]}
            $summary += [pscustomobject]@{repeat=$r;mode=$mode;count=$rows.Count;failed=$rows.Count-$ok.Count;p50_us=$p50;p95_us=$p95;max_us=$max;library_open_us=$rows[0].library_open_us}
            $summary | Export-Csv -LiteralPath (Join-Path $root 'summary.csv') -Encoding UTF8 -NoTypeInformation
        }
    }
    $summary | Format-Table -AutoSize
    Write-Host "Results: $root"
} finally { Pop-Location }
