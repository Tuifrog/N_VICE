# jaxe launcher: picks a profile (High end or Low end), writes the game's settings, runs the game.
# Settings live in jaxe.ini beside this file; every run writes logs\run-<time>.log and logs\settings-<time>.txt.
param([switch]$NoGui)
$ErrorActionPreference = 'Stop'
# The .cmd starts PowerShell in a visible console with -NoExit, so that if anything fails before the
# window opens the error stays on screen. Once this script runs, hide that console.
Add-Type -Namespace jaxeLauncher -Name Con -MemberDefinition '[DllImport("kernel32.dll")] public static extern System.IntPtr GetConsoleWindow(); [DllImport("user32.dll")] public static extern bool ShowWindow(System.IntPtr h, int c);'
if (-not $NoGui) { [void][jaxeLauncher.Con]::ShowWindow([jaxeLauncher.Con]::GetConsoleWindow(), 0) }
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$Root = $PSScriptRoot
$Bin = Join-Path $Root 'bin'
$Exe = Join-Path $Bin 'N_VICE.exe'
$OptLauncherVersion = '0.6.0-preview.76.2'
$OptVersionUiRevision = '3.2'
$Ini = Join-Path $Root 'jaxe.ini'

# The title's executable and title ID come from the game folder's own MicrosoftGame.Config, so any title
# folder the player picks works; nothing title-specific is written here.
function Read-TitleInfo($dir) {
    $cfg = if ($dir) { Join-Path $dir 'MicrosoftGame.Config' } else { $null }
    if (-not $cfg -or -not (Test-Path -LiteralPath $cfg)) { return $null }
    $text = Get-Content -LiteralPath $cfg -Raw
    $exe = [regex]::Match($text, '<Executable\s+Name="([^"]+)"').Groups[1].Value
    $id = [regex]::Match($text, '<TitleId>\s*([0-9A-Fa-f]+)\s*</TitleId>').Groups[1].Value
    if (-not $exe) { return $null }
    [pscustomobject]@{ Exe = $exe; TitleId = $id.ToUpper() }
}
$GameExeName = ''
$TitleId = ''
function Set-Title($dir) {
    $t = Read-TitleInfo $dir
    if ($t) { $script:GameExeName = $t.Exe; $script:TitleId = $t.TitleId }
    [bool]$t
}
$Version = if (Test-Path "$Root\version.txt") { (Get-Content "$Root\version.txt" -Raw).Trim() } else { '' }
function Show-Msg($text, $buttons = 'OK', $icon = 'Information') { [Windows.Forms.MessageBox]::Show($text, 'N_VICE', $buttons, $icon) }

# OPT version UI: inspect the exact runtime selected by this launcher.
# Bound temporary storage for large executables. Keep the previous suffix
# so a marker spanning the two chunks is still recognized.
function Test-OptVersionMarker([string]$Path) {
    $marker = 'JAXE_OPT_VERSION='
    $overlap = $marker.Length - 1
    $buffer = [byte[]]::new(32768 + $overlap)
    $stream = [IO.File]::OpenRead($Path)
    try {
        $carry = 0
        while (($n = $stream.Read($buffer, $carry, 32768)) -gt 0) {
            $length = $carry + $n
            $part = [Text.Encoding]::ASCII.GetString($buffer, 0, $length)
            if ($part.Contains($marker)) { return $true }
            $carry = [Math]::Min($overlap, $length)
            [Array]::Copy($buffer, $length - $carry, $buffer, 0, $carry)
        }
        return $false
    } finally {
        $stream.Dispose()
    }
}

# Never infer the core version from version.txt or the launcher's own version.
function Get-OptRuntimeIdentity {
    $r = [pscustomobject]@{ Path = $Exe; Version = ''; Hash = ''; Status = 'Not verified'; Detail = ''; Pending = $false }
    $r.Pending = Test-Path -LiteralPath "$Exe.new" -PathType Leaf
    if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
        $r.Status = 'Missing'; $r.Detail = 'Selected runtime file does not exist.'; return $r
    }
    $probe = $null
    try {
        $r.Path = (Get-Item -LiteralPath $Exe).FullName
        $r.Hash = (Get-FileHash -LiteralPath $r.Path -Algorithm SHA256).Hash
        if (-not (Test-OptVersionMarker $r.Path)) {
            $r.Status = 'Unknown'; $r.Detail = 'Version command marker not found (legacy or different build).'; return $r
        }
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $r.Path
        $psi.Arguments = 'opt-version'
        $psi.WorkingDirectory = $Root
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $probe = New-Object System.Diagnostics.Process
        $probe.StartInfo = $psi
        if (-not $probe.Start()) { throw 'Version probe could not start.' }
        $outTask = $probe.StandardOutput.ReadToEndAsync()
        $errTask = $probe.StandardError.ReadToEndAsync()
        if (-not $probe.WaitForExit(3000)) {
            try { $probe.Kill() } catch { }
            $r.Status = 'Unknown'; $r.Detail = 'Version probe timed out.'; return $r
        }
        if (-not ($outTask.Wait(500) -and $errTask.Wait(500))) {
            $r.Status = 'Unknown'; $r.Detail = 'Version output was not completed.'; return $r
        }
        $match = [regex]::Match($outTask.Result, '(?m)^JAXE_OPT_VERSION=(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)\r?$')
        if ($probe.ExitCode -ne 0 -or -not $match.Success) {
            $r.Status = 'Unknown'; $r.Detail = "Version command did not return a valid version (exit $($probe.ExitCode))."; return $r
        }
        if ((Get-FileHash -LiteralPath $r.Path -Algorithm SHA256).Hash -ne $r.Hash) {
            $r.Status = 'Unknown'; $r.Detail = 'Runtime changed during verification. Refresh version info.'; return $r
        }
        $r.Version = $match.Groups[1].Value
        $r.Status = if ($r.Version -eq $OptLauncherVersion) { 'Match' } else { 'Mismatch' }
        $r.Detail = if ($r.Status -eq 'Match') { 'Launcher and selected runtime report the same OPT version.' } else { 'Launcher and selected runtime report different OPT versions.' }
    } catch {
        $r.Status = 'Unknown'; $r.Detail = $_.Exception.Message
    } finally {
        if ($null -ne $probe) { $probe.Dispose() }
    }
    return $r
}

function Refresh-OptIdentity {
    $script:optIdentity = Get-OptRuntimeIdentity
    $r = $script:optIdentity
    $core = if ($r.Version) { $r.Version } else { $r.Status }
    $suffix = if ($r.Pending) { ' / pending' } elseif ($r.Status -eq 'Match') { ' / OK' } elseif ($r.Status -eq 'Mismatch') { ' / mismatch' } else { '' }
    $optCoreLabel.Text = "Core $core$suffix"
    $optCoreLabel.ForeColor = if ($r.Status -eq 'Match' -and -not $r.Pending) { $Green } else { $Amber }
    $f.Text = "N_VICE | Vice Premium 3.0 | Core $core$suffix"
}
function Show-OptIdentity {
    Refresh-OptIdentity
    $r = $script:optIdentity
    $core = if ($r.Version) { $r.Version } else { 'Not verified' }
    $release = if ($Version) { $Version } else { 'Unknown' }
    $pending = if ($r.Pending) { 'YES (selected runtime may change on next start; refresh afterward)' } else { 'No' }
    $details = "Launcher: $OptLauncherVersion (UI $OptVersionUiRevision)`r`nCore: $core`r`nStatus: $($r.Status)`r`nRelease metadata: $release`r`nPending replacement: $pending`r`n`r`nSelected executable:`r`n$($r.Path)`r`n`r`nSHA-256:`r`n$($r.Hash)`r`n`r`n$($r.Detail)"
    $answer = Show-Msg "$details`r`n`r`nCopy version information to clipboard?" 'YesNo' $(if ($r.Status -eq 'Match' -and -not $r.Pending) { 'Information' } else { 'Warning' })
    if ($answer -eq [Windows.Forms.DialogResult]::Yes) { [Windows.Forms.Clipboard]::SetText($details) }
}


function Get-Hardware {
    $gpus = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'AMD|Radeon|NVIDIA|GeForce|Intel.*Arc' -and $_.Name -notmatch 'Graphics$' })
    if (-not $gpus) { $gpus = @(Get-CimInstance Win32_VideoController) }
    $gpu = $gpus | Select-Object -First 1
    $name = $gpu.Name
    # Real VRAM size: Win32_VideoController caps at 4 GB, the driver key has the 64-bit value.
    $vram = 0
    Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}' -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
        $v = $p.'HardwareInformation.qwMemorySize'
        if ($p.DriverDesc -eq $name -and $v -and [uint64]$v -gt $vram) { $vram = [uint64]$v }
    }
    if (-not $vram -and $gpu.AdapterRAM) { $vram = [uint64]$gpu.AdapterRAM }
    $gen = switch -Regex ($name) {
        'RX\s*9\d{3}' { 'RDNA4' } 'RX\s*7\d{3}' { 'RDNA3' } 'RX\s*6\d{3}' { 'RDNA2' } 'Radeon\s*(8\d{2}0S|8\d0M)' { 'RDNA3.5' } default { 'Other' }
    }
    [pscustomobject]@{
        Gpu = $name; Gen = $gen
        VramGB = [math]::Round($vram / 1GB)
        RamGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
        Threads = [Environment]::ProcessorCount
        Cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
    }
}

$Defaults = [ordered]@{
    LauncherTheme = 'Ocean Drive'; GameDir = ''; Profile = 'Auto'; Console = 'Profile'; Resolution = 'Profile'; Upscaler = 'Profile'; UpscaleQuality = 'Profile'
    FrameRate = 'Profile'; FrameGen = 'Off'; AntiLag = 'Off'; CrashFix = 'Auto'; Compile = 'Complete'; MemoryMode = 'Hybrid'; HybridCostHistory = 'On'; PsoBackgroundLimit = 'Adaptive'; PsoScheduling = 'Adaptive'; DriverPsoLimit = '2'; LegacyPsoCache = 'On'; PsoHotLimit = '512'; PsoHistoryRev = '1'; MeshCostHistory = 'On'; TextureCache = 'Intelligent'; RootReuse = 'On'; MetadataCache = 'On'; MeshLibrary = 'On'; NativeMemoryProfile = 'On'; VramBudget = 'Automatic'; GpuAllocator = 'Adaptive'; AliasPolicy = 'Buffers only'; EarlyBlobSkip = 'On'; StagingRetention = 'Adaptive'; StorageProfile = 'Original'; TextureReadAhead = 'Auto'; ModMenu = 'Off'; Window = 'Borderless'; CaptionStyle = 'Native theme'
    Controls = 'Auto'; Overlay = 'Off'; Intro = 'Skip'; Ultrawide = 'Off'; Prompts = 'Auto'; FirstPerson = 'Off'; RayTracing = 'Profile'; CrashData = 'Off'; GpuTimings = 'Off'; PreciseFrameWait = 'Off'; Extra = ''; Shortcut = ''; CacheDir = ''; SmoothOnce = ''
    D_texture_detail = 'Profile'; D_texture_streaming_quality = 'Profile'; D_lod_scale = 'Profile'; D_grass_lod = 'Profile'; D_small_cull_threshold = 'Profile'; D_directional_shadow_quality = 'Profile'; D_reflection_quality = 'Profile'; D_global_illumination_quality = 'Profile'; D_volumetrics_quality = 'Profile'; D_particle_quality = 'Profile'; D_hair_gpu_memory_budget = 'Profile'; D_rt_directional_shadows = 'Profile'; D_rt_dynamic_shadows = 'Profile'; D_motion_blur = 'Profile'; D_upscaler_sharpening = 'Profile'
}

# Shader and pipeline cache: one shared folder for every jaxe install and version (%LOCALAPPDATA%\jaxe\cache, where
# most Windows programs keep caches). Entries are named by a hash of the translator that made them, so versions
# share what did not change and never read another's. An install's old cache\ moves there once; a shipped
# cache-pack\ (the release's precompiled shaders and pipeline lists) is merged in once per version.
$Cache = Join-Path $env:LOCALAPPDATA 'jaxe\cache'
# Copies missing cache entries without removing the source or overwriting the destination.
function Merge-Tree($from, $to, $move) {
    $src = [IO.Path]::GetFullPath($from).TrimEnd('\')
    $dst = [IO.Path]::GetFullPath($to).TrimEnd('\')
    if ($src -ieq $dst) { return $true }
    if ($dst.StartsWith($src + '\', [StringComparison]::OrdinalIgnoreCase) -or $src.StartsWith($dst + '\', [StringComparison]::OrdinalIgnoreCase)) {
        Write-Warning 'Nested cache paths are not safe to merge.'; return $false
    }
    # A cache migration is a copy, never a recursive deletion. Destination
    # entries win; the source is kept until the user confirms it is redundant.
    New-Item -ItemType Directory -Force $to -ErrorAction Stop | Out-Null
    $p = Start-Process robocopy -ArgumentList "`"$from`"", "`"$to`"", '/E', '/XC', '/XN', '/XO', '/XJ', '/MT:8', '/R:1', '/W:1', '/NFL', '/NDL' -PassThru -Wait
    return ($p.ExitCode -lt 8)
}
function Initialize-Cache {
    New-Item -ItemType Directory -Force $Cache | Out-Null
    $old = Join-Path $Root 'cache'
    # An install in %LOCALAPPDATA%\jaxe has the shared cache as its own cache folder: moving it into itself
    # deleted the whole cache at every start (minutes of compiling, nothing kept).
    $isShared = [IO.Path]::GetFullPath($old).TrimEnd('\') -ieq [IO.Path]::GetFullPath($Cache).TrimEnd('\')
    $importHash = [Security.Cryptography.SHA256]::Create()
    try { $importId = ([BitConverter]::ToString($importHash.ComputeHash([Text.Encoding]::UTF8.GetBytes([IO.Path]::GetFullPath($old).ToLowerInvariant())))).Replace('-', '') }
    finally { $importHash.Dispose() }
    $importStamp = Join-Path $Cache "opt-import-$importId.txt"
    if (-not $isShared -and (Test-Path -LiteralPath $old) -and -not (Test-Path -LiteralPath $importStamp)) {
        if ($f) { $f.Hide() }
        try {
            if (Merge-Tree $old $Cache $false) { Set-Content -LiteralPath $importStamp (Get-Date -Format s) }
        } finally { if ($f) { $f.Show() } }
    }
    $pack = Join-Path $Root 'cache-pack'
    $stamp = Join-Path $Cache "pack-merged-$Version.txt"
    if ((Test-Path -LiteralPath $pack) -and -not (Test-Path -LiteralPath $stamp)) {
        if ($f) { $f.Hide() }
        if (Merge-Tree $pack $Cache $false) { Set-Content -LiteralPath $stamp (Get-Date -Format s) }
        if ($f) { $f.Show() }
    }
}
# A Preview 17 opt-in mask must not create a needless new cache namespace.
# Preserve all other advanced overrides (including explicit differential masks).
function Remove-RetiredWaveMask([string]$extra) {
    return (($extra -split ';' | Where-Object { $_.Trim() -notmatch '^JAXE_SHADER_OPT=(?:\s*511|\s*0x0*1ff)\s*$' }) -join ';')
}
function Load-Settings {
    $s = [ordered]@{}; foreach ($k in $Defaults.Keys) { $s[$k] = $Defaults[$k] }
    if (Test-Path -LiteralPath $Ini) { Get-Content -LiteralPath $Ini | Where-Object { $_ -match '^(\w+)=(.*)$' } | ForEach-Object { if ($s.Contains($Matches[1])) { $s[$Matches[1]] = $Matches[2] } } }
    if (-not $s.GameDir) {
        foreach ($d in @((Split-Path $Root), $Root)) { if (Read-TitleInfo $d) { $s.GameDir = $d; break } }
    }
    [void](Set-Title $s.GameDir)
    # Preview 15: consolidated runtime policy. Retired modes cannot be restored by a saved INI.
    $s.MemoryMode = 'Hybrid'
    $s.PsoScheduling = 'Adaptive'
    $s.PsoBackgroundLimit = 'Adaptive'
    foreach ($key in @('LegacyPsoCache','HybridCostHistory','MeshCostHistory','MetadataCache','MeshLibrary','RootReuse','EarlyBlobSkip')) { $s[$key] = 'On' }
    if ($s.DriverPsoLimit -notin @('Auto','1','2','4')) { $s.DriverPsoLimit = '2' }
    if ($s.PsoHistoryRev -ne '2') {
        if ($s.PsoHotLimit -eq '256') { $s.PsoHotLimit = '512' }
        $s.PsoHistoryRev = '2'
    }
    if ($s.PsoHotLimit -notin @('128','256','512')) { $s.PsoHotLimit = '512' }
    if ($s.NativeMemoryProfile -notin @('On','Off')) { $s.NativeMemoryProfile = 'On' }
    # The old synthetic budget was not a physical VRAM limit. Require an explicit opt-in again.
    $s.VramBudget = 'Automatic' # Session-only diagnostic opt-in, never restored from INI.
    if ($s.GpuTimings -notin @('On','Off')) { $s.GpuTimings = 'Off' }
    $s.Extra = Remove-RetiredWaveMask $s.Extra
    if ($s.CaptionStyle -notin @('Native theme','Original')) { $s.CaptionStyle = 'Native theme' }
    if ($s.GpuAllocator -notin @('Original','Adaptive')) { $s.GpuAllocator = 'Adaptive' }
    if ($s.AliasPolicy -notin @('Safe (Off)','Buffers only')) { $s.AliasPolicy = 'Buffers only' }
    if ($s.TextureCache -notin @('Intelligent','Auto','512 MiB','1024 MiB')) { $s.TextureCache = 'Intelligent' }
    if ($s.LauncherTheme -notin @('Ocean Drive','Midnight','AMOLED')) { $s.LauncherTheme = 'Ocean Drive' }
    # Keep the existing compile preference; new installations default to Complete.
    if (-not $s.SmoothOnce) { $s.SmoothOnce = '1' }
    $s
}
function Save-Settings($s) { $s.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" } | Set-Content $Ini -Encoding UTF8 }

# The game's own graphics settings each profile writes into data\<title id>\settings.ini (`default`: the title's
# own value). High end: the title's own Series X settings, ray tracing included: the picture of the reference run.
# Low end: what lowered memory and GPU time on 8 GB cards / 16 GB RAM (world detail 0.5 was +2.4 fps with clean
# ground; small objects culled sooner; lower-cost shadows, volumetrics, reflections, particles and hair).
$GameKeys = 'texture_detail', 'lod_scale', 'grass_lod', 'small_cull_threshold', 'volumetrics_quality', 'directional_shadow_quality',
    'reflection_quality', 'particle_quality', 'hair_gpu_memory_budget', 'texture_streaming_quality',
    'rt_directional_shadows', 'rt_local_shadows', 'rt_lod_light_shadows', 'rt_dynamic_shadows', 'bvh_quality', 'global_illumination_quality',
    'motion_blur', 'upscaler_sharpening', 'taa'
$LowGame = @{
    texture_detail = '1 level down'; lod_scale = '0.5'; grass_lod = '0.25'; small_cull_threshold = '2'
    volumetrics_quality = 'low'; directional_shadow_quality = 'low'; reflection_quality = 'low'; particle_quality = 'low'
    hair_gpu_memory_budget = 'low'; texture_streaming_quality = 'low'
    # Global illumination medium: at low the bounce lighting flickered (testers: zero flicker at medium).
    global_illumination_quality = 'medium'
    # Ray-traced shadows stay as the game's: with those of moving things and far lights off, the fallback shadows
    # flickered on bridges and overpasses with the camera still (still-camera test, under 1 fps difference).
}

# Auto: Low end below 12 GB of video memory or 24 GB of RAM.
function Get-Profile($hw, $s) {
    if ($s.Profile -ne 'Auto') { return $s.Profile }
    if ($hw.VramGB -lt 12 -or $hw.RamGB -lt 24) { 'Low end' } else { 'High end' }
}

# What a launch uses: environment, command line, game settings and a one-line summary.
function Get-Launch($hw, $s) {
    $prof = Get-Profile $hw $s
    $low = $prof -eq 'Low end'
    $e = [ordered]@{}
    $game = @{}; foreach ($k in $GameKeys) { $game[$k] = if ($low -and $LowGame[$k]) { $LowGame[$k] } else { 'default' } }
    # The Detail page's picks over the profile's (each written to the game's settings file).
    foreach ($k in @($s.Keys)) { if ($k -like 'D_*' -and $s[$k] -and $s[$k] -ne 'Profile') { $game[$k.Substring(2)] = $s[$k] } }
    $pick = { param($v, $hi, $lo) if ($v -eq 'Profile') { if ($low) { $lo } else { $hi } } else { $v } }
    $console = & $pick $s.Console 'Series X' 'Series S'
    $rate = & $pick $s.FrameRate '30' '30'
    $res = & $pick $s.Resolution 'Game' '1080p'
    $up = & $pick $s.Upscaler 'Game' 'FSR'
    # Explicit isolation of the host FidelityFX path (including FG fallback).
    $safeFsr = $up -eq 'Safe (no host FSR)'
    $fsr31 = $up -eq 'FSR 3.1'
    if ($safeFsr) { $up = 'Game' }
    if ($fsr31) { $up = 'FSR' }
    $uq = & $pick $s.UpscaleQuality 'Game' 'Performance'
    # 30 game, 60 shown: the game runs at its own 30 (its clock steps in 1/30 s, so above 30 everything runs fast),
    # FSR frame generation shows 60. Needs an upscaler of ours; frame generation set here unless one was picked.
    $fg30 = $rate -eq '30 game, 60 shown'
    $e.JAXE_FRAME_RATE = if ($rate -eq 'Uncapped') { '0' } elseif ($fg30) { '30' } else { $rate }
    # XeSS frame generation for it (testers: FSR's generated frames came out uneven, looking like 30; XeSS's do not).
    $fgPick = if ($fg30 -and $s.FrameGen -eq 'Off') { 'XeSS 2x' } else { $s.FrameGen }
    $uw = Get-UltrawideSize $s.Ultrawide
    if ($uw) { $e.JAXE_ULTRAWIDE_DLL = $UwDll; $res = "$uw ultrawide" }
    elseif ($res -ne 'Game') { $e.JAXE_RESOLUTION = switch ($res) { '4K' { '3840x2160' } '1440p' { '2560x1440' } '936p' { '1664x936' } '720p' { '1280x720' } default { '1920x1080' } } }
    if ($up -in 'FSR', 'XeSS') { $e.JAXE_UPSCALER = $up.ToLower(); if ($uq -ne 'Game') { $e.JAXE_UPSCALER_SCALE = switch ($uq) { 'Quality' { '0.6667' } 'Balanced' { '0.58' } default { '0.5' } } } }
    else { $e.JAXE_UPSCALER = 'off' }  # Game or Off: none of ours
    # Off: no upscaling at all, the game renders at the full output size (its own render scale 1/1; Game keeps its 2/3).
    if ($up -eq 'Off') { $game['scaling_mode'] = '1/1' }
    # While FSR or XeSS upscales, the game's own TAA off: two anti-aliasing passes in a row blurred the picture.
    $game['taa'] = if ($e.JAXE_UPSCALER -in 'fsr', 'xess') { '0' } else { 'default' }
    # Frame generation needs an upscaler of ours (its inputs come from the upscale): FSR unless one is picked.
    if ($fgPick -ne 'Off' -and $e.JAXE_UPSCALER -notin 'fsr', 'xess') {
        # Frame generation takes its inputs from our upscaler. With the upscaler off it runs FSR at native size
        # (quality 1.0: no upscaling, only the frame generation's inputs).
        $native = ($up -eq 'Off')
        $e.JAXE_UPSCALER = 'fsr'; $up = 'FSR'
        if ($native) { $e.JAXE_UPSCALER_SCALE = '1.0'; $uq = 'Native' }
    }
    # XeSS frame generation takes the frame's inputs only while the layer's own (FSR/DLSS) frame generation is off:
    # a frame_generation=2x left in the game's settings.ini from an earlier FSR pick kept FSR running and XeSS
    # waiting (testers had to switch the F10 generator to DLSS to free it).
    if ($fgPick -eq 'Off' -or $fgPick -like 'XeSS*') { $game['frame_generation'] = 'off' }
    if ($fgPick -eq 'FSR 2x') { $e.JAXE_FRAME_GENERATION = '2x'; $e.JAXE_FRAME_GENERATOR = 'fsr'; $game['frame_generation'] = '2x'; $game['frame_generator'] = 'fsr' }
    elseif ($fgPick -match '^XeSS (\d)x$') { $e.JAXE_XESS_FG = $Matches[1] }
    $e.JAXE_DISPLAY_MODE = $s.Window.ToLower()
    $e.N_VICE_NATIVE_CAPTION = if ($s.CaptionStyle -eq 'Original') { '0' } else { '1' }
    $e.N_VICE_CUSTOM_CAPTION = '0'
    $e.JAXE_CONTROLS = switch ($s.Controls) { 'Mouse and keyboard' { 'mnk' } 'Controller only' { 'pad' } default { 'auto' } }
    # Controller only: the native mouse and keyboard (aim, map, menus, key prompts) off as well.
    if ($s.Controls -eq 'Controller only') { $e.JAXE_MNK = 0 }
    # Button icons in the game: Auto = PlayStation symbols with a PlayStation pad, key caps with Mouse and keyboard,
    # else the game's Xbox ones.
    switch ($s.Prompts) {
        'Keyboard' { $e.JAXE_PROMPTS = 'keys' } 'PlayStation' { $e.JAXE_PROMPTS = 'playstation' } 'Xbox' { $e.JAXE_PROMPTS = 'xbox' }
        default { if ($s.Controls -eq 'Mouse and keyboard') { $e.JAXE_PROMPTS = 'keys' } }
    }
    # Anti-Lag 2: not together with frame generation (it needs the generated frames' signals, not given).
    if ($s.AntiLag -eq 'On' -and $fgPick -eq 'Off') { $e.JAXE_ANTILAG2 = 1 }
    # AMD crash fix (RX 6000 "device removed" seconds into the world; also helped an RX 9000): descriptor heap indices
    # read as one value per wave. Auto: on for RX 6000 by the engine itself.
    if ($s.CrashFix -eq 'On (all AMD cards)') { $e.JAXE_HEAP_FIRST_LANE = 1 } elseif ($s.CrashFix -eq 'Off') { $e.JAXE_HEAP_FIRST_LANE = 0 }
    # RX 6000 crashes under load (driving fast, crashes, fights: the game's mesh culling at full tilt): mesh programs
    # declare the counts they really write (indirect mesh draws with the maxima page-faulted the driver).
    if ($s.CrashFix -ne 'Off' -and ($hw.Gen -eq 'RDNA2' -or $s.CrashFix -eq 'On (all AMD cards)')) { $e.JAXE_MESH_COUNTS = 'exact' }
    $e.JAXE_D3D12_DRED = if ($s.CrashData -eq 'On') { '1' } else { '0' }
    $e.JAXE_CARD_TIMES = if ($s.GpuTimings -eq 'On') { '1' } else { '0' }
    $e.JAXE_OPT_PRECISE_FRAME_WAIT = if ($s.PreciseFrameWait -eq 'On') { '1' } else { '0' }
    if ($s.Overlay -eq 'On') { $e.JAXE_PERF_OVERLAY = 1 }
    if ($s.Compile -eq 'Smooth') { $e.JAXE_PIPELINE_SMOOTH = 1 }
    $e.JAXE_OPT_MEMORY_LOG = '1'
    $e.JAXE_OPT_OWNERSHIP_LOG = '0' # Keep memory sampling, skip the periodic virtual address walk.
    $e.JAXE_OPT_UNIFIED_MEMORY = '1' # Set to 0 in Advanced switches to compare allocator policy.
    $e.JAXE_OPT_STAGING_TRIM = if ($s.StagingRetention -eq 'Original') { '0' } else { '1' }
    $e.JAXE_OPT_BLOB_QUEUE_MIB = '256'
    $e.JAXE_OPT_IDLE_TEXTURE_MIB = 'auto' # Auto, unless overridden below
    switch ($s.TextureCache) {
        'Intelligent' { $e.JAXE_OPT_IDLE_TEXTURE_MIB = 'intelligent' }
        '512 MiB' { $e.JAXE_OPT_IDLE_TEXTURE_MIB = '512' }
        '1024 MiB' { $e.JAXE_OPT_IDLE_TEXTURE_MIB = '1024' }
    }
    $e.JAXE_OPT_ADAPTIVE_PSO = '1'
    $e.N_VICE_ALIAS_POLICY = if ($s.AliasPolicy -eq 'Buffers only') { 'buffers' } else { 'safe' }
    $e.N_VICE_GPU_ALLOCATOR = if ($s.GpuAllocator -eq 'Adaptive') { 'adaptive' } else { 'original' }
    $e.N_VICE_NATIVE_MEMORY_PROFILE = if ($s.NativeMemoryProfile -eq 'On') { '1' } else { '0' }
    $e.N_VICE_MESH_LIBRARY = '1'
    $e.N_VICE_METADATA_CACHE = '1'
    $e.N_VICE_ROOT_REUSE = '1'
    $e.N_VICE_EARLY_BLOB_SKIP = '1'
    $e.JAXE_OPT_PSO_DIAG = '1'
    $e.JAXE_OPT_LEGACY_PSO_CACHE = '1'
    if ($s.DriverPsoLimit -in @('1','2','4')) { $e.JAXE_OPT_DRIVER_PSO_LIMIT = [string]$s.DriverPsoLimit }
    $e.JAXE_OPT_MESH_COST_HISTORY = '1'
    $e.JAXE_OPT_PSO_LIVE_PRIORITY = '1'
    $e.JAXE_OPT_DEMAND = '0'; $e.JAXE_PRELOAD = '0'; $e.JAXE_OPT_PREDICTIVE = '0'
    $e.JAXE_OPT_HYBRID_HISTORY = '1'
    $e.JAXE_OPT_PSO_HOT_LIMIT = if ($s.PsoHotLimit -in @('128','256','512')) { [string]$s.PsoHotLimit } else { '512' }
    $e.JAXE_OPT_PSO_BACKGROUND_LIMIT = 'Adaptive'
    # The automatic frame reset after loads (flicker cure) only with 12 GB+: it makes the renderer's resources again,
    # and on 8 GB cards testers saw the frame rate fall after such a change.
    if ($hw.VramGB -lt 12) { $e.JAXE_LOAD_RESET = '0' }
    if ($s.FirstPerson -eq 'On') { $e.JAXE_FIRST_PERSON = 'on' }
    # Low end: fewer pipeline compile threads beside the game (less CPU and RAM at once).
    # (Only on smaller CPUs: on 12+ threads fewer workers only made the once-per-version compile slower.)
    if ($low -and $hw.Threads -lt 12) { $e.JAXE_PRELOAD_THREADS = 'medium' }
    # Storage profile concerns the source assets, not the drive holding the shader cache.
    # The Rust runtime determines the effective worker budget; Advanced switches can override it.
    $e.JAXE_OPT_STORAGE_PROFILE = switch ($s.StorageProfile) {
        'HDD (SATA)' { 'hdd' }
        'SSD (SATA)' { 'sata-ssd' }
        'SSD (NVMe)' { 'nvme' }
        default { 'original' }
    }
    $e.JAXE_OPT_TEXTURE_READAHEAD = switch ($s.TextureReadAhead) {
        'BCPack only' { 'bcpack' }
        'On' { '1' }
        'Off' { '0' }
        default { 'auto' }
    }
    # Advanced switches: KEY=value pairs separated by ';' (values may contain spaces).
    # Do not let old advanced switches restore consolidated modes or unsafe aliasing.
    $locked = @('JAXE_ALIAS_SHARE','JAXE_OPT_IDLE_TEXTURE_MIB','JAXE_OPT_ADAPTIVE_PSO','JAXE_OPT_LEGACY_PSO_CACHE','JAXE_OPT_MESH_COST_HISTORY','JAXE_OPT_PSO_LIVE_PRIORITY','JAXE_OPT_DEMAND','JAXE_PRELOAD','JAXE_OPT_PREDICTIVE','JAXE_OPT_HYBRID_HISTORY','JAXE_OPT_PSO_HOT_LIMIT','JAXE_OPT_PSO_BACKGROUND_LIMIT','JAXE_OPT_DRIVER_PSO_LIMIT')
    foreach ($kv in ((Remove-RetiredWaveMask $s.Extra) -split ';')) {
        if ($kv.Trim() -match '^N_VICE_FOCUSED_WARM=([01])$') { $e.N_VICE_FOCUSED_WARM = $Matches[1]; continue }
        if ($kv.Trim() -match '^(JAXE_\w+|N_VICE_GPU_EXEC_V[45])=(.*)$' -and $Matches[1] -notin $locked) { $e[$Matches[1]] = $Matches[2].Trim() }
    }
    # Applied after Extra so a stale FSR override or FG cannot re-enable the isolated path.
    if ($safeFsr) {
        foreach ($key in @('JAXE_UPSCALER_SCALE','JAXE_FSR_VERSION','JAXE_FRAME_GENERATOR','JAXE_XESS_FG')) { if ($e.Contains($key)) { $e.Remove($key) } }
        $e.JAXE_UPSCALER = 'off'; $e.JAXE_FRAME_GENERATION = 'off'
        $game['frame_generation'] = 'off'; $game['frame_generator'] = 'default'; $game['taa'] = 'default'
        $fgPick = 'Off'; $up = 'Safe (no host FSR)'; $uq = ''
    } elseif ($fsr31) {
        $e.JAXE_UPSCALER = 'fsr'; $e.JAXE_FSR_VERSION = '3.1'; $up = 'FSR 3.1'
    }
    $cmd = @('--console', $(if ($console -eq 'Series S') { 'series-s' } else { 'series-x' }))
    if ($s.VramBudget -eq '8 GB (diagnostic)') { $cmd += @('--card-budget', '7168') }
    # ponytail: a fixed 2 GB streamed-memory budget on 8 GB cards; measure and tune per card size.
    if ($low -and $hw.VramGB -le 8) { $cmd += @('--stream-budget', '2000') }
    $sum = "$prof  |  $console, $(if ($res -eq 'Game') { "game's own size" } else { $res }), $(if ($up -eq 'Game') { "game's FSR" } else { "$up $uq" }), $rate fps"
    if ($fgPick -ne 'Off') { $sum += " + $($fgPick) frame gen" }
    if ($s.Compile -eq 'Smooth') { $sum += ', smooth compiles' }
    $sum += ', Hybrid preparation, adaptive queue'
    if ($e.JAXE_OPT_ADAPTIVE_PSO -eq '1') { $sum += ', adaptive runtime PSO admission'; if ($e.JAXE_OPT_PSO_LIVE_PRIORITY -eq '1') { $sum += ', live priority' } }
    if ($e.Contains('JAXE_OPT_DRIVER_PSO_LIMIT') -and $e.JAXE_OPT_ADAPTIVE_PSO -eq '1') { $sum += ", PSO driver limit=$($e.JAXE_OPT_DRIVER_PSO_LIMIT)" }
    $sum += ", legacy PSO fallback=$(if ($e.JAXE_OPT_LEGACY_PSO_CACHE -eq '0') { 'Off' } else { 'On' })"
    $sum += ", VRAM budget=$($s.VramBudget), native profiler=$($s.NativeMemoryProfile), idle textures=$($s.TextureCache), GPU allocator=$($s.GpuAllocator), alias policy=$($e.N_VICE_ALIAS_POLICY)"
    $sum += ", storage=$($e.JAXE_OPT_STORAGE_PROFILE), resource I/O=$($e.JAXE_OPT_TEXTURE_READAHEAD)"
    if ($e.Contains('JAXE_DSTORAGE_WORKERS')) { $sum += ", storage workers override=$($e.JAXE_DSTORAGE_WORKERS)" }
    if ($s.ModMenu -eq 'On') { $sum += ', mod menu' }
    if ($e.JAXE_ANTILAG2) { $sum += ', Anti-Lag 2' }
    elseif ($s.AntiLag -eq 'On') { $sum += ', Anti-Lag 2 OFF (it does not work with frame generation; pick 60/Uncapped fps and frame gen Off)' }
    [pscustomobject]@{ Env = $e; Cmd = $cmd; Game = $game; Summary = $sum }
}

# Writes the profile's keys into the game's settings file (the engine writes the full file at its first start;
# a key missing is added under the right section).
function Set-GameSettings($game) {
    if (-not $TitleId) { return }
    $dir = Join-Path $Root "data\$TitleId"
    $file = Join-Path $dir 'settings.ini'
    New-Item -ItemType Directory -Force $dir | Out-Null
    $text = if (Test-Path -LiteralPath $file) { [IO.File]::ReadAllText($file) } else { "[untested]`r`n" }
    foreach ($k in $game.Keys) {
        $pattern = "(?m)^[ \t]*$k[ \t]*=.*$"
        if ($text -match $pattern) { $text = [regex]::Replace($text, $pattern, "$k = $($game[$k])") }
        else { $text = $text.TrimEnd() + "`r`n$k = $($game[$k])`r`n" }
    }
    [IO.File]::WriteAllText($file, $text)
}

function Test-Ready($s) {
    if (-not (Test-Path -LiteralPath $Exe)) { Show-Msg "bin\N_VICE.exe is missing from $Root.`nExtract the release zip again (some antivirus tools quarantine it)." 'OK' 'Error' | Out-Null; return $false }
    if (-not $s.GameDir -or -not (Set-Title $s.GameDir) -or -not (Test-Path -LiteralPath (Join-Path $s.GameDir $GameExeName))) { Show-Msg "Pick the game folder first (the one with MicrosoftGame.Config and the game's .exe)." 'OK' 'Warning' | Out-Null; return $false }
    $running = @(Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue)
    if ($running) {
        if ((Show-Msg "The game is already running (it may still be starting, or be stuck with no window).`n`nEnd it and start again?" 'YesNo' 'Question') -ne 'Yes') { return $false }
        $running | Stop-Process -Force -ErrorAction SilentlyContinue
        $running | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue
    }
    $true
}

# Menyoo DX12 (MIT, shipped in menyoo\): a dxgi.dll beside the exe with its menyooStuff folder. Put in bin\ only
# while the option is on, taken out when off, so a menu problem can never keep the game from starting.
function Set-ModMenu($on) {
    $src = Join-Path $Root 'menyoo'
    $dll = Join-Path $Bin 'dxgi.dll'
    if ($on -and (Test-Path -LiteralPath (Join-Path $src 'dxgi.dll'))) {
        Copy-Item -LiteralPath (Join-Path $src 'dxgi.dll') $dll -Force
        # Its folder is copied once: the menu writes its own config, saved outfits and vehicles there.
        if (-not (Test-Path -LiteralPath (Join-Path $Bin 'menyooStuff'))) { Copy-Item -LiteralPath (Join-Path $src 'menyooStuff') $Bin -Recurse }
    } elseif (Test-Path -LiteralPath $dll) { Remove-Item -LiteralPath $dll -Force }
}

# Ultrawide: the community ultrawide mod (wider output sizes with the right field of view and HUD), fetched once from
# its author's GitHub release (pinned, hash-checked) into ultrawide\, not shipped with us. jaxe.exe loads it itself
# (JAXE_ULTRAWIDE_DLL). Its options file is told the size; FOV and HUD settings stay as the player sets them there.
$UwUrl = 'https://github.com/outcome/VI-Ultrawide/releases/download/v0.1.6/dxgi.dll'
$UwSha = '668A2831C01467D7D9375156E5836AEFAF5FCB9A94F9C850ECAC63C3BA7E41DA'
$UwDir = Join-Path $Root 'ultrawide'
$UwDll = Join-Path $UwDir 'ultrawide-mod.dll'
# The size for the setting: Auto takes the primary monitor's own; else the size picked ("3440x1440 (21:9)").
function Get-UltrawideSize($pick) {
    if ($pick -eq 'Off') { return $null }
    if ($pick -like 'Auto*') {
        $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
        if ($b.Width / [double]$b.Height -le 1.85) { return $null }
        return "$($b.Width)x$($b.Height)"
    }
    ($pick -split ' ')[0]
}
function Get-UltrawideMod($size) {
    if (-not (Test-Path -LiteralPath $UwDll)) {
        New-Item -ItemType Directory -Force $UwDir | Out-Null
        $tmp = "$UwDll.download"
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri $UwUrl -OutFile $tmp -UseBasicParsing -TimeoutSec 30
            if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $UwSha) { throw 'hash mismatch' }
            Move-Item -LiteralPath $tmp -Destination $UwDll -Force
        } catch {
            Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
            return $false
        }
    }
    $w, $h = $size -split 'x'
    $ini = Join-Path $UwDir 'uw-options.ini'
    $text = if (Test-Path -LiteralPath $ini) { [IO.File]::ReadAllText($ini) } else { '' }
    foreach ($kv in @(@('auto_res', 'false'), @('res_x', $w), @('res_y', $h))) {
        $pattern = "(?m)^[ \t]*$($kv[0])[ \t]*=.*$"
        if ($text -match $pattern) { $text = [regex]::Replace($text, $pattern, "$($kv[0]) = $($kv[1])") }
        else { $text += "`r`n$($kv[0]) = $($kv[1])`r`n" }
    }
    [IO.File]::WriteAllText($ini, $text)
    $true
}

# Intel XeSS (upscaler and frame generation): fetched once from Intel's own SDK release (pinned, hash-checked) into
# bin\xess with Intel's licence, only when XeSS is picked. Not shipped (its DLLs are ~100 MB).
$XessUrl = 'https://github.com/intel/xess/releases/download/v3.0.2/XeSS_SDK_3.0.2.zip'
$XessSha = '88B8A373F30E33F3558A77A93E634F11B8132FC3047EA1A8EDEEAD32B8471990'
function Get-Xess {
    $dir = Join-Path $Bin 'xess'
    if (@('libxess.dll', 'libxess_fg.dll', 'libxell.dll' | Where-Object { -not (Test-Path -LiteralPath (Join-Path $dir $_)) }).Count -eq 0) { return $true }
    $tmp = Join-Path $env:TEMP "jaxe-xess-$(Get-Random)"
    try {
        New-Item -ItemType Directory -Force $tmp, $dir | Out-Null
        $zip = Join-Path $tmp 'xess.zip'
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest $XessUrl -OutFile $zip -UseBasicParsing -Headers @{ 'User-Agent' = 'jaxe-launcher' } -TimeoutSec 900
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $XessSha) { throw 'hash mismatch' }
        Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'x')
        foreach ($f in 'libxess.dll', 'libxess_fg.dll', 'libxell.dll') { Copy-Item -LiteralPath (Join-Path $tmp "x\bin\$f") $dir -Force }
        Copy-Item -LiteralPath (Join-Path $tmp 'x\LICENSE.txt') (Join-Path $dir 'LICENSE-XeSS.txt') -Force
        $true
    } catch { $false }
    finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } }
}

# Use the installed display-driver inventory, not the marketing edition name.
# Both Play and Compile Shaders obtain the same stable key; a changed driver
# gets a separate directory without deleting prior blobs or translated DXIL.
function Set-OptDriverKey {
    Remove-Item Env:JAXE_OPT_DRIVER_KEY -ErrorAction SilentlyContinue
    try {
        $rows = @(Get-CimInstance Win32_VideoController -ErrorAction Stop | ForEach-Object {
            if ($_.PNPDeviceID -and $_.DriverVersion) { "$($_.PNPDeviceID)|$($_.DriverVersion)" }
        } | Sort-Object -Unique)
        if ($rows.Count -eq 0) { return }
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $env:JAXE_OPT_DRIVER_KEY = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes(($rows -join "`n"))))).Replace('-', '').ToLowerInvariant() }
        finally { $sha.Dispose() }
    } catch { Write-Warning 'Driver inventory unavailable; original cache namespace will be used.' }
}

# Launcher-only session status. Never infer shader progress from timers.
function Set-LaunchStatus([string]$message) {
    if ($script:launchStatus -and -not $script:launchStatus.IsDisposed) {
        $script:launchStatus.Text = $message
        $script:launchStatus.Refresh()
    }
}

function Start-Game($s, $hw) {
    Set-LaunchStatus "Verificando arquivos e configuração..."
    if (-not (Test-Ready $s)) { return }
    # A newer build put beside the exe while the game ran (it cannot be replaced then) takes its place now.
    if (Test-Path -LiteralPath "$Exe.new") { Move-Item -LiteralPath "$Exe.new" $Exe -Force }
    Set-LaunchStatus "Preparando cache e arquivos locais..."
    Set-ModMenu ($s.ModMenu -eq 'On')
    Initialize-Cache
    Install-BundledSave
    $l = Get-Launch $hw $s
    if ($l.Env.JAXE_ULTRAWIDE_DLL -and -not (Get-UltrawideMod (Get-UltrawideSize $s.Ultrawide))) {
        Show-Msg "The ultrawide mod could not be downloaded (offline?). The game starts at the profile's own size, with bars." | Out-Null
        $l.Env.Remove('JAXE_ULTRAWIDE_DLL')
    }
    if (($l.Env.JAXE_UPSCALER -eq 'xess' -or $l.Env.JAXE_XESS_FG) -and -not (Get-Xess)) {
        Show-Msg "Intel's XeSS files could not be downloaded (offline?). FSR is used instead this time." | Out-Null
        if ($l.Env.JAXE_UPSCALER -eq 'xess') { $l.Env.JAXE_UPSCALER = 'fsr' }
        if ($l.Env.JAXE_XESS_FG) { $l.Env.Remove('JAXE_XESS_FG'); $l.Env.JAXE_FRAME_GENERATION = '2x'; $l.Env.JAXE_FRAME_GENERATOR = 'fsr' }
    }
    Set-LaunchStatus "Aplicando configurações e preparando o processo..."
    Set-GameSettings $l.Game
    Get-ChildItem env: | Where-Object Name -match '^(JAXE_|N_VICE_)' | ForEach-Object { Remove-Item "env:$($_.Name)" }
    $env:JAXE_GAME_DIR = $s.GameDir
    $env:JAXE_CACHE_DIR = $Cache; $env:JAXE_DATA_DIR = "$Root\data"
    $env:JAXE_FSR_PATH = "$Bin\fsr"; $env:JAXE_DLSS_PATH = "$Bin\dlss"; $env:JAXE_XESS_PATH = "$Bin\xess"
    foreach ($k in $l.Env.Keys) { Set-Item "env:$k" ([string]$l.Env[$k]) }
    Set-OptDriverKey
    New-Item -ItemType Directory -Force "$Root\logs", "$Root\data" | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $log = "$Root\logs\run-$stamp.log"
    $binaryPath = (Get-Item -LiteralPath $Exe).FullName
    $binaryHash = (Get-FileHash -LiteralPath $binaryPath -Algorithm SHA256).Hash
    @("$($hw.Cpu) | $($hw.Threads) threads | $($hw.RamGB) GB RAM | $($hw.Gpu) $($hw.Gen) $($hw.VramGB) GB", $l.Summary, "command: $($l.Cmd -join ' ')", "opt_launcher=$OptLauncherVersion", "opt_version_ui=$OptVersionUiRevision", "runtime_path=$binaryPath", "runtime_sha256=$binaryHash") +
        ($l.Game.GetEnumerator() | Sort-Object Name | ForEach-Object { "game: $($_.Name) = $($_.Value)" }) +
        (Get-ChildItem env: | Where-Object Name -match '^(JAXE_|N_VICE_)' | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) |
        Set-Content "$Root\logs\settings-$stamp.txt"
    $a = @('run', "`"$(Join-Path $s.GameDir $GameExeName)`"", '--execute') + $l.Cmd + @('--')
    if ($s.Intro -eq 'Skip') { $a += '-skipToIIS' }
    # The log is the engine's output (stdout and stderr), as the reference launcher kept it.
    Set-LaunchStatus "Iniciando N_VICE.exe..."
    if ($NoGui) {
        Start-Process -FilePath $Exe -WorkingDirectory $Root -ArgumentList $a -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    } else {
        $script:sessionProcess = Start-Process -FilePath $Exe -WorkingDirectory $Root -ArgumentList $a -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
    }
}

function Reset-Shaders {
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first, then use Fix Shaders.' 'OK' 'Warning' | Out-Null; return }
    if (-not (Test-Path -LiteralPath $Cache)) { Show-Msg 'There is no shader cache to reset.' | Out-Null; return }
    $parent = Split-Path $Cache
    $old = Join-Path $parent "cache-old-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Move-Item -LiteralPath $Cache $old
    # Keep all backups: cache recovery must not silently delete older versions.
    Show-Msg "Shader cache moved to $old. The next start compiles everything again (20 to 30 minutes, once)." | Out-Null
}

# A save shipped with the release (saves\*.zip): put in place at the first start of an install that has none.
function Install-BundledSave {
    if (-not $TitleId) { return }
    $saves = Join-Path $Root "data\$TitleId\saves"
    if (Test-Path -LiteralPath $saves) { if (@(Get-ChildItem -LiteralPath $saves -Recurse -Directory | Where-Object Name -match '^(SARC\d+|Player)~').Count) { return } }
    $zip = @(Get-ChildItem -LiteralPath (Join-Path $Root 'saves') -Filter '*.zip' -ErrorAction SilentlyContinue) | Select-Object -First 1
    if ($zip) { Import-SaveFrom $zip.FullName $true }
}

function Import-Save {
    if (-not (Set-Title $s.GameDir)) { Show-Msg "Pick the game folder first (the one with MicrosoftGame.Config and the game's .exe)." 'OK' 'Warning' | Out-Null; return }
    $d = New-Object Windows.Forms.OpenFileDialog -Property @{ Filter = 'Save zip or another install (N_VICE.exe / jaxe.exe)|*.zip;N_VICE.exe;jaxe.exe'; Title = 'Pick a save zip (SARCxxxx~...zip) or the N_VICE.exe or jaxe.exe of another install' }
    if ($d.ShowDialog() -ne 'OK') { return }
    Import-SaveFrom $d.FileName $false
}

function Import-SaveFrom($file, $quiet) {
    $data = Join-Path $Root 'data'; $id = $TitleId
    $d = [pscustomobject]@{ FileName = $file }
    $here = Join-Path $data $id
    $backup = Join-Path $data "save-backup-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    $tmp = Join-Path $env:TEMP "jaxe-save-$(Get-Random)"
    $replace = {
        param($src, $part)
        $to = Join-Path $here $part
        if (Test-Path -LiteralPath $to) { New-Item -ItemType Directory -Force $backup | Out-Null; Move-Item -LiteralPath $to (Join-Path $backup (Split-Path $part -Leaf)) }
        New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
        Copy-Item -LiteralPath $src $to -Recurse
    }
    try {
        if ($d.FileName -like '*.exe') {
            $dir = Split-Path $d.FileName
            $mine = [IO.Path]::GetFullPath($here).TrimEnd('\')
            $from = @((Join-Path $dir "data\$id"), (Join-Path (Split-Path $dir) "data\$id"), (Join-Path $env:LOCALAPPDATA "jaxe\data\$id")) |
                Where-Object { [IO.Path]::GetFullPath($_).TrimEnd('\') -ne $mine -and (Test-Path -LiteralPath (Join-Path $_ 'saves')) } | Select-Object -First 1
            if (-not $from) { Show-Msg 'No save for this game found for that install. Nothing was imported.' 'OK' 'Error' | Out-Null; return }
            foreach ($part in 'saves', 'storage') { if (Test-Path -LiteralPath (Join-Path $from $part)) { & $replace (Join-Path $from $part) $part } }
            $what = "the save from $from"
        } else {
            # A save folder as it is (not zipped) is copied the same way as a zip's contents.
            if (Test-Path -LiteralPath $d.FileName -PathType Container) { New-Item -ItemType Directory -Force $tmp | Out-Null; Copy-Item -LiteralPath $d.FileName (Join-Path $tmp 'in') -Recurse }
            else { Expand-Archive -LiteralPath $d.FileName -DestinationPath $tmp }
            $dirs = @(Get-ChildItem -LiteralPath $tmp -Directory -Recurse | Where-Object Name -match '^(SARC\d+|Player)~')
            if (-not $dirs.Count) { Show-Msg 'No save slots found in that zip (expected SARC...~ or Player~ folders). Nothing was imported.' 'OK' 'Error' | Out-Null; return }
            $slot = Join-Path $tmp 'slot'
            New-Item -ItemType Directory -Force $slot | Out-Null
            foreach ($x in $dirs) { Copy-Item -LiteralPath $x.FullName (Join-Path $slot $x.Name) -Recurse }
            & $replace $slot "saves\0009000000000001\00000000-0000-0000-0000-0000$($id.ToLower())"
            $storage = @(Get-ChildItem -LiteralPath $tmp -Directory -Recurse | Where-Object Name -eq 'storage') | Select-Object -First 1
            if ($storage) { & $replace $storage.FullName 'storage' }
            $what = "$($dirs.Count) save folder(s)$(if ($storage) { ' and storage' })"
        }
        $kept = if (Test-Path -LiteralPath $backup) { "`nThe previous save was moved to $backup." } else { '' }
        if (-not $quiet) { Show-Msg "Imported $what.$kept" | Out-Null }
    } catch { if (-not $quiet) { Show-Msg "Import failed: $($_.Exception.Message)" 'OK' 'Error' | Out-Null } }
    finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } }
}

# Fork releases do not use the upstream updater.
function Check-Update {
    Show-Msg 'N_VICE preview: automatic updates are disabled until a verified fork release channel exists.' | Out-Null
}

# Menyoo (the bundled mod menu, MIT): its newest GitHub release, if newer than menyoo\version.txt, replaces the DLL
# and its data files; the player's own menu config (menyooConfig.ini) is kept.
$MenuRepo = 'joeplenty/menyoo-dx12'
function Get-MenuVersion { $v = Join-Path $Root 'menyoo\version.txt'; if (Test-Path -LiteralPath $v) { (Get-Content -LiteralPath $v -Raw).Trim() } else { '' } }
function Get-MenuLatest {
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-RestMethod "https://api.github.com/repos/$MenuRepo/releases/latest" -Headers @{ 'User-Agent' = 'jaxe-launcher' } -TimeoutSec 10
    } catch { $null }
}
function Update-ModMenu($r) {
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first, then update the mod menu.' 'OK' 'Warning' | Out-Null; return }
    $asset = @($r.assets | Where-Object { $_.name -like '*Windows-x64.zip' }) | Select-Object -First 1
    if (-not $asset) { Show-Msg 'That release has no Windows zip. Opening its page instead.' | Out-Null; Start-Process $r.html_url; return }
    $tmp = Join-Path $env:TEMP "jaxe-menu-$(Get-Random)"
    try {
        New-Item -ItemType Directory -Force $tmp | Out-Null
        $zip = Join-Path $tmp 'menu.zip'
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest $asset.browser_download_url -OutFile $zip -UseBasicParsing -Headers @{ 'User-Agent' = 'jaxe-launcher' } -TimeoutSec 600
        Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'x')
        $dll = @(Get-ChildItem -LiteralPath (Join-Path $tmp 'x') -Recurse -Filter 'dxgi.dll') | Select-Object -First 1
        if (-not $dll) { throw 'the zip has no dxgi.dll' }
        $src = $dll.DirectoryName
        $dest = Join-Path $Root 'menyoo'
        New-Item -ItemType Directory -Force $dest | Out-Null
        foreach ($f in 'dxgi.dll', 'LICENSE', 'README.txt') { if (Test-Path -LiteralPath (Join-Path $src $f)) { Copy-Item -LiteralPath (Join-Path $src $f) $dest -Force } }
        # The data files, in the shipped copy and in the one the game uses; the player's config stays.
        foreach ($to in (Join-Path $dest 'menyooStuff'), (Join-Path $Bin 'menyooStuff')) {
            if ($to -eq (Join-Path $Bin 'menyooStuff') -and -not (Test-Path -LiteralPath $to)) { continue }
            & robocopy (Join-Path $src 'menyooStuff') $to /E /XF menyooConfig.ini /NFL /NDL /NJH /NJS /NP /R:1 /W:1 | Out-Null
        }
        if (Test-Path -LiteralPath (Join-Path $Bin 'dxgi.dll')) { Copy-Item -LiteralPath (Join-Path $dest 'dxgi.dll') $Bin -Force }
        Set-Content -LiteralPath (Join-Path $dest 'version.txt') $r.tag_name
        Show-Msg "Mod menu updated to $($r.tag_name)." | Out-Null
    } catch { Show-Msg "Mod menu update failed: $($_.Exception.Message)" 'OK' 'Error' | Out-Null }
    finally { if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue } }
}
function Check-ModMenu {
    $r = Get-MenuLatest
    if (-not $r) { Show-Msg 'Could not reach the mod menu''s release page.' 'OK' 'Warning' | Out-Null; return }
    $mine = Get-MenuVersion
    if ($r.tag_name -eq $mine) { Show-Msg "The mod menu is up to date ($mine)." | Out-Null; return }
    if ((Show-Msg "Mod menu $($r.tag_name) is out (you have $(if ($mine) { $mine } else { 'none' })). Install it now?" 'YesNo' 'Question') -eq 'Yes') { Update-ModMenu $r }
}

# A desktop shortcut with jaxe's icon, made once (deleting it is respected: jaxe.ini remembers it was made).
function New-DesktopShortcut($s) {
    if ($s.Shortcut -eq 'N_VICEMade') { return }
    try {
        $lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'N_VICE.lnk'
        $sh = New-Object -ComObject WScript.Shell
        $l = $sh.CreateShortcut($lnk)
        $l.TargetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
        $l.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`""
        $l.WorkingDirectory = $Root
        $l.IconLocation = "$(Join-Path $Root 'N_VICE.ico'),0"
        $l.Description = 'N_VICE launcher'
        $l.Save()
        $s.Shortcut = 'N_VICEMade'; Save-Settings $s
    } catch { }
}

# The game's settings file back to defaults (the F10 menu's choices included); the launcher's own settings stay.
function Reset-GameSettings {
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first.' 'OK' 'Warning' | Out-Null; return }
    if (-not (Set-Title $s.GameDir)) { Show-Msg 'Pick the game folder first.' 'OK' 'Warning' | Out-Null; return }
    $file = Join-Path $Root "data\$TitleId\settings.ini"
    if (Test-Path -LiteralPath $file) { Move-Item -LiteralPath $file "$file.old" -Force }
    Show-Msg "In-game settings reset (the old file is settings.ini.old). The launcher's profile applies at the next Play." | Out-Null
}
# The newest logs and settings in one zip on the desktop, for a bug report (the user name is taken out of paths).
function Save-Logs {
    $logs = Join-Path $Root 'logs'
    $files = @(Get-ChildItem -LiteralPath $logs -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 6)
    if (-not $files) { Show-Msg 'There are no logs yet: play once first.' | Out-Null; return }
    $tmp = Join-Path $env:TEMP "jaxe-logs-$(Get-Random)"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    foreach ($f in $files) {
        $text = [IO.File]::ReadAllText($f.FullName) -replace [regex]::Escape($env:USERNAME), 'user'
        [IO.File]::WriteAllText((Join-Path $tmp $f.Name), $text)
    }
    if ($TitleId -and (Test-Path -LiteralPath (Join-Path $Root "data\$TitleId\settings.ini"))) { Copy-Item -LiteralPath (Join-Path $Root "data\$TitleId\settings.ini") $tmp }
    $zip = Join-Path ([Environment]::GetFolderPath('Desktop')) "jaxe-logs-$(Get-Date -Format 'yyyyMMdd-HHmmss').zip"
    Compress-Archive -Path (Join-Path $tmp '*') -DestinationPath $zip -Force
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Show-Msg "Logs saved to your desktop:`n$zip`nAttach that zip to your report." | Out-Null
    Start-Process explorer.exe "/select,`"$zip`""
}
# Compiles every shader pipeline earlier runs met, in a window of its own with progress, without the game (all cores).
function Start-Compile {
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first.' 'OK' 'Warning' | Out-Null; return }
    if (-not (Test-Path -LiteralPath $Exe)) { return }
    Initialize-Cache
    $l = Get-Launch $hw $s
    Get-ChildItem env: | Where-Object Name -match '^(JAXE_|N_VICE_)' | ForEach-Object { Remove-Item "env:$($_.Name)" }
    foreach ($k in $l.Env.Keys) { Set-Item "env:$k" ([string]$l.Env[$k]) }
    $env:JAXE_CACHE_DIR = $Cache; $env:JAXE_DATA_DIR = "$Root\data"; $env:JAXE_GAME_DIR = $s.GameDir
    $env:JAXE_FSR_PATH = "$Bin\fsr"; $env:JAXE_DLSS_PATH = "$Bin\dlss"; $env:JAXE_XESS_PATH = "$Bin\xess"
    Set-OptDriverKey
    Remove-Item Env:JAXE_OPT_DEMAND, Env:JAXE_PRELOAD, Env:JAXE_OPT_PREDICTIVE, Env:JAXE_OPT_HYBRID_HISTORY, Env:JAXE_OPT_PSO_BACKGROUND_LIMIT, Env:JAXE_OPT_ADAPTIVE_PSO, Env:JAXE_OPT_PSO_LIVE_PRIORITY -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath $Exe -ArgumentList 'precompile' -WorkingDirectory $Root -Wait -PassThru
    if ($p.ExitCode -eq 3) { Show-Msg "Nothing to compile yet.`nThe list of the game's shaders is made while you play: play once (the first start compiles as it goes), then Compile Shaders makes them all ahead of time after updates." 'OK' 'Information' | Out-Null; return }
    if ($p.ExitCode -ne 0) { Show-Msg "Compiling stopped with an error (code $($p.ExitCode)). Tools > Save Logs and post the zip in bug-reports." 'OK' 'Warning' | Out-Null; return }
    Show-Msg 'Precompile finished. Check the runtime log for cache hits, failures and remaining jobs; new or incompatible pipelines may still compile during play.' | Out-Null
}

# ---------- window ----------
try {
$hw = Get-Hardware
$s = Load-Settings
if ($s.CacheDir) { $Cache = $s.CacheDir }
if ($NoGui) { Start-Game $s $hw; exit }

Add-Type -Namespace jaxeLauncher -Name Dwm -MemberDefinition '[DllImport("dwmapi.dll")] public static extern int DwmSetWindowAttribute(System.IntPtr h, int a, ref int v, int s);'

# ---- Miami Native Edition / static theme ----
function Color-Hex($hex) { [Drawing.ColorTranslator]::FromHtml($hex) }
$themes = @{
    'Ocean Drive' = @('#090B14','#0D1020','#141827','#20263A','#30374D','#00E6EE','#FF4DA6','#EEF2FF','#A5B0C8')
    'Midnight'    = @('#080A14','#101326','#151C32','#242C49','#344365','#38BDF8','#C77DFF','#F0F5FF','#A5B5D0')
    'AMOLED'      = @('#000000','#090909','#101010','#202020','#333333','#E5E7EB','#A3A3A3','#F5F5F5','#A3A3A3')
}
$palette = $themes[$s.LauncherTheme]
$Bg,$Side,$Card,$Panel,$Line,$Red,$Pink,$Text,$Muted = @($palette | ForEach-Object { Color-Hex $_ })
$Ink = Color-Hex '#07101A'
$Green = Color-Hex '#79E0AA'
$Amber = Color-Hex '#FFD166'
$White = [Drawing.Color]::White
$brPanel = New-Object Drawing.SolidBrush $Panel
$brRed = New-Object Drawing.SolidBrush $Red
$fBase = New-Object Drawing.Font('Segoe UI', 10)
$fSm = New-Object Drawing.Font('Segoe UI', 9)
$fTiny = New-Object Drawing.Font('Segoe UI', 8.5)
$fH1 = New-Object Drawing.Font('Segoe UI Semibold', 24)
$fH2 = New-Object Drawing.Font('Segoe UI Semibold', 11)
$fNav = New-Object Drawing.Font('Segoe UI Semibold', 10)
$fHero = New-Object Drawing.Font('Segoe UI Semibold', 42, [Drawing.FontStyle]::Italic)
$fMono = New-Object Drawing.Font('Consolas', 9)
$fBadge = New-Object Drawing.Font('Segoe UI Semibold', 8.5)
$fMetric = New-Object Drawing.Font('Segoe UI Semibold', 24)
[Windows.Forms.Application]::EnableVisualStyles()

# ---- help texts (shown in the help panel while the mouse is over a setting) ----
$help = @{
    Console        = "What the game thinks it runs on. Series X: full detail and the game's ray tracing (12 GB+ cards, 24 GB+ RAM). Series S: less memory and GPU time, no ray tracing (8 GB cards, 16 GB RAM).`nProfile: X with High end, S with Low end. Takes effect at the next start."
    Resolution     = "The size the game renders its picture and HUD at.`nGame: its own (4K on Series X). Lower sizes are faster. Profile: Game with High end, 1080p with Low end."
    Upscaler       = "What scales the rendered picture up to the output.`nGame: the game's own FSR. FSR: AMD FSR 4 on RX 9000 (FSR 3.1 elsewhere, any card). XeSS: Intel XeSS, any card (sharpest on Intel Arc). Off: none.`nFrame generation needs FSR or XeSS. FSR 3.1 requests the older provider. Safe (no host FSR) disables host upscaling and frame generation even when other options request them."
    UpscaleQuality = "How much FSR or XeSS renders before upscaling: Quality 2/3 of the output, Balanced 0.58, Performance 1/2 (fastest, softer).`nOnly with FSR or XeSS picked."
    FrameRate      = "The frame-rate cap. At startup with a 30 FPS cap, the original title simulation timing is preserved; higher caps retain the real-time timing workaround.`n30: stable-frame target (33.33 ms). 60: higher cap. Uncapped: as fast as the PC can. 30 game, 60 shown: the game at 30 and FSR frame generation to 60 (smoother on weak PCs).`nProfile: 30."
    FrameGen       = "Extra generated frames between the game's own: smoother motion, not faster game speed or input. Use only from about 40 real fps up; below that it smears.`nFSR 2x: any card. XeSS 2x: any card. XeSS 3x / 4x: Intel Arc only (other cards get 2x).`nTurns FSR on if the upscaler is Game. Turns Anti-Lag 2 off."
    AntiLag        = "AMD Radeon Anti-Lag 2: less delay between your input and the picture.`nAMD cards with a 2024 or newer driver only (RX 6000 and up). Not used with frame generation: the frame rate '30 game, 60 shown' uses frame generation too, so pick 60 or Uncapped with Frame generation Off for it."
    CrashFix       = "Fix for AMD cards that crash with 'device removed' a few seconds into the world (RX 6000 mostly; also helped an RX 9000 at the gun shop).`nAuto: on for RX 6000 (also the fix for crashes under load: driving fast, collisions, fights). On: every AMD card. Off: only if it causes problems. No effect on NVIDIA or Intel."
    Window         = "Borderless: fills the screen without changing the display mode (best with Alt+Tab). Fullscreen: takes the display. Windowed: a normal window."
    Controls       = "Auto: mouse and keyboard with 1:1 aim until a controller is used. Mouse and keyboard: always. Controller only: mouse and keyboard off.`nF10 > Controls rebinds keys in the game."
    Overlay        = "Shows the F3 performance overlay from the start (frame rate, upscaler, frame generation, RT, Anti-Lag, memory). F3 toggles it in the game either way."
    StorageProfile = "Select the drive containing the source assets, not the shader cache. HDD (SATA): up to 4 streaming workers; SSD (SATA): up to 8; SSD (NVMe): up to 16. Original: unchanged CPU-based worker count. Experimental caps; smaller CPUs use fewer workers. Does not change quality, caches or pipeline workers. Advanced JAXE_DSTORAGE_WORKERS overrides the cap."
    TextureReadAhead = "Auto: group contiguous or overlapping queued file reads (raw, ZLIB and BCPack) on HDD. On: generic grouping on any storage. BCPack only: legacy restricted policy. Off: exact reads. Same file handle and lane, no completion boundary crossing; up to 8 requests / 256 KiB per group, 8 retained windows, 4 in-flight groups. Generic followers wait at most 50 ms; BCPack keeps 250 ms. No GPU residency changes."
    StagingRetention = "Adaptive: release non-current upload arenas after completed fences and 30 seconds idle. Original: keep upload arenas as before. Does not discard active textures or change shaders."
    TextureCache = "Intelligent: cool unused textures after quiet intervals and grow on frequent reloads when space allows. Auto: up to 1 GiB. Fixed choices respect the budget. Only idle textures can be evicted."
    NativeMemoryProfile = "Read-only native memory observations: DXGI residual, resource creation events, logical swap layout and creation counts. No per-object driver residency claim."
    GpuAllocator = "Adaptive: start with smaller card heaps, grow on sustained demand and retire idle spares. Up to 8 GiB, use 32/64 MiB card heaps. Original keeps the previous card heap sizes."
    AliasPolicy = "Buffers only: host sharing restricted to buffers. Safe (Off): independent memory. Texture aliasing has been retired. Restart required."
    VramBudget = "Automatic: real DXGI policy. 8 GB (diagnostic): optional 7168 MiB soft policy budget for controlled tests; NOT a physical cap. Required resources can exceed it."
    DriverPsoLimit = "Driver creation concurrency: Auto, 1, 2 or 4. New settings default to 2. Higher concurrency can increase tail latency."
    PsoHotLimit = "Maximum historical PSOs selected for early materialization; not a global resident-object limit. Default 512."
    Compile        = "A shader met for the first time while playing.`nComplete: required pipelines are awaited; creation can stall even with a warm disk cache.`nSmooth: no long waits; things can pop in late, a rare one-time effect (face, hair) may look wrong until redone."
    ModMenu        = "Menyoo mod menu (third-party, MIT licence). F7 opens it, Ctrl+F7 reloads its files. Offline single player only.`nOff: not loaded at all (use Off if the game crashes at start). Tools > Mod Menu Update gets its newest version."
    Ultrawide      = "Renders at an ultrawide size with the right field of view and HUD (a free community mod, downloaded once from its author).`nAuto: this monitor's own size (only if wider than 16:9). Off: 16:9 with black bars at the sides. Heavier than 16:9: pair with FSR or XeSS.`nCan break the pause map; turn Off if something looks wrong."
    D_texture_detail = "Texture sharpness. Lower saves video memory (8 GB cards: 1 level down)."
    D_texture_streaming_quality = "How fast and how much the game streams textures in. Higher needs more video memory and disk speed."
    D_lod_scale = "How far away buildings and objects keep full detail. Lower is faster (0.5 = +2 to 3 fps)."
    D_grass_lod = "How far grass and plants are drawn. Lower is faster."
    D_small_cull_threshold = "Small far objects skipped sooner with higher numbers (faster, more pop-in). 0: all drawn."
    D_directional_shadow_quality = "Sun shadow detail. Big GPU cost at ultra."
    D_reflection_quality = "Reflection detail (water, glass, cars)."
    D_global_illumination_quality = "Bounce lighting quality. Low is faster but flickers; medium (Low end's own) does not."
    D_volumetrics_quality = "Fog, clouds and light shafts. A big GPU cost at high and ultra."
    D_particle_quality = "Smoke, sparks and explosions."
    D_hair_gpu_memory_budget = "Hair detail and its video memory."
    D_rt_directional_shadows = "Ray-traced sun shadows (Series X only)."
    D_rt_dynamic_shadows = "Ray-traced shadows of moving things (Series X only). Off is faster."
    D_motion_blur = "The game's motion blur. Off is sharper (recommended with frame generation)."
    D_upscaler_sharpening = "Sharpening after FSR or XeSS. Off: none."
    RayTracing     = "The game's ray-traced lighting, reflections and shadows (Series X only).`nOn: the game's own. Off: runs the Series S profile, the game's own mode without ray tracing (fastest, a little less detail).`nProfile: On with High end (Series X), Off with Low end (Series S)."
    PreciseFrameWait = "Experimental: sleep before the event deadline and use a bounded 250 us active wait. Does not change the requested frame rate, render quality, or GPU fences. Off: original wait. Compare in a controlled workload."
    GpuTimings     = "On: GPU timestamp zones by queue and pipeline, plus N_VICE_GPU_EXECUTION summaries. Diagnostic only; queries and readbacks may affect performance. Off: normal operation; use for FPS comparison."
    CrashData      = "On: request DRED breadcrumbs and page fault data before D3D12 device creation. Logs include N_VICE_GPU_FAULT_BREADCRUMB/HISTORY and allocation hints when supplied by the driver. Extra diagnostic overhead. Off: normal operation with queue/fence snapshots on device loss. Use Tools > Save Logs after a diagnostic test."
    CaptionStyle   = "Native theme: DWM color treatment with Windows-owned frame and controls. Original: original Windows caption. Restart the game to apply."
    FirstPerson    = "Start in first-person view (the camera at the character's eyes). F7 or the F10 menu switches it in the game."
    Prompts        = "Which button icons the game shows. Auto: PlayStation symbols with a DualSense/DualShock connected, key caps with Mouse and keyboard, else Xbox. Takes effect at the next start."
    Intro          = "Skip: straight into the game, past the startup videos. Play: shows them."
    Extra          = "For testing: KEY=value pairs separated by ';' (only JAXE_ names), applied last over everything above. Leave empty unless told what to put here."
}

# ---- state ----
$boxes = @{}; $choices = @{}; $labels = @{}; $rowLabels = @{}
$pages = New-Object Collections.ArrayList
$navBtns = New-Object Collections.ArrayList
$script:ready = $false
function Show-Tier { }

# ---- small builders ----
function New-Lbl($caption, $x, $y, $w, $h, $color = $Text, $font = $null) {
    $l = New-Object Windows.Forms.Label -Property @{ Text = $caption; Location = (New-Object Drawing.Point($x, $y)); Size = (New-Object Drawing.Size($w, $h)); ForeColor = $color; BackColor = [Drawing.Color]::Transparent }
    if ($font) { $l.Font = $font }
    $l
}
function New-Badge($caption, $x, $y, $w, $h, $back, $fore = $White, $font = $null) {
    $l = New-Object Windows.Forms.Label -Property @{ Text = $caption; Location = (New-Object Drawing.Point($x, $y)); Size = (New-Object Drawing.Size($w, $h)); ForeColor = $fore; BackColor = $back; TextAlign = 'MiddleCenter' }
    if ($font) { $l.Font = $font }
    $l
}
function Set-Desc($key) {
    if ($key -and $labels.ContainsKey($key)) { $descTitle.Text = $labels[$key]; $descText.Text = if ($help[$key]) { $help[$key] } else { '' } }
}
function Hook-Help($ctl, $key) { $ctl.AccessibleDescription = $key; $ctl.Add_MouseEnter({ Set-Desc $this.AccessibleDescription }) }
function Get-Val($c) { if ($c -is [Windows.Forms.ComboBox]) { [string]$c.SelectedItem } else { [string]$c.Tag } }
function Set-Seg($p, $v) {
    $p.Tag = $v
    foreach ($b in $p.Controls) {
        $on = ($b.Tag -eq $v)
        $b.BackColor = if ($on) { $Red } else { $Panel }
        $b.ForeColor = if ($on) { $Ink } else { $Muted }
        $b.FlatAppearance.MouseOverBackColor = if ($on) { $Red } else { $Line }
    }
}
function Set-Val($key) {
    $c = $boxes[$key]; $items = $choices[$key]; $v = "$($s[$key])"
    $hit = $items | Where-Object { $_ -eq $v } | Select-Object -First 1
    if ($null -eq $hit) { $hit = $items[0] }
    if ($c -is [Windows.Forms.ComboBox]) { $c.SelectedItem = $hit } else { Set-Seg $c $hit }
}
function New-Segment($items, $x, $y) {
    $w = [math]::Min(420, 105 * $items.Count); $bw = [int]($w / $items.Count)
    $p = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point($x, $y)); Size = (New-Object Drawing.Size($w, 32)); BackColor = $Panel }
    $i = 0
    foreach ($it in $items) {
        $b = New-Object Windows.Forms.Button -Property @{ Text = $it; Tag = $it; Location = (New-Object Drawing.Point(($i * $bw), 0)); Size = (New-Object Drawing.Size($bw, 32)); FlatStyle = 'Flat'; ForeColor = $Muted; BackColor = $Panel; Font = $fSm; Cursor = [Windows.Forms.Cursors]::Hand }
        $b.FlatAppearance.BorderSize = 0
        $b.Add_Click({ Set-Seg $this.Parent $this.Tag; Show-Tier })
        $p.Controls.Add($b); $i++
    }
    $p
}
function New-Combo($items, $x, $y) {
    $c = New-Object Windows.Forms.ComboBox -Property @{ DropDownStyle = 'DropDownList'; Location = (New-Object Drawing.Point($x, $y)); Size = (New-Object Drawing.Size(420, 28)); FlatStyle = 'Flat'; BackColor = $Panel; ForeColor = $Text; DrawMode = 'OwnerDrawFixed'; ItemHeight = 24; Font = $fSm }
    $c.Items.AddRange([object[]]$items)
    $c.Add_DrawItem({
        param($sender, $e)
        if ($e.Index -lt 0) { return }
        $edit = ($e.State -band [Windows.Forms.DrawItemState]::ComboBoxEdit) -ne 0
        $sel = (($e.State -band [Windows.Forms.DrawItemState]::Selected) -ne 0) -and -not $edit
        $e.Graphics.FillRectangle($(if ($sel) { $brRed } else { $brPanel }), $e.Bounds)
        $r = New-Object Drawing.Rectangle(($e.Bounds.X + 8), $e.Bounds.Y, ($e.Bounds.Width - 8), $e.Bounds.Height)
        $col = if ($sel) { $Ink } elseif ($sender.Enabled) { $Text } else { $Muted }
        [Windows.Forms.TextRenderer]::DrawText($e.Graphics, [string]$sender.Items[$e.Index], $sender.Font, $r, $col, [Windows.Forms.TextFormatFlags]::VerticalCenter)
    })
    $c.Add_SelectedIndexChanged({ Show-Tier })
    $c
}

# ---- pages ----
$pagesHost = New-Object Windows.Forms.Panel -Property @{ Dock = 'Fill'; BackColor = $Bg }
function New-Page($title, $sub) {
    $p = New-Object Windows.Forms.Panel -Property @{ Dock = 'Fill'; AutoScroll = $true; BackColor = $Bg; Visible = $false; Tag = 96 }
    $p.Controls.Add((New-Lbl $title 34 20 520 40 $Text $fH1))
    $p.Controls.Add((New-Lbl $sub 38 60 820 26 $Muted $fSm))
    $line = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(34, 86)); Size = (New-Object Drawing.Size(820, 2)); BackColor = $Line }
    $p.Controls.Add($line)
    [void]$pages.Add($p); $pagesHost.Controls.Add($p)
    $p
}
function Add-RowBase($pg, $label, $key) {
    $y = [int]$pg.Tag; $pg.Tag = $y + 44
    $l = New-Lbl $label 32 ($y + 9) 210 24 $Text $fBase
    Hook-Help $l $key
    $ln = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(32, ($y + 43))); Size = (New-Object Drawing.Size(820, 1)); BackColor = $Line }
    $pg.Controls.AddRange(@($l, $ln))
    $labels[$key] = $label; $rowLabels[$key] = $l
    $y
}
function Add-Choice($pg, $label, $key, $items) {
    $y = Add-RowBase $pg $label $key
    $short = -not ($items | Where-Object { $_.Length -gt 12 })
    if ($items.Count -le 4 -and $short) { $c = New-Segment $items 250 ($y + 6); foreach ($b in $c.Controls) { Hook-Help $b $key } }
    else { $c = New-Combo $items 250 ($y + 7); $c.Add_GotFocus({ Set-Desc $this.AccessibleDescription }) }
    Hook-Help $c $key
    $pg.Controls.Add($c)
    $boxes[$key] = $c; $choices[$key] = $items
    Set-Val $key
}
function Add-Tool($pg, $caption, $desc, $action) {
    $y = [int]$pg.Tag; $pg.Tag = $y + 72
    $b = New-Object Windows.Forms.Button -Property @{ Text = $caption; Location = (New-Object Drawing.Point(32, ($y + 8))); Size = (New-Object Drawing.Size(170, 38)); FlatStyle = 'Flat'; BackColor = $Panel; ForeColor = $Text; Font = $fSm; Cursor = [Windows.Forms.Cursors]::Hand }
    $b.FlatAppearance.BorderSize = 0; $b.FlatAppearance.MouseOverBackColor = $Line
    $b.Add_Click($action)
    $d = New-Lbl $desc 218 ($y + 4) 602 64 $Muted $fSm
    $ln = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(32, ($y + 69))); Size = (New-Object Drawing.Size(820, 1)); BackColor = $Line }
    $pg.Controls.AddRange(@($b, $d, $ln))
}

# ---- Play ----
$pPl = New-Page 'Início' 'Seu núcleo, seu hardware e sua configuração de jogo.'
$hero = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(34, 108)); Size = (New-Object Drawing.Size(820, 216)); BackColor = $Card; BackgroundImageLayout = 'Stretch' }
$artBytes = [Convert]::FromBase64String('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')
$artStream = [IO.MemoryStream]::new([byte[]]$artBytes)
$sourceImage = [Drawing.Image]::FromStream($artStream)
$hero.BackgroundImage = [Drawing.Bitmap]::new($sourceImage)
$sourceImage.Dispose(); $artStream.Dispose()
$hero.Controls.Add((New-Badge 'VICE PREMIUM 3.0' 24 20 150 24 (Color-Hex '#0F2230') (Color-Hex '#67EDF4') $fBadge))
$hero.Controls.Add((New-Badge 'MIAMI NATIVE EDITION' 182 20 184 24 (Color-Hex '#40223A') (Color-Hex '#FF9FD0') $fBadge))
$hero.Controls.Add((New-Lbl 'N_VICE' 22 44 360 74 $White $fHero))
$hero.Controls.Add((New-Lbl 'Native translation engine com identidade visual mais premium, foco em clareza e acesso rápido às configurações principais.' 26 112 388 42 $White $fSm))
$hero.Controls.Add((New-Badge 'RUST' 26 166 66 22 (Color-Hex '#172337') $White $fBadge))
$hero.Controls.Add((New-Badge 'DIRECTX 12' 100 166 92 22 (Color-Hex '#172337') $White $fBadge))
$hero.Controls.Add((New-Badge 'DXIL' 200 166 62 22 (Color-Hex '#172337') $White $fBadge))
$hero.Controls.Add((New-Badge 'PIPELINES' 270 166 88 22 (Color-Hex '#172337') $White $fBadge))
$heroStat = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(544, 24)); Size = (New-Object Drawing.Size(248, 164)); BackColor = (Color-Hex '#0D1321') }
$heroStat.Controls.Add((New-Lbl 'PAINEL RÁPIDO' 16 14 180 18 (Color-Hex '#68EAF2') $fMono))
$heroStat.Controls.Add((New-Lbl 'Configuração ativa' 16 40 180 16 $Muted $fTiny))
$heroStat.Controls.Add((New-Lbl 'Miami Native / Premium' 16 56 214 22 $Text $fH2))
$heroStat.Controls.Add((New-Lbl 'Launcher' 16 88 80 16 $Muted $fTiny))
$heroStat.Controls.Add((New-Lbl $OptLauncherVersion 16 102 180 20 $Text $fSm))
$heroStat.Controls.Add((New-Lbl 'Meta' 16 126 80 16 $Muted $fTiny))
$heroStat.Controls.Add((New-Lbl '30 FPS estáveis' 16 140 160 18 $Green $fSm))
$hero.Controls.Add($heroStat)
$pPl.Controls.Add($hero)
$vramText = if ($hw.VramGB) { "$($hw.VramGB) GB VRAM" } else { 'VRAM unknown' }
$hwCard = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(34, 338)); Size = (New-Object Drawing.Size(820, 116)); BackColor = $Card }
$hwCard.Controls.Add((New-Badge 'HARDWARE DETECTADO' 18 16 160 24 (Color-Hex '#13243A') (Color-Hex '#67EDF4') $fBadge))
$hwCard.Controls.Add((New-Lbl $hw.Gpu 18 48 560 28 $Text $fH2))
$hwCard.Controls.Add((New-Lbl "$($hw.Gen)  |  $vramText  |  $($hw.RamGB) GB RAM  |  $($hw.Threads) threads" 18 76 620 22 $Text $fSm))
$hwCard.Controls.Add((New-Lbl $hw.Cpu 18 96 620 18 $Muted $fSm))
$hwHint = New-Lbl 'Perfil automático será ajustado com base nesses recursos.' 560 16 238 42 $Muted $fSm
$hwHint.TextAlign = 'TopRight'
$hwCard.Controls.Add($hwHint)
$pPl.Controls.Add($hwCard)

$fCard = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(34, 470)); Size = (New-Object Drawing.Size(820, 132)); BackColor = $Card }
$fCard.Controls.Add((New-Badge 'PASTA DO JOGO' 18 16 126 24 (Color-Hex '#13243A') (Color-Hex '#67EDF4') $fBadge))
$fCard.Controls.Add((New-Lbl 'Selecione a pasta que contém MicrosoftGame.Config e o executável do jogo.' 18 44 530 20 $Muted $fSm))
$gt = New-Object Windows.Forms.TextBox -Property @{ Text = $s.GameDir; Location = (New-Object Drawing.Point(18, 72)); Size = (New-Object Drawing.Size(652, 30)); BackColor = $Panel; ForeColor = $Text; BorderStyle = 'FixedSingle'; Font = $fSm }
$gb = New-Object Windows.Forms.Button -Property @{ Text = 'Procurar...'; Location = (New-Object Drawing.Point(682, 70)); Size = (New-Object Drawing.Size(118, 34)); FlatStyle = 'Flat'; BackColor = $Panel; ForeColor = $Text; Font = $fSm; Cursor = [Windows.Forms.Cursors]::Hand }
$gb.FlatAppearance.BorderSize = 0; $gb.FlatAppearance.MouseOverBackColor = $Line
$gb.Add_Click({ $d = New-Object Windows.Forms.FolderBrowserDialog; if ($d.ShowDialog() -eq 'OK') { $gt.Text = $d.SelectedPath } })
$folderStatus = New-Lbl '' 18 108 782 22 $Muted $fSm
$fCard.Controls.AddRange(@($gt, $gb, $folderStatus))
$pPl.Controls.Add($fCard)
function Update-Folder {
    $t = Read-TitleInfo $gt.Text.Trim()
    if ($t) { $folderStatus.ForeColor = $Green; $folderStatus.Text = "Encontrado: $($t.Exe)   |   title ID $($t.TitleId)" }
    else { $folderStatus.ForeColor = $Amber; $folderStatus.Text = "MicrosoftGame.Config não encontrado. Selecione a pasta correta do jogo." }
}
$gt.Add_TextChanged({ Update-Folder })

$pPl.Controls.Add((New-Lbl 'Perfis rápidos' 34 624 300 24 $Text $fH2))
$pPl.Controls.Add((New-Lbl 'Escolha o alvo principal do pacote. Ao selecionar um perfil, as opções dependentes voltam para Profile.' 38 650 760 20 $Muted $fSm))
$profCards = @(
    @{ K = 'High end'; T = "HIGH END`nSeries X, RT ativo, detalhes completos e foco em qualidade visual.`nIdeal para 12 GB+ VRAM e 24 GB+ RAM."; X = 34 },
    @{ K = 'Low end'; T = "LOW END`nSeries S, 1080p, FSR Performance e orçamento visual controlado.`nIdeal para 8 GB VRAM / 16 GB RAM."; X = 432 }
)
$profBtns = @()
foreach ($pr in $profCards) {
    $b = New-Object Windows.Forms.Button -Property @{ Text = $pr.T; Tag = $pr.K; Location = (New-Object Drawing.Point($pr.X, 682)); Size = (New-Object Drawing.Size(388, 108)); FlatStyle = 'Flat'; BackColor = $Card; ForeColor = $Text; Font = $fSm; TextAlign = 'MiddleLeft'; Cursor = [Windows.Forms.Cursors]::Hand }
    $b.Padding = New-Object Windows.Forms.Padding(18, 0, 12, 0)
    $b.FlatAppearance.BorderSize = 2; $b.FlatAppearance.MouseOverBackColor = $Panel
    $b.Add_Click({
        $s.Profile = $this.Tag
        $script:ready = $false
        try { foreach ($k in @($boxes.Keys)) { if ($choices[$k] -contains 'Profile') { $s[$k] = 'Profile'; Set-Val $k } } }
        finally { $script:ready = $true }
        Show-Tier
    })
    $pPl.Controls.Add($b); $profBtns += $b
}
$profNote = New-Lbl '' 38 798 782 22 $Muted $fSm
$pPl.Controls.Add($profNote)


# ---- Graphics ----
$pGr = New-Page 'Gráficos' 'Resolução, escalonamento e apresentação. Profile mantém o perfil.'
Add-Choice $pGr 'Console profile' 'Console' @('Profile', 'Series X', 'Series S')
Add-Choice $pGr 'Resolution' 'Resolution' @('Profile', 'Game', '4K', '1440p', '1080p', '936p', '720p')
Add-Choice $pGr 'Upscaler' 'Upscaler' @('Profile', 'Game', 'FSR', 'FSR 3.1', 'Safe (no host FSR)', 'XeSS', 'Off')
Add-Choice $pGr 'Upscale quality' 'UpscaleQuality' @('Profile', 'Quality', 'Balanced', 'Performance')
Add-Choice $pGr 'Ultrawide' 'Ultrawide' @('Off', 'Auto (this monitor)', '2560x1080 (21:9)', '3440x1440 (21:9)', '3840x1600 (21:9)', '5120x2160 (21:9)', '3840x1080 (32:9)', '5120x1440 (32:9)')
Add-Choice $pGr 'Frame rate cap' 'FrameRate' @('Profile', '30', '40', '60', 'Uncapped', '30 game, 60 shown')
Add-Choice $pGr 'Frame generation' 'FrameGen' @('Off', 'FSR 2x', 'XeSS 2x', 'XeSS 3x', 'XeSS 4x')
Add-Choice $pGr 'Anti-Lag 2 (AMD)' 'AntiLag' @('Off', 'On')
Add-Choice $pGr 'AMD crash fix' 'CrashFix' @('Auto', 'On (all AMD cards)', 'Off')

# ---- Detail ----
$pDe = New-Page 'Detalhes' 'Qualidade gráfica do jogo. Profile mantém a escolha do perfil.'
Add-Choice $pDe 'Textures' 'D_texture_detail' @('Profile', 'full', '1 level down', '2 levels down')
Add-Choice $pDe 'Texture streaming' 'D_texture_streaming_quality' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'World detail (LOD)' 'D_lod_scale' @('Profile', '0.5', '0.75', '1', '1.5')
Add-Choice $pDe 'Grass detail' 'D_grass_lod' @('Profile', '0.25', '0.5', '1', '1.5')
Add-Choice $pDe 'Small objects' 'D_small_cull_threshold' @('Profile', '0', '1', '2', '4')
Add-Choice $pDe 'Shadows' 'D_directional_shadow_quality' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'Reflections' 'D_reflection_quality' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'Global illumination' 'D_global_illumination_quality' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'Volumetrics (fog, clouds)' 'D_volumetrics_quality' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'Particles' 'D_particle_quality' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'Hair' 'D_hair_gpu_memory_budget' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'RT sun shadows' 'D_rt_directional_shadows' @('Profile', 'low', 'medium', 'high', 'ultra')
Add-Choice $pDe 'RT moving shadows' 'D_rt_dynamic_shadows' @('Profile', 'off', 'on')
Add-Choice $pDe 'Motion blur' 'D_motion_blur' @('Profile', 'off', 'on')
Add-Choice $pDe 'Sharpening' 'D_upscaler_sharpening' @('Profile', 'off', '0.2', '0.4', '0.6', '0.8')

# ---- System ----
$pSy = New-Page 'Sistema' 'Janela, controles, memória e políticas do núcleo.'
Add-Choice $pSy 'Window' 'Window' @('Borderless', 'Fullscreen', 'Windowed')
Add-Choice $pSy 'Title bar' 'CaptionStyle' @('Native theme', 'Original')
Add-Choice $pSy 'Controls' 'Controls' @('Auto', 'Mouse and keyboard', 'Controller only')
Add-Choice $pSy 'Button icons' 'Prompts' @('Auto', 'Keyboard', 'PlayStation', 'Xbox')
Add-Choice $pSy 'First-person view' 'FirstPerson' @('Off', 'On')
Add-Choice $pSy 'F3 overlay at start' 'Overlay' @('Off', 'On')
Add-Choice $pSy 'Shader compiles in play' 'Compile' @('Complete', 'Smooth')
Add-Choice $pSy 'Driver PSO concurrency' 'DriverPsoLimit' @('Auto', '1', '2', '4')
Add-Choice $pSy 'Historical PSO limit' 'PsoHotLimit' @('128', '256', '512')
Add-Choice $pSy 'Native memory profiler' 'NativeMemoryProfile' @('On', 'Off')
Add-Choice $pSy 'GPU allocator' 'GpuAllocator' @('Original', 'Adaptive')
Add-Choice $pSy 'Memory sharing' 'AliasPolicy' @('Buffers only', 'Safe (Off)')
Add-Choice $pSy 'Texture residency' 'TextureCache' @('Intelligent', 'Auto', '512 MiB', '1024 MiB')
Add-Choice $pSy 'Staging retention' 'StagingRetention' @('Adaptive', 'Original')
Add-Choice $pSy 'Storage type' 'StorageProfile' @('Original', 'HDD (SATA)', 'SSD (SATA)', 'SSD (NVMe)')
Add-Choice $pSy 'Resource I/O coalescing' 'TextureReadAhead' @('Auto', 'On', 'BCPack only', 'Off')
Add-Choice $pSy 'Mod menu (F7)' 'ModMenu' @('Off', 'On')
Add-Choice $pSy 'Intro videos' 'Intro' @('Skip', 'Play')
Add-Choice $pSy 'Crash data' 'CrashData' @('Off', 'On')
$pDiag = New-Page 'Diagnósticos' 'Opções de investigação; mantenha desativadas para uso normal.'
Add-Choice $pDiag 'GPU timings (diagnostic)' 'GpuTimings' @('Off', 'On')
Add-Choice $pDiag 'Precise frame wait (experimental)' 'PreciseFrameWait' @('Off', 'On')
$ey = Add-RowBase $pDiag 'Advanced switches' 'Extra'
$xt = New-Object Windows.Forms.TextBox -Property @{ Text = $s.Extra; Location = (New-Object Drawing.Point(250, ($ey + 8))); Size = (New-Object Drawing.Size(420, 28)); BackColor = $Panel; ForeColor = $Text; BorderStyle = 'FixedSingle'; Font = $fSm }
Hook-Help $xt 'Extra'
$xt.Add_TextChanged({ Show-Tier })
$pDiag.Controls.Add($xt)

# ---- Tools ----
$pCache = New-Page 'Cache' 'Compilação de shaders, diretórios e recuperação segura.'
$cacheLabel = New-Lbl '' 32 84 656 64 $Text $fSm
$pCache.Controls.Add($cacheLabel); $pCache.Tag = 154
Add-Tool $pCache 'Compile Shaders' "Precompile previously recorded pipelines with the game closed. Compute pipelines are scheduled first to reduce the long tail. Existing compatible entries are reused; new or rejected pipelines may still compile during play. Use the same cache folder and graphics settings." { Read-Form; Save-Settings $s; Start-Compile }
Add-Tool $pCache 'Fix Shaders' "Move the shader cache aside when the picture looks broken or the game crashes on load. The next start compiles everything again." { if ((Show-Msg 'Mover o cache para backup? A próxima execução poderá recompilar shaders.' 'YesNo' 'Warning') -eq 'Yes') { Reset-Shaders } }
Add-Tool $pCache 'Shader Cache Folder' "Where the compiled shaders are kept (several GB). Default: %LOCALAPPDATA%\jaxe\cache on C:. Pick a folder on another drive to copy missing cache entries there. The source is preserved; compatible entries can be reused." {
    Read-Form
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first.' 'OK' 'Warning' | Out-Null; return }
    $fd = New-Object Windows.Forms.FolderBrowserDialog -Property @{ Description = "Folder for the shader cache (now: $Cache)"; ShowNewFolderButton = $true }
    if ($fd.ShowDialog() -ne 'OK') { return }
    $new = Join-Path $fd.SelectedPath 'jaxe-cache'
    if ([IO.Path]::GetFullPath($new).TrimEnd([char]92) -ieq [IO.Path]::GetFullPath($Cache).TrimEnd([char]92)) { return }
    if (Test-Path -LiteralPath $Cache) { if ($f) { $f.Hide() }; $ok = Merge-Tree $Cache $new $true; if ($f) { $f.Show() }; if (-not $ok) { Show-Msg 'Moving the cache failed (disk full?). It stays where it was.' 'OK' 'Warning' | Out-Null; return } }
    else { New-Item -ItemType Directory -Force $new | Out-Null }
    $script:Cache = $new; $s.CacheDir = $new; Save-Settings $s
    Refresh-CachePanel; Show-Tier
    Show-Msg "The selected shader cache is now in $new. Original entries were preserved." | Out-Null
}
Add-Tool $pDiag '8 GB budget test' "Diagnostic only: toggle a 7168 MiB soft policy budget for this launcher session. It is not a physical VRAM cap. Automatic is restored when the launcher restarts." {
    Read-Form
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Close the game first.' 'OK' 'Warning' | Out-Null; return }
    $s.VramBudget = if ($s.VramBudget -eq '8 GB (diagnostic)') { 'Automatic' } else { '8 GB (diagnostic)' }
    Show-Tier
    Show-Msg "GPU memory profile: $($s.VramBudget). This applies to the next launch in this session." | Out-Null
}
Add-Tool $pDiag 'Version info' "Check the selected executable's OPT version, path and SHA-256. Refresh and copy the result without launching a game." { Show-OptIdentity }
Add-Tool $pDiag 'Save Logs' "Put the newest logs and settings into one zip on your desktop, for a bug report." { Save-Logs }
Add-Tool $pDiag 'Open Logs' "Every run writes a log and the exact settings it used. Attach these when reporting a problem." { New-Item -ItemType Directory -Force "$Root\logs" | Out-Null; Start-Process "$Root\logs" }
function Refresh-CachePanel {
    $cacheLabel.Text = "Diretório atual: $Cache`r`nPolítica: $($s.VramBudget) | Texturas: $($s.TextureCache)"
}
Add-Tool $pCache 'Abrir cache' 'Abre o diretório configurado no Explorer, sem alterar nenhum arquivo.' { if (Test-Path -LiteralPath $Cache -PathType Container) { Start-Process explorer.exe -ArgumentList ('"' + $Cache + '"') } else { Show-Msg 'O cache ainda não existe.' | Out-Null } }
Add-Tool $pCache 'Medir tamanho' 'Calcula o tamanho lógico e a quantidade de arquivos sob demanda, com o jogo fechado.' {
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Feche o jogo para medir o cache.' | Out-Null; return }
    if (-not (Test-Path -LiteralPath $Cache -PathType Container)) { Show-Msg 'O cache ainda não existe.' | Out-Null; return }
    try {
        $f.UseWaitCursor = $true; $f.Refresh()
        $measure = Get-ChildItem -LiteralPath $Cache -File -Recurse -ErrorAction Stop | Measure-Object Length -Sum
        Show-Msg ("Arquivos: {0:N0}`r`nTamanho lógico: {1:N2} GiB`r`n{2}" -f $measure.Count, ($measure.Sum / 1GB), $Cache) | Out-Null
    } catch { Show-Msg $_.Exception.Message 'OK' 'Warning' | Out-Null } finally { $f.UseWaitCursor = $false }
}
$pTo = New-Page 'Ferramentas' 'Saves, configurações e componentes locais.'
Add-Tool $pTo 'Reset Game Settings' "Put the in-game (F10) settings back to defaults. The launcher's choices stay." { Read-Form; Reset-GameSettings }
Add-Tool $pTo 'Import Save Folder' "Pick a folder (not zipped) that holds your save: the SARC0000~... folders, or a folder above them (a whole old install's data folder works). The save you have now is backed up first." { Read-Form; if (-not (Set-Title $s.GameDir)) { Show-Msg 'Pick the game folder first.' 'OK' 'Warning' | Out-Null; return }; $fd = New-Object Windows.Forms.FolderBrowserDialog -Property @{ Description = 'The folder that holds your save (SARC... folders inside)' }; if ($fd.ShowDialog() -eq 'OK') { Import-SaveFrom $fd.SelectedPath $false } }
Add-Tool $pTo 'Import Save' "Pick a zip holding your save (the SARC0000~... folders, at any depth), or the N_VICE.exe or jaxe.exe of another install to copy its save. Your current save is backed up first." { Read-Form; Import-Save }
Add-Tool $pTo 'Get XeSS' "Download and set up Intel XeSS (upscaler and frame generation) from Intel's own release, about 60 MB. Also happens by itself the first time XeSS is picked." { if (Get-Xess) { Show-Msg "Intel XeSS is set up in bin\xess. Pick XeSS under Graphics > Upscaler or Frame generation." | Out-Null } else { Show-Msg "XeSS could not be downloaded (offline?). Try again later." 'OK' 'Warning' | Out-Null } }
Add-Tool $pTo 'Mod Menu Update' "Get the newest Menyoo mod menu from its author's release page. Your menu config stays." { Check-ModMenu }
Add-Tool $pTo 'Export Settings' "Save all launcher settings to a file (to keep them, move them to another PC or share them). The game folder is left out; the shader cache folder too." {
    Read-Form; Save-Settings $s
    $d = New-Object Windows.Forms.SaveFileDialog -Property @{ Filter = 'jaxe settings (*.jaxe.ini)|*.jaxe.ini'; FileName = 'my-settings.jaxe.ini' }
    if ($d.ShowDialog() -ne 'OK') { return }
    $s.GetEnumerator() | Where-Object { $choices.Contains($_.Key) -and $_.Key -ne 'LauncherTheme' } | ForEach-Object { "$($_.Key)=$($_.Value)" } | Set-Content -LiteralPath $d.FileName -Encoding UTF8
    Show-Msg "Settings saved to $($d.FileName)." | Out-Null
}
Add-Tool $pTo 'Import Settings' "Load launcher settings from an exported file. Your game folder, shader cache folder and Advanced switches stay as they are." {
    $d = New-Object Windows.Forms.OpenFileDialog -Property @{ Filter = 'jaxe settings (*.jaxe.ini;*.ini)|*.jaxe.ini;*.ini' }
    if ($d.ShowDialog() -ne 'OK') { return }
    $n = 0
    # (Not $line: PowerShell names are case-blind, and the colour $Line that Set-Seg reads would be this line.)
    foreach ($entry in Get-Content -LiteralPath $d.FileName) {
        # Only settings with a fixed list of choices, and only values from that list: a shared file can't carry
        # Advanced switches (some name a DLL or a path to load) or anything else free-form.
        if ($entry -match '^(\w+)=(.*)$' -and $Matches[1] -ne 'LauncherTheme' -and $choices.Contains($Matches[1]) -and ($choices[$Matches[1]] -contains $Matches[2])) { $s[$Matches[1]] = $Matches[2]; $n++ }
    }
    if ($n -eq 0) { Show-Msg 'No jaxe settings found in that file.' 'OK' 'Warning' | Out-Null; return }
    $script:ready = $false
    try { foreach ($k in @($boxes.Keys)) { Set-Val $k } }
    finally { $script:ready = $true }
    Read-Form; Save-Settings $s; Show-Tier
    Show-Msg "$n settings loaded." | Out-Null
}
Add-Tool $pTo 'Check Updates' "Updates are disabled in this preview; no upstream release is installed." { Check-Update }

# ---- local benchmark / on-demand log parsing ----
$pPerf = New-Page 'Desempenho' 'Métricas reais do último log; nenhuma coleta ativa durante o jogo.'
$perfInfo = New-Lbl 'Clique em Atualizar para ler o último log local.' 32 86 656 52 $Muted $fSm
$pPerf.Controls.Add($perfInfo)
$metricLabels = @{}
$metricKeys = @('Mediana FPS','Mínima amostrada','Amostras >= 30 FPS','Preparação mediana','Pior ms/frame','Amostras válidas','Pico de RAM residente','Pico de VRAM local','Pico de GPU não local','Quadros até 33,33 ms','Pior 1% low por janela','Pausas de 100 ms ou mais')
for ($i=0; $i -lt $metricKeys.Count; $i++) {
    $x = 32 + ($i % 3) * 222; $y = 146 + [math]::Floor($i / 3) * 104
    $tile = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point($x,$y)); Size = (New-Object Drawing.Size(212,94)); BackColor = $Card }
    $tile.Controls.Add((New-Lbl $metricKeys[$i] 12 10 192 22 $Muted $fSm))
    $val = New-Lbl '--' 10 32 195 52 $Red $fMetric
    $tile.Controls.Add($val); $metricLabels[$metricKeys[$i]] = $val
    $pPerf.Controls.Add($tile)
}
$perfNote = New-Lbl 'Cenas com pelo menos 1.000 draws por quadro. O 1% low usa os quadros mais lentos de cada janela de 5 s com 100 ou mais quadros válidos. Os picos de memória incluem o carregamento.' 32 565 656 70 $Muted $fSm
$pPerf.Controls.Add($perfNote); $pPerf.Tag = 642
function Get-Median([double[]]$values) {
    $sorted = $values; [Array]::Sort($sorted); $n = $sorted.Length
    if ($n -eq 0) { return $null }
    $mid = [int][math]::Floor($n / 2)
    if ($n % 2) { return $sorted[$mid] }
    return (($sorted[($mid - 1)] + $sorted[$mid]) / 2)
}
function Refresh-Performance {
    if (Get-Process -Name N_VICE,Leonida,jaxe -ErrorAction SilentlyContinue) { Show-Msg 'Feche o jogo antes de ler o log.' | Out-Null; return }
    foreach ($v in $metricLabels.Values) { $v.Text = '--' }
    $logFile = Get-ChildItem -LiteralPath (Join-Path $Root 'logs') -Filter 'run-*.log.err' -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $logFile) { $perfInfo.Text = 'Nenhum log local encontrado. Execute o núcleo primeiro.'; return }
    $fps = New-Object 'System.Collections.Generic.List[double]'
    $prep = New-Object 'System.Collections.Generic.List[double]'
    $minFps = [double]::PositiveInfinity
    $maxFrame = 0.0
    $peaks = @{}
    $activeCount = 0L
    $within30 = 0L
    $longPauses = 0L
    $worstLow = [long]::MaxValue
    $worstPresentUs = 0L
    $memKeys = @{ working_set = 'Pico de RAM residente'; local_used = 'Pico de VRAM local'; nonlocal_used = 'Pico de GPU não local' }
    $memoryPattern = [regex]'\b(working_set|local_used|nonlocal_used)\s*=\s*(\d+)\b'
    $hits = 0
    $culture = [Globalization.CultureInfo]::InvariantCulture
    $pattern = [regex]'(?<fps>\d+(?:\.\d+)?) fps, (?<frame>\d+(?:\.\d+)?) ms/frame \((?<prep>\d+(?:\.\d+)?) ms preparing:.*?\), (?<draw>\d+) draws/frame'
    $reader = $null
    try {
        $f.UseWaitCursor = $true; $perfInfo.Text = "Lendo $($logFile.Name)..."; $perfInfo.Refresh()
        $reader = [IO.File]::OpenText($logFile.FullName)
        while ($null -ne ($logLine = $reader.ReadLine())) {
            $isMemory = $logLine.Contains('JAXE_OPT_MEMORY_SAMPLE')
            $isWindow = $logLine.Contains('N_VICE_ACTIVE_WINDOW')
            if (-not $isMemory -and -not $isWindow -and -not $logLine.Contains('draws/frame')) { continue }
            $clean = [regex]::Replace($logLine, '\x1b\[[0-9;]*m', '')
            if ($isWindow) {
                if ($clean -match 'active_frames=(\d+)\s+within_30=(\d+)\s+stalls_100ms=(\d+)\s+worst_us=(\d+)\s+low_1_millifps=(\d+)') {
                    $activeCount += [long]$Matches[1]
                    $within30 += [long]$Matches[2]
                    $longPauses += [long]$Matches[3]
                    $worstPresentUs = [Math]::Max($worstPresentUs,[long]$Matches[4])
                    if ([long]$Matches[5] -gt 0) { $worstLow = [Math]::Min($worstLow,[long]$Matches[5]) }
                }
                continue
            }
            if ($isMemory) {
                $noDxgi = $clean -match '\bdxgi_available\s*=\s*false'
                $noProcess = $clean -match '\bprocess_available\s*=\s*false'
                foreach ($field in $memoryPattern.Matches($clean)) {
                    $key = $field.Groups[1].Value
                    if (($key -eq 'working_set' -and $noProcess) -or ($key -ne 'working_set' -and $noDxgi)) { continue }
                    $bytes = 0L
                    if ([long]::TryParse($field.Groups[2].Value, [ref]$bytes) -and
                        (-not $peaks.ContainsKey($key) -or $bytes -gt $peaks[$key])) { $peaks[$key] = $bytes }
                }
                continue
            }
            $m = $pattern.Match($clean)
            if (-not $m.Success -or [int64]$m.Groups['draw'].Value -lt 1000) { continue }
            $v = [double]::Parse($m.Groups['fps'].Value,$culture)
            $fps.Add($v)
            $prep.Add([double]::Parse($m.Groups['prep'].Value,$culture))
            $minFps = [Math]::Min($minFps, $v)
            $maxFrame = [Math]::Max($maxFrame, [double]::Parse($m.Groups['frame'].Value,$culture))
            if ($v -ge 30) { $hits++ }
        }
        if ($activeCount -gt 0) {
            $metricLabels['Quadros até 33,33 ms'].Text = '{0:N1}%' -f (100.0 * $within30 / $activeCount)
            $metricLabels['Pausas de 100 ms ou mais'].Text = [string]$longPauses
        }
        if ($worstLow -lt [long]::MaxValue) {
            $metricLabels['Pior 1% low por janela'].Text = '{0:N1} FPS' -f ($worstLow / 1000.0)
        }
        foreach ($k in $peaks.Keys) {
            $metricLabels[$memKeys[$k]].Text = '{0:N2} GiB' -f ($peaks[$k] / 1GB)
        }
        if ($fps.Count -eq 0) { $perfInfo.Text = "$($logFile.Name) — sem amostras de FPS elegíveis."; return }
        $metricLabels['Mediana FPS'].Text = '{0:N1}' -f (Get-Median ($fps.ToArray()))
        $metricLabels['Mínima amostrada'].Text = '{0:N1}' -f $minFps
        $metricLabels['Amostras >= 30 FPS'].Text = '{0:N1}%' -f (100.0 * $hits / $fps.Count)
        $metricLabels['Preparação mediana'].Text = '{0:N1} ms' -f (Get-Median ($prep.ToArray()))
        $metricLabels['Pior ms/frame'].Text = '{0:N1} ms' -f $maxFrame
        $metricLabels['Amostras válidas'].Text = [string]$fps.Count
        $perfInfo.Text = "$($logFile.Name) | $($logFile.LastWriteTime)`r`n$hits de $($fps.Count) intervalos atingiram pelo menos 30 FPS."
        if ($activeCount -gt 0 -and $worstPresentUs -gt 0) {
            $late = $activeCount - $within30
            $peakMs = '{0:N2}' -f ($worstPresentUs / 1000.0)
            $perfInfo.Text = "$($logFile.Name) | $activeCount quadros analisados`r`n$late passaram de 33,33 ms. Pior quadro em $peakMs ms."
        }
    } catch { $perfInfo.Text = "Não foi possível ler o log: $($_.Exception.Message)" }
    finally { if ($reader) { $reader.Dispose() }; $f.UseWaitCursor = $false }
}
Add-Tool $pPerf 'Atualizar' 'Lê apenas o último run-*.log.err e calcula as métricas amostradas.' { Refresh-Performance }
Add-Tool $pPerf 'Abrir logs' 'Abre os registros locais para análise detalhada.' { New-Item -ItemType Directory -Force "$Root\logs" | Out-Null; Start-Process "$Root\logs" }

$pUpdates = New-Page 'Atualizações' 'Histórico local da versão instalada; sem atualização automática do upstream.'
foreach ($entry in @(
    @('Preview 76.2','Preparação antecipada por histórico, estados gráficos compartilhados e tempos por quadro.'),
    @('Preview 76.1','Alocação adaptativa, cache incremental e picos de RAM e VRAM em Desempenho.'),
    @('Launcher 2.0','Miami Native: interface, navegação, leitura de logs e acompanhamento do processo.'),
    @('Preview 26','Planejamento de cópias na stack, contabilização em passagem única e buscas por hash.'),
    @('Preview 25','Compactação de intervalos in-place e caminho rápido para intervalo único.'),
    @('Previews 23–24','Otimização seletiva de shaders e agendamento local de valores; experimentais.'),
    @('Previews 19–22','Recuperação de cache, SingleFlight, estados D3D12 e Copy Queue.')
)) {
    $y = [int]$pUpdates.Tag; $pUpdates.Tag = $y + 76
    $tile = New-Object Windows.Forms.Panel -Property @{ Location = (New-Object Drawing.Point(32,$y)); Size = (New-Object Drawing.Size(656,66)); BackColor = $Card }
    $tile.Controls.Add((New-Lbl $entry[0] 12 7 624 22 $Red $fH2)); $tile.Controls.Add((New-Lbl $entry[1] 12 30 624 34 $Text $fSm)); $pUpdates.Controls.Add($tile)
}
Add-Tool $pUpdates 'Verificar arquivos' 'Verifica presença do núcleo, configuração e executável do jogo. Não é uma verificação de hashes do pacote.' {
    Read-Form
    $title = Read-TitleInfo $s.GameDir
    $coreOk = Test-Path -LiteralPath $Exe -PathType Leaf
    $configOk = $null -ne $title
    $gameOk = $false
    if ($configOk) { $gameOk = Test-Path -LiteralPath (Join-Path $s.GameDir $title.Exe) -PathType Leaf }
    $report = "N_VICE.exe: $(if ($coreOk) {'encontrado'} else {'ausente'})`r`nMicrosoftGame.Config: $(if ($configOk) {'lido'} else {'ausente ou inválido'})`r`nExecutável do jogo: $(if ($gameOk) {'encontrado'} else {'ausente'})`r`n`r`nVerificação de presença, não de integridade criptográfica."
    Show-Msg $report 'OK' $(if ($coreOk -and $configOk -and $gameOk) {'Information'} else {'Warning'}) | Out-Null
}
Add-Tool $pUpdates 'Versão real' 'Confere o executável instalado, versão e SHA-256.' { Show-OptIdentity }

$pLooks = New-Page 'Aparência' 'Temas locais. A seleção é aplicada ao reabrir o launcher.'
Add-Choice $pLooks 'Tema visual' 'LauncherTheme' @('Ocean Drive','Midnight','AMOLED')
$labels['LauncherTheme'] = 'Tema visual'; $help['LauncherTheme'] = 'Altera apenas a interface. Nenhuma variável de execução do núcleo é modificada.'
Add-Tool $pLooks 'Salvar tema' 'Salva o tema e todas as preferências. Feche e reabra o launcher para aplicar.' { Read-Form; Save-Settings $s; Show-Msg 'Tema salvo. Reabra o launcher para aplicar.' | Out-Null }

# ---- live summary ----
function Read-Form {
    foreach ($k in $boxes.Keys) { $s[$k] = Get-Val $boxes[$k] }
    $s.GameDir = $gt.Text.Trim(); $s.Extra = $xt.Text.Trim()
}
function Show-Tier {
    if (-not $script:ready) { return }
    Read-Form
    $prof = Get-Profile $hw $s
    foreach ($b in $profBtns) { $b.FlatAppearance.BorderColor = if ($b.Tag -eq $prof) { $Red } else { $Line } }
    $profNote.Text = if ($s.Profile -eq 'Auto') { "Perfil automático: $prof. Clique em um cartão para escolher." } else { '' }
    $boxes['UpscaleQuality'].Enabled = ($s.Upscaler -ne 'Off' -and $s.Upscaler -ne 'Game')
    $tierl.Text = (Get-Launch $hw $s).Summary
}

# ---- help panel ----
$descPanel = New-Object Windows.Forms.Panel -Property @{ Dock = 'Bottom'; Height = 112; BackColor = $Card }
$descTitle = New-Lbl 'Ajuda da configuração' 34 12 640 22 $Text $fH2
$descText = New-Lbl 'Passe o mouse sobre uma opção para ver sua função.' 34 38 820 64 $Muted $fSm
$descText.Anchor = 'Top, Left, Right'; $descTitle.Anchor = 'Top, Left, Right'
$descPanel.Controls.AddRange(@($descTitle, $descText))

# ---- persistent footer ----
$bar = New-Object Windows.Forms.Panel -Property @{ Dock = 'Bottom'; Height = 132; BackColor = $Side }
$bar.Controls.Add((New-Lbl 'CONFIGURAÇÃO DE LANÇAMENTO' 28 10 680 18 $Red $fMono))
$tierl = New-Lbl '' 28 30 860 76 $Text $fSm
$tierl.Anchor = 'Top, Left, Right'; $bar.Controls.Add($tierl)
$script:launchStatus = New-Lbl 'Meta: 30 FPS estáveis' 28 108 860 18 $Muted $fMono
$script:launchStatus.Anchor = 'Bottom, Left, Right'; $bar.Controls.Add($script:launchStatus)
$script:sessionProcess = $null
$sessionTimer = New-Object Windows.Forms.Timer -Property @{ Interval = 2000 }
$play = New-Object Windows.Forms.Button -Property @{ Text = 'JOGAR'; Location = (New-Object Drawing.Point(18, 10)); Size = (New-Object Drawing.Size(192, 52)); FlatStyle = 'Flat'; BackColor = $Red; ForeColor = $Ink; Font = (New-Object Drawing.Font('Segoe UI Semibold', 16)); Cursor = [Windows.Forms.Cursors]::Hand }
$play.FlatAppearance.BorderSize = 0; $play.FlatAppearance.MouseOverBackColor = $Pink
$play.Add_Click({
    $play.Enabled = $false
    try {
        Read-Form; Save-Settings $s
        if (-not (Read-TitleInfo $s.GameDir)) { Select-Page 0 }
        Start-Game $s $hw
        if ($script:sessionProcess) {
            Set-LaunchStatus "Processo iniciado | PID $($script:sessionProcess.Id)"
            $script:sessionStarted = Get-Date
            $play.Text = 'EM EXECUÇÃO'; $sessionTimer.Start()
            $f.WindowState = 'Minimized'
        } else { Set-LaunchStatus 'Inicialização não concluída.'; $play.Enabled = $true }
    } catch {
        Set-LaunchStatus 'Falha na inicialização.'; $play.Enabled = $true
        Show-Msg $_.Exception.Message 'OK' 'Error' | Out-Null
    }
})
$sessionTimer.Add_Tick({
    if (-not $script:sessionProcess) { $sessionTimer.Stop(); return }
    try { $ended = $script:sessionProcess.HasExited } catch { $ended = $true }
    if ($ended) {
        $sessionTimer.Stop(); $code = 'indisponível'
        try { $code = $script:sessionProcess.ExitCode } catch { }
        $script:sessionProcess.Dispose(); $script:sessionProcess = $null
        $play.Enabled = $true; $play.Text = 'JOGAR'
        $elapsed = (Get-Date) - $script:sessionStarted
        Set-LaunchStatus ("Processo encerrado | {0:hh\:mm\:ss} | código {1}" -f $elapsed, $code)
        $f.WindowState = 'Normal'
    } elseif ($f.WindowState -ne 'Minimized') {
        $elapsed = (Get-Date) - $script:sessionStarted
        Set-LaunchStatus ("Processo ativo | PID {0} | {1:hh\:mm\:ss}" -f $script:sessionProcess.Id, $elapsed)
    }
})
# ---- sidebar ----
$sidebar = New-Object Windows.Forms.Panel -Property @{ Dock = 'Left'; Width = 232; BackColor = $Side }
$playHost = New-Object Windows.Forms.Panel -Property @{ Dock = 'Bottom'; Height = 126; BackColor = $Side }
$playHost.Controls.Add($play)
$saveBtn = New-Object Windows.Forms.Button -Property @{ Text = 'SALVAR CONFIGURAÇÕES'; Location = (New-Object Drawing.Point(18,72)); Size = (New-Object Drawing.Size(192,34)); FlatStyle = 'Flat'; BackColor = $Panel; ForeColor = $Text; Font = $fSm; Cursor = [Windows.Forms.Cursors]::Hand }
$saveBtn.FlatAppearance.BorderSize = 0; $saveBtn.FlatAppearance.MouseOverBackColor = $Line
$saveBtn.Add_Click({ try { Read-Form; Save-Settings $s; Set-LaunchStatus 'Configurações salvas.' } catch { Show-Msg $_.Exception.Message 'OK' 'Error' | Out-Null } })
$playHost.Controls.Add($saveBtn); $sidebar.Controls.Add($playHost)
$sidebar.Controls.Add((New-Lbl 'N_VICE' 18 14 190 44 $Red (New-Object Drawing.Font('Segoe UI Semibold', 28, [Drawing.FontStyle]::Italic))))
$sidebar.Controls.Add((New-Lbl 'VICE PREMIUM / 3.0' 22 60 190 18 $Pink $fMono))
$sidebar.Controls.Add((New-Lbl "Launcher $OptLauncherVersion" 22 84 190 18 $Muted $fTiny))
$optCoreLabel = New-Lbl 'Core: checking...' 22 102 190 32 $Amber $fTiny
$sidebar.Controls.Add($optCoreLabel)
$sidebar.Controls.Add((New-Badge 'MIAMI NATIVE' 22 138 96 22 (Color-Hex '#13243A') (Color-Hex '#67EDF4') $fBadge))
$sidebar.Controls.Add((New-Badge 'SERIES S/X' 124 138 88 22 (Color-Hex '#40223A') (Color-Hex '#FF9FD0') $fBadge))
$accent = New-Object Windows.Forms.Panel -Property @{ Size = (New-Object Drawing.Size(4, 42)); BackColor = $Pink; Location = (New-Object Drawing.Point(0, 180)) }
$sidebar.Controls.Add($accent)
# Actual creation order is independent of visible navigation order.
$navTargets = @($pPl,$pGr,$pDe,$pSy,$pPerf,$pCache,$pTo,$pDiag,$pUpdates,$pLooks)
$navNames = @('01   ⌂  Início','02   ▣  Gráficos','03   ≡  Detalhes','04   ⚙  Sistema','05   ◔  Desempenho','06   ◫  Cache','07   🛠  Ferramentas','08   ◎  Diagnósticos','09   ↑  Atualizações','10   ✦  Aparência')
for ($i = 0; $i -lt $navNames.Count; $i++) {
    $index = [int]$pages.IndexOf($navTargets[$i])
    $nb = New-Object Windows.Forms.Button -Property @{ Text = $navNames[$i]; Tag = $index; Location = (New-Object Drawing.Point(0, (180 + 42 * $i))); Size = (New-Object Drawing.Size(232, 42)); FlatStyle = 'Flat'; BackColor = $Side; ForeColor = $Muted; Font = $fNav; TextAlign = 'MiddleLeft'; Cursor = [Windows.Forms.Cursors]::Hand }
    $nb.Padding = New-Object Windows.Forms.Padding(20, 0, 0, 0)
    $nb.FlatAppearance.BorderSize = 0; $nb.FlatAppearance.MouseOverBackColor = $Panel
    $nb.Add_Click({ Select-Page $this.Tag })
    $sidebar.Controls.Add($nb); [void]$navBtns.Add($nb)
}
$accent.BringToFront()
function Select-Page($i) {
    for ($j=0; $j -lt $pages.Count; $j++) { $pages[$j].Visible = ($j -eq $i) }
    $pages[$i].BringToFront()
    foreach ($nb in $navBtns) {
        $on = ($nb.Tag -eq $i)
        $nb.ForeColor = if ($on) { $Red } else { $Muted }
        $nb.BackColor = if ($on) { $Panel } else { $Side }
        if ($on) { $accent.Top = $nb.Top }
    }
    $descPanel.Visible = ($pages[$i] -in @($pGr,$pDe,$pSy,$pDiag,$pLooks))
    if ($pages[$i] -eq $pCache) { Refresh-CachePanel }
}

# ---- form ----
$f = New-Object Windows.Forms.Form -Property @{ Text = "N_VICE | Vice Premium 3.0 | Core: checking"; ClientSize = (New-Object Drawing.Size(1200, 880)); FormBorderStyle = 'Sizable'; MaximizeBox = $true; MinimumSize = (New-Object Drawing.Size(1160, 820)); BackColor = $Bg; ForeColor = $Text; Font = $fBase }
$ico = Join-Path $Root 'N_VICE.ico'
if (Test-Path -LiteralPath $ico) { $f.Icon = New-Object Drawing.Icon($ico) }
New-DesktopShortcut $s
$f.Controls.Add($pagesHost)
$f.Controls.Add($descPanel)
$f.Controls.Add($bar)
$f.Controls.Add($sidebar)
$f.Add_FormClosing({ try { Read-Form; Save-Settings $s } catch { }; $sessionTimer.Stop(); $sessionTimer.Dispose(); if ($script:sessionProcess) { $script:sessionProcess.Dispose(); $script:sessionProcess = $null } })
$f.Add_Shown({ Refresh-OptIdentity })
$f.Add_Shown({ try { $v = 1; foreach ($a in 20, 19) { [void][jaxeLauncher.Dwm]::DwmSetWindowAttribute($f.Handle, $a, [ref]$v, 4) } } catch { } })

$script:ready = $true
Update-Folder
Select-Page 0
Show-Tier
$work = [Windows.Forms.Screen]::PrimaryScreen.WorkingArea
if ($f.Height -gt $work.Height) { $f.Height = $work.Height }
$f.StartPosition = 'Manual'
$f.Location = New-Object Drawing.Point(($work.X + [math]::Max(0, ($work.Width - $f.Width) / 2)), ($work.Y + [math]::Max(0, ($work.Height - $f.Height) / 2)))
[void]$f.ShowDialog()
$hero.BackgroundImage.Dispose(); $brRed.Dispose(); $brPanel.Dispose()
[Environment]::Exit(0)
} catch {
    [void][Windows.Forms.MessageBox]::Show("The launcher hit an error:`n`n$($_.Exception.Message)`n`n$($_.InvocationInfo.PositionMessage)", 'N_VICE Launcher 3.0', 'OK', 'Error')
    [Environment]::Exit(1)
}
