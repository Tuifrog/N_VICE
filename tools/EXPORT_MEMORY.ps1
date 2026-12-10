param(
    [Parameter(Mandatory=$true)][string]$Log,
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Log -PathType Leaf)) { throw 'Log not found.' }
if (-not $Out) { $Out = "$Log.memory.csv" }
if ([IO.Path]::GetFullPath($Log) -ieq [IO.Path]::GetFullPath($Out)) { throw 'Output must not overwrite the log.' }
$fields = @('sample_ms','local_used','local_budget','nonlocal_used','nonlocal_budget','private_bytes','working_set','accounted_card','accounted_pc','free_card_heaps','free_pc_heaps','upload_pc','readback_pc','copies_pc','copies_card','mapped_windows','mapped_fallbacks','pso_queue_bytes','pso_queue_peak','pso_loaded','pso_made','pso_written','pso_write_failed','kept_graphics','kept_compute','released_warm','pending','dxil_hits','dxil_misses','unaccounted_local','accounted_over_local','streamed_card','textures_card','geometry_card','raytracing_card','bind_card','fed_card','alias_card','kept_texture_bytes','kept_texture_count','indexed_texture_count','retiring_texture_estimate','idle_texture_drops','idle_texture_dropped_bytes','idle_cache_limit','idle_texture_hits','recent_eviction_rerequests','recent_eviction_rerequest_bytes','retire_pending','retire_eligible','overlap_asks','overlap_padding','overlap_bytes','taken_buffers','taken_bytes','stale_reads','stale_bytes','private_resident_bytes','pager_commit_accounted','cpu_texture_discard_bytes_total','cpu_texture_reset_bytes_total','cpu_texture_refused_bytes_total','cpu_texture_partial_page_bytes_total','staging_rewinds_total','staging_install_avoided_events','staging_installed_total','cpu_spare_heap_trim_bytes_total','textures_pc','streamed_pc','geometry_pc','fed_pc','raytracing_pc','bind_pc','framegen_pc','sharpen_pc','diagnostics_pc','alias_pc','unattributed_local','policy_target','over_policy_target','retained_graphics','retained_compute','released_warm_total','view_heaps_created','view_slots_created','sampler_heaps_created','sampler_slots_created','other_visible_heaps_created','other_visible_slots_created','cpu_heaps_created','cpu_slots_created','query_heaps_created','query_slots_created','soft_evictions','soft_eviction_bytes','real_pressure_frames','thrash_frames','reuse_protected','budget_hint','card_heap_count','card_heap_reserved','card_heap_free','card_heap_empty','card_heap_partial_free','card_heap_free_outside_largest_per_heap','card_heap_largest_partial_range','card_heap_create_calls','card_heap_create_us','card_heap_create_max_us','card_heaps_created','card_heaps_created_bytes','card_spares_trimmed','card_spare_trim_bytes','texture_block_bytes','texture_heap_reserved','texture_heap_taken','texture_heap_free')
$rows = @(Get-Content -LiteralPath $Log | ForEach-Object {
    $line = $_ -replace '\x1b\[[0-?]*[ -/]*[@-~]', ''
    if ($line -match 'N_VICE_NATIVE_MEMORY_SAMPLE') { $kind = 'NATIVE' }
    elseif ($line -match 'N_VICE_GPU_ALLOCATOR') { $kind = 'ALLOCATOR' }
    elseif ($line -match 'N_VICE_TEXTURE_PRESSURE') { $kind = 'PRESSURE' }
    elseif ($line -match 'JAXE_OPT_(MEMORY|TEXTURE|UNIFIED)_SAMPLE') { $kind = $Matches[1] }
    else { return }
    $row = [ordered]@{ Timestamp = ($line -split '\s+')[0]; Kind = $kind; dxgi_available = ''; process_available = ''; private_resident_available = ''; enabled = ''; pressure_latched = ''; thrash_active = ''; adaptive = '' }
    foreach ($field in @('dxgi_available','process_available','private_resident_available','enabled','pressure_latched','thrash_active','adaptive')) { if ($line -match "\b${field}=(true|false)") { $row[$field] = $Matches[1] } }
    foreach ($field in $fields) {
        $row[$field] = $null
        if ($line -match "\b${field}=(\d+)") { $row[$field] = [uint64]$Matches[1] }
    }
    [pscustomobject]$row
})
if ($rows.Count -eq 0) { throw 'No JAXE_OPT memory, texture, unified or native samples found. Enable JAXE_OPT_MEMORY_LOG=1 and Info logging.' }
$rows | Export-Csv -LiteralPath $Out -NoTypeInformation -Encoding UTF8
Write-Host "Records (memory + texture + unified + native + pressure + allocator): $($rows.Count); CSV: $Out"
foreach ($field in @('local_used','nonlocal_used','private_bytes','working_set','private_resident_bytes','pso_queue_bytes')) {
    $valid = @($rows | Where-Object { $null -ne $_.$field -and $(if ($field -in 'local_used','nonlocal_used') { $_.dxgi_available -eq 'true' } elseif ($field -eq 'private_resident_bytes') { $_.private_resident_available -eq 'true' } elseif ($field -in 'private_bytes','working_set') { $_.process_available -eq 'true' } else { $true }) })
    if ($valid.Count -gt 0) {
        $peak = ($valid | Measure-Object -Property $field -Maximum).Maximum
        $delta = [double]$valid[-1].$field - [double]$valid[0].$field
        Write-Host ('{0}: peak {1:N1} MiB; last-first {2:N1} MiB' -f $field, ($peak/1MB), ($delta/1MB))
    }
}
