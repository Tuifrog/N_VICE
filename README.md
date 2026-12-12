# N_VICE

Development preview 0.6.0-preview.42. Unofficial fork of JAXE. Licensed under GPL-3.0-or-later; see LICENSE, README.upstream.md and third-party notices. Use synthetic or authorized workloads. Historical development reports remain in prior source archives.

## Build (Windows x64 / MSVC)

Install the Rust toolchain specified in rust-toolchain.toml, Visual Studio C++ tools, Windows SDK and DXC. From the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\release\Build-N_VICE.ps1
.\release\bin\N_VICE.exe opt-version
```

Expected identity: `JAXE_OPT_VERSION=0.6.0-preview.42`. Launch `release/N_VICE Launcher.cmd`. The bundled runtime DLLs and shader snapshots originate from the user-supplied binary JAXE v2026.12.06.13 archive. The executable is built locally; the build helper copies newly built replacement shaders. Original artwork is retained in assets/TG.webp and release/N_VICE.ico. Third-party licenses apply; verify redistribution rights before publishing. No original executable, saves or optional mod menu are bundled.

## Preview 15 — consolidated launcher and memory policy

The launcher fixes Hybrid preparation, adaptive scheduling and queue control, native metadata/root reuse, early blob-only skip, cost history, legacy blob fallback and Mesh Pipeline Library. Retired INI values migrate to supported choices; old advanced switches cannot override those consolidated modes. The previous 8 GB test is no longer selected automatically from a saved INI: Automatic follows DXGI, while Tools > 8 GB budget test toggles a session-only diagnostic that requests 7168 MiB as a soft target, not a physical cap. Driver concurrency remains configurable up to four. Existing saves, caches and graphics choices are unchanged.

Memory sharing offers Buffers only (new launcher default) and Safe (Off). The Rust core rejects all legacy texture-alias policies, including the former environment switch. Direct launches default to Safe. Buffers only still requires longer validation of resource coherency. The compact allocator remains available and uses bounded best-fit among eligible free ranges in its own buffer heaps; no live relocation, fence changes or new third-party allocator changes. Texture residency retains Intelligent/Auto and explicit cache-size choices. The original allocator remains a control option. No new documentation files were added.

Compare Safe and Buffers only on identical authorized or synthetic workloads; check visual correctness, peak memory, frametime and allocator diagnostics. Actual physical 8 GiB support, texture heap defragmentation, full cross-queue barrier validation, and FPS gains are not established. Windows compilation and GPU validation are pending.

## Preview 16 — IR optimizer V3

Integer mask chains and equivalent integer comparisons are simplified with pass bit 128 (enabled by default). The optimizer reuses the dominator tree until the CFG changes and compacts instruction lists in place. Floating-point, wave and memory semantics are unchanged by the new pass. Existing `JAXE_SHADER_OPT=127` in Advanced switches selects the previous pass set for differential tests; unset or 255 selects all. The translation cache is keyed by the source and pass mask: old entries remain on disk, but changed translations must be compiled again.

With the existing memory profiler enabled, `N_VICE_TRANSLATION_IR` records cumulative IR instruction counts, worker time for dominance, merge, prune and dead-code removal, rounds, tree builds and mask-chain rewrites. These are not GPU instruction counts or GPU execution time. Run `cargo test -p jaxe-shader --lib emit::bitcode::opt::tests` on the configured Windows Rust toolchain. Compare equivalent synthetic or authorized workloads; measure warm runs separately from cold runs. No memory-policy or launcher controls were changed.

## Preview 18 — translation recovery

The shader translator sources, cache encoder and fingerprint implementation are restored byte for byte from Preview 16. This deliberately withdraws Preview 17's new wave specialization and wave rewrite pass, rather than attempting to serve incompatible translations. Existing Preview 16 entries are eligible under the same host, settings, rules, features and cache directory; Preview 17 entries remain untouched. The native descriptor overflow checks from Preview 17 are retained. The runtime adaptive scheduler admits at most one additional background worker slot while rendering is actively waiting (already-running jobs are not interrupted and requested work remains eligible). The launcher drops the retired explicit 511/0x1ff mask, leaving other advanced settings unchanged. Use Tools > Compile Shaders if compatible entries are missing. IR merge changes and selective invalidation are deferred until an independently validated equivalence/cache strategy exists. No new configuration controls. Windows build and GPU tests pending.

## Preview 19 — translation performance / 30 FPS target

Merge now shortens replacement chains and uses single-entry hash table lookups; it does not introduce new shader rewrites. The DXIL cache tries compatible Preview 16/18 entries read-only using the original full fingerprint inputs, then uses the new fingerprint for all new translations. The source guard fails closed if a reviewed file changes. Set `N_VICE_LEGACY_DXIL_READ=0` only for an isolated cold translation diagnostic; it also disables legacy metadata fingerprint reuse. The `.inc` files are required historical fingerprint inputs, not reports. The metadata format/analysis are unchanged. Cache conversions for the same missing key coalesce within a process/cache instance; distinct keys can proceed independently. New logs: `N_VICE_CACHE_COMPATIBILITY`, `N_VICE_CACHE_SINGLEFLIGHT`, `legacy_hits` in `N_VICE_TRANSLATION_CACHE`. The default Profile frame cap is 30 FPS (no new launcher setting; explicit frame rate settings retained). This is a cap, not a guarantee of sustained performance. Keep graphics settings unchanged for comparison. Windows compilation and GPU validation remain pending.

## Preview 20 — command recording / 30 FPS target

Elide identical topology, non-empty viewport and scissor commands only on the same host list generation, with no pending depth-plane pass. Fixed state is replayed after list cuts and foreign passes. Float comparisons are bit-exact. No descriptor, shader, synchronization, resource lifetime or graphics quality changes. `N_VICE_COMMAND_STATE` reports skipped calls per reporting interval. Advanced switch `N_VICE_FIXED_STATE_DEDUP=0` disables the optimization for an isolated comparison; no additional normal launcher option. Existing GPU timings (diagnostic) emits `N_VICE_GPU_EXECUTION` with measured zone totals per queue and top zones; queue times can overlap and do not represent a frame's critical path. Keep it Off for normal performance tests. Compare the same scene and settings, warm cache, with an uncapped diagnostic as well as the 30 FPS cap. Register pressure and descriptor coherence work remain pending. Windows compilation and GPU validation remain pending.

## Preview 21 — copy submission scheduling

Small disjoint copy batches bypass interval-map planning. Adjacent regions of the same upload and destination buffer within one original run are combined only with exact source/destination adjacency, equal class and checked arithmetic. The original run cuts, order, resource lifetimes and fences remain intact. Signal the copy queue after the last current upload batch, before remaining preparation; the existing wait path still signals later copies and checks the latest fence. `N_VICE_COPY_SCHEDULING` reports logical and recorded regions, merged regions, early signals, CPU preparation/recording time and wait counts. Advanced switch `N_VICE_COPY_SCHEDULING=0` restores the previous planning, recording and signal timing for controlled A/B tests. No shader/cache changes, new launcher options, frame clock changes or descriptor alignment changes. Compare identical authorized/synthetic workloads, with GPU timings off for FPS and on separately for queue gaps. Windows build and GPU validation pending.

## Preview 22 — urban CPU preparation

Reuse CPU-only descriptor fixup scratch vectors, iterate active vertex input slots in ascending order, and avoid table-list searches for other root kinds. No descriptor resolution or resource refresh is skipped. Copy span planning keeps up to eight merge keys inline, spilling only for longer ranges; reporting counters are aggregated by class per submitted run (the existing copy-scheduling diagnostic switch controls counter aggregation). New fields in `N_VICE_COPY_SCHEDULING`: `copy_class_atomic_updates` and `copy_class_atomic_updates_before`. Counters measure reporting overhead, not GPU copy work. No new launcher options, shader changes, cache fingerprint changes, fences or graphics quality changes. Windows compilation and GPU performance validation pending; compare identical urban workloads, with timings off and on in separate runs.

## Preview 23 — selective native execution experiment

Exact integer strength reduction (unsigned division/remainder and integer multiply by powers of two) and opposite logical-shift folding are enabled for three measured compute program hashes only, with the default optimization mask. No wave, floating-point, memory, or barrier changes. The cache bypasses older translations for those programs only; for other programs it reads the exact Preview 18 and Preview 22 namespaces under matching settings. `N_VICE_GPU_EXEC_V4=0` in Advanced switches disables the experiment and restores access to earlier entries without deleting any cache. New keys include this switch. `N_VICE_TRANSLATION_IR` adds execution_selected, execution_modules, execution_rewrites and execution_v4. No GPU performance gain is assumed: compare identical warm runs, profiling enabled separately. Windows compilation and driver validation pending.

## Preview 24 — local lifetime scheduling

A bounded, single-use i32 scheduling pass runs only for two measured compute hashes (915ed81ea580a276 and 2dc364df5d3278b8), with no memory, wave, call or barrier motion. This is an IR lifetime proxy, not a physical register measurement. Preview 23 fingerprint inputs are retained for unaffected programs. `N_VICE_GPU_EXEC_V5=0` in Advanced switches disables the pass. Submission wait indexing and span collection preserve the existing dependencies. No new normal launcher options. Windows build and GPU performance validation pending.

## Preview 25 -- allocation-free range fast paths

Single-range copy tracking avoids tree allocation, the reverse-pass map is reused for forward planning, joined ranges compact in place, and flights without closed ranges borrow their declared ranges during retirement. Copy ordering, ownership, fences, shader translation and cache fingerprint inputs are unchanged. No new launcher settings. GPU performance and Windows build require local validation.

## Preview 26 -- copy planning and recording overhead

Small disjoint batches use stack locations and indices; larger/conflicting batches retain the original planner and run boundaries. Copy destination and refresh-index maps use the existing pointer-key hasher, with one lookup per common non-conflicting insertion. Logical copy statistics accumulate while recording merged regions instead of rescanning the run; class totals still publish after submission. Input byte summation moves into planning, so compare combined plan and record CPU time rather than either alone. No changes to shader translation, cache keys, synchronization, GPU commands or launcher options. Windows build and controlled GPU tests pending.

## Preview 27 — descriptor preparation / counted endpoints

Keep the common single distinct endpoint of a watched buffer span inline instead of allocating a B-tree node; promote to the original counted tree when more than one distinct endpoint is observed. Duplicate counts, minimum and maximum endpoints, missing-key behavior and refresh iteration order are preserved. Reuse bounded CPU snapshot capacity after each heap pass, dropping all snapshot resource references immediately; sum bytes while collecting spans. No changes to shader translation, fingerprints, descriptor resolution, GPU commands, barriers, refresh frequency, or quality settings. The existing CI stability filter now also includes the draw tests and two new endpoint tests (65,536 deterministic randomized operations compared against the original B-tree). Core and launcher identify Preview 27; UI remains 3.0. Windows CI and representative GPU measurements are required before publishing. No FPS improvement has yet been established.

## Preview 28 — native caption and flat copy plan

The game's own Win32 window uses native Windows 11 DWM graphite caption, light text and cyan perimeter border, with the N_VICE name followed by the existing title and real once-per-second metrics. Native buttons, DPI, dragging, resize and Alt+Enter handling are retained. Unsupported DWM attributes are nonfatal; `N_VICE_NATIVE_CAPTION=0` restores the original caption and disables the theme on next launch. This is a native color treatment, not a pixel-exact custom title-bar mockup. No new renderer or dependencies beyond the existing Windows bindings. Copy planning uses one contiguous retained-index vector and run-cut offsets, reusing bounded CPU vector capacity per thread. Original indices, discard decisions, run boundaries, submission order and fences are preserved. Existing differential tests compare runs against the tree reference; a new test exercises reuse, empty and conflicting batches. No shader/cache changes. Preview 27 changes are retained pending matched A/B testing. Windows compilation and actual display/performance validation required; no FPS increase claimed.

## Preview 29 — NTE 2.0 foundation (experimental branch)

The 14,860-line DXIL lowerer is decomposed into 22 coherent source fragments, included in the original module scope. Method bodies, order, visibility and control flow are unchanged. The original 667,034 bytes reconstruct exactly (SHA-256 782f4cd485ecee05af6fde9fd77c4a9a0451fbe076ab94139685c70b8e566403). No new GPU execution optimization is enabled. The typed semantic IR and early optimizer remain subsequent milestones.

The cache source mapping retains the previous lowerer input only if the reviewed wrapper and reconstructed original pass the length/FNV checks. Otherwise known fragments contribute to a new fingerprint and legacy compatibility is disabled. Keep the manifest synchronized when adding new includes; the new test checks it. No cache deletion, graphics settings or window changes. Main remains Preview 28 until validation.

Required Windows validation:

```powershell
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --lib
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib shader_cache_compat::tests
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib opt_gpu_stability_tests
powershell -ExecutionPolicy Bypass -File .\release\Build-N_VICE.ps1
```

Then compare cold translation outputs on synthetic or authorized inputs, warm cache behavior and visual correctness/performance. Windows compilation and GPU performance remain unverified; no FPS increase claimed.

## Preview 30–31 — typed shadow IR and exact early constant propagation

This paired milestone adds an independently runnable **experimental** typed SSA shadow graph in `crates/jaxe-shader/examples/nte2/`, populated from the existing `ir::Program`. Every original SSA definition retains its register, type and origin. Ordinary scalar words and SCC are distinguished from vector and special-register words. Unclassified instructions retain opaque definitions; the original CFG and instructions stay in the legacy Program. The first whitelist covers MOV, NOT, AND, OR, XOR and logical shifts, with explicit SCC output and masked shift counts. No assumption about vector lanes, masks, memory, phi values or floating point is made.

The worklist constant propagation pass creates an optimized graph, folds proven constants, and never changes the original graph. Unknowns, phi nodes and opaque expressions are not folded. It is not an emitted-DXIL optimizer yet. These files are outside the production translator/cache fingerprint inputs and are not invoked by the game. Preview 29's mechanical split remains subject to Windows validation; main remains Preview 28. The launcher and core identity are synchronized to Preview 31.

Local validation (Windows):
```powershell
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --example nte2-audit
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --lib
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib shader_cache_compat::tests
powershell -ExecutionPolicy Bypass -File .\release\Build-N_VICE.ps1
```
To inspect an authorized raw GFX10 binary (not a DXBC container), supply its actual wave size and VGPR count:
```powershell
cargo run --locked --release -p jaxe-shader --example nte2-audit -- shader.bin 32 32
```
The example reports classified values and constant folds without changing any cache or game data. The randomized Rust tests cover 20,480 bitwise/shift cases plus SCC, unknown/opaque/phi behavior, idempotence and decoder smoke tests. Rust compilation, test execution and GPU performance remain unverified. No FPS gain is claimed.

## Preview 32–33 — GPU failure diagnostics and custom caption

The existing DRED mechanism is extended to report bounded runtime breadcrumb history, incomplete lists, and live/recently freed allocation names even on the early fence-loss path where HostList references are unavailable. Every device removal now attempts a lock-free snapshot of graphics, compute, copy and tile fence values; the recent trail is read with try_lock. DRED remains optional (System > Crash data > On); explicit Off sends JAXE_D3D12_DRED=0. Do not change TDR, shader behavior, synchronization, or ownership policy to hide the crash. The next incomplete breadcrumb is an investigation lead, not proof of the offending operation.

The game window receives a message to install an owner-thread comctl32 subclass. It draws a graphite title field, cyan wordmark/FPS and thin underline in the measured non-client title rectangle, excluding client and native button geometry. Native controls and window styles are preserved. No timer, additional GPU work, or swap-chain resize logic. If installation/painting fails, it falls back to the DWM theme. System > Title bar: Custom / Native theme / Original. Select Windowed and restart. Custom controls/logo artwork and Windows visual validation are not yet complete. N_VICE_CUSTOM_CAPTION installed=true painted=true records a successful initial GDI draw, not proof of what the compositor displays.

Host wave capabilities and the existing AMD policy are logged without changing selected wave size or shader/cache keys. This is a diagnostic and window milestone, not a completed replacement DXIL backend or RDNA code generator. The Preview 31 experimental SSA/optimizer stays isolated, and the main branch remains Preview 28.

Windows local validation:
```powershell
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib opt_caption::tests
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib shader_cache_compat::tests
cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --example nte2-audit
powershell -ExecutionPolicy Bypass -File .\release\Build-N_VICE.ps1
```
For fault reproduction: enable Crash data, keep GPU timings off and the same graphical settings, repeat the mission, save logs. Do not delete caches or change TDR. Confirm caption painting, Alt+Enter, minimize/maximize and window resizing. Compilation, mission crash root cause, GPU and UI validation remain unverified.


## Preview 35 — NTE2 typed scalar backend (experimental)

The isolated NTE2 example now compiles dependency-closed scalar SSA into a deterministic slot program and emits standalone LLVM IR functions for selected SSA values. The backend executes original and optimized graphs on identical synthetic inputs, comparing all original executable definitions. Unknown, opaque, phi, cyclic and non-scalar dependencies are excluded; SCC and masked shifts are explicit. Tests cover 20,480 randomized reference cases, plus 20,480 original/optimized input sets, unsupported dependencies and input checks. This is not a DXIL container, driver validation, full CFG lowering or production shader replacement. Production translation sources/cache inputs are unchanged. LocalTrace is not included. No GPU performance gain or Windows build/test result is claimed.

Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --example nte2-audit`. To inspect an authorized raw GFX10 program use the existing example command; append an SSA value ID to print its standalone LLVM function. The regular launcher and runtime identity are synchronized to Preview 35.


## Preview 36 — submission lifetime synchronization

A single timeline gate linearizes submission begin, CPU/GPU completion publication and resource retirement. The relay completes only a contiguous prefix; synchronous submissions publish completion after copy-back and title writes, not merely after draw fences. Device removal is checked before publication. Deferred objects are destroyed outside timeline/submission locks and after relay notifications. Descriptor reclamation retains the existing three-frame grace and requires a completed epoch even under pressure; the former early-return fallback is removed. Frame and callback publication use acquire/release ordering. No new GPU-wide wait, shader rewrite, cache fingerprint change or launcher setting. The existing guest frame-grace assumption, descriptor content updates and complete cross-queue ownership remain separate audit areas. High descriptor pressure may retain more resources or expose pool exhaustion rather than return unsafe slots. LocalTrace is not included. Windows validation and GPU stability/performance remain pending.

Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib opt_submission_sync::tests`, `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib opt_slot_sync_tests` and the existing `opt_gpu_stability_tests` before building.


## Preview 37 — Texture Residency Engine V2 / mip upload indexing

Intelligent residency now adapts the idle cache ceiling to measured recent eviction rerequests (counts, bytes and hits), with at most 256 MiB growth per 60-frame observation window and a ceiling of min(3 GiB, one quarter of the effective budget). Growth requires a nearly full idle cache and real headroom after the target, reserve and an additional 256 MiB guard; contraction uses the current budget and usage, hard pressure retains the original eviction path. Auto and fixed cache modes remain unchanged. The cap is a soft limit for unused textures only, not an allocation guarantee. `N_VICE_TEXTURE_PRESSURE` adds adaptive_growth_events and adaptive_contraction_events. Mip upload preparation indexes successful texture identities in a local map while preserving the vector order, barriers, copy commands, retries and graphics queue. No new options, texture quality changes, shader fingerprint changes, or LocalTrace. Descriptor-window ownership, storage buffers, copy-queue migration and GPU detiling remain separate tasks. Windows compilation, tests and matched performance validation pending.

Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib opt_texture_tests` plus the existing synchronization and stability tests. Use Intelligent and identical settings for comparison; monitor idle_cache_limit, recent_eviction_rerequests, thrash_frames, real_pressure_frames and DXGI use. Do not clear caches.


## Preview 38 — NTE2 production scalar ALU, phase 1

The production GFX10 lowerer now dispatches 25 scalar 32-bit opcodes through a typed ALU recipe shared by DXIL emission and CPU semantic tests. Signed add/subtract and sign-extended add-immediate produce SCC signed overflow (RDNA ISA); unsigned arithmetic uses carry/borrow. Existing operand, mask, and unsupported opcode paths are unchanged. Test coverage includes 169 boundary operand pairs and 4096 pseudorandom pairs, every opcode with and without SCC requested; tests exercise the same recipe with a CPU emitter and an independent Rust reference, not a DXIL validator or GPU execution. This is a functional translator change: the existing exact-source fingerprint deliberately changes, so historical translated DXIL entries are not served under the new identity. Do not delete caches; keep Preview 37 as a warm-cache fallback. PSO rebuilds can cause temporary severe stutter. No new launcher switches. No GPU timing or crash correction claimed. NTE2 standalone example remains intact. Windows compilation and GPU validation pending.

Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --lib nte2_scalar_production_tests` and `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib shader_cache_compat::tests`. Warm the new cache before comparing performance. Reference: AMD RDNA 1.0/2 ISA, scalar arithmetic and SCC.


## Preview 39 — NTE2 four-track production batch

1. SALU: four shift-add operations moved into the typed recipe, preserving the existing unsigned overflow rule and testing against wide arithmetic. 2. VALU: 16 integer opcodes now use the shared recipe, preserving operand read order, REV semantics, SDWA/DPP and existing guarded writes. 3. EXEC/VCC: numeric lane-mask extraction now shares a testable lowering recipe; wave selection, exchange and structural masks are unchanged. 4. Mesh: static vertex/primitive/index bounds use a checked XYZ group product, zero output limits are guarded, and primitive initialization uses the same flattened group size. Exact dynamic output counts, descriptor ownership and GPU crash root cause remain unresolved. This is not a replacement of all four subsystems. Existing cache source fingerprints deliberately change; no stale DXIL reuse, no cache deletion, no new launcher settings. Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --lib nte2_` and the GPU cache compatibility tests before building. Windows compilation and GPU execution are not verified here.


## Preview 40 — NTE2 memory and synchronization batch

1. SMEM: shared typed dword width selection, unsigned SGPR address offset carry, wrapping constant offsets, page-aware title-memory scalar reads. 2. VMEM: global dwordx2/x3/x4 reads and writes preserve the batched fast path within a 64 KiB page and resolve individual dwords when a transfer crosses a page. Single-dword accesses retain the old path; sub-dword misalignment and other VMEM paths are not rewritten. 3. LDS: constrain guest accesses to guest allocation, excluding internal exchange scratch; invalid reads select zero, invalid writes/atomics do not execute, inactive destination lanes retain their values. Naturally aligned accesses assumed as before. 4. Barriers: typed group LDS/UAV and device UAV emission, include global stores/atomics in existing UAV visibility decisions; preserve barrier placement and elision. CPU helper tests cover page boundary, width, LDS limit and barrier mode, not DXIL/GPU correctness. New control flow and bounds checks may cost GPU time; benchmark on warm cache. Existing cache fingerprints change intentionally, selective reuse deferred until dependency-level proof; do not delete prior caches. No new launcher options. Windows compilation and GPU stability not verified.

Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --lib nte2_` and the GPU cache compatibility tests. Keep AMD Crash Fix Auto. Compare matched warm-cache sessions and DRED signatures.


## Preview 41 — descriptor, ownership, cache and Merge batch

Descriptor paths reject empty/overflowing extents, invalid offsets, unsupported typed UAVs and rounded CBVs outside their host resources. Loose windows use a single ownership snapshot, clip around owned intervals and reject mixed ranges; sized views may use 16-byte alignment where the 64 KiB grid is too coarse. Existing in-flight copies remain held; ownership changes concurrent with publication and full descriptor lifetime validation still require audit. Merge keeps only unresolved phi candidates in the original sweep order and builds a single instruction key per candidate. The exact reviewed Preview 41 optimizer fingerprint maps to the exact Preview 40 optimizer input (functional .inc); other translator sources, settings, rules, host and cache encoding remain part of the original identity. This is narrowly scoped equivalent-implementation reuse, not arbitrary cross-version or per-opcode reuse. No cache deletion. Equivalence reasoning is static; regression tests and real GPU performance are not yet verified. Rejected mixed views may be null, so check for visual regressions. No new launcher options.

Run `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-shader --lib nte2_` and `cargo test --locked --release --target x86_64-pc-windows-msvc -p jaxe-gpu --lib nte2_loose_window_tests`, `--lib opt_view_range_tests`, `--lib shader_cache_compat::tests`. Compare matching settings with Preview 40; `N_VICE_P40_MERGE_CACHE reviewed_merge=true` indicates fingerprint match, not necessarily a cache hit. Do not delete old caches.


## Preview 42 validation candidate — loose-window ownership lifecycle

Not a validated release. Fixes the reserved Rust identifier in the preceding range planner. Ownership transitions and loose-window publication use a short transaction gate. GPU allocation is outside it; ownership is replanned before publishing. Intersecting loose windows are withdrawn on take, untake and actual pool range changes; staged ranges are invalidated and resources retired after releasing the gate. Existing recorded work retains its references. Registered-buffer ownership and already-recorded GPU consumers still require integrated validation. The Merge implementation and shader fingerprint inputs are unchanged from Preview 41. The build helper requires both production crates' library tests before copying a new executable. Windows build and real-device validation pending.


### Preview 42 validation — descriptor retirement correction

Independent implementation informed by larp-amd issue #166 (Dec 6, 2026), https://github.com/iceboerg00/larp-amd/issues/166 and Microsoft D3D12 descriptor-table lifetime requirements. Production holds cover all freed title slots, are published before clearing their records, and remain active until frame grace plus the submission fence. Suppress early buffer remirror, preserve descriptor/stride/shift/COM ownership during retirement, and clean up buffer slots even if the view record is gone or no resource is kept. Publish new buffer stride after descriptor creation and clear old stride before changing kind. No shader source or translation-cache key changes. This addresses the free-to-return lifecycle, not arbitrary writes to live slots or all heap type mismatches. Regression test exercises the same hold registry and fence queue. Windows tests and device validation required. Pixel-only scalarization (larp #151/#906) and shader-side type checks are separate changes, not included here.


### Preview 42 validation — targeted AMD pixel heap correction

The user's 2026-12-11 Preview 42 device-removed log names mesh 4cc64e0e379e2541 / pixel 35dff73759428365 in an in-flight list; the same pair is documented in larp issue #151 and PR #906 (https://github.com/larpcity/larp/issues/151). Apply the existing pixel-only WaveReadLaneFirst lowering to the two reported pixel containers (35dff73759428365, d36148c34da53e8c) by default on Windows AMD when the global policy is off and there is no explicit off override. Keep non-uniform, constant and lane-pair checks. Do not force mesh counts or alter other shader programs. Tag 8/revision 1 in the per-container rules digest separates affected DXIL translations; exact reviewed source reconstruction retains the previous global source identity for unaffected programs. Any source mismatch disables that reconstruction. No cached data is deleted. This is a targeted implementation of the reported workaround, not proof of the device-hung root cause. Compile/tests/device validation required.


### Preview 42 — wind validation candidate

Separate branch from the tested AMD fix. Existing GPU-written textures can now be resolved by a placed UAV or same-format placed SRV when the title address, dimensions, format, layout, sample shape and resource permissions agree. This keeps producer and consumer on the same resource without allocating an independent write mirror. Placed texture UAVs are classified as textures, and staged views track the address changes of both SRV and UAV. Reject 3D/2D view mismatches before descriptor creation. Bounded N_VICE_VOLUME_TARGET_RESOLVED, N_VICE_PLACED_UAV_UNRESOLVED and N_VICE_WIND_DISPATCH log entries distinguish accepted owners, unresolved owners and direct dispatch of the externally identified wind shader; diagnostics builds also list named table records (not all bindless resources). No timestep modification, no global barriers and no shader/cache source changes. No claim that this explains the wind symptom: the latest user log does not contain the wind shader hash or the placed-UAV warning. Existing direct heap slot remirroring, cross-queue order and ownerless placed textures still require separate validation. No new launcher setting. Run the ordinary Build-N_VICE.ps1, which requires library tests before installation. Windows build and visual test pending.

If a real texture has no explicit descriptor, null fallback now recognizes its 3D shape rather than defaulting to 2D. N_VICE_VOLUME_VIEW_RESULT reports the result of actual descriptor creation after a matching placed owner is found.


Wind validation — physics clock: at the launcher’s 30 FPS game cap (including 30 game / 60 shown), keep the title’s original simulation-rate lookup instead of forcing 1000 Hz. Higher or unspecified caps retain the previous real-time workaround. JAXE_SIM_STEP=title/real remains an internal startup A/B override; restart between modes. N_VICE_PHYSICS_CLOCK reports the chosen mode and whether the expected patch site matches. The optional existing JAXE_TIMER_LOG=1 recorder works for either mode on a matched site. The build helper runs loader frame-rate tests as well as the existing GPU and shader tests. No shader, GPU resource, cache key, or save changes. This tests a plausible timing cause, not proof of a wind fix. Windows build and visual validation pending.


### NTE2 production integer semantics — validation candidate

Based on the tested Preview 42 wind/clock branch. Migrates 24 composite word VALU mnemonics (shift/logic combinations, 24-bit multiply and MAD, bitfield extraction/insertion, align, mask, signed/unsigned min/max/median of three) to one typed production recipe. Removes their old dispatch arms. Shared carry/borrow and bitfield recipes serve existing scalar and vector paths. Integer comparisons use one signed/unsigned relation decoder across scalar 32-bit and vector 16/32/64-bit comparisons. Operand modifiers, lane masks, and writes remain in the existing binding path. CPU tests exercise actual recipes and independent integer references (boundary triples plus seeded randomized inputs, carry/borrow, widths and comparisons); no GPU or compiler validation claimed. This changes the real lowerer fingerprint; old cache files remain untouched but translations in the new namespace may be cold. Existing AMD and wind patches, frame timing, launcher version, saves and resource allocation unchanged. Permute, bit intrinsics, mixed numeric operations, wave control, full typed SSA and remaining lowerer families still require migration. Not a complete NTE2 rewrite or new public release.

FP32 production batch: 30 existing arithmetic mnemonics now use typed Float32Op recipes (binary, reverse subtraction, legacy multiply, MAD/FMA, min/max/median, reciprocal, unary functions, fract and trig). Removed their previous dispatch arms. Preserve existing intrinsic helpers and operand/write behavior, including separate MAD and FMA, AMD ordered-not-equal handling and FP16 comparison source paths. Tests trace each recipe's operand order and emitted intrinsic selection; not a numerical GPU accuracy test. Division special cases, accumulator forms, conversions, FP16/FP64, class tests, wave operations, memory/image/export/control flow and full typed SSA are not completed by this batch. No cache alias for changed sources.
