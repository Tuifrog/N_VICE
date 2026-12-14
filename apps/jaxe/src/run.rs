use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use jaxe_hle::{HleResolver, HostPolicy};
    use jaxe_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    jaxe_hle::modules::lifecycle::wait_for_previous();
    let cfg = jaxe_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = jaxe_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = jaxe_game::identify(&hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    jaxe_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    // Our replacement shaders, before the title starts.
    jaxe_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    jaxe_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    let image = jaxe_loader::load(&prepared, &images)?;
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`jaxe_gpu::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = jaxe_loader::watchdog_heartbeat(image.base(), &prepared.original_hash) {
        jaxe_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
    }
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    drop(original);
    jaxe_hle::runtime::set_main_image(image.base());
    jaxe_hle::runtime::set_image_size(image.base(), image.info().size_of_image as usize);
    jaxe_hle::runtime::set_image_path(image.base(), exe);
    load_ultrawide_mod();
    jaxe_gpu_close_hook();
    jaxe_hle::settings::reset_test_thread();
    // Preserve the console's own simulation timing at the 30 FPS target.
    // Above 30 FPS, keep the established real-time workaround: it removes
    // the original 33 ms minimum that otherwise accelerates game time.
    // The policy concerns the actual game cap, not generated frames.
    #[cfg(windows)]
    {
        use jaxe_loader::frame_rate::{Kind, SITES, SimStep, apply, simulation_policy};
        let size = image.info().size_of_image as usize;
        let cap = std::env::var("JAXE_FRAME_RATE").ok();
        let mode = std::env::var("JAXE_SIM_STEP").ok();
        let policy = simulation_policy(cap.as_deref(), mode.as_deref());
        let sim: Vec<_> = SITES.into_iter().filter(|s| s.kind == Kind::SimRate).collect();
        // Native mode does not write any title code. Check the known bytes
        // anyway, so unknown builds do not masquerade as verified originals.
        let known = sim.iter().all(|s| {
            s.at.checked_add(s.bytes.len()).is_some_and(|end| end <= size)
                && unsafe {
                    std::slice::from_raw_parts((image.base()+s.at) as *const u8,s.bytes.len())
                } == s.bytes
        });
        match policy {
            SimStep::Native => {
                tracing::info!(?cap,?mode,?policy,known,patched=false,
                    "N_VICE_PHYSICS_CLOCK");
                println!("game speed     native title simulation step (no rate patch)");
            }
            SimStep::RealTime => {
                // SAFETY: the image stays mapped and no title code has run.
                let done = unsafe { apply(image.base(), size, 1000, &sim) };
                tracing::info!(?cap,?mode,?policy,known,rate=1000,
                    patched=done.iter().all(|p| *p==jaxe_loader::frame_rate::Patched::Done),
                    "N_VICE_PHYSICS_CLOCK");
                println!("game speed     real-time simulation step ({:?})",done);
            }
        }
        // The existing opt-in timer recorder is available in either mode,
        // but only for a build with the verified simulation site.
        if known { timers(image.base(), size); }
    }
    // A size check (under 2 MB) the title asserts with int3 on bigger output sizes (crashed boot at
    // 1440p on Series X for one tester): the int3 becomes a nop, the title goes on.
    match unsafe {
        jaxe_loader::callhook::patch_bytes(image.base() + 0x247_af25, &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0x90])
    } {
        Ok(()) => println!("size check     its int3 is a nop"),
        Err(e) => tracing::debug!("size check not patched: {e}"),
    }
    jaxe_hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = jaxe_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    jaxe_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    jaxe_hle::modules::files::mount_at('T', &temp);
    jaxe_hle::runtime::set_title(jaxe_hle::runtime::Title { storage, ..title });
    jaxe_hle::console::set(match console {
        Console::SeriesX => jaxe_hle::console::Console::SeriesX,
        Console::SeriesS => jaxe_hle::console::Console::SeriesS,
    });
    println!("console        {}", jaxe_hle::console::current().name());
    jaxe_hle::cardmem::ask(card_budget.map(|mb| mb << 20));
    let dlls = jaxe_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        jaxe_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    // Native PlayStation button prompts (Cross / Circle / Square / Triangle / L1-R2 / Touchpad)
    // and PC Keyboard key-cap prompts:
    //   JAXE_PROMPTS=auto (default): PlayStation prompts if a DualSense/DS4 pad is connected
    //   JAXE_PROMPTS=playstation|ps|dualsense: force PlayStation prompts
    //   JAXE_PROMPTS=keys|keycaps|keyboard|kb: force PC keyboard key-cap prompts
    //   JAXE_PROMPTS=xbox: keep stock Xbox prompts
    {
        let prompts_env = std::env::var("JAXE_PROMPTS").ok();
        let env_lc = prompts_env.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let style = match env_lc.as_deref() {
            Some("xbox") => None,
            Some("playstation" | "ps" | "dualsense") => Some(jaxe_game::prompts::Style::PlayStation),
            Some("keys" | "keycaps" | "keyboard" | "kb") => Some(jaxe_game::prompts::Style::KeyCaps),
            _ if jaxe_hle::modules::gameinput::playstation_pad_present() => {
                Some(jaxe_game::prompts::Style::PlayStation)
            }
            _ => None,
        };
        // Key caps name the keys `bindings.ini` binds (first choice of each control) as the
        // player's layout prints them, not the stand-in pad's fixed keys.
        if style == Some(jaxe_game::prompts::Style::KeyCaps) {
            jaxe_game::prompts::use_bound_keys(jaxe_hle::modules::gameinput::prompt_keys());
            // The driver seat's keys, where several act otherwise: icons are swapped to them live while driving
            // (`jaxe_hle::iconswap`).
            jaxe_game::prompts::use_driving_keys(jaxe_hle::modules::gameinput::prompt_keys_driving());
            jaxe_game::prompts::use_printed_letters(jaxe_hle::modules::gameinput::printed_letters());
        }
        if let Some(style) = style {
            let label = match style {
                jaxe_game::prompts::Style::PlayStation => "PlayStation symbols",
                jaxe_game::prompts::Style::KeyCaps => "Keyboard key caps",
            };
            if let Some(b) = build {
                match unsafe { jaxe_game::prompts::hook::install(&image, b.key_prompts, style) } {
                    Ok(()) => {
                        println!("prompts        {label}: hook placed");
                        // Key caps: the driver seat's keys shown live by swapping icon numbers.
                        if style == jaxe_game::prompts::Style::KeyCaps {
                            // SAFETY: the mapped, bound image; no title thread runs yet.
                            unsafe { jaxe_hle::iconswap::install(image.base()) };
                        }
                    }
                    Err(refused) => println!("prompts        {label}: {refused}"),
                }
            }
        }
        jaxe_hle::modules::gameinput::install_dualsense_triggers();
    }
    // Which processors title threads run on, before anything starts one.
    jaxe_hle::modules::placement::start();
    // The settings file before the hooks that read it.
    jaxe_hle::settings::load(jaxe_hle::runtime::title().settings_file());
    if let Some(res) = jaxe_hle::settings::requested_resolution() {
        crate::hooks::ui_pool_for_resolution(
            &hash,
            image.base(),
            matches!(console, Console::SeriesS),
            res,
        );
    }
    jaxe_loader::report_crashes();
    jaxe_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    jaxe_hle::modules::kernel::report_host_aborts();
    jaxe_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    jaxe_hle::modules::d3d12x::stacks_at_stall(jaxe_loader::dump_stacks);
    #[cfg(feature = "diagnostics")]
    diagnostics();
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    crate::subrender::recording_threads(&hash, image.base());
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb << 20)).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image)?;
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    crate::hooks::first_person(&hash, image.base());
    crate::hooks::rain_height_range(&hash, image.base());
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    crate::hooks::mip_counts(&hash, image.base());
    #[cfg(feature = "diagnostics")]
    crate::hooks::speech(&hash, image.base());
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    jaxe_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // Native 1:1 mouse camera aiming, map drag/zoom, and pause/shop menu cursor
    // hooks (active when `JAXE_MNK != 0` and `JAXE_NATIVE_MOUSE != 0`).
    // SAFETY: `image` is mapped and no title thread runs yet.
    unsafe { jaxe_hle::mousehook::install(image.base()) };
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls, jaxe_hle::modules::placement::title_thread)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `jaxe_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &jaxe_loader::LoadedImage, hash: &str) -> Result<()> {
    use jaxe_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// Unless `JAXE_UPSCALER=off`: the title's FidelityFX upscaler is answered
/// by DLSS or FSR (`jaxe_gpu::dlss`, `jaxe_gpu::fsr`): the four
/// FidelityFX imports go to the layer and the title's upscaler pick is
/// detoured to the FidelityFX path. Everything is checked first (the build's
/// hooks, the imports, NGX and AMD's runtime on the host device); each of
/// the two missing is said, and with neither the title is left as it is.
fn dlss(hash: &str, image: &jaxe_loader::LoadedImage) -> Result<()> {
    use jaxe_hle::dlss;
    if !dlss::wanted() {
        return Ok(());
    }
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
    };
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let Some(mode) = jaxe_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode) else {
        not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    for (upscaler, name, prepared) in [(dlss::DLSS, "DLSS", dlss::prepare()), (dlss::FSR, "FSR", jaxe_hle::fsr::prepare()), (dlss::XESS, "XeSS", jaxe_hle::xess::prepare())] {
        match prepared {
            Ok(line) => {
                println!("dlss           {name}: {line}");
                ready = true;
            }
            Err(why) => {
                println!("dlss           {name} not there: {why}");
                dlss::missing(upscaler, &why);
            }
        }
    }
    if !ready {
        not_used("neither DLSS nor FSR is there");
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (JAXE_UPSCALER)");
    }
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        // Frame generation goes by the upscaler dispatch's inputs.
        crate::hooks::camera_source(hash, image.base());
        // Each generator's answer: NGX's where DLSS's prepare made it
        // ready, AMD's where its runtime loads (`jaxe_hle::ffx::prepare`).
        for line in jaxe_hle::dlssfg::prepare() {
            println!("dlss           {line}");
        }
    }
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    jaxe_loader::dump_stacks_on_schedule();
    jaxe_hle::modules::audio::timing_probe();
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &jaxe_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !jaxe_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
struct LateDlls {
    host: jaxe_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: jaxe_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, jaxe_loader::LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, jaxe_loader::BindReport),
    ) -> Result<Option<usize>> {
        use jaxe_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = jaxe_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = jaxe_hle::HleResolver::new(self.host.clone());
                let old = jaxe_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = jaxe_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

/// `JAXE_ULTRAWIDE_DLL`: the community ultrawide mod (wider output sizes, field of view and HUD for them), loaded
/// here and not as a `dxgi.dll` beside the exe: its patcher takes the first large program image it finds and gives
/// up when it is not the title's; as a `dxgi.dll` it starts before the title is mapped and finds the AMD driver's
/// DLL instead. Loaded now, with the title mapped and none of its code run, it finds it; the wait gives its patcher
/// thread time to finish. The size comes from its own options file (`uw-options.ini`, the launcher writes it).
fn load_ultrawide_mod() {
    let Some(path) = std::env::var_os("JAXE_ULTRAWIDE_DLL").filter(|p| !p.is_empty()) else {
        return;
    };
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LoadLibraryW(name: *const u16) -> *mut std::ffi::c_void;
        }
        let wide: Vec<u16> = std::path::Path::new(&path).as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a NUL-terminated path; the module stays loaded for the run.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            tracing::warn!(path = %std::path::Path::new(&path).display(), error = %std::io::Error::last_os_error(), "ultrawide mod did not load");
            return;
        }
        tracing::info!(path = %std::path::Path::new(&path).display(), "ultrawide mod loaded");
        std::thread::sleep(std::time::Duration::from_millis(1500));
    }
}

/// Closing jaxe's own presenting window (Alt+F4, its close button, a close message) ends the title cleanly.
fn jaxe_gpu_close_hook() {
    jaxe_hle::set_on_close(jaxe_hle::modules::lifecycle::closed_by_user);
    jaxe_hle::set_cursor_wanted(jaxe_hle::modules::lifecycle::cursor_wanted);
}

/// Debugging aid: `JAXE_TIMER_LOG=1` logs the title's timers once a
/// second (`jaxe_loader::frame_rate`): its frame time and limiter flag,
/// and each timer's two times, step in seconds and in milliseconds. Whether
/// game time keeps to the wall clock at any frame rate is read from these.
#[cfg(windows)]
fn timers(base: usize, size: usize) {
    use jaxe_loader::frame_rate::{FRAME_US, LIMITER_ON, TIMERS};
    if std::env::var("JAXE_TIMER_LOG").ok().as_deref() != Some("1") {
        return;
    }
    if TIMERS.iter().chain([&FRAME_US, &LIMITER_ON]).any(|&rva| rva + 0x14 > size) {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let u32_at = |rva: usize| {
            // SAFETY: inside the mapped image (checked above), title data.
            unsafe { ((base + rva) as *const u32).read_volatile() }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let timers: Vec<String> = TIMERS
                .iter()
                .map(|&t| {
                    let step = f32::from_bits(u32_at(t + 0xc));
                    format!("{} {} {step:.4} {}", u32_at(t), u32_at(t + 4), u32_at(t + 0x10))
                })
                .collect();
            eprintln!(
                "jaxe: the title's timers at {} ms: frame_us {} limiter {} frames {}; timers (time ms, frames, step s, step ms): {}",
                start.elapsed().as_millis(),
                u32_at(FRAME_US),
                // SAFETY: the limiter is a byte inside the checked image.
                unsafe { ((base + LIMITER_ON) as *const u8).read_volatile() },
                0,
                timers.join(" | ")
            );
        }
    });
}

