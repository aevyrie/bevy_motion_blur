//! TEMP-MB: local evaluation scenes for comparing motion blur implementations. Not for upstream.
//!
//! Select a scene with `MB_SCENE=<name>`, disable blur with `MB_OFF=1`, and scale camera blur with
//! `MB_CAMBLUR=<0..1>` (new implementation only). Pick the implementation with `MB_IMPL=old|new`
//! (default `new`): `old` is Bevy's built-in `MotionBlur`, `new` is `ReconstructionMotionBlur`.
//! All animation is a pure function of elapsed time, so runs with a fixed frame time are
//! deterministic and comparable frame for frame.
//!
//! Scenes: `projectiles`, `pan` (Sponza); `destruction` (against the sky); `jet`, `jet_track`, `forest_chase`,
//! `forest_fly` (outdoor, HDRI sky); `night_street`; `shooter`.

use bevy::{
    camera::Exposure,
    core_pipeline::tonemapping::Tonemapping,
    image::{
        HdrTextureLoaderSettings, ImageAddressMode, ImageLoaderSettings, ImageSampler,
        ImageSamplerDescriptor,
    },
    light::{GeneratedEnvironmentMapLight, Skybox},
    math::{ops, Affine2},
    post_process::{bloom::Bloom, motion_blur::MotionBlur},
    prelude::*,
    world_serialization::WorldAsset,
};
use bevy_mb_reconstruction::{
    MotionBlurResolution, ReconstructionMotionBlur, ReconstructionMotionBlurPlugin,
};
#[cfg(not(target_arch = "wasm32"))]
#[path = "motion_blur_eval/gpu_queue.rs"]
mod gpu_queue;
use std::f32::consts::{PI, TAU};

/// Which motion blur implementation the camera uses, from `MB_IMPL=old|new` (default `new`).
#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
enum Impl {
    /// Bevy's built-in `MotionBlur`.
    Old,
    /// This crate's `ReconstructionMotionBlur`.
    New,
}

impl Impl {
    fn from_env() -> Self {
        match std::env::var("MB_IMPL").as_deref() {
            Ok("old") => Impl::Old,
            Ok("new") | Err(_) => Impl::New,
            Ok(other) => panic!("MB_IMPL must be `old` or `new`, got `{other}`"),
        }
    }
}

#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
enum Scene {
    /// Bright blocks blown apart against the open sky, by day.
    Destruction,
    /// The same at night, with glowing blocks.
    DestructionNight,
    /// Tracer rounds against the night sky.
    Tracers,
    /// A race car sweeping through a turn past a static camera.
    CarTurn,
    Projectiles,
    Pan,
    Jet,
    JetTrack,
    ForestChase,
    ForestFly,
    NightStreet,
    /// The showpiece: a first-person view of a player firing big red balls among colorful boxes.
    Shooter,
    /// A plain test: a fast pillar in front of a slowly moving wall, next to a static post.
    Test,
    /// A close-up of a runner passing just in front of a static camera, over a grass field.
    Run,
    /// Many shots of several glTF dioramas in one run, for picking shots (see `Reel`).
    Reel,
    /// Flat, unlit shapes under an orthographic camera: 2D motion graphics.
    Motion,
    /// A disc with a polar checker spinning at a constant `MB_SPIN` degrees a frame (default 12),
    /// or from rest, gaining `MB_SPIN_UP` degrees a frame every second,
    /// under an orthographic camera: shows whether blur follows arcs or runs off along chords.
    Disc,
    /// A 1975 Porsche 911 accelerating from a standstill down a straight, filmed by a camera
    /// tracking alongside it: over 4 s the wheels spin up from still to 99° a frame at 30 fps,
    /// to find where blur on spinning wheels breaks down.
    Wheel,
}

impl Scene {
    fn outdoor(self) -> bool {
        matches!(
            self,
            Scene::Destruction
                | Scene::DestructionNight
                | Scene::Tracers
                | Scene::CarTurn
                | Scene::Jet
                | Scene::JetTrack
                | Scene::ForestChase
                | Scene::ForestFly
                | Scene::Run
                | Scene::Reel
                | Scene::Wheel
        )
    }
    fn night(self) -> bool {
        matches!(self, Scene::DestructionNight)
    }
    fn sponza(self) -> bool {
        matches!(self, Scene::Projectiles | Scene::Pan)
    }
}

/// The web page picks the scene with `?scene=<name>`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(
    inline_js = "export function scene_query() { return new URLSearchParams(location.search).get('scene') || ''; }"
)]
extern "C" {
    fn scene_query() -> String;
}

fn main() {
    #[cfg(target_arch = "wasm32")]
    let scene_name = Ok::<_, ()>(scene_query());
    #[cfg(not(target_arch = "wasm32"))]
    let scene_name = std::env::var("MB_SCENE");
    let scene = match scene_name.as_deref() {
        Ok("destruction") => Scene::Destruction,
        Ok("destruction_night") => Scene::DestructionNight,
        Ok("tracers") => Scene::Tracers,
        Ok("car_turn") => Scene::CarTurn,
        Ok("projectiles") => Scene::Projectiles,
        Ok("pan") => Scene::Pan,
        Ok("jet") => Scene::Jet,
        Ok("jet_track") => Scene::JetTrack,
        Ok("forest_chase") => Scene::ForestChase,
        Ok("forest_fly") => Scene::ForestFly,
        Ok("night_street") => Scene::NightStreet,
        Ok("shooter") => Scene::Shooter,
        Ok("test") => Scene::Test,
        Ok("run") => Scene::Run,
        Ok("reel") => Scene::Reel,
        Ok("motion") => Scene::Motion,
        Ok("disc") => Scene::Disc,
        Ok("wheel") => Scene::Wheel,
        _ if cfg!(target_arch = "wasm32") => Scene::Test,
        _ => Scene::Destruction,
    };
    // WebGL2 has no deferred renderer, SSAO or SSR: the web build uses the forward renderer.
    let deferred = std::env::var("MB_MSAA").is_err() && std::env::var("MB_FORWARD").is_err() && !cfg!(target_arch = "wasm32")
        && std::env::var("MB_PLAY").is_err();
    let mut default_plugins = DefaultPlugins.build(); // TEMP-MB-TIMING
    if cfg!(target_arch = "wasm32") {
        default_plugins = default_plugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    canvas: Some("#bevy".into()),
                    fit_canvas_to_parent: true,
                    prevent_default_event_handling: true,
                    ..default()
                }),
                ..default()
            })
            .set(AssetPlugin {
                meta_check: bevy::asset::AssetMetaCheck::Never,
                ..default()
            });
    }
    #[cfg(not(target_arch = "wasm32"))]
    if std::env::var("MB_PLAY").is_ok() {
        // Rendering a frame behind the input would make the camera lag, and can hang on exit.
        default_plugins = default_plugins.disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>();
    }
    if std::env::var("MB_GPU_TIMING").is_ok_and(|v| !v.is_empty() && v != "0") { // TEMP-MB-TIMING
        default_plugins = default_plugins.set(bevy::render::RenderPlugin { // TEMP-MB-TIMING
            render_creation: bevy::render::settings::WgpuSettings { // TEMP-MB-TIMING
                features: bevy::render::settings::WgpuFeatures::TIMESTAMP_QUERY, // TEMP-MB-TIMING
                ..default() // TEMP-MB-TIMING
            } // TEMP-MB-TIMING
            .into(), // TEMP-MB-TIMING
            ..default() // TEMP-MB-TIMING
        }); // TEMP-MB-TIMING
    } // TEMP-MB-TIMING
    if std::env::var("MB_HEADLESS").is_ok() {
        // No window, so frames keep coming when nothing is on screen. Timing runs uncapped, so the
        // GPU stays busy and its clock steady: capped, it idles between frames, clocks down, and
        // each pass is timed at whatever clock it happens to be at.
        let frame_wait = if std::env::var("MB_GPU_TIMING").is_ok() { 0.0 } else { 1.0 / 60.0 };
        default_plugins = default_plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: bevy::window::ExitCondition::DontExit,
                ..default()
            })
            .disable::<bevy::winit::WinitPlugin>()
            .add(bevy::app::ScheduleRunnerPlugin::run_loop(std::time::Duration::from_secs_f64(frame_wait)));
    }
    if std::env::var("MB_SMALL_WINDOW").is_ok() {
        default_plugins = default_plugins.set(WindowPlugin {
            primary_window: Some(Window {
                resolution: bevy::window::WindowResolution::new(480, 270),
                window_level: bevy::window::WindowLevel::AlwaysOnTop,
                position: WindowPosition::At(IVec2::new(20, 60)),
                ..default()
            }),
            ..default()
        });
    }
    let mut app = App::new();
    if deferred {
        app.insert_resource(bevy::pbr::DefaultOpaqueRendererMethod::deferred());
    }
    // The shader is read from the plugin's source file at runtime (`assets/eval_dl/motion_blur.wesl`
    // links to it), so editing it only needs a page reload or restart, not a rebuild.
    let motion_blur_plugin = ReconstructionMotionBlurPlugin {
        shader_path: Some("eval_dl/motion_blur.wesl".into()),
    };
    app.add_plugins((default_plugins, motion_blur_plugin)); // TEMP-MB-TIMING (was DefaultPlugins)
    // Native runs share the GPU through the machine's queue, where there is one: compile and load
    // outside it, then render in its slots. Exclusive for timing, whose numbers are wrong with
    // anything else on the GPU; shared for renders.
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(gpu_queue::GpuQueuePlugin {
        name: format!("motion blur eval {}", std::env::var("MB_SCENE").unwrap_or_default()),
        exclusive: std::env::var("MB_GPU_TIMING").is_ok(),
    });
    app
        .insert_resource(scene)
        .insert_resource(Impl::from_env())
        .insert_resource(Clock {
            schedule: sparse_schedule(),
            anchors: if std::env::var("MB_TAA").is_ok() {
                // TAA needs every frame from the start, so anchor everything to the first run.
                shot_runs().first().map(|&(_, _, m)| vec![(0, u32::MAX, m)]).unwrap_or_default()
            } else {
                shot_runs()
            },
            ..default()
        })
        .insert_resource(ClearColor(Color::srgb(0.01, 0.012, 0.02)))
        .add_systems(Startup, (setup_camera, setup_scene).chain())
        .add_systems(
            Update,
            (
                tick_clock,
                capture.run_if(resource_exists::<Offscreen>),
                (fix_blended_materials, light_from_sky),
                animate_debris
                    .run_if(|s: Res<Scene>| matches!(*s, Scene::Destruction | Scene::DestructionNight)),
                animate_projectiles
                    .run_if(|s: Res<Scene>| matches!(*s, Scene::Projectiles | Scene::Tracers)),
                animate_turn.run_if(resource_equals(Scene::CarTurn)),
                animate_roll.run_if(resource_equals(Scene::Wheel)),
                animate_pan.run_if(resource_equals(Scene::Pan)),
                animate_jet.run_if(|s: Res<Scene>| matches!(*s, Scene::Jet | Scene::JetTrack)),
                animate_forest
                    .run_if(|s: Res<Scene>| matches!(*s, Scene::ForestChase | Scene::ForestFly)),
                (animate_street.run_if(resource_equals(Scene::NightStreet)),
                    animate_shooter.run_if(resource_equals(Scene::Shooter))),
                (rig_wheels, spin_wheels).chain().run_if(|s: Res<Scene>| {
                    matches!(
                        *s,
                        Scene::ForestChase
                            | Scene::ForestFly
                            | Scene::NightStreet
                            | Scene::CarTurn
                            | Scene::Wheel
                    )
                }),
                animate_test.run_if(resource_equals(Scene::Test)),
                animate_test_runner.run_if(|s: Res<Scene>| matches!(*s, Scene::Test | Scene::Run)),
                animate_run.run_if(resource_equals(Scene::Run)),
                animate_reel.run_if(resource_exists::<Reel>),
                animate_motion_graphics
                    .run_if(|s: Res<Scene>| matches!(*s, Scene::Motion | Scene::Disc)),
                orbit_camera.run_if(resource_exists::<Orbit>),
                play_controls.run_if(resource_exists::<Play>),
                hold_paused_frame.run_if(resource_exists::<Play>),
            )
                .chain(),
        );
    if std::env::var("MB_HEADLESS").is_ok() {
        app.sub_app_mut(bevy::render::RenderApp).add_systems(
            bevy::render::Render,
            throttle_gpu.in_set(bevy::render::RenderSystems::Cleanup),
        );
    }
    app.run();
}

/// Without a window there is no swapchain to block on, so nothing stops the CPU from queueing
/// frames faster than the GPU renders them. Each queued frame keeps its command buffer and
/// per-frame buffers alive until the GPU reaches it, so wait until at most two are in flight.
fn throttle_gpu(
    device: Res<bevy::render::renderer::RenderDevice>,
    queue: Res<bevy::render::renderer::RenderQueue>,
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SUBMITTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let submitted = SUBMITTED.fetch_add(1, Ordering::Relaxed) + 1;
    queue.on_submitted_work_done(|| {
        DONE.fetch_add(1, Ordering::Relaxed);
    });
    while submitted - DONE.load(Ordering::Relaxed) > 2 {
        let _ = device.poll(bevy::render::render_resource::PollType::Poll);
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

/// Renders to an offscreen image and saves it at the frames listed in `MB_SHOTS` (comma
/// separated), so captures work even while the screen is locked and windows aren't composited.
#[derive(Resource)]
struct Offscreen(Handle<Image>, Vec<u32>);

/// Scene time, in frames of 1/60 s, starting once every asset has loaded and pipelines have had
/// time to compile. Animation, captures and exit are all relative to it, so runs are identical
/// regardless of how long loading takes.
#[derive(Resource, Default)]
struct Clock {
    /// Frame at which scene time starts.
    start: Option<u32>,
    /// Frame and wall-clock time when everything finished loading.
    loaded: Option<(u32, bevy::platform::time::Instant)>,
    frame: u32,
    /// With `MB_SPARSE`, the scene frames to render, in order: each captured frame and the three
    /// frames before it (for motion vectors, and the velocity history's last two). Animation is a function of time, so the frames in between
    /// can be skipped.
    schedule: Option<Vec<u32>>,
    /// Runs of consecutive captured frames that animation time is anchored to.
    anchors: Vec<(u32, u32, f32)>,
    /// In play mode, the scene time shown this frame, in frames of 1/60 s (see `Play::time`).
    /// It replaces the frame count, which runs at the display's refresh rate.
    play_time: Option<f32>,
}

/// Frames to capture, from `MB_SHOTS`: comma separated frames or inclusive ranges, like `60,90-120`.
fn shot_list() -> Vec<u32> {
    let mut shots = Vec::new();
    for part in std::env::var("MB_SHOTS").unwrap_or_default().split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) {
                shots.extend(a..=b);
            }
        } else if let Ok(f) = part.parse() {
            shots.push(f);
        }
    }
    shots
}

fn sparse_schedule() -> Option<Vec<u32>> {
    if std::env::var("MB_SPARSE").is_err() || std::env::var("MB_TAA").is_ok() {
        return None;
    }
    let mut shots = shot_list();
    shots.sort();
    shots.dedup();
    let mut schedule: Vec<u32> = Vec::new();
    for f in shots {
        for g in f.saturating_sub(3)..=f {
            if schedule.last().is_none_or(|&l| g > l) {
                schedule.push(g);
            }
        }
    }
    Some(schedule)
}

impl Clock {
    fn frame(&self) -> Option<u32> {
        if let Some(t) = self.play_time {
            return Some(t as u32);
        }
        let i = self.start.and_then(|s| self.frame.checked_sub(s))?;
        let Some(schedule) = &self.schedule else {
            return Some(i);
        };
        let last = *schedule.last()?;
        Some(match schedule.get(i as usize) {
            Some(&f) => f,
            None => last + 1 + (i - schedule.len() as u32),
        })
    }
    /// Scene time of the current frame. Things move `MB_TIMESCALE` (default 4) times faster than
    /// real time, but each run of consecutive captured frames is anchored at its middle frame, so
    /// that a captured frame shows the same pose at any time scale and only the motion between
    /// frames changes.
    fn t(&self) -> f32 {
        if let Some(t) = self.play_time {
            return t / 60.0;
        }
        let f = self.frame().unwrap_or(0) as f32;
        let anchor = self.anchors.iter().copied().find(|&(a, b, _)| f <= b as f32 + 0.5 && f + 3.5 >= a as f32);
        let anchor = anchor.map(|(_, _, m)| m).unwrap_or(f);
        // MB_TIME_OFFSET: fraction of a frame, for rendering ground truth sub-frames.
        let offset: f32 = std::env::var("MB_TIME_OFFSET").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        (anchor + (f + offset - anchor) * time_scale()) / 60.0
    }
}

static TIME_SCALE: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();
fn time_scale_cell() -> &'static std::sync::atomic::AtomicU32 {
    TIME_SCALE.get_or_init(|| {
        let v: f32 = std::env::var("MB_TIMESCALE").ok().and_then(|v| v.parse().ok())
            // Play mode, and so the web demo, runs in real time with a long shutter instead: as
            // much blur per frame, on objects slow enough to watch.
            .unwrap_or(if cfg!(target_arch = "wasm32") || std::env::var("MB_PLAY").is_ok() {
                1.0
            } else {
                4.0
            });
        std::sync::atomic::AtomicU32::new(v.to_bits())
    })
}
fn time_scale() -> f32 {
    f32::from_bits(time_scale_cell().load(std::sync::atomic::Ordering::Relaxed))
}

/// Runs of consecutive captured frames, as (first, last, middle).
fn shot_runs() -> Vec<(u32, u32, f32)> {
    let mut shots = shot_list();
    shots.sort();
    shots.dedup();
    let mut runs: Vec<(u32, u32, f32)> = Vec::new();
    for f in shots {
        match runs.last_mut() {
            Some(run) if run.1 + 1 == f => run.1 = f,
            _ => runs.push((f, f, 0.0)),
        }
    }
    for run in &mut runs {
        run.2 = (run.0 + run.1) as f32 / 2.0;
    }
    runs
}

fn tick_clock(
    #[cfg(not(target_arch = "wasm32"))] queue: Option<Res<gpu_queue::GpuQueue>>,
    mut clock: ResMut<Clock>,
    frame: Res<bevy::diagnostic::FrameCount>,
    asset_server: Res<AssetServer>,
    roots: Query<&WorldAssetRoot>,
    images: Res<Assets<Image>>,
    play: Option<ResMut<Play>>,
    time: Res<Time>,
) {
    clock.frame = frame.0;
    if let Some(mut play) = play
        && clock.start.is_some()
    {
        if !play.paused {
            play.step = time.delta_secs() * 60.0 * time_scale();
            play.time += play.step;
        }
        if !play.holds_pair(frame.0) {
            play.held = play.time;
        }
        // Paused, the first frame of each pair renders the step before, offscreen (see
        // `hold_paused_frame`), so the paused frame keeps its motion and its blur.
        let shown = if play.paused && !play.holds_pair(frame.0) {
            (play.held - play.step).max(0.0)
        } else {
            play.held
        };
        clock.play_time = Some(shown);
    }
    if clock.start.is_some() {
        return;
    }
    if clock.loaded.is_none() {
        let worlds = roots
            .iter()
            .all(|r| asset_server.is_loaded_with_dependencies(&r.0));
        let images_done = images
            .ids()
            .all(|id| !matches!(asset_server.get_load_state(id), Some(bevy::asset::LoadState::Loading)));
        if worlds && images_done && frame.0 > 10 {
            clock.loaded = Some((frame.0, bevy::platform::time::Instant::now()));
        }
    } else if let Some((f, at)) = clock.loaded {
        // Natively, start once every pipeline is compiled, and from then on render in the GPU
        // queue's slots; on the web, after giving the pipelines a while to compile.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(queue) = &queue {
            // On a fixed frame, since the noise pattern changes every frame: started whenever the
            // pipelines happen to be ready, two runs of the same shader differ in up to a tenth
            // of their pixels.
            if queue.is_ready() && frame.0 > f + 2 && frame.0.is_multiple_of(32) {
                clock.start = Some(frame.0);
                queue.start_work();
                info!("scene clock started at frame {}", frame.0);
            }
            return;
        }
        if frame.0 <= f + 60 || at.elapsed().as_secs_f32() <= 4.0 {
            return;
        }
        clock.start = Some(frame.0);
        info!("scene clock started at frame {}", frame.0);
    }
}

fn capture(
    mut commands: Commands,
    offscreen: Res<Offscreen>,
    clock: Res<Clock>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(frame) = clock.frame() else { return };
    // TEMP-MB: `MB_HDR` dumps the raw linear half-float image (no tonemapping) for ground truth
    // comparisons in HDR: width and height as u32, then RGBA f16 rows.
    let hdr = std::env::var("MB_HDR").is_ok();
    let ext = if hdr { "hdr16" } else { "png" };
    // `MB_ACCUM=N` (with `MB_HDR`): in each `MB_ACCUM_STRIDE` (default N) frames, sums the middle
    // N into one image, named after the frame divided by the stride. A ground truth of N instants
    // a frame is then one run of the scene at 1/stride of the time scale, averaged on the way out
    // instead of written out N times over; a stride of twice N keeps a 180 degree shutter's.
    let accum: u32 = std::env::var("MB_ACCUM").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let stride: u32 = std::env::var("MB_ACCUM_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(accum).max(accum);
    let name = |f: u32| format!("screenshot-f{:03}.{ext}", f / stride);
    let open = |f: u32| (f % stride).wrapping_sub((stride - accum) / 2) < accum;
    if offscreen.1.contains(&frame) && open(frame) {
        let path = name(frame);
        let mut screenshot = commands
            .spawn(bevy::render::view::screenshot::Screenshot::image(offscreen.0.clone()));
        if hdr {
            screenshot.observe(
                move |captured: On<bevy::render::view::screenshot::ScreenshotCaptured>| {
                    let image = &captured.image;
                    let size = image.size();
                    let data = image.data.as_deref().unwrap_or_default();
                    let data = if accum > 1 {
                        let mut sums = ACCUM.lock().unwrap();
                        let (sum, n) = sums.entry(frame / stride).or_insert_with(|| (vec![0.0; data.len() / 2], 0));
                        for (s, h) in sum.iter_mut().zip(data.chunks_exact(2)) {
                            *s += f16_to_f32(u16::from_le_bytes([h[0], h[1]]));
                        }
                        *n += 1;
                        if *n < accum {
                            return;
                        }
                        let (sum, _) = sums.remove(&(frame / stride)).unwrap();
                        sum.iter().flat_map(|&s| f32_to_f16(s / accum as f32).to_le_bytes()).collect::<Vec<u8>>()
                    } else {
                        data.to_vec()
                    };
                    let mut bytes = Vec::new();
                    bytes.extend_from_slice(&size.x.to_le_bytes());
                    bytes.extend_from_slice(&size.y.to_le_bytes());
                    bytes.extend_from_slice(&data);
                    let tmp = format!("{path}.tmp");
                    std::fs::write(&tmp, bytes).unwrap();
                    std::fs::rename(tmp, &path).unwrap();
                },
            );
        } else {
            screenshot.observe(bevy::render::view::screenshot::save_to_disk(path));
        }
    }
    // Screenshots are read back asynchronously, so exit once every file has been written.
    let last = offscreen.1.iter().max().copied().unwrap_or(0);
    let written = offscreen
        .1
        .iter()
        .all(|&f| std::path::Path::new(&name(f)).exists());
    if frame > last && (written || frame > last + 2000) {
        exit.write(AppExit::Success);
    }
}

/// Running sums for `MB_ACCUM`, by output frame, with how many frames each holds.
static ACCUM: std::sync::Mutex<std::collections::BTreeMap<u32, (Vec<f32>, u32)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = match exp {
        0 => man as f32 * 2f32.powi(-24),
        31 => if man == 0 { f32::INFINITY } else { f32::NAN },
        e => (1.0 + man as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
    };
    if sign == 1 { -v } else { v }
}

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    if v.is_nan() {
        return 0x7e00;
    }
    let a = v.abs();
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 2f32.powi(-24) * 0.5 {
        return sign;
    }
    if a < 2f32.powi(-14) {
        return sign | (a / 2f32.powi(-24)).round() as u16;
    }
    let e = a.log2().floor() as i32;
    let mut man = ((a / 2f32.powi(e) - 1.0) * 1024.0).round() as u32;
    let mut e = e + 15;
    if man == 1024 {
        man = 0;
        e += 1;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | man as u16
}

fn setup_camera(
    mut commands: Commands,
    scene: Res<Scene>,
    implementation: Res<Impl>,
    mut images: ResMut<Assets<Image>>,
) {
    let blur = std::env::var("MB_OFF").is_err();
    let shutter_angle = if blur {
        std::env::var("MB_SHUTTER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if cfg!(target_arch = "wasm32") { 1.0 } else { 0.25 })
    } else {
        0.0
    };
    let samples = std::env::var("MB_SAMPLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let mut camera = commands.spawn((
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Bloom::NATURAL,
        Projection::Perspective(PerspectiveProjection {
            fov: 50f32.to_radians(),
            ..default()
        }),
    ));
    match *implementation {
        Impl::Old => {
            camera.insert(MotionBlur {
                shutter_angle,
                samples,
                ..default()
            });
        }
        Impl::New => {
            // Settings that only the new implementation has.
            let mut motion_blur = ReconstructionMotionBlur {
                shutter_angle,
                samples,
                ..default()
            };
            if let Some(m) = std::env::var("MB_MAXBLUR").ok().and_then(|v| v.parse().ok()) {
                motion_blur.max_blur = m;
            }
            // MB_CAMBLUR scales both; MB_CAMROT and MB_CAMMOVE override each.
            let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
            let both = env("MB_CAMBLUR").unwrap_or(1.0);
            motion_blur.camera_rotation_blur = env("MB_CAMROT").unwrap_or(both);
            motion_blur.camera_translation_blur = env("MB_CAMMOVE").unwrap_or(both);
            // The report's runs pick the resolution with MB_HALFRES or MB_QUARTER. The web demo has
            // no environment, so it starts at the plugin's default.
            motion_blur.resolution = if std::env::var("MB_QUARTER").is_ok() {
                MotionBlurResolution::Quarter
            } else if std::env::var("MB_HALFRES").is_ok() || cfg!(target_arch = "wasm32") {
                MotionBlurResolution::Half
            } else {
                MotionBlurResolution::Full
            };
            motion_blur.velocity_history = std::env::var("MB_HISTORY").is_ok();
            camera.insert(motion_blur);
        }
    }
    let hdr_capture = std::env::var("MB_HDR").is_ok();
    if hdr_capture {
        camera.insert(Tonemapping::None);
    }
    let target = images.add(Image::new_target_texture(
        2560,
        1440,
        if hdr_capture {
            bevy::render::render_resource::TextureFormat::Rgba16Float
        } else {
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb
        },
        None,
    ));
    let play = std::env::var("MB_PLAY").is_ok() || cfg!(target_arch = "wasm32");
    if !play || std::env::var("MB_HEADLESS").is_ok() {
        camera.insert(bevy::camera::RenderTarget::Image(target.clone().into()));
    }
    let shots = shot_list();
    let offscreen = Offscreen(target, shots);
    if std::env::var("MB_NOBLOOM").is_ok() {
        camera.remove::<Bloom>();
    }
    if play {
        // Without anti-aliasing, specular highlights shimmer. TAA is what games pair motion blur
        // with; the page can switch to SMAA or none.
        camera.insert((Msaa::Off, bevy::anti_alias::taa::TemporalAntiAliasing::default()));
    } else if std::env::var("MB_MSAA").is_err() {
        // SSAO does not support MSAA.
        camera.insert((
            bevy::pbr::ScreenSpaceAmbientOcclusion::default(),
            // Screen-space reflections need the deferred renderer, which does not support MSAA.
            bevy::pbr::ScreenSpaceReflections::default(),
            Msaa::Off,
        ));
    }
    if std::env::var("MB_TAA").is_ok() {
        camera.insert((
            bevy::anti_alias::taa::TemporalAntiAliasing::default(),
            Msaa::Off,
        ));
    }
    if scene.outdoor() {
        camera.insert(Exposure { ev100: 13.1 });
    }
    if scene.sponza() {
        camera.insert(Exposure { ev100: 9.3 });
    }
    if scene.night() {
        camera.insert(Exposure { ev100: 6.0 });
    }
    if *scene == Scene::NightStreet {
        camera.insert(Exposure { ev100: 6.0 });
    }
    if play && blur && *implementation == Impl::New {
        // The plugin's defaults, which the report's runs leave to their environment variables.
        camera.insert(ReconstructionMotionBlur::default());
    }
    if play {
        commands.insert_resource(Play::default());
        commands.insert_resource(Orbit::default());
    }
    // The web page has its own HTML controls.
    if play && !cfg!(target_arch = "wasm32") {
        commands.spawn((
            Text::new(""),
            TextFont { font_size: FontSize::Px(15.0), ..default() },
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(8.0),
                left: Val::Px(8.0),
                padding: UiRect::all(Val::Px(8.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
            PlayOverlay,
        ));
    } else if !play {
        commands.insert_resource(offscreen);
    }
}

/// Interactive mode (`MB_PLAY`): renders to the window, with keys to switch scenes and settings.
#[derive(Resource)]
struct Play {
    /// Scene time in frames of 1/60 s. It follows real time scaled by the speed setting, so
    /// playback speed does not depend on the display's refresh rate.
    time: f32,
    /// How far `time` moved on the last frame that was not paused. A paused frame shows the motion
    /// of this step.
    step: f32,
    /// The time the current paused frame pair shows, taken from `time` at the start of each pair.
    /// A seek in the middle of a pair would otherwise give the shown frame the wrong motion.
    held: f32,
    paused: bool,
}

impl Default for Play {
    fn default() -> Self {
        Play { time: 0.0, step: 1.0, held: 0.0, paused: false }
    }
}

impl Play {
    /// Whether this frame is the second of a paused pair, the one on screen. It must keep the
    /// scene time and camera of the first, offscreen frame (see `hold_paused_frame`).
    fn holds_pair(&self, frame: u32) -> bool {
        self.paused && frame.is_multiple_of(2)
    }
}

#[derive(Component)]
struct PlayOverlay;

/// In play mode, the camera you orbited to. Once you move the camera it stays under your control,
/// also while the scene plays, until you reset the view.
#[derive(Resource, Default)]
struct Orbit(Option<OrbitCamera>);

struct OrbitCamera {
    /// Where your input has moved the camera to.
    target: OrbitPose,
    /// Where the camera is, just behind `target`.
    current: OrbitPose,
    /// The scene's camera when you took over, which resetting the view restores.
    home: Transform,
}

#[derive(Clone, Copy)]
struct OrbitPose {
    pivot: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl OrbitPose {
    fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }
}

/// Left drag orbits, right or middle drag pans, and the wheel zooms. This runs after the scenes'
/// own camera animation, so it overrides it.
fn orbit_camera(
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<bevy::input::mouse::AccumulatedMouseMotion>,
    scroll: Res<bevy::input::mouse::AccumulatedMouseScroll>,
    play: Res<Play>,
    time: Res<Time>,
    frame: Res<bevy::diagnostic::FrameCount>,
    mut orbit: ResMut<Orbit>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
) {
    let rotate = buttons.pressed(MouseButton::Left);
    let pan = buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle);
    let zoom = match scroll.unit {
        bevy::input::mouse::MouseScrollUnit::Line => scroll.delta.y,
        bevy::input::mouse::MouseScrollUnit::Pixel => scroll.delta.y / 100.0,
    };
    let drag = motion.delta;
    if orbit.0.is_none() && ((rotate || pan) && drag != Vec2::ZERO || zoom != 0.0) {
        let home = **camera;
        let distance = home.translation.length().max(5.0);
        let (yaw, pitch, _) = home.rotation.to_euler(EulerRot::YXZ);
        let pose = OrbitPose {
            pivot: home.translation + home.forward() * distance,
            yaw,
            pitch,
            distance,
        };
        orbit.0 = Some(OrbitCamera { target: pose, current: pose, home });
    }
    let Some(o) = orbit.0.as_mut() else { return };
    let t = &mut o.target;
    if rotate {
        t.yaw -= drag.x * 0.005;
        t.pitch = (t.pitch - drag.y * 0.005).clamp(-1.5, 1.5);
    }
    if pan {
        t.pivot += t.rotation() * Vec3::new(-drag.x, drag.y, 0.0) * t.distance * 0.0015;
    }
    t.distance = (t.distance * (-zoom * 0.1).exp()).clamp(0.2, 500.0);
    // Paused, the camera moves only at the start of a frame pair, so the paused frame shows the
    // scene's motion and none of the camera's.
    if !play.holds_pair(frame.0) {
        // Mouse input arrives in some frames and not in others. In seconds, about the delay added.
        const SMOOTHING: f32 = 0.03;
        let blend = 1.0 - ops::exp(-time.delta_secs() / SMOOTHING);
        let (current, target) = (&mut o.current, &o.target);
        current.pivot = current.pivot.lerp(target.pivot, blend);
        current.yaw = current.yaw.lerp(target.yaw, blend);
        current.pitch = current.pitch.lerp(target.pitch, blend);
        current.distance = current.distance.lerp(target.distance, blend);
    }
    // Written on every frame, also when held, because the scene's camera animation ran first.
    let rotation = o.current.rotation();
    camera.rotation = rotation;
    camera.translation = o.current.pivot + rotation * Vec3::Z * o.current.distance;
}

/// While paused, renders every other frame (the frame before the paused one, which only provides
/// the motion vectors) to an offscreen image of the window's size, so the window keeps showing
/// the paused frame with its blur.
fn hold_paused_frame(
    mut commands: Commands,
    play: Res<Play>,
    frame: Res<bevy::diagnostic::FrameCount>,
    window: Query<&Window, With<bevy::window::PrimaryWindow>>,
    cameras: Query<(Entity, &bevy::camera::RenderTarget), With<Camera3d>>,
    mut images: ResMut<Assets<Image>>,
    mut scratch: Local<Option<(Handle<Image>, UVec2)>>,
) {
    let (Ok(window), Ok((camera, target))) = (window.single(), cameras.single()) else {
        return;
    };
    let size = window.physical_size().max(UVec2::ONE);
    let offscreen = play.paused && !play.holds_pair(frame.0);
    let wanted = if offscreen {
        if scratch.as_ref().is_none_or(|(_, s)| *s != size) {
            let image = Image::new_target_texture(
                size.x,
                size.y,
                bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
                None,
            );
            *scratch = Some((images.add(image), size));
        }
        bevy::camera::RenderTarget::Image(scratch.as_ref().unwrap().0.clone().into())
    } else {
        bevy::camera::RenderTarget::Window(bevy::window::WindowRef::Primary)
    };
    if matches!(target, bevy::camera::RenderTarget::Image(_)) != offscreen {
        commands.entity(camera).insert(wanted);
    }
}

/// Settings changes from the web page's HTML controls, as `(name, value)`, applied each frame.
static WEB_INPUT: std::sync::Mutex<Vec<(String, f32)>> = std::sync::Mutex::new(Vec::new());
/// The current settings as JSON, for the web page's controls to show.
static WEB_STATE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Called by the web page: `impl` (1 new, 0 old), `shutter`, `samples`, `speed`, `paused`,
/// `half` and `camblur` set a value; `restart` starts the scene over.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn mb_set(name: &str, value: f32) {
    WEB_INPUT.lock().unwrap().push((name.to_owned(), value));
}

/// Called by the web page to show the current settings.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn mb_state() -> String {
    WEB_STATE.lock().unwrap().clone()
}

const PLAY_SCENES: [&str; 14] = [
    "destruction", "destruction_night", "tracers", "car_turn", "projectiles", "pan", "jet", "jet_track", "forest_chase", "forest_fly",
    "night_street", "shooter", "test", "run",
];
/// Scene frames after which play mode starts the scene over.
const PLAY_LOOP_FRAMES: u32 = 600;

fn play_controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut play: ResMut<Play>,
    clock: Res<Clock>,
    scene: Res<Scene>,
    mut old_blur: Query<&mut MotionBlur>,
    mut new_blur: Query<&mut ReconstructionMotionBlur>,
    mut overlay: Query<&mut Text, With<PlayOverlay>>,
    mut exit: MessageWriter<AppExit>,
    mut commands: Commands,
    cameras: Query<Entity, With<Camera3d>>,
    anti_aliasing: Query<
        (Has<bevy::anti_alias::taa::TemporalAntiAliasing>, Has<bevy::anti_alias::smaa::Smaa>),
        With<Camera3d>,
    >,
    mut orbit: ResMut<Orbit>,
) {
    let digits = [
        KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5,
        KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9,
    ];
    for (i, key) in digits.iter().enumerate() {
        if keys.just_pressed(*key) {
            // Scenes are built at startup, so switching relaunches with the other scene.
            if cfg!(target_arch = "wasm32") {
                // The web build only ships the test scene's assets.
            } else if let Ok(exe) = std::env::current_exe() {
                let _ = std::process::Command::new(exe).env("MB_SCENE", PLAY_SCENES[i]).spawn();
                exit.write(AppExit::Success);
            }
        }
    }
    let web = std::mem::take(&mut *WEB_INPUT.lock().unwrap());
    let web = |name: &str| web.iter().rev().find(|(n, _)| n == name).map(|(_, v)| *v);
    if keys.just_pressed(KeyCode::KeyP) {
        play.paused = !play.paused;
    }
    if let Some(paused) = web("paused") {
        play.paused = paused > 0.0;
    }
    if (keys.just_pressed(KeyCode::KeyV) || web("resetview").is_some())
        && let Some(o) = orbit.0.take()
        && let Ok(camera) = cameras.single()
    {
        commands.entity(camera).insert(o.home);
    }
    let scene_frame = clock.frame();
    if let (Some(target), Some(_)) = (web("seek"), scene_frame) {
        // Jump to a scene frame and hold it there.
        play.time = target;
        play.paused = true;
    }
    if keys.just_pressed(KeyCode::KeyR) || web("restart").is_some() || scene_frame.is_some_and(|f| f >= PLAY_LOOP_FRAMES) {
        play.time = 0.0;
    }
    let cell = time_scale_cell();
    let mut scale = time_scale();
    if keys.just_pressed(KeyCode::BracketLeft) {
        scale *= 0.5;
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        scale *= 2.0;
    }
    if let Some(speed) = web("speed") {
        scale = speed;
    }
    cell.store(scale.to_bits(), std::sync::atomic::Ordering::Relaxed);
    let mut old_blur = old_blur.single_mut().ok();
    let mut new_blur = new_blur.single_mut().ok();
    // The settings both implementations have.
    let (shutter_angle, samples) = if let Some(blur) = new_blur.as_mut() {
        let blur = &mut **blur;
        (&mut blur.shutter_angle, &mut blur.samples)
    } else if let Some(blur) = old_blur.as_mut() {
        let blur = &mut **blur;
        (&mut blur.shutter_angle, &mut blur.samples)
    } else {
        return;
    };
    if keys.just_pressed(KeyCode::Space) {
        *shutter_angle = if *shutter_angle > 0.0 { 0.0 } else { 0.5 };
    }
    if keys.just_pressed(KeyCode::ArrowUp) {
        *shutter_angle = (*shutter_angle + 0.05).min(2.0);
    }
    if keys.just_pressed(KeyCode::ArrowDown) {
        *shutter_angle = (*shutter_angle - 0.05).max(0.0);
    }
    if keys.just_pressed(KeyCode::ArrowRight) {
        *samples = (*samples * 2).min(64);
    }
    if keys.just_pressed(KeyCode::ArrowLeft) {
        *samples = (*samples / 2).max(1);
    }
    if let Some(v) = web("shutter") {
        *shutter_angle = v.clamp(0.0, 2.0);
    }
    if let Some(v) = web("samples") {
        *samples = (v as u32).clamp(1, 64);
    }
    let (shutter_angle, samples) = (*shutter_angle, *samples);
    if let (Some(aa), Ok(camera)) = (web("aa"), cameras.single()) {
        // 0: none, 1: SMAA, 2: TAA.
        let mut camera = commands.entity(camera);
        camera
            .remove::<bevy::anti_alias::taa::TemporalAntiAliasing>()
            .remove::<bevy::anti_alias::smaa::Smaa>();
        match aa as u32 {
            1 => {
                camera.insert(bevy::anti_alias::smaa::Smaa::default());
            }
            2 => {
                camera.insert(bevy::anti_alias::taa::TemporalAntiAliasing::default());
            }
            _ => {}
        }
    }
    let switch = keys.just_pressed(KeyCode::KeyM)
        || web("impl").is_some_and(|v| (v > 0.0) != new_blur.is_some());
    if switch
        && let Ok(camera) = cameras.single()
    {
        // Switch implementations live, keeping the settings both have.
        if new_blur.is_some() {
            commands
                .entity(camera)
                .remove::<ReconstructionMotionBlur>()
                .insert(MotionBlur { shutter_angle, samples, ..default() });
        } else {
            commands
                .entity(camera)
                .remove::<MotionBlur>()
                .insert(ReconstructionMotionBlur { shutter_angle, samples, ..default() });
        }
    }
    let mut extra = String::new();
    let mut label = "OLD motion blur (built-in)";
    // Settings that only the new implementation has.
    if let Some(blur) = new_blur.as_mut() {
        label = "NEW motion blur (plugin)";
        if keys.just_pressed(KeyCode::KeyH) {
            blur.resolution = match blur.resolution {
                MotionBlurResolution::Full => MotionBlurResolution::Half,
                MotionBlurResolution::Half => MotionBlurResolution::Quarter,
                MotionBlurResolution::Quarter => MotionBlurResolution::Full,
            };
        }
        if keys.just_pressed(KeyCode::KeyC) {
            let v = if blur.camera_rotation_blur > 0.0 { 0.0 } else { 1.0 };
            blur.camera_rotation_blur = v;
            blur.camera_translation_blur = v;
        }
        if let Some(v) = web("resolution") {
            blur.resolution = match v as u32 {
                4 => MotionBlurResolution::Quarter,
                2 => MotionBlurResolution::Half,
                _ => MotionBlurResolution::Full,
            };
        }
        if let Some(v) = web("camblur") {
            blur.camera_rotation_blur = v.clamp(0.0, 1.0);
            blur.camera_translation_blur = v.clamp(0.0, 1.0);
        }
        extra = format!(
            "\nH  resolution: {:?}\nC  camera blur: {}",
            blur.resolution, blur.camera_rotation_blur
        );
    }
    let (resolution, camblur) = new_blur.as_ref().map_or((1, 0.0), |b| {
        let resolution = match b.resolution {
            MotionBlurResolution::Full => 1,
            MotionBlurResolution::Half => 2,
            MotionBlurResolution::Quarter => 4,
        };
        (resolution, b.camera_rotation_blur)
    });
    *WEB_STATE.lock().unwrap() = format!(
        r#"{{"impl":"{}","frame":{},"loading":{},"shutter":{},"samples":{},"speed":{},"paused":{},"resolution":{},"camblur":{},"aa":{},"orbit":{}}}"#,
        if new_blur.is_some() { "new" } else { "old" },
        scene_frame.unwrap_or(0),
        scene_frame.is_none(),
        shutter_angle,
        samples,
        scale,
        play.paused,
        resolution,
        camblur,
        anti_aliasing.single().map_or(0, |(taa, smaa)| if taa { 2 } else if smaa { 1 } else { 0 }),
        orbit.0.is_some(),
    );
    if let Ok(mut text) = overlay.single_mut() {
        let current = PLAY_SCENES
            .iter()
            .position(|n| scene_name(&scene) == *n)
            .map_or(0, |i| i + 1);
        text.0 = format!(
            "{} ({}/9)  frame {}{}\n1-9  scene: {}\nSpace  blur on/off   Up/Down  shutter: {:.2}\nLeft/Right  samples: {}   M  switch old/new\n[ ]  speed: {}x   P  pause{}   R  restart{}\nDrag  orbit   Right drag  pan   Wheel  zoom   V  reset view",
            label,
            current,
            scene_frame.unwrap_or(0),
            if scene_frame.is_none() { " (loading)" } else { "" },
            PLAY_SCENES.join(" "),
            shutter_angle,
            samples,
            scale,
            if play.paused { " (paused: no motion, so no blur)" } else { "" },
            extra,
        );
    }
}

fn scene_name(scene: &Scene) -> &'static str {
    match scene {
        Scene::Destruction => "destruction",
        Scene::DestructionNight => "destruction_night",
        Scene::Tracers => "tracers",
        Scene::CarTurn => "car_turn",
        Scene::Projectiles => "projectiles",
        Scene::Pan => "pan",
        Scene::Jet => "jet",
        Scene::JetTrack => "jet_track",
        Scene::ForestChase => "forest_chase",
        Scene::ForestFly => "forest_fly",
        Scene::NightStreet => "night_street",
        Scene::Shooter => "shooter",
        Scene::Test => "test",
        Scene::Run => "run",
        Scene::Reel => "reel",
        Scene::Motion => "motion",
        Scene::Disc => "disc",
        Scene::Wheel => "wheel",
    }
}

fn setup_scene(
    scene: Res<Scene>,
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut mediums: ResMut<Assets<bevy::light::atmosphere::ScatteringMedium>>,
    camera: Single<(Entity, &mut Transform), With<Camera3d>>,
) {
    let (camera_entity, mut camera) = camera.into_inner();
    let scene = *scene;

    if scene.sponza() {
        commands.spawn(WorldAssetRoot(
            asset_server.load(GltfAssetLabel::Scene(0).from_asset("eval_dl/Sponza/Sponza.gltf")),
        ));
        commands.entity(camera_entity).insert((
            Skybox {
                image: Some(asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2")),
                brightness: 2000.0,
                ..default()
            },
            EnvironmentMapLight {
                diffuse_map: asset_server.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2"),
                specular_map: asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2"),
                intensity: 700.0,
                ..default()
            },
        ));
        commands.spawn((
            DirectionalLight {
                illuminance: 15_000.0,
                shadow_maps_enabled: true,
                ..default()
            },
            Transform::default().looking_to(Vec3::new(-0.3, -1.0, -0.25), Vec3::Y),
        ));
    }

    if scene.outdoor() {
        let sky: Handle<Image> = asset_server
            .load_builder()
            .with_settings(|s: &mut HdrTextureLoaderSettings| s.cubemap_face_size = Some(1024))
            .load("eval_dl/sky_kloofendal_2k.hdr");
        commands.entity(camera_entity).insert((
            Skybox {
                image: Some(sky.clone()),
                // At night the day sky, dimmed to a dark blue under the night exposure.
                brightness: if scene.night() { 3.0 } else { 12_000.0 },
                ..default()
            },
            SkyLight {
                sky,
                // The same as the skybox, so that shade is lit as brightly as the visible sky implies.
                intensity: if scene.night() { 3.0 } else { 12_000.0 },
            },
        ));
        let mut sun = commands.spawn((
            DirectionalLight {
                illuminance: if scene.night() { 0.0 } else { 90_000.0 },
                shadow_maps_enabled: !scene.night(),
                ..default()
            },
            // A fairly low sun, for long shadows.
            Transform::default().looking_to(Vec3::new(-0.6, -0.5, -0.62), Vec3::Y),
        ));
        if cfg!(target_arch = "wasm32") {
            // One shadow cascade instead of four: each cascade draws the whole forest again.
            sun.insert(
                bevy::light::CascadeShadowConfigBuilder {
                    num_cascades: 1,
                    maximum_distance: 80.0,
                    ..default()
                }
                .build(),
            );
        }
        // Only the scenes with something on the ground have one: the rest are just the sky.
        if matches!(scene, Scene::ForestChase | Scene::ForestFly | Scene::CarTurn | Scene::Run | Scene::Wheel) {
            spawn_forest_ground(
                &mut commands,
                &asset_server,
                &mut meshes,
                &mut materials,
                matches!(scene, Scene::ForestChase | Scene::ForestFly),
            );
        }
    }

    match scene {
        Scene::Destruction | Scene::DestructionNight => {
            // Looking up at the blast, so that only sky is behind it.
            *camera = Transform::from_xyz(-9.0, 0.5, 0.0)
                .looking_at(Vec3::new(0.0, 4.5, 0.0), Vec3::Y);
            spawn_debris(
                &mut commands,
                &asset_server,
                &mut meshes,
                &mut materials,
                scene == Scene::DestructionNight,
            );
        }
        Scene::Tracers => {
            // The projectile lanes, looking up so that the sky is behind them.
            *camera = Transform::from_xyz(-6.5, -2.0, 0.0)
                .looking_at(Vec3::new(0.0, 1.4, 0.0), Vec3::Y);
            spawn_projectiles(&mut commands, &mut meshes, &mut materials, true);
        }
        Scene::CarTurn => {
            *camera = Transform::from_xyz(0.0, 1.2, TURN_CAMERA_Z)
                .looking_at(Vec3::new(0.0, 0.8, 0.0), Vec3::Y);
            spawn_vehicle(
                &mut commands,
                &asset_server,
                &mut meshes,
                &mut materials,
                Vehicle::Car,
                Mover::TurnCar,
            );
        }
        Scene::Wheel => {
            // The camera follows the car in `animate_roll`.
            spawn_vehicle(
                &mut commands,
                &asset_server,
                &mut meshes,
                &mut materials,
                Vehicle::Porsche,
                Mover::Roll,
            );
        }
        Scene::Projectiles => {
            // Looking down the nave, with the helmet in the line of fire.
            *camera = Transform::from_xyz(-6.5, 1.5, 0.0)
                .looking_at(Vec3::new(0.0, 1.3, 0.0), Vec3::Y);
            commands.spawn((
                WorldAssetRoot(asset_server.load(
                    GltfAssetLabel::Scene(0).from_asset("models/FlightHelmet/FlightHelmet.gltf"),
                )),
                Transform::from_xyz(0.0, 0.0, 0.0)
                    .with_scale(Vec3::splat(3.0))
                    .with_rotation(Quat::from_rotation_y(-PI / 2.0)),
            ));
            spawn_projectiles(&mut commands, &mut meshes, &mut materials, false);
        }
        Scene::Pan => {
            commands.spawn((
                WorldAssetRoot(asset_server.load(
                    GltfAssetLabel::Scene(0).from_asset("models/FlightHelmet/FlightHelmet.gltf"),
                )),
                Transform::from_xyz(-4.0, 0.0, 0.0).with_scale(Vec3::splat(3.0)),
            ));
        }
        Scene::Jet | Scene::JetTrack => {
            *camera = Transform::from_xyz(0.0, 1.7, 0.0)
                .looking_at(Vec3::new(0.0, 9.0, -60.0), Vec3::Y);
            spawn_vehicle(
                &mut commands,
                &asset_server,
                &mut meshes,
                &mut materials,
                Vehicle::Jet,
                Mover::Jet,
            );
            // Just the jet and the sky: nothing else moves, and trees only slow the render down.
        }
        Scene::ForestChase | Scene::ForestFly => {
            spawn_vehicle(
                &mut commands,
                &asset_server,
                &mut meshes,
                &mut materials,
                Vehicle::Car,
                Mover::ForestCar,
            );
            spawn_forest(&mut commands, &asset_server);
        }
        Scene::Test => {
            *camera = Transform::from_xyz(0.0, 1.5, 6.0).looking_at(Vec3::new(0.0, 1.5, -2.0), Vec3::Y);
            spawn_test(&mut commands, &asset_server, &mut meshes, &mut materials);
        }
        Scene::Reel => spawn_reel(&mut commands, &asset_server),
        Scene::Motion => {
            *camera = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
            commands.entity(camera_entity).insert(Projection::Orthographic(OrthographicProjection {
                scaling_mode: bevy::camera::ScalingMode::FixedVertical { viewport_height: 9.0 },
                ..OrthographicProjection::default_3d()
            }));
            spawn_motion_graphics(&mut commands, &mut meshes, &mut materials);
        }
        Scene::Disc => {
            *camera = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
            commands.entity(camera_entity).insert(Projection::Orthographic(OrthographicProjection {
                scaling_mode: bevy::camera::ScalingMode::FixedVertical { viewport_height: 9.0 },
                ..OrthographicProjection::default_3d()
            }));
            spawn_disc(&mut commands, &mut meshes, &mut materials, &mut images);
        }
        Scene::Run => {
            // Low and close, so the runner fills the frame and the limbs sweep over the grass.
            *camera = Transform::from_xyz(0.0, 0.9, RUN_CAMERA_DISTANCE)
                .looking_at(Vec3::new(0.0, 0.85, 0.0), Vec3::Y);
            spawn_runner(&mut commands, &asset_server, Transform::default(), RunnerPath);
        }
        Scene::Shooter => {
            commands.spawn(bevy::light::Atmosphere::earth(
                mediums.add(bevy::light::atmosphere::ScatteringMedium::earth(256, 256)),
            ));
            commands.entity(camera_entity).insert((
                bevy::pbr::AtmosphereSettings::default(),
                bevy::light::AtmosphereEnvironmentMapLight::default(),
                Exposure { ev100: 13.6 },
            ));
            spawn_shooter(camera_entity, &mut commands, &mut meshes, &mut materials);
        }
        Scene::NightStreet => {
            *camera = Transform::from_xyz(-3.0, 1.4, 9.0)
                .looking_at(Vec3::new(4.0, 1.0, 0.0), Vec3::Y);
            spawn_street(&mut commands, &asset_server, &mut meshes, &mut materials);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Assets and helpers
// -------------------------------------------------------------------------------------------------

/// Lights the view with a sky image, without the sun in it: see `light_from_sky`.
#[derive(Component)]
struct SkyLight {
    sky: Handle<Image>,
    intensity: f32,
}

/// Turns a `SkyLight` into an environment map light once its image has loaded, with the sun taken
/// out. The sun is half a degree across and holds two fifths of all the light in the image. The
/// directional light already stands for it, and the environment map's filter hits something that
/// small only by chance, which covers everything in small bright squares.
fn light_from_sky(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    lights: Query<(Entity, &SkyLight)>,
) {
    // The brightest cloud away from the sun is 2.5, here as a 16-bit float. Positive floats sort
    // like the integers with the same bits.
    const BRIGHTEST_CLOUD: u16 = 0x4100;
    for (entity, light) in &lights {
        let Some(mut sky) = images.get(&light.sky).cloned() else { continue };
        assert_eq!(sky.texture_descriptor.format, bevy::render::render_resource::TextureFormat::Rgba16Float);
        for channel in sky.data.as_mut().expect("the sky stays in memory").chunks_exact_mut(2) {
            let value = u16::from_le_bytes([channel[0], channel[1]]).min(BRIGHTEST_CLOUD);
            channel.copy_from_slice(&value.to_le_bytes());
        }
        commands.entity(entity).remove::<SkyLight>().insert(GeneratedEnvironmentMapLight {
            environment_map: images.add(sky),
            intensity: light.intensity,
            ..default()
        });
    }
}

/// Leaves use alpha blending, which writes neither depth nor motion vectors, so blended objects
/// can't be motion blurred by any post process. Leaf textures are cut out, so switch fully opaque
/// blended materials to alpha masking. Glass (translucent base color) stays blended.
fn fix_blended_materials(
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut events: MessageReader<AssetEvent<StandardMaterial>>,
) {
    let ids: Vec<_> = events
        .read()
        .filter_map(|e| match e {
            AssetEvent::Added { id } | AssetEvent::LoadedWithDependencies { id } => Some(*id),
            _ => None,
        })
        .collect();
    for id in ids {
        let Some(m) = materials.get(id) else { continue };
        if matches!(m.alpha_mode, AlphaMode::Blend) && m.base_color.alpha() > 0.9 {
            materials.get_mut(id).unwrap().alpha_mode = AlphaMode::Mask(0.5);
        }
    }
}

/// Loads a Poly Haven PBR texture set (2k jpgs) as a tiling material.
fn tiling_material(
    asset_server: &AssetServer,
    materials: &mut Assets<StandardMaterial>,
    name: &str,
    diffuse_suffix: &str,
    tiles: f32,
) -> Handle<StandardMaterial> {
    fn repeat(s: &mut ImageLoaderSettings, srgb: bool) {
        s.is_srgb = srgb;
        s.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            anisotropy_clamp: 16,
            ..ImageSamplerDescriptor::linear()
        });
    }
    let load = |suffix: &str, srgb: bool| -> Handle<Image> {
        asset_server
            .load_builder()
            .with_settings(move |s: &mut ImageLoaderSettings| repeat(s, srgb))
            .load(format!("eval_dl/{name}_{suffix}_2k.png"))
    };
    let arm = load("arm", false);
    materials.add(StandardMaterial {
        base_color_texture: Some(load(diffuse_suffix, true)),
        normal_map_texture: Some(load("nor_gl", false)),
        metallic_roughness_texture: Some(arm.clone()),
        occlusion_texture: Some(arm),
        perceptual_roughness: 1.0,
        metallic: 1.0,
        uv_transform: Affine2::from_scale(Vec2::splat(tiles)),
        ..default()
    })
}

fn spawn_forest_ground(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    road: bool,
) {
    // Desert gravel; the texture covers 2.48 m.
    commands.spawn((
        Mesh3d(
            meshes.add(
                Plane3d::default()
                    .mesh()
                    .size(800.0, 800.0)
                    .build()
                    .with_generated_tangents()
                    .unwrap(),
            ),
        ),
        MeshMaterial3d({
            let ground = tiling_material(asset_server, materials, "gravelly_sand/gravelly_sand", "diff", 800.0 / 2.48);
            // The scan is bright enough to wash out to white in full sun: darkened, it reads as
            // warm desert gravel. Fully rough and flat: its fine normals and gloss sparkle in the
            // sun, which no anti-aliasing in these clips would hide.
            if let Some(mut m) = materials.get_mut(&ground) {
                m.base_color = Color::srgb(0.55, 0.55, 0.55);
                m.normal_map_texture = None;
                m.metallic_roughness_texture = None;
                m.metallic = 0.0;
                m.perceptual_roughness = 1.0;
            }
            ground
        }),
    ));
    if !road {
        return;
    }
    // A dirt track following the road, 7 m wide.
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut x = -300.0f32;
    let mut i = 0u32;
    while x <= 300.0 {
        let z = road_z(x);
        let slope = road_z(x + 0.5) - road_z(x - 0.5);
        let across = Vec3::new(-slope, 0.0, 1.0).normalize() * 3.5;
        let center = Vec3::new(x, 0.02, z);
        positions.push((center - across).to_array());
        positions.push((center + across).to_array());
        uvs.push([x / 4.0, 0.0]);
        uvs.push([x / 4.0, 1.75]);
        if i > 0 {
            let b = (i - 1) * 2;
            indices.extend([b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
        i += 1;
        x += 1.0;
    }
    let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    let mesh = Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(bevy::mesh::Indices::U32(indices))
    .with_generated_tangents()
    .unwrap();
    commands.spawn((
        Mesh3d(meshes.add(mesh)),
        MeshMaterial3d(tiling_material(asset_server, materials, "forest_ground/forest_ground_04", "diff", 1.0)),
    ));
}

#[derive(Clone, Copy)]
enum Vehicle {
    Jet,
    Car,
    Porsche,
}

#[derive(Component, Clone, Copy)]
enum Mover {
    Jet,
    ForestCar,
    /// Street car: lane offset, speed (m/s, signed), phase.
    StreetCar(f32, f32, f32),
    /// The car going through a turn past a static camera.
    TurnCar,
    /// The car accelerating down a straight, with the camera alongside.
    Roll,
}

/// Spawns a vehicle as a parent entity facing -Z (Bevy forward), with the model centered on the
/// parent's origin at ground level and scaled to real size.
fn spawn_vehicle(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    vehicle: Vehicle,
    mover: Mover,
) -> Entity {
    // Both models face +Z, measured from their world-space bounds at unit scale.
    let (path, scale, center) = match vehicle {
        // MiG-23: 4.39 units long, centered at (-4.15, 0.64, -0.77); real length 16.7 m.
        Vehicle::Jet => ("eval_dl/mig23.glb", 3.8, Vec3::new(-4.152, 0.0, -0.770)),
        // VW I.D. R: 16.5 units long, centered at (0, 1.56, 0.90); real length 5.2 m.
        Vehicle::Car => ("eval_dl/idr.glb", 0.315, Vec3::new(0.0, 0.0, 0.903)),
        // Porsche 911 (930): 4.76 units long, real length 4.29 m, but its wheels are oversized
        // for it, so it is kept at unit scale. Centered between the axles, tires on the ground.
        Vehicle::Porsche => ("eval_dl/porsche930_lod.glb", 1.0, Vec3::new(0.0, -0.03, 0.31)),
    };
    let model = commands
        .spawn((
            WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(path))),
            Transform::from_rotation(Quat::from_rotation_y(PI))
                * Transform::from_scale(Vec3::splat(scale))
                * Transform::from_translation(-center),
        ))
        .id();
    let parent = commands
        .spawn((Transform::default(), Visibility::default(), mover))
        .add_child(model)
        .id();

    match vehicle {
        Vehicle::Jet => {
            // Afterburner glow at the tail.
            commands.entity(parent).with_child((
                Mesh3d(meshes.add(Sphere::new(0.55))),
                MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::BLACK,
                    emissive: LinearRgba::rgb(4000.0, 1600.0, 500.0),
                    ..default()
                })),
                Transform::from_xyz(0.0, 1.85, 8.6).with_scale(Vec3::new(1.0, 1.0, 1.6)),
            ));
        }
        Vehicle::Car => {
            if let Mover::StreetCar(..) = mover {
                let lamp = meshes.add(Cuboid::new(0.28, 0.1, 0.05));
                let head = materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    emissive: LinearRgba::rgb(2500.0, 2300.0, 1900.0),
                    ..default()
                });
                let tail = materials.add(StandardMaterial {
                    base_color: Color::srgb(1.0, 0.0, 0.0),
                    emissive: LinearRgba::rgb(2500.0, 30.0, 10.0),
                    ..default()
                });
                for x in [-0.72, 0.72] {
                    commands.entity(parent).with_children(|c| {
                        c.spawn((
                            Mesh3d(lamp.clone()),
                            MeshMaterial3d(head.clone()),
                            Transform::from_xyz(x, 0.55, -2.45),
                        ));
                        c.spawn((
                            Mesh3d(lamp.clone()),
                            MeshMaterial3d(tail.clone()),
                            Transform::from_xyz(x, 0.75, 2.55),
                        ));
                    });
                }
            }
        }
        Vehicle::Porsche => {}
    }
    parent
}

/// Distance from the road center of the lane the `forest_fly` camera tracks along.
const FLY_LANE: f32 = 12.0;

/// The winding forest road: z as a function of x.
fn road_z(x: f32) -> f32 {
    9.0 * ops::sin(x / 22.0) + 3.0 * ops::sin(x / 7.0)
}

fn spawn_forest(commands: &mut Commands, asset_server: &AssetServer) {
    // Photoscanned assets use offline-decimated copies (`_lod`, trees ~100k triangles each).
    let load = |path: &str| -> Handle<WorldAsset> {
        // Every forest asset goes through the offline decimator, which also bakes tangents.
        let suffix = "lod";
        asset_server.load(GltfAssetLabel::Scene(0).from_asset(format!("eval_dl/{path}/{path}_{suffix}.gltf")))
    };
    let small = load("tree_small_02");
    let olive = load("island_tree_02");
    let sapling = load("fir_sapling_medium");
    let rocks = load("rock_moss_set_01");
    let log = load("dead_tree_trunk");
    let stump = load("tree_stump_01");
    let fern = load("fern_02");
    let shrub = load("shrub_04");
    let nettle = load("nettle_plant");
    let grass = [load("grass_medium_01"), load("grass_medium_02")];

    let mut i = 0u32;
    let mut place = |handle: &Handle<WorldAsset>, position: Vec3, scale: f32| {
        i += 1;
        commands.spawn((
            WorldAssetRoot(handle.clone()),
            Transform::from_translation(position)
                .with_rotation(Quat::from_rotation_y(hash(i * 3 + 1) * TAU))
                .with_scale(Vec3::splat(scale * (0.8 + 0.4 * hash(i * 5 + 2)))),
        ));
    };
    // Tall trees: mostly pines and firs, with smaller broadleaf trees mixed in.
    let tree = |place: &mut dyn FnMut(&Handle<WorldAsset>, Vec3, f32), p: Vec3, r: f32| {
        if r < 0.4 {
            place(&small, p, 1.9);
        } else if r < 0.7 {
            place(&sapling, p, 1.4);
        } else {
            place(&olive, p, 2.5);
        }
    };
    // Ground cover.
    let cover = |place: &mut dyn FnMut(&Handle<WorldAsset>, Vec3, f32), p: Vec3, r: f32| {
        if r < 0.55 {
            place(&grass[(r * 100.0) as usize % 2], p, 3.0);
        } else if r < 0.7 {
            place(&fern, p, 2.0);
        } else if r < 0.82 {
            place(&nettle, p, 3.0);
        } else if r < 0.94 {
            place(&shrub, p, 3.0);
        } else if r < 0.97 {
            place(&stump, p, 1.0);
        } else {
            place(&rocks, p, 0.35);
        }
    };

    let mut x = -170.0;
    let mut k = 0u32;
    while x < 170.0 {
        for side in [-1.0f32, 1.0] {
            // Two to three trees per side every 4 m, from the road edge into the forest.
            for row in 0..3 {
                k += 1;
                if row == 2 && hash(k * 3) < 0.5 {
                    continue;
                }
                let offset = 6.0 + row as f32 * 9.0 + 8.0 * hash(k * 5);
                // Keep a lane clear for the side-tracking camera of `forest_fly`.
                if side > 0.0 && (offset - FLY_LANE).abs() < 2.5 {
                    continue;
                }
                let tx = x + 4.0 * hash(k * 7);
                tree(&mut place, Vec3::new(tx, 0.0, road_z(tx) + side * offset), hash(k * 29));
            }
            // Undergrowth along the verge and between the trees.
            for _ in 0..4 {
                k += 1;
                let offset = 4.0 + 18.0 * hash(k * 37).powf(1.5);
                let cx = x + 4.0 * hash(k * 41);
                cover(&mut place, Vec3::new(cx, 0.0, road_z(cx) + side * offset), hash(k * 43));
            }
            if hash(k * 47) < 0.15 {
                let cx = x + 2.0;
                let h = if hash(k * 53) < 0.5 { &rocks } else { &log };
                place(h, Vec3::new(cx, 0.0, road_z(cx) + side * 9.0), 0.7);
            }
        }
        x += 5.0;
    }
}

fn spawn_street(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.6, 0.7, 1.0),
        brightness: 15.0,
        ..default()
    });
    // Moonlight.
    commands.spawn((
        DirectionalLight {
            illuminance: 3.0,
            color: Color::srgb(0.7, 0.8, 1.0),
            ..default()
        },
        Transform::default().looking_to(Vec3::new(0.3, -1.0, 0.4), Vec3::Y),
    ));
    // Asphalt and sidewalks.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(600.0, 14.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.05, 0.05, 0.055),
            perceptual_roughness: 0.45,
            ..default()
        })),
    ));
    let sidewalk = materials.add(StandardMaterial {
        base_color: Color::srgb(0.25, 0.24, 0.23),
        perceptual_roughness: 0.8,
        ..default()
    });
    for z in [22.0, -22.0] {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::new(600.0, 0.15, 30.0))),
            MeshMaterial3d(sidewalk.clone()),
            Transform::from_xyz(0.0, 0.0, z),
        ));
    }
    // Lane markings.
    let dash = meshes.add(Cuboid::new(3.0, 0.01, 0.15));
    let paint = materials.add(StandardMaterial {
        base_color: Color::srgb(0.9, 0.85, 0.6),
        ..default()
    });
    for i in -40..40 {
        commands.spawn((
            Mesh3d(dash.clone()),
            MeshMaterial3d(paint.clone()),
            Transform::from_xyz(i as f32 * 7.0, 0.005, 0.0),
        ));
    }
    // Street lamps with warm lights, on both sides.
    let lamp = asset_server
        .load(GltfAssetLabel::Scene(0).from_asset("eval_dl/street_lamp_01/street_lamp_01_1k.gltf"));
    for i in -6..=6 {
        for side in [-1.0f32, 1.0] {
            let x = i as f32 * 16.0 + if side > 0.0 { 0.0 } else { 8.0 };
            commands.spawn((
                WorldAssetRoot(lamp.clone()),
                Transform::from_xyz(x, 0.0, side * 7.8)
                    .with_scale(Vec3::splat(1.6))
                    .with_rotation(Quat::from_rotation_y(if side > 0.0 { PI } else { 0.0 })),
            ));
            commands.spawn((
                PointLight {
                    color: Color::srgb(1.0, 0.75, 0.45),
                    intensity: 600_000.0,
                    range: 30.0,
                    shadow_maps_enabled: false,
                    ..default()
                },
                Transform::from_xyz(x, 5.8, side * 7.0),
            ));
        }
    }
    // Barriers near the camera, for depth.
    let barrier = asset_server.load(
        GltfAssetLabel::Scene(0)
            .from_asset("eval_dl/concrete_road_barrier/concrete_road_barrier_1k.gltf"),
    );
    for i in 0..3 {
        commands.spawn((
            WorldAssetRoot(barrier.clone()),
            Transform::from_xyz(-6.0 + i as f32 * 2.6, 0.075, 7.4),
        ));
    }
    // Traffic: lane offset, speed, phase.
    for (lane, speed, phase) in [
        (-1.8, 38.0, 0.0),
        (1.8, -32.0, 0.35),
        (-1.8, 30.0, 0.7),
        (1.8, -44.0, 0.9),
    ] {
        spawn_vehicle(
            commands,
            asset_server,
            meshes,
            materials,
            Vehicle::Car,
            Mover::StreetCar(lane, speed, phase),
        );
    }
}

/// Deterministic per-index pseudo random value in [0, 1).
fn hash(i: u32) -> f32 {
    let mut x = i.wrapping_mul(747796405).wrapping_add(2891336453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277803737);
    x = (x >> 22) ^ x;
    (x as f32) / (u32::MAX as f32)
}

// -------------------------------------------------------------------------------------------------
// Destruction
// -------------------------------------------------------------------------------------------------

#[derive(Component)]
struct Debris {
    start: Vec3,
    velocity: Vec3,
    spin_axis: Dir3,
    spin_rate: f32,
    half: f32,
}

const EXPLOSION_TIME: f32 = 0.5;
const GRAVITY: f32 = -9.8;

fn spawn_debris(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    night: bool,
) {
    let cube = meshes.add(Cuboid::from_length(1.0));
    // At night, bright saturated colors, so that each block's blur and how blurs overlap are easy to
    // follow, every block glowing and about a third with a checker texture. By day, plain red.
    let checker: Handle<Image> = asset_server.load("textures/uv_checker_bw.png");
    let hues: [(f32, f32, f32); 8] = [
        (0.95, 0.10, 0.10),
        (1.00, 0.45, 0.00),
        (1.00, 0.85, 0.05),
        (0.20, 0.85, 0.15),
        (0.00, 0.80, 0.90),
        (0.10, 0.30, 1.00),
        (0.85, 0.10, 0.85),
        (0.95, 0.95, 0.95),
    ];
    let palette: Vec<_> = (0..24)
        .map(|k| {
            // By day, plain red blocks: nothing glows, so the blur is all that changes them.
            let (r, g, b) = if night { hues[k % 8] } else { hues[0] };
            let glowing = (8..16).contains(&k);
            let textured = night && k >= 16;
            materials.add(StandardMaterial {
                base_color: Color::srgb(r, g, b),
                // By day one block in five glows; at night every block glows in its own color,
                // as there is nothing else to light them.
                emissive: LinearRgba::rgb(r, g, b)
                    * match (night, glowing) {
                        (false, true) => 0.0,
                        (false, false) => 0.0,
                        (true, true) => 30.0,
                        (true, false) => 5.0,
                    },
                base_color_texture: textured.then(|| checker.clone()),
                perceptual_roughness: 0.35,
                ..default()
            })
        })
        .collect();
    // Few, large, fast blocks, so that each one's blur can be followed on its own.
    let size = 0.6;
    let center = Vec3::new(0.0, 1.0, 0.0);
    let mut i = 0u32;
    for y in 0..4 {
        for x in 0..3 {
            for z in 0..3 {
                let start = Vec3::new(
                    (x as f32 - 1.0) * size,
                    (y as f32 + 0.5) * size,
                    (z as f32 - 1.0) * size,
                );
                let away = (start - center).normalize_or_zero();
                let strength = 12.0 + 18.0 * hash(i * 3);
                let velocity = away * strength
                    + Vec3::new(hash(i * 5) - 0.5, hash(i * 7) * 0.8, hash(i * 11) - 0.5) * 6.0;
                let spin_axis = Dir3::new(Vec3::new(
                    hash(i * 13) - 0.5,
                    hash(i * 17) - 0.5,
                    hash(i * 19) - 0.5,
                ))
                .unwrap_or(Dir3::Y);
                commands.spawn((
                    Mesh3d(cube.clone()),
                    MeshMaterial3d(
                        palette[(i % 8
                            + match hash(i * 29) {
                                h if h < 0.2 => 8,
                                h if h < 0.55 => 16,
                                _ => 0,
                            }) as usize]
                            .clone(),
                    ),
                    Transform::from_translation(start).with_scale(Vec3::splat(size * 0.97)),
                    Debris {
                        start,
                        velocity,
                        spin_axis,
                        spin_rate: 4.0 + 20.0 * hash(i * 23),
                        half: size * 0.49,
                    },
                ));
                i += 1;
            }
        }
    }
}

fn animate_debris(
    clock: Res<Clock>,
    mut debris: Query<(&mut Transform, &Debris)>,
) {
    let t = clock.t() - EXPLOSION_TIME;
    if t <= 0.0 {
        return;
    }
    for (mut transform, d) in &mut debris {
        // Ballistic flight until the debris hits the ground, then it slides to a stop.
        let a = 0.5 * GRAVITY;
        let b = d.velocity.y;
        let c = d.start.y - d.half;
        let landing = (-b - (b * b - 4.0 * a * c).sqrt()) / (2.0 * a);
        let flight = t.min(landing);
        let mut p = d.start + d.velocity * flight + Vec3::Y * (a * flight * flight);
        let mut spin = d.spin_rate * flight;
        if t > landing {
            let slide = t - landing;
            let damping = 3.0;
            let travel = (1.0 - (-damping * slide).exp()) / damping;
            p += Vec3::new(d.velocity.x, 0.0, d.velocity.z) * 0.5 * travel;
            p.y = d.half;
            spin += d.spin_rate * 0.3 * travel;
        }
        transform.translation = p;
        transform.rotation = Quat::from_axis_angle(*d.spin_axis, spin);
    }
}

// -------------------------------------------------------------------------------------------------
// Projectiles
// -------------------------------------------------------------------------------------------------

#[derive(Component)]
struct Projectile {
    start: Vec3,
    velocity: Vec3,
    fire_time: f32,
    period: f32,
}

fn spawn_projectiles(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    colorful: bool,
) {
    // Bright spheres of many colours, for the open-sky shot.
    let palette = [
        Color::srgb(1.0, 0.15, 0.1),
        Color::srgb(1.0, 0.6, 0.05),
        Color::srgb(1.0, 0.95, 0.1),
        Color::srgb(0.2, 0.9, 0.2),
        Color::srgb(0.1, 0.8, 1.0),
        Color::srgb(0.25, 0.3, 1.0),
        Color::srgb(0.8, 0.2, 1.0),
        Color::srgb(1.0, 0.3, 0.7),
    ]
    .map(|color| {
        materials.add(StandardMaterial {
            base_color: color,
            emissive: LinearRgba::from(color) * 15.0,
            ..default()
        })
    });
    let ball = meshes.add(Sphere::new(0.11));
    let tracer = materials.add(StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::rgb(300.0, 90.0, 10.0),
        ..default()
    });
    let slug = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.6, 0.3),
        metallic: 1.0,
        perceptual_roughness: 0.3,
        ..default()
    });
    let small = meshes.add(Sphere::new(0.035));
    let shell = meshes.add(Capsule3d::new(0.05, 0.16));
    for i in 0..28u32 {
        // Lanes alternate in front of and behind the helmet (the camera looks along +X).
        let x = if i % 2 == 0 {
            -1.4 - 0.8 * hash(i)
        } else {
            1.2 + 1.2 * hash(i)
        };
        let y = 0.4 + 2.0 * hash(i * 31);
        let dir = if i % 4 < 2 { 1.0 } else { -1.0 };
        let speed = 30.0 + 25.0 * hash(i * 37);
        let tracer_round = i % 3 != 0;
        let (mesh, material) = if colorful {
            (ball.clone(), palette[i as usize % palette.len()].clone())
        } else if tracer_round {
            (small.clone(), tracer.clone())
        } else {
            (shell.clone(), slug.clone())
        };
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            // Spawned and despawned out of view (the far lane sees about 6.6 m to each side), so
            // that no streak is cut short by a projectile appearing or vanishing mid-air: its
            // motion vector would extend the blur to where it never was.
            Transform::from_xyz(x, y, -11.0 * dir),
            Projectile {
                start: Vec3::new(x, y, -11.0 * dir),
                velocity: Vec3::new(0.0, 1.5 * (hash(i * 41) - 0.5), speed * dir),
                fire_time: hash(i * 43) * 0.8,
                period: 0.8,
            },
        ));
    }
}

fn speed() -> f32 {
    std::env::var("MB_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0)
}

fn animate_projectiles(clock: Res<Clock>, mut projectiles: Query<(&mut Transform, &Projectile)>) {
    let t = clock.t() * speed();
    for (mut transform, p) in &mut projectiles {
        let local = (t - p.fire_time).rem_euclid(p.period);
        transform.translation = p.start + p.velocity * local;
        transform.rotation = Quat::from_rotation_arc(Vec3::Y, p.velocity.normalize());
    }
}

// -------------------------------------------------------------------------------------------------
// Camera pan
// -------------------------------------------------------------------------------------------------

fn animate_pan(clock: Res<Clock>, camera: Single<&mut Transform, With<Camera3d>>) {
    let t = clock.t();
    let mut camera = camera.into_inner();
    // Whip pan, like a player flicking a mouse.
    let yaw = -PI / 2.0 + 1.2 * ops::sin(t * 2.5);
    *camera = Transform::from_xyz(-10.0, 1.8, 0.0)
        .with_rotation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-0.05));
}

// -------------------------------------------------------------------------------------------------
// Jet
// -------------------------------------------------------------------------------------------------

fn jet_position(t: f32) -> Vec3 {
    // A fast, low pass over the clearing from right to left, curving slightly towards the camera.
    // 250 m/s, a fast low-level flyby. The curve is measured in seconds, so it keeps its shape
    // at any speed.
    let s = (t - 1.0) * 250.0;
    let c = (t - 1.0) * 140.0;
    Vec3::new(-s, 9.0 + 0.0004 * c * c, -34.0 + 0.0012 * c * c)
}

fn animate_jet(
    clock: Res<Clock>,
    scene: Res<Scene>,
    movers: Query<(&mut Transform, &Mover), Without<Camera3d>>,
    camera: Single<&mut Transform, With<Camera3d>>,
) {
    // Faster jets still pass the center of their flight at t = 1.
    let t = ((clock.t() - 1.0) * speed() + 1.0).rem_euclid(2.0);
    let p = jet_position(t);
    for (mut transform, mover) in movers {
        if let Mover::Jet = mover {
            let forward = (jet_position(t + 0.01) - p).normalize();
            *transform = Transform::from_translation(p).looking_to(forward, Vec3::Y);
            transform.rotate_local_z(-0.5 * ops::sin((t - 1.0) * 1.2));
        }
    }
    if *scene == Scene::JetTrack {
        let mut camera = camera.into_inner();
        camera.look_at(p, Vec3::Y);
    }
}

// -------------------------------------------------------------------------------------------------
// Forest
// -------------------------------------------------------------------------------------------------

/// Forest car speed along x, in m/s.
const FOREST_CAR_SPEED: f32 = 34.0;

fn forest_car_position(t: f32) -> Vec3 {
    let x = -120.0 + t * FOREST_CAR_SPEED;
    Vec3::new(x, 0.0, road_z(x))
}

fn animate_forest(
    clock: Res<Clock>,
    scene: Res<Scene>,
    movers: Query<(&mut Transform, &Mover), Without<Camera3d>>,
    camera: Single<&mut Transform, With<Camera3d>>,
) {
    let t = clock.t().rem_euclid(7.0);
    let p = forest_car_position(t);
    let ahead = forest_car_position(t + 0.05);
    for (mut transform, mover) in movers {
        if let Mover::ForestCar = mover {
            *transform = Transform::from_translation(p).looking_at(ahead, Vec3::Y);
        }
    }
    let mut camera = camera.into_inner();
    match *scene {
        Scene::ForestChase => {
            // Drone chase: behind and to the side of the car, low, swinging between the trees.
            let behind = forest_car_position(t - 0.28);
            let swing = ops::sin(t * 0.9) * 4.0;
            *camera = Transform::from_translation(
                behind + Vec3::Y * (2.4 + 0.8 * ops::sin(t * 0.6)) + Vec3::Z * swing,
            )
            .looking_at(p + Vec3::Y * 0.8, Vec3::Y);
        }
        _ => {
            // Tracking shot through the trees: the camera keeps pace with the car from the side,
            // inside the forest, so the trees between the camera and the road whip past in the
            // foreground while the car stays framed.
            let x = p.x - 2.0;
            let eye = Vec3::new(x, 1.7 + 0.3 * ops::sin(t * 1.3), road_z(x) + FLY_LANE);
            *camera = Transform::from_translation(eye).looking_at(p + Vec3::Y * 0.7, Vec3::Y);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Car wheels
// -------------------------------------------------------------------------------------------------

// The VW I.D. R model, in its own units: the front wheels are separate nodes, modelled steered 15°
// about their hubs, and the rear wheels are a copy of them baked into the body mesh.
const WHEEL_HUB_FRONT: Vec3 = Vec3::new(2.9675, 0.9946, 5.4537);
const WHEEL_HUB_REAR_Z: f32 = -2.885;
const WHEEL_RADIUS: f32 = 1.127;
/// Model units to meters, as in `spawn_vehicle`.
const CAR_SCALE: f32 = 0.315;

/// Spins about `hub` (in its parent's space) with the distance its vehicle has travelled.
#[derive(Component)]
struct Wheel {
    hub: Vec3,
    /// Rolling radius, in meters.
    radius: f32,
    /// The node's own transform, which spinning is applied on top of.
    base: Transform,
    /// Turn about Y, at the hub, that straightens a wheel modelled steered.
    straighten: f32,
}

impl Wheel {
    fn idr(hub: Vec3) -> Self {
        Wheel { hub, radius: WHEEL_RADIUS * CAR_SCALE, base: Transform::IDENTITY, straighten: 0.0 }
    }
}

/// The Porsche's wheel nodes, each with its hub in the parent node's space, measured from the
/// tires: (name, hub, straightening turn). The front wheels are modelled steered 18.5°.
const PORSCHE_WHEELS: [(&str, Vec3, f32); 4] = [
    ("Circle.038_1", Vec3::new(-1.087, 0.5572, -1.2086), 0.0),
    ("Circle.050_51", Vec3::new(1.087, 0.5572, -1.2085), 0.0),
    ("Circle.037_2", Vec3::new(-1.0602, 0.5572, 1.9592), 0.3237),
    ("Circle.051_37", Vec3::new(1.0602, 0.5572, 1.9872), 0.3237),
];
/// The Porsche's tire radius in meters: 0.595 parent units, under the model's 0.8125 scale.
const PORSCHE_WHEEL_RADIUS: f32 = 0.4834;

#[derive(Component)]
struct WheelsRigged;

/// Straightens the front wheels, cuts the rear wheels out of the body mesh as their own entities,
/// and gives each a `Wheel`. Runs as car scenes finish spawning.
fn rig_wheels(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    // The rear wheels cut out of each body mesh asset: (left, right).
    mut rear: Local<bevy::platform::collections::HashMap<AssetId<Mesh>, (Handle<Mesh>, Handle<Mesh>)>>,
    mut pending: Local<Vec<Entity>>,
    added: Query<(Entity, &Name), Added<Name>>,
    nodes: Query<(&Name, Option<&Children>), Without<WheelsRigged>>,
    transforms: Query<&Transform>,
    mesh_entities: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
) {
    pending.extend(
        added
            .iter()
            .filter(|(_, n)| {
                matches!(n.as_str(), "wheel_R" | "wheel_L" | "idr_body" | "Plane.015_62")
                    || PORSCHE_WHEELS.iter().any(|w| w.0 == n.as_str())
            })
            .map(|(e, _)| e),
    );
    pending.retain(|&entity| {
        let Ok((name, children)) = nodes.get(entity) else {
            return false;
        };
        if let Some(&(_, hub, straighten)) = PORSCHE_WHEELS.iter().find(|w| w.0 == name.as_str()) {
            let base = transforms.get(entity).copied().unwrap_or_default();
            commands.entity(entity).insert((
                WheelsRigged,
                Wheel { hub, radius: PORSCHE_WHEEL_RADIUS, base, straighten },
            ));
            return false;
        }
        match name.as_str() {
            // The Porsche's ground plane, which would cut through the bottom of its tires.
            "Plane.015_62" => {
                commands.entity(entity).insert((WheelsRigged, Visibility::Hidden));
                false
            }
            "wheel_R" | "wheel_L" => {
                let side = if name.as_str() == "wheel_R" { 1.0 } else { -1.0 };
                commands.entity(entity).insert((
                    WheelsRigged,
                    Wheel::idr(WHEEL_HUB_FRONT * Vec3::new(side, 1.0, 1.0)),
                ));
                false
            }
            _ => {
                let Some((mesh, material)) =
                    children.into_iter().flatten().find_map(|&c| mesh_entities.get(c).ok())
                else {
                    return true;
                };
                if !rear.contains_key(&mesh.id()) {
                    let Some(split) = meshes.get(&mesh.0).and_then(split_rear_wheels) else {
                        return true;
                    };
                    let (body, left, right) = split;
                    let (left, right) = (meshes.add(left), meshes.add(right));
                    if let Some(mut m) = meshes.get_mut(&mesh.0) {
                        *m = body;
                    }
                    rear.insert(mesh.id(), (left, right));
                }
                let (left, right) = rear[&mesh.id()].clone();
                let material = material.0.clone();
                commands.entity(entity).insert(WheelsRigged).with_children(|c| {
                    for (side, handle) in [(-1.0, left), (1.0, right)] {
                        let hub = Vec3::new(WHEEL_HUB_FRONT.x * side, WHEEL_HUB_FRONT.y, WHEEL_HUB_REAR_Z);
                        c.spawn((Mesh3d(handle), MeshMaterial3d(material.clone()), Wheel::idr(hub)));
                    }
                });
                false
            }
        }
    });
}

/// Splits a body mesh into (body, left rear wheel, right rear wheel) by triangle position.
fn split_rear_wheels(mesh: &Mesh) -> Option<(Mesh, Mesh, Mesh)> {
    use bevy::mesh::{Indices, VertexAttributeValues};
    let Some(VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let in_wheel = |i: u32, side: f32| {
        let p = positions[i as usize];
        (2.55..=3.38).contains(&(p[0] * side))
            && Vec2::new(p[1] - WHEEL_HUB_FRONT.y, p[2] - WHEEL_HUB_REAR_Z).length() <= WHEEL_RADIUS + 0.01
    };
    let indices: Vec<u32> = mesh.indices()?.iter().map(|i| i as u32).collect();
    let (mut body, mut left, mut right) = (Vec::new(), Vec::new(), Vec::new());
    for t in indices.chunks_exact(3) {
        if t.iter().all(|&i| in_wheel(i, 1.0)) {
            right.extend_from_slice(t);
        } else if t.iter().all(|&i| in_wheel(i, -1.0)) {
            left.extend_from_slice(t);
        } else {
            body.extend_from_slice(t);
        }
    }
    let with = |indices: Vec<u32>| {
        let mut m = mesh.clone();
        m.insert_indices(Indices::U32(indices));
        m
    };
    Some((with(body), with(left), with(right)))
}

/// Rolls each wheel through the distance its car has travelled, about its hub, wheels straight.
fn spin_wheels(
    clock: Res<Clock>,
    mut wheels: Query<(Entity, &Wheel, &mut Transform)>,
    parents: Query<&ChildOf>,
    movers: Query<&Mover>,
) {
    for (entity, wheel, mut transform) in &mut wheels {
        let Some(mover) = parents.iter_ancestors(entity).find_map(|a| movers.get(a).ok()) else {
            continue;
        };
        let distance = match *mover {
            Mover::ForestCar => FOREST_CAR_SPEED * clock.t().rem_euclid(7.0),
            Mover::StreetCar(_, speed, _) => speed.abs() * clock.t(),
            Mover::TurnCar => TURN_SPEED * clock.t(),
            Mover::Roll => roll_distance(clock.t()),
            Mover::Jet => continue,
        };
        // The model faces +Z, so rolling forward turns the wheels about +X. In the turn the front
        // wheels steer left, towards the model's +X.
        let angle = distance / wheel.radius;
        let steer = if matches!(mover, Mover::TurnCar) && wheel.hub.z > 0.0 {
            TURN_STEER
        } else {
            0.0
        };
        let turn = Quat::from_rotation_y(steer)
            * Quat::from_rotation_x(angle)
            * Quat::from_rotation_y(wheel.straighten);
        *transform = Transform::from_translation(wheel.hub)
            * Transform::from_rotation(turn)
            * Transform::from_translation(-wheel.hub)
            * wheel.base;
    }
}

// -------------------------------------------------------------------------------------------------
// Car turn
// -------------------------------------------------------------------------------------------------

/// Speed through the turn, in m/s.
const TURN_SPEED: f32 = 30.0;
/// Radius of the turn, in m. Its closest point to the camera is the origin.
const TURN_RADIUS: f32 = 20.0;
const TURN_CAMERA_Z: f32 = 6.0;
/// Front wheel angle for the turn: about the wheelbase over the radius.
const TURN_STEER: f32 = 0.14;

fn animate_turn(clock: Res<Clock>, movers: Query<(&mut Transform, &Mover)>) {
    // Left to right in front of the camera, turning left (away from it), passing the closest
    // point at t = 1, then around the circle and back.
    let angle = ((clock.t() - 1.0) * TURN_SPEED / TURN_RADIUS + PI).rem_euclid(TAU) - PI;
    let center = Vec3::new(0.0, 0.0, -TURN_RADIUS);
    let position = center + TURN_RADIUS * Vec3::new(ops::sin(angle), 0.0, ops::cos(angle));
    let heading = Vec3::new(ops::cos(angle), 0.0, -ops::sin(angle));
    for (mut transform, mover) in movers {
        if let Mover::TurnCar = mover {
            *transform = Transform::from_translation(position).looking_to(heading, Vec3::Y);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Wheel
// -------------------------------------------------------------------------------------------------

/// The car's acceleration down the straight, in m/s², about what a fast car manages. From a
/// standstill at t = 0 it reaches 25 m/s at t = 4 s, when its wheels turn 99° a frame at 30 fps.
const ROLL_ACCEL: f32 = 6.25;
/// Where the car starts on the straight, along X.
const ROLL_START: f32 = -200.0;

/// Distance travelled down the straight at scene time `t`.
fn roll_distance(t: f32) -> f32 {
    let t = t.max(0.0);
    0.5 * ROLL_ACCEL * t * t
}

fn animate_roll(
    clock: Res<Clock>,
    movers: Query<(&mut Transform, &Mover), Without<Camera3d>>,
    camera: Single<&mut Transform, With<Camera3d>>,
) {
    let x = ROLL_START + roll_distance(clock.t());
    for (mut transform, mover) in movers {
        if let Mover::Roll = mover {
            *transform = Transform::from_xyz(x, 0.0, 0.0).looking_to(Vec3::X, Vec3::Y);
        }
    }
    // Low, alongside and a little ahead, looking back at the side of the car.
    *camera.into_inner() = Transform::from_xyz(x + 1.2, 0.75, 4.4)
        .looking_at(Vec3::new(x + 0.2, 0.5, 0.0), Vec3::Y);
}

// -------------------------------------------------------------------------------------------------
// Night street
// -------------------------------------------------------------------------------------------------

fn animate_street(clock: Res<Clock>, movers: Query<(&mut Transform, &Mover)>) {
    let t = clock.t();
    for (mut transform, mover) in movers {
        if let Mover::StreetCar(lane, speed, phase) = *mover {
            // Each car loops over a 220 m stretch of road centered on the camera.
            let span = 220.0;
            let x = (t * speed.abs() + phase * span).rem_euclid(span) - span / 2.0;
            let x = if speed < 0.0 { -x } else { x };
            *transform = Transform::from_xyz(x, 0.0, lane)
                .looking_to(Vec3::X * speed.signum(), Vec3::Y);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Shooter
// -------------------------------------------------------------------------------------------------

const SHOT_INTERVAL: f32 = 0.11;
/// In m/s.
const SHOT_SPEED: f32 = 28.0;
const SHOT_RADIUS: f32 = 0.2;
/// The end of the gun's barrel, from the camera.
const MUZZLE: Vec3 = Vec3::new(0.3, -0.24, -1.0);

/// Fired at `index * SHOT_INTERVAL`.
#[derive(Component)]
struct Shot(u32);

#[derive(Component)]
struct Gun;

/// Where the player looks: (time, degrees right of -Z, degrees up).
const LOOK: [(f32, f32, f32); 8] = [
    (0.0, 0.0, 1.0),
    (1.1, 0.0, 4.0),
    (1.5, 34.0, 7.0),
    (2.5, 22.0, 4.0),
    (2.95, -40.0, 8.0),
    (4.0, -24.0, 5.0),
    (4.45, 4.0, 14.0),
    (6.0, 0.0, 3.0),
];

/// The player runs between the boxes, weaving and flicking the view between targets.
fn player(t: f32) -> Transform {
    let next = LOOK.iter().position(|k| k.0 > t).unwrap_or(LOOK.len() - 1).max(1);
    let (a, b) = (LOOK[next - 1], LOOK[next]);
    let s = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    let s = s * s * (3.0 - 2.0 * s);
    let right = a.1.lerp(b.1, s).to_radians();
    let up = a.2.lerp(b.2, s).to_radians();
    Transform::from_xyz(
        0.7 * ops::sin(1.1 * t),
        1.45 + 0.03 * ops::sin(t * 13.0),
        5.0 - 2.6 * t,
    )
    .with_rotation(Quat::from_rotation_y(-right) * Quat::from_rotation_x(up))
}

/// How far the last shot has pushed the gun back.
fn recoil(t: f32) -> Vec3 {
    Vec3::Z * 0.06 * ops::exp(-22.0 * t.rem_euclid(SHOT_INTERVAL))
}

/// The boxes that the balls bounce off: center, half size and which color.
fn boxes() -> Vec<(Vec3, Vec3, usize)> {
    let mut boxes = Vec::new();
    // One in each cell of a grid, so that none overlap, with an aisle for the player.
    for row in 0..14i32 {
        for column in -4..=4i32 {
            let i = (row * 9 + column + 4) as u32;
            if column == 0 && row < 9 || hash(i * 3) < 0.25 {
                continue;
            }
            let half = Vec3::new(0.5 + 0.8 * hash(i * 5), 0.4 + 2.0 * hash(i * 7).powi(2), 0.5 + 0.8 * hash(i * 11));
            let slack = 1.75 - half;
            let center = Vec3::new(
                column as f32 * 3.8 + slack.x * (hash(i * 13) * 2.0 - 1.0),
                half.y,
                4.0 - row as f32 * 3.8 + slack.z * (hash(i * 17) * 2.0 - 1.0),
            );
            boxes.push((center, half, (hash(i * 19) * 6.0) as usize % 6));
        }
    }
    boxes
}

fn spawn_shooter(
    camera: Entity,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    commands.spawn((
        DirectionalLight {
            illuminance: bevy::light::light_consts::lux::RAW_SUNLIGHT,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_to(Vec3::new(-0.55, -0.6, -0.5), Vec3::Y),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(2000.0, 2000.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.8, 0.8, 0.8),
            perceptual_roughness: 0.9,
            ..default()
        })),
    ));
    let paints = [
        (0.02, 0.25, 0.95),
        (0.0, 0.7, 0.85),
        (1.0, 0.72, 0.0),
        (0.1, 0.7, 0.15),
        (0.45, 0.1, 0.85),
        (1.0, 0.4, 0.0),
    ]
    .map(|(r, g, b)| {
        materials.add(StandardMaterial {
            base_color: Color::srgb(r, g, b),
            perceptual_roughness: 0.6,
            ..default()
        })
    });
    for (center, half, paint) in boxes() {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid { half_size: half })),
            MeshMaterial3d(paints[paint].clone()),
            Transform::from_translation(center),
        ));
    }
    let red = materials.add(StandardMaterial {
        base_color: Color::srgb(0.9, 0.02, 0.02),
        perceptual_roughness: 0.3,
        clearcoat: 1.0,
        ..default()
    });
    let ball = meshes.add(Sphere::new(SHOT_RADIUS).mesh().uv(64, 32));
    for i in 0..60 {
        commands.spawn((
            Mesh3d(ball.clone()),
            MeshMaterial3d(red.clone()),
            Transform::from_scale(Vec3::splat(0.2)),
            Shot(i),
        ));
    }
    let metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.12, 0.13, 0.15),
        metallic: 0.8,
        perceptual_roughness: 0.4,
        ..default()
    });
    let trim = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.45, 0.05),
        perceptual_roughness: 0.5,
        ..default()
    });
    let along_z = Quat::from_rotation_x(PI / 2.0);
    let parts = [
        (meshes.add(Cylinder::new(0.075, 0.5)), metal.clone(), Vec3::new(0.0, 0.0, 0.26), along_z),
        (meshes.add(Torus::new(0.062, 0.095)), trim.clone(), Vec3::new(0.0, 0.0, 0.02), along_z),
        (meshes.add(Torus::new(0.068, 0.088)), trim, Vec3::new(0.0, 0.0, 0.4), along_z),
        (meshes.add(Cuboid::new(0.15, 0.17, 0.45)), metal, Vec3::new(0.0, -0.02, 0.68), Quat::IDENTITY),
    ];
    commands.entity(camera).with_children(|c| {
        c.spawn((Transform::from_translation(MUZZLE).with_scale(Vec3::splat(0.65)), Visibility::default(), Gun)).with_children(|c| {
            for (mesh, material, position, rotation) in parts {
                c.spawn((
                    Mesh3d(mesh),
                    MeshMaterial3d(material),
                    Transform::from_translation(position).with_rotation(rotation),
                ));
            }
        });
    });
}

fn animate_shooter(
    clock: Res<Clock>,
    mut shots: Query<(&mut Transform, &Shot), (Without<Camera3d>, Without<Gun>)>,
    gun: Single<&mut Transform, (With<Gun>, Without<Camera3d>)>,
    camera: Single<&mut Transform, With<Camera3d>>,
) {
    let t = clock.t();
    *camera.into_inner() = player(t);
    gun.into_inner().translation = MUZZLE + recoil(t);
    let boxes = boxes();
    for (mut transform, shot) in &mut shots {
        let fired = shot.0 as f32 * SHOT_INTERVAL;
        let age = t - fired;
        if age <= 0.0 {
            // Waiting out of sight in the barrel, so that its first motion vector starts there.
            *transform = Transform::from_translation(player(t) * (MUZZLE + recoil(t) + Vec3::Z * 0.1))
                .with_scale(Vec3::splat(0.2));
            continue;
        }
        let player = player(fired);
        let mut position = player * MUZZLE;
        // Towards what is in the middle of the view, 12 m away.
        let mut velocity = (player * Vec3::new(0.0, 0.0, -12.0) - position).normalize() * SHOT_SPEED;
        // Bounce off the ground and the boxes. Stepped from the shot every time, so that the scene
        // is the same whichever frames are rendered.
        let step = 1.0 / 480.0;
        for i in 0..(age / step).ceil() as u32 {
            let dt = step.min(age - i as f32 * step);
            velocity.y -= 9.8 * dt;
            position += velocity * dt;
            let ground = position.with_y(0.0);
            let touching = boxes.iter().map(|&(c, h, _)| position.clamp(c - h, c + h)).chain([ground]);
            for point in touching {
                let away = position - point;
                let normal = away.normalize_or(Vec3::Y);
                if away.length_squared() < SHOT_RADIUS * SHOT_RADIUS && velocity.dot(normal) < 0.0 {
                    velocity -= 1.75 * velocity.dot(normal) * normal;
                }
            }
        }
        // It swells to full size as it leaves the barrel.
        let scale = 0.2f32.lerp(1.0, (age / 0.07).min(1.0));
        *transform = Transform::from_translation(position).with_scale(Vec3::splat(scale));
    }
}

// -------------------------------------------------------------------------------------------------
// Test
// -------------------------------------------------------------------------------------------------

#[derive(Component)]
struct TestMover {
    start: Vec3,
    velocity: Vec3,
}

/// Spins in the `test` scene: rotation is `base` turned about its own z axis by `rate` radians a
/// second, all at `at`.
#[derive(Component, Clone, Copy)]
struct TestSpinner {
    at: Vec3,
    base: Quat,
    rate: f32,
}

fn spawn_test(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    use bevy::image::{ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor};
    use bevy::math::Affine2;
    let checker: Handle<Image> = asset_server
        .load_builder()
        .with_settings(|s: &mut ImageLoaderSettings| {
            s.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                address_mode_u: ImageAddressMode::Repeat,
                address_mode_v: ImageAddressMode::Repeat,
                ..ImageSamplerDescriptor::linear()
            });
        })
        .load("textures/uv_checker_bw.png");
    let mut material = |color: Color, scale: Vec2| {
        materials.add(StandardMaterial {
            base_color: color,
            // A zero scale marks a plain surface.
            base_color_texture: (scale != Vec2::ZERO).then(|| checker.clone()),
            uv_transform: Affine2::from_scale(scale),
            unlit: true,
            ..default()
        })
    };
    // (size, position at the captured frame, velocity in m/s, color, texture repeats)
    let objects = [
        // The wall is plain, so that blur over it is easy to see.
        (Vec3::new(120.0, 12.0, 0.1), Vec3::new(0.0, 1.5, -6.0), Vec3::ZERO, Color::srgb(0.16, 0.27, 0.45), Vec2::ZERO),
        (Vec3::new(0.5, 6.0, 0.5), Vec3::new(0.9, 1.5, -1.5), Vec3::ZERO, Color::srgb(0.3, 1.0, 0.3), Vec2::new(1.0, 6.0)),
        (Vec3::new(0.8, 6.0, 0.8), Vec3::new(0.0, 1.5, 0.0), Vec3::X * 20.0, Color::srgb(1.0, 0.55, 0.1), Vec2::new(1.0, 6.0)),
        (Vec3::splat(0.5), Vec3::new(-0.6, 0.8, 1.5), Vec3::X * -8.0, Color::srgb(1.0, 0.2, 0.8), Vec2::splat(1.0)),
        (Vec3::new(0.25, 6.0, 0.25), Vec3::new(0.15, 1.5, 2.0), Vec3::ZERO, Color::srgb(0.95, 0.95, 0.95), Vec2::new(1.0, 12.0)),
        // A box flying straight at the camera, off to the side: its blur spreads out from the
        // center of the view, as when zooming in.
        (Vec3::splat(0.7), Vec3::new(2.6, 0.6, -2.0), Vec3::Z * 10.0, Color::srgb(0.95, 0.85, 0.2), Vec2::splat(2.0)),
    ];
    for (size, at, velocity, color, scale) in objects {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::from_size(size))),
            MeshMaterial3d(material(color, scale)),
            Transform::from_translation(at),
            TestMover { start: at, velocity },
        ));
    }
    // Two spinners, their rates in turn per captured frame at the default MB_TIMESCALE of 4 (so a
    // quarter of that per 60 fps frame of scene time). A three-bladed propeller facing the camera,
    // at 60 degrees a frame, whose blades should blur into fans that stay inside their circle.
    let blade = meshes.add(Cuboid::new(0.18, 0.85, 0.05).mesh().build().translated_by(Vec3::Y * 0.5));
    let blade_material = material(Color::srgb(0.95, 0.3, 0.25), Vec2::ZERO);
    let hub = Vec3::new(2.9, 2.9, 0.0);
    for k in 0..3 {
        commands.spawn((
            Mesh3d(blade.clone()),
            MeshMaterial3d(blade_material.clone()),
            Transform::from_translation(hub),
            TestSpinner { at: hub, base: Quat::from_rotation_z(k as f32 * TAU / 3.0), rate: PI / 3.0 * 60.0 / 4.0 },
        ));
    }
    // A wheel turned 55 degrees away from the camera, as a car's wheel is seen from ahead of it,
    // at 120 degrees a frame. It is patterned like the quadrant disc of the `motion`
    // scene, so whether the blur follows the right ellipses shows: quadrants of alternating colour,
    // which should blur into smooth gradients, a ring near the rim, which should stay crisp, and a
    // ring of dots inside it, which should blur together into a band.
    // Each piece is its own spinner, with its offset baked into its mesh, like the propeller's
    // blades.
    let wheel_at = Vec3::new(-3.0, 2.8, -1.0);
    let wheel = TestSpinner { at: wheel_at, base: Quat::from_rotation_y(55f32.to_radians()), rate: 120f32.to_radians() * 60.0 / 4.0 };
    let colors = [material(Color::srgb(0.95, 0.7, 0.15), Vec2::ZERO), material(Color::srgb(0.2, 0.75, 0.65), Vec2::ZERO)];
    let mut pieces = Vec::new();
    for k in 0..4 {
        let quadrant = CircularSector::new(0.8, PI / 4.0).mesh().resolution(64).build()
            .rotated_by(Quat::from_rotation_z(k as f32 * PI / 2.0));
        pieces.push((quadrant, colors[k % 2].clone()));
    }
    let ring = Annulus::new(0.66, 0.73).mesh().resolution(96).build().translated_by(Vec3::Z * 0.01);
    pieces.push((ring, material(Color::srgb(0.95, 0.95, 0.95), Vec2::ZERO)));
    let dot_material = material(Color::srgb(0.9, 0.2, 0.2), Vec2::ZERO);
    for k in 0..12 {
        let angle = k as f32 * TAU / 12.0;
        let dot = Circle::new(0.055).mesh().build()
            .translated_by(Vec3::new(0.52 * ops::cos(angle), 0.52 * ops::sin(angle), 0.01));
        pieces.push((dot, dot_material.clone()));
    }
    for (mesh, piece_material) in pieces {
        commands.spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(piece_material),
            Transform::from_translation(wheel_at),
            wheel,
        ));
    }
    // A runner (Mixamo's Soldier, from the three.js examples) on an in-place run loop: the legs
    // swing against the static wall and the moving pillar, and the runner stays in frame.
    spawn_runner(
        commands,
        asset_server,
        Transform::from_xyz(-0.9, 0.0, 0.8).with_rotation(Quat::from_rotation_y(PI / 2.0)),
        (),
    );
    commands.spawn((
        DirectionalLight { illuminance: 8000.0, ..default() },
        Transform::from_xyz(2.0, 6.0, 6.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

/// Spawns Mixamo's Soldier (from the three.js examples), posed on its run loop by
/// `animate_test_runner`.
fn spawn_runner(commands: &mut Commands, asset_server: &AssetServer, transform: Transform, extra: impl Bundle) {
    const RUNNER: &str = "eval_dl/Soldier.glb";
    let clip = asset_server.load(GltfAssetLabel::Animation(1).from_asset(RUNNER));
    let (graph, node) = BlendGraph::from_clip(clip.clone());
    commands.insert_resource(TestRunAnimation { graph: asset_server.add(graph), node, clip });
    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(RUNNER))),
        transform,
        extra,
    ));
}

/// Distance from the camera to the runner's line, in meters.
const RUN_CAMERA_DISTANCE: f32 = 2.2;
/// Running speed in m/s, matched to the stride of the run loop so the feet don't slide.
const RUN_SPEED: f32 = 4.0;

/// Marks the runner that crosses the `run` scene.
#[derive(Component)]
struct RunnerPath;

/// Moves the runner left to right across the frame, passing the camera at t = 1 (frame 60) and
/// looping every 14 m.
fn animate_run(clock: Res<Clock>, mut runners: Query<&mut Transform, With<RunnerPath>>) {
    const SPAN: f32 = 14.0;
    let x = ((clock.t() - 1.0) * RUN_SPEED + SPAN / 2.0).rem_euclid(SPAN) - SPAN / 2.0;
    for mut transform in &mut runners {
        *transform = Transform::from_xyz(x, 0.0, 0.0).with_rotation(Quat::from_rotation_y(-PI / 2.0));
    }
}

#[derive(Resource)]
struct TestRunAnimation {
    graph: Handle<BlendGraph>,
    node: BlendNodeIndex,
    clip: Handle<AnimationClip>,
}

/// Poses the runner from the clock, so that every run renders the same frames.
fn animate_test_runner(
    mut commands: Commands,
    clock: Res<Clock>,
    animation: Option<Res<TestRunAnimation>>,
    clips: Res<Assets<AnimationClip>>,
    mut players: Query<(Entity, &mut AnimationPlayer, Has<BlendGraphHandle>)>,
) {
    let Some(animation) = animation else { return };
    let Some(duration) = clips.get(&animation.clip).map(AnimationClip::duration) else { return };
    for (entity, mut player, has_graph) in &mut players {
        if !has_graph {
            commands.entity(entity).insert(BlendGraphHandle(animation.graph.clone()));
        }
        player.play(animation.node).seek_to(clock.t().rem_euclid(duration)).pause();
    }
}

fn animate_test(
    clock: Res<Clock>,
    mut movers: Query<(&TestMover, &mut Transform), Without<TestSpinner>>,
    mut spinners: Query<(&TestSpinner, &mut Transform), Without<TestMover>>,
) {
    // Everything is at its spawn position at t = 1 (frame 60). Movers wrap around within 16 m of
    // it, so they keep crossing the frame.
    let t = clock.t() - 1.0;
    const SPAN: f32 = 16.0;
    for (mover, mut transform) in &mut movers {
        let offset = (mover.velocity * t + SPAN / 2.0).rem_euclid(Vec3::splat(SPAN)) - SPAN / 2.0;
        transform.translation = mover.start + offset;
    }
    for (spinner, mut transform) in &mut spinners {
        // Wrapped to whole turns, so the angle stays precise however long the clock runs.
        let angle = (spinner.rate * t).rem_euclid(TAU);
        *transform = Transform::from_translation(spinner.at).with_rotation(spinner.base * Quat::from_rotation_z(angle));
    }
}

// -------------------------------------------------------------------------------------------------
// Reel
// -------------------------------------------------------------------------------------------------

/// Frames per shot in the `reel` scene, `MB_REEL_PERIOD` or 12; each shot's camera motion is
/// centered on its middle frame.
fn reel_period() -> u32 {
    std::env::var("MB_REEL_PERIOD").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
}
/// Distance between dioramas, so that none shows in another's shots.
const REEL_SPACING: f32 = 2000.0;
/// Shots per diorama.
const REEL_SHOTS: u32 = 10;

/// `MB_REEL`: dioramas as `path[@scale][#clip]`, separated by `;`. Each plays all its animations
/// (or just `clip`) from the scene clock, and gets `REEL_SHOTS` shots: two static views, two orbits,
/// a fly-through, and tracking and dolly shots on whatever moves fastest in it.
const REEL_DEFAULT: &str = "models/DepthOfFieldExample/DepthOfFieldExample.glb;\
    models/IrradianceVolumeExample/IrradianceVolumeExample.glb;\
    models/VolumetricFogExample/VolumetricFogExample.glb;\
    models/animated/Fox.glb@0.02#2";

struct ReelEntry {
    path: String,
    root: Entity,
    origin: Vec3,
    clip: Option<usize>,
    gltf: Handle<bevy::gltf::Gltf>,
    graph: Option<(Handle<BlendGraph>, Vec<(BlendNodeIndex, Handle<AnimationClip>)>)>,
    /// Center and radius of the diorama's meshes, ignoring outliers such as sky domes.
    bounds: Option<(Vec3, f32)>,
    /// Props worth a close look: center and size, spread out, biggest first.
    props: Vec<(Vec3, f32)>,

    /// Fastest speed seen of each named node, and its last position and time.
    speeds: bevy::platform::collections::HashMap<Entity, (f32, Vec3, u32)>,
}

#[derive(Resource)]
struct Reel {
    entries: Vec<ReelEntry>,
    logged: u32,
    /// The current shot, and the direction and distance chosen for its camera.
    framing: Option<(u32, Vec3, f32)>,
}

fn spawn_reel(commands: &mut Commands, asset_server: &AssetServer) {
    let list = std::env::var("MB_REEL").unwrap_or_else(|_| REEL_DEFAULT.to_string());
    let mut entries = Vec::new();
    for (i, item) in list.split(';').map(str::trim).filter(|s| !s.is_empty()).enumerate() {
        let (rest, clip) = match item.split_once('#') {
            Some((r, c)) => (r, c.parse().ok()),
            None => (item, None),
        };
        let (path, scale) = match rest.split_once('@') {
            Some((p, s)) => (p.to_string(), s.parse().unwrap_or(1.0)),
            None => (rest.to_string(), 1.0),
        };
        let origin = Vec3::new(i as f32 * REEL_SPACING, 0.0, 0.0);
        let root = commands
            .spawn((
                WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(path.clone()))),
                Transform::from_translation(origin).with_scale(Vec3::splat(scale)),
            ))
            .id();
        info!("MBREEL diorama {i}: {path}");
        entries.push(ReelEntry {
            gltf: asset_server.load(path.clone()),
            path,
            root,
            origin,
            clip,
            graph: None,
            bounds: None,
            props: Vec::new(),
            speeds: default(),
        });
    }
    commands.insert_resource(Reel { entries, logged: u32::MAX, framing: None });
}

fn animate_reel(
    mut commands: Commands,
    clock: Res<Clock>,
    mut reel: ResMut<Reel>,
    gltfs: Res<Assets<bevy::gltf::Gltf>>,
    clips: Res<Assets<AnimationClip>>,
    mut graphs: ResMut<Assets<BlendGraph>>,
    mut players: Query<(Entity, &mut AnimationPlayer, Has<BlendGraphHandle>)>,
    parents: Query<&ChildOf>,
    boxes: Query<(&GlobalTransform, &bevy::camera::primitives::Aabb)>,
    named: Query<(Entity, &GlobalTransform), (With<Name>, Without<Camera3d>)>,
    camera: Single<&mut Transform, With<Camera3d>>,
    mut ray_cast: bevy::picking::mesh_picking::ray_cast::MeshRayCast,
) {
    let reel = &mut *reel;
    let t = clock.t();
    // Animation: every player plays its diorama's clips, posed from the clock.
    for entry in &mut reel.entries {
        if entry.graph.is_none()
            && let Some(gltf) = gltfs.get(&entry.gltf)
            && !gltf.animations.is_empty()
        {
            let chosen: Vec<_> = match entry.clip {
                Some(c) => gltf.animations.get(c).into_iter().cloned().collect(),
                None => gltf.animations.clone(),
            };
            let (graph, nodes) = BlendGraph::from_clips(chosen.iter().cloned());
            entry.graph = Some((graphs.add(graph), nodes.into_iter().zip(chosen).collect()));
        }
    }
    for (entity, mut player, has_graph) in &mut players {
        let mut top = entity;
        while let Ok(p) = parents.get(top) {
            top = p.parent();
        }
        let Some(entry) = reel.entries.iter().find(|e| e.root == top) else { continue };
        let Some((graph, nodes)) = &entry.graph else { continue };
        if !has_graph {
            commands.entity(entity).insert(BlendGraphHandle(graph.clone()));
        }
        for (node, clip) in nodes {
            if let Some(d) = clips.get(clip).map(AnimationClip::duration) {
                player.play(*node).seek_to(t.rem_euclid(d.max(1e-3))).pause();
            }
        }
    }

    let Some(frame) = clock.frame() else { return };
    if clock.start.is_none() {
        return;
    }
    // Bounds, once everything has loaded and has its boxes. The center is the median of the
    // boxes' centers and the radius the 80th percentile of their distance from it, so a sky dome
    // or a ground plane does not set the scale.
    if reel.entries.iter().any(|e| e.bounds.is_none()) {
        let mut all: Vec<Vec<(Vec3, f32)>> = vec![Vec::new(); reel.entries.len()];
        for (transform, aabb) in &boxes {
            let c = transform.transform_point(aabb.center.into());
            let r = (transform.affine().matrix3 * Vec3::from(aabb.half_extents)).length();
            let i = ((c.x / REEL_SPACING).round() as usize).min(all.len() - 1);
            all[i].push((c, r));
        }
        for (entry, list) in reel.entries.iter_mut().zip(all) {
            if list.is_empty() {
                entry.bounds = Some((entry.origin, 5.0));
                continue;
            }
            let median = |f: fn(Vec3) -> f32| {
                let mut v: Vec<f32> = list.iter().map(|b| f(b.0)).collect();
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            let center = Vec3::new(median(|v| v.x), median(|v| v.y), median(|v| v.z));
            let mut d: Vec<f32> = list.iter().map(|b| b.0.distance(center)).collect();
            d.sort_by(f32::total_cmp);
            let radius = d[(d.len() * 4 / 5).min(d.len() - 1)].max(0.5);
            // Props: boxes between 3% and 30% of the radius, inside it, spread apart.
            let mut candidates: Vec<(Vec3, f32)> = list
                .iter()
                .copied()
                .filter(|(c, r)| *r > 0.03 * radius && *r < 0.3 * radius && c.distance(center) < radius)
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            for p in candidates {
                if entry.props.iter().all(|q| q.0.distance(p.0) > 0.25 * radius) {
                    entry.props.push(p);
                }
            }
            entry.bounds = Some((center, radius));
            info!("MBREEL bounds {}: center {center:.2} radius {radius:.2}, {} props", entry.path, entry.props.len());
        }
    }
    // Speeds of named nodes, measured between consecutive frames.
    for (entity, transform) in &named {
        let p = transform.translation();
        let i = ((p.x / REEL_SPACING).round() as usize).min(reel.entries.len() - 1);
        let entry = &mut reel.entries[i];
        let speed = entry.speeds.entry(entity).or_insert((0.0, p, frame));
        if frame == speed.2 + 1 {
            let v = (p - speed.1).length() * 60.0 / time_scale();
            speed.0 = speed.0.max(v);
        }
        speed.1 = p;
        speed.2 = frame;
    }

    let period = reel_period();
    let shot = frame / period;
    let d = (shot / REEL_SHOTS) as usize;
    let kind = shot % REEL_SHOTS;
    let Some(entry) = reel.entries.get(d) else { return };
    let (c, r) = entry.bounds.unwrap();
    // Time into this shot, in seconds of scene time.
    let s = (frame % period) as f32 * time_scale() / 60.0;
    // The fastest movers, at least a tenth of the radius apart, fastest first.
    let movers: Vec<Entity> = {
        let mut all: Vec<(f32, Entity, Vec3)> = entry
            .speeds
            .iter()
            .filter(|(_, v)| v.0 > 0.05 * r)
            .map(|(e, v)| (v.0, *e, v.1))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut kept: Vec<(f32, Entity, Vec3)> = Vec::new();
        for m in all {
            if kept.iter().all(|k| k.2.distance(m.2) > 0.1 * r) {
                kept.push(m);
            }
        }
        kept.into_iter().map(|k| k.1).collect()
    };
    let mover = |rank: usize| movers.get(rank).and_then(|m| named.get(*m).ok()).map(|(_, g)| g.translation());
    let prop = |rank: usize| {
        if entry.props.is_empty() {
            (c, 0.1 * r)
        } else {
            entry.props[rank % entry.props.len()]
        }
    };
    // Shots 0-4 follow movers, 5-9 look at props; with no mover, those look at props too.
    let (target, size, desc_target, moving) = match kind {
        0..=4 => match mover((kind / 3) as usize).or_else(|| mover(0)) {
            Some(m) => (m, 0.05 * r, format!("mover {}", kind / 3), true),
            None => {
                let (p, z) = prop(kind as usize);
                (p, z, format!("prop {kind}"), false)
            }
        },
        _ => {
            let (p, z) = prop((kind - 5) as usize + 5);
            (p, z, format!("prop {}", kind), false)
        }
    };
    // Framing: once per shot, the first of twelve directions around the target from which the
    // camera, a few target sizes away and a little above it, sees it unobstructed and stands over
    // something.
    let settings = bevy::picking::mesh_picking::ray_cast::MeshRayCastSettings::default()
        .with_visibility(bevy::picking::mesh_picking::ray_cast::RayCastVisibility::Any);
    let mut first_hit = |from: Vec3, to: Vec3| -> Option<f32> {
        let dir = Dir3::new(to - from).ok()?;
        ray_cast.cast_ray(Ray3d::new(from, dir), &settings).first().map(|h| h.1.distance)
    };
    if reel.framing.map(|f| f.0) != Some(shot) {
        let distance = (4.0 * size).clamp(0.08 * r, 0.35 * r);
        let mut chosen = None;
        for k in 0..12 {
            let azimuth = (shot * 5 + k * 7) as f32 * TAU / 12.0;
            let elevation = if kind % 2 == 0 { 0.12 } else { 0.35 };
            let dir = Vec3::new(ops::cos(elevation) * ops::cos(azimuth), ops::sin(elevation), ops::cos(elevation) * ops::sin(azimuth));
            let eye = target + dir * distance;
            let seen = first_hit(eye, target).is_none_or(|h| h > 0.7 * distance);
            let grounded = first_hit(eye, eye - Vec3::Y).is_some_and(|h| h < r);
            if seen && grounded {
                chosen = Some((dir, distance));
                break;
            }
        }
        let (dir, distance) = chosen.unwrap_or((Vec3::new(0.8, 0.35, 0.5).normalize(), distance * 1.5));
        reel.framing = Some((shot, dir, distance));
    }
    let (_, dir, distance) = reel.framing.unwrap();
    let side = dir.cross(Vec3::Y).normalize_or(Vec3::X);
    // Shot time centered on the captured frame.
    let u = s - (period / 2) as f32 * time_scale() / 60.0;
    let (eye, look, how) = match kind {
        // Camera still, wide: things move through the frame.
        0 | 3 => (target + dir * distance * 1.6, if moving { target } else { target }, "static, wide"),
        // Camera still, turning to follow.
        1 => (target + dir * distance, target, "track"),
        // Camera moving with the target, beside it.
        2 | 4 => (target + dir * distance * 0.7, target, "dolly alongside"),
        // Pushing in.
        5 => (target + dir * distance * (1.0 - 0.8 * u).max(0.3), target, "push in"),
        // Sliding sideways past it, fast.
        6 => (target + dir * distance + side * (u * 3.0 * distance), target + side * (u * 3.0 * distance), "slide past"),
        // Flying low from this prop toward the next, looking ahead.
        7 => {
            let (next, _) = prop(kind as usize + 1);
            let a = target + dir * distance;
            let b = next + dir * distance;
            let p = a.lerp(b, 0.5 + u * 1.2);
            (p, p + (b - a).normalize_or(Vec3::X) * distance, "fly low")
        }
        // Orbiting it fast.
        8 => {
            let q = Quat::from_rotation_y(2.5 * u);
            (target + q * dir * distance, target, "orbit fast")
        }
        // Whip pan away from it and back.
        _ => {
            let eye = target + dir * distance;
            let q = Quat::from_rotation_y(1.2 * ops::sin(6.0 * u));
            (eye, eye + q * (target - eye), "whip pan")
        }
    };
    let desc = format!("{how}, {desc_target}");
    let mut camera = camera.into_inner();
    *camera = Transform::from_translation(eye).looking_at(look, Vec3::Y);
    if reel.logged != shot {
        reel.logged = shot;
        info!("MBREEL shot {shot} frames {}-{}: {} | {desc}", shot * period, shot * period + period - 1, entry.path);
    }
}

// -------------------------------------------------------------------------------------------------
// Motion graphics
// -------------------------------------------------------------------------------------------------

/// What a shape in the `motion` scene does.
#[derive(Component, Clone, Copy)]
enum Graphic {
    /// Spins about its center at this many radians per second.
    Spin(Vec3, f32),
    /// A bar sliding across the screen, wrapping around: start x, y, mean speed, and how many
    /// times it comes to rest per MOTION_LOOP.
    Slide(f32, f32, f32, f32),
    /// A ball bouncing across the screen, offset in time.
    Bounce(f32),
    /// One quadrant of a disc spinning about its center, which spins up from rest and back down
    /// like the propeller, but faster: center and the quadrant's starting angle.
    Quadrant(Vec3, f32),
    /// A square that grows in, turns and shrinks away, on a loop.
    Sting(Vec3),
    /// Turns about its own center at a constant rate, in radians per second, in a plane tilted
    /// away from the camera about the horizontal by the last value, in radians.
    Turn(Vec3, f32, f32),
    /// Like `Turn`, but from rest, with a constant acceleration in radians per second squared.
    TurnUp(Vec3, f32, f32),
}

/// A disc with a polar checker (16 sectors by 6 rings) and one thin red spoke, spinning at a
/// constant rate over a dark backdrop.
fn spawn_disc(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
) {
    // `MB_TILT`: degrees the disc leans back from facing the camera, so that it is seen as an
    // ellipse, as a wheel is from off to the side.
    let tilt = std::env::var("MB_TILT").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0).to_radians();
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    const N: u32 = 1024;
    let mut data = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        for x in 0..N {
            let u = (x as f32 + 0.5) / N as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / N as f32 * 2.0 - 1.0;
            let r = (u * u + v * v).sqrt();
            let a = v.atan2(u).rem_euclid(TAU);
            // The quadrant disc of the `motion` scene, scaled to this disc: amber and teal
            // quadrants, a white ring near the rim and a ring of twelve coral dots inside it.
            let dot = (0..12).any(|k| {
                let d = TAU * k as f32 / 12.0;
                (u - 0.7 * ops::cos(d)).hypot(v - 0.7 * ops::sin(d)) < 0.0625
            });
            let c: [u8; 4] = if (0.8625..0.9375).contains(&r) {
                [242, 245, 255, 255]
            } else if dot {
                [255, 92, 77, 255]
            } else if (a / (TAU / 4.0)) as u32 % 2 == 0 {
                [255, 184, 38, 255]
            } else {
                [38, 217, 191, 255]
            };
            data.extend_from_slice(&c);
        }
    }
    let image = images.add(Image::new(
        Extent3d { width: N, height: N, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(40.0, 20.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.06, 0.08, 0.16),
            unlit: true,
            ..default()
        })),
        // Behind the disc however far it is tilted.
        Transform::from_xyz(0.0, 0.0, -1.0 - 3.8 * ops::sin(tilt.abs())),
    ));
    let degrees: f32 = std::env::var("MB_SPIN").ok().and_then(|v| v.parse().ok()).unwrap_or(12.0);
    let center = Vec3::new(0.0, 0.0, 0.0);
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(3.8).mesh().resolution(256))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(image),
            unlit: true,
            ..default()
        })),
        Transform::from_translation(center),
        match std::env::var("MB_SPIN_UP").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(gain) => Graphic::TurnUp(center, gain.to_radians() * 60.0, tilt),
            None => Graphic::Turn(center, degrees.to_radians() * 60.0, tilt),
        },
    ));
}

fn spawn_motion_graphics(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let mut flat = |color: Color| {
        materials.add(StandardMaterial { base_color: color, unlit: true, ..default() })
    };
    let coral = flat(Color::srgb(1.0, 0.36, 0.3));
    let amber = flat(Color::srgb(1.0, 0.72, 0.15));
    let teal = flat(Color::srgb(0.15, 0.85, 0.75));
    let ink = flat(Color::srgb(0.95, 0.96, 1.0));
    let violet = flat(Color::srgb(0.55, 0.4, 1.0));
    // A backdrop with stripes, so that blur over it shows.
    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(40.0, 20.0))),
        MeshMaterial3d(flat(Color::srgb(0.06, 0.08, 0.16))),
        Transform::from_xyz(0.0, 0.0, -1.0),
    ));
    let stripe = meshes.add(Rectangle::new(0.08, 20.0));
    let stripe_color = flat(Color::srgb(0.12, 0.15, 0.27));
    for i in -20..=20 {
        commands.spawn((
            Mesh3d(stripe.clone()),
            MeshMaterial3d(stripe_color.clone()),
            Transform::from_xyz(i as f32 * 0.8, 0.0, -0.9),
        ));
    }
    // A three-bladed propeller, in the middle of the frame where a split view divides it.
    let blade = meshes.add(Capsule2d::new(0.22, 1.5));
    let hub = Vec3::new(0.0, 0.6, 0.0);
    for k in 0..3 {
        let angle = k as f32 * TAU / 3.0;
        commands.spawn((
            Mesh3d(blade.clone()),
            MeshMaterial3d(amber.clone()),
            Transform::from_translation(hub),
            Graphic::Spin(hub, angle),
        ));
    }
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(0.3))),
        MeshMaterial3d(ink.clone()),
        Transform::from_translation(hub + Vec3::Z * 0.1),
    ));
    // Bars sliding across, at different speeds, each stopping and starting again.
    let bar = meshes.add(Rectangle::new(3.0, 0.35));
    // Each bar crosses its 24-unit span a whole number of times in MOTION_LOOP.
    for (k, (y, speed, color)) in [(-2.6, 12.0, &teal), (-3.2, -18.0, &coral), (-3.8, 24.0, &violet)]
        .into_iter()
        .enumerate()
    {
        commands.spawn((
            Mesh3d(bar.clone()),
            MeshMaterial3d(color.clone()),
            Transform::from_xyz(0.0, y, 0.05 * k as f32),
            Graphic::Slide(k as f32 * 4.0, y, speed, k as f32 + 2.0),
        ));
    }
    // A bouncing ball.
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(0.45))),
        MeshMaterial3d(coral.clone()),
        Transform::default(),
        Graphic::Bounce(0.0),
    ));
    // A disc in four quadrants of alternating colour, spinning: unlike the propeller's thin
    // blades it is solid out to its rim, so blur that runs along straight lines instead of arcs
    // shows as the colours smearing past each other and out over the rim.
    let quadrant = meshes.add(CircularSector::new(1.6, PI / 4.0).mesh().resolution(64));
    let disc = Vec3::new(4.8, 1.4, 0.0);
    for k in 0..4 {
        commands.spawn((
            Mesh3d(quadrant.clone()),
            MeshMaterial3d(if k % 2 == 0 { amber.clone() } else { teal.clone() }),
            Transform::from_translation(disc),
            Graphic::Quadrant(disc, k as f32 * PI / 2.0),
        ));
    }
    // Rim details turning with it: a ring near the edge, which should stay a crisp ring however
    // fast it spins, and a ring of dots inside it, which should blur together into a band.
    let ring = Annulus::new(1.38, 1.5).mesh().resolution(96).build().translated_by(Vec3::Z * 0.02);
    commands.spawn((
        Mesh3d(meshes.add(ring)),
        MeshMaterial3d(ink.clone()),
        Transform::from_translation(disc),
        Graphic::Quadrant(disc, 0.0),
    ));
    let dot = Circle::new(0.1).mesh().build().translated_by(Vec3::new(1.12, 0.0, 0.02));
    let dot = meshes.add(dot);
    for k in 0..12 {
        commands.spawn((
            Mesh3d(dot.clone()),
            MeshMaterial3d(coral.clone()),
            Transform::from_translation(disc),
            Graphic::Quadrant(disc, k as f32 * TAU / 12.0),
        ));
    }
    // A logo sting.
    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(2.4, 2.4))),
        MeshMaterial3d(violet.clone()),
        Transform::default(),
        Graphic::Sting(Vec3::new(-5.0, 2.3, 0.2)),
    ));
}

/// Everything in the `motion` scene repeats after this many seconds, so a clip this long loops
/// without a seam.
const MOTION_LOOP: f32 = 4.0;

fn animate_motion_graphics(clock: Res<Clock>, mut shapes: Query<(&Graphic, &mut Transform)>) {
    let t = clock.t();
    for (graphic, mut transform) in &mut shapes {
        *transform = match *graphic {
            Graphic::Turn(center, speed, tilt) => Transform::from_translation(center)
                .with_rotation(Quat::from_rotation_x(tilt) * Quat::from_rotation_z(speed * t)),
            Graphic::TurnUp(center, acceleration, tilt) => {
                Transform::from_translation(center).with_rotation(
                    Quat::from_rotation_x(tilt)
                        * Quat::from_rotation_z((0.5 * acceleration * t * t) % TAU),
                )
            }
            Graphic::Spin(hub, angle) => {
                // Blades are capsules along y; push each out from the hub along its own axis.
                // Spins up from rest to PEAK and back down twice per MOTION_LOOP: the speed goes
                // as sin² of the phase, so the blur grows from nothing and shrinks again. That
                // turns it PEAK · MOTION_LOOP / 2 per loop, 12 whole turns, so it ends where it
                // began. At its peak it turns 36° a frame at 60 fps.
                const PEAK: f32 = 12.0 * PI;
                let w = 4.0 * PI / MOTION_LOOP;
                let a = angle + PEAK * (t / 2.0 - ops::sin(w * t) / (2.0 * w));
                let rotation = Quat::from_rotation_z(a);
                Transform::from_translation(hub + rotation * Vec3::Y * 0.95).with_rotation(rotation)
            }
            Graphic::Slide(start, y, speed, stops) => {
                // The speed goes as sin² of the phase, from rest up to twice the mean and back,
                // `stops` times per MOTION_LOOP; the distance per loop is the same as at a
                // constant mean speed, so it still ends where it began.
                let w = TAU * stops / MOTION_LOOP;
                let travel = speed * (t - ops::sin(w * t) / w);
                let x = (start + travel + 12.0).rem_euclid(24.0) - 12.0;
                Transform::from_xyz(x, y, transform.translation.z)
            }
            Graphic::Bounce(offset) => {
                // Bounces off the walls of the frame, 16 by 9 units, as a ball of radius 0.45,
                // and under gravity off its floor: two round trips across and four bounces per
                // MOTION_LOOP, so it ends where it began. Each bounce rises 7 units, slowing to
                // rest at the top and leaving the floor at 28 units a second.
                // `MB_BOUNCE_SHIFT` (of a round trip) makes it hit the walls in flight instead of
                // in the corners, where it comes straight back: -0.1 turns it by about 90 degrees.
                let shift: f32 = std::env::var("MB_BOUNCE_SHIFT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                let u = ((t + offset) * 2.0 / MOTION_LOOP + shift).rem_euclid(1.0);
                let x = (8.0 - 0.45) * (2.0 * (2.0 * u - 1.0).abs() - 1.0);
                let hop = ((t + offset) * 4.0 / MOTION_LOOP).rem_euclid(1.0);
                let y = -4.5 + 0.45 + 7.0 * 4.0 * hop * (1.0 - hop);
                Transform::from_xyz(x, y, 0.3)
            }
            Graphic::Quadrant(center, angle) => {
                // As the propeller, but backwards and three times as fast: 36 whole turns per
                // MOTION_LOOP, so it ends where it began. At its peak it turns 108° a frame at
                // 60 fps.
                const PEAK: f32 = -36.0 * PI;
                let w = 4.0 * PI / MOTION_LOOP;
                let a = angle + PEAK * (t / 2.0 - ops::sin(w * t) / (2.0 * w));
                Transform::from_translation(center).with_rotation(Quat::from_rotation_z(a))
            }
            Graphic::Sting(at) => {
                // Twice per MOTION_LOOP: eases in from nothing over a quarter of the cycle,
                // holds, and eases back out, turning half a turn as it goes. It is gone at the
                // seam, so the turn needn't come back round.
                let u = t.rem_euclid(MOTION_LOOP / 2.0) / (MOTION_LOOP / 2.0);
                let ease = |x: f32| {
                    let x = x.clamp(0.0, 1.0);
                    x * x * (3.0 - 2.0 * x)
                };
                let scale = ease(u * 4.0).min(ease((1.0 - u) * 4.0));
                Transform::from_translation(at)
                    .with_rotation(Quat::from_rotation_z(PI * ease(u)))
                    .with_scale(Vec3::splat(scale.max(0.01)))
            }
        };
    }
}
