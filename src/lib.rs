//! Per-object, per-pixel reconstruction motion blur, as a standalone plugin.
//!
//! Add [`ReconstructionMotionBlurPlugin`] to the app, and the [`ReconstructionMotionBlur`]
//! component to a camera to enable motion blur. This coexists with Bevy's built-in
//! [`MotionBlur`](bevy::post_process::motion_blur::MotionBlur).

use crate::pipeline::{
    HISTORY_FORMAT, MotionBlurPipeline, MotionBlurPipelineIds, MotionBlurPreparePipelines,
    PREPARED_FORMAT, TILE_DEPTH_FORMAT, TILE_VELOCITY_FORMAT, TURN_FORMAT,
};
use bevy::{
    app::{App, Plugin},
    asset::embedded_asset,
    camera::{Camera, Camera3d, TonemappingPass},
    core_pipeline::{
        prepass::{
            MotionVectorPrepass, PreviousViewUniformOffset, PreviousViewUniforms,
            ViewPrepassTextures,
        },
        schedule::{Core3d, Core3dSystems},
    },
    ecs::{
        component::Component,
        entity::Entity,
        query::{QueryItem, With},
        reflect::ReflectComponent,
        schedule::IntoScheduleConfigs,
        system::{Commands, Query, Res, ResMut},
    },
    pbr::Bluenoise,
    post_process::bloom::bloom,
    reflect::{Reflect, std_traits::ReflectDefault},
    render::{
        GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
        diagnostic::RecordDiagnostics,
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        render_asset::RenderAssets,
        render_resource::{
            BindGroupEntries, BindGroupEntry, ComputePassDescriptor, ComputePipeline, Extent3d,
            LoadOp, Operations, PipelineCache, RenderPassColorAttachment,
            RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline, ShaderType,
            SpecializedComputePipelines, SpecializedRenderPipelines, StoreOp, TextureDescriptor,
            TextureDimension, TextureUsages, TextureView, TextureViewDescriptor,
            TextureViewDimension,
        },
        renderer::{RenderContext, RenderDevice, ViewQuery},
        sync_component::SyncComponent,
        texture::{CachedTexture, GpuImage, TextureCache},
        view::{
            Msaa, ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms,
            prepare_view_targets,
        },
    },
};

#[cfg(not(target_arch = "wasm32"))]
mod gpu_timing;
#[cfg(target_arch = "wasm32")]
#[path = "gpu_timing_stub.rs"]
mod gpu_timing;
pub mod pipeline; // TEMP-MB-TIMING

/// The size, in pixels, of the square screen tiles that velocities are reduced to.
///
/// Must match `TILE_SIZE` in `motion_blur.wesl`.
const TILE_SIZE: u32 = 16;

/// A component that enables and configures motion blur when added to a camera.
///
/// Motion blur is an effect that simulates how moving objects blur as they change position during
/// the exposure of film, a sensor, or an eyeball.
///
/// Because rendering simulates discrete steps in time, we use per-pixel motion vectors to estimate
/// the path of objects between frames, then reconstruct the blur with a gather filter:
///
/// - Each pixel's velocity and depth are packed into one texture. With MSAA, both come from the
///   sample closest to the camera, so the anti-aliased edges of an object move with that object.
/// - Velocities are reduced to the largest velocity of each 16x16 pixel tile.
/// - Tile velocities are dilated by scattering each tile along its direction of motion, similar to
///   Unreal Engine 5. This tells every pixel the largest motion that could reach it, so moving
///   objects blur *outside* of their silhouette, over whatever is behind them.
/// - Every pixel is blurred with the filter from *A Fast and Stable Feature-Aware Motion Blur
///   Filter* (Guertin et al., HPG 2014), which builds on *A Reconstruction Filter for Plausible
///   Motion Blur* (I3D 2012). Samples are taken along both the dominant velocity of the
///   neighborhood and the pixel's own velocity, and weighted by depth order and by whether each
///   sample's motion actually sweeps over the pixel. This blurs fast objects over the background,
///   reveals the background behind them, and keeps stationary objects sharp. Regions where
///   everything moves together take a cheaper path.
/// - Blur from the camera turning and from the camera moving can each be scaled separately from
///   object motion, with [`ReconstructionMotionBlur::camera_rotation_blur`] and
///   [`ReconstructionMotionBlur::camera_translation_blur`].
/// - By default the blur runs on a quarter of the pixels, which is cheaper and in motion looks
///   nearly the same. [`ReconstructionMotionBlur::resolution`] sets this.
///
/// This kind of implementation has some limitations:
/// - Only what is visible in the current frame can be revealed behind a moving object. Background
///   that is hidden by the object is approximated with nearby background.
/// - Motion is assumed to be linear during the exposure.
/// - Transparent objects do not write to depth or motion vectors, so they cannot be blurred.
/// - The blur radius is limited to 5% of the screen width.
/// - The result is noisy at low sample counts. The noise is designed to be resolved by temporal
///   anti-aliasing.
///
/// # Usage
///
/// Add the [`ReconstructionMotionBlur`] component to a camera to enable and configure motion blur
/// for that camera. [`ReconstructionMotionBlurPlugin`] must be added to the app.
///
/// ```
/// # use bevy_mb_reconstruction::ReconstructionMotionBlur;
/// # use bevy::prelude::*;
/// # fn test(mut commands: Commands) {
/// commands.spawn((
///     Camera3d::default(),
///     ReconstructionMotionBlur::default(),
/// ));
/// # }
/// ```
#[derive(Reflect, Component, Clone)]
#[reflect(Component, Default, Clone)]
#[require(MotionVectorPrepass, TonemappingPass)]
pub struct ReconstructionMotionBlur {
    /// The strength of motion blur from `0.0` to `1.0`.
    ///
    /// The shutter angle describes the fraction of a frame that a camera's shutter is open and
    /// exposing the film/sensor. For 24fps cinematic film, a shutter angle of 0.5 (180 degrees) is
    /// common. This means that the shutter was open for half of the frame, or 1/48th of a second.
    /// The lower the shutter angle, the less exposure time and thus less blur.
    ///
    /// A value greater than one is non-physical and results in an object's blur stretching further
    /// than it traveled in that frame. This might be a desirable effect for artistic reasons, but
    /// consider allowing users to opt out of this.
    ///
    /// This value is intentionally tied to framerate to avoid the aforementioned non-physical
    /// over-blurring. If you want to emulate a cinematic look, your options are:
    ///   - Framelimit your app to 24fps, and set the shutter angle to 0.5 (180 deg). Note that
    ///     depending on artistic intent or the action of a scene, it is common to set the shutter
    ///     angle between 0.125 (45 deg) and 0.5 (180 deg). This is the most faithful way to
    ///     reproduce the look of film.
    ///   - Set the shutter angle greater than one. For example, to emulate the blur strength of
    ///     film while rendering at 60fps, you would set the shutter angle to `60/24 * 0.5 = 1.25`.
    ///     Note that this will result in artifacts where the motion of objects will stretch further
    ///     than they moved between frames; users may find this distracting.
    pub shutter_angle: f32,
    /// The quality of motion blur, corresponding to the maximum number of per-pixel samples taken
    /// in each direction during blur.
    ///
    /// Up to `samples * 2` samples are taken per pixel, along with the pixel itself, and twice that
    /// for static pixels next to something moving, where noise shows most. Shorter blurs use fewer
    /// samples. Higher values reduce noise.
    /// Setting this to `0` disables motion blur.
    pub samples: u32,
    /// How much of the blur caused by the camera turning to keep, from `0.0` to `1.0`.
    ///
    /// At `1.0` (the default), all motion is blurred the same way, like a real camera. Lower values
    /// reduce the blur when the camera turns, which is the motion players most often find
    /// distracting or uncomfortable, while moving through the world and moving objects still blur.
    /// With this and [`camera_translation_blur`](Self::camera_translation_blur) at `0.0`, the
    /// static world stays sharp while the camera moves, and objects blur only by their own motion.
    /// An object never blurs more than it moves on screen, so one that the camera follows stays
    /// sharp.
    ///
    /// Values other than `1.0` here or in `camera_translation_blur` cost a little extra work per
    /// pixel to separate the camera's motion from objects' motion.
    pub camera_rotation_blur: f32,
    /// How much of the blur caused by the camera moving to keep, from `0.0` to `1.0`.
    ///
    /// See [`camera_rotation_blur`](Self::camera_rotation_blur).
    pub camera_translation_blur: f32,
    /// The resolution of the blur. Lower ones are cheaper, which matters most when the whole screen
    /// moves.
    pub resolution: MotionBlurResolution,
    /// The longest blur, on each side of a pixel, as a fraction of the screen's width.
    ///
    /// Motion that would blur further than this is shortened to this length, keeping its
    /// direction. The default of `0.05` is similar to other engines. Larger values let very fast
    /// objects leave longer streaks, but those streaks get noisier, because the same number of
    /// samples are spread over more pixels.
    pub max_blur: f32,
    /// Blur turning motion along the curve it follows, rather than along a straight line.
    ///
    /// A motion vector is the chord from where a point was a frame ago to where it is now, so
    /// blurring along it is right for things moving in straight lines, but not for things turning
    /// fast: the streak of a spinning propeller leans outward ahead of it, and the rim of a
    /// spinning wheel smears outward across whatever is behind it.
    ///
    /// With this on, each pixel's motion and depth are kept for the next two frames. From where a
    /// point is now and where it was in each of the last two frames, its blur follows the circle
    /// through those three positions in 3D, seen from the camera: a circle when the object turns
    /// face-on to the camera, an ellipse when it is seen at an angle, as most wheels are. Where
    /// the history is missing or doesn't fit a circle, for example in the first frames after a
    /// point comes into view, the blur follows an arc through its positions on screen, or a
    /// straight line. The blur is centered on the rendered instant, and the rim of a spinning
    /// wheel stays round.
    ///
    /// On by default: anything with wheels turns by tens of degrees a frame, and without it a
    /// spinning wheel's blur streaks across it rather than around it. The history is kept at a
    /// quarter of the pixels, in two textures, 15 MB at 2560x1440, written and read once per
    /// frame. At that size on an M5 MacBook Air, it added 0.3 to 0.7 ms, about a third of the
    /// blur's cost. Off, it costs nothing: none of it is compiled in. Without compute shaders
    /// (WebGL2), this has no effect.
    pub velocity_history: bool,
}

/// The resolution that [`ReconstructionMotionBlur`] is computed at, relative to the camera's render target.
///
/// Pixels that do not move keep their full resolution detail at all of these.
#[derive(Reflect, Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[reflect(Default, Debug, Clone, PartialEq, Hash)]
pub enum MotionBlurResolution {
    /// The sharpest blur, for example for stills.
    Full,
    /// Blur one of every 2x2 pixels, and fill in the others from them.
    ///
    /// The blur itself, and the edges of moving objects, are a little softer and noisier than at
    /// full resolution. The difference is hard to see in motion.
    #[default]
    Half,
    /// Blur one of every 4x4 pixels, and fill in the others from them.
    ///
    /// The cheapest, especially with fewer [`ReconstructionMotionBlur::samples`]. The edges of moving objects are
    /// visibly rougher, small bright ones look blocky, and blurs of just a few pixels are left out.
    ///
    /// Turning off [`ReconstructionMotionBlur::velocity_history`] makes it cheaper still, but only do so if
    /// nothing spins fast: the blur of a spinning object then smears out past its edges.
    Quarter,
}

impl MotionBlurResolution {
    /// How many pixels apart the blurred ones are.
    pub(crate) fn scale(self) -> u32 {
        match self {
            Self::Full => 1,
            Self::Half => 2,
            Self::Quarter => 4,
        }
    }
}

impl Default for ReconstructionMotionBlur {
    fn default() -> Self {
        Self {
            shutter_angle: 0.5,
            samples: 8,
            camera_rotation_blur: 1.0,
            camera_translation_blur: 1.0,
            resolution: MotionBlurResolution::Half,
            max_blur: 0.05,
            velocity_history: true,
        }
    }
}

impl SyncComponent<RenderApp> for ReconstructionMotionBlur {
    type Target = (MotionBlurUniform, MotionBlurPipelineIds, MotionBlurTextures);
}

impl ExtractComponent<RenderApp> for ReconstructionMotionBlur {
    type QueryData = (&'static Self, &'static Camera);
    type QueryFilter = With<Camera>;
    type Out = MotionBlurUniform;

    fn extract_component((item, camera): QueryItem<Self::QueryData>) -> Option<Self::Out> {
        // Free the textures of cameras that have no blur.
        if !camera.is_active || item.samples == 0 || item.shutter_angle <= 0.0 {
            return None;
        }
        Some(MotionBlurUniform {
            shutter_angle: item.shutter_angle,
            samples: item.samples,
            camera_rotation_blur: item.camera_rotation_blur.clamp(0.0, 1.0),
            camera_translation_blur: item.camera_translation_blur.clamp(0.0, 1.0),
            resolution_scale: item.resolution.scale(),
            max_blur: item.max_blur.max(0.0),
            velocity_history: item.velocity_history as u32,
            ..Default::default()
        })
    }
}

#[doc(hidden)]
#[derive(Component, ShaderType, Clone, Default)]
pub struct MotionBlurUniform {
    shutter_angle: f32,
    samples: u32,
    pub(crate) camera_rotation_blur: f32,
    pub(crate) camera_translation_blur: f32,
    resolution_scale: u32,
    max_blur: f32,
    // WebGL2 requires uniform structs to be a multiple of 16 bytes.
    pub(crate) velocity_history: u32,
    _padding_1: f32,
}

impl MotionBlurUniform {
    pub(crate) fn resolution(&self) -> MotionBlurResolution {
        match self.resolution_scale {
            4 => MotionBlurResolution::Quarter,
            2 => MotionBlurResolution::Half,
            _ => MotionBlurResolution::Full,
        }
    }

    /// Whether the camera's motion is scaled, which needs it separated from objects' motion.
    pub(crate) fn scales_camera(&self) -> bool {
        self.camera_rotation_blur != 1.0 || self.camera_translation_blur != 1.0
    }
}

/// Intermediate textures used by motion blur.
#[derive(Component)]
pub struct MotionBlurTextures {
    /// Full resolution: each pixel's blur velocity and linear depth.
    prepared: CachedTexture,
    /// Each pixel's motion over the frame and its depth, written this frame (`.0`) and read back
    /// from the last (`.1`), for [`ReconstructionMotionBlur::velocity_history`]. Only with the
    /// compute prepare pass, and a single texel when the setting is off, since the compute pass's
    /// bind group always has them.
    history: Option<(CachedTexture, CachedTexture)>,
    /// Each 2x2 block's turn, from the history (`.0`), and placeholders for the bindings a pass
    /// does not use (`.1`): two, as WebGPU does not allow one texture in two writable bindings,
    /// even unused. Only with the compute prepare pass.
    turns: Option<(CachedTexture, [CachedTexture; 2])>,
    /// The largest velocity of each tile.
    tile_max: CachedTexture,
    /// The largest velocity that reaches each tile, after scattering tiles along their velocity.
    neighbor_max: CachedTexture,
    /// The largest velocity that reaches each tile across [`Self::neighbor_max`].
    cross_neighbor_max: CachedTexture,
    /// Depth buffer used to keep the largest velocity while scattering.
    scatter_depth: CachedTexture,
    /// The number of tiles.
    tile_count: Extent3d,
    /// The output of the gather pass, before the upsample or smoothing pass writes the final
    /// image. At the resolution of the blur.
    gather_output: Option<CachedTexture>,
    /// Copies of the scene and [`Self::prepared`] with only the pixels that are blurred. Only at
    /// [`MotionBlurResolution::Quarter`].
    small: Option<[CachedTexture; 2]>,
    /// Below full resolution, the blur after smoothing: `SmoothedBlur` in the shader.
    smoothed: Option<[CachedTexture; 2]>,
}

/// Adds support for per-object motion blur to the app. See [`ReconstructionMotionBlur`] for
/// details.
#[derive(Default)]
pub struct ReconstructionMotionBlurPlugin {
    /// TEMP-MB: load the shader from this asset path instead of the copy embedded in the binary,
    /// so that shader changes need no recompile (reload the page, or restart the app).
    pub shader_path: Option<String>,
}

/// TEMP-MB: see [`ReconstructionMotionBlurPlugin::shader_path`].
#[derive(bevy::prelude::Resource)]
pub(crate) struct ShaderPathOverride(pub(crate) Option<String>);

impl Plugin for ReconstructionMotionBlurPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "motion_blur.wesl");

        app.add_plugins((
            ExtractComponentPlugin::<ReconstructionMotionBlur>::default(),
            UniformComponentPlugin::<MotionBlurUniform>::default(),
        ));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.insert_resource(ShaderPathOverride(self.shader_path.clone()));

        render_app
            .init_gpu_resource::<SpecializedRenderPipelines<MotionBlurPipeline>>()
            .init_gpu_resource::<SpecializedComputePipelines<MotionBlurPipeline>>()
            .add_systems(RenderStartup, pipeline::init_motion_blur_pipeline)
            .add_systems(
                Render,
                (
                    pipeline::prepare_motion_blur_pipelines.in_set(RenderSystems::Prepare),
                    prepare_motion_blur_textures
                        .in_set(RenderSystems::PrepareViews)
                        .after(prepare_view_targets),
                    prepare_view_depth_texture_usages_for_motion_blur
                        .in_set(RenderSystems::PrepareViews)
                        .after(prepare_view_targets)
                        .ambiguous_with_all(),
                ),
            );

        gpu_timing::install(
            render_app,
            if std::env::var("MB_NO_SMOOTH").is_ok()
                && std::env::var("MB_HALFRES").is_err()
                && std::env::var("MB_QUARTER").is_err()
            {
                &["prepare", "scatter", "gather"]
            } else if std::env::var("MB_HALFRES").is_ok() || std::env::var("MB_QUARTER").is_ok() {
                &["prepare", "scatter", "gather", "smooth", "upsample"]
            } else {
                &["prepare", "scatter", "gather", "upsample"]
            },
        ); // TEMP-MB-TIMING
        render_app.add_systems(
            Core3d,
            motion_blur.before(bloom).in_set(Core3dSystems::PostProcess),
        );
    }
}

fn prepare_motion_blur_textures(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    mut texture_cache: ResMut<TextureCache>,
    pipeline: Res<MotionBlurPipeline>,
    views: Query<(Entity, &ViewTarget, &MotionBlurUniform)>,
    mut flip: bevy::ecs::system::Local<bool>,
) {
    // The two history textures swap roles every frame.
    *flip = !*flip;
    for (entity, view_target, settings) in &views {
        let size = view_target.main_texture().size();
        let tile_count = Extent3d {
            width: size.width.div_ceil(TILE_SIZE),
            height: size.height.div_ceil(TILE_SIZE),
            depth_or_array_layers: 1,
        };

        let resolution = settings.resolution();
        let low_resolution = resolution != MotionBlurResolution::Full;
        let blur_size = Extent3d {
            width: size.width.div_ceil(resolution.scale()),
            height: size.height.div_ceil(resolution.scale()),
            depth_or_array_layers: 1,
        };

        let mut texture = |label, format, size, usage| {
            texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: usage | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };

        commands.entity(entity).insert(MotionBlurTextures {
            // Written by the prepare pass.
            prepared: texture(
                "motion_blur_prepared",
                PREPARED_FORMAT,
                size,
                pipeline.prepare_output_usage(),
            ),
            history: pipeline.compute_prepare.then(|| {
                let size = if settings.velocity_history != 0 {
                    Extent3d {
                        width: size.width.div_ceil(2),
                        height: size.height.div_ceil(2),
                        depth_or_array_layers: 1,
                    }
                } else {
                    Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    }
                };
                let mut history =
                    |label| texture(label, HISTORY_FORMAT, size, TextureUsages::STORAGE_BINDING);
                let (a, b) = (
                    history("motion_blur_history_a"),
                    history("motion_blur_history_b"),
                );
                if *flip { (a, b) } else { (b, a) }
            }),
            turns: pipeline.compute_prepare.then(|| {
                let one = Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                };
                let size = if settings.velocity_history != 0 {
                    Extent3d {
                        width: size.width.div_ceil(2),
                        height: size.height.div_ceil(2),
                        depth_or_array_layers: 1,
                    }
                } else {
                    one
                };
                let mut turns =
                    |label, size| texture(label, TURN_FORMAT, size, TextureUsages::STORAGE_BINDING);
                (
                    turns("motion_blur_turns", size),
                    [
                        turns("motion_blur_turns_placeholder_a", one),
                        turns("motion_blur_turns_placeholder_b", one),
                    ],
                )
            }),
            tile_max: texture(
                "motion_blur_tile_max",
                TILE_VELOCITY_FORMAT,
                tile_count,
                pipeline.prepare_output_usage(),
            ),
            // Render targets of the scatter pass.
            neighbor_max: texture(
                "motion_blur_neighbor_max",
                TILE_VELOCITY_FORMAT,
                tile_count,
                TextureUsages::RENDER_ATTACHMENT,
            ),
            cross_neighbor_max: texture(
                "motion_blur_cross_neighbor_max",
                TILE_VELOCITY_FORMAT,
                tile_count,
                TextureUsages::RENDER_ATTACHMENT,
            ),
            scatter_depth: texture(
                "motion_blur_scatter_depth",
                TILE_DEPTH_FORMAT,
                tile_count,
                TextureUsages::RENDER_ATTACHMENT,
            ),
            tile_count,
            small: (resolution == MotionBlurResolution::Quarter).then(|| {
                [
                    (
                        "motion_blur_small_color",
                        pipeline::LOW_RESOLUTION_BLUR_FORMAT,
                    ),
                    ("motion_blur_small_prepared", PREPARED_FORMAT),
                ]
                .map(|(label, format)| {
                    texture(label, format, blur_size, TextureUsages::RENDER_ATTACHMENT)
                })
            }),
            smoothed: low_resolution.then(|| {
                ["motion_blur_smoothed", "motion_blur_smoothed_layer"].map(|label| {
                    texture(
                        label,
                        pipeline::LOW_RESOLUTION_BLUR_FORMAT,
                        blur_size,
                        TextureUsages::RENDER_ATTACHMENT,
                    )
                })
            }),
            gather_output: (low_resolution || std::env::var("MB_NO_SMOOTH").is_err()).then(|| {
                // TEMP-MB: env check for A/B only.
                texture(
                    "motion_blur_gather_output",
                    if low_resolution {
                        pipeline::LOW_RESOLUTION_BLUR_FORMAT
                    } else {
                        view_target.main_texture_format()
                    },
                    blur_size,
                    TextureUsages::RENDER_ATTACHMENT,
                )
            }),
        });
    }
}

/// The ready pipelines of the prepare pass, see [`MotionBlurPreparePipelines`].
enum PreparePipelines<'a> {
    Compute {
        history_fit: Option<&'a ComputePipeline>,
        prepare: &'a ComputePipeline,
    },
    Fragment {
        prepare: &'a RenderPipeline,
        tile_max: &'a RenderPipeline,
    },
}

fn color_attachment(view: &TextureView) -> RenderPassColorAttachment<'_> {
    RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: Operations {
            load: LoadOp::Clear(Default::default()),
            store: StoreOp::Store,
        },
    }
}

pub fn motion_blur(
    view: ViewQuery<(
        &ViewTarget,
        &MotionBlurPipelineIds,
        &MotionBlurTextures,
        &ViewPrepassTextures,
        &ViewDepthStencilTexture,
        &MotionBlurUniform,
        &DynamicUniformIndex<MotionBlurUniform>,
        &ViewUniformOffset,
        Option<&PreviousViewUniformOffset>,
        &Msaa,
    )>,
    motion_blur_pipeline: Res<MotionBlurPipeline>,
    pipeline_cache: Res<PipelineCache>,
    settings_uniforms: Res<ComponentUniforms<MotionBlurUniform>>,
    view_uniforms: Res<ViewUniforms>,
    previous_view_uniforms: Res<PreviousViewUniforms>,
    blue_noise: Res<Bluenoise>,
    images: Res<RenderAssets<GpuImage>>,
    mb_timing: Option<Res<gpu_timing::MbTiming>>, // TEMP-MB-TIMING
    mut fallback_noise: bevy::ecs::system::Local<Option<TextureView>>,
    mut ctx: RenderContext,
) {
    let (
        view_target,
        pipeline_ids,
        textures,
        prepass_textures,
        depth,
        motion_blur_uniform,
        settings_index,
        view_uniform_offset,
        previous_view_uniform_offset,
        msaa,
    ) = view.into_inner();
    if motion_blur_uniform.samples == 0 || motion_blur_uniform.shutter_angle <= 0.0 {
        return; // We can skip running motion blur in these cases.
    }
    let Some(depth_view) = depth.attachment.depth_stencil_views().depth_only_view() else {
        return;
    };
    let (Some(scatter_pipeline), Some(cross_scatter_pipeline), Some(gather_pipeline)) = (
        pipeline_cache.get_render_pipeline(pipeline_ids.scatter),
        pipeline_cache.get_render_pipeline(pipeline_ids.cross_scatter),
        pipeline_cache.get_render_pipeline(pipeline_ids.gather),
    ) else {
        return;
    };
    let prepare_pipelines = match pipeline_ids.prepare {
        MotionBlurPreparePipelines::Compute {
            history_fit,
            prepare,
        } => {
            let Some(prepare) = pipeline_cache.get_compute_pipeline(prepare) else {
                return;
            };
            let history_fit = match history_fit {
                Some(id) => match pipeline_cache.get_compute_pipeline(id) {
                    Some(pipeline) => Some(pipeline),
                    None => return,
                },
                None => None,
            };
            PreparePipelines::Compute {
                history_fit,
                prepare,
            }
        }
        MotionBlurPreparePipelines::Fragment { prepare, tile_max } => {
            let (Some(prepare), Some(tile_max)) = (
                pipeline_cache.get_render_pipeline(prepare),
                pipeline_cache.get_render_pipeline(tile_max),
            ) else {
                return;
            };
            PreparePipelines::Fragment { prepare, tile_max }
        }
    };
    let low_smooth_pipeline = match pipeline_ids.low_smooth {
        Some(id) => match pipeline_cache.get_render_pipeline(id) {
            Some(pipeline) => Some(pipeline),
            None => return,
        },
        None => None,
    };
    let shrink_pipeline = match pipeline_ids.shrink {
        Some(id) => match pipeline_cache.get_render_pipeline(id) {
            Some(pipeline) => Some(pipeline),
            None => return,
        },
        None => None,
    };
    let upsample_pipeline = match pipeline_ids.upsample {
        Some(id) => match pipeline_cache.get_render_pipeline(id) {
            Some(pipeline) => Some(pipeline),
            None => return,
        },
        None => None,
    };
    let Some(settings_binding) = settings_uniforms.uniforms().binding() else {
        return;
    };
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        return;
    };
    let Some(motion_vectors) = &prepass_textures.motion_vectors else {
        return;
    };
    let motion_vectors = &motion_vectors.texture.default_view;
    let multisampled = msaa.samples() > 1;

    let camera_blur = motion_blur_uniform.scales_camera();

    let render_device = ctx.render_device().clone();
    let prepare_layout = pipeline_cache
        .get_bind_group_layout(motion_blur_pipeline.prepare_layout(multisampled, camera_blur));
    let mut prepare_offsets = vec![settings_index.index(), view_uniform_offset.offset];
    let mut prepare_entries = BindGroupEntries::with_indices((
        (0, motion_vectors),
        (1, settings_binding.clone()),
        (4, depth_view),
        (6, view_binding.clone()),
    ))
    .to_vec();
    if camera_blur {
        let (Some(previous_view_binding), Some(previous_view_uniform_offset)) = (
            previous_view_uniforms.uniforms.binding(),
            previous_view_uniform_offset,
        ) else {
            return;
        };
        prepare_offsets.push(previous_view_uniform_offset.offset);
        prepare_entries.push(BindGroupEntry {
            binding: 8,
            resource: previous_view_binding,
        });
    }
    if motion_blur_pipeline.compute_prepare {
        prepare_entries.extend(
            BindGroupEntries::with_indices((
                (10, &textures.prepared.default_view),
                (11, &textures.tile_max.default_view),
            ))
            .iter()
            .cloned(),
        );
    }
    // The history fit reads the last frame's history and writes this frame's, and the turns. The
    // prepare pass reads what it wrote, with placeholders bound for the outputs.
    let mut history_fit_entries = prepare_entries.clone();
    if let (Some((history, last_history)), Some((turns, [unused_a, unused_b]))) =
        (&textures.history, &textures.turns)
    {
        for (entries, read_history, write_history, write_turns, read_turns) in [
            (
                &mut history_fit_entries,
                last_history,
                history,
                turns,
                unused_a,
            ),
            (&mut prepare_entries, history, unused_a, unused_b, turns),
        ] {
            entries.extend(
                BindGroupEntries::with_indices((
                    (15, &read_history.default_view),
                    (16, &write_history.default_view),
                    (17, &write_turns.default_view),
                    (18, &read_turns.default_view),
                ))
                .iter()
                .cloned(),
            );
        }
    }
    let prepare_bind_group = render_device.create_bind_group(
        Some("motion_blur_prepare_bind_group"),
        &prepare_layout,
        &prepare_entries,
    );
    let history_fit_bind_group = render_device.create_bind_group(
        Some("motion_blur_history_fit_bind_group"),
        &prepare_layout,
        &history_fit_entries,
    );
    let scatter_bind_group = render_device.create_bind_group(
        Some("motion_blur_scatter_bind_group"),
        &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.scatter_layout),
        &BindGroupEntries::with_indices(((2, &textures.tile_max.default_view),)),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "motion_blur");
    let mb_stamps = mb_timing
        .as_ref()
        .and_then(|t| t.begin_frame(&mut ctx, view_target.main_texture_view())); // TEMP-MB-TIMING

    // Pass 1: pack each pixel's velocity and depth, and reduce them to the largest velocity of
    // each tile.
    match prepare_pipelines {
        PreparePipelines::Compute {
            history_fit,
            prepare: prepare_pipeline,
        } => {
            let mut compute_pass =
                ctx.command_encoder()
                    .begin_compute_pass(&ComputePassDescriptor {
                        label: Some("motion_blur_prepare"),
                        timestamp_writes: gpu_timing::ctw(&mb_stamps, 0), // TEMP-MB-TIMING (was None)
                    });
            let pass_span = diagnostics.pass_span(&mut compute_pass, "motion_blur_prepare");
            if let Some(history_fit) = history_fit {
                compute_pass.set_pipeline(history_fit);
                compute_pass.set_bind_group(0, &history_fit_bind_group, &prepare_offsets);
                compute_pass.dispatch_workgroups(
                    textures.tile_count.width.div_ceil(2),
                    textures.tile_count.height.div_ceil(2),
                    1,
                );
            }
            compute_pass.set_pipeline(prepare_pipeline);
            compute_pass.set_bind_group(0, &prepare_bind_group, &prepare_offsets);
            compute_pass.dispatch_workgroups(
                textures.tile_count.width,
                textures.tile_count.height,
                1,
            );
            pass_span.end(&mut compute_pass);
        }
        PreparePipelines::Fragment { prepare, tile_max } => {
            let tile_max_bind_group = render_device.create_bind_group(
                Some("motion_blur_tile_max_bind_group"),
                &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.tile_max_layout),
                &BindGroupEntries::with_indices(((7, &textures.prepared.default_view),)),
            );
            for (label, pipeline, target, bind_group, offsets) in [
                (
                    "motion_blur_prepare",
                    prepare,
                    &textures.prepared.default_view,
                    &prepare_bind_group,
                    &prepare_offsets[..],
                ),
                (
                    "motion_blur_tile_max",
                    tile_max,
                    &textures.tile_max.default_view,
                    &tile_max_bind_group,
                    &[],
                ),
            ] {
                let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(color_attachment(target))],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let pass_span = diagnostics.pass_span(&mut render_pass, label);
                render_pass.set_render_pipeline(pipeline);
                render_pass.set_bind_group(0, bind_group, offsets);
                render_pass.draw(0..3, 0..1);
                pass_span.end(&mut render_pass);
            }
        }
    }

    // Pass 2: scatter each tile along its velocity, keeping the largest velocity that reaches each
    // tile.
    {
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_scatter"),
            color_attachments: &[Some(color_attachment(&textures.neighbor_max.default_view))],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &textures.scatter_depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: gpu_timing::tw(&mb_stamps, 1), // TEMP-MB-TIMING (was None)
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let tile_count = textures.tile_count.width * textures.tile_count.height;
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_scatter");
        render_pass.set_render_pipeline(scatter_pipeline);
        render_pass.set_bind_group(0, &scatter_bind_group, &[]);
        render_pass.draw(0..tile_count * 6, 0..1);
        pass_span.end(&mut render_pass);
    }
    // Then again, keeping the largest velocity that moves across the one kept above.
    {
        let cross_scatter_bind_group = render_device.create_bind_group(
            Some("motion_blur_cross_scatter_bind_group"),
            &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.cross_scatter_layout),
            &BindGroupEntries::with_indices((
                (2, &textures.tile_max.default_view),
                (5, &textures.neighbor_max.default_view),
            )),
        );
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_cross_scatter"),
            color_attachments: &[Some(color_attachment(
                &textures.cross_neighbor_max.default_view,
            ))],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &textures.scatter_depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let tile_count = textures.tile_count.width * textures.tile_count.height;
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_cross_scatter");
        render_pass.set_render_pipeline(cross_scatter_pipeline);
        render_pass.set_bind_group(0, &cross_scatter_bind_group, &[]);
        render_pass.draw(0..tile_count * 6, 0..1);
        pass_span.end(&mut render_pass);
    }

    // Pass 3: blur.
    // Spatiotemporal blue noise picks the tiles. Without the `bluenoise_texture` feature this
    // is a 1x1 placeholder, and the shader falls back to interleaved gradient noise.
    let Some(blue_noise) = images.get(&blue_noise.texture) else {
        return;
    };
    let blue_noise_view = if blue_noise.texture.depth_or_array_layers() > 1 {
        blue_noise.texture.create_view(&TextureViewDescriptor {
            label: Some("motion_blur_blue_noise_view"),
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        })
    } else {
        // The 1x1 placeholder cannot be viewed as an array on WebGL2, which infers the view
        // dimension from the layer count. Bind a 1x1 texture with two layers instead: the shader
        // sees a 1x1 texture either way and uses interleaved gradient noise.
        fallback_noise
            .get_or_insert_with(|| {
                render_device
                    .create_texture(&TextureDescriptor {
                        label: Some("motion_blur_fallback_noise"),
                        size: Extent3d {
                            width: 1,
                            height: 1,
                            depth_or_array_layers: 2,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: bevy::render::render_resource::TextureFormat::Rgba8Unorm,
                        usage: TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&TextureViewDescriptor {
                        label: Some("motion_blur_fallback_noise_view"),
                        dimension: Some(TextureViewDimension::D2Array),
                        ..Default::default()
                    })
            })
            .clone()
    };
    let post_process = view_target.post_process_write();
    // At quarter resolution, copy the pixels that are blurred to small textures first: see `shrink`
    // in the shader.
    let mut source_color = post_process.source;
    let mut source_prepared = &textures.prepared.default_view;
    if let (Some([color, prepared]), Some(shrink_pipeline)) = (&textures.small, shrink_pipeline) {
        let bind_group = render_device.create_bind_group(
            Some("motion_blur_shrink_bind_group"),
            &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.shrink_layout),
            &BindGroupEntries::with_indices((
                (3, source_color),
                (6, view_binding.clone()),
                (7, source_prepared),
            )),
        );
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_shrink"),
            color_attachments: &[
                Some(color_attachment(&color.default_view)),
                Some(color_attachment(&prepared.default_view)),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_shrink");
        render_pass.set_render_pipeline(shrink_pipeline);
        render_pass.set_bind_group(0, &bind_group, &[view_uniform_offset.offset]);
        render_pass.draw(0..3, 0..1);
        pass_span.end(&mut render_pass);
        source_color = &color.default_view;
        source_prepared = &prepared.default_view;
    }
    let gather_bind_group = render_device.create_bind_group(
        Some("motion_blur_gather_bind_group"),
        &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.gather_layout),
        &BindGroupEntries::with_indices((
            (1, settings_binding.clone()),
            (2, &textures.tile_max.default_view),
            (3, source_color),
            (5, &textures.neighbor_max.default_view),
            (6, view_binding.clone()),
            (7, source_prepared),
            (9, &blue_noise_view),
            (19, &textures.cross_neighbor_max.default_view),
        )),
    );
    let gather_target = match &textures.gather_output {
        Some(gather_output) => &gather_output.default_view,
        None => post_process.destination,
    };
    {
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_gather"),
            color_attachments: &[Some(color_attachment(gather_target))],
            depth_stencil_attachment: None,
            timestamp_writes: gpu_timing::tw(&mb_stamps, 2), // TEMP-MB-TIMING (was None)
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_gather");
        render_pass.set_render_pipeline(gather_pipeline);
        render_pass.set_bind_group(
            0,
            &gather_bind_group,
            &[settings_index.index(), view_uniform_offset.offset],
        );
        render_pass.draw(0..3, 0..1);
        pass_span.end(&mut render_pass);
    }

    // Pass 4: smooth the sampling noise of the blur. At full resolution, that is the final image. At
    // lower ones, the smoothing runs there too, and then the result is upscaled.
    if let (Some(gather_output), Some([blurred, layer]), Some(low_smooth_pipeline)) = (
        &textures.gather_output,
        &textures.smoothed,
        low_smooth_pipeline,
    ) {
        let bind_group = render_device.create_bind_group(
            Some("motion_blur_smooth_bind_group"),
            &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.smooth_layout),
            &BindGroupEntries::with_indices((
                (1, settings_binding.clone()),
                (3, source_color),
                (5, &textures.neighbor_max.default_view),
                (6, view_binding.clone()),
                (7, source_prepared),
                (12, &gather_output.default_view),
                (14, &motion_blur_pipeline.linear_sampler),
            )),
        );
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_smooth"),
            color_attachments: &[
                Some(color_attachment(&blurred.default_view)),
                Some(color_attachment(&layer.default_view)),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: gpu_timing::tw(&mb_stamps, 3), // TEMP-MB-TIMING (was None)
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_smooth");
        render_pass.set_render_pipeline(low_smooth_pipeline);
        render_pass.set_bind_group(
            0,
            &bind_group,
            &[settings_index.index(), view_uniform_offset.offset],
        );
        render_pass.draw(0..3, 0..1);
        pass_span.end(&mut render_pass);
    }
    if let (Some([blurred, layer]), Some(upsample_pipeline)) =
        (&textures.smoothed, upsample_pipeline)
    {
        let bind_group = render_device.create_bind_group(
            Some("motion_blur_upsample_bind_group"),
            &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.upsample_layout),
            &BindGroupEntries::with_indices((
                (3, post_process.source),
                (5, &textures.neighbor_max.default_view),
                (6, view_binding.clone()),
                (7, &textures.prepared.default_view),
                (12, &blurred.default_view),
                (20, &layer.default_view),
                (14, &motion_blur_pipeline.linear_sampler),
            )),
        );
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_upsample"),
            color_attachments: &[Some(color_attachment(post_process.destination))],
            depth_stencil_attachment: None,
            timestamp_writes: gpu_timing::tw(&mb_stamps, 4), // TEMP-MB-TIMING (was None)
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_upsample");
        render_pass.set_render_pipeline(upsample_pipeline);
        render_pass.set_bind_group(0, &bind_group, &[view_uniform_offset.offset]);
        render_pass.draw(0..3, 0..1);
        pass_span.end(&mut render_pass);
    } else if let (Some(gather_output), Some(smooth_pipeline)) =
        (&textures.gather_output, upsample_pipeline)
    {
        let bind_group = render_device.create_bind_group(
            Some("motion_blur_smooth_bind_group"),
            &pipeline_cache.get_bind_group_layout(&motion_blur_pipeline.smooth_layout),
            &BindGroupEntries::with_indices((
                (1, settings_binding.clone()),
                (3, post_process.source),
                (5, &textures.neighbor_max.default_view),
                (6, view_binding.clone()),
                (7, &textures.prepared.default_view),
                (12, &gather_output.default_view),
                (14, &motion_blur_pipeline.linear_sampler),
            )),
        );
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("motion_blur_smooth"),
            color_attachments: &[Some(color_attachment(post_process.destination))],
            depth_stencil_attachment: None,
            timestamp_writes: gpu_timing::tw(&mb_stamps, 3), // TEMP-MB-TIMING (was None)
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, "motion_blur_smooth");
        render_pass.set_render_pipeline(smooth_pipeline);
        render_pass.set_bind_group(
            0,
            &bind_group,
            &[settings_index.index(), view_uniform_offset.offset],
        );
        render_pass.draw(0..3, 0..1);
        pass_span.end(&mut render_pass);
    }

    if let Some(t) = &mb_timing {
        t.finish(mb_stamps);
    } // TEMP-MB-TIMING
    time_span.end(ctx.command_encoder());
}

fn prepare_view_depth_texture_usages_for_motion_blur(
    mut view_targets: Query<&mut Camera3d, With<MotionBlurUniform>>,
) {
    for mut camera in view_targets.iter_mut() {
        camera.depth_texture_usages.0 |= TextureUsages::TEXTURE_BINDING.bits();
    }
}
