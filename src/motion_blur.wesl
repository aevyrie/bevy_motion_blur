import bevy_render::view::{View, frag_coord_to_uv, ndc_to_uv, uv_to_ndc};

// -------------------------------------------------------------------------------------------------
// The bindings of every motion blur pass. Their indices are unique across all passes, so that each
// pipeline can use its own layout.
// -------------------------------------------------------------------------------------------------

/// Must match `MotionBlurUniform` in `lib.rs`.
struct MotionBlur {
    shutter_angle: f32,
    samples: u32,
    camera_rotation_blur: f32,
    camera_translation_blur: f32,
    /// How many pixels apart the blurred ones are.
    resolution_scale: u32,
    /// The longest blur radius, as a fraction of the viewport's width.
    max_blur: f32,
    velocity_history: u32,
    _padding_1: f32,
}

/// Must match `PreviousViewData` in `bevy_core_pipeline`.
struct PreviousViewUniforms {
    view_from_world: mat4x4<f32>,
    clip_from_world: mat4x4<f32>,
    unjittered_clip_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
}

@group(0) @binding(1) var<uniform> settings: MotionBlur;
@group(0) @binding(6) var<uniform> view: View;
@group(0) @binding(8) var<uniform> previous_view: PreviousViewUniforms;

@if(MULTISAMPLED)
@group(0) @binding(0) var motion_vectors: texture_multisampled_2d<f32>;
@if(!MULTISAMPLED)
@group(0) @binding(0) var motion_vectors: texture_2d<f32>;
@if(MULTISAMPLED)
@group(0) @binding(4) var depth: texture_multisampled_2d<f32>;
// Not `texture_depth_2d`, which can't be read on WebGL2.
@if(!MULTISAMPLED)
@group(0) @binding(4) var depth: texture_2d<f32>;

/// Of the top left pixel of each 2x2 block, its motion over a frame in pixels (xy), its depth (z),
/// and its depth a frame before (w): zero if that is unknown, and negative if it was hidden.
/// `history_fit` reads the last frame's, and `prepare` this frame's.
@group(0) @binding(15) var history: texture_2d<f32>;
@group(0) @binding(16) var history_output: texture_storage_2d<rgba16float, write>;
/// Of each 2x2 block, how its path turns: the complex factor (a rotation and a scale) that takes
/// the velocity along its straight motion vector to that of its path (xy), and the path's curvature
/// (z). A factor rather than the velocity, so that it also applies to the block's other pixels, and
/// to motion whose camera part `prepare` scales.
@group(0) @binding(18) var turns: texture_2d<f32>;
@group(0) @binding(17) var turns_output: texture_storage_2d<rgba16float, write>;

/// Each pixel's blur velocity (xy), depth (z) and curvature (w). At quarter resolution, the gather
/// and smoothing get a small copy of it, and of `scene_texture` (see `shrink`).
@group(0) @binding(7) var prepared: texture_2d<f32>;
@group(0) @binding(10) var prepared_output: texture_storage_2d<rgba16float, write>;
/// The largest velocity in each tile (xy), the smallest speed in it (z), and the curvature of the
/// largest velocity (w).
@group(0) @binding(2) var tile_max_velocity: texture_2d<f32>;
@group(0) @binding(11) var tile_max_output: texture_storage_2d<rgba16float, write>;
/// The largest velocity whose blur reaches each tile (xy), and its curvature (z).
@group(0) @binding(5) var neighbor_max_velocity: texture_2d<f32>;
/// The same, among the velocities that move across `neighbor_max_velocity`.
@group(0) @binding(19) var cross_neighbor_max_velocity: texture_2d<f32>;

@group(0) @binding(3) var scene_texture: texture_2d<f32>;
/// What the pass before wrote: in the smoothing pass, the gathered blur (see `gathered` for its
/// alpha). In the upsample pass, `SmoothedBlur::blurred`.
@group(0) @binding(12) var blur_texture: texture_2d<f32>;
/// See `SmoothedBlur`.
@group(0) @binding(20) var smoothed_layer: texture_2d<f32>;
@group(0) @binding(14) var linear_sampler: sampler;

// -------------------------------------------------------------------------------------------------
// What the passes of the motion blur share. See `lib.rs` for an overview of the passes.
//
// Terms:
// - Motion: how far something moves on screen over a whole frame, in pixels.
// - Velocity: a "blur radius" in pixels: half of the distance that something travels while the
//   shutter is open, because the blur is centered on where it is rendered.
// - Curvature: how fast a path turns, in radians per pixel along it, toward
//   `perpendicular(velocity)`.
// - Dominant velocity, or `v_max`: the largest velocity whose blur reaches a pixel's tile, from
//   `neighbor_max_velocity`.
// - Static: with a velocity too short to see (`MIN_BLUR_RADIUS`).
// - Stratum: the gather splits each line that it samples into equal intervals, the strata, and
//   takes one sample at a random place in each.
// -------------------------------------------------------------------------------------------------

/// Must match `TILE_SIZE` in `lib.rs`.
const TILE_SIZE: i32 = 16;
/// How many full resolution pixels apart the blurred pixels are, below full resolution.
@if(!QUARTER_RESOLUTION)
const RES_SCALE: i32 = 2;
@if(QUARTER_RESOLUTION)
const RES_SCALE: i32 = 4;
/// How many full resolution pixels apart the pixels are that the gather and smoothing read. At
/// quarter resolution they read small copies (see `shrink`).
@if(!QUARTER_RESOLUTION)
const SOURCE_SPACING: i32 = 1;
@if(QUARTER_RESOLUTION)
const SOURCE_SPACING: i32 = RES_SCALE;
/// Blurs with a shorter radius than this, in pixels, are not visible.
const MIN_BLUR_RADIUS: f32 = 0.5;
/// The width of the soft depth comparison, relative to depth (or see `orthographic_height`).
/// Guertin et al. use 1, which lets a fast background a few percent behind a static object, like
/// the ground under a car, smear onto it.
const SOFT_DEPTH_EXTENT: f32 = 0.05;
/// How far apart in depth points on the same surface can be, relative to their depth (or see
/// `orthographic_height`).
const SAME_SURFACE_DEPTH: f32 = 0.02;
/// The largest finite `f16`.
const F16_MAX: f32 = 65504.0;

fn perpendicular(v: vec2<f32>) -> vec2<f32> {
    return vec2(-v.y, v.x);
}

fn cross_2d(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

fn complex_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

/// The scene's color. Finite, because an infinite color times a weight of zero is NaN, which would
/// spread over every pixel whose blur samples it.
fn scene_color(coords: vec2<i32>) -> vec4<f32> {
    let color = textureLoad(scene_texture, coords, 0);
    return vec4(min(color.rgb, vec3(F16_MAX)), color.a);
}

/// The viewport's first pixel (xy), and the one past its last (zw).
fn viewport_bounds() -> vec4<i32> {
    return vec4<i32>(vec4(view.viewport.xy, view.viewport.xy + view.viewport.zw));
}

fn in_viewport(coords: vec2<i32>) -> bool {
    let bounds = viewport_bounds();
    return all(coords >= bounds.xy) && all(coords < bounds.zw);
}

fn clamp_to_viewport(coords: vec2<i32>) -> vec2<i32> {
    let bounds = viewport_bounds();
    return clamp(coords, bounds.xy, bounds.zw - 1);
}

/// The nearest pixel in the viewport that the gather and smoothing can read.
fn source_pixel(coords: vec2<i32>) -> vec2<i32> {
    if SOURCE_SPACING == 1 {
        return clamp_to_viewport(coords);
    }
    let bounds = viewport_bounds();
    let texel = (coords + SOURCE_SPACING / 2) / SOURCE_SPACING;
    let first = bounds.xy / SOURCE_SPACING;
    let last = (bounds.zw - 1) / SOURCE_SPACING;
    return clamp_to_viewport(clamp(texel, first, last) * SOURCE_SPACING);
}

/// The scene's color at a `source_pixel`.
fn source_color(coords: vec2<i32>) -> vec4<f32> {
    return scene_color(coords / SOURCE_SPACING);
}

/// The `prepared` data of a `source_pixel`.
fn source_prepared(coords: vec2<i32>) -> vec4<f32> {
    return textureLoad(prepared, coords / SOURCE_SPACING, 0);
}

/// The pixel that is blurred for a block of `RES_SCALE` by `RES_SCALE` pixels: its top left one, or
/// for blocks just outside the viewport, the nearest one inside. Interpolating the blur at the
/// viewport's edge reads those blocks too.
fn block_pixel(block: vec2<i32>) -> vec2<i32> {
    return clamp_to_viewport(block * RES_SCALE);
}

/// Whether a block is in the viewport or borders it.
fn block_near_viewport(block: vec2<i32>) -> bool {
    return all(abs(block * RES_SCALE - block_pixel(block)) <= vec2(RES_SCALE));
}

/// The distance in front of the camera of a point, which is infinite or close to it for the
/// background. Uses all of the matrix, because a tilted near clip plane makes depth vary across the
/// screen.
fn view_distance(ndc: vec3<f32>) -> f32 {
    let position = view.view_from_clip * vec4(ndc, 1.0);
    return -position.z / max(position.w, 1e-30);
}

/// How linear depth is measured, and stored in `f16` textures.
struct DepthEncoding {
    /// The distance in front of the camera where linear depth starts, so that it is never negative.
    origin: f32,
    /// What it is multiplied by to store it. All comparisons of depths are relative, so this is
    /// free.
    scale: f32,
}

fn depth_encoding(view_from_clip: mat4x4<f32>, clip_from_view: mat4x4<f32>) -> DepthEncoding {
    let m = view_from_clip;
    if clip_from_view[3].w == 1.0 {
        // The near plane of an orthographic camera can be behind it. The far plane is finite, and
        // is put near the largest `f16`.
        return DepthEncoding(-(m[2].z + m[3].z), 32768.0 / m[2].z);
    }
    // The nearest visible point of the near plane, which can be tilted, goes at the smallest `f16`
    // with full precision. That leaves room for a billion times its distance.
    let inverse_nearest = abs(m[0].w) + abs(m[1].w) + m[2].w + m[3].w;
    return DepthEncoding(0.0, exp2(-14.0) * max(inverse_nearest, 1e-30));
}

fn view_depth_encoding() -> DepthEncoding {
    return depth_encoding(view.view_from_clip, view.clip_from_view);
}

fn encode_depth(linear_depth: f32) -> f32 {
    return linear_depth * view_depth_encoding().scale;
}

/// The linear depth of a point: its distance in front of the encoding's origin, limited to what can
/// be stored.
fn to_linear_depth(ndc: vec3<f32>) -> f32 {
    let encoding = view_depth_encoding();
    return clamp(view_distance(ndc) - encoding.origin, 0.0, F16_MAX / encoding.scale);
}

/// The height of what an orthographic camera sees, and zero with perspective. Things do not get
/// smaller with distance there, so it sets how large a difference in depth is, not the distance.
fn orthographic_height() -> f32 {
    return select(0.0, 2.0 / view.clip_from_view[1].y, view.clip_from_view[3].w == 1.0);
}

/// How far apart two linear depths can be on the same surface.
fn same_surface_tolerance(linear_depth: f32) -> f32 {
    let height = orthographic_height();
    return SAME_SURFACE_DEPTH * select(linear_depth, height, height > 0.0);
}

/// How much something at `other_depth` is in front of something at `depth`: 1 when well in front, 0
/// when well behind, and 0.5 at the same depth. Both are encoded.
fn depth_in_front(depth: f32, other_depth: f32) -> f32 {
    let height = encode_depth(orthographic_height());
    let size = select(max(min(depth, other_depth), 1e-12), height, height > 0.0);
    let extent = SOFT_DEPTH_EXTENT * size;
    return clamp(0.5 + (depth - other_depth) / extent, 0.0, 1.0);
}

/// How much a tap can tell about the blur over a static center: 1 up to the center's depth, fading
/// to 0 in front of it. What passes between the two is hidden behind such a tap, and counting it
/// would leave a dark line around the tap's surface.
fn not_in_front(center_depth: f32, tap_depth: f32) -> f32 {
    return saturate(2.0 - 2.0 * depth_in_front(center_depth, tap_depth));
}

/// How much a pixel shows its own full resolution detail rather than its own blur. At quarter
/// resolution, slow pixels do too: the blurred pixels are too far apart to show such a short blur,
/// and would only make it soft.
fn static_weight(velocity: vec2<f32>) -> f32 {
    return saturate(1.0 + MIN_BLUR_RADIUS - length(velocity) / f32(SOURCE_SPACING));
}

/// The shutter angle is the fraction of the frame that the shutter is open.
fn half_exposure() -> f32 {
    return 0.5 * settings.shutter_angle;
}

/// The tile of `neighbor_max_velocity` that a pixel is in.
fn neighborhood_tile(p: vec2<i32>) -> vec2<i32> {
    return min(p / TILE_SIZE, vec2<i32>(textureDimensions(neighbor_max_velocity)) - 1);
}

/// The velocity (xy) and curvature (z) `offset` pixels away from where they are
/// `velocity` and `curvature`. Something turning moves in a different direction at every point:
/// along circles around the center `perpendicular(direction) / curvature` away. The speed is kept,
/// because it is the largest nearby and sets how far to look for blur.
fn velocity_at(velocity: vec2<f32>, curvature: f32, offset: vec2<f32>) -> vec3<f32> {
    @if(CURVED_MOTION) {
        let speed = length(velocity);
        let direction = velocity / max(speed, 1e-6) + curvature * perpendicular(offset);
        // How much farther from the center of the circle this is. The circle is kept to at least a
        // pixel in radius.
        let scale = max(max(length(direction), abs(curvature)), 1e-6);
        return vec3(direction * (speed / scale), curvature / scale);
    }
    return vec3(velocity, 0.0);
}

/// The velocity of a neighborhood tile (see `velocity_at`) at pixel `p`. One direction for the
/// whole tile would miss things that spin next to it.
fn tile_velocity_at(tile_data: vec4<f32>, tile: vec2<i32>, p: vec2<i32>) -> vec3<f32> {
    let from_center = vec2<f32>(p - tile * TILE_SIZE) + 0.5 - 0.5 * f32(TILE_SIZE);
    return velocity_at(tile_data.xy, tile_data.z, from_center);
}

/// How many samples the gather takes for a neighborhood whose longest blur radius is
/// `v_max_length`. Even, to split them between its two directions. At least four in each, if
/// `samples` allows: coverage estimated from fewer is so coarse that the edges of slow things break
/// up into streaks.
fn gather_sample_count(v_max_length: f32) -> u32 {
    return min(2u * settings.samples, max(8u, 2u * u32(ceil(v_max_length * 0.5))));
}

/// The path that the smoothing follows.
struct SmoothingPath {
    direction: vec2<f32>,
    /// The length of one of the gather's strata along it, in pixels.
    stratum: f32,
    curvature: f32,
}

/// A pixel whose own blur is longer than a stratum along the dominant velocity is smoothed along
/// its own path, since the dominant velocity can belong to something else. Other pixels mostly show
/// the blur of something faster passing over them, which follows the dominant velocity.
fn smoothing_path(
    center: vec4<f32>,
    v_max: vec2<f32>,
    v_max_length: f32,
    curvature: f32,
    sample_count: f32,
) -> SmoothingPath {
    // Half of the samples go along each of the gather's two directions, and cover the radius on
    // both sides of the pixel: `2 * v_max_length / (sample_count / 2)`.
    let dominant_stratum = 4.0 * v_max_length / sample_count;
    let own_length = length(center.xy);
    if own_length - MIN_BLUR_RADIUS >= dominant_stratum {
        return SmoothingPath(center.xy / own_length, 4.0 * own_length / sample_count, center.w);
    }
    return SmoothingPath(v_max / max(v_max_length, 1e-6), dominant_stratum, curvature);
}

// -------------------------------------------------------------------------------------------------
// How each pixel moves, from the prepasses.
// -------------------------------------------------------------------------------------------------

/// Motion vectors are clamped to this many times the viewport's size. They are infinite where the
/// previous position projects through the camera plane.
const MAX_MOTION: f32 = 4.0;

struct ClosestSample {
    index: i32,
    ndc_depth: f32,
}

/// The sample of a pixel that is closest to the camera. Motion vectors are not resolved, and an
/// edge pixel's color is dominated by the object in front, so taking another sample would drag that
/// object's edge along with the background.
fn closest_sample(coords: vec2<i32>) -> ClosestSample {
    @if(MULTISAMPLED) {
        var closest = ClosestSample(0, -1.0);
        for (var i = 0; i < i32(textureNumSamples(depth)); i++) {
            let ndc_depth = textureLoad(depth, coords, i).x;
            if ndc_depth > closest.ndc_depth {
                closest = ClosestSample(i, ndc_depth);
            }
        }
        return closest;
    }
    @if(!MULTISAMPLED) {
        return ClosestSample(0, textureLoad(depth, coords, 0).x);
    }
}

fn finite_motion(motion: vec2<f32>) -> vec2<f32> {
    return clamp(motion, vec2(-MAX_MOTION), vec2(MAX_MOTION));
}

/// The motion vector of a sample, in UV space.
fn motion_vector(coords: vec2<i32>, sample_index: i32) -> vec2<f32> {
    return finite_motion(textureLoad(motion_vectors, coords, sample_index).rg);
}

/// The normalized device coordinates of a pixel's center.
fn pixel_ndc(coords: vec2<i32>) -> vec2<f32> {
    return uv_to_ndc(frag_coord_to_uv(vec2<f32>(coords) + 0.5, view.viewport));
}

/// A pixel's linear depth.
fn pixel_depth(coords: vec2<i32>) -> f32 {
    return to_linear_depth(vec3(pixel_ndc(coords), closest_sample(coords).ndc_depth));
}

/// How a pixel moves over the frame, in pixels, and how far away it is.
struct PixelMotion {
    /// Its motion on screen.
    on_screen: vec2<f32>,
    /// The motion to blur by, in which the camera's part is scaled.
    blurred: vec2<f32>,
    linear_depth: f32,
}

fn pixel_motion(coords: vec2<i32>) -> PixelMotion {
    let closest = closest_sample(coords);
    let ndc = vec3(pixel_ndc(coords), closest.ndc_depth);
    let motion = motion_vector(coords, closest.index);
    var blurred = motion;
    @if(CAMERA_BLUR) {
        blurred = scale_camera_motion(ndc, motion);
    }
    return PixelMotion(motion * view.viewport.zw, blurred * view.viewport.zw, to_linear_depth(ndc));
}

/// Scales the parts of a pixel's motion that the camera's rotation and translation cause.
@if(CAMERA_BLUR)
fn scale_camera_motion(ndc: vec3<f32>, motion: vec2<f32>) -> vec2<f32> {
    // The camera's part is how far the point under this pixel would have moved if it were static.
    // Homogeneous, so that points at infinity (the sky) also reproject correctly.
    let world_position = view.world_from_clip * vec4(ndc, 1.0);
    let current = view.unjittered_clip_from_world * world_position;
    let previous = previous_view.unjittered_clip_from_world * world_position;
    var camera_motion =
        finite_motion((current.xy / current.w - previous.xy / previous.w) * vec2(0.5, -0.5));
    // For the part from rotation, move the point along with the camera's change of position.
    // `clip_from_view[3]` is the camera's own position in clip space.
    let previous_camera = (previous_view.world_from_clip * previous_view.clip_from_view[3]).xyz;
    let turned = previous_view.unjittered_clip_from_world * vec4(
        world_position.xyz + (previous_camera - view.world_position) * world_position.w,
        world_position.w,
    );
    var rotation_motion =
        finite_motion((current.xy / current.w - turned.xy / turned.w) * vec2(0.5, -0.5));
    if ndc.z <= 0.0 {
        // The background never moves on its own, and its motion vectors come from a separate pass
        // that does not exactly match the reprojection above.
        camera_motion = motion;
        rotation_motion = motion;
    }
    let translation_motion = camera_motion - rotation_motion;
    let kept = motion - camera_motion
        + rotation_motion * settings.camera_rotation_blur
        + translation_motion * settings.camera_translation_blur;
    // Only the length of that, and never more than the motion on screen: without the camera's part,
    // an object that the camera follows would get a large velocity opposite to the camera's.
    let pixels = view.viewport.zw;
    return motion * min(length(kept * pixels) / max(length(motion * pixels), 1e-12), 1.0);
}

/// Packs a pixel's blur velocity, linear depth, and the curvature of its path, for the `prepared`
/// texture. Limits the velocity to the longest blur allowed, which like a shorter exposure, keeps
/// the curvature.
fn pack_motion(velocity: vec2<f32>, linear_depth: f32, curvature: f32) -> vec4<f32> {
    let max_radius = settings.max_blur * view.viewport.z;
    let scale = min(max_radius / max(length(velocity), 1e-6), 1.0);
    return vec4(velocity * scale, encode_depth(linear_depth), curvature);
}

// -------------------------------------------------------------------------------------------------
// Fits the path of each 2x2 block's corner pixel from the history of the point under it, and
// stores the history for the next frame. A separate half resolution pass, because this is too
// expensive to run in `prepare` for every pixel.
//
// All of this uses motion as it is on screen, whatever the settings for camera motion, because it
// finds where points were in earlier frames. `prepare` scales the result.
// -------------------------------------------------------------------------------------------------

/// Motion over a frame shorter than this, in pixels, has no reliable direction.
@if(VELOCITY_HISTORY)
const MIN_MOTION: f32 = 0.5;
/// How much the speed on screen of a point turning steadily can change in a frame. It varies
/// threefold around a circle seen at 70 degrees.
@if(VELOCITY_HISTORY)
const MIN_SPEED_CHANGE: f32 = 0.3;
@if(VELOCITY_HISTORY)
const MAX_SPEED_CHANGE: f32 = 3.3;

/// The path that a pixel's point sweeps over the blur, `s` from -1 to 1 across the exposure:
/// `velocity sin(theta s) / theta + acceleration (1 - cos(theta s)) / theta^2`. A point turning
/// steadily about an axis moves on a circle, which the camera sees as an ellipse: this is that
/// ellipse's arc through the pixel, where the point turns by `theta` in half the exposure.
@if(VELOCITY_HISTORY)
struct Path {
    /// The velocity at the pixel.
    velocity: vec2<f32>,
    /// How the velocity changes with `s`: zero on a straight line, and
    /// `perpendicular(velocity) * theta` on a circle on screen.
    acceleration: vec2<f32>,
}

/// The path that turns by `theta` to each side of `pixel`, and ends at `ahead` and `behind`.
@if(VELOCITY_HISTORY)
fn path_through(pixel: vec2<f32>, ahead: vec2<f32>, behind: vec2<f32>, theta: f32) -> Path {
    let half = sinc(0.5 * theta);
    return Path(
        (ahead - behind) * (0.5 / sinc(theta)),
        (ahead + behind - 2.0 * pixel) / (half * half),
    );
}

/// How fast a path turns at the pixel, in radians per pixel along it, toward
/// `perpendicular(path.velocity)`. This is all that the later passes know of its shape: they follow
/// a circular arc, which differs from an ellipse only toward the ends of a long blur. More would
/// take another full resolution texture.
@if(VELOCITY_HISTORY)
fn path_curvature(path: Path) -> f32 {
    let speed = length(path.velocity);
    if speed > 1e-3 {
        let curvature = cross_2d(path.velocity, path.acceleration) / (speed * speed * speed);
        // Circles of less than a pixel look the same, and could overflow an `f16`.
        return clamp(curvature, -1.0, 1.0);
    }
    return 0.0;
}

/// `sin(x) / x`, and 1 at zero.
@if(VELOCITY_HISTORY)
fn sinc(x: f32) -> f32 {
    return select(sin(x) / x, 1.0 - x * x / 6.0, abs(x) < 1e-3);
}

@if(COMPUTE_PREPARE && VELOCITY_HISTORY)
@compute @workgroup_size(16, 16, 1)
fn history_fit(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if any(2u * global_id.xy >= textureDimensions(motion_vectors)) {
        return;
    }
    let coords = vec2<i32>(2u * global_id.xy);
    let current = pixel_motion(coords);
    let motion = current.on_screen;
    let last = last_history(coords, motion, current.linear_depth);
    // The scale can differ from the last frame's, which could take the sky past the largest `f16`.
    let last_depth = min(encode_depth(last.depth), F16_MAX);
    let depths = vec2(encode_depth(current.linear_depth), last_depth);
    textureStore(history_output, global_id.xy, vec4(motion, depths));

    let path = turning_path(coords, motion, current.linear_depth, last);
    let straight = motion * half_exposure();
    let length_squared = dot(straight, straight);
    var turn = vec3(1.0, 0.0, 0.0);
    if length_squared > 1e-12 {
        // `path.velocity / straight`, as complex numbers.
        let ratio = vec2(dot(path.velocity, straight), cross_2d(straight, path.velocity));
        turn = vec3(ratio / length_squared, path_curvature(path));
    }
    textureStore(turns_output, global_id.xy, vec4(turn, 0.0));
}

/// The history of the point under a pixel. Depths are linear, zero if unknown, and negative if the
/// point was hidden.
@if(VELOCITY_HISTORY)
struct PointHistory {
    /// Its motion over the last frame.
    motion: vec2<f32>,
    /// Its depth a frame ago.
    depth: f32,
    /// Its depth two frames ago.
    depth_before: f32,
}

/// Whether the point was visible a frame ago.
@if(VELOCITY_HISTORY)
fn has_history(last: PointHistory) -> bool {
    return last.depth > 0.0;
}

/// `scale` is that of the last frame's `DepthEncoding`.
@if(VELOCITY_HISTORY)
fn load_history(texel: vec2<i32>, scale: f32) -> PointHistory {
    let stored = textureLoad(history, texel, 0);
    return PointHistory(stored.xy, stored.z / scale, stored.w / scale);
}

/// Whether a texel of the velocity history is on the surface at `linear_depth`, and moved far
/// enough to have a direction. `source` is the pixel that the point was at a frame ago, `reach` how
/// far its depth can have changed, and `speed` how far it moved.
@if(VELOCITY_HISTORY)
fn same_surface(
    last: PointHistory,
    linear_depth: f32,
    source: vec2<i32>,
    reach: f32,
    speed: f32,
) -> bool {
    let depth_change = abs(last.depth - linear_depth);
    let last_speed = length(last.motion);
    let tolerance = same_surface_tolerance(linear_depth);
    if last_speed < MIN_MOTION {
        return false;
    }
    if depth_change <= tolerance {
        return true;
    }
    // A larger change of depth takes a similar speed, which tells a point turning toward the camera
    // from other surfaces near it.
    if depth_change > tolerance + reach
        || last_speed <= MIN_SPEED_CHANGE * speed
        || last_speed >= MAX_SPEED_CHANGE * speed {
        return false;
    }
    // Nor can the texel be in front of what is rendered there now: then it belongs to something
    // that has moved on, while a wheel's points move but its surface stays put.
    return pixel_depth(source) - last.depth <= tolerance;
}

/// The history of the point under a pixel, from where it was a frame ago.
@if(VELOCITY_HISTORY)
fn last_history(coords: vec2<i32>, motion: vec2<f32>, linear_depth: f32) -> PointHistory {
    let source = vec2<i32>(floor(vec2<f32>(coords) + 0.5 - motion));
    let speed = length(motion);
    let unknown = PointHistory(vec2(0.0), 0.0, 0.0);
    if speed < MIN_MOTION || !in_viewport(source) {
        return unknown;
    }
    // Things turning toward the camera change depth by more than a fixed tolerance allows, so allow
    // for four times as much motion in depth as across the screen. The size of a pixel at this
    // depth is `w` over the projection's vertical scale, across half the viewport's height.
    let z = -(linear_depth + view_depth_encoding().origin);
    let w = view.clip_from_view[2].w * z + view.clip_from_view[3].w;
    let reach = 4.0 * speed * 2.0 * w / (view.clip_from_view[1].y * view.viewport.w);
    let size = vec2<i32>(textureDimensions(history));
    let texel = min(source / 2, size - 1);
    // With a tilted near plane, the scale changes as the camera moves.
    let scale = depth_encoding(view.view_from_clip, view.clip_from_view).scale;
    let last = load_history(texel, scale);
    if same_surface(last, linear_depth, source, reach, speed) {
        return last;
    }
    // At a silhouette, the point can land just outside its outline a frame ago. Use a neighbor on
    // the same surface: these are often the fastest pixels, whose direction spreads to every tile
    // that they reach.
    for (var i = 0; i < 8; i++) {
        let offsets = array<vec2<i32>, 8>(
            vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1),
            vec2(1, 1), vec2(-1, 1), vec2(1, -1), vec2(-1, -1),
        );
        let neighbor = load_history(clamp(texel + offsets[i], vec2(0), size - 1), scale);
        if same_surface(neighbor, linear_depth, source, reach, speed) {
            return neighbor;
        }
    }
    let hidden = has_history(last)
        && last.depth < linear_depth - same_surface_tolerance(linear_depth);
    if hidden {
        return PointHistory(vec2(0.0), -linear_depth, 0.0);
    }
    return unknown;
}

/// Turns a motion vector to point along the motion now (xy), with its curvature (z). A motion
/// vector is the chord of the last frame's path, so it lags by half a frame's turn, and is shorter
/// than the arc. The turn is known from the chord before it.
@if(VELOCITY_HISTORY)
fn centered_motion(motion: vec2<f32>, last: PointHistory) -> vec3<f32> {
    if !has_history(last) {
        return vec3(motion, 0.0);
    }
    let turn = atan2(cross_2d(last.motion, motion), dot(last.motion, motion));
    // A point turning steadily moves about as far each frame. Chords of very different lengths are
    // a bad match, so trust only a small turn from them, at most 15 degrees.
    let ratio = length(last.motion) / length(motion);
    let plausible = smoothstep(0.55, 0.8, min(ratio, 1.0 / ratio));
    let limit = mix(0.26, 1.58, plausible);
    let half_turn = clamp(0.5 * turn, -limit, limit);
    // A chord that subtends `turn` is `2 r sin(turn / 2)` long, and its arc `r turn`.
    let stretch = select(1.0, half_turn / sin(half_turn), abs(half_turn) > 1e-3);
    return vec3(
        complex_mul(vec2(cos(half_turn), sin(half_turn)), motion) * stretch,
        2.0 * sin(half_turn) / length(motion),
    );
}

/// A point in view space, from its position in pixels and its linear depth.
@if(VELOCITY_HISTORY)
fn view_position(pixel: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let ndc = uv_to_ndc(frag_coord_to_uv(pixel, view.viewport));
    let z = -(linear_depth + view_depth_encoding().origin);
    let m = view.clip_from_view;
    let w = m[2].w * z + m[3].w;
    return vec3(
        (ndc.x * w - m[2].x * z - m[3].x) / m[0].x,
        (ndc.y * w - m[2].y * z - m[3].y) / m[1].y,
        z,
    );
}

/// Where a point in view space lands on screen in pixels (xy), and its clip space `w` (z).
@if(VELOCITY_HISTORY)
fn screen_position(position: vec3<f32>) -> vec3<f32> {
    let clip = view.clip_from_view * vec4(position, 1.0);
    return vec3(ndc_to_uv(clip.xy / clip.w) * view.viewport.zw + view.viewport.xy, clip.w);
}

/// How much to trust the curve through a point's last positions. Something that bounced has the
/// same two motion vectors as something spinning fast, but on a spinning surface, motion also
/// varies from place to place, by as much as it changed over time. This compares the two, using
/// this frame's neighbors, because something else can be at the last position by now.
@if(VELOCITY_HISTORY)
fn curve_weight(coords: vec2<i32>, motion: vec2<f32>, linear_depth: f32, last: vec2<f32>) -> f32 {
    let cos_turn = dot(last, motion) / max(length(last) * length(motion), 1e-6);
    // Things also curve gently without spinning, so only sharp turns need the surface to agree.
    // Gone by 60 degrees, since bounces turn motion by about 90. Blended, to avoid popping.
    let gentle = smoothstep(0.5, 0.98, cos_turn);
    if gentle >= 1.0 {
        return 1.0;
    }
    let step_x = surface_neighbor(coords, vec2(2, 0), linear_depth);
    let step_y = surface_neighbor(coords, vec2(0, 2), linear_depth);
    if all(step_x == vec2(0)) || all(step_y == vec2(0)) {
        // Too thin to tell: trust the curve, for the sake of spokes and blades.
        return 1.0;
    }
    let change = (pixel_motion(coords + step_x).on_screen - motion) * (motion.x / f32(step_x.x))
        + (pixel_motion(coords + step_y).on_screen - motion) * (motion.y / f32(step_y.y));
    let spinning = smoothstep(0.25, 0.75, length(change) / max(length(last - motion), 1e-6));
    return mix(gentle, 1.0, spinning);
}

/// The path of a pixel over the exposure, from the history of the point under it.
@if(VELOCITY_HISTORY)
fn turning_path(
    coords: vec2<i32>,
    motion: vec2<f32>,
    linear_depth: f32,
    last: PointHistory,
) -> Path {
    let curved = curved_path(coords, motion, linear_depth, last);
    if !has_history(last) {
        return curved;
    }
    // The motion vector is measured and the curve is a guess, so only leave it with good reason.
    let weight = curve_weight(coords, motion, linear_depth, last.motion);
    let velocity = mix(motion * half_exposure(), curved.velocity, weight);
    return Path(velocity, curved.acceleration * weight);
}

/// The path if the point follows a curve through its last positions.
@if(VELOCITY_HISTORY)
fn curved_path(
    coords: vec2<i32>,
    motion: vec2<f32>,
    linear_depth: f32,
    last: PointHistory,
) -> Path {
    // A circle on screen, from the turn between the last two motion vectors.
    let centered = centered_motion(motion, last);
    let a = centered.xy * half_exposure();
    let theta = centered.z * length(a);
    let screen_circle = Path(a, perpendicular(a) * theta);
    // Most moving pixels turn by about a degree or less to each side, where an ellipse hardly
    // differs from this circle.
    if has_history(last) && last.depth_before > 0.0 && abs(theta) > 0.02 {
        return circle_path(vec2<f32>(coords) + 0.5, motion, linear_depth, last, screen_circle);
    }
    // Not where the history is missing for other reasons: a wheel spinning too fast for its motion
    // vectors to follow loses it every frame, and its turn from them would be wrong.
    let uncovered = last.depth < 0.0 || (has_history(last) && last.depth_before < 0.0);
    if uncovered {
        return uncovered_path(coords, motion, linear_depth, screen_circle);
    }
    return screen_circle;
}

/// The angle from `before` to `after`, counterclockwise around `axis`.
@if(VELOCITY_HISTORY)
fn angle_around(axis: vec3<f32>, before: vec3<f32>, after: vec3<f32>) -> f32 {
    return atan2(dot(cross(before, after), axis), dot(before, after));
}

/// The path on the circle through a point's last three positions in view space, which is an ellipse
/// on screen, or `fallback` where those do not fit a circle.
@if(VELOCITY_HISTORY)
fn circle_path(
    pixel: vec2<f32>,
    motion: vec2<f32>,
    linear_depth: f32,
    last: PointHistory,
    fallback: Path,
) -> Path {
    let p0 = view_position(pixel, linear_depth);
    let p1 = view_position(pixel - motion, last.depth);
    let p2 = view_position(pixel - motion - last.motion, last.depth_before);
    // In units of one side of the triangle. The center depends on its fifth power, which for
    // something as far away as the sky would overflow.
    let unit = max(length(p2 - p0), 1e-30);
    let e1 = (p1 - p0) / unit;
    let e2 = (p2 - p0) / unit;
    let normal = cross(e1, e2);
    let normal_squared = dot(normal, normal);
    if normal_squared <= 1e-6 * dot(e1, e1) * dot(e2, e2) {
        return fallback;
    }
    let to_center = cross(dot(e1, e1) * e2 - dot(e2, e2) * e1, normal) / (2.0 * normal_squared);
    let center = p0 + to_center * unit;
    let r1 = e1 - to_center;
    let r2 = e2 - to_center;
    let turned = cross(r1, -to_center);
    let axis = turned / max(length(turned), 1e-30);
    let turn = angle_around(axis, r1, -to_center);
    let ratio = angle_around(axis, r2, r1) / max(turn, 1e-6);
    let theta = turn * half_exposure();
    if !(ratio > 0.8 && ratio < 1.25 && theta > 1e-3) {
        return fallback;
    }
    let r0 = p0 - center;
    let side = cross(axis, r0);
    let ahead = screen_position(center + r0 * cos(theta) + side * sin(theta));
    let behind = screen_position(center + r0 * cos(theta) - side * sin(theta));
    if ahead.z <= 0.0 || behind.z <= 0.0 {
        return fallback;
    }
    // Exact at the two ends of the blur and at the pixel.
    let path = path_through(pixel, ahead.xy, behind.xy, theta);
    // Depths from the wrong surface can put the circle anywhere, so it takes a speed close to the
    // motion vector's. It should also head the same way, unless the turn is steady: on a circle
    // seen at an angle, a point can head away from the last frame's chord.
    let steady = abs(ratio - 1.0) < 0.05;
    if similar_speed(path.velocity, motion) && (steady || dot(path.velocity, motion) > 0.0) {
        return path;
    }
    return fallback;
}

@if(VELOCITY_HISTORY)
fn similar_speed(velocity: vec2<f32>, motion: vec2<f32>) -> bool {
    let expected = length(motion) * half_exposure();
    let speed = length(velocity);
    return speed > MIN_SPEED_CHANGE * expected && speed < MAX_SPEED_CHANGE * expected;
}

/// A neighbor of `coords` on the same surface, `step` pixels to one side or else the other: its
/// offset in pixels, or zero if neither is.
@if(VELOCITY_HISTORY)
fn surface_neighbor(coords: vec2<i32>, step: vec2<i32>, linear_depth: f32) -> vec2<i32> {
    let tolerance = same_surface_tolerance(linear_depth);
    for (var side = 1; side >= -1; side -= 2) {
        let neighbor = coords + step * side;
        if in_viewport(neighbor) && abs(pixel_depth(neighbor) - linear_depth) <= tolerance {
            return step * side;
        }
    }
    return vec2(0);
}

/// Where the ray through `pixel` meets the plane through `origin`, in view space.
@if(VELOCITY_HISTORY)
fn on_plane(pixel: vec2<f32>, origin: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let near = view_position(pixel, 1.0);
    let along = view_position(pixel, 2.0) - near;
    return near + along * (dot(normal, origin - near) / dot(normal, along));
}

/// The path of a point that something in front has just uncovered, and with it the point's last
/// positions: from how the surface around it turns in this frame, or
/// `fallback` where it doesn't turn within its own plane, like a wheel. The plane comes from
/// neighboring depths, and the turn from the neighbors' motion vectors.
@if(VELOCITY_HISTORY)
fn uncovered_path(coords: vec2<i32>, motion: vec2<f32>, linear_depth: f32, fallback: Path) -> Path {
    let step_x = surface_neighbor(coords, vec2(2, 0), linear_depth);
    let step_y = surface_neighbor(coords, vec2(0, 2), linear_depth);
    if all(step_x == vec2(0)) || all(step_y == vec2(0)) {
        return fallback;
    }
    let coords_x = coords + step_x;
    let coords_y = coords + step_y;
    let pixel = vec2<f32>(coords) + 0.5;
    let pixel_x = vec2<f32>(coords_x) + 0.5;
    let pixel_y = vec2<f32>(coords_y) + 0.5;
    let now = view_position(pixel, linear_depth);
    let now_x = view_position(pixel_x, pixel_depth(coords_x));
    let now_y = view_position(pixel_y, pixel_depth(coords_y));
    let normal = normalize(cross(now_x - now, now_y - now));
    let before = on_plane(pixel - motion, now, normal);
    let before_x = on_plane(pixel_x - pixel_motion(coords_x).on_screen, now, normal);
    let before_y = on_plane(pixel_y - pixel_motion(coords_y).on_screen, now, normal);
    // A surface turning in its plane turns the lines to both neighbors by as much, and keeps their
    // lengths.
    let edge_x = now_x - now;
    let edge_y = now_y - now;
    let edge_before_x = before_x - before;
    let edge_before_y = before_y - before;
    let turn_x = angle_around(normal, edge_before_x, edge_x);
    let turn_y = angle_around(normal, edge_before_y, edge_y);
    let stretch_x = length(edge_before_x) / length(edge_x);
    let stretch_y = length(edge_before_y) / length(edge_y);
    let turn = 0.5 * (turn_x + turn_y);
    // Trusted in full while the two agree to within the noise of half float motion vectors.
    let mismatch = max(abs(turn_x - turn_y), max(abs(stretch_x - 1.0), abs(stretch_y - 1.0)));
    let weight = 1.0 - smoothstep(0.05, 0.1, mismatch);
    if weight <= 0.0 {
        return fallback;
    }
    // In the plane, as complex numbers about the turn's center: the point moved by `d = (1 - e^(-i
    // turn)) r` over the frame, and is `(e^(i phi) - 1) r` from where it is now after a further
    // turn by `phi`. So it is `d sin(phi / 2) / sin(turn / 2) e^(i (phi + turn) / 2)` away, which
    // needs no center, and is `d phi / turn` for a small turn: the straight motion.
    let u = normalize(edge_x);
    let v = cross(normal, u);
    let d = vec2(dot(now - before, u), dot(now - before, v));
    var ends: array<vec2<f32>, 2>;
    for (var i = 0; i < 2; i++) {
        let time = select(-1.0, 1.0, i == 0) * half_exposure();
        let phi = time * turn;
        let spin = 0.5 * (phi + turn);
        let scale = time * sinc(0.5 * phi) / sinc(0.5 * turn);
        let offset = complex_mul(vec2(cos(spin), sin(spin)), d) * scale;
        let end = screen_position(now + u * offset.x + v * offset.y);
        if end.z <= 0.0 {
            return fallback;
        }
        ends[i] = end.xy;
    }
    let path = path_through(pixel, ends[0], ends[1], turn * half_exposure());
    if !similar_speed(path.velocity, motion) || dot(path.velocity, motion) <= 0.0 {
        return fallback;
    }
    return Path(
        mix(fallback.velocity, path.velocity, weight),
        mix(fallback.acceleration, path.acceleration, weight),
    );
}

// -------------------------------------------------------------------------------------------------
// Packs each pixel's blur velocity, depth and curvature into one texture, so that later passes
// need a single load to know how a pixel moves and how far away it is, and reduces each tile to
// its largest velocity and smallest speed.
// -------------------------------------------------------------------------------------------------

const F32_MAX: f32 = 3.4e38;

/// The largest squared speed in the tile, as the bits of the float, which sort like the float does,
/// with the index of its pixel in place of the lowest 8 bits.
@if(COMPUTE_PREPARE)
var<workgroup> tile_fastest: atomic<u32>;
/// The complement of the bits of the smallest squared speed, so that it too is a maximum.
@if(COMPUTE_PREPARE)
var<workgroup> tile_slowest: atomic<u32>;

/// The `prepared` texel of a pixel.
fn prepared_texel(coords: vec2<i32>) -> vec4<f32> {
    let motion = pixel_motion(coords);
    var velocity = motion.blurred * half_exposure();
    var curvature = 0.0;
    @if(VELOCITY_HISTORY) {
        let turn = block_turn(coords, motion);
        velocity = complex_mul(turn.xy, velocity);
        curvature = turn.z;
    }
    return pack_motion(velocity, motion.linear_depth, curvature);
}

/// The turn (see `turns`) of the 2x2 block that a pixel is in, or else of the nearest other one
/// whose corner pixel is on the same surface and moves alike. Straight if there is none.
@if(VELOCITY_HISTORY)
fn block_turn(coords: vec2<i32>, motion: PixelMotion) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(turns));
    let block = coords / 2;
    // Compared as they are stored, so that the loop does not have to decode them.
    let depth = encode_depth(motion.linear_depth);
    let depth_tolerance = encode_depth(same_surface_tolerance(motion.linear_depth));
    let motion_tolerance = 0.1 * length(motion.on_screen) + 1.0;
    // Toward the nearest corners. From an even coordinate, those on both sides are as near.
    let step = select(vec2(-1), vec2(1), (coords & vec2(1)) == vec2(1));
    var turn = vec3(1.0, 0.0, 0.0);
    for (var i = 0; i < 4; i++) {
        let offset = vec2(i & 1, i >> 1u) * step;
        let texel = clamp(block + offset, vec2(0), size - 1);
        // Loading both at once, and leaving through one exit, is measurably faster.
        let candidate = textureLoad(turns, texel, 0).xyz;
        let corner = textureLoad(history, texel, 0);
        // The pixels of one block pass this if they turn by less than 40 degrees a frame. Faster
        // turns pass too, except near their center.
        if abs(depth - corner.z) < depth_tolerance
            && length(motion.on_screen - corner.xy) < motion_tolerance {
            turn = candidate;
            break;
        }
    }
    return turn;
}

/// Each workgroup covers one tile, and also reduces it. That avoids reading the full resolution
/// texture a second time.
@if(COMPUTE_PREPARE)
@compute @workgroup_size(16, 16, 1)
fn prepare(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let coords = vec2<i32>(global_id.xy);
    var velocity = vec2(0.0);
    var curvature = 0.0;
    var min_length_squared = F32_MAX;
    if all(global_id.xy < textureDimensions(motion_vectors)) {
        let texel = prepared_texel(coords);
        textureStore(prepared_output, coords, texel);
        velocity = texel.xy;
        curvature = texel.w;
        min_length_squared = dot(velocity, velocity);
    }
    // The pipeline doesn't clear workgroup memory.
    if local_index == 0u {
        atomicStore(&tile_fastest, 0u);
        atomicStore(&tile_slowest, 0u);
    }
    workgroupBarrier();
    let length_bits = bitcast<u32>(dot(velocity, velocity));
    let key = (length_bits & 0xffffff00u) | local_index;
    atomicMax(&tile_fastest, key);
    atomicMax(&tile_slowest, ~bitcast<u32>(min_length_squared));
    workgroupBarrier();

    // The pixel with the largest velocity writes the tile's.
    if atomicLoad(&tile_fastest) == key {
        let slowest = sqrt(bitcast<f32>(~atomicLoad(&tile_slowest)));
        let tile = vec2<i32>(workgroup_id.xy);
        textureStore(tile_max_output, tile, vec4(velocity, slowest, curvature));
    }
}

/// `prepare` without compute shaders. `tile_max` then reduces the tiles.
@fragment
fn prepare_fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return prepared_texel(vec2<i32>(position.xy));
}

@fragment
fn tile_max(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(prepared));
    let origin = vec2<i32>(position.xy) * TILE_SIZE;
    var max_velocity = vec2(0.0);
    var max_length_squared = 0.0;
    var min_length_squared = F32_MAX;
    for (var y = 0; y < TILE_SIZE; y++) {
        for (var x = 0; x < TILE_SIZE; x++) {
            let coords = origin + vec2(x, y);
            if any(coords >= size) {
                continue;
            }
            let velocity = textureLoad(prepared, coords, 0).xy;
            let length_squared = dot(velocity, velocity);
            if length_squared > max_length_squared {
                max_velocity = velocity;
                max_length_squared = length_squared;
            }
            min_length_squared = min(min_length_squared, length_squared);
        }
    }
    // Without compute shaders, there is no velocity history, so no curvature.
    return vec4(max_velocity, sqrt(min_length_squared), 0.0);
}

// -------------------------------------------------------------------------------------------------
// Dilates the tile velocities by rasterizing, for every tile, a quad swept along its velocity.
// Depth testing keeps the largest velocity that reaches each tile. Unlike the classic 3x3
// "NeighborMax" pass, this lets blur travel further than a single tile, and only dilates in the
// direction that something moves. Unreal Engine 5 does the same.
// -------------------------------------------------------------------------------------------------

/// How far, in pixels, a velocity's blur must stray from the line of the dominant velocity for
/// samples along that line to miss it.
const CROSS_MIN_OFFSET: f32 = 8.0;

struct ScatterOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) velocity: vec2<f32>,
    @location(1) @interpolate(flat) curvature: f32,
    /// The center of the source tile, in tiles.
    @location(2) @interpolate(flat) source: vec2<f32>,
}

/// Draws six vertices (two triangles) per tile.
@vertex
fn scatter_vertex(@builtin(vertex_index) vertex_index: u32) -> ScatterOutput {
    let tile_count = vec2<u32>(textureDimensions(tile_max_velocity));
    let tile_index = vertex_index / 6u;
    let tile = vec2(tile_index % tile_count.x, tile_index / tile_count.x);
    let tile_data = textureLoad(tile_max_velocity, tile, 0);
    let velocity = tile_data.xy;

    var out: ScatterOutput;
    out.velocity = velocity;
    out.curvature = tile_data.w;
    out.source = vec2<f32>(tile) + 0.5;

    let speed = length(velocity);
    if speed < MIN_BLUR_RADIUS {
        // A degenerate triangle. The target is cleared to zero velocity.
        out.position = vec4(2.0, 2.0, 0.0, 1.0);
        return out;
    }

    // The blur is symmetric, so the tile is swept by `±velocity`. The quad is padded so that every
    // tile that the swept area touches has its center covered, as there is no conservative
    // rasterization. And by one more tile, because near a border, the gather sometimes reads the
    // neighboring tile instead (`jittered_tile`).
    let axis = velocity / speed;
    let padding = abs(axis.x) + abs(axis.y) + 1.0;
    let extent = vec2(speed / f32(TILE_SIZE) + padding, padding);

    var corners = array<vec2<f32>, 6>(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    let corner = corners[vertex_index % 6u] * extent;
    let position = out.source + axis * corner.x + perpendicular(axis) * corner.y;
    let uv = position / vec2<f32>(tile_count);

    // Any monotonic mapping of speed into (0, 1) works.
    let depth = speed / (speed + 1.0);
    out.position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return out;
}

/// The velocity that a scattered tile carries to the tile it covers.
fn scattered_velocity(in: ScatterOutput) -> vec3<f32> {
    return velocity_at(in.velocity, in.curvature, (in.position.xy - in.source) * f32(TILE_SIZE));
}

@fragment
fn scatter_fragment(in: ScatterOutput) -> @location(0) vec4<f32> {
    return vec4(scattered_velocity(in), 1.0);
}

/// Keeps the largest velocity that samples along the dominant one would miss, because its blur
/// strays from that line. Pixels that are static or move along that line sample along it too.
@fragment
fn cross_scatter_fragment(in: ScatterOutput) -> @location(0) vec4<f32> {
    let velocity = scattered_velocity(in);
    let dominant = textureLoad(neighbor_max_velocity, vec2<i32>(in.position.xy), 0).xy;
    let dominant_length = length(dominant);
    let offset = abs(cross_2d(dominant, velocity.xy)) / max(dominant_length, 1e-6);
    if dominant_length >= MIN_BLUR_RADIUS && offset < CROSS_MIN_OFFSET {
        discard;
    }
    return vec4(velocity, 1.0);
}

// -------------------------------------------------------------------------------------------------
// Copies the pixels that are blurred at quarter resolution, and their `prepared` data, to small
// textures for the gather and smoothing to read.
//
// Most of the cost of those passes is reading memory. Few samples of a blur are close together, so
// in full resolution textures nearly every one has to fetch a different part of them, and blurring
// fewer pixels hardly helps.
// -------------------------------------------------------------------------------------------------

struct SmallCopies {
    @location(0) color: vec4<f32>,
    @location(1) prepared: vec4<f32>,
}

@fragment
fn shrink(@builtin(position) position: vec4<f32>) -> SmallCopies {
    let p = block_pixel(vec2<i32>(position.xy));
    return SmallCopies(scene_color(p), textureLoad(prepared, p, 0));
}

// -------------------------------------------------------------------------------------------------
// The reconstruction filter. For each pixel, it samples along two directions: that of the dominant
// velocity, which finds things that blur over the pixel, and the pixel's own, which finds what its
// blur uncovers. Where those are the same, the first is that of something that crosses them
// instead, if there is any. Samples in front whose path passes over the pixel form a foreground
// layer. The rest form a background layer, and the two are mixed by how much the foreground
// covers.
//
// Based on:
// - Guertin, McGuire and Nowrouzezahrai, "A Fast and Stable Feature-Aware Motion Blur Filter" (HPG
//   2014), and the filter it builds on:
// - McGuire et al., "A Reconstruction Filter for Plausible Motion Blur" (I3D 2012).
// - Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare" (SIGGRAPH 2014).
// -------------------------------------------------------------------------------------------------

/// How much faster than `MIN_BLUR_RADIUS`, in pixels, a pixel must be for its own velocity to fully
/// set its second sampling direction.
const CENTER_DIRECTION_THRESHOLD: f32 = 1.5;
/// A path that misses the pixel by up to this many pixels passes over it. When the pixels that it
/// can start from are farther apart than that, by up to half of their spacing, or edges would fray.
const HIT_MISS: f32 = max(1.0, 0.5 * f32(SOURCE_SPACING));
/// A path that misses the pixel by this many pixels does not pass over it at all.
const MAX_MISS: f32 = 2.0 * HIT_MISS;
/// The most that a sample counts for passing over the pixel faster than the samples are spread.
/// More would let a single sample stand out as noise.
const MAX_DENSITY: f32 = 4.0;
/// The sine of the smallest angle at which something crosses the dominant velocity. A fast
/// background that turns a little counts as crossing itself otherwise (see `CROSS_MIN_OFFSET`).
const MIN_CROSSING: f32 = 0.1;
/// A tile moves uniformly when its slowest pixel moves at least this fraction of the dominant
/// speed, and its fastest pixel in nearly the same direction.
const UNIFORM_SPEED_RATIO: f32 = 0.9;
const UNIFORM_MIN_COS: f32 = 0.98;

/// Whether a blur of radius `radius` reaches distance `t`, with a one pixel transition so that
/// the edge of the blur is antialiased (Jimenez 2014).
fn reaches(t: f32, radius: f32) -> f32 {
    return clamp(radius - t + 1.0, 0.0, 1.0);
}

/// Picks the neighborhood tile for a pixel. Near a tile border, the tile across that border is
/// chosen with a probability that grows as the border gets closer. This trades the blocky
/// discontinuities between tiles for noise (Guertin et al. 2014, section 4.2).
fn jittered_tile(coords: vec2<i32>, noise: f32) -> vec2<i32> {
    let tile_count = vec2<i32>(textureDimensions(neighbor_max_velocity));
    let tile_position = (vec2<f32>(coords) + 0.5) / f32(TILE_SIZE);
    var tile = vec2<i32>(floor(tile_position));
    let in_tile = fract(tile_position);
    let border_distance = min(in_tile, 1.0 - in_tile);
    // Selected as floats: GLSL ES 3.0 (WebGL2) has no component-wise select of integer vectors.
    let toward_border = vec2<i32>(select(vec2(-1.0), vec2(1.0), in_tile > vec2(0.5)));

    let horizontal = border_distance.x < border_distance.y;
    let nearest_border = select(border_distance.y, border_distance.x, horizontal);
    let probability = 0.5 - nearest_border;
    if noise < probability {
        tile += select(vec2(0, toward_border.y), vec2(toward_border.x, 0), horizontal);
    }
    return clamp(tile, vec2(0), tile_count - 1);
}

/// Whether the tiles along the segment `p ± v_max` move uniformly with `v_max`.
fn uniform_motion_along(p: vec2<i32>, v_max: vec2<f32>, v_max_length: f32) -> bool {
    let tile_count = vec2<i32>(textureDimensions(tile_max_velocity));
    // Steps of at most one tile, which can only miss a tile that the segment cuts a corner of.
    let steps = i32(ceil(v_max_length / f32(TILE_SIZE)));
    for (var i = -steps; i <= steps; i++) {
        let position = vec2<f32>(p) + v_max * (f32(i) / f32(steps));
        let tile = clamp(vec2<i32>(floor(position / f32(TILE_SIZE))), vec2(0), tile_count - 1);
        let tile_data = textureLoad(tile_max_velocity, tile, 0);
        if tile_data.z < UNIFORM_SPEED_RATIO * v_max_length
            || dot(tile_data.xy, v_max) < UNIFORM_MIN_COS * length(tile_data.xy) * v_max_length {
            return false;
        }
    }
    return true;
}

/// The blur where everything that the samples can reach moves alike: neither depth nor velocity
/// changes the result there, so it is a plain average.
fn uniform_blur(
    p: vec2<i32>,
    center_color: vec4<f32>,
    neighborhood: vec3<f32>,
    sample_count: u32,
    noise: f32,
) -> vec4<f32> {
    let radius = length(neighborhood.xy);
    let direction = neighborhood.xy / radius;
    var sum = center_color;
    for (var i = 0u; i < sample_count; i++) {
        let t = mix(-1.0, 1.0, (f32(i) + noise) / f32(sample_count));
        let offset = along_path(direction, t * radius, neighborhood.z);
        sum += source_color(source_pixel(p + vec2<i32>(round(offset))));
    }
    return sum / (f32(sample_count) + 1.0);
}

/// Interleaved gradient noise (Jimenez 2014): a cheap per-pixel value in [0, 1) whose 3x3
/// neighborhoods are well distributed.
fn interleaved_gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

/// The fraction of `multiplier * frame / 2^32`: an additive recurrence, which cycles through well
/// spread values over time. In wrapping integers, so that it stays exact for any frame count.
fn frame_offset(multiplier: u32) -> f32 {
    return f32((view.frame_count * multiplier) >> 8u) * (1.0 / 16777216.0);
}

/// Noise in [0, 1) that picks a tile (see `jittered_tile`).
fn tile_noise(p: vec2<f32>) -> f32 {
    // 2^32 times the fraction of the square root of 2.
    return fract(interleaved_gradient_noise(p) + frame_offset(1779033704u));
}

/// Noise in [0, 1) that jitters the samples along the blur.
///
/// The smoothing averages a line of pixels along `direction`, and no single pattern is evenly
/// spread along every line, so one of three is picked by direction. They also vary across the blur,
/// to avoid stripes.
fn sample_noise(p: vec2<f32>, direction: vec2<f32>) -> f32 {
    let d = abs(direction);
    let slope = min(d.x, d.y) / max(max(d.x, d.y), 1e-6);
    let side = select(-1.0, 1.0, direction.x * direction.y > 0.0);
    // By the golden ratio (0.618) from pixel to pixel along the rows or columns, and likewise along
    // the diagonal (0.5 + 0.118).
    let straight = select(vec2(0.5, 0.618034), vec2(0.618034, 0.5), d.x > d.y);
    let diagonal = vec2(0.5, 0.118034 * side);
    // Halfway between those, neither is even. This was found by a search for the most even pattern.
    let between = vec2(0.22, 0.22 * side);
    // Split at 11.25 and 33.75 degrees.
    let step = select(select(diagonal, between, slope < 0.668), straight, slope < 0.199);
    // 2^32 / golden ratio.
    return fract(dot(p, step) + frame_offset(2654435769u));
}

/// The point `distance` pixels (signed) along an arc that starts out along `direction` and turns by
/// `curvature` radians per pixel.
fn along_path(direction: vec2<f32>, distance: f32, curvature: f32) -> vec2<f32> {
    let angle = curvature * distance;
    if abs(angle) < 1e-3 {
        // The parabola that the arc tends to, without dividing by the curvature.
        let bend = 0.5 * curvature * distance * distance;
        return direction * distance + perpendicular(direction) * bend;
    }
    return (direction * sin(angle) + perpendicular(direction) * (1.0 - cos(angle))) / curvature;
}

/// The direction (xy) and curvature (z) of the path of a pixel of `prepared`.
fn sample_path(data: vec4<f32>) -> vec3<f32> {
    var curvature = 0.0;
    @if(CURVED_MOTION) {
        curvature = data.w;
    }
    return vec3(data.xy / max(length(data.xy), 1e-6), curvature);
}

/// How far `q` is, in pixels, from the path through the origin that starts out along `path.xy` and
/// turns by `path.z` radians per pixel, negative on the side of `perpendicular(path.xy)`. That path
/// is a circle of radius `r = 1 / curvature` around `c = r * perpendicular(direction)`, so this is
/// `|q - c| - r` (negated where the curvature is negative), written as `(|q|^2 - 2 dot(q, c)) / (|q
/// - c| + r)` and scaled by the curvature, which holds down to a straight line.
fn arc_miss(path: vec3<f32>, q: vec2<f32>) -> f32 {
    let side = perpendicular(path.xy);
    return (path.z * dot(q, q) - 2.0 * dot(q, side)) / (length(path.z * q - side) + 1.0);
}

/// Something that may be blurred over a pixel: where it is, its `prepared` data, and how far its
/// path misses the pixel (see `arc_miss`).
struct Passing {
    coords: vec2<i32>,
    data: vec4<f32>,
    miss: f32,
}

/// Moves sideways from a point whose path misses pixel `p`, by as much as it misses, to a point
/// whose path should pass over it.
fn move_onto_path(from_point: Passing, p: vec2<i32>) -> Passing {
    let direction = sample_path(from_point.data).xy;
    let sideways = vec2<i32>(round(perpendicular(direction) * from_point.miss));
    var to: Passing;
    to.coords = source_pixel(from_point.coords - sideways);
    to.data = source_prepared(to.coords);
    // Something static there is not what moves over the pixel. Right beside the pixel it would
    // count as the surface the pixel is on, and leave a seam around the object's outline.
    let moving = length(to.data.xy) >= MIN_BLUR_RADIUS;
    to.miss = select(MAX_MISS, arc_miss(sample_path(to.data), vec2<f32>(p - to.coords)), moving);
    return to;
}

/// Whether moving again could help: the path still misses, and there is a path to follow.
fn still_misses(point: Passing) -> bool {
    return abs(point.miss) > HIT_MISS && length(point.data.xy) >= MIN_BLUR_RADIUS;
}

/// The point at or near a sample whose blur may pass over pixel `p`.
///
/// Weighting by how well the sample's velocity aligns with the sampling direction (Guertin et al.
/// 2014) smears bright objects sideways, so this measures how far the sample's path misses the
/// pixel. Motion varies across something turning, so a sample that misses is moved sideways to a
/// point that might not. Accepting near misses instead would put a fringe around the object.
fn find_passing(
    sample_coords: vec2<i32>,
    sample_data: vec4<f32>,
    can_reach: bool,
    p: vec2<i32>,
    center_static: bool,
) -> Passing {
    let miss = arc_miss(sample_path(sample_data), vec2<f32>(p - sample_coords));
    var passing = Passing(sample_coords, sample_data, miss);
    if still_misses(passing) && can_reach {
        passing = move_onto_path(passing, p);
        // Tumbling things need more moves, to not leave notches in the edge of the blur where it
        // fades out over a static background. Nested, because a loop here slows down every pixel.
        // Without curves, more moves only lead farther astray.
        @if(CURVED_MOTION) {
            if center_static && still_misses(passing) {
                passing = move_onto_path(passing, p);
                if still_misses(passing) {
                    passing = move_onto_path(passing, p);
                }
            }
        }
    }
    return passing;
}

/// The integral of `1 / max(|x|, width)^2` from 0 to `x`.
fn nearness_integral(x: f32, width: f32) -> f32 {
    let d = abs(x);
    return sign(x) * select(2.0 / width - 1.0 / max(d, width), d / (width * width), d < width);
}

/// How near to the pixel something at `distance` is, as the inverse square of the distance,
/// averaged over its motion by `radius` to both sides. Without that, something static would count
/// for more than what passes right over the pixel. A sample stands for everything within `width` of
/// it.
fn mean_nearness(distance: f32, radius: f32, width: f32) -> f32 {
    let ahead = nearness_integral(distance + radius, width);
    let behind = nearness_integral(distance - radius, width);
    return (ahead - behind) / (2.0 * radius);
}

/// How far the smoothing can spread the blur of a moving pixel, as a fraction of its window, given
/// the `speed` of what is blurred over it, relative to the speed that the window is for.
///
/// Something slow in front of a fast background has a short blur, but the pixels that it blurs over
/// belong to the background. Smoothed as far as the background's blur, it would grow, which shows
/// when it is bright: even a trace of it can outshine everything else. So this goes by its share of
/// the light, not of the area. Where that is small, limiting the smoothing would only leave noise.
fn foreground_reach(
    speed: f32,
    coverage: f32,
    foreground_color: vec3<f32>,
    color: vec3<f32>,
) -> f32 {
    let luma = vec3(0.2126, 0.7152, 0.0722);
    let light = saturate(coverage * dot(foreground_color, luma) / max(dot(color, luma), 1e-6));
    return mix(1.0, saturate(speed), light);
}

/// The output of the pass. Below full resolution, alpha tells the smoothing about what is blurred
/// over the pixel. On a static pixel, it is how much of the pixel that covers, which separates it
/// from the pixel's own color. On a moving one, it is how far that can be smoothed (see
/// `foreground_reach`). That leaves no room for the color's own alpha, so cameras with a
/// transparent clear color use full resolution.
fn gathered(color: vec4<f32>, smoothing_data: f32) -> vec4<f32> {
    @if(HALF_RESOLUTION || QUARTER_RESOLUTION) {
        return vec4(color.rgb, smoothing_data);
    }
    return color;
}

/// A direction to sample along, and how far.
struct Sampling {
    direction: vec2<f32>,
    extent: f32,
    curvature: f32,
}

/// The second sampling direction (Guertin et al. 2014, section 4.1): the pixel's own velocity, or
/// for a nearly static pixel, the largest one nearby that crosses the dominant velocity.
fn center_sampling(
    center: vec4<f32>,
    center_moving: f32,
    neighborhood: vec3<f32>,
    across: vec3<f32>,
) -> Sampling {
    let v_max_length = length(neighborhood.xy);
    let across_length = length(across.xy);
    let has_across = across_length >= MIN_BLUR_RADIUS;
    let center_length = max(length(center.xy), MIN_BLUR_RADIUS);

    // For a static pixel.
    let nearby = select(neighborhood, across, has_across);
    let nearby_length = select(v_max_length, across_length, has_across);
    var direction = nearby.xy / nearby_length;
    var curvature = nearby.z;
    // Point it the way the center moves, so that mixing the two does not cancel out.
    if dot(direction, center.xy) < 0.0 {
        direction = -direction;
        curvature = -curvature;
    }
    @if(CURVED_MOTION) {
        curvature = select(curvature, center.w, center_moving > 0.5);
    }

    var sampling: Sampling;
    sampling.direction = normalize(mix(direction, center.xy / center_length, center_moving));
    sampling.curvature = curvature;
    // A moving pixel's samples cover its own blur: spread over a much faster neighbor's, few would
    // land within its reach.
    sampling.extent = mix(nearby_length, min(center_length, v_max_length), center_moving);
    return sampling;
}

/// Whether `across` crosses `v_max` at more than `MIN_CROSSING`. Most of a moving background has
/// nothing crossing it, so this comes before anything else is worked out for `samples_across`.
fn crosses(v_max: vec2<f32>, across: vec2<f32>) -> bool {
    let area = cross_2d(v_max, across);
    return area * area
        > MIN_CROSSING * MIN_CROSSING * dot(v_max, v_max) * dot(across, across);
}

/// How much both directions sample alike (see `gather`).
fn same_sampling(dominant: Sampling, own: Sampling) -> f32 {
    return smoothstep(0.95, 1.0, abs(dot(dominant.direction, own.direction)))
        * smoothstep(0.5, 1.0, own.extent / dominant.extent);
}

/// Whether to sample along `across`, the largest velocity nearby that crosses the dominant one,
/// instead of along the dominant one.
///
/// Where a fast background shows, its velocity is both the dominant one and the pixel's own.
/// Sampling along it twice would miss the blur of anything slower that moves another way, which
/// would end at its silhouette as if it stood still. The pixel's own path is the one to keep: its
/// curvature is exact, while the dominant one's is that of a whole tile.
///
/// `noise` dithers between the two, so that there is no seam where this changes.
fn samples_across(
    dominant: Sampling,
    own: Sampling,
    across: vec3<f32>,
    center_moving: f32,
    noise: f32,
) -> bool {
    let across_length = length(across.xy);
    if across_length < MIN_BLUR_RADIUS {
        return false;
    }
    let angle = abs(cross_2d(own.direction, across.xy)) / across_length;
    let crossing = smoothstep(MIN_CROSSING, 3.0 * MIN_CROSSING, angle);
    return noise < same_sampling(dominant, own) * center_moving * crossing;
}

@fragment
fn gather(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    var p = vec2<i32>(position.xy);
    var outside = !in_viewport(p);
    @if(HALF_RESOLUTION || QUARTER_RESOLUTION) {
        outside = !block_near_viewport(p);
        p = block_pixel(p);
    }
    let center_color = source_color(p);
    if outside {
        return gathered(center_color, 0.0);
    }

    // Below full resolution, index the noise by the blurred pixel: skipping texels would lose how
    // evenly it is spread.
    let tile_jitter = tile_noise(floor(position.xy));
    let tile = jittered_tile(p, tile_jitter);
    let neighborhood = tile_velocity_at(textureLoad(neighbor_max_velocity, tile, 0), tile, p);
    let v_max = neighborhood.xy;
    let v_max_length = length(v_max);
    if v_max_length < MIN_BLUR_RADIUS {
        return gathered(center_color, 0.0);
    }

    var sample_count = gather_sample_count(v_max_length);
    let center = source_prepared(p);
    let smoothing = smoothing_path(center, v_max, v_max_length, neighborhood.z, f32(sample_count));
    let noise = sample_noise(floor(position.xy), smoothing.direction);
    // The blur radius whose samples are a stratum apart.
    let smoothing_speed = max(0.25 * smoothing.stratum * f32(sample_count), 1e-6);

    let across_tile = textureLoad(cross_neighbor_max_velocity, tile, 0);
    if !crosses(v_max, across_tile.xy) && uniform_motion_along(p, v_max, v_max_length) {
        @if(QUARTER_RESOLUTION) {
            // See `background_color` below. A slow camera moves the whole screen like this.
            let detail = static_weight(v_max);
            if detail == 1.0 {
                return gathered(center_color, 0.0);
            }
            let blur = uniform_blur(p, center_color, neighborhood, sample_count, noise);
            return gathered(mix(blur, center_color, detail), 1.0 - detail);
        }
        return gathered(uniform_blur(p, center_color, neighborhood, sample_count, noise), 1.0);
    }

    let center_length = max(length(center.xy), MIN_BLUR_RADIUS);
    let center_moving = saturate((center_length - MIN_BLUR_RADIUS) / CENTER_DIRECTION_THRESHOLD);
    let across = tile_velocity_at(across_tile, tile, p);
    let own = center_sampling(center, center_moving, neighborhood, across);
    var dominant = Sampling(v_max / v_max_length, v_max_length, neighborhood.z);
    let sample_across = samples_across(dominant, own, across, center_moving, tile_jitter);
    if sample_across {
        let across_length = length(across.xy);
        dominant = Sampling(across.xy / across_length, across_length, across.z);
    }

    let center_static = center_moving < 0.5;
    // Noise shows most where blur fades out over a static background, so take twice the samples
    // there. The smoothing still spans the intervals of the usual count.
    if center_static {
        sample_count *= 2u;
    }
    // Each direction's samples are stratified: one at a random offset in each of `strata` equal
    // intervals. That treats both sides of the pixel alike, so the blur fades evenly across a
    // silhouette. The two directions are half an interval apart, so where they are the same,
    // together they are evenly spaced samples of twice as many intervals.
    let strata = 0.5 * f32(sample_count);
    let offsets = vec2(noise, fract(noise + 0.5));

    let center_path = sample_path(center);

    // The foreground layer is the samples in front whose blur passes over the pixel, and covers it
    // by the fraction that do (Jimenez 2014). The rest is the background layer, normalized
    // separately: normalizing both together makes silhouettes jump.
    var foreground_sum = vec4(0.0);
    var foreground_weight = 0.0;
    // Along the smoothing path.
    var foreground_speed = 0.0;
    // Along the dominant direction (x) and the center's (y).
    var foreground_coverage = vec2(0.0);
    // The center only fills in when no sample reaches the pixel. As a full sample, it would make a
    // moving object stronger inside its silhouette than outside.
    var background_sum = center_color * 1e-3;
    var background_weight = 1e-3;
    // What is hidden behind the center is filled in from beside it. Weighted by the inverse square
    // of the distance, the samples beyond an edge at distance `d` add up to `1 / d`, which
    // interpolates linearly between the edges on both sides. This only sets its color, not how much
    // shows through.
    var hidden_sum = vec4(0.0);
    var hidden_nearness = 0.0;
    var hidden_weight = 0.0;

    for (var i = 0u; i < sample_count; i++) {
        // Alternate between the dominant direction and the center's.
        let along_center = (i & 1u) == 1u;
        let t = mix(-1.0, 1.0, (f32(i / 2u) + select(offsets.x, offsets.y, along_center)) / strata);
        let direction = select(dominant.direction, own.direction, along_center);
        let extent = select(dominant.extent, own.extent, along_center);
        let curvature = select(dominant.curvature, own.curvature, along_center);
        let sample_distance = abs(t) * extent;
        let offset = along_path(direction, t * extent, curvature);
        let sample_coords = source_pixel(p + vec2<i32>(round(offset)));
        let sample_data = source_prepared(sample_coords);
        let sample_length = max(length(sample_data.xy), MIN_BLUR_RADIUS);
        let sample_color = source_color(sample_coords);

        let can_reach = sample_distance <= sample_length + 1.0;
        let passing = find_passing(sample_coords, sample_data, can_reach, p, center_static);
        var passing_color = sample_color;
        var passing_distance = sample_distance;
        if any(passing.coords != sample_coords) {
            passing_color = source_color(passing.coords);
            passing_distance = length(vec2<f32>(p - passing.coords));
        }
        let passing_length = max(length(passing.data.xy), MIN_BLUR_RADIUS);

        // A point covers each pixel for `1 / (2 passing_length)` of the exposure, while samples are
        // spread over `2 extent`, so weight by their ratio. Static samples keep
        // a weight of one: they are the surface beside the pixel.
        let passing_moving = saturate(passing_length - MIN_BLUR_RADIUS);
        let density = mix(1.0, min(extent / passing_length, MAX_DENSITY), passing_moving);
        let hits = saturate((MAX_MISS - abs(passing.miss)) / HIT_MISS);
        let passes = reaches(passing_distance, passing_length) * hits * density;
        // At the same depth, a sample is half in front and half behind. That is the center's own
        // surface, so its half in front belongs to the background layer. As coverage, it would
        // dilute what is really in front.
        let in_front = depth_in_front(center.z, passing.data.z);
        let half_in_front = min(in_front, 1.0 - in_front);
        let front = (in_front - half_in_front) * passes;
        // Off the center's own path, the sample was moved sideways onto it, right to the center,
        // whose sharp color would show through the blur.
        let on_own_surface = along_center || !sample_across;
        let beside = select(0.0, half_in_front * passes * center_moving, on_own_surface);

        // A sample behind shows through only where the center's own path crosses it: something
        // spinning does not uncover what is behind it.
        let is_behind = 1.0 - depth_in_front(center.z, sample_data.z);
        let center_miss = abs(arc_miss(center_path, vec2<f32>(sample_coords - p)));
        let uncovers = saturate(2.0 - center_miss / (1.0 + 0.1 * sample_distance));
        let on_center_path = mix(1.0, uncovers, center_moving);
        let alignment = abs(dot(own.direction, direction)) * center_moving;
        let shows_behind =
            is_behind * reaches(sample_distance, center_length) * alignment * on_center_path;
        // Samples at the same depth hide nothing. And the center only uncovers what it moves
        // relative to. Squared, because the sides of something that spins also move a little
        // relative to each other.
        let relative = sample_data.xy - center.xy;
        let uncovered = saturate(dot(relative, relative) / (center_length * center_length));
        let hidden = shows_behind * saturate(2.0 - 1.0 / max(is_behind, 0.5)) * uncovered;
        let spacing = max(extent / strata, 1.0);
        let nearness = hidden * mean_nearness(sample_distance, sample_length, spacing);

        foreground_sum += passing_color * front;
        foreground_weight += front;
        foreground_speed += front * abs(dot(passing.data.xy, smoothing.direction));
        foreground_coverage += select(vec2(front, 0.0), vec2(0.0, front), along_center);
        hidden_sum += sample_color * nearness;
        hidden_nearness += nearness;
        hidden_weight += hidden;
        background_sum += sample_color * (shows_behind - hidden) + passing_color * beside;
        background_weight += shows_behind - hidden + beside;
    }
    background_sum += hidden_sum * (hidden_weight / max(hidden_nearness, 1e-12));
    background_weight += hidden_weight;

    // Something is only found along the direction that it moves in, so take the larger coverage:
    // averaging would halve it outside silhouettes. Where both directions sample alike, average
    // them instead, for less noise.
    let same_samples = same_sampling(dominant, own);
    let coverage = min(mix(
        max(foreground_coverage.x, foreground_coverage.y),
        0.5 * (foreground_coverage.x + foreground_coverage.y),
        same_samples,
    ) / strata, 1.0);
    let foreground_color = foreground_sum / max(foreground_weight, 1e-6);
    var background_color = background_sum / background_weight;
    @if(QUARTER_RESOLUTION) {
        // The upsampling shows slow pixels in full detail. Leaving their own blur in here would add
        // it to that, as if it was something else passing over them.
        background_color = mix(background_color, center_color, static_weight(center.xy));
    }
    let color = mix(background_color, foreground_color, coverage);
    @if(HALF_RESOLUTION || QUARTER_RESOLUTION) {
        let speed = foreground_speed / max(foreground_weight, 1e-6) / smoothing_speed;
        let reach = foreground_reach(speed, coverage, foreground_color.rgb, color.rgb);
        return gathered(color, mix(reach, coverage, static_weight(center.xy)));
    }
    return color;
}

// -------------------------------------------------------------------------------------------------
// Smooths the noise that the gather pass leaves. It jitters its samples by up to one stratum along
// the blur, so averaging neighbors over a stratum integrates the blur between the samples.
// -------------------------------------------------------------------------------------------------

/// The most taps on each side of the center. It takes many to average out a small bright object
/// that only some of the gather's samples hit.
const FULL_TAPS: i32 = 8;
/// The same below full resolution, where the taps are a blurred pixel apart: enough for the longest
/// blurs.
const LOW_TAPS: i32 = 16;

/// Samples closer together than this, in pixels, leave no noise to smooth.
const MIN_STRATUM: f32 = 1.5;
/// The least that blur is smoothed, in pixels: below full resolution, the grid of the blurred
/// pixels would show otherwise.
const MIN_REACH: f32 = f32(RES_SCALE);

/// The blur added over a static neighbor (its color `blurred` against its own `sharp` color),
/// carried over to a static pixel of color `center`. Darkening is carried over as the fraction of
/// the neighbor's color that was replaced: subtracting a bright neighbor's loss from a dim pixel
/// would push it below black.
fn added_blur(blurred: vec4<f32>, sharp: vec4<f32>, center: vec4<f32>) -> vec4<f32> {
    let difference = blurred - sharp;
    let replaced = saturate(-difference / max(sharp, vec4(1e-4)));
    return select(difference, -replaced * center, difference < vec4(0.0));
}

/// How much a tap tells about the blur added over a static center: only taps that do not move
/// themselves. Taps on other surfaces count too: leaving them out on a wall seen at a grazing angle
/// would smooth one end of a streak but not the other.
fn added_tap_weight(tap_velocity: vec2<f32>, stratum: f32) -> f32 {
    return saturate(1.0 - (length(tap_velocity) - MIN_BLUR_RADIUS) / stratum);
}

/// How far the blur at a pixel can be smoothed to each side along `direction`, in pixels, given the
/// velocity there: as many strata of its own blur as the window spans of the path's, since farther
/// would blur it a second time.
fn smoothing_reach(velocity: vec2<f32>, direction: vec2<f32>, reach_per_radius: f32) -> f32 {
    return abs(dot(velocity, direction)) * reach_per_radius + MIN_REACH;
}

/// How much a tap `distance` pixels away counts, given the `smoothing_reach` at the center and at
/// the tap. Silhouettes are smoothed across too, because the gather already blends both sides. On
/// the same surface, the blur is smoothed as far as the larger reach. Across an edge, only as far
/// as the surface in front does: its blur spreads over what is behind it.
fn smoothing_weight(
    center_reach: f32,
    tap_reach: f32,
    center_depth: f32,
    tap_depth: f32,
    distance: f32,
) -> f32 {
    let tap_in_front = depth_in_front(center_depth, tap_depth);
    let front_reach = mix(center_reach, tap_reach, tap_in_front);
    let across_edge = abs(2.0 * tap_in_front - 1.0);
    return saturate(mix(max(center_reach, tap_reach), front_reach, across_edge) - distance);
}

/// The two points `distance` pixels ahead (xy) and behind (zw) along a `smoothing_path`, relative
/// to its pixel. A stratum is a small part of the blur, over which the arc is close to a parabola.
fn smoothing_offsets(path: SmoothingPath, distance: f32) -> vec4<i32> {
    let along = path.direction * distance;
    let bend = perpendicular(path.direction) * (0.5 * path.curvature * distance * distance);
    return vec4<i32>(round(vec4(bend + along, bend - along)));
}

/// Smooths the full resolution blur.
@fragment
fn smooth_full(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy);
    let center_color = scene_color(p);
    let tile = neighborhood_tile(p);
    let tile_data = textureLoad(neighbor_max_velocity, tile, 0);
    if length(tile_data.xy) < MIN_BLUR_RADIUS || !in_viewport(p) {
        return center_color;
    }

    let center = textureLoad(prepared, p, 0);
    let dominant = tile_velocity_at(tile_data, tile, p);
    let v_max_length = length(dominant.xy);
    let sample_count = f32(gather_sample_count(v_max_length));
    let path = smoothing_path(center, dominant.xy, v_max_length, dominant.z, sample_count);
    if path.stratum < MIN_STRATUM {
        return textureLoad(blur_texture, p, 0);
    }
    var blurred = vec4(0.0);
    var blurred_weight = 0.0;
    // From static neighbors only: subtracting the sharp color of a moving neighbor (a bright
    // projectile) would leave a dark gap around it.
    var added = vec4(0.0);
    var added_weight = 0.0;
    // The window spans a stratum to each side, twice as far as in `smooth_low`. It fades to half,
    // so that windows a stratum apart still add up evenly, which is what cancels the noise.
    let reach_per_radius = 4.0 / sample_count;
    let center_reach = smoothing_reach(center.xy, path.direction, reach_per_radius);
    let taps = clamp(i32(path.stratum / 3.0), 2, FULL_TAPS);
    for (var i = 0; i <= taps; i++) {
        let t = f32(i) / f32(taps);
        // Taps come in mirrored pairs, but the center counts once. The ends count half, as in the
        // trapezoid rule.
        let window = (1.0 - t * 0.5) * select(1.0, 0.5, i == 0 || i == taps);
        let distance = t * path.stratum;
        let offsets = smoothing_offsets(path, distance);
        let plus = clamp_to_viewport(p + offsets.xy);
        let minus = clamp_to_viewport(p + offsets.zw);
        let blurred_plus = textureLoad(blur_texture, plus, 0);
        let blurred_minus = textureLoad(blur_texture, minus, 0);
        let prepared_plus = textureLoad(prepared, plus, 0);
        let prepared_minus = textureLoad(prepared, minus, 0);
        let plus_reach = smoothing_reach(prepared_plus.xy, path.direction, reach_per_radius);
        let plus_weight =
            smoothing_weight(center_reach, plus_reach, center.z, prepared_plus.z, distance);
        let minus_reach = smoothing_reach(prepared_minus.xy, path.direction, reach_per_radius);
        let minus_weight =
            smoothing_weight(center_reach, minus_reach, center.z, prepared_minus.z, distance);
        blurred += (blurred_plus * plus_weight + blurred_minus * minus_weight) * window;
        blurred_weight += (plus_weight + minus_weight) * window;
        // A pair counts only as much as its weaker tap, so that the window stays centered at a
        // silhouette: averaging only the taps on the outer side, where the blur fades, would make
        // it fainter right next to the object.
        let pair_weight = window * min(
            added_tap_weight(prepared_plus.xy, path.stratum),
            added_tap_weight(prepared_minus.xy, path.stratum),
        );
        added += (added_blur(blurred_plus, scene_color(plus), center_color)
            + added_blur(blurred_minus, scene_color(minus), center_color)) * pair_weight;
        added_weight += 2.0 * pair_weight;
    }
    let color = mix(
        blurred / blurred_weight,
        center_color + added / max(added_weight, 1e-6),
        static_weight(center.xy),
    );
    return vec4(max(color.rgb, vec3(0.0)), saturate(color.a));
}

/// The finished blur below full resolution. A moving pixel shows `blurred`. A static one keeps its
/// own full resolution detail under `layer`, which is what is blurred over it.
struct SmoothedBlur {
    /// The blurred color, and in alpha how much `layer` is known: not inside something moving.
    @location(0) blurred: vec4<f32>,
    /// Color, premultiplied by coverage in alpha, and both by how much they are known.
    @location(1) layer: vec4<f32>,
}

/// One tap of the smoothing below full resolution: the blurred color, the velocity and depth of the
/// surface there, and what is blurred over it if it is static, as color premultiplied by coverage
/// in alpha.
struct Tap {
    blurred: vec3<f32>,
    /// If the surface moves, how far what is blurred over it can be smoothed (see
    /// `foreground_reach`).
    foreground_reach: f32,
    velocity: vec2<f32>,
    depth: f32,
    layer: vec4<f32>,
    static_weight: f32,
}

/// What is blurred over a static pixel, from the gather's output there.
fn layer_from_blur(gathered: vec4<f32>, sharp: vec3<f32>) -> vec4<f32> {
    return vec4(max(gathered.rgb - (1.0 - gathered.a) * sharp, vec3(0.0)), gathered.a);
}

/// The smallest alpha of the four blurred pixels around `q`. Where only some of them have something
/// slow and bright in front, their interpolated color is still mostly its light, while their
/// interpolated reach would let that spread.
fn smallest_reach(q: vec2<i32>, blur_size: vec2<i32>) -> f32 {
    // Not `textureGather`, which WebGL2 does not have.
    let a = q / RES_SCALE;
    let b = min(a + 1, blur_size - 1);
    return min(
        min(textureLoad(blur_texture, a, 0).a, textureLoad(blur_texture, b, 0).a),
        min(
            textureLoad(blur_texture, vec2(a.x, b.y), 0).a,
            textureLoad(blur_texture, vec2(b.x, a.y), 0).a,
        ),
    );
}

/// How much to count a tap `distance` pixels away, given how far what is blurred over it can be
/// smoothed. Its surface's own speed says nothing about that (see `foreground_reach`). Not for taps
/// in front of the center: those are on what is blurred over the center, so their speed is its own.
fn foreground_tap_weight(tap: Tap, center_depth: f32, stratum: f32, distance: f32) -> f32 {
    // Half a stratum to each side, like the window.
    let reach = tap.foreground_reach * 0.5 * stratum + MIN_REACH;
    let behind = (1.0 - tap.static_weight) * not_in_front(center_depth, tap.depth);
    return mix(1.0, saturate(reach - distance), behind);
}

/// With `whole_texel`, reads the nearest blurred pixel instead of interpolating. A static center
/// needs that to tell surfaces apart (see `not_in_front`): halfway between two, the blur is a mix
/// of both. Something moving is blurred anyway, and there interpolating leaves less noise.
fn read_tap(position: vec2<i32>, whole_texel: bool, blur_size: vec2<i32>) -> Tap {
    let snapped = (position + RES_SCALE / 2) / RES_SCALE * RES_SCALE;
    let nearest = clamp_to_viewport(select(position, snapped, whole_texel));
    let q = min(nearest, (blur_size - 1) * RES_SCALE);
    let surface = source_prepared(q);
    let uv = (vec2<f32>(q) / f32(RES_SCALE) + 0.5) / vec2<f32>(blur_size);
    let gathered = textureSampleLevel(blur_texture, linear_sampler, uv, 0.0);
    var tap: Tap;
    tap.blurred = gathered.rgb;
    tap.foreground_reach = smallest_reach(q, blur_size);
    tap.velocity = surface.xy;
    tap.depth = surface.z;
    tap.layer = layer_from_blur(gathered, source_color(q).rgb);
    tap.static_weight = static_weight(surface.xy);
    return tap;
}

/// Smooths the blur below full resolution, at its own resolution.
@fragment
fn smooth_low(@builtin(position) position: vec4<f32>) -> SmoothedBlur {
    let blur_size = vec2<i32>(textureDimensions(blur_texture));
    let block = vec2<i32>(position.xy);
    let p = block_pixel(block);
    let gathered = textureLoad(blur_texture, block, 0);
    let tile = neighborhood_tile(p);
    let tile_data = textureLoad(neighbor_max_velocity, tile, 0);
    if length(tile_data.xy) < MIN_BLUR_RADIUS || !block_near_viewport(block) {
        return SmoothedBlur(vec4(gathered.rgb, 1.0), vec4(0.0));
    }

    let center = source_prepared(p);
    let center_static = static_weight(center.xy);
    let dominant = tile_velocity_at(tile_data, tile, p);
    let v_max_length = length(dominant.xy);
    let sample_count = f32(gather_sample_count(v_max_length));
    let path = smoothing_path(center, dominant.xy, v_max_length, dominant.z, sample_count);

    // The center tap. The others come in mirrored pairs.
    var blurred = gathered.rgb;
    var blurred_weight = 1.0;
    var layer = layer_from_blur(gathered, source_color(p).rgb) * center_static;
    var layer_weight = center_static;
    // The same without pairing the taps, for when no pair is static on both sides, as next to
    // something moving.
    var unpaired_layer = vec4(0.0);
    var unpaired_weight = 0.0;
    if path.stratum >= MIN_STRATUM {
        // Taps closer than the blurred pixels read the same ones, and taps farther apart skip some,
        // whose noise stays in the image as grain.
        let radius = max(0.5 * path.stratum, f32(RES_SCALE));
        // Half a stratum to each side, like `radius`.
        let reach_per_radius = 2.0 / sample_count;
        let center_reach = smoothing_reach(center.xy, path.direction, reach_per_radius);
        let taps = clamp(i32(ceil(radius / f32(RES_SCALE))), 1, LOW_TAPS);
        for (var i = 1; i <= taps; i++) {
            let distance = f32(i) / f32(taps) * radius;
            // Trapezoid rule: the two ends are one stratum apart, so they share a weight.
            let window = select(1.0, 0.5, i == taps);
            let offsets = smoothing_offsets(path, distance);
            // Not a loop over an array: dynamic indexing can move it to slow memory.
            let plus = read_tap(p + offsets.xy, center_static >= 0.5, blur_size);
            let minus = read_tap(p + offsets.zw, center_static >= 0.5, blur_size);
            let plus_reach = smoothing_reach(plus.velocity, path.direction, reach_per_radius);
            let plus_weight = window
                * smoothing_weight(center_reach, plus_reach, center.z, plus.depth, distance)
                * foreground_tap_weight(plus, center.z, path.stratum, distance);
            let minus_reach = smoothing_reach(minus.velocity, path.direction, reach_per_radius);
            let minus_weight = window
                * smoothing_weight(center_reach, minus_reach, center.z, minus.depth, distance)
                * foreground_tap_weight(minus, center.z, path.stratum, distance);
            blurred += plus.blurred * plus_weight + minus.blurred * minus_weight;
            blurred_weight += plus_weight + minus_weight;
            // A pair counts only as much as its weaker tap, so that the window stays centered at a
            // silhouette.
            let plus_static = plus.static_weight * not_in_front(center.z, plus.depth);
            let minus_static = minus.static_weight * not_in_front(center.z, minus.depth);
            let pair_weight = window * min(plus_static, minus_static);
            layer += (plus.layer + minus.layer) * pair_weight;
            layer_weight += 2.0 * pair_weight;
            unpaired_layer += (plus.layer * plus_static + minus.layer * minus_static) * window;
            unpaired_weight += (plus_static + minus_static) * window;
        }
    }
    if layer_weight < 1e-3 {
        layer = unpaired_layer;
        layer_weight = unpaired_weight;
    }
    let known = saturate(layer_weight);
    return SmoothedBlur(
        vec4(blurred / blurred_weight, known),
        layer * (known / max(layer_weight, 1e-6)),
    );
}

// -------------------------------------------------------------------------------------------------
// Fills in the full resolution image from the smoothed lower resolution blur (see
// `SmoothedBlur`).
// -------------------------------------------------------------------------------------------------

/// How much a blurred pixel counts when interpolating. At quarter resolution, brighter ones count
/// less: otherwise everything beside something much brighter than white would be white too, and
/// show the grid of the blurred pixels.
fn brightness_weight(color: vec3<f32>) -> f32 {
    @if(QUARTER_RESOLUTION) {
        return 1.0 / (1.0 + max(color.r, max(color.g, color.b)));
    }
    return 1.0;
}

/// Where full resolution pixel `p` is in the blur's textures. Blurred pixel `q` sits at full
/// resolution pixel `q * RES_SCALE`.
fn blur_uv(p: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(p) / f32(RES_SCALE) + 0.5) / vec2<f32>(textureDimensions(blur_texture));
}

/// The blurred color, interpolated like the bilinear filter does, but with `brightness_weight`.
@if(QUARTER_RESOLUTION)
fn weighted_blur(p: vec2<i32>) -> vec3<f32> {
    let blur_size = vec2<i32>(textureDimensions(blur_texture));
    let base = p / RES_SCALE;
    let f = vec2<f32>(p - base * RES_SCALE) / f32(RES_SCALE);
    var sum = vec3(0.0);
    var sum_weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2(i & 1, i >> 1u);
        let share = mix(1.0 - f, f, vec2<f32>(corner));
        let color = textureLoad(blur_texture, min(base + corner, blur_size - 1), 0).rgb;
        let weight = share.x * share.y * brightness_weight(color);
        sum += color * weight;
        sum_weight += weight;
    }
    return sum / sum_weight;
}

/// What is blurred over a static pixel: the smoothed layer, interpolated like the bilinear filter
/// does, but without the blurred pixels on something in front (see `not_in_front`).
fn layer_over(p: vec2<i32>, depth: f32) -> vec4<f32> {
    let blur_size = vec2<i32>(textureDimensions(smoothed_layer));
    let base = p / RES_SCALE;
    let f = vec2<f32>(p - base * RES_SCALE) / f32(RES_SCALE);
    var sum = vec4(0.0);
    var known = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2(i & 1, i >> 1u);
        let q = min(base + corner, blur_size - 1);
        let share = mix(1.0 - f, f, vec2<f32>(corner));
        let q_depth = textureLoad(prepared, block_pixel(q), 0).z;
        let layer = textureLoad(smoothed_layer, q, 0);
        // Never quite zero, for a pixel with something in front on all sides.
        let weight = share.x * share.y * (not_in_front(depth, q_depth) + 1e-3)
            * brightness_weight(layer.rgb);
        sum += layer * weight;
        known += textureLoad(blur_texture, q, 0).a * weight;
    }
    return sum / max(known, 1e-6);
}

@fragment
fn upsample(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy);
    let sharp = scene_color(p);
    let tile_data = textureLoad(neighbor_max_velocity, neighborhood_tile(p), 0);
    if length(tile_data.xy) < MIN_BLUR_RADIUS || !in_viewport(p) {
        return sharp;
    }
    var blurred = textureSampleLevel(blur_texture, linear_sampler, blur_uv(p), 0.0);
    let center = textureLoad(prepared, p, 0);
    var keep_detail = static_weight(center.xy);
    if blurred.a <= 1e-3 {
        keep_detail = 0.0;
    }
    var over = sharp.rgb;
    if keep_detail > 0.0 {
        // Most static and slow pixels have nothing blurred over them. This one read finds that out.
        let nearby = textureSampleLevel(smoothed_layer, linear_sampler, blur_uv(p), 0.0);
        if any(nearby != vec4(0.0)) {
            let layer = layer_over(p, center.z);
            over = sharp.rgb * (1.0 - layer.a) + layer.rgb;
        } else if keep_detail == 1.0 {
            return sharp;
        }
    }
    @if(QUARTER_RESOLUTION) {
        blurred = vec4(weighted_blur(p), blurred.a);
    }
    return vec4(max(mix(blurred.rgb, over, keep_detail), vec3(0.0)), sharp.a);
}
