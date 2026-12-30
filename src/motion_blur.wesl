import bevy_render::view::{View, frag_coord_to_uv, ndc_to_uv, uv_to_ndc};

// -------------------------------------------------------------------------------------------------
// The bindings of every motion blur pass, with indices that are unique across all passes so that
// each pipeline can use its own layout.
//
// Units, except in the prepass textures: motion is in pixels over a whole frame. A velocity is a
// blur radius in pixels: half of the distance traveled while the shutter is open. A curvature is
// in radians per pixel along the path, toward `perpendicular(velocity)`. Depths are encoded, see
// `DepthEncoding`.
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
// Not `texture_depth_2d`, because `textureLoad` can't read those on WebGL2.
@if(!MULTISAMPLED)
@group(0) @binding(4) var depth: texture_2d<f32>;

// `rgba16float` must match the `_FORMAT` constants in `pipeline.rs`.

/// For the top left pixel of each 2x2 block: its motion (xy), its depth (z), and its depth a frame
/// earlier (w), which is zero if unknown and negative where something in front hid it. Last frame's
/// in `history_fit`, and this frame's in `prepare`.
@group(0) @binding(15) var history: texture_2d<f32>;
@group(0) @binding(16) var history_output: texture_storage_2d<rgba16float, write>;
/// For each 2x2 block: the complex number that takes the velocity along its motion vector to that
/// of its curved path (xy), and the path's curvature (z). A factor rather than a velocity, so that
/// it also applies to the block's other pixels, and to motion whose camera part is scaled.
@group(0) @binding(18) var turns: texture_2d<f32>;
@group(0) @binding(17) var turns_output: texture_storage_2d<rgba16float, write>;

/// Velocity (xy), depth (z) and curvature (w).
@group(0) @binding(7) var prepared: texture_2d<f32>;
@group(0) @binding(10) var prepared_output: texture_storage_2d<rgba16float, write>;
/// The largest velocity in each tile (xy) and its curvature (w), and the smallest speed (z).
@group(0) @binding(2) var tile_max_velocity: texture_2d<f32>;
@group(0) @binding(11) var tile_max_output: texture_storage_2d<rgba16float, write>;
/// The largest velocity whose blur reaches each tile (xy) and its curvature (z).
@group(0) @binding(5) var neighbor_max_velocity: texture_2d<f32>;
/// The same, but only among velocities that stray from `neighbor_max_velocity` by
/// `CROSS_MIN_OFFSET`.
@group(0) @binding(19) var cross_neighbor_max_velocity: texture_2d<f32>;

@group(0) @binding(3) var scene_texture: texture_2d<f32>;
@group(0) @binding(12) var gathered_blur: texture_2d<f32>;
@group(0) @binding(12) var smoothed_blur: texture_2d<f32>;
@group(0) @binding(20) var smoothed_layer: texture_2d<f32>;
@group(0) @binding(14) var linear_sampler: sampler;

// -------------------------------------------------------------------------------------------------
// Functions and constants shared by the motion blur passes.
// -------------------------------------------------------------------------------------------------

/// Must match `TILE_SIZE` in `lib.rs`.
const TILE_SIZE: i32 = 16;
@if(!QUARTER_RESOLUTION)
const RES_SCALE: i32 = 2;
@if(QUARTER_RESOLUTION)
const RES_SCALE: i32 = 4;
/// How many full resolution pixels apart the pixels that the gather and smoothing read are.
@if(!QUARTER_RESOLUTION)
const SOURCE_SPACING: i32 = 1;
@if(QUARTER_RESOLUTION)
const SOURCE_SPACING: i32 = RES_SCALE;
/// In pixels. The value that Guertin et al. 2014 use.
const MIN_BLUR_RADIUS: f32 = 0.5;
/// A fraction of the depth, or of `orthographic_height`. Guertin et al. 2014 use 1, which lets a
/// fast background a few percent behind a static object smear onto it.
const SOFT_DEPTH_EXTENT: f32 = 0.05;
/// A fraction of the depth, or of `orthographic_height`.
const SAME_SURFACE_DEPTH: f32 = 0.02;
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

fn scene_color(coords: vec2<i32>) -> vec4<f32> {
    let color = textureLoad(scene_texture, coords, 0);
    // An infinite color times a weight of zero is NaN, which would spread over every pixel whose
    // blur samples it.
    return vec4(min(color.rgb, vec3(F16_MAX)), color.a);
}

/// The first pixel (xy), and the one past the last (zw).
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

fn source_color(coords: vec2<i32>) -> vec4<f32> {
    return scene_color(coords / SOURCE_SPACING);
}

fn source_prepared(coords: vec2<i32>) -> vec4<f32> {
    return textureLoad(prepared, coords / SOURCE_SPACING, 0);
}

fn block_pixel(block: vec2<i32>) -> vec2<i32> {
    // Interpolating the blur at the viewport's edge also reads the blocks just outside.
    return clamp_to_viewport(block * RES_SCALE);
}

fn block_near_viewport(block: vec2<i32>) -> bool {
    return all(abs(block * RES_SCALE - block_pixel(block)) <= vec2(RES_SCALE));
}

fn view_distance(ndc: vec3<f32>) -> f32 {
    // Takes all of the matrix, because a tilted near plane makes depth vary across the screen.
    let position = view.view_from_clip * vec4(ndc, 1.0);
    return -position.z / max(position.w, 1e-30);
}

/// Linear depth is `view_distance - origin`, and `f16` textures store it multiplied by `scale`. All
/// comparisons of depths are relative, so the scale cancels out.
struct DepthEncoding {
    origin: f32,
    scale: f32,
}

fn depth_encoding(view_from_clip: mat4x4<f32>, clip_from_view: mat4x4<f32>) -> DepthEncoding {
    let m = view_from_clip;
    if clip_from_view[3].w == 1.0 {
        // The near plane of an orthographic camera can be behind it, which would make depths
        // negative. The far plane is finite, and goes at half of the largest `f16`.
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

fn to_linear_depth(ndc: vec3<f32>) -> f32 {
    let encoding = view_depth_encoding();
    return clamp(view_distance(ndc) - encoding.origin, 0.0, F16_MAX / encoding.scale);
}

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

struct ScreenPosition {
    pixel: vec2<f32>,
    clip_w: f32,
}

fn screen_position(view_position: vec3<f32>) -> ScreenPosition {
    let clip = view.clip_from_view * vec4(view_position, 1.0);
    let pixel = ndc_to_uv(clip.xy / clip.w) * view.viewport.zw + view.viewport.xy;
    return ScreenPosition(pixel, clip.w);
}

/// Zero with perspective. Things do not get smaller with distance from an orthographic camera, so
/// differences in depth are relative to this instead of to the depth.
fn orthographic_height() -> f32 {
    return select(0.0, 2.0 / view.clip_from_view[1].y, view.clip_from_view[3].w == 1.0);
}

fn same_surface_tolerance(linear_depth: f32) -> f32 {
    let height = orthographic_height();
    return SAME_SURFACE_DEPTH * select(linear_depth, height, height > 0.0);
}

/// From 0 when `other_depth` is well behind to 1 when it is well in front, and 0.5 at the same
/// depth. Both are encoded.
fn depth_in_front(depth: f32, other_depth: f32) -> f32 {
    let height = encode_depth(orthographic_height());
    let size = select(max(min(depth, other_depth), 1e-12), height, height > 0.0);
    let extent = SOFT_DEPTH_EXTENT * size;
    return clamp(0.5 + (depth - other_depth) / extent, 0.0, 1.0);
}

/// What passes between a static center and a tap in front of it is hidden behind the tap, so
/// counting the tap would leave a dark line around the tap's surface.
fn not_in_front(center_depth: f32, tap_depth: f32) -> f32 {
    return saturate(2.0 - 2.0 * depth_in_front(center_depth, tap_depth));
}

/// At quarter resolution, slow pixels also count as static: the blurred pixels are too far apart to
/// show such a short blur, and would only make it soft.
fn static_weight(velocity: vec2<f32>) -> f32 {
    return saturate(1.0 + MIN_BLUR_RADIUS - length(velocity) / f32(SOURCE_SPACING));
}

fn half_exposure() -> f32 {
    // Half, because the blur is centered on where things are rendered.
    return 0.5 * settings.shutter_angle;
}

fn kept_camera_motion(rotation: vec2<f32>, translation: vec2<f32>) -> vec2<f32> {
    return rotation * settings.camera_rotation_blur
        + translation * settings.camera_translation_blur;
}

/// Not `kept` itself: an object that the camera follows would get a large velocity opposite to the
/// part of the camera's motion that is not kept.
fn shorten_motion(on_screen: vec2<f32>, kept: vec2<f32>) -> vec2<f32> {
    return on_screen * min(length(kept) / max(length(on_screen), 1e-9), 1.0);
}

fn neighborhood_tile(p: vec2<i32>) -> vec2<i32> {
    return min(p / TILE_SIZE, vec2<i32>(textureDimensions(neighbor_max_velocity)) - 1);
}

struct CurvedVelocity {
    velocity: vec2<f32>,
    curvature: f32,
}

/// Turns around the point `perpendicular(direction) / curvature` away. The speed stays the same,
/// because it is the largest nearby and sets how far to look for blur.
fn velocity_at(velocity: vec2<f32>, curvature: f32, offset: vec2<f32>) -> CurvedVelocity {
    @if(CURVED_MOTION) {
        let speed = length(velocity);
        let direction = velocity / max(speed, 1e-6) + curvature * perpendicular(offset);
        // At least a pixel from the center, where the curvature is infinite.
        let radius_ratio = max(max(length(direction), abs(curvature)), 1e-6);
        return CurvedVelocity(direction * (speed / radius_ratio), curvature / radius_ratio);
    }
    return CurvedVelocity(velocity, 0.0);
}

/// One direction for the whole tile would miss things that spin next to it.
fn tile_velocity_at(tile_data: vec4<f32>, tile: vec2<i32>, p: vec2<i32>) -> CurvedVelocity {
    let from_center = vec2<f32>(p - tile * TILE_SIZE) + 0.5 - 0.5 * f32(TILE_SIZE);
    return velocity_at(tile_data.xy, tile_data.z, from_center);
}

/// Short blurs need fewer samples: in each of the two directions, these are about 4 pixels apart,
/// which the smoothing averages over. With fewer than four in each, the edges of slow things look
/// like saw teeth.
fn gather_sample_count(v_max_length: f32) -> u32 {
    return min(2u * settings.samples, max(8u, 2u * u32(ceil(v_max_length * 0.5))));
}

/// Half of the samples go along each of the gather's two directions, and cover the radius on both
/// sides of the pixel: `2 * blur_radius / (sample_count / 2)`.
fn stratum_length(blur_radius: f32, sample_count: f32) -> f32 {
    return 4.0 * blur_radius / sample_count;
}

struct SmoothingPath {
    direction: vec2<f32>,
    blur_radius: f32,
    stratum_length: f32,
    curvature: f32,
}

/// A pixel with a long blur is smoothed along its own path, since the dominant velocity can belong
/// to something else. Other pixels mostly show the blur of something faster passing over them,
/// which follows the dominant velocity.
fn smoothing_path(
    center: vec4<f32>,
    v_max: vec2<f32>,
    v_max_length: f32,
    curvature: f32,
    sample_count: f32,
) -> SmoothingPath {
    let dominant_stratum = stratum_length(v_max_length, sample_count);
    let own_length = length(center.xy);
    if own_length - MIN_BLUR_RADIUS >= dominant_stratum {
        let own_stratum = stratum_length(own_length, sample_count);
        return SmoothingPath(center.xy / own_length, own_length, own_stratum, center.w);
    }
    let direction = v_max / max(v_max_length, 1e-6);
    return SmoothingPath(direction, v_max_length, dominant_stratum, curvature);
}

// -------------------------------------------------------------------------------------------------
// How each pixel moves, from the prepasses.
// -------------------------------------------------------------------------------------------------

/// In viewport sizes. Motion vectors are infinite where the previous position projects through the
/// camera plane.
const MAX_MOTION: f32 = 4.0;

struct ClosestSample {
    index: i32,
    ndc_depth: f32,
}

/// Motion vectors are not resolved. With those of another sample, the antialiased edge of the
/// object in front could be dragged along with the background.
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

fn uv_motion(coords: vec2<i32>, sample_index: i32) -> vec2<f32> {
    return finite_motion(textureLoad(motion_vectors, coords, sample_index).rg);
}

fn pixel_ndc(coords: vec2<i32>) -> vec2<f32> {
    return uv_to_ndc(frag_coord_to_uv(vec2<f32>(coords) + 0.5, view.viewport));
}

fn pixel_linear_depth(coords: vec2<i32>) -> f32 {
    return to_linear_depth(vec3(pixel_ndc(coords), closest_sample(coords).ndc_depth));
}

struct PixelMotion {
    on_screen: vec2<f32>,
    with_scaled_camera: vec2<f32>,
    linear_depth: f32,
}

fn pixel_motion(coords: vec2<i32>) -> PixelMotion {
    let closest = closest_sample(coords);
    let ndc = vec3(pixel_ndc(coords), closest.ndc_depth);
    let motion = uv_motion(coords, closest.index);
    var with_scaled_camera = motion;
    @if(CAMERA_BLUR) {
        with_scaled_camera = scale_camera_motion(ndc, motion);
    }
    let pixels = view.viewport.zw;
    return PixelMotion(motion * pixels, with_scaled_camera * pixels, to_linear_depth(ndc));
}

@if(CAMERA_BLUR)
fn scale_camera_motion(ndc: vec3<f32>, motion: vec2<f32>) -> vec2<f32> {
    // Homogeneous, so that points at infinity (the sky) also reproject correctly.
    let world_position = view.world_from_clip * vec4(ndc, 1.0);
    let current = view.unjittered_clip_from_world * world_position;
    let previous = previous_view.unjittered_clip_from_world * world_position;
    var camera_motion =
        finite_motion((current.xy / current.w - previous.xy / previous.w) * vec2(0.5, -0.5));
    // `clip_from_view[3]` is the camera's own position in clip space.
    let previous_camera = (previous_view.world_from_clip * previous_view.clip_from_view[3]).xyz;
    let previous_if_only_rotated = previous_view.unjittered_clip_from_world * vec4(
        world_position.xyz + (previous_camera - view.world_position) * world_position.w,
        world_position.w,
    );
    var rotation_motion =
        finite_motion((current.xy / current.w
            - previous_if_only_rotated.xy / previous_if_only_rotated.w) * vec2(0.5, -0.5));
    if ndc.z <= 0.0 {
        // The background never moves on its own, and the motion vectors that Bevy writes for it
        // lack the perspective divide.
        camera_motion = motion;
        rotation_motion = motion;
    }
    let translation_motion = camera_motion - rotation_motion;
    let kept = motion - camera_motion + kept_camera_motion(rotation_motion, translation_motion);
    let pixels = view.viewport.zw;
    return shorten_motion(motion * pixels, kept * pixels) / pixels;
}

fn pack_motion(velocity: vec2<f32>, linear_depth: f32, curvature: f32) -> vec4<f32> {
    let max_radius = settings.max_blur * view.viewport.z;
    // Like a shorter exposure, this does not change the curvature.
    let scale = min(max_radius / max(length(velocity), 1e-6), 1.0);
    return vec4(velocity * scale, encode_depth(linear_depth), curvature);
}

// -------------------------------------------------------------------------------------------------
// Estimates how the path of each 2x2 block curves, from where its corner pixel was in earlier
// frames.
// -------------------------------------------------------------------------------------------------

/// In pixels. Shorter motion has no reliable direction.
@if(VELOCITY_HISTORY)
const MIN_MOTION: f32 = 0.5;
/// The speed on screen of a point turning steadily varies threefold around a circle seen at 70
/// degrees.
@if(VELOCITY_HISTORY)
const MIN_SPEED_CHANGE: f32 = 0.3;
@if(VELOCITY_HISTORY)
const MAX_SPEED_CHANGE: f32 = 3.3;
/// In pixels. Closer neighbors magnify the rounding of motion vectors, while farther ones are more
/// often off the surface.
@if(VELOCITY_HISTORY)
const NEIGHBOR_DISTANCE: i32 = 8;

/// A point turning steadily moves on a circle, which the camera sees as an ellipse. Its offset from
/// the pixel, for `s` from -1 to 1 across the exposure and a turn of `theta` in half of that, is
/// `velocity sin(theta s) / theta + acceleration (1 - cos(theta s)) / theta^2`.
@if(VELOCITY_HISTORY)
struct Path {
    velocity: vec2<f32>,
    acceleration: vec2<f32>,
}

/// Solves the formula of `Path` for its ends, `ahead` at `s = 1` and `behind` at `s = -1`.
@if(VELOCITY_HISTORY)
fn path_through(pixel: vec2<f32>, ahead: vec2<f32>, behind: vec2<f32>, theta: f32) -> Path {
    let half = sinc(0.5 * theta);
    return Path(
        (ahead - behind) * (0.5 / sinc(theta)),
        (ahead + behind - 2.0 * pixel) / (half * half),
    );
}

/// Reducing the ellipse to a circular arc is only wrong toward the ends of a long blur, while the
/// whole ellipse would take another full resolution texture.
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

@if(VELOCITY_HISTORY)
fn sinc(x: f32) -> f32 {
    return select(sin(x) / x, 1.0 - x * x / 6.0, abs(x) < 1e-3);
}

/// Fitting every pixel in `prepare` instead took 0.2 ms longer at 1440p on an Apple M5, without
/// looking any better.
///
/// The turn could also always be estimated as in `path_from_neighbors`, without history. That
/// doubled the error on a fast spinning disc.
@if(COMPUTE_PREPARE && VELOCITY_HISTORY)
@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn history_fit(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if any(2u * global_id.xy >= textureDimensions(motion_vectors)) {
        return;
    }
    let coords = vec2<i32>(2u * global_id.xy);
    let current = pixel_motion(coords);
    // Whatever the settings for camera motion, because this finds where points were.
    let motion = current.on_screen;
    let last = last_history(coords, motion, current.linear_depth);
    // The scale can differ from the last frame's, which could take the sky past the largest `f16`.
    let last_depth = clamp(encode_depth(last.depth), -F16_MAX, F16_MAX);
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

/// Depths are linear, zero if unknown, and negative where something in front hid the point.
@if(VELOCITY_HISTORY)
struct PointHistory {
    motion: vec2<f32>,
    depth: f32,
    depth_before: f32,
}

@if(VELOCITY_HISTORY)
fn has_history(last: PointHistory) -> bool {
    return last.depth > 0.0;
}

@if(VELOCITY_HISTORY)
fn load_history(texel: vec2<i32>, last_depth_scale: f32) -> PointHistory {
    let stored = textureLoad(history, texel, 0);
    return PointHistory(stored.xy, stored.z / last_depth_scale, stored.w / last_depth_scale);
}

@if(VELOCITY_HISTORY)
fn is_same_moving_surface(
    last: PointHistory,
    linear_depth: f32,
    last_pixel: vec2<i32>,
    max_turning_depth_change: f32,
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
    if depth_change > tolerance + max_turning_depth_change
        || last_speed <= MIN_SPEED_CHANGE * speed
        || last_speed >= MAX_SPEED_CHANGE * speed {
        return false;
    }
    // Nor can the texel be in front of what is rendered there now: then it belongs to something
    // that has moved on, while a wheel's points move but its surface stays put.
    return pixel_linear_depth(last_pixel) - last.depth <= tolerance;
}

@if(VELOCITY_HISTORY)
fn last_history(coords: vec2<i32>, motion: vec2<f32>, linear_depth: f32) -> PointHistory {
    let last_pixel = vec2<i32>(floor(vec2<f32>(coords) + 0.5 - motion));
    let speed = length(motion);
    let unknown = PointHistory(vec2(0.0), 0.0, 0.0);
    if speed < MIN_MOTION || !in_viewport(last_pixel) {
        return unknown;
    }
    // Things turning toward the camera change depth by more than a fixed tolerance allows, so allow
    // for paths that lean up to 76 degrees (the arctangent of 4) away from the screen: a disc
    // tilted by 70 needs 2.7. In view space, a pixel is
    // `2 w / (clip_from_view[1].y * viewport.w)` high.
    let z = -(linear_depth + view_depth_encoding().origin);
    let w = view.clip_from_view[2].w * z + view.clip_from_view[3].w;
    let max_turning_depth_change =
        4.0 * speed * 2.0 * w / (view.clip_from_view[1].y * view.viewport.w);
    let size = vec2<i32>(textureDimensions(history));
    let texel = min(last_pixel / 2, size - 1);
    // With a tilted near plane, the scale changes as the camera moves.
    let last_depth_scale =
        depth_encoding(view.view_from_clip, view.clip_from_view).scale;
    let last = load_history(texel, last_depth_scale);
    if is_same_moving_surface(last, linear_depth, last_pixel, max_turning_depth_change, speed) {
        return last;
    }
    // At a silhouette, the point can land just outside its outline a frame ago. Without searching
    // the neighbors, a dotted line crosses the blur of spinning blades.
    for (var i = 0; i < 8; i++) {
        let offsets = array<vec2<i32>, 8>(
            vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1),
            vec2(1, 1), vec2(-1, 1), vec2(1, -1), vec2(-1, -1),
        );
        let neighbor =
            load_history(clamp(texel + offsets[i], vec2(0), size - 1), last_depth_scale);
        if is_same_moving_surface(
            neighbor,
            linear_depth,
            last_pixel,
            max_turning_depth_change,
            speed,
        ) {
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

/// A motion vector is the chord of the last frame's path, so it lags by half a frame's turn and is
/// shorter than the arc.
@if(VELOCITY_HISTORY)
fn motion_along_arc(motion: vec2<f32>, last: PointHistory) -> CurvedVelocity {
    if !has_history(last) {
        return CurvedVelocity(motion, 0.0);
    }
    let turn = atan2(cross_2d(last.motion, motion), dot(last.motion, motion));
    // A point turning steadily moves about as far each frame. Chords of very different lengths are
    // from different surfaces. Without a limit on their turn, the wheels of a passing car get a
    // dark swirl.
    let ratio = length(last.motion) / length(motion);
    let plausible = smoothstep(0.55, 0.8, min(ratio, 1.0 / ratio));
    // 15 degrees, and a little over a right angle, which is no limit.
    let limit = mix(0.26, 1.58, plausible);
    let half_turn = clamp(0.5 * turn, -limit, limit);
    // A chord that subtends `turn` is `2 r sin(turn / 2)` long, and its arc `r turn`.
    let stretch = select(1.0, half_turn / sin(half_turn), abs(half_turn) > 1e-3);
    return CurvedVelocity(
        complex_mul(vec2(cos(half_turn), sin(half_turn)), motion) * stretch,
        2.0 * sin(half_turn) / length(motion),
    );
}

/// Something that bounced has the same two motion vectors as something spinning fast, but on a
/// spinning surface, motion also varies from place to place, by as much as it changed over time.
/// Compares the two with this frame's neighbors, because something else can be at the last position
/// by now.
@if(VELOCITY_HISTORY)
fn curve_confidence(
    coords: vec2<i32>,
    motion: vec2<f32>,
    linear_depth: f32,
    last_motion: vec2<f32>,
) -> f32 {
    let cos_turn = dot(last_motion, motion)
        / max(length(last_motion) * length(motion), 1e-6);
    // Things also curve gently without spinning, so only sharp turns need the surface to agree.
    // Gone by 60 degrees, since many bounces turn motion by about 90. Blended, to avoid popping.
    let gentle = smoothstep(0.5, 0.98, cos_turn);
    if gentle >= 1.0 {
        return 1.0;
    }
    let step_x = step_on_surface(coords, vec2(NEIGHBOR_DISTANCE, 0), linear_depth);
    let step_y = step_on_surface(coords, vec2(0, NEIGHBOR_DISTANCE), linear_depth);
    if all(step_x == vec2(0)) || all(step_y == vec2(0)) {
        return gentle;
    }
    let change = (pixel_motion(coords + step_x).on_screen - motion) * (motion.x / f32(step_x.x))
        + (pixel_motion(coords + step_y).on_screen - motion) * (motion.y / f32(step_y.y));
    let spinning = smoothstep(0.25, 0.75, length(change) / max(length(last_motion - motion), 1e-6));
    return mix(gentle, 1.0, spinning);
}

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
    let confidence = curve_confidence(coords, motion, linear_depth, last.motion);
    let velocity = mix(motion * half_exposure(), curved.velocity, confidence);
    return Path(velocity, curved.acceleration * confidence);
}

@if(VELOCITY_HISTORY)
fn curved_path(
    coords: vec2<i32>,
    motion: vec2<f32>,
    linear_depth: f32,
    last: PointHistory,
) -> Path {
    let along_arc = motion_along_arc(motion, last);
    let velocity = along_arc.velocity * half_exposure();
    let theta = along_arc.curvature * length(velocity);
    let screen_circle = Path(velocity, perpendicular(velocity) * theta);
    // Below about a degree to each side, an ellipse hardly differs from this circle.
    if has_history(last) && last.depth_before > 0.0 && abs(theta) > 0.02 {
        let pixel = vec2<f32>(coords) + 0.5;
        let p0 = view_position(pixel, linear_depth);
        let p1 = view_position(pixel - motion, last.depth);
        let p2 = view_position(pixel - motion - last.motion, last.depth_before);
        return circle_in_view_space(pixel, motion, p0, p1, p2, screen_circle);
    }
    // Not where the history is missing for other reasons: a wheel spinning too fast for its motion
    // vectors to follow loses it every frame, and its turn from them would be wrong.
    let uncovered = last.depth < 0.0 || (has_history(last) && last.depth_before < 0.0);
    if uncovered {
        return path_from_neighbors(coords, motion, linear_depth, screen_circle);
    }
    return screen_circle;
}

/// Without this, a spinning wheel smears past its rim just after something passes in front of it.
/// How a surface turned shows in how motion varies over it. That gives where the point was in the
/// last two frames, assuming that it turns steadily, within its own plane.
@if(VELOCITY_HISTORY)
fn path_from_neighbors(
    coords: vec2<i32>,
    motion: vec2<f32>,
    linear_depth: f32,
    fallback: Path,
) -> Path {
    let step_x = step_on_surface(coords, vec2(NEIGHBOR_DISTANCE, 0), linear_depth);
    let step_y = step_on_surface(coords, vec2(0, NEIGHBOR_DISTANCE), linear_depth);
    if all(step_x == vec2(0)) || all(step_y == vec2(0)) {
        return fallback;
    }
    let pixel = vec2<f32>(coords) + 0.5;
    let pixel_x = pixel + vec2<f32>(step_x);
    let pixel_y = pixel + vec2<f32>(step_y);
    let p0 = view_position(pixel, linear_depth);
    let edge_x = view_position(pixel_x, pixel_linear_depth(coords + step_x)) - p0;
    let edge_y = view_position(pixel_y, pixel_linear_depth(coords + step_y)) - p0;
    let normal = normalize(cross(edge_x, edge_y));
    let p1 = intersect_pixel_ray_with_plane(pixel - motion, p0, normal);
    let motion_x = pixel_motion(coords + step_x).on_screen;
    let motion_y = pixel_motion(coords + step_y).on_screen;
    let last_edge_x = intersect_pixel_ray_with_plane(pixel_x - motion_x, p0, normal) - p1;
    let last_edge_y = intersect_pixel_ray_with_plane(pixel_y - motion_y, p0, normal) - p1;
    // A surface that turns within its plane turns both edges by as much, and keeps their lengths.
    let turn_x = angle_around(normal, last_edge_x, edge_x);
    let turn_y = angle_around(normal, last_edge_y, edge_y);
    let stretch_x = length(last_edge_x) / length(edge_x);
    let stretch_y = length(last_edge_y) / length(edge_y);
    let mismatch = max(abs(turn_x - turn_y), max(abs(stretch_x - 1.0), abs(stretch_y - 1.0)));
    // An `f16` rounds by up to 1 / 2048 of its value. For very fast motion, that alone looks like a
    // turn.
    let rounding = 2.0 * length(motion) / (2048.0 * f32(NEIGHBOR_DISTANCE));
    let weight = 1.0 - smoothstep(0.05, 0.1, max(mismatch, rounding));
    // Negated so that NaN, from a plane as far away as the sky, also falls back.
    if !(weight > 0.0) {
        return fallback;
    }
    let turn = 0.5 * (turn_x + turn_y);
    let chord = p0 - p1;
    let last_chord = chord * cos(turn) - cross(normal, chord) * sin(turn);
    let path = circle_in_view_space(pixel, motion, p0, p1, p1 - last_chord, fallback);
    return Path(
        mix(fallback.velocity, path.velocity, weight),
        mix(fallback.acceleration, path.acceleration, weight),
    );
}

@if(VELOCITY_HISTORY)
fn intersect_pixel_ray_with_plane(
    pixel: vec2<f32>,
    plane_origin: vec3<f32>,
    normal: vec3<f32>,
) -> vec3<f32> {
    let start = view_position(pixel, 1.0);
    let along = view_position(pixel, 2.0) - start;
    return start + along * (dot(normal, plane_origin - start) / dot(normal, along));
}

@if(VELOCITY_HISTORY)
fn angle_around(axis: vec3<f32>, before: vec3<f32>, after: vec3<f32>) -> f32 {
    return atan2(dot(cross(before, after), axis), dot(before, after));
}

/// Following a circle on screen instead smears wheels and discs seen at an angle past their rims.
@if(VELOCITY_HISTORY)
fn circle_in_view_space(
    pixel: vec2<f32>,
    motion: vec2<f32>,
    position: vec3<f32>,
    last_position: vec3<f32>,
    position_before_last: vec3<f32>,
    fallback: Path,
) -> Path {
    // In units of one side of the triangle: `to_center` involves its fifth power, which would
    // overflow for something as far away as the sky.
    let unit = max(length(position_before_last - position), 1e-30);
    let e1 = (last_position - position) / unit;
    let e2 = (position_before_last - position) / unit;
    let normal = cross(e1, e2);
    let normal_squared = dot(normal, normal);
    if normal_squared <= 1e-6 * dot(e1, e1) * dot(e2, e2) {
        return fallback;
    }
    let to_center = cross(dot(e1, e1) * e2 - dot(e2, e2) * e1, normal) / (2.0 * normal_squared);
    let center = position + to_center * unit;
    let r1 = e1 - to_center;
    let r2 = e2 - to_center;
    let turned = cross(r1, -to_center);
    let axis = turned / max(length(turned), 1e-30);
    let turn = angle_around(axis, r1, -to_center);
    let ratio = angle_around(axis, r2, r1) / max(turn, 1e-6);
    let theta = turn * half_exposure();
    // With limits of 0.67 and 1.5, circles through the depth of something that passed in front
    // still smeared a wheel past its rim. Negated so that NaN also falls back.
    if !(ratio > 0.8 && ratio < 1.25 && theta > 1e-3) {
        return fallback;
    }
    let r0 = position - center;
    let side = cross(axis, r0);
    let ahead = screen_position(center + r0 * cos(theta) + side * sin(theta));
    let behind = screen_position(center + r0 * cos(theta) - side * sin(theta));
    if ahead.clip_w <= 0.0 || behind.clip_w <= 0.0 {
        return fallback;
    }
    let path = path_through(pixel, ahead.pixel, behind.pixel, theta);
    // Depths from the wrong surface can put the circle anywhere, so its path has to resemble the
    // motion vector. A steady turn can head the other way, because on a circle seen at an angle, a
    // point can turn away from the last frame's chord. Without that exception, a disc tilted by 60
    // degrees smears past its rim at 106 degrees a frame and up. A limit of 0.02 instead of 0.05
    // breaks discs again near 175.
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

@if(VELOCITY_HISTORY)
fn step_on_surface(coords: vec2<i32>, step: vec2<i32>, linear_depth: f32) -> vec2<i32> {
    let tolerance = same_surface_tolerance(linear_depth);
    for (var side = 1; side >= -1; side -= 2) {
        let neighbor = coords + step * side;
        if in_viewport(neighbor) && abs(pixel_linear_depth(neighbor) - linear_depth) <= tolerance {
            return step * side;
        }
    }
    return vec2(0);
}

// -------------------------------------------------------------------------------------------------
// Packs what later passes need to know about each pixel's motion into one texture, and reduces it
// to the fastest and slowest motion of each tile.
// -------------------------------------------------------------------------------------------------

const F32_MAX: f32 = 3.4e38;

/// The bits of the largest squared speed, which sort like the float does, with the index of its
/// pixel in place of the lowest 8, so tiles can be at most 16 pixels wide. A single atomic maximum
/// is faster than comparing pairs of pixels in rounds, which takes a barrier for each.
@if(COMPUTE_PREPARE)
var<workgroup> tile_fastest: atomic<u32>;
/// The complement of the bits of the smallest squared speed, so that it can start at zero.
@if(COMPUTE_PREPARE)
var<workgroup> tile_slowest: atomic<u32>;

fn prepared_texel(coords: vec2<i32>) -> vec4<f32> {
    let motion = pixel_motion(coords);
    var velocity = motion.with_scaled_camera * half_exposure();
    var curvature = 0.0;
    @if(VELOCITY_HISTORY) {
        let turn = nearest_turn_on_surface(coords, motion);
        velocity = complex_mul(turn.xy, velocity);
        curvature = turn.z;
    }
    return pack_motion(velocity, motion.linear_depth, curvature);
}

/// Along a silhouette, the corner pixel of a block is often on something else. Without also looking
/// at the next blocks, pixels there would blur straight, which leaves a dark line around the rim of
/// a fast disc.
@if(VELOCITY_HISTORY)
fn nearest_turn_on_surface(coords: vec2<i32>, motion: PixelMotion) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(turns));
    let block = coords / 2;
    let depth = encode_depth(motion.linear_depth);
    let depth_tolerance = encode_depth(same_surface_tolerance(motion.linear_depth));
    // Pixels in one block move within a pixel of each other when turning by up to 40 degrees a
    // frame. When turning faster, all but those near the center move far enough for the other term.
    let motion_tolerance = 0.1 * length(motion.on_screen) + 1.0;
    let toward_nearest_corner = select(vec2(-1), vec2(1), (coords & vec2(1)) == vec2(1));
    var turn = vec3(1.0, 0.0, 0.0);
    for (var i = 0; i < 4; i++) {
        let offset = vec2(i & 1, i >> 1u) * toward_nearest_corner;
        let texel = clamp(block + offset, vec2(0), size - 1);
        // Loading both at once is up to 0.06 ms faster than loading the turn only when it is used.
        let candidate = textureLoad(turns, texel, 0).xyz;
        let corner = textureLoad(history, texel, 0);
        if abs(depth - corner.z) < depth_tolerance
            && length(motion.on_screen - corner.xy) < motion_tolerance {
            turn = candidate;
            break;
        }
    }
    return turn;
}

/// Also reducing each tile here avoids reading the full resolution texture a second time, which
/// took longer than all of the other passes together.
@if(COMPUTE_PREPARE)
@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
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
    let length_bits = bitcast<u32>(dot(velocity, velocity));
    let key = (length_bits & 0xffffff00u) | local_index;
    atomicMax(&tile_fastest, key);
    atomicMax(&tile_slowest, ~bitcast<u32>(min_length_squared));
    workgroupBarrier();

    if atomicLoad(&tile_fastest) == key {
        let slowest = sqrt(bitcast<f32>(~atomicLoad(&tile_slowest)));
        let tile = vec2<i32>(workgroup_id.xy);
        textureStore(tile_max_output, tile, vec4(velocity, slowest, curvature));
    }
}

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
// Finds the largest velocities whose blur reaches each tile. The 3x3 "NeighborMax" of McGuire et
// al. 2012 would limit blurs to the length of a tile, and also dilates in directions that nothing
// moves in.
// -------------------------------------------------------------------------------------------------

/// In pixels. With a much smaller value, velocities whose blur samples along the dominant one
/// already find would take the place of ones that they miss: 1.5 made a spinning wheel worse.
const CROSS_MIN_OFFSET: f32 = 8.0;

struct ScatterOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) velocity: vec2<f32>,
    @location(1) @interpolate(flat) curvature: f32,
    @location(2) @interpolate(flat) source_tile_center: vec2<f32>,
}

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
    out.source_tile_center = vec2<f32>(tile) + 0.5;

    let speed = length(velocity);
    if speed < MIN_BLUR_RADIUS {
        out.position = vec4(2.0, 2.0, 0.0, 1.0);
        return out;
    }

    // Padded so that the quad covers the center of every tile that this one touches when swept in a
    // straight line, as there is no conservative rasterization. And by one more tile, because
    // `jittered_tile` can read a neighbor.
    let axis = velocity / speed;
    let padding = abs(axis.x) + abs(axis.y) + 1.0;
    let extent = vec2(speed / f32(TILE_SIZE) + padding, padding);

    var corners = array<vec2<f32>, 6>(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    let corner = corners[vertex_index % 6u] * extent;
    let position = out.source_tile_center + axis * corner.x + perpendicular(axis) * corner.y;
    let uv = position / vec2<f32>(tile_count);

    // Any monotonic mapping of speed into (0, 1) works.
    let depth = speed / (speed + 1.0);
    out.position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return out;
}

fn scattered_velocity(in: ScatterOutput) -> vec4<f32> {
    let offset = (in.position.xy - in.source_tile_center) * f32(TILE_SIZE);
    let there = velocity_at(in.velocity, in.curvature, offset);
    return vec4(there.velocity, there.curvature, 1.0);
}

@fragment
fn scatter_fragment(in: ScatterOutput) -> @location(0) vec4<f32> {
    return scattered_velocity(in);
}

/// Keeping only one velocity per tile, like Guertin et al. 2014, loses the blur of anything that a
/// faster object passes, which cuts it off at a hard edge.
@fragment
fn cross_scatter_fragment(in: ScatterOutput) -> @location(0) vec4<f32> {
    let velocity = scattered_velocity(in);
    let dominant = textureLoad(neighbor_max_velocity, vec2<i32>(in.position.xy), 0).xy;
    let dominant_length = length(dominant);
    let distance_from_dominant =
        abs(cross_2d(dominant, velocity.xy)) / max(dominant_length, 1e-6);
    if dominant_length >= MIN_BLUR_RADIUS && distance_from_dominant < CROSS_MIN_OFFSET {
        discard;
    }
    return velocity;
}

// -------------------------------------------------------------------------------------------------
// Copies the pixels that are blurred at quarter resolution to small textures. Reading those
// instead of the full resolution ones more than halves the time of the gather, while at half
// resolution it gains almost nothing.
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
// The reconstruction filter that blurs the image, based on:
// - Guertin et al. 2014, "A Fast and Stable Feature-Aware Motion Blur Filter"
//   https://casual-effects.com/research/Guertin2014MotionBlur/index.html
// - McGuire et al. 2012, "A Reconstruction Filter for Plausible Motion Blur"
//   https://casual-effects.com/research/McGuire2012Blur/index.html
// - Jimenez 2014, "Next Generation Post Processing in Call of Duty: Advanced Warfare"
//   https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/
// -------------------------------------------------------------------------------------------------

/// In pixels. The value that Guertin et al. 2014 use.
const CENTER_DIRECTION_THRESHOLD: f32 = 1.5;
/// In pixels. At least half of the spacing between the pixels that a path can start from, or edges
/// would fray.
const FULL_HIT_DISTANCE: f32 = max(1.0, 0.5 * f32(SOURCE_SPACING));
const MAX_HIT_DISTANCE: f32 = 2.0 * FULL_HIT_DISTANCE;
/// Without a limit, the few samples that hit something slow next to something fast stand out, and
/// its edges look like a comb.
const MAX_DENSITY: f32 = 4.0;
/// Without a minimum, a fast background that turns a little counts as crossing itself.
const MIN_CROSSING_SIN: f32 = 0.1;
const UNIFORM_MIN_SPEED_RATIO: f32 = 0.9;
const UNIFORM_MIN_COS: f32 = 0.98;

/// In the units of `height_above`. With perspective, neighboring `f16` depths are up to 0.001 of
/// the depth apart. Much larger heights leave a bright line where something touches the ground.
const MAX_LYING_HEIGHT: f32 = 0.0025;
const MIN_STANDING_HEIGHT: f32 = 0.01;
const MAX_GROUND_BEND: f32 = 0.003;
/// A fraction of the velocity. More than zero, because the velocity is along a curved path, while
/// the camera's motion is the straight line across the last frame.
const MAX_STATIC_ERROR: f32 = 0.15;

fn blur_reaches(distance: f32, radius: f32) -> f32 {
    // Antialiased over a pixel (Jimenez 2014).
    return clamp(radius - distance + 1.0, 0.0, 1.0);
}

/// Trades the blocky discontinuities between tiles for noise (Guertin et al. 2014, section 4.2).
/// The padding in `scatter_vertex` must cover how far this can go: one tile.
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

fn uniform_motion_along(p: vec2<i32>, v_max: vec2<f32>, v_max_length: f32) -> bool {
    let tile_count = vec2<i32>(textureDimensions(tile_max_velocity));
    let steps = i32(ceil(v_max_length / f32(TILE_SIZE)));
    for (var i = -steps; i <= steps; i++) {
        let position = vec2<f32>(p) + v_max * (f32(i) / f32(steps));
        let tile = clamp(vec2<i32>(floor(position / f32(TILE_SIZE))), vec2(0), tile_count - 1);
        let tile_data = textureLoad(tile_max_velocity, tile, 0);
        if tile_data.z < UNIFORM_MIN_SPEED_RATIO * v_max_length
            || dot(tile_data.xy, v_max) < UNIFORM_MIN_COS * length(tile_data.xy) * v_max_length {
            return false;
        }
    }
    return true;
}

/// Where everything moves alike, neither depth nor velocity changes the result, so a plain average
/// is faster (Jimenez 2014).
fn uniform_blur(
    p: vec2<i32>,
    center_color: vec4<f32>,
    neighborhood: CurvedVelocity,
    sample_count: u32,
    noise: f32,
) -> vec4<f32> {
    let radius = length(neighborhood.velocity);
    let direction = neighborhood.velocity / radius;
    var sum = center_color;
    for (var i = 0u; i < sample_count; i++) {
        let t = mix(-1.0, 1.0, (f32(i) + noise) / f32(sample_count));
        let offset = arc_offset(direction, t * radius, neighborhood.curvature);
        sum += source_color(source_pixel(p + vec2<i32>(round(offset))));
    }
    return sum / (f32(sample_count) + 1.0);
}

/// From Jimenez 2014.
fn interleaved_gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

/// The fraction of `multiplier * frame_count / 2^32`. In wrapping integers, so that it stays exact
/// for any frame count.
fn additive_recurrence(multiplier: u32) -> f32 {
    return f32((view.frame_count * multiplier) >> 8u) * (1.0 / 16777216.0);
}

fn tile_noise(p: vec2<f32>) -> f32 {
    // 2^32 times the fraction of the square root of 2.
    return fract(interleaved_gradient_noise(p) + additive_recurrence(1779033704u));
}

/// The smoothing averages a line of pixels along `direction`, and no single pattern is evenly
/// spread along every line. With interleaved gradient noise or blue noise, streaks remain in the
/// blur of spinning things.
fn sample_noise(p: vec2<f32>, direction: vec2<f32>) -> f32 {
    let d = abs(direction);
    let slope = min(d.x, d.y) / max(max(d.x, d.y), 1e-6);
    let side = select(-1.0, 1.0, direction.x * direction.y > 0.0);
    // Steps by the golden ratio (0.618) from pixel to pixel along the rows or columns, or along the
    // diagonal (0.5 + 0.118). The steps of 0.5 across those avoid stripes.
    let straight = select(vec2(0.5, 0.618034), vec2(0.618034, 0.5), d.x > d.y);
    let diagonal = vec2(0.5, 0.118034 * side);
    // The tangent of 22.5 degrees.
    let step = select(diagonal, straight, slope < 0.414);
    // 2^32 / golden ratio.
    return fract(dot(p, step) + additive_recurrence(2654435769u));
}

fn arc_offset(direction: vec2<f32>, distance: f32, curvature: f32) -> vec2<f32> {
    let angle = curvature * distance;
    if abs(angle) < 1e-3 {
        // The limit of the arc as the curvature goes to zero.
        let bend = 0.5 * curvature * distance * distance;
        return direction * distance + perpendicular(direction) * bend;
    }
    return (direction * sin(angle) + perpendicular(direction) * (1.0 - cos(angle))) / curvature;
}

struct Arc {
    direction: vec2<f32>,
    curvature: f32,
}

fn arc_from_prepared(data: vec4<f32>) -> Arc {
    var curvature = 0.0;
    @if(CURVED_MOTION) {
        curvature = data.w;
    }
    return Arc(data.xy / max(length(data.xy), 1e-6), curvature);
}

/// The distance from `q` to the arc through the origin, negative on the side of
/// `perpendicular(direction)`. The arc is on a circle of radius `r = 1 / curvature` around
/// `c = r * perpendicular(direction)`, so with a positive curvature, this is `|q - c| - r`, written
/// as `(|q|^2 - 2 dot(q, c)) / (|q - c| + r)`. Scaled by the curvature, that also holds for a
/// negative one and for a straight line.
fn signed_arc_distance(arc: Arc, q: vec2<f32>) -> f32 {
    let side = perpendicular(arc.direction);
    let curvature = arc.curvature;
    return (curvature * dot(q, q) - 2.0 * dot(q, side)) / (length(curvature * q - side) + 1.0);
}

struct Passing {
    coords: vec2<i32>,
    data: vec4<f32>,
    signed_miss: f32,
}

fn move_sideways_by_miss(from_point: Passing, p: vec2<i32>) -> Passing {
    let direction = arc_from_prepared(from_point.data).direction;
    let sideways = vec2<i32>(round(perpendicular(direction) * from_point.signed_miss));
    var to: Passing;
    to.coords = source_pixel(from_point.coords - sideways);
    to.data = source_prepared(to.coords);
    to.signed_miss = signed_arc_distance(arc_from_prepared(to.data), vec2<f32>(p - to.coords));
    return to;
}

fn moves_but_misses(point: Passing) -> bool {
    return abs(point.signed_miss) > FULL_HIT_DISTANCE && length(point.data.xy) >= MIN_BLUR_RADIUS;
}

/// Weighting by how well a sample's velocity aligns with the sampling direction, like Guertin et
/// al. 2014, smears bright objects sideways.
///
/// Motion varies across something turning, so when a sample's path misses the pixel, that of a
/// point beside it might not. Accepting near misses instead has no good tolerance: one that fills
/// in the blur of tumbling objects also puts a fringe several pixels wide around the rims of
/// wheels.
fn find_passing(
    sample_coords: vec2<i32>,
    sample_data: vec4<f32>,
    can_reach: bool,
    p: vec2<i32>,
    center_static: bool,
) -> Passing {
    let signed_miss =
        signed_arc_distance(arc_from_prepared(sample_data), vec2<f32>(p - sample_coords));
    var passing = Passing(sample_coords, sample_data, signed_miss);
    if moves_but_misses(passing) && can_reach {
        passing = move_sideways_by_miss(passing, p);
        // Tumbling things need more moves, to not leave notches in the edge of the blur where it
        // fades out over a static background. Nested, because a loop here slows down every pixel.
        // Without curves, more moves only lead farther astray.
        @if(CURVED_MOTION) {
            if center_static && moves_but_misses(passing) {
                passing = move_sideways_by_miss(passing, p);
                if moves_but_misses(passing) {
                    passing = move_sideways_by_miss(passing, p);
                }
            }
        }
    }
    return passing;
}

/// A static plane, such as the ground under a car that the camera follows.
///
/// Just below the car, the ground is nearer to the camera than the car is, so by depth alone, it
/// would blur over the car's lower edge. Extending its plane to where the car is shows that it
/// passes behind the car.
struct Ground {
    planar_depth_at_center: f32,
    planar_depth_gradient: vec2<f32>,
    center_is_ground: f32,
    center_slides_over_ground: f32,
}

fn inverse_orthographic_height() -> f32 {
    let height = encode_depth(orthographic_height());
    return select(0.0, 1.0 / height, height > 0.0);
}

/// Changes linearly across the screen on a plane.
fn planar_depth(depth: f32, inverse_height: f32) -> f32 {
    return select(1.0 / max(depth, 1e-12), depth * inverse_height, inverse_height > 0.0);
}

/// A fraction of the depth of the ground, or of `orthographic_height`.
fn height_above(ground: Ground, offset: vec2<f32>, depth: f32, inverse_height: f32) -> f32 {
    let ground_planar_depth =
        ground.planar_depth_at_center + dot(offset, ground.planar_depth_gradient);
    // With perspective, `ground_planar_depth` is negative past the horizon, where everything is in
    // front of the ground.
    return select(
        1.0 - depth * ground_planar_depth,
        ground_planar_depth - depth * inverse_height,
        inverse_height > 0.0,
    );
}

fn stands_on_ground(height: f32) -> f32 {
    return saturate((height - MAX_LYING_HEIGHT) / (MIN_STANDING_HEIGHT - MAX_LYING_HEIGHT));
}

/// Zero from the height where `depth_in_front` counts something as fully in front.
fn is_ground(height: f32) -> f32 {
    return saturate(2.0 - abs(height) / (0.25 * SOFT_DEPTH_EXTENT));
}

/// Without this, the flat side of something that swings or slides past would also count as ground,
/// and things behind it would show through.
fn is_static_in_world(pixel: vec2<f32>, data: vec4<f32>) -> f32 {
    let position = view_position(pixel, data.z / view_depth_encoding().scale);
    let last_from_world = previous_view.view_from_world;
    let in_world = vec4((view.world_from_view * vec4(position, 0.0)).xyz, 0.0);
    let camera_translation = (last_from_world * vec4(view.world_position, 1.0)).xyz;
    // With this frame's projection, so that jitter cancels out.
    let last_if_only_rotated = (last_from_world * in_world).xyz;
    let last = screen_position(last_if_only_rotated + camera_translation);
    let motion = pixel - last.pixel;
    let rotation = pixel - screen_position(last_if_only_rotated).pixel;
    let kept = kept_camera_motion(rotation, motion - rotation);
    let velocity = shorten_motion(motion, kept) * half_exposure();
    let max_radius = settings.max_blur * view.viewport.z;
    let limited = velocity * min(max_radius / max(length(velocity), 1e-6), 1.0);
    let error = length(data.xy - limited) / max(length(data.xy), MIN_BLUR_RADIUS);
    return saturate(2.0 - error / MAX_STATIC_ERROR);
}

fn ground_toward(
    p: vec2<i32>,
    center: vec4<f32>,
    direction: vec2<f32>,
    extent: f32,
    inverse_height: f32,
) -> Ground {
    // Beyond the viewport, no plane would be found, and the ground under something close to the
    // camera is often near the bottom of the screen.
    let bounds = vec4<f32>(viewport_bounds());
    let position = vec2<f32>(p);
    let room = select(bounds.zw - 1.0 - position, position - bounds.xy, direction < vec2(0.0))
        / max(abs(direction), vec2(1e-6));
    let farthest = min(max(1.5 * extent, 6.0 * f32(SOURCE_SPACING)), min(room.x, room.y));

    let none = Ground(0.0, vec2(0.0), 0.0, 0.0);
    var ground = none;
    let near = source_pixel(p + vec2<i32>(round(0.5 * farthest * direction)));
    let near_data = source_prepared(near);
    if length(near_data.xy) < MIN_BLUR_RADIUS {
        return none;
    }
    let middle = source_pixel(p + vec2<i32>(round(0.75 * farthest * direction)));
    let far = source_pixel(p + vec2<i32>(round(farthest * direction)));
    let middle_data = source_prepared(middle);
    let far_data = source_prepared(far);
    let near_distance = dot(vec2<f32>(near - p), direction);
    let middle_distance = dot(vec2<f32>(middle - p), direction);
    let far_distance = dot(vec2<f32>(far - p), direction);
    if far_distance - near_distance < 2.0
        || min(length(middle_data.xy), length(far_data.xy)) < MIN_BLUR_RADIUS {
        return none;
    }
    let near_depth = planar_depth(near_data.z, inverse_height);
    let far_depth = planar_depth(far_data.z, inverse_height);
    let slope = (far_depth - near_depth) / (far_distance - near_distance);
    ground.planar_depth_gradient = slope * direction;
    ground.planar_depth_at_center = near_depth - slope * near_distance;

    let bend = height_above(ground, middle_distance * direction, middle_data.z, inverse_height);
    let flatness = saturate(2.0 - abs(bend) / MAX_GROUND_BEND);
    let center_height = height_above(ground, vec2(0.0), center.z, inverse_height);
    ground.center_is_ground = flatness * is_ground(center_height);
    if flatness * max(ground.center_is_ground, stands_on_ground(center_height)) <= 0.0 {
        return none;
    }

    let ground_static = min(
        is_static_in_world(vec2<f32>(near) + 0.5, near_data),
        is_static_in_world(vec2<f32>(far) + 0.5, far_data),
    );
    ground.center_is_ground *= ground_static;
    let relative = near_data.xy - center.xy;
    let slides = saturate(dot(relative, relative) / dot(near_data.xy, near_data.xy));
    ground.center_slides_over_ground =
        flatness * ground_static * slides * stands_on_ground(center_height);
    return ground;
}

fn find_ground(
    p: vec2<i32>,
    center: vec4<f32>,
    direction: vec2<f32>,
    extent: f32,
    inverse_height: f32,
) -> Ground {
    let ahead = ground_toward(p, center, direction, extent, inverse_height);
    let ahead_weight = max(ahead.center_is_ground, ahead.center_slides_over_ground);
    if ahead_weight >= 1.0 {
        return ahead;
    }
    let behind = ground_toward(p, center, -direction, extent, inverse_height);
    if ahead_weight >= max(behind.center_is_ground, behind.center_slides_over_ground) {
        return ahead;
    }
    return behind;
}

/// A fraction of the smoothing window. Something slow in front of a fast background has a short
/// blur, and would grow if that was smoothed as far as the background's. By its share of the light
/// and not of the area, because even a trace of something bright can outshine everything else.
/// Where its share is small, limiting the smoothing would only leave noise.
fn foreground_reach(
    relative_speed: f32,
    coverage: f32,
    foreground_color: vec3<f32>,
    color: vec3<f32>,
) -> f32 {
    let luma = vec3(0.2126, 0.7152, 0.0722);
    let light = saturate(coverage * dot(foreground_color, luma) / max(dot(color, luma), 1e-6));
    return mix(1.0, saturate(relative_speed), light);
}

/// Below full resolution, alpha is the coverage of what is blurred over a static pixel, and
/// `foreground_reach` on a moving one.
fn gathered(color: vec4<f32>, smoothing_data: f32) -> vec4<f32> {
    @if(HALF_RESOLUTION || QUARTER_RESOLUTION) {
        return vec4(color.rgb, smoothing_data);
    }
    return color;
}

struct Sampling {
    direction: vec2<f32>,
    extent: f32,
    curvature: f32,
}

/// The second sampling direction of Guertin et al. 2014, section 4.1. For static pixels, they guess
/// that whatever crosses the dominant velocity is perpendicular to it, while `across` is known.
fn center_sampling(
    center: vec4<f32>,
    center_moving: f32,
    neighborhood: CurvedVelocity,
    across: CurvedVelocity,
) -> Sampling {
    let v_max_length = length(neighborhood.velocity);
    let center_length = max(length(center.xy), MIN_BLUR_RADIUS);

    var nearby = neighborhood;
    if length(across.velocity) >= MIN_BLUR_RADIUS {
        nearby = across;
    }
    let nearby_length = length(nearby.velocity);
    var direction = nearby.velocity / nearby_length;
    var curvature = nearby.curvature;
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

fn crosses(v_max: vec2<f32>, across: vec2<f32>) -> bool {
    let area = cross_2d(v_max, across);
    return area * area
        > MIN_CROSSING_SIN * MIN_CROSSING_SIN * dot(v_max, v_max) * dot(across, across);
}

fn same_sampling(dominant: Sampling, own: Sampling) -> f32 {
    return smoothstep(0.95, 1.0, abs(dot(dominant.direction, own.direction)))
        * smoothstep(0.5, 1.0, own.extent / dominant.extent);
}

/// Where a fast background shows, its velocity is both the dominant one and the pixel's own.
/// Sampling along it twice would miss the blur of anything slower that moves another way, which
/// would end at its silhouette as if it stood still. This replaces the dominant velocity and not
/// the pixel's own, whose curvature is more exact than that of a tile.
fn replace_dominant_with_across(
    dominant: Sampling,
    own: Sampling,
    across: CurvedVelocity,
    center_moving: f32,
    dither: f32,
) -> bool {
    let across_length = length(across.velocity);
    if across_length < MIN_BLUR_RADIUS {
        return false;
    }
    let crossing_sin = abs(cross_2d(own.direction, across.velocity)) / across_length;
    let crossing = smoothstep(MIN_CROSSING_SIN, 3.0 * MIN_CROSSING_SIN, crossing_sin);
    return dither < same_sampling(dominant, own) * center_moving * crossing;
}

/// At quarter resolution, the upsampling shows slow pixels in full detail. Blending in their own
/// blur here would add it to that, as if it was something else passing over them.
fn without_slow_blur(blur: vec4<f32>, center_color: vec4<f32>, velocity: vec2<f32>) -> vec4<f32> {
    @if(QUARTER_RESOLUTION) {
        return mix(blur, center_color, static_weight(velocity));
    }
    return blur;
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

    // `position` and not `p`, because skipping texels would lose how evenly the noise is spread.
    let tile_jitter = tile_noise(floor(position.xy));
    let tile = jittered_tile(p, tile_jitter);
    let neighborhood = tile_velocity_at(textureLoad(neighbor_max_velocity, tile, 0), tile, p);
    let v_max = neighborhood.velocity;
    let v_max_length = length(v_max);
    if v_max_length < MIN_BLUR_RADIUS {
        return gathered(center_color, 0.0);
    }

    var sample_count = gather_sample_count(v_max_length);
    let center = source_prepared(p);
    let smoothing =
        smoothing_path(center, v_max, v_max_length, neighborhood.curvature, f32(sample_count));
    let noise = sample_noise(floor(position.xy), smoothing.direction);

    let across_tile = textureLoad(cross_neighbor_max_velocity, tile, 0);
    if !crosses(v_max, across_tile.xy) && uniform_motion_along(p, v_max, v_max_length) {
        @if(QUARTER_RESOLUTION) {
            let v_max_static = static_weight(v_max);
            if v_max_static == 1.0 {
                return gathered(center_color, 0.0);
            }
            let blur = uniform_blur(p, center_color, neighborhood, sample_count, noise);
            return gathered(without_slow_blur(blur, center_color, v_max), 1.0 - v_max_static);
        }
        return gathered(uniform_blur(p, center_color, neighborhood, sample_count, noise), 1.0);
    }

    let center_length = max(length(center.xy), MIN_BLUR_RADIUS);
    let center_moving = saturate((center_length - MIN_BLUR_RADIUS) / CENTER_DIRECTION_THRESHOLD);
    let across = tile_velocity_at(across_tile, tile, p);
    let own = center_sampling(center, center_moving, neighborhood, across);
    var dominant = Sampling(v_max / v_max_length, v_max_length, neighborhood.curvature);
    if replace_dominant_with_across(dominant, own, across, center_moving, tile_jitter) {
        let across_length = length(across.velocity);
        dominant = Sampling(across.velocity / across_length, across_length, across.curvature);
    }

    let center_static = center_moving < 0.5;
    // Noise shows most where blur fades out over a static background. Not in `gather_sample_count`,
    // because that would also halve how far the smoothing reaches.
    if center_static {
        sample_count *= 2u;
    }
    let strata = 0.5 * f32(sample_count);
    // Half a stratum apart, so that where both directions are the same, their samples are evenly
    // spaced. In pairs like this, x is for the dominant direction, and y for the center's.
    let offsets = vec2(noise, fract(noise + 0.5));

    let center_arc = arc_from_prepared(center);

    var ground_sampling = dominant;
    if !center_static {
        ground_sampling = own;
    }
    let inverse_height = inverse_orthographic_height();
    let ground = find_ground(
        p,
        center,
        ground_sampling.direction,
        ground_sampling.extent,
        inverse_height,
    );
    // The gradient of the ground across `ground_sampling.direction` is unknown.
    let ground_known = smoothstep(vec2(0.95), vec2(1.0), abs(vec2(
        dot(ground_sampling.direction, dominant.direction),
        dot(ground_sampling.direction, own.direction),
    )));
    let center_is_ground = ground_known * ground.center_is_ground * center_moving;
    let center_slides_over_ground = ground_known * ground.center_slides_over_ground;
    let near_ground = any(max(center_is_ground, center_slides_over_ground) > vec2(0.0));

    // The background is normalized separately, because normalizing both together makes silhouettes
    // jump.
    var foreground_sum = vec4(0.0);
    var foreground_weight = 0.0;
    var foreground_smoothing_speed = 0.0;
    var foreground_coverage = vec2(0.0);
    // The center only fills in when no sample reaches the pixel. As a full sample, it would make a
    // moving object stronger inside its silhouette than outside.
    var background_sum = center_color * 1e-3;
    var background_weight = 1e-3;
    // What is hidden behind the center is filled in from beside it. Weighted by the inverse square
    // of the distance, the samples beyond an edge at distance `d` add up to `1 / d`, which
    // interpolates linearly between the edges on both sides. A plain average (Jimenez 2014) shows
    // distant colors inside the silhouette, which makes it stand out.
    var hidden_sum = vec4(0.0);
    var hidden_nearness = 0.0;
    var hidden_weight = 0.0;

    for (var i = 0u; i < sample_count; i++) {
        let along_center = (i & 1u) == 1u;
        let t = mix(-1.0, 1.0, (f32(i / 2u) + select(offsets.x, offsets.y, along_center)) / strata);
        let direction = select(dominant.direction, own.direction, along_center);
        let extent = select(dominant.extent, own.extent, along_center);
        let curvature = select(dominant.curvature, own.curvature, along_center);
        let sample_distance = abs(t) * extent;
        let offset = arc_offset(direction, t * extent, curvature);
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
        // spread over `2 extent`, so weight by their ratio. Static samples keep a weight of one:
        // they are the surface beside the pixel.
        let passing_moving = saturate(passing_length - MIN_BLUR_RADIUS);
        let density = mix(1.0, min(extent / passing_length, MAX_DENSITY), passing_moving);
        let hits = saturate((MAX_HIT_DISTANCE - abs(passing.signed_miss)) / FULL_HIT_DISTANCE);
        let passes = blur_reaches(passing_distance, passing_length) * hits * density;
        // At the same depth, a sample is half in front and half behind. That is the center's own
        // surface, so its half in front belongs to the background layer. As coverage, it would
        // dilute what is really in front.
        let in_front = depth_in_front(center.z, passing.data.z);
        let half_in_front = min(in_front, 1.0 - in_front);
        var front = (in_front - half_in_front) * passes;
        let beside = half_in_front * passes * center_moving;

        // A sample behind shows through only where the center's own path crosses it: something
        // spinning does not uncover what is behind it. The slack is for a dominant velocity that is
        // a few degrees off the center's own.
        let is_behind = 1.0 - depth_in_front(center.z, sample_data.z);
        let center_miss = abs(signed_arc_distance(center_arc, vec2<f32>(sample_coords - p)));
        let uncovers = saturate(2.0 - center_miss / (1.0 + 0.1 * sample_distance));
        var shows_behind =
            is_behind * blur_reaches(sample_distance, center_length) * center_moving * uncovers;
        // The center only uncovers what it moves relative to. Squared, because the sides of
        // something that spins also move a little relative to each other.
        let relative = sample_data.xy - center.xy;
        let uncovered = saturate(dot(relative, relative) / (center_length * center_length));
        if near_ground {
            let passing_offset = vec2<f32>(passing.coords - p);
            let passing_height =
                height_above(ground, passing_offset, passing.data.z, inverse_height);
            let is_ground_under_center = is_ground(passing_height)
                * select(center_slides_over_ground.x, center_slides_over_ground.y, along_center);
            front *= 1.0 - is_ground_under_center;
            let sample_offset = vec2<f32>(sample_coords - p);
            let sample_height = height_above(ground, sample_offset, sample_data.z, inverse_height);
            let stands_on_center = select(center_is_ground.x, center_is_ground.y, along_center)
                * stands_on_ground(sample_height)
                * uncovered;
            shows_behind *= 1.0 - stands_on_center;
        }
        // Zero at the same depth, because the center's own surface is not hidden behind it.
        let well_behind = saturate(2.0 - 1.0 / max(is_behind, 0.5));
        let hidden = shows_behind * well_behind * uncovered;
        // A sample stands for everything within half a stratum of it.
        let nearest = max(sample_distance, max(extent / strata, 1.0));
        let nearness = hidden / (nearest * nearest);

        foreground_sum += passing_color * front;
        foreground_weight += front;
        foreground_smoothing_speed += front * abs(dot(passing.data.xy, smoothing.direction));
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
    let background_color =
        without_slow_blur(background_sum / background_weight, center_color, center.xy);
    let color = mix(background_color, foreground_color, coverage);
    @if(HALF_RESOLUTION || QUARTER_RESOLUTION) {
        let relative_speed =
            foreground_smoothing_speed / max(foreground_weight, 1e-6) / smoothing.blur_radius;
        let reach = foreground_reach(relative_speed, coverage, foreground_color.rgb, color.rgb);
        return gathered(color, mix(reach, coverage, static_weight(center.xy)));
    }
    return color;
}

// -------------------------------------------------------------------------------------------------
// Averages the gather's noise along the blur. Motion blur runs after temporal anti-aliasing, so
// nothing else would remove that noise.
// -------------------------------------------------------------------------------------------------

/// In strata to each side of the pixel. The gather jitters its samples by up to one stratum, so
/// averaging over a whole one integrates the blur between them. At full resolution, that still
/// leaves grain in the blur of fine detail such as foliage, so take two.
const FULL_WINDOW: f32 = 1.0;
const LOW_WINDOW: f32 = 0.5;
/// To each side of the center. It takes many to average out a small bright object that only some of
/// the gather's samples hit.
const MAX_FULL_TAPS: i32 = 8;
/// Enough to not skip any blurred pixel in the longest blur at 4K with the default settings, which
/// would leave its noise as grain.
const MAX_LOW_TAPS: i32 = 16;

/// In pixels. Samples closer together leave little noise to smooth.
const MIN_STRATUM_LENGTH: f32 = 1.5;
/// In pixels. Below full resolution, the grid of the blurred pixels would show with less.
const MIN_REACH: f32 = f32(RES_SCALE);

/// Darkening carries over as the fraction of the neighbor's color that was replaced, because
/// subtracting a bright neighbor's loss from a dim pixel would push it below black.
fn blur_from_neighbor(blurred: vec4<f32>, sharp: vec4<f32>, center: vec4<f32>) -> vec4<f32> {
    let difference = blurred - sharp;
    let replaced = saturate(-difference / max(sharp, vec4(1e-4)));
    return select(difference, -replaced * center, difference < vec4(0.0));
}

/// In pixels. The window spans the same number of strata of this surface's own blur, because going
/// farther would blur it a second time.
fn smoothing_reach(
    velocity: vec2<f32>,
    direction: vec2<f32>,
    sample_count: f32,
    window: f32,
) -> f32 {
    return window * stratum_length(abs(dot(velocity, direction)), sample_count) + MIN_REACH;
}

/// Silhouettes are smoothed across too, because the gather already blends both sides. But only as
/// far as the reach of the surface in front, because its blur spreads over what is behind it.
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

/// Ahead (xy) and behind (zw). Along a straight line, this would blur spinning things outward. A
/// parabola is close enough to the arc, because a stratum is a small part of the blur.
fn smoothing_offsets(path: SmoothingPath, distance: f32) -> vec4<i32> {
    let along = path.direction * distance;
    let bend = perpendicular(path.direction) * (0.5 * path.curvature * distance * distance);
    return vec4<i32>(round(vec4(bend + along, bend - along)));
}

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
    let v_max = dominant.velocity;
    let v_max_length = length(v_max);
    let sample_count = f32(gather_sample_count(v_max_length));
    let path =
        smoothing_path(center, v_max, v_max_length, dominant.curvature, sample_count);
    if path.stratum_length < MIN_STRATUM_LENGTH {
        return textureLoad(gathered_blur, p, 0);
    }
    var blurred = vec4(0.0);
    var blurred_weight = 0.0;
    // From static neighbors only: subtracting the sharp color of a moving neighbor (a bright
    // projectile) would leave a dark gap around it. Whatever their depth: leaving out those in
    // front leaves gaps along the edges of bright streaks.
    var added = vec4(0.0);
    var added_weight = 0.0;
    let center_reach = smoothing_reach(center.xy, path.direction, sample_count, FULL_WINDOW);
    let radius = FULL_WINDOW * path.stratum_length;
    let taps = clamp(i32(radius / 3.0), 2, MAX_FULL_TAPS);
    for (var i = 0; i <= taps; i++) {
        let t = f32(i) / f32(taps);
        // Fades to half, so that windows a stratum apart add up evenly, which cancels the noise.
        // The ends count half like in the trapezoid rule, and so does the center, which is read
        // twice.
        let window = (1.0 - t * 0.5) * select(1.0, 0.5, i == 0 || i == taps);
        let distance = t * radius;
        let offsets = smoothing_offsets(path, distance);
        let plus = clamp_to_viewport(p + offsets.xy);
        let minus = clamp_to_viewport(p + offsets.zw);
        let blurred_plus = textureLoad(gathered_blur, plus, 0);
        let blurred_minus = textureLoad(gathered_blur, minus, 0);
        let prepared_plus = textureLoad(prepared, plus, 0);
        let prepared_minus = textureLoad(prepared, minus, 0);
        let plus_reach =
            smoothing_reach(prepared_plus.xy, path.direction, sample_count, FULL_WINDOW);
        let plus_weight =
            smoothing_weight(center_reach, plus_reach, center.z, prepared_plus.z, distance);
        let minus_reach =
            smoothing_reach(prepared_minus.xy, path.direction, sample_count, FULL_WINDOW);
        let minus_weight =
            smoothing_weight(center_reach, minus_reach, center.z, prepared_minus.z, distance);
        blurred += (blurred_plus * plus_weight + blurred_minus * minus_weight) * window;
        blurred_weight += (plus_weight + minus_weight) * window;
        // A pair counts only as much as its weaker tap, so that the window stays centered at a
        // silhouette: averaging only the taps on the outer side, where the blur fades, would make
        // it fainter right next to the object.
        let pair_weight =
            window * min(static_weight(prepared_plus.xy), static_weight(prepared_minus.xy));
        added += (blur_from_neighbor(blurred_plus, scene_color(plus), center_color)
            + blur_from_neighbor(blurred_minus, scene_color(minus), center_color)) * pair_weight;
        added_weight += 2.0 * pair_weight;
    }
    let color = mix(
        blurred / blurred_weight,
        center_color + added / max(added_weight, 1e-6),
        static_weight(center.xy),
    );
    return vec4(max(color.rgb, vec3(0.0)), saturate(color.a));
}

struct SmoothedBlur {
    /// In alpha, how much `layer_over_static` is known.
    @location(0) blurred: vec4<f32>,
    /// Color premultiplied by coverage in alpha, and both by how much they are known.
    @location(1) layer_over_static: vec4<f32>,
}

struct Tap {
    blurred: vec3<f32>,
    foreground_reach: f32,
    velocity: vec2<f32>,
    depth: f32,
    layer_over_static: vec4<f32>,
    static_weight: f32,
}

fn layer_over_static(gathered: vec4<f32>, sharp: vec3<f32>) -> vec4<f32> {
    return vec4(max(gathered.rgb - (1.0 - gathered.a) * sharp, vec3(0.0)), gathered.a);
}

/// Not interpolated: where only some of the four blurred pixels around `q` have something slow and
/// bright in front, their interpolated color is still mostly its light, while their interpolated
/// reach would let that spread.
/// On static pixels, alpha is coverage instead. Leaving those out made nothing better.
fn smallest_reach(q: vec2<i32>, blur_size: vec2<i32>) -> f32 {
    // Not `textureGather`, which WebGL2 does not have.
    let a = q / RES_SCALE;
    let b = min(a + 1, blur_size - 1);
    return min(
        min(textureLoad(gathered_blur, a, 0).a, textureLoad(gathered_blur, b, 0).a),
        min(
            textureLoad(gathered_blur, vec2(a.x, b.y), 0).a,
            textureLoad(gathered_blur, vec2(b.x, a.y), 0).a,
        ),
    );
}

/// Not for taps in front of the center. Those are on what is blurred over it, so `smoothing_weight`
/// already takes their speed into account.
fn foreground_tap_weight(
    tap: Tap,
    center_depth: f32,
    stratum_length: f32,
    distance: f32,
) -> f32 {
    let reach = tap.foreground_reach * LOW_WINDOW * stratum_length + MIN_REACH;
    let moving_not_in_front = (1.0 - tap.static_weight) * not_in_front(center_depth, tap.depth);
    return mix(1.0, saturate(reach - distance), moving_not_in_front);
}

/// Interpolating leaves less noise, but a static center has to tell surfaces apart, and halfway
/// between two, the blur is a mix of both.
fn read_tap(position: vec2<i32>, center_static: bool, blur_size: vec2<i32>) -> Tap {
    let snapped = (position + RES_SCALE / 2) / RES_SCALE * RES_SCALE;
    let nearest = clamp_to_viewport(select(position, snapped, center_static));
    let q = min(nearest, (blur_size - 1) * RES_SCALE);
    let surface = source_prepared(q);
    let uv = (vec2<f32>(q) / f32(RES_SCALE) + 0.5) / vec2<f32>(blur_size);
    let gathered = textureSampleLevel(gathered_blur, linear_sampler, uv, 0.0);
    var tap: Tap;
    tap.blurred = gathered.rgb;
    tap.foreground_reach = smallest_reach(q, blur_size);
    tap.velocity = surface.xy;
    tap.depth = surface.z;
    tap.layer_over_static = layer_over_static(gathered, source_color(q).rgb);
    tap.static_weight = static_weight(surface.xy);
    return tap;
}

@fragment
fn smooth_low(@builtin(position) position: vec4<f32>) -> SmoothedBlur {
    let blur_size = vec2<i32>(textureDimensions(gathered_blur));
    let block = vec2<i32>(position.xy);
    let p = block_pixel(block);
    let gathered = textureLoad(gathered_blur, block, 0);
    let tile = neighborhood_tile(p);
    let tile_data = textureLoad(neighbor_max_velocity, tile, 0);
    if length(tile_data.xy) < MIN_BLUR_RADIUS || !block_near_viewport(block) {
        return SmoothedBlur(vec4(gathered.rgb, 1.0), vec4(0.0));
    }

    let center = source_prepared(p);
    let center_static = static_weight(center.xy);
    let dominant = tile_velocity_at(tile_data, tile, p);
    let v_max = dominant.velocity;
    let v_max_length = length(v_max);
    let sample_count = f32(gather_sample_count(v_max_length));
    let path =
        smoothing_path(center, v_max, v_max_length, dominant.curvature, sample_count);

    var blurred = gathered.rgb;
    var blurred_weight = 1.0;
    var layer = layer_over_static(gathered, source_color(p).rgb) * center_static;
    var layer_weight = center_static;
    if path.stratum_length >= MIN_STRATUM_LENGTH {
        let radius = max(LOW_WINDOW * path.stratum_length, f32(RES_SCALE));
        let center_reach = smoothing_reach(center.xy, path.direction, sample_count, LOW_WINDOW);
        let taps = clamp(i32(ceil(radius / f32(RES_SCALE))), 1, MAX_LOW_TAPS);
        for (var i = 1; i <= taps; i++) {
            let distance = f32(i) / f32(taps) * radius;
            // The trapezoid rule.
            let window = select(1.0, 0.5, i == taps);
            let offsets = smoothing_offsets(path, distance);
            let plus = read_tap(p + offsets.xy, center_static >= 0.5, blur_size);
            let minus = read_tap(p + offsets.zw, center_static >= 0.5, blur_size);
            let plus_reach =
                smoothing_reach(plus.velocity, path.direction, sample_count, LOW_WINDOW);
            let plus_weight = window
                * smoothing_weight(center_reach, plus_reach, center.z, plus.depth, distance)
                * foreground_tap_weight(plus, center.z, path.stratum_length, distance);
            let minus_reach =
                smoothing_reach(minus.velocity, path.direction, sample_count, LOW_WINDOW);
            let minus_weight = window
                * smoothing_weight(center_reach, minus_reach, center.z, minus.depth, distance)
                * foreground_tap_weight(minus, center.z, path.stratum_length, distance);
            blurred += plus.blurred * plus_weight + minus.blurred * minus_weight;
            blurred_weight += plus_weight + minus_weight;
            let plus_static = plus.static_weight * not_in_front(center.z, plus.depth);
            let minus_static = minus.static_weight * not_in_front(center.z, minus.depth);
            let pair_weight = window * min(plus_static, minus_static);
            layer += (plus.layer_over_static + minus.layer_over_static) * pair_weight;
            layer_weight += 2.0 * pair_weight;
        }
    }
    let known = saturate(layer_weight);
    return SmoothedBlur(
        vec4(blurred / blurred_weight, known),
        layer * (known / max(layer_weight, 1e-6)),
    );
}

// -------------------------------------------------------------------------------------------------
// Combines the smoothed lower resolution blur with the full resolution image.
// -------------------------------------------------------------------------------------------------

/// Without this, everything beside something much brighter than white would be white too, and show
/// the grid of the blurred pixels. At half resolution, that grid is fine enough to barely show.
fn brightness_weight(color: vec3<f32>) -> f32 {
    @if(QUARTER_RESOLUTION) {
        return 1.0 / (1.0 + max(color.r, max(color.g, color.b)));
    }
    return 1.0;
}

fn blur_uv(p: vec2<i32>) -> vec2<f32> {
    // Blurred pixel `q` is at full resolution pixel `q * RES_SCALE`, and not at the center of its
    // block.
    return (vec2<f32>(p) / f32(RES_SCALE) + 0.5) / vec2<f32>(textureDimensions(smoothed_blur));
}

@if(QUARTER_RESOLUTION)
fn bilinear_with_brightness_weight(p: vec2<i32>) -> vec3<f32> {
    let blur_size = vec2<i32>(textureDimensions(smoothed_blur));
    let base = p / RES_SCALE;
    let f = vec2<f32>(p - base * RES_SCALE) / f32(RES_SCALE);
    var sum = vec3(0.0);
    var sum_weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2(i & 1, i >> 1u);
        let share = mix(1.0 - f, f, vec2<f32>(corner));
        let color = textureLoad(smoothed_blur, min(base + corner, blur_size - 1), 0).rgb;
        let weight = share.x * share.y * brightness_weight(color);
        sum += color * weight;
        sum_weight += weight;
    }
    return sum / sum_weight;
}

fn layer_not_in_front(p: vec2<i32>, depth: f32) -> vec4<f32> {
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
        // More than zero, for pixels with something in front on all sides.
        let weight = share.x * share.y * (not_in_front(depth, q_depth) + 1e-3)
            * brightness_weight(layer.rgb);
        sum += layer * weight;
        known += textureLoad(smoothed_blur, q, 0).a * weight;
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
    var blurred = textureSampleLevel(smoothed_blur, linear_sampler, blur_uv(p), 0.0);
    let center = textureLoad(prepared, p, 0);
    var keep_detail = static_weight(center.xy);
    let layer_known = blurred.a;
    // An unknown layer is zero, which would leave the pixel sharp.
    if layer_known <= 1e-3 {
        keep_detail = 0.0;
    }
    var over = sharp.rgb;
    if keep_detail > 0.0 {
        let nearby = textureSampleLevel(smoothed_layer, linear_sampler, blur_uv(p), 0.0);
        if any(nearby != vec4(0.0)) {
            let layer = layer_not_in_front(p, center.z);
            over = sharp.rgb * (1.0 - layer.a) + layer.rgb;
        } else if keep_detail == 1.0 {
            return sharp;
        }
    }
    @if(QUARTER_RESOLUTION) {
        blurred = vec4(bilinear_with_brightness_weight(p), blurred.a);
    }
    return vec4(max(mix(blurred.rgb, over, keep_detail), vec3(0.0)), sharp.a);
}
