#!/usr/bin/env python3
"""Builds the old-vs-new motion blur report from scratch: renders every scene with both filters,
scores them against ground truth, times them, encodes the clips and writes `out/index.html`.

    python3 report/build.py [--only render,shutter,gt,score,spin,timing,encode,html] [--force]

Everything expensive is cached in `report/cache`, keyed on what it depends on (the eval binary, the
shader and the settings), so a rebuild only redoes what changed. Ground truth is keyed on the scene
alone, since it renders without blur: delete `cache/gt/<scene>` to capture it again.

Needs: a release build of `examples/motion_blur_eval`, Python 3 with numpy, Pillow and
imageio-ffmpeg (set MB_PYTHON or run with such an interpreter), and a C compiler.
"""
import argparse, hashlib, json, math, os, re, shutil, statistics, statistics, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
CRATE = HERE.parent
EVAL = CRATE / 'target/release/examples/motion_blur_eval'
CACHE = HERE / 'cache'
OUT = HERE / 'out'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = '/System/Library/Fonts/Helvetica.ttc'

# Filter configurations. `new` is the default: half resolution, 8 samples.
CONFIGS = {
    'old': {'MB_IMPL': 'old'},
    'new': {'MB_IMPL': 'new', 'MB_HALFRES': '1', 'MB_HISTORY': '1'},
    'full': {'MB_IMPL': 'new', 'MB_HISTORY': '1'},
    'nohist': {'MB_IMPL': 'new', 'MB_HALFRES': '1'},
}

# The showcase: every clip at 60 fps with a 360 degree shutter, open the whole frame, for more blur
# than the plugin's default 180 degrees. Scene time
# runs at 60 eval frames per second times MB_TIMESCALE, so a time scale of 1 is real time at 60 fps.
CLIP_FPS = 60
CLIP_ENV = {'MB_TIMESCALE': str(60 / CLIP_FPS), 'MB_SHUTTER': '1.0', 'MB_MSAA': '1', 'MB_SPARSE': '1'}
CLIP_SHUTTER_DEG = round(float(CLIP_ENV['MB_SHUTTER']) * 360)
# The motion graphics clip's quadrant disc peaks at 6480 degrees a second (see the eval).
QUAD_PEAK_DEG = round(6480 / CLIP_FPS)
CLIP_NEW = CONFIGS['new']
# The wheel clip's car accelerates at ROLL_ACCEL from rest (see the eval), its wheels 0.4834 m in
# radius: each frame is stamped with how far they turn in it.
ROLL_ACCEL, WHEEL_RADIUS = 6.25, 0.4834
WHEEL_TOP_DEG = round(math.degrees(ROLL_ACCEL * 4 / WHEEL_RADIUS / CLIP_FPS))

SHOWCASE = [
    # (id, eval scene, first frame, last frame, title, caption). Frames are counted at 60 fps;
    # `clip_frames` gives the eval frames that cover the same time at CLIP_FPS.
    ('motion', 'motion', 1, 240, 'Motion graphics', 'Flat 2D shapes under an orthographic camera: a propeller that spins up from rest and back down, sliding bars, a ball bouncing off the edges, a disc in four coloured quadrants that spins up faster still, and a logo sting. Loops every 4 s.'),
    ('wheel', 'wheel', 1, 240, 'Spinning wheels', f'A Porsche 911 accelerating from a standstill, the camera tracking alongside: over 4 s its wheels spin up from still to {WHEEL_TOP_DEG}&deg; a frame, shown in the corner, so you can see where each filter gives out.'),
    ('tracers', 'tracers', 50, 130, 'Tracers', 'Coloured rounds crossing the sky past a static camera.'),
    ('run', 'run', 20, 100, 'Runner, close up', 'A runner passing just in front of the camera.'),
    ('turn', 'car_turn', 32, 92, 'Car turn', 'A race car cornering at 30 m/s past a static camera.'),
    ('jet', 'jet', 37, 87, 'Jet pass', 'A MiG-23 passing at 250 m/s.'),
    ('blast', 'destruction', 14, 90, 'Blast', 'Blocks flung out of an explosion against the sky.'),
    ('jettrack', 'jet_track', 30, 90, 'Tracking the jet', 'The camera turns to follow the jet.'),
    ('test', 'test', 80, 240, 'Test scene', 'A runner in place, a fast pillar and boxes over a plain wall, one flying at the camera, a propeller facing it and a patterned wheel turned away from it.'),
]



def clip_frames(a, b):
    """The eval frames that cover 60 fps frames a to b at CLIP_FPS. The eval anchors scene time
    on the middle of a run of shots, at 60 fps, and steps it by MB_TIMESCALE frames from there,
    so the middle stays put and the run shrinks around it."""
    m, h = (a + b) / 2, (b - a) / 2 * CLIP_FPS / 60
    return math.ceil(m - h), math.floor(m + h)


def clip_time(f, a, b):
    """Scene time in seconds of eval frame f in the run of shots a to b."""
    m = (a + b) / 2
    return (m + (f - m) * 60 / CLIP_FPS) / 60


def wheel_label(f, a, b):
    speed = ROLL_ACCEL * max(clip_time(f, a, b), 0.0)
    return f'{math.degrees(speed / WHEEL_RADIUS / CLIP_FPS):.0f}° a frame · {speed * 3.6:.0f} km/h'


# Text stamped in the corner of each frame of a clip, by frame.
CLIP_LABELS = {'wheel': wheel_label}

# Clips whose scene repeats exactly over the clip are stored this many times over, so the
# browser's restart at the end of the file, which holds a frame for a moment, comes less often.
LOOP_REPEAT = {'motion': 3}

# Shutter angle: the runner at 30 and 120 fps, with the blur following each
# frame's own motion (a 180 degree shutter), and with it sized for 30 fps whatever the frame rate,
# as Unreal does by default (`r.MotionBlur.TargetFPS` = 30), which at 120 fps is a 720 degree
# shutter. A clip at F fps uses a time scale of 60 / F. The eval anchors each run of frames at its
# middle frame, which shows the same instant at any time scale: every run is centered on eval frame
# SHUTTER_MID, when the runner passes the camera, and covers SHUTTER_SPAN seconds around it, each
# 120 fps frame shown for SHUTTER_HOLD seconds.
SHUTTER_SCENE = 'run'
SHUTTER_MID = 60
SHUTTER_SPAN = 0.2
SHUTTER_HOLD = 1 / 8
SHUTTER_CROP = (0, 0, 2560, 1440)
# (id, fps, shutter as a fraction of the frame)
SHUTTER_RUNS = [('s30', 30, '0.5'), ('s120', 120, '0.5'), ('s120fixed', 120, '2.0')]
# Rows of the grid: (label, left run, right run).
SHUTTER_GRID = [('30 fps', 's30', 's30'), ('120 fps', 's120', 's120fixed')]
SHUTTER_COLUMNS = ['Bevy: 180° shutter', 'Blur fixed at 30 fps (Unreal’s default)']
SHUTTER_ENV = {'MB_MSAA': '1', **CONFIGS['new']}

# Ground truth: each frame averaged from `n` unblurred renders spread over the default shutter.
GT_ENV = {'MB_HDR': '1', 'MB_HEADLESS': '1', 'MB_SPARSE': '1', 'MB_NOBLOOM': '1'}
GROUND_TRUTH = [
    # (eval scene, title, frames, sub-frames)
    ('test', 'Test scene', [60, 67], 64),
    ('tracers', 'Tracers', [60], 64),
    ('car_turn', 'Car turn', [60], 32),
    ('jet_track', 'Tracking the jet', [60], 64),
]
# Score runs per configuration: the new filter's noise depends on the frame, so average a few.
SCORE_RUNS = {'old': 1, 'new': 2, 'full': 2, 'nohist': 2}
# Comparison sheets: (eval scene, frame, crop x0 y0 x1 y1, caption).
SHEETS = [
    ('tracers', 60, (700, 240, 1860, 940),
     'Tracers, frame 60. The new streaks match the truth in position and length; the old filter leaves each round a ball.'),
]

# Spinning disc: a polar checker turning at a constant rate, which a straight blur cuts across.
# Ground truth averages the whole of a 360° shutter; the filters run with the blur cap off.
SPIN_ENV = {**GT_ENV, 'MB_SCENE': 'disc', 'MB_SHOTS': '60', 'MB_TIMESCALE': '1.0', 'MB_SHUTTER': '1.0'}
SPIN_SPEEDS = [99, 48, 24, 12]  # degrees a frame; the sheet shows the first
# (degrees a frame, degrees the disc leans back): seen as an ellipse, whose points follow no circle.
# Scored and logged, but not on the page.
SPIN_TILTED = [(24, 60), (24, 80), (99, 60), (99, 80)]
# The disc is unlit, seen face on and spins rigidly about the middle of the frame, so its ground
# truth is the sharp frame averaged over the turn the shutter spans: one render instead of one per
# instant. It matches ground truth from 32 rendered instants at 24 degrees a frame to 1.1 RMSE, most
# of which is the coarser time steps of the rendered one.
SPIN_CENTER, SPIN_RADIUS = (1280.0, 720.0), 608.0  # 3.8 of the 9 units the view is tall
SPIN_CONFIGS = [('old', 'Old', CONFIGS['old']), ('nohist', 'New, no velocity history', CONFIGS['nohist']),
                ('new', 'New (default)', CONFIGS['new'])]
RIM_FULL = ('full', 'New, full res', CONFIGS['full'])
SPIN_CROP = (0, 0, 2560, 1440)  # the whole frame

# GPU timing: median over 400 frames.
# Each configuration is timed this many times; the lowest median is kept.
TIMING_ROUNDS = 2
TEXT_MACHINE = 'M5 MacBook Air'  # whose timings the page's text quotes
# Seconds of rest before each timing: a laptop without a fan slows down by up to 50% as it heats up.
TIMING_REST = 20
# Results per machine, kept in the repository so the page can show machines other than this one.
# The timing stage writes this machine's entry.
TIMING_RESULTS = HERE / 'timing.json'
TIMING = [('tracers', 'Tracers, static camera'), ('test', 'Test scene'), ('jet_track', 'Tracking the jet, whole screen moving'),
          ('wheel', 'Spinning wheels, close up')]


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def file_hash(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


_inputs = None
# Renders are keyed on what they depend on, not on the eval binary, which changes with any edit
# to any scene. Bump a scene's entry when its code in the eval changes, and EVAL_EPOCH when code
# every scene shares does (capture, clock, lighting, the camera).
EVAL_EPOCH = 2
SCENE_EPOCH = {'motion': 5, 'wheel': 5, 'test': 4, 'disc': 2, 'run': 4, 'car_turn': 4}


def render_key(env):
    """Everything a render with eval settings `env` depends on: Bevy (pinned in Cargo.lock) and the
    scene, then for the new filter the plugin's source and the shader it loads at run time."""
    global _inputs
    if _inputs is None:
        # Comments are left out, so documenting the plugin doesn't re-render every clip.
        plugin = hashlib.sha1()
        for f in sorted((CRATE / 'src').glob('*')):
            code = [l for l in f.read_text().splitlines() if not l.strip().startswith('//')]
            plugin.update(f.name.encode() + '\n'.join(code).encode())
        _inputs = (file_hash(CRATE / 'Cargo.lock'), plugin.hexdigest())
    lock, plugin = _inputs
    new = env.get('MB_IMPL') != 'old' and 'MB_OFF' not in env
    scene = env.get('MB_SCENE', '')
    return f'{lock} e{EVAL_EPOCH} s{SCENE_EPOCH.get(scene, 1)} {plugin if new else "-"} ' + json.dumps(env, sort_keys=True)


def stamp_ok(d, key):
    s = d / '.stamp'
    return s.exists() and s.read_text() == key


def write_stamp(d, key):
    (d / '.stamp').write_text(key)


def run_eval(d, env, last_file=None, stall=300):
    """Runs the eval headless in `d`. It queues for the machine's GPU itself (gpuq), where one runs: it compiles
    and loads outside the queue, then renders in shared slots, or exclusive ones for timing
    (`MB_GPU_TIMING`). It exits by itself once its last shot is on disk; with `last_file`, a
    watchdog stops it if it is still running 15 s after that file last changed. It is killed if
    nothing new lands in `d` for `stall` seconds."""
    d.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, 'MB_HEADLESS': '1', 'BEVY_ASSET_ROOT': str(CRATE), **env}
    with open(d / 'run.log', 'w') as logf:
        p = subprocess.Popen(['nice', '-n', '15', str(EVAL)], cwd=d, env=full_env, stdout=logf, stderr=subprocess.STDOUT)
        last = time.monotonic()  # stops while the machine sleeps
        seen = 0
        while p.poll() is None:
            if last_file and (d / last_file).exists() and time.time() - (d / last_file).stat().st_mtime > 15:
                log(f'eval in {d} still running 15 s after its last shot: stopping it')
                p.terminate()
                break
            n = sum(1 for _ in d.iterdir())
            if n != seen:
                seen, last = n, time.monotonic()
            elif time.monotonic() - last > stall:
                p.kill()
                raise RuntimeError(f'eval made no progress for {stall} s in {d}')
            time.sleep(0.1)
        p.wait()


def frames_diff(old, new, a, b):
    """The worst mean absolute difference between two renders' frames a..b, or None when
    the old render is missing any of them."""
    worst = 0.0
    for f in range(a, b + 1):
        name = f'screenshot-f{f:03d}.png'
        if not (old / name).exists():
            return None
        x = np.asarray(Image.open(old / name).convert('RGB'), dtype=np.int16)
        y = np.asarray(Image.open(new / name).convert('RGB'), dtype=np.int16)
        if x.shape != y.shape:
            return None
        worst = max(worst, float(np.abs(x - y).mean()))
    return worst


def frames_hash(d, a, b):
    """What a clip's frames a..b hold: the hash of their PNG files."""
    h = hashlib.sha1()
    for f in range(a, b + 1):
        h.update(file_hash(d / f'screenshot-f{f:03d}.png').encode())
    return h.hexdigest()


def tool(name):
    """Compiles a C helper from `tools/` into the cache on first use."""
    exe = CACHE / 'bin' / name
    src = HERE / 'tools' / f'{name}.c'
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        exe.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['cc', '-O2', '-o', str(exe), str(src), '-lm'], check=True)
    return str(exe)


# ---------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------

def stage_render(force):
    for cid, scene, a, b, *_ in SHOWCASE:
        a, b = clip_frames(a, b)
        for cfg in ('old', 'new'):
            d = CACHE / 'frames' / cfg / cid
            env = {**CLIP_ENV, **(CLIP_NEW if cfg == 'new' else CONFIGS[cfg]), 'MB_SCENE': scene, 'MB_SHOTS': f'{a}-{b}'}
            key = render_key(env)
            if not force and stamp_ok(d, key):
                continue
            # Render beside the cached frames and report how far they moved. The new frames always
            # replace them: a change confined to a small part of the frame, such as a wheel, hardly
            # moves the frame's average, so no threshold on it can tell a change from the GPU's
            # run-to-run noise.
            tmp = d.with_name(cid + '.next')
            shutil.rmtree(tmp, ignore_errors=True)
            t0 = time.time()
            run_eval(tmp, env, last_file=f'screenshot-f{b:03d}.png')
            n = len(list(tmp.glob('screenshot-*.png')))
            if n != b - a + 1:
                raise RuntimeError(f'{cfg}/{cid}: {n} of {b - a + 1} frames, see {tmp}/run.log')
            diff = frames_diff(d, tmp, a, b)
            shutil.rmtree(d, ignore_errors=True)
            tmp.rename(d)
            verdict = 'new' if diff is None else f'worst frame {diff:.3f} from the last render'
            write_stamp(d, key)
            log(f'render {cfg}/{cid}: {n} frames in {time.time() - t0:.0f}s, {verdict}')


def shutter_frames(fps):
    """The eval frames of a run at `fps` that cover the clip: an odd count centered on
    SHUTTER_MID, so that every 30 fps frame falls on the same instant as a 120 fps one."""
    half = round(SHUTTER_SPAN * fps / 2)
    return SHUTTER_MID - half, SHUTTER_MID + half


def stage_shutter(force):
    """Renders each run of the shutter comparison, then lays them out two by two, stepping
    through the 120 fps frames in slow motion while the 30 fps frames hold for four of them."""
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    for cid, fps, shutter in SHUTTER_RUNS:
        d = CACHE / 'frames' / 'shutter' / cid
        a, b = shutter_frames(fps)
        env = {**SHUTTER_ENV, 'MB_SCENE': SHUTTER_SCENE, 'MB_TIMESCALE': str(60 / fps), 'MB_SHUTTER': shutter, 'MB_SHOTS': f'{a}-{b}'}
        key = render_key(env)
        if not force and stamp_ok(d, key):
            continue
        shutil.rmtree(d, ignore_errors=True)
        t0 = time.time()
        run_eval(d, env, last_file=f'screenshot-f{b:03d}.png')
        n = len(list(d.glob('screenshot-*.png')))
        if n != b - a + 1:
            raise RuntimeError(f'shutter/{cid}: {n} of {b - a + 1} frames, see {d}/run.log')
        write_stamp(d, key)
        log(f'shutter {cid}: {n} frames in {time.time() - t0:.0f}s')

    x0, y0, x1, y1 = SHUTTER_CROP
    scale = 0.4
    cw, ch = int((x1 - x0) * scale), int((y1 - y0) * scale)
    head, side, gap = 56, 150, 8
    font = ImageFont.truetype(FONT, 28)
    small = ImageFont.truetype(FONT, 24)
    # Each 30 fps frame is held from two 120 fps frames before its instant to one after, so the
    # two match at its instant.
    steps = 2 * round(SHUTTER_SPAN * 60) + 1
    frames = {cid: shutter_frames(fps)[0] for cid, fps, _ in SHUTTER_RUNS}
    fps_of = {cid: fps for cid, fps, _ in SHUTTER_RUNS}
    key = json.dumps([[(c, file_hash(CACHE / 'frames' / 'shutter' / c / '.stamp')) for c, _, _ in SHUTTER_RUNS],
                      SHUTTER_CROP, SHUTTER_GRID, SHUTTER_COLUMNS, SHUTTER_HOLD, scale])
    out = media / 'shutter.mp4'
    stamp = CACHE / 'encode' / 'shutter.stamp'
    if not force and out.exists() and stamp.exists() and stamp.read_text() == key:
        return
    tmp = CACHE / 'encode' / 'shutter'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    W = side + 2 * cw + gap
    H = head + 2 * ch + gap
    for i in range(steps):
        sheet = Image.new('RGB', (W + W % 2, H + H % 2), (0, 0, 0))
        d = ImageDraw.Draw(sheet)
        for c, label in enumerate(SHUTTER_COLUMNS):
            d.text((side + c * (cw + gap) + 12, 14), label, font=font, fill=(233, 243, 251))
        for r, (label, *cells) in enumerate(SHUTTER_GRID):
            y = head + r * (ch + gap)
            d.text((16, y + ch // 2 - 34), label, font=font, fill=(233, 243, 251))
            for c, cid in enumerate(cells):
                f = frames[cid] + (i + 2) * fps_of[cid] // 120 if fps_of[cid] < 120 else frames[cid] + i
                im = Image.open(CACHE / 'frames' / 'shutter' / cid / f'screenshot-f{f:03d}.png').convert('RGB')
                sheet.paste(im.crop(SHUTTER_CROP).resize((cw, ch), Image.LANCZOS), (side + c * (cw + gap), y))
            n = ((i + 2) * fps_of[cells[0]] // 120 if fps_of[cells[0]] < 120 else i) + 1
            d.text((16, y + ch // 2 + 4), f'frame {n}', font=small, fill=(159, 182, 204))
        sheet.save(tmp / f'{i:04d}.png')
        if i == 0:
            sheet.save(media / 'shutter.jpg', quality=85)
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-framerate', str(round(1 / SHUTTER_HOLD)), '-i', str(tmp / '%04d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'slow',
                    '-movflags', '+faststart', '-an', str(out)], check=True)
    shutil.rmtree(tmp)
    stamp.write_text(key)
    log(f'shutter grid: {steps} steps, {out.stat().st_size // 1024} KiB')


def stage_gt(force):
    for scene, _, frames, n in GROUND_TRUTH:
        d = CACHE / 'gt' / scene
        # Keyed on the scene too, so that changing it renders its ground truth again.
        key = json.dumps([scene, frames, n, GT_ENV], sort_keys=True) + f' e{EVAL_EPOCH} s{SCENE_EPOCH.get(scene, 1)}'
        if not force and stamp_ok(d, key):
            continue
        shutil.rmtree(d, ignore_errors=True)
        work = d / 'work'
        shots = ','.join(str(f) for f in frames)
        t0 = time.time()
        for k in range(n):
            offset = ((k + 0.5) / n - 0.5) * 0.25
            for f in work.glob('screenshot-*'):
                f.unlink()
            env = {**GT_ENV, 'MB_OFF': '1', 'MB_TIME_OFFSET': str(offset), 'MB_SCENE': scene, 'MB_SHOTS': shots}
            run_eval(work, env)
            for f in frames:
                shot = work / f'screenshot-f{f:03d}.hdr16'
                if subprocess.run([tool('hdracc'), str(d / f'f{f:03d}.acc'), str(shot)]).returncode != 0:
                    # A run cut short leaves a partial file: render this instant once more.
                    log(f'gt {scene}: instant {k} incomplete, rendering it again')
                    shot.unlink(missing_ok=True)
                    run_eval(work, env)
                    subprocess.run([tool('hdracc'), str(d / f'f{f:03d}.acc'), str(shot)], check=True)
        run_eval(d / 'sharp', {**GT_ENV, 'MB_OFF': '1', 'MB_SCENE': scene, 'MB_SHOTS': shots})
        shutil.rmtree(work)
        write_stamp(d, key)
        log(f'ground truth {scene}: {len(frames)} frames x {n} in {time.time() - t0:.0f}s')


# The motion clip again, against its ground truth: every frame rendered without blur at GTCLIP_SUBFRAMES
# instants across the shutter, averaged in HDR. Both are kept at half resolution to bound the cache.
GTCLIP_SCENE = 'motion'
GTCLIP_SUBFRAMES = 16
# The clip against ground truth keeps a 180 degree shutter, the plugin's default, whatever the
# showcase uses: the new filter and the truth only need to agree with each other.
GTCLIP_SHUTTER = 0.5
# Where the `motion` scene puts the propeller: its orthographic view is 16 units wide, and the
# hub sits 0.6 units above the middle. The blades reach 1.9 units out.
MOTION_VIEW_WIDTH = 16.0
PROPELLER_HUB = (0.0, 0.6)
PROFILE_RADII = (1.0, 1.5)


def gtclip_env(a, b):
    return {**GT_ENV, 'MB_TIMESCALE': CLIP_ENV['MB_TIMESCALE'], 'MB_SCENE': GTCLIP_SCENE, 'MB_SHOTS': f'{a}-{b}'}


def half_res(x):
    h, w = x.shape[0] // 2, x.shape[1] // 2
    return x[:2 * h, :2 * w, :3].reshape(h, 2, w, 2, 3).mean((1, 3))


def render_run(work, env, a, b, tries=3):
    """Renders shots a..b into `work`, again if a run ends with any of them missing."""
    for attempt in range(tries):
        shutil.rmtree(work, ignore_errors=True)
        run_eval(work, env, last_file=f'screenshot-f{b:03d}.hdr16')
        missing = [f for f in range(a, b + 1) if not (work / f'screenshot-f{f:03d}.hdr16').exists()]
        if not missing:
            return
        log(f'{len(missing)} shots missing from {work} (first f{missing[0]}): rendering again')
    raise RuntimeError(f'shots still missing from {work} after {tries} runs')


def stage_gtclip(force):
    a, b = clip_frames(1, 240)
    d = CACHE / 'gtclip'
    d.mkdir(parents=True, exist_ok=True)
    base = gtclip_env(a, b)
    n = b - a + 1
    work = d / 'work'
    gt_key = json.dumps([base, GTCLIP_SUBFRAMES, GTCLIP_SHUTTER, 'accum'], sort_keys=True) + f' e{EVAL_EPOCH} s{SCENE_EPOCH.get(GTCLIP_SCENE, 1)}'
    gt_stamp = d / 'gt.stamp'
    if force or not (gt_stamp.exists() and gt_stamp.read_text() == gt_key):
        t0 = time.time()
        # One run of the scene, M eval frames to each clip frame at 1/M of the time scale, with the
        # eval averaging the N of each M inside the open shutter: frame M*f + j shows clip frame f
        # at (j + 0.5) / M - 0.5 of a frame from its middle. The offset puts the anchor, the run's
        # middle frame, at the clip's own (see `Clock::t` in the eval).
        N = GTCLIP_SUBFRAMES
        M = round(N / GTCLIP_SHUTTER)
        s = float(base['MB_TIMESCALE'])
        anchor, anchor_m = (a + b) / 2, (a * M + (b + 1) * M - 1) / 2
        env = {**base, 'MB_OFF': '1', 'MB_SHOTS': f'{a * M}-{(b + 1) * M - 1}', 'MB_TIMESCALE': str(s / M),
               'MB_TIME_OFFSET': str((anchor - anchor_m) * M / s), 'MB_ACCUM': str(N), 'MB_ACCUM_STRIDE': str(M)}
        render_run(work, env, a, b)
        acc = None
        for i, f in enumerate(range(a, b + 1)):
            frame = half_res(load_hdr16(work / f'screenshot-f{f:03d}.hdr16'))
            if acc is None:
                acc = np.lib.format.open_memmap(d / 'gt.npy', 'w+', np.float32, (n,) + frame.shape)
            acc[i] = frame
        acc.flush()
        shutil.rmtree(work, ignore_errors=True)
        gt_stamp.write_text(gt_key)
        log(f'gtclip ground truth: {n} frames x {GTCLIP_SUBFRAMES} in {time.time() - t0:.0f}s')
    # The new filter through the same HDR capture, with bloom off like the ground truth: at its
    # defaults, and without velocity history.
    for name, cfg in (('new', CLIP_NEW), ('nohist', CONFIGS['nohist'])):
        env = {**base, **cfg, 'MB_SHUTTER': str(GTCLIP_SHUTTER)}
        key = render_key(env)
        stamp = d / f'{name}.stamp'
        if not force and stamp.exists() and stamp.read_text() == key:
            continue
        render_run(work, env, a, b)
        frames = None
        for i, f in enumerate(range(a, b + 1)):
            frame = half_res(load_hdr16(work / f'screenshot-f{f:03d}.hdr16'))
            if frames is None:
                frames = np.lib.format.open_memmap(d / f'{name}.npy', 'w+', np.float32, (n,) + frame.shape)
            frames[i] = frame
        frames.flush()
        shutil.rmtree(work, ignore_errors=True)
        stamp.write_text(key)
        log(f'gtclip {name} rendered')

    gt = np.load(d / 'gt.npy', mmap_mode='r')
    new = np.load(d / 'new.npy', mmap_mode='r')
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    # Ground truth stacked over new, for a split player like the one at the top of the page.
    repeat = LOOP_REPEAT.get(GTCLIP_SCENE, 1)
    key = file_hash(d / 'gt.stamp') + file_hash(d / 'new.stamp') + f'x{repeat}'
    estamp = CACHE / 'encode' / 'gtclip_ab.stamp'
    if force or not ((media / 'gtclip_ab.mp4').exists() and estamp.exists() and estamp.read_text() == key):
        img = lambda x: Image.fromarray(display(np.asarray(x)))
        encode_stacked(lambda i: (img(gt[i]), img(new[i])), n, 'gtclip', 20, repeat)
        estamp.write_text(key)


def propeller_profiles():
    """Coverage across one blade's blur at the propeller's fastest frame, ground truth and new:
    the amber blades' red minus blue, in linear light, around circles about the hub, with the
    three blades folded onto one."""
    d = CACHE / 'gtclip'
    gt = np.load(d / 'gt.npy', mmap_mode='r')
    new = np.load(d / 'new.npy', mmap_mode='r')
    h, w = gt.shape[1:3]
    scale = w / MOTION_VIEW_WIDTH
    cx, cy = w / 2 + PROPELLER_HUB[0] * scale, h / 2 - PROPELLER_HUB[1] * scale
    step = 0.5
    th = np.radians(np.arange(0, 360, step))
    def profile(im, r):
        x = (cx + r * scale * np.sin(th)).astype(int)
        y = (cy - r * scale * np.cos(th)).astype(int)
        v = np.asarray(im[y, x])
        return (v[:, 0] - v[:, 2]).reshape(3, -1).mean(0)
    # The fastest frame is the one whose blur covers the most of the circle.
    width = [(profile(gt[i], PROFILE_RADII[-1]) > 0.02).sum() for i in range(gt.shape[0])]
    i = int(np.argmax(width))
    out = []
    for r in PROFILE_RADII:
        g, nw = profile(gt[i], r), profile(new[i], r)
        # Center on the blur.
        c = np.angle((np.clip(g, 0, None) * np.exp(1j * 2 * np.pi * np.arange(len(g)) / len(g))).sum())
        shift = len(g) // 2 - int(round(c / (2 * np.pi) * len(g))) % len(g)
        out.append((r, np.roll(g, shift), np.roll(nw, shift)))
    return out, step


def profile_chart(caption):
    profiles, step = propeller_profiles()
    W, H, L, B, T = 440, 220, 44, 34, 14
    series = (('Ground truth', 'var(--ink)', ''), ('New', '#f0a050', ''))
    ymax = max(max(v.max() for v in vs) for _, *vs in profiles) * 1.1
    charts = []
    for r, *values in profiles:
        g = values[0]
        m = len(g)
        span = m * step
        def path(v):
            pts = [(L + (W - L - 8) * k / (m - 1), T + (H - T - B) * (1 - max(v[k], 0) / ymax)) for k in range(m)]
            return 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        ticks = ''.join(f'<line x1="{L + (W - L - 8) * (t + span / 2) / span:.1f}" x2="{L + (W - L - 8) * (t + span / 2) / span:.1f}" y1="{T}" y2="{H - B}" class="grid"/><text x="{L + (W - L - 8) * (t + span / 2) / span:.1f}" y="{H - B + 18}" text-anchor="middle">{t:+.0f}&deg;</text>'
                        for t in range(-int(span // 2) + 20, int(span // 2), 20))
        lines = ''.join(f'<path d="{path(v)}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{dash or "none"}"/>' for (_, col, dash), v in reversed(list(zip(series, values))))
        charts.append(f'<svg viewBox="0 0 {W} {H}" class="profile" role="img" aria-label="Blade coverage across the blur, {r:g} units from the hub">'
                      f'<text x="{L}" y="{T - 2}" class="t">{r:g} unit{"" if r == 1 else "s"} from the hub</text>{ticks}'
                      f'<line x1="{L}" x2="{W - 8}" y1="{H - B}" y2="{H - B}" class="axis"/>{lines}</svg>')
    legend = ''.join(f'<span><i style="background:{"repeating-linear-gradient(90deg," + col + " 0 4px,transparent 4px 6px)" if dash else col};height:3px;vertical-align:4px"></i>{name}</span>' for name, col, dash in series)
    rows = ''.join(f'<tr><td>{r:g}</td>' + ''.join(f'<td>{v.max():.2f}</td>' for v in vs) + ''.join(f'<td>{(v > 0.02).sum() * step:.0f}&deg;</td>' for v in vs) + '</tr>' for r, *vs in profiles)
    table = ('<details class="tv"><summary>Table</summary><div class="tw"><table><thead><tr><th>Radius (units)</th>' + ''.join(f'<th>Peak, {name[0].lower() + name[1:]}</th>' for name, _, _ in series) + ''.join(f'<th>Width, {name[0].lower() + name[1:]}</th>' for name, _, _ in series) + '</tr></thead><tbody>{rows}</tbody></table></div></details>')
    return f'<figure class="chart"><div class="legend">{legend}</div><div class="profiles">{"".join(charts)}</div><figcaption>{caption}</figcaption></figure>{table}'


def gtclip_error_chart(caption):
    """Error from the ground truth over the motion clip, frame by frame, with velocity history and
    without: the same colour, the second dashed."""
    d = CACHE / 'gtclip'
    gt = np.load(d / 'gt.npy', mmap_mode='r')
    runs = [('New', np.load(d / 'new.npy', mmap_mode='r'), ''), ('New, no velocity history', np.load(d / 'nohist.npy', mmap_mode='r'), '6 4')]
    color = '#f0a050'
    n = gt.shape[0]
    truth = [display(np.asarray(gt[i])).astype(np.float32) for i in range(n)]
    errors = [[float(np.sqrt(((display(np.asarray(frames[i])).astype(np.float32) - truth[i]) ** 2).mean())) for i in range(n)] for _, frames, _ in runs]
    seconds = n / CLIP_FPS
    W, H, L, R, T, B = 900, 300, 60, 16, 14, 40
    top_v = max(max(e) for e in errors)
    step = next(v for v in (1, 2, 5, 10, 20) if top_v / v <= 5)
    ymax = step * math.ceil(top_v / step)
    x = lambda i: L + (W - L - R) * i / (n - 1)
    y = lambda v: T + (H - T - B) * (1 - v / ymax)
    out = [f'<svg viewBox="0 0 {W} {H}" class="profile" role="img" aria-label="Error from ground truth over the motion graphics clip">']
    for k in range(int(ymax / step) + 1):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(k * step):.1f}" y2="{y(k * step):.1f}" class="grid"/><text x="{L - 8}" y="{y(k * step) + 4:.1f}" text-anchor="end">{k * step:g}</text>')
    for t in range(int(seconds) + 1):
        xi = x(min(t * CLIP_FPS, n - 1))
        out.append(f'<text x="{xi:.1f}" y="{H - B + 20}" text-anchor="middle">{t} s</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" class="axis"/>')
    for (_, _, dash), e in zip(runs, errors):
        pts = ' L'.join(f'{x(i):.1f},{y(v):.1f}' for i, v in enumerate(e))
        out.append(f'<path d="M{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash or "none"}"/>')
    out.append('</svg>')
    legend = ''.join(f'<span><i style="background:{"repeating-linear-gradient(90deg," + color + " 0 4px,transparent 4px 6px)" if dash else color};height:3px;vertical-align:4px"></i>{name}</span>' for name, _, dash in runs)
    rows = ''.join(f'<tr><td>{name}</td><td>{statistics.mean(e):.1f}</td><td>{max(e):.1f}</td></tr>' for (name, _, _), e in zip(runs, errors))
    table = f'<details class="tv"><summary>Table</summary><div class="tw"><table><thead><tr><th>Filter</th><th>Mean error</th><th>Worst frame</th></tr></thead><tbody>{rows}</tbody></table></div></details>'
    return f'<figure class="chart"><div class="legend">{legend}</div>{"".join(out)}<figcaption>{caption}</figcaption></figure>{table}', errors


def stage_score(force):
    """Scores each configuration against ground truth, keeping the HDR output of sheet frames."""
    keep = {(s, f) for s, f, *_ in SHEETS}
    for scene, _, frames, _ in GROUND_TRUTH:
        for cfg, runs in SCORE_RUNS.items():
            score_config(CACHE / 'score' / cfg / scene, CONFIGS[cfg], scene, frames, runs, force,
                         {f for s, f in keep if s == scene}, f'{cfg}/{scene}')


def score_config(d, cfg, scene, frames, runs, force, keep=(), name=''):
    """Scores the filter with settings `cfg` against the ground truth of `scene` at `frames`, `runs`
    times over, into d/scores.json; keeps the HDR output of the frames in `keep`."""
    gt = CACHE / 'gt' / scene
    env = {**GT_ENV, **cfg, 'MB_MAXBLUR': '1', 'MB_SCENE': scene, 'MB_SHOTS': ','.join(str(f) for f in frames)}
    key = render_key(env) + f' x{runs}'
    if not force and stamp_ok(d, key):
        return
    shutil.rmtree(d, ignore_errors=True)
    scores = {f: [] for f in frames}
    for r in range(runs):
        rd = d / f'run{r}'
        run_eval(rd, env)
        for f in frames:
            hdr = rd / f'screenshot-f{f:03d}.hdr16'
            out = subprocess.run([tool('hdrerr'), str(gt / 'sharp' / f'screenshot-f{f:03d}.hdr16'), str(hdr), '-',
                                  str(gt / f'f{f:03d}.acc')], check=True, capture_output=True, text=True).stdout
            scores[f].append({k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', out)})
            if r == 0 and f in keep:
                shutil.copy(hdr, d / hdr.name)
            hdr.unlink()
        shutil.rmtree(rd)
    (d / 'scores.json').write_text(json.dumps(scores))
    write_stamp(d, key)
    log(f'score {name}: ' + ', '.join(f'{f}: {statistics.mean(s["rmse"] for s in v):.2f}' for f, v in scores.items()))


def rotated_average(sharp, deg, n):
    """The disc in `sharp` averaged over `n` turns spread evenly across `deg` degrees."""
    h, w, _ = sharp.shape
    (cx, cy), r = SPIN_CENTER, SPIN_RADIUS
    x0, x1, y0, y1 = int(cx - r - 2), int(cx + r + 3), int(cy - r - 2), int(cy + r + 3)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
    acc = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    for k in range(n):
        a = math.radians(deg * ((k + 0.5) / n - 0.5))
        sx = math.cos(a) * dx - math.sin(a) * dy + cx - 0.5
        sy = math.sin(a) * dx + math.cos(a) * dy + cy - 0.5
        ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
        fx, fy = (sx - ix)[..., None], (sy - iy)[..., None]
        ix, iy = ix.clip(0, w - 2), iy.clip(0, h - 2)
        acc += (sharp[iy, ix] * (1 - fx) * (1 - fy) + sharp[iy, ix + 1] * fx * (1 - fy)
                + sharp[iy + 1, ix] * (1 - fx) * fy + sharp[iy + 1, ix + 1] * fx * fy)
    out = sharp.copy()
    inside = dx ** 2 + dy ** 2 < (r - 1.5) ** 2
    out[y0:y1, x0:x1][inside] = (acc / n)[inside]
    return out


def tilted(flat, sharp, tilt):
    """The face-on disc in `flat` leaned back by `tilt` degrees, over the background of `sharp`, a
    render of it leaned back. The disc scene's camera is orthographic, so this only squashes it."""
    cy, squash = SPIN_CENTER[1], math.cos(math.radians(tilt))
    yy, xx = np.mgrid[0:flat.shape[0], 0:flat.shape[1]].astype(np.float32)
    dy = (yy + 0.5 - cy) / squash
    row = (dy + cy - 0.5).clip(0, flat.shape[0] - 1.001)
    top = np.floor(row).astype(int)
    f = (row - top)[..., None]
    cols = xx.astype(int)
    inside = (xx + 0.5 - SPIN_CENTER[0]) ** 2 + dy ** 2 < (SPIN_RADIUS - 1.5) ** 2
    out = sharp.copy()
    out[inside] = (flat[top, cols] * (1 - f) + flat[top + 1, cols] * f)[inside]
    return out


def stage_spin(force):
    """Ground truth and each configuration on the spinning disc, at each speed and tilt."""
    for deg, tilt in [(deg, 0) for deg in SPIN_SPEEDS] + SPIN_TILTED:
        base = {**SPIN_ENV, 'MB_SPIN': str(deg)}
        case = CACHE / 'spin' / str(deg)
        if tilt:
            base['MB_TILT'] = str(tilt)
            case = case.with_name(f'{deg}_tilt{tilt}')
        gt = case / 'gt'
        n = max(64, 2 * deg)
        key = json.dumps([base, 'rotated', n, SPIN_CENTER, SPIN_RADIUS, SCENE_EPOCH.get('disc', 1)], sort_keys=True)
        if force or not stamp_ok(gt, key):
            t0 = time.time()
            sharp_file = gt / 'sharp' / 'screenshot-f060.hdr16'
            if force or not sharp_file.exists():
                shutil.rmtree(gt / 'sharp', ignore_errors=True)
                run_eval(gt / 'sharp', {**base, 'MB_OFF': '1'})
            sharp = load_hdr16(sharp_file)
            if tilt:
                # The face-on case comes first, so its average is there.
                avg = tilted(load_acc(CACHE / 'spin' / str(deg) / 'gt' / 'f060.acc'), sharp, tilt)
            else:
                avg = rotated_average(sharp, deg, n)
            # As an accumulation of one frame, which is what hdrerr and load_acc read.
            with open(gt / 'f060.acc', 'wb') as f:
                f.write(np.array([avg.shape[1], avg.shape[0], 1], np.uint32).tobytes())
                f.write(avg.astype(np.float32).tobytes())
            write_stamp(gt, key)
            log(f'spin {case.name}: ground truth in {time.time() - t0:.0f}s')
        # The rim crops show the new filter at full resolution too, at the fastest speed only.
        extra = [RIM_FULL] if case.name == str(SPIN_SPEEDS[0]) else []
        for cfg, _, env in SPIN_CONFIGS + extra:
            d = case / cfg
            full = {**base, **env, 'MB_MAXBLUR': '1'}
            k2 = render_key(full)
            if force or not stamp_ok(d, k2):
                shutil.rmtree(d, ignore_errors=True)
                run_eval(d, full)
                write_stamp(d, k2)
            # Scored every time, as the ground truth can change without the render.
            out = subprocess.run([tool('hdrerr'), str(gt / 'sharp' / 'screenshot-f060.hdr16'), str(d / 'screenshot-f060.hdr16'), '-',
                                  str(gt / 'f060.acc')], check=True, capture_output=True, text=True).stdout
            score = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', out)}
            (d / 'score.json').write_text(json.dumps(score))
            log(f'spin {case.name} {cfg}: {score["rmse"]:.2f}')


def spin_rmse(deg, cfg):
    return json.loads((CACHE / 'spin' / str(deg) / cfg / 'score.json').read_text())['rmse']


def make_spin_sheet(deg, path):
    """Ground truth and the three configurations on the disc, two by two."""
    x0, y0, x1, y1 = SPIN_CROP
    font = ImageFont.truetype(FONT, 44)
    panels = [('Ground truth', load_acc(CACHE / 'spin' / str(deg) / 'gt' / 'f060.acc'))]
    for cfg, label, _ in SPIN_CONFIGS:
        panels.append((f'{label} ({spin_rmse(deg, cfg):.1f})', load_hdr16(CACHE / 'spin' / str(deg) / cfg / 'screenshot-f060.hdr16')))
    s, g = 1.0, 8
    w, h = int((x1 - x0) * s), int((y1 - y0) * s)
    sheet = Image.new('RGB', (w * 2 + g, h * 2 + g), (10, 37, 64))
    for i, (label, a) in enumerate(panels):
        t = Image.fromarray(display(a[y0:y1, x0:x1])).resize((w, h), Image.LANCZOS)
        d = ImageDraw.Draw(t)
        d.rectangle((0, 0, w, 64), fill=(10, 37, 64))
        d.text((16, 10), label, font=font, fill=(255, 255, 255))
        sheet.paste(t, ((i % 2) * (w + g), (i // 2) * (h + g)))
    sheet.save(path, quality=88)


def make_rim_strip(deg, path):
    """One corner of the disc's rim, ground truth and each configuration side by side."""
    (cx, cy), r = SPIN_CENTER, SPIN_RADIUS
    a = math.radians(40)
    px, py = cx + r * math.cos(a), cy - r * math.sin(a)
    half = int(r * 0.32)
    box = (int(px - half), int(py - half), int(px + half), int(py + half))
    panels = [('Ground truth', load_acc(CACHE / 'spin' / str(deg) / 'gt' / 'f060.acc'))]
    # Old, no history, then the new filter at full resolution, where its own detail shows best.
    for cfg, label, _ in SPIN_CONFIGS[:2] + [RIM_FULL]:
        panels.append((label, load_hdr16(CACHE / 'spin' / str(deg) / cfg / 'screenshot-f060.hdr16')))
    size, g, head = 360, 8, 40
    font = ImageFont.truetype(FONT, 22)
    strip = Image.new('RGB', (len(panels) * (size + g) - g, size + head), (0, 0, 0))
    d = ImageDraw.Draw(strip)
    for i, (label, img) in enumerate(panels):
        x0, y0, x1, y1 = box
        t = Image.fromarray(display(img[max(y0, 0):y1, x0:x1])).resize((size, size), Image.LANCZOS)
        strip.paste(t, (i * (size + g), head))
        d.text((i * (size + g) + 4, 8), label, font=font, fill=(233, 243, 251))
    # Lossless: JPEG's colour subsampling turns the soft rim into visible blocks.
    strip.save(path, optimize=True)

# Blur from the camera's own motion, scaled down: (label, scene, frame, env) for each panel, two by
# two. The jet track turns the camera; the wheel scene moves it alongside the car.
CAMERA_PANELS = [('Default', 'jet_track', 60, {}),
                 ('camera_rotation_blur: 0', 'jet_track', 60, {'MB_CAMROT': '0'}),
                 ('Default', 'wheel', 200, {}),
                 ('camera_translation_blur: 0', 'wheel', 200, {'MB_CAMMOVE': '0'})]


def stage_camera(force):
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    panels = []
    for i, (label, scene, frame, extra) in enumerate(CAMERA_PANELS):
        d = CACHE / 'camera' / str(i)
        env = {**CLIP_ENV, **CLIP_NEW, **extra, 'MB_SCENE': scene, 'MB_SHOTS': str(frame)}
        key = render_key(env)
        if force or not stamp_ok(d, key):
            shutil.rmtree(d, ignore_errors=True)
            run_eval(d, env, last_file=f'screenshot-f{frame:03d}.png')
            write_stamp(d, key)
        panels.append((label, Image.open(d / f'screenshot-f{frame:03d}.png').convert('RGB')))
    font = ImageFont.truetype(FONT, 26)
    w, h, g = 1024, 576, 8
    sheet = Image.new('RGB', (w * 2 + g, h * 2 + g), (10, 37, 64))
    for i, (label, im) in enumerate(panels):
        t = im.resize((w, h), Image.LANCZOS)
        d = ImageDraw.Draw(t)
        d.rectangle((0, 0, w, 40), fill=(10, 37, 64))
        d.text((12, 6), label, font=font, fill=(255, 255, 255))
        sheet.paste(t, ((i % 2) * (w + g), (i // 2) * (h + g)))
    sheet.save(media / 'camera.jpg', quality=88)
    log('camera: sheet written')


def stage_timing(force):
    """Each configuration is timed TIMING_ROUNDS times, interleaved so that a slow spell on the GPU
    falls on different configurations, and keeps its lowest median: a disturbance only adds time."""
    for rnd in range(TIMING_ROUNDS):
        for scene, _ in TIMING:
            for cfg in ('old', 'new'):
                time_config(CACHE / 'timing' / cfg / scene / f'run{rnd}', CONFIGS[cfg], scene, force, f'{cfg}/{scene} round {rnd + 1}')
    for scene, _ in TIMING:
        for cfg in ('old', 'new'):
            d = CACHE / 'timing' / cfg / scene
            meds = [float((d / f'run{r}' / 'total_ms.txt').read_text()) for r in range(TIMING_ROUNDS)]
            (d / 'total_ms.txt').write_text(str(min(meds)))
            log(f'timing {cfg}/{scene}: {min(meds):.2f} ms (rounds: {", ".join(f"{x:.2f}" for x in meds)})')
    results = json.loads(TIMING_RESULTS.read_text()) if TIMING_RESULTS.exists() else {}
    results[machine_name()] = {cfg: {scene: round(float((CACHE / 'timing' / cfg / scene / 'total_ms.txt').read_text()), 2)
                                     for scene, _ in TIMING} for cfg in ('old', 'new')}
    TIMING_RESULTS.write_text(json.dumps(results, indent=2) + '\n')
    log(f'timing: wrote {machine_name()} to {TIMING_RESULTS}')


def time_config(rd, cfg, scene, force, name=''):
    """Times the blur with settings `cfg` on `scene` once: the median GPU milliseconds per frame
    over 400 frames, into rd/total_ms.txt."""
    env = {**cfg, 'MB_GPU_TIMING': '1', 'MB_TIMING_WINDOW': '400', 'MB_SHOTS': '500', 'MB_SCENE': scene}
    key = render_key(env)
    if not force and stamp_ok(rd, key):
        return
    shutil.rmtree(rd, ignore_errors=True)
    time.sleep(TIMING_REST)
    run_eval(rd, env)
    for f in rd.glob('screenshot-*'):
        f.unlink()
    text = (rd / 'run.log').read_text(errors='replace')
    m = re.findall(r'MBTIMING\[final\] pass=total .*?p10=([\d.]+) med=([\d.]+) p90=([\d.]+)', text)
    if not m:
        raise RuntimeError(f'no timing in {rd}/run.log')
    p10, med, p90 = map(float, m[-1])
    (rd / 'total_ms.txt').write_text(str(med))
    write_stamp(rd, key)
    log(f'timing {name}: {med:.2f} ms (p10 {p10:.2f}, p90 {p90:.2f})')


# Sample counts: the new filter at its defaults but for `samples`, scored against the same ground
# truth and timed like the filters above.
SAMPLE_COUNTS = [4, 8, 16, 32]


def sample_cfg(n):
    return {**CONFIGS['new'], 'MB_SAMPLES': str(n)}


def stage_samples(force):
    for n in SAMPLE_COUNTS:
        for scene, _, frames, _ in GROUND_TRUTH:
            score_config(CACHE / 'samples' / f's{n}' / scene, sample_cfg(n), scene, frames, SCORE_RUNS['new'], force, name=f'{n} samples/{scene}')
    for rnd in range(TIMING_ROUNDS):
        for scene, _ in TIMING:
            for n in SAMPLE_COUNTS:
                time_config(CACHE / 'samples' / f's{n}' / 'timing' / scene / f'run{rnd}', sample_cfg(n), scene, force,
                            f'{n} samples/{scene} round {rnd + 1}')
    results = {'error': {}, 'ms': {}}
    for n in SAMPLE_COUNTS:
        results['error'][n] = {f'{scene},{f}': statistics.mean(s['rmse'] for s in v)
                               for scene, *_ in GROUND_TRUTH
                               for f, v in json.loads((CACHE / 'samples' / f's{n}' / scene / 'scores.json').read_text()).items()}
        results['ms'][n] = {scene: min(float((CACHE / 'samples' / f's{n}' / 'timing' / scene / f'run{r}' / 'total_ms.txt').read_text())
                                       for r in range(TIMING_ROUNDS)) for scene, _ in TIMING}
    (CACHE / 'samples' / 'results.json').write_text(json.dumps(results, indent=2))
    log('samples: ' + json.dumps(results))


def machine_name():
    """The chip and, on a Mac, the model: 'M5 MacBook Air'."""
    try:
        hw = subprocess.run(['system_profiler', 'SPHardwareDataType'], capture_output=True, text=True, check=True).stdout
        field = lambda k: re.search(rf'{k}: (.+)', hw).group(1).strip()
        return f"{field('Chip').removeprefix('Apple ')} {field('Model Name')}"
    except (OSError, subprocess.CalledProcessError, AttributeError):
        import platform
        return platform.processor() or platform.machine()


def encode_stacked(frames, n, name, crf, repeat=1):
    """Encodes pairs of images, `frames(i)` giving frame i's (top, bottom), as one video of the
    two stacked, media/<name>_ab.mp4, with its first frame as media/<name>_ab.jpg. The page's
    player shows the halves side by side, which keeps them on the same frame. Frames go to the
    encoder raw, and a clip shown `repeat` times over is encoded once and repeated in the file."""
    media = OUT / 'media'
    out = media / f'{name}_ab.mp4'
    once = out if repeat == 1 else CACHE / 'encode' / f'{name}_once.mp4'
    once.parent.mkdir(parents=True, exist_ok=True)
    p = None
    for i in range(n):
        top, bottom = frames(i)
        im = Image.new('RGB', (top.width, top.height * 2))
        im.paste(top, (0, 0))
        im.paste(bottom, (0, top.height))
        if p is None:
            im.save(media / f'{name}_ab.jpg', quality=82)
            p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                  '-s', f'{im.width}x{im.height}', '-framerate', str(CLIP_FPS), '-i', '-',
                                  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(crf), '-preset', 'medium',
                                  '-movflags', '+faststart', '-an', str(once)], stdin=subprocess.PIPE)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f'encoding {name} failed')
    if repeat > 1:
        subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-stream_loop', str(repeat - 1), '-i', str(once),
                        '-c', 'copy', '-movflags', '+faststart', str(out)], check=True)
        once.unlink()
    log(f'encode {name}_ab: {out.stat().st_size // 1024} KiB')


def stage_encode(force):
    """One video per scene, old stacked over new, which the page plays side by side: the browser
    presents every frame itself, so playback holds the display rate."""
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    W, H = 1600, 900
    for cid, _, a, b, *_ in SHOWCASE:
        a, b = clip_frames(a, b)
        # Keyed on the frames themselves: a rebuilt eval that renders a clip the same, as any
        # change to another scene does, leaves its video alone.
        key = ''.join(frames_hash(CACHE / 'frames' / cfg / cid, a, b) for cfg in ('old', 'new')) + f'{W}x{H}crf22x{LOOP_REPEAT.get(cid, 1)}' + ('label1' if cid in CLIP_LABELS else '')
        stamp = CACHE / 'encode' / f'{cid}_ab.stamp'
        if not force and (media / f'{cid}_ab.mp4').exists() and stamp.exists() and stamp.read_text() == key:
            continue

        def frame(cfg, f):
            im = Image.open(CACHE / 'frames' / cfg / cid / f'screenshot-f{f:03d}.png').convert('RGB').resize((W, H), Image.LANCZOS)
            if cid in CLIP_LABELS:
                stamp_label(im, CLIP_LABELS[cid](f, a, b))
            return im
        # The new side's first frame alone is the scene picker's thumbnail.
        frame('new', a).save(media / f'{cid}_new.jpg', quality=82)
        encode_stacked(lambda i: (frame('old', a + i), frame('new', a + i)), b - a + 1, cid, 22, LOOP_REPEAT.get(cid, 1))
        stamp.write_text(key)


def stamp_label(im, text):
    """Writes `text` in the lower left corner of `im`, on a dark plate."""
    draw = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 30)
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=f)
    x, y = 24, im.height - 24 - (y1 - y0)
    draw.rounded_rectangle((x - 12, y - 10, x + x1 - x0 + 12, y + y1 - y0 + 12), 8, fill=(0, 0, 0))
    draw.text((x - x0, y - y0), text, font=f, fill=(255, 255, 255))


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------

# Bevy's ACES Fitted (Stephen Hill's fit), which the clips are rendered with.
ACES_IN = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
ACES_OUT = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])


def display(a):
    """The display curve scores are measured in, as the clips are shown: ACES Fitted, then sRGB."""
    # Capped well past where ACES saturates, so the fit's squares can't overflow.
    c = np.nan_to_num(np.asarray(a, np.float32), posinf=1e4).clip(0, 1e4) @ ACES_IN.T
    c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)
    v = (c @ ACES_OUT.T).clip(0, 1)
    return (np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055) * 255).clip(0, 255).astype(np.uint8)


def load_acc(p):
    with open(p, 'rb') as f:
        w, h, n = np.frombuffer(f.read(12), np.uint32)
        return np.frombuffer(f.read(), np.float32).reshape(h, w, 3) / n


def load_hdr16(p):
    with open(p, 'rb') as f:
        w, h = np.frombuffer(f.read(8), np.uint32)
        return np.frombuffer(f.read(), np.float16).reshape(h, w, 4)[..., :3].astype(np.float32)


def mean_rmse(cfg, scene, frame):
    scores = json.loads((CACHE / 'score' / cfg / scene / 'scores.json').read_text())
    return statistics.mean(s['rmse'] for s in scores[str(frame)])


def make_sheet(scene, frame, box, path):
    x0, y0, x1, y1 = box
    font = ImageFont.truetype(FONT, 30)
    panels = [('Ground truth', load_acc(CACHE / 'gt' / scene / f'f{frame:03d}.acc'))]
    for cfg, label in (('old', 'Old'), ('new', 'New')):
        panels.append((f'{label} ({mean_rmse(cfg, scene, frame):.1f})',
                       load_hdr16(CACHE / 'score' / cfg / scene / f'screenshot-f{frame:03d}.hdr16')))
    tiles = []
    for label, a in panels:
        t = Image.fromarray(display(a[y0:y1, x0:x1]))
        d = ImageDraw.Draw(t)
        d.rectangle((0, 0, t.width, 44), fill=(10, 37, 64))
        d.text((12, 6), label, font=font, fill=(255, 255, 255))
        tiles.append(t)
    g = 8
    s = Image.new('RGB', (sum(t.width for t in tiles) + g * 2, tiles[0].height), (10, 37, 64))
    for i, t in enumerate(tiles):
        s.paste(t, (i * (t.width + g), 0))
    s.save(path, quality=88)


CSS = r'''
:root{color-scheme:light dark;--bg:light-dark(#fff,#111113);--ink:light-dark(#111114,#ececee);--dim:light-dark(#5d5d64,#a3a3aa);--line:light-dark(#e3e3e6,#2a2a2f);--panel:light-dark(#f4f4f5,#19191d);--red:light-dark(#cf2418,#ff5b4c);--disp:"Archivo","Arial Narrow",sans-serif;--mute:var(--dim);--sky:var(--red);--card:var(--panel);--axis:light-dark(#b9b9c0,#4a4a52)}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:64px}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 "Public Sans",system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:var(--disp);font-stretch:125%;font-weight:800;line-height:1.05;margin:0 0 .45em;letter-spacing:-.01em}
h1{font-size:clamp(34px,5.2vw,64px);max-width:16ch}
h2{font-size:clamp(28px,3.6vw,46px);max-width:20ch;margin-top:clamp(56px,7vw,110px)}
h3{font-size:19px;font-stretch:112%;font-weight:600;letter-spacing:0;margin-top:40px}
code{font:.88em/1.5 "JetBrains Mono",ui-monospace,Menlo,monospace;overflow-wrap:anywhere}
.hero{background:#000;color:#f2f2f2;padding:clamp(36px,6vw,96px) 0 0}
.hero header,.hero .show{color-scheme:dark;--bg:#111113;--ink:#ececee;--dim:#a3a3aa;--line:#2a2a2f;--panel:#19191d;--red:#ff5b4c}
header,section,.show{max-width:1240px;margin:0 auto;padding:0 max(5vw,16px)}
section .chart,section details,section .tw,section figure{max-width:1000px}
p{max-width:66ch;margin:0 0 1em}
.lede{font-size:clamp(17px,1.6vw,20px);max-width:60ch;color:#c8c8cc}
.byline{color:#a3a3aa;font-size:15px;margin:0 0 18px}
nav{position:sticky;top:0;z-index:5;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
nav .scroll{display:flex;gap:26px;overflow-x:auto;white-space:nowrap;padding:14px max(5vw,16px);max-width:calc(1240px + 10vw);margin:0 auto}
nav a{flex:none;color:var(--dim);text-decoration:none;font-size:15px;font-weight:500}nav a:hover{color:var(--ink)}
a{color:var(--red)}
a:focus-visible,button:focus-visible{outline:2px solid var(--red);outline-offset:3px}
.show{margin-top:clamp(24px,3vw,40px);padding-bottom:clamp(24px,3vw,40px)}.show.fps{margin-top:24px}
.chart{margin:18px 0 8px;position:relative}.charthead{margin:28px 0 -6px;font-size:17px;font-weight:600}.chart figcaption{color:var(--mute);font-size:14px;margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;color:var(--ink);margin-bottom:6px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.profiles{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:700px){.profiles{grid-template-columns:1fr}}
svg.profile{width:100%;height:auto;font-size:12px}svg.profile text{fill:var(--mute)}svg.profile .t{fill:var(--ink);font-size:13px}svg.profile .grid{stroke:var(--line)}svg.profile .axis{stroke:var(--axis);stroke-width:2}
svg.bars{width:100%;height:auto;display:block}
svg.bars .grid{stroke:var(--line);stroke-width:1}svg.bars .tick{fill:var(--mute);font-size:13px;text-anchor:middle}
svg.bars .glabel{fill:var(--ink);font-size:14px;text-anchor:end}
svg.bars .hit{fill:transparent;cursor:default}svg.bars .hit:hover{fill:color-mix(in srgb,var(--ink) 7%,transparent)}
svg.bars .ytick{fill:var(--mute);font-size:13px;text-anchor:end}svg.bars .elabel{fill:var(--ink);font-size:13px}
svg.bars .axis{fill:var(--mute);font-size:13px;text-anchor:middle}
svg.bars .tick.sub{fill:var(--mute);font-size:12px}
svg.bars .track{stroke:var(--axis);stroke-width:2}svg.bars .dot{stroke:var(--bg);stroke-width:2}
.chart .tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--line);color:var(--ink);font-size:13px;padding:4px 8px;border-radius:6px;white-space:nowrap;transform:translate(-50%,-130%)}
details.tv summary{cursor:pointer;color:var(--mute);font-size:14px}
.picker{display:flex;gap:8px;overflow-x:auto;padding:2px 0 12px;scrollbar-width:thin}
.picker button{flex:0 0 auto;width:150px;padding:0;border:2px solid transparent;border-radius:8px;background:var(--card);color:var(--mute);font:600 13px/1.25 system-ui,sans-serif;cursor:pointer;overflow:hidden;text-align:left}
.picker button img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover}
.picker button span{display:block;padding:6px 8px}
.picker button:hover{color:var(--ink)}.picker button[aria-selected=true]{border-color:var(--red);color:var(--ink)}
.grid2 video{width:100%;display:block;border-radius:8px;background:#000}
.fpsrow{margin:0 0 22px}.fpsrow .ctl{margin-top:8px;border-radius:10px}.fpsrow h3{margin:0 0 8px}
.fpsgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.fpsgrid figure{margin:0}.fpsgrid video{width:100%;display:block;border-radius:6px;background:#000}
.fpsgrid figcaption{font-size:13px;color:var(--dim);margin-top:4px;text-align:center}
@media (max-width:760px){.fpsgrid{grid-template-columns:repeat(2,1fr)}}
.scene{margin:0 0 64px}
.scene .txt .num{display:block;font:600 13px/1 system-ui,sans-serif;letter-spacing:.12em;color:var(--sky);margin-bottom:10px}
.scene .txt h3{margin:0 0 8px;font-size:22px;font-weight:600;line-height:1.2}
.scene .txt p{font-size:15px;margin:0}
.scene.hero .txt{display:grid;grid-template-columns:auto 1fr;column-gap:16px;align-items:baseline;margin-bottom:14px}
.scene.hero .txt .num{grid-row:span 2;margin:0}
.scene:not(.hero) .txt{margin-bottom:14px}
.media{border-radius:12px;overflow:hidden;box-shadow:0 18px 50px rgba(0,0,0,.35);border:1px solid var(--line)}
@media (min-width:1000px){
 .scene:not(.hero){display:grid;grid-template-columns:260px minmax(0,1fr);gap:44px;align-items:center}
 .scene:not(.hero) .txt{margin:0;text-align:right}
 .scene:not(.hero):nth-child(odd){grid-template-columns:minmax(0,1fr) 260px}
 .scene:not(.hero):nth-child(odd) .txt{order:2;text-align:left}
 .scene.hero .media{width:min(100%,max(720px,calc((100svh - 330px) * 16 / 9)));margin:0 auto}
 .scene.hero .txt{width:min(100%,max(720px,calc((100svh - 330px) * 16 / 9)));margin:0 auto 14px}
}
.stage{position:relative;aspect-ratio:16/9;overflow:hidden;background:#000;cursor:pointer}
.stage video{position:absolute;left:0;top:0;width:100%;height:200%;display:block;pointer-events:none}
.stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none}
.badge{position:absolute;top:14px;padding:6px 16px;border-radius:8px;font:800 clamp(13px,1.6vw,20px)/1.2 system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;pointer-events:none;box-shadow:0 2px 10px rgba(0,0,0,.45)}
.badge.bt{left:14px;background:rgba(20,22,26,.82);color:#e9eef3;text-transform:none;letter-spacing:0}
.badge.bo{left:14px;background:rgba(20,22,26,.82);color:#d8dde3}.badge.bn{right:14px;background:#ff5b4c;color:#fff}
.stage.old .badge.bn,.stage.new .badge.bo{display:none}
.stage.new .badge.bn{right:auto;left:14px}
.divider{position:absolute;top:0;bottom:0;width:2px;margin-left:-1px;background:rgba(255,255,255,.85);box-shadow:0 0 4px rgba(0,0,0,.5);pointer-events:none}
.divider::after{content:'';position:absolute;top:50%;left:50%;width:28px;height:28px;margin:-14px 0 0 -14px;border-radius:50%;background:rgba(0,0,0,.8);border:2px solid rgba(255,255,255,.85)}
.stage.old .divider,.stage.new .divider{display:none}
.stage.split{cursor:ew-resize;touch-action:pan-y}
.tw{overflow-x:auto}
.scene.gtplayer{background:none;color:inherit;padding:0;margin:20px 0}
.wip{background:var(--panel);border-bottom:1px solid var(--line);border-top:3px solid var(--red);padding:10px max(5vw,16px);font-size:15px}.wip b{color:var(--red);font-weight:600}.wip .wrap{max-width:1240px;margin:0 auto}
dialog.lightbox{padding:0;border:0;background:none;max-width:96vw;max-height:94vh;overflow:visible}dialog.lightbox::backdrop{background:rgba(0,0,0,.85)}dialog.lightbox img{display:block;max-width:96vw;max-height:94vh;width:auto;height:auto;cursor:zoom-out}dialog.lightbox button{position:absolute;top:-14px;right:-14px;width:36px;height:36px;border-radius:50%;border:0;background:#fff;color:#000;font-size:22px;line-height:1;cursor:pointer}
svg.diagram a{cursor:zoom-in}
svg.diagram{width:100%;height:auto;display:block;color:var(--ink);font-family:inherit}svg.diagram text{fill:currentColor;font-size:13px}svg.diagram .h{font-weight:600;font-size:14px}svg.diagram .s{fill:var(--mute);font-size:12px}svg.diagram .streak{fill:currentColor;opacity:.18}
table{border-collapse:collapse;font-size:15px;min-width:520px;margin:8px 0 12px}
th{color:var(--mute);font-weight:600;text-align:right;padding:6px 12px}
td{text-align:right;padding:6px 12px;border-top:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
td.best{color:var(--red);font-weight:700}
table.lineage td{text-align:left;vertical-align:top}table.lineage td:last-child{color:var(--mute);min-width:240px}table.lineage th{text-align:left}
figure{margin:16px 0}
figure img{display:block;width:100%;height:auto;border-radius:4px}
figcaption{color:var(--mute);font-size:14px;margin-top:6px;max-width:80ch}
ul{max-width:66ch;padding-left:1.1em}
li{margin:0 0 .6em}li::marker{color:var(--red)}
footer{background:#000;color:#a3a3aa;font-size:14px;margin-top:clamp(56px,7vw,110px);padding:32px max(5vw,16px)}footer a{color:#fff}
.ctl{display:flex;align-items:center;gap:4px;padding:6px 8px;background:var(--card);font:600 13px/1 system-ui,sans-serif}
.ctl button,.ctl select{font:inherit;min-width:34px;min-height:32px;padding:0 9px;border-radius:999px;border:0;background:transparent;color:var(--ink);cursor:pointer}
.ctl button:hover,.ctl select:hover{background:color-mix(in srgb,var(--ink) 12%,transparent)}
.ctl button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
.ctl button[data-show=new][aria-pressed=true]{background:#ff5b4c;color:#fff}
.ctl select{background:color-mix(in srgb,var(--ink) 6%,transparent);padding:0 6px}
.ctl select option{background:var(--bg)}
.ctl input[type=range]{flex:1;min-width:60px;accent-color:var(--red);margin:0 6px;cursor:pointer}
.ctl .fr{color:var(--mute);font-variant-numeric:tabular-nums;min-width:52px;text-align:right}
.ctl .sep{width:1px;align-self:stretch;margin:4px 3px;background:var(--line)}
.ctl .ab{display:flex;gap:2px}
@media (max-width:640px){.ctl{flex-wrap:wrap;gap:2px;padding:4px}.ctl input[type=range]{order:-1;flex-basis:100%;margin:6px 4px}.ctl .sep{display:none}.ctl .fr{min-width:40px}}
'''

JS = r'''
{
  // Each clip is two videos, old under new, played together; the new one is cut off at the divider.
  // The browser presents their frames itself, so nothing runs per frame but a check that the two
  // are still on the same frame.
  const clips=[...document.querySelectorAll('.scene')].filter(sc=>sc.querySelector('.stage')).map(sc=>{
    const st=sc.querySelector('.stage'),ctl=sc.querySelector('.ctl');
    return {st,ctl,v:st.querySelector('.vab'),cv:st.querySelector('canvas'),dv:st.querySelector('.divider'),
      pp:ctl.querySelector('.pp'),scrub:ctl.querySelector('.scrub'),fr:ctl.querySelector('.fr'),rate:ctl.querySelector('.rate'),
      ab:[...ctl.querySelectorAll('[data-show]')],x:0.5,show:'split',paused:false,visible:false,fps:+st.dataset.fps||60,period:+st.dataset.period||0};});
  const both=c=>[c.v];
  // The right side: the bottom half of the frame the video is presenting, or of its poster
  // until it has shown one. Mid-seek the video has no frame to give, so the canvas keeps the
  // last until the seek lands.
  const draw=c=>{const v=c.v,live=v.readyState>=2&&!v.seeking;if(!live&&c.loaded)return;
    const src=live?v:c.po,W=live?v.videoWidth:c.po.naturalWidth,H=(live?v.videoHeight:c.po.naturalHeight)/2;
    if(!W||!H)return;if(c.cv.width!==W||c.cv.height!==H){c.cv.width=W;c.cv.height=H;}
    const g=c.cv.getContext('2d'),x=c.show==='old'?W:c.show==='new'?0:Math.round(c.x*W);
    if(x>0)g.drawImage(src,0,0,x,H,0,0,x,H);if(x<W)g.drawImage(src,x,H,W-x,H,x,0,W-x,H);if(live)c.loaded=true;};
  const poster=c=>{c.loaded=false;c.shown=null;c.po=new Image();c.po.onload=()=>draw(c);c.po.src=c.v.poster;};
  // A clip stored several times over counts frames within one period.
  const frames=c=>c.period||Math.round((c.v.duration||0)*c.fps);
  const frameOf=c=>{const f=Math.floor(c.v.currentTime*c.fps+1e-3);return c.period?f%c.period:f;};
  const ui=c=>{const n=frames(c);if(n>0){const f=Math.min(frameOf(c),n-1);c.scrub.max=n-1;c.scrub.value=f;c.fr.textContent=(f+1)+'/'+n;}};
  const place=c=>{c.dv.style.left=(c.x*100)+'%';if(c.po)draw(c);};
  const apply=c=>{const r=+c.rate.value;both(c).forEach(v=>{v.defaultPlaybackRate=r;v.playbackRate=r;});
    if(!c.paused&&c.visible)c.v.play().catch(()=>{});
    else c.v.pause();
    c.pp.textContent=c.paused?'▶':'❚❚';c.pp.setAttribute('aria-label',c.paused?'Play':'Pause');};
  // Pausing holds the frame on screen, the last one the browser presented: the video's clock
  // can run a little behind it.
  const setPaused=(c,p)=>{const was=c.paused;c.paused=p;apply(c);
    if(p&&!was&&c.v.readyState>=1)seek(c,c.shown!=null?Math.round(c.shown*c.fps):frameOf(c));};
  const seek=(c,f)=>{const n=frames(c);if(!(n>0))return;f=((f%n)+n)%n;both(c).forEach(v=>v.currentTime=(f+0.5)/c.fps);ui(c);};
  // Steps by one frame, landing mid-frame so the browser shows exactly that frame.
  const step=(c,d)=>{setPaused(c,true);seek(c,frameOf(c)+d);};
  const setShow=(c,s)=>{c.show=s;c.st.classList.remove('split','old','new');c.st.classList.add(s);
    c.ab.forEach(b=>b.setAttribute('aria-pressed',b.dataset.show===s));draw(c);};
  const flip=c=>setShow(c,c.show==='old'?'new':'old');
  // Only one player runs at a time: the clip or frame-rate row nearest the middle of the window.
  // Several high-resolution 60 fps videos decoding at once stutter; the rest hold their frame.
  let focused;
  const focus=()=>{let best=null,d=1e9;
    for(const el of [...clips.map(c=>c.st),...document.querySelectorAll('.fpsrow')]){const r=el.getBoundingClientRect();
      if(r.bottom<=0||r.top>=innerHeight)continue;const m=Math.abs((r.top+r.bottom)/2-innerHeight/2);if(m<d){d=m;best=el;}}
    if(best===focused)return;focused=best;
    clips.forEach(c=>{c.visible=c.st===best;apply(c);});
    dispatchEvent(new CustomEvent('mbfocus',{detail:best}));};
  let queued=false;const queue=()=>{if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;focus();});}};
  addEventListener('scroll',queue,{passive:true});addEventListener('resize',queue);queue();
  const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
  clips.forEach(c=>{
    c.paused=reduce;place(c);poster(c);
    ['loadedmetadata','seeked'].forEach(e=>c.v.addEventListener(e,()=>ui(c)));
    c.v.addEventListener('loadeddata',()=>draw(c));
    c.v.addEventListener('seeked',()=>draw(c));
    c.v.addEventListener('timeupdate',()=>ui(c));
    // Drawn as each frame is presented, so the two halves change together.
    if(c.v.requestVideoFrameCallback){const tick=(t,m)=>{c.shown=m.mediaTime;draw(c);ui(c);c.v.requestVideoFrameCallback(tick);};c.v.requestVideoFrameCallback(tick);}
    else{const loop=()=>{if(!c.v.paused)draw(c);requestAnimationFrame(loop);};requestAnimationFrame(loop);}
    // A seek can finish before its frame is ready to copy, and one to the frame already shown
    // presents nothing new: while paused, the clip in view copies the frame each display frame.
    const still=()=>{if(c.visible&&c.v.paused)draw(c);requestAnimationFrame(still);};requestAnimationFrame(still);
    c.pp.addEventListener('click',()=>setPaused(c,!c.paused));
    c.ctl.querySelector('.sb').addEventListener('click',()=>step(c,-1));
    c.ctl.querySelector('.sf').addEventListener('click',()=>step(c,1));
    c.scrub.addEventListener('input',()=>{const f=+c.scrub.value;setPaused(c,true);seek(c,f);});
    c.rate.addEventListener('change',()=>apply(c));
    c.ab.forEach(b=>b.addEventListener('click',()=>setShow(c,b.dataset.show)));
    let drag=false;const at=e=>{const r=c.st.getBoundingClientRect();c.x=Math.min(1,Math.max(0,(e.clientX-r.left)/r.width));place(c);};
    c.st.addEventListener('pointerdown',e=>{if(c.show!=='split'){flip(c);return;}drag=true;c.st.setPointerCapture(e.pointerId);at(e);});
    c.st.addEventListener('pointermove',e=>{if(drag)at(e);});
    ['pointerup','pointercancel'].forEach(t=>c.st.addEventListener(t,()=>drag=false));
  });
  // Keys act on the clip nearest the middle of the window.
  const current=()=>{let best=null,d=1e9;clips.forEach(c=>{const r=c.st.getBoundingClientRect(),m=Math.abs((r.top+r.bottom)/2-innerHeight/2);
    if(r.bottom>0&&r.top<innerHeight&&m<d){d=m;best=c;}});return best;};
  document.addEventListener('keydown',e=>{
    if(e.metaKey||e.ctrlKey||e.altKey||/INPUT|SELECT/.test(document.activeElement.tagName))return;
    const c=current();if(!c)return;const o=[...c.rate.options],i=o.findIndex(x=>x.selected);
    if(e.key===' '||e.key==='k'){e.preventDefault();setPaused(c,!c.paused);}
    else if(e.key==='ArrowLeft'||e.key===','){e.preventDefault();step(c,-1);}
    else if(e.key==='ArrowRight'||e.key==='.'){e.preventDefault();step(c,1);}
    else if(e.key==='f')flip(c);
    else if(e.key==='s')setShow(c,'split');else if(e.key==='o')setShow(c,'old');else if(e.key==='n')setShow(c,'new');
    else if(e.key==='['&&i>0){c.rate.selectedIndex=i-1;apply(c);}
    else if(e.key===']'&&i<o.length-1){c.rate.selectedIndex=i+1;apply(c);}
  });
  // Full-resolution images open over the page instead of on a page of their own.
  const box=document.createElement('dialog');box.className='lightbox';
  box.innerHTML='<img alt=""><button type="button" aria-label="Close">&times;</button>';
  document.body.append(box);
  box.addEventListener('click',()=>box.close());
  document.querySelectorAll('a[href$="_full.jpg"]').forEach(a=>a.addEventListener('click',e=>{
    e.preventDefault();box.querySelector('img').src=a.getAttribute('href');box.showModal();}));
  // The scene picker swaps a scene's two videos into the one player.
  const pl=document.getElementById('player');
  if(pl&&clips.length){
    const c=clips[0],sc=JSON.parse(pl.dataset.scenes),tabs=[...pl.querySelectorAll('.picker button')];
    const pick=i=>{const s=sc[i];tabs.forEach((b,k)=>b.setAttribute('aria-selected',k===i));
      pl.querySelector('.num').textContent=String(i+1).padStart(2,'0');
      pl.querySelector('h3').textContent=s.title;pl.querySelector('.txt p').textContent=s.cap;
      c.st.setAttribute('aria-label',s.title+': old filter on the left, new on the right; Split, Old and New below change the view');
      c.period=s.period||0;
      c.v.poster='media/'+s.id+'_ab.jpg';c.v.src='media/'+s.id+'_ab.mp4';poster(c);
      apply(c);ui(c);};
    tabs.forEach((b,k)=>b.addEventListener('click',()=>pick(k)));
    // Links elsewhere on the page can open a scene in the player.
    document.querySelectorAll('a[data-scene]').forEach(a=>a.addEventListener('click',e=>{
      const k=sc.findIndex(s=>s.id===a.dataset.scene);if(k<0)return;
      e.preventDefault();pick(k);pl.scrollIntoView({behavior:'smooth',block:'start'});}));
  }
}
'''


# What the charts compare, and their colours: the old filter and the new one at its defaults,
# checked for separation (also under colour blindness) and contrast on the page's background.
CHART_METHODS = [('Old', '#338ced'), ('New', '#0aac23')]
ACCURACY_METHODS = CHART_METHODS + [('New, no velocity history', '#0aac23')]
# Methods drawn hatched.
HOLLOW = {'New, no velocity history'}




def column_bar_chart(rows, methods, caption, unit='', digits=1, label='', axis='', ymax=None):
    """Scenes along x, a bar per method in each scene's group, value up a linear y axis from zero.
    Methods in HOLLOW are drawn hatched."""
    W, H, left, right, top, bottom = 900, 380, 84, 20, 16, 56
    allv = [v for _, vals in rows for v in vals if v is not None]
    top_v = max(allv) if ymax is None else ymax
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if top_v / s <= 6)
    ymax = step * math.ceil(top_v / step)
    y = lambda v: top + (H - top - bottom) * (1 - v / ymax)
    gw = (W - left - right) / len(rows)
    n = len(methods)
    bw, gap = min(26, gw / (n + 2.5)), 3
    out = [f'<svg class="bars" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">',
           '<defs>' + ''.join(f'<pattern id="hatch{k}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                              f'<rect width="6" height="6" fill="{c}" fill-opacity=".25"/><rect width="3" height="6" fill="{c}"/></pattern>'
                              for k, (_, c) in enumerate(methods)) + '</defs>',
           f'<text transform="translate(18 {(top + H - bottom) / 2:.1f}) rotate(-90)" class="axis">{axis}</text>']
    for k in range(int(round(ymax / step)) + 1):
        t = k * step
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/><text x="{left - 10}" y="{y(t) + 4:.1f}" class="ytick">{t:g}</text>')
    for ri, (name, vals) in enumerate(rows):
        cx = left + gw * (ri + 0.5)
        words = name.split(', ', 1)
        out.append(f'<text x="{cx:.1f}" y="{H - bottom + 22}" class="tick">{words[0]}</text>')
        if len(words) > 1:
            out.append(f'<text x="{cx:.1f}" y="{H - bottom + 40}" class="tick sub">{words[1]}</text>')
        x0 = cx - (n * bw + (n - 1) * gap) / 2
        for mi, ((m, color), v) in enumerate(zip(methods, vals)):
            if v is None:
                continue
            bx, top_y, base = x0 + mi * (bw + gap), y(v), y(0)
            r = min(4, (base - top_y) / 2)
            d = (f'M{bx:.1f},{base:.1f} V{top_y + r:.1f} Q{bx:.1f},{top_y:.1f} {bx + r:.1f},{top_y:.1f} '
                 f'H{bx + bw - r:.1f} Q{bx + bw:.1f},{top_y:.1f} {bx + bw:.1f},{top_y + r:.1f} V{base:.1f} Z')
            if m in HOLLOW:
                out.append(f'<path d="{d}" fill="url(#hatch{mi})"/>')
            else:
                out.append(f'<path d="{d}" fill="{color}"/>')
            out.append(f'<rect class="hit" x="{bx - 1:.1f}" y="{top:.1f}" width="{bw + 2}" height="{base - top:.1f}" data-tip="{name} · {m}: {v:.{digits}f}{unit}"/>')
    out.append('</svg>')
    legend = ''.join(f'<span><i style="{"background:repeating-linear-gradient(45deg," + c + " 0 2px," + c + "40 2px 4px)" if n_ in HOLLOW else "background:" + c}"></i>{n_}</span>' for n_, c in methods)
    return f'<figure class="chart"><div class="legend">{legend}</div>{"".join(out)}<div class="tip" hidden></div><figcaption>{caption} Hover a bar for its value.</figcaption></figure>'


def html_attr(s):
    return s.replace('&', '&amp;').replace("'", '&#39;').replace('<', '&lt;')


def player_markup(cid, title, period, left='Old', right='New', left_name='old filter', right_name='new',
                  left_src=None, right_src=None, ab_src=None):
    """The split player. Both sides are one video, the left side stacked over the right, so they
    can't drift apart. A canvas over the video draws each frame as the browser presents it: the
    top half left of a divider that can be dragged, the bottom half right of it. Both halves go
    through the canvas, so the browser converts their colours the same way."""
    left_src = left_src or f'{cid}_old'
    right_src = right_src or f'{cid}_new'
    ab_src = ab_src or f'{cid}_ab'
    period_attr = f' data-period="{period}"' if period else ''
    return f'''<div class="media"><div class="stage split"{period_attr} role="img" aria-label="{title}: {left_name} on the left, {right_name} on the right; Split, {left} and {right} below change the view"><video class="vab" src="media/{ab_src}.mp4" poster="media/{ab_src}.jpg" muted loop playsinline preload="auto"></video><canvas></canvas><i class="divider"></i><span class="badge bo">{left}</span><span class="badge bn">{right}</span></div>
<div class="ctl" role="group" aria-label="Playback"><button type="button" class="pp" aria-label="Pause">❚❚</button><button type="button" class="sb" aria-label="Back one frame">⏮</button><button type="button" class="sf" aria-label="Forward one frame">⏭</button><input type="range" class="scrub" min="0" max="0" step="1" value="0" aria-label="Frame"><span class="fr">0/0</span><select class="rate" aria-label="Speed"><option value="0.125">⅛×</option><option value="0.25">¼×</option><option value="0.5">½×</option><option value="1" selected>1×</option></select><i class="sep"></i><span class="ab" role="group" aria-label="Filter shown"><button type="button" data-show="split" aria-pressed="true">Split</button><button type="button" data-show="old" aria-pressed="false">{left}</button><button type="button" data-show="new" aria-pressed="false">{right}</button></span></div></div></div>'''


def export_site():
    """Copies the page and the media it references to report/site, which GitHub Pages serves."""
    site = HERE / 'site'
    page = (OUT / 'index.html').read_text()
    shutil.rmtree(site, ignore_errors=True)
    (site / 'media').mkdir(parents=True)
    (site / 'index.html').write_text(page)
    refs = set(re.findall(r'media/[\w./-]+', page))
    # The player builds each clip's paths in script: media/<id>_ab.mp4 and its poster.
    for sid, *_ in SHOWCASE:
        refs |= {f'media/{sid}_ab.{ext}' for ext in ('mp4', 'jpg')}
    for ref in sorted(refs):
        shutil.copy2(OUT / ref, site / ref)
    log(f'site: {len(list((site / "media").iterdir()))} media files')


def plot_figure(name, alt, caption):
    """A figure of one of the plots that plots.py draws."""
    shutil.copy2(HERE / 'plots' / f'{name}.png', OUT / 'media' / f'{name}.png')
    return f'<figure><a href="media/{name}.png"><img src="media/{name}.png" alt="{alt}" loading="lazy"></a><figcaption>{caption}</figcaption></figure>'


def stage_html(force):
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    for scene, frame, box, _ in SHEETS:
        make_sheet(scene, frame, box, media / f'gt_{scene}_{frame}.jpg')
    make_spin_sheet(SPIN_SPEEDS[0], media / f'spin_{SPIN_SPEEDS[0]}.jpg')
    make_rim_strip(SPIN_SPEEDS[0], media / 'spin_rim.png')
    # Thumbnails of each pass, captured once from the plugin's debug output (see report/passes).
    for f in (CRATE / 'report' / 'passes').glob('*.jpg'):
        shutil.copy(f, media / f'pass_{f.name}')
    a, b = clip_frames(1, 240)
    gt_period = (b - a + 1) if LOOP_REPEAT.get(GTCLIP_SCENE, 1) > 1 else 0
    spin_rows = ''
    for deg in SPIN_SPEEDS:
        vals = [spin_rmse(deg, cfg) for cfg, _, _ in SPIN_CONFIGS]
        spin_rows += f'<tr><td>{deg}&deg; a frame</td>' + ''.join(f'<td{" class=best" if v == min(vals) else ""}>{v:.1f}</td>' for v in vals) + '</tr>'


    # One player, with a picker that swaps the scene's two videos into it: only one pair of
    # videos is ever loaded.
    for cid, *_ in SHOWCASE:
        Image.open(media / f'{cid}_new.jpg').convert('RGB').resize((320, 180), Image.LANCZOS).save(media / f'{cid}_thumb.jpg', quality=80)
    picks = [{'id': cid, 'title': title, 'cap': cap, 'period': (clip_frames(a, b)[1] - clip_frames(a, b)[0] + 1) if cid in LOOP_REPEAT else 0}
             for cid, _, a, b, title, cap in SHOWCASE]
    first = picks[0]
    picker = ''.join(f'<button type="button" role="tab" aria-selected="{"true" if i == 0 else "false"}"><img src="media/{s["id"]}_thumb.jpg" alt="" loading="lazy"><span>{s["title"]}</span></button>'
                     for i, s in enumerate(picks))
    scenes = f'''<div class="scene hero" id="player" data-scenes='{html_attr(json.dumps(picks))}'><div class="txt"><span class="num">01</span><h3>{first["title"]}</h3><p>{first["cap"]}</p></div>
<div class="picker" role="tablist" aria-label="Scene">{picker}</div>
{player_markup(first['id'], first['title'], first['period'])}'''

    rows, groups = [], []
    for scene, title, frames, n in GROUND_TRUTH:
        for f in frames:
            nb = json.loads((CACHE / 'score' / 'old' / scene / 'scores.json').read_text())[str(f)][0]['noblur_rmse']
            vals = [nb] + [mean_rmse(c, scene, f) for c in ('old', 'new', 'full', 'nohist')]
            best = min(vals[1:])
            cells = ''.join(f'<td{" class=best" if v == best and i else ""}>{v:.1f}</td>' for i, v in enumerate(vals))
            rows.append(f'<tr><td>{title}, {f}</td>{cells}</tr>')
            groups.append((f'{title}, frame {f}', vals))
    accuracy_chart = column_bar_chart([(g, [v[1], v[2], v[4]]) for g, v in groups], ACCURACY_METHODS, 'Error (RMSE) from ground truth, 0&ndash;255 display scale. Lower is better.', axis='Error, RMSE (0&ndash;255)',
                               label='Error from ground truth per scene and frame, lower is better')
    sheets = '\n'.join(f'<figure><img src="media/gt_{s}_{f}.jpg" alt="Ground truth, old and new filter side by side." loading="lazy"><figcaption>{c} Scores are for the whole frame.</figcaption></figure>'
                       for s, f, _, c in SHEETS)

    trows, tgroups = [], []
    results = json.loads(TIMING_RESULTS.read_text())
    machines = sorted(results, key=lambda m: -results[m]['old'][TIMING[0][0]])
    for scene, title in TIMING:
        for mach in machines:
            vals = [results[mach][c].get(scene) for c in ('old', 'new')]
            best = min((v for v in vals if v is not None), default=None)
            short = mach
            trows.append(f'<tr><td>{title.split(", ")[0]}</td><td>{short}</td>' + ''.join(
                '<td>&ndash;</td>' if v is None else f'<td{" class=best" if v == best else ""}>{v:.2f}</td>'
                for v in vals) + (f'<td>{vals[0] / vals[1]:.1f}&times;</td>' if vals[0] and vals[1] else '<td>&ndash;</td>') + '</tr>')
            tgroups.append((f'{title.split(", ")[0]}, {short}', vals))
    # Per configuration, its GPU milliseconds and score, the medians over the scenes.
    cost_accuracy = json.loads((HERE / 'cost_accuracy.json').read_text())
    by_scene, pan = cost_accuracy['scenes'].values(), cost_accuracy['pan']
    cost = {c: [statistics.median(s[c][i] for s in by_scene) for i in (0, 1)] for c in next(iter(by_scene))}
    # The text quotes the speedups of the machine it names.
    speedup = {sc: results[TEXT_MACHINE]['old'][sc] / results[TEXT_MACHINE]['new'][sc] for sc, _ in TIMING}
    # One chart per machine, on the same scale, so the machines compare by eye.
    peak = max(results[m][c][sc] for m in machines for c in ('old', 'new') for sc, _ in TIMING if results[m][c].get(sc) is not None)
    perf_chart = '\n'.join(
        f'<h3 class="charthead">{mach}</h3>' + column_bar_chart(
            [(title, [results[mach][c].get(scene) for c in ('old', 'new')]) for scene, title in TIMING], CHART_METHODS,
            f'{mach}: median GPU milliseconds per frame. Lower is better.', ' ms', 2, axis='GPU time per frame (ms)',
            label=f'GPU time of the blur per scene on the {mach}, lower is better', ymax=peak)
        for mach in machines)

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>State-of-the-art motion blur for Bevy</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@112,600;125,800&family=Public+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<div class="wip" role="note"><div class="wrap"><b>Work in progress.</b> The plugin, its measurements and this page are still changing.</div></div>
<div class="hero">
<header>
<h1>State-of-the-art motion blur for Bevy</h1>
<p class="byline">Aevyrie Roessler &middot; December 19, 2026</p>
<p class="lede">I&rsquo;ve built a new motion blur for Bevy on the work behind today&rsquo;s best real-time blur, the reconstruction filters used in Unreal Engine 5 and Call of Duty, and tried to address some of the artifacts that remain in it, starting with spinning objects, which blur along curves here instead of straight lines. Throughout, I&rsquo;ve aimed to keep it friendly to the people playing: blur from turning or moving the camera can be turned down on its own (<a href="#camera">Camera motion</a>), and blur follows each frame&rsquo;s real exposure, so a higher frame rate gives a clearer image (<a href="#shutter">Shutter angle</a>). At its defaults it costs more than the blur it replaces, {cost['half'][0]:.1f} ms against {cost['old 1'][0]:.1f} (medians of four scenes), and gets much closer to the ground truth. Giving the old one more samples closes that gap only when the whole view pans fast (<a href="#perf">Performance</a>). Bevy’s current motion blur can only smear a moving object inside its own outline. The new filter, a Guertin 2014 reconstruction filter with Unreal 5–style velocity scatter, blurs it out over whatever is behind it. Pick a scene below: the player shows the old filter left of the divider and the new one right of it, on the same frames. Drag the divider, or pick <b>Old</b> or <b>New</b> under it to see either whole and click it to flip.</p>
</header>
<div class="show">
{scenes}
</div>
</div>
<nav><div class="scroll"><a href="#outline">Reconstruction</a><a href="#accuracy">Error</a><a href="#spin">Spinning wheels</a><a href="#camera">Camera motion</a><a href="#shutter">Shutter angle</a><a href="#perf">Performance</a><a href="#limits">Limits</a></div></nav>
<section>
<p>I rendered every clip at {CLIP_FPS} fps with a {CLIP_SHUTTER_DEG}&deg; shutter, open for the whole of each frame so the blur is easy to see (the plugin defaults to 180&deg;), and they play at real speed, at 2560&times;1440 with MSAA and no TAA. The new filter runs at its defaults: 8 samples, half resolution and velocity history (introduced <a href="#spin">below</a>). Keys act on the player: <b>s</b> for split, <b>o</b>/<b>n</b> or <b>f</b> to flip, space to pause, &larr; &rarr; to step a frame, [ ] for speed.</p>
<h2 id="outline">Blur that leaves the outline</h2>
<p>Post-process motion blur is a gather: each pixel averages samples taken from the rendered frame. Bevy&rsquo;s current filter, which I wrote inspired by GPU Gems 3 (with its own handling of depth between samples), has each pixel sample along its own motion. A background pixel has none, so it never picks up an object passing over it, and the blur stays inside the object&rsquo;s outline. The new filter I&rsquo;ve written is a reconstruction filter: each pixel also samples along the fastest motion near it, and keeps the samples whose motion carries them over the pixel while the shutter is open. That rebuilds what the pixel would have seen, background included.</p>
<figure><svg class="diagram" style="max-width:820px;margin:0 auto" viewBox="0 0 720 230" role="img" aria-label="A background pixel beside a moving object: the old filter samples only the pixel&rsquo;s own motion and misses the object; the new filter samples along the nearby object&rsquo;s motion and picks it up."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs><text x="170" y="22" text-anchor="middle" class="h">Per-pixel (old)</text><rect x="40" y="70" width="150" height="50" rx="4" class="streak"/><rect x="90" y="70" width="50" height="50" rx="4" fill="currentColor" opacity=".85"/><line x1="100" y1="145" x2="150" y2="145" stroke="currentColor" stroke-width="2" marker-end="url(#ah)"/><text x="125" y="165" text-anchor="middle" class="s">object motion</text><rect x="169" y="89" width="12" height="12" fill="none" stroke="#ffa31a" stroke-width="2.5"/><text x="175" y="60" text-anchor="middle" class="s">pixel</text><text x="170" y="200" text-anchor="middle" class="s">samples along its own motion: none,</text><text x="170" y="217" text-anchor="middle" class="s">so it never picks up the object</text><text x="540" y="22" text-anchor="middle" class="h">Reconstruction (new)</text><rect x="410" y="70" width="150" height="50" rx="4" class="streak"/><rect x="460" y="70" width="50" height="50" rx="4" fill="currentColor" opacity=".85"/><line x1="470" y1="145" x2="520" y2="145" stroke="currentColor" stroke-width="2" marker-end="url(#ah)"/><text x="495" y="165" text-anchor="middle" class="s">object motion</text><rect x="539" y="89" width="12" height="12" fill="none" stroke="#ffa31a" stroke-width="2.5"/><text x="545" y="60" text-anchor="middle" class="s">pixel</text><circle cx="457" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><circle cx="479" cy="95" r="4" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.5"/><circle cx="501" cy="95" r="4" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.5"/><circle cx="523" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><circle cx="545" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><circle cx="567" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><circle cx="589" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><circle cx="611" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><circle cx="633" cy="95" r="4" fill="none" stroke="#ffa31a" stroke-width="1.5"/><text x="540" y="200" text-anchor="middle" class="s">samples along the fastest motion nearby;</text><text x="540" y="217" text-anchor="middle" class="s">those whose motion crosses the pixel count</text></svg><figcaption>A still background pixel just ahead of a moving object. Its own motion is zero, so the old filter leaves it as it was and the blur stops at the object&rsquo;s outline. The new filter samples along the fastest motion in the pixel&rsquo;s neighbourhood and keeps the samples (filled) whose motion carries them over the pixel during the shutter.</figcaption></figure>
<p>Rather than invent one from scratch, I followed what shipping engines do and borrowed from each:</p>
<div class="tw"><table class="lineage">
<thead><tr><th>Part</th><th>From</th></tr></thead>
<tbody>
<tr><td>Tile max velocity, gather along the neighbourhood’s largest motion, depth and coverage weights</td><td>McGuire et al. 2012, <i>A Reconstruction Filter for Plausible Motion Blur</i></td></tr>
<tr><td>Samples alternating between the neighbourhood’s motion and the pixel’s own; weights that keep thin and sharp features</td><td>Guertin, McGuire, Luebke 2014, <i>A Fast and Stable Feature-Aware Motion Blur Filter</i></td></tr>
<tr><td>Jittered, mirrored sampling with blue noise; foreground and background blended separately; blur gathered at half resolution</td><td>Jimenez 2014, <i>Next Generation Post Processing in Call of Duty: Advanced Warfare</i></td></tr>
<tr><td>Each tile’s largest motion scattered to every tile it reaches, instead of a fixed 3&times;3 dilation, so thin fast objects reach far</td><td>Unreal Engine 5</td></tr>
<tr><td>Skipping tiles with no motion nearby</td><td>All of the above</td></tr>
<tr><td>Second-order velocity history: a circle fitted in 3D through each point&rsquo;s last three positions, so the blur follows curved paths instead of straight lines (<a href="#spin">below</a>)</td><td>New in this filter</td></tr>
<tr><td>Separate scales for blur from the camera turning and from it moving (<a href="#camera">below</a>)</td><td>New in this filter, after the Godot Motion Blur addon&rsquo;s split</td></tr>
</tbody></table></div>
<p>A few details I added matter for what you see. The fastest motion near a pixel can come from another part of the same object, pointing a few degrees off, so a sample counts if its line of motion passes within a pixel <i>or a few degrees</i> of the one being shaded; without that slack, the blur ahead of a cornering car stops at its nose. Samples spread over the neighbourhood&rsquo;s fastest blur would make slower parts fade early, so each sample in front is weighted by the ratio of its own speed to the fastest; a propeller then blurs fully along its whole length, not only at the tips. Where two blades cross a neighbourhood at different angles, a second scatter keeps the fastest motion whose blur runs well off the main line, and still pixels sample along both. With MSAA, each pixel takes the motion of its nearest sample, so a bright edge doesn&rsquo;t drag a line of background along with it.</p>
<h3 id="accuracy">Error from ground truth</h3>
<p>To check both filters, I render ground truth: each frame without blur at many instants across the shutter, averaged in HDR, which is what a camera would record. Scores are RMSE from it on a 0&ndash;255 display scale, over the pixels where either image differs from the unblurred frame, with the blur cap and bloom off. Lower is better. The new filter is shown at its defaults, half resolution with velocity history (see <a href="#spin">Spinning objects</a>); at full resolution its error is within 2 of the default in every scene (see the table). The test scene’s propeller and wheel turn 60&deg; and 120&deg; a frame, which is where velocity history lowers the error; elsewhere it changes it by 0.3 or less.</p>
{accuracy_chart}
<details class="tv"><summary>Table</summary><div class="tw"><table>
<thead><tr><th>Scene, frame</th><th>No blur</th><th>Old</th><th>New, half res (default)</th><th>New, full res</th><th>New, no velocity history</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></details>
{sheets}
<h2 id="spin">Wheels that actually spin</h2>
<p>Motion vectors give where each pixel was a frame ago, not the path it took there, so the blur runs along the straight line between the two. On something turning quickly that line cuts across each arc: the rim of a spinning wheel smears outward into a polygon instead of staying round. This is a known limit of blurring from one frame of motion, shared across engines. Unreal’s documentation covers it for fast wheels and offers a <a href="https://docs.unrealengine.com/4.27/en-US/RenderingAndGraphics/Materials/HowTo/RadialMotionBlur">radial blur material</a> instead. Users run into it on vehicle wheels in <a href="https://forums.unrealengine.com/t/wheels-of-vehicles-have-wierd-motion-blur/311842">Unreal</a> and in <a href="https://discussions.unity.com/t/hdrp-wheel-motion-vector/812408">Unity HDRP</a>.</p>
<figure><svg class="diagram" viewBox="0 0 900 340" role="img" aria-label="Left: a point&rsquo;s last three positions, joined by a straight line from the motion vector and by a circle from velocity history. Middle: on a disc turning 99 degrees a frame, straight blur paths around the rim reach far outside the disc. Right: with velocity history the paths follow the rim."><text x="150" y="22" text-anchor="middle" class="h">What history gives</text><path d="M46.6,177.4 A110,110 0 0 1 256.3,186.5" fill="none" stroke="currentColor" stroke-opacity=".35" stroke-dasharray="4 5"/><line x1="140.4" y1="105.4" x2="205.0" y2="119.7" stroke="currentColor" stroke-opacity=".6" stroke-width="2.5" stroke-dasharray="6 4"/><path d="M140.4,105.4 A110,110 0 0 1 205.0,119.7" fill="none" stroke="#ffa31a" stroke-width="3.5"/><circle cx="150" cy="215" r="3" fill="currentColor" opacity=".6"/><text x="150" y="233" text-anchor="middle" class="s">fitted centre</text><circle cx="79.3" cy="130.7" r="6" fill="var(--bg)" stroke="currentColor" stroke-width="2"/><text x="69.3" y="118.7" text-anchor="end" class="s">2 frames ago</text><circle cx="140.4" cy="105.4" r="6" fill="var(--bg)" stroke="currentColor" stroke-width="2"/><text x="140.4" y="93.4" text-anchor="middle" class="s">1 frame ago</text><circle cx="205.0" cy="119.7" r="6" fill="var(--bg)" stroke="currentColor" stroke-width="2"/><text x="215.0" y="107.7" text-anchor="start" class="s">now</text><text x="150" y="310" text-anchor="middle" class="s">motion vector: the dashed line;</text><text x="150" y="326" text-anchor="middle" class="s" style="fill:#ffa31a">history: the circle through all three</text><text x="450" y="22" text-anchor="middle" class="h">Motion vector only</text><circle cx="450" cy="175" r="80" fill="currentColor" fill-opacity=".08" stroke="currentColor" stroke-opacity=".5"/><line x1="410.5" y1="141.3" x2="489.5" y2="48.7" stroke="#ffa31a" stroke-opacity="1" stroke-width="3"/><circle cx="410.5" cy="141.3" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="423.7" cy="125.8" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="436.8" cy="110.4" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="450.0" cy="95.0" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="463.2" cy="79.6" r="4.5" fill="var(--bg)" stroke="#ffa31a" stroke-width="1.6"/><circle cx="476.3" cy="64.2" r="4.5" fill="var(--bg)" stroke="#ffa31a" stroke-width="1.6"/><circle cx="489.5" cy="48.7" r="4.5" fill="var(--bg)" stroke="#ffa31a" stroke-width="1.6"/><line x1="398.2" y1="170.9" x2="407.8" y2="49.6" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="405.7" y1="202.1" x2="342.1" y2="98.4" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="430.1" y1="223.0" x2="317.7" y2="176.4" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="462.1" y1="225.5" x2="343.8" y2="253.9" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="489.5" y1="208.7" x2="410.5" y2="301.3" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="501.8" y1="179.1" x2="492.2" y2="300.4" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="494.3" y1="147.9" x2="557.9" y2="251.6" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="469.9" y1="127.0" x2="582.3" y2="173.6" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><line x1="437.9" y1="124.5" x2="556.2" y2="96.1" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><text x="450" y="326" text-anchor="middle" class="s">samples leave the disc (hollow) and fan out</text><text x="750" y="22" text-anchor="middle" class="h">With velocity history</text><circle cx="750" cy="175" r="80" fill="currentColor" fill-opacity=".08" stroke="currentColor" stroke-opacity=".5"/><path d="M689.2,123.0 A80,80 0 0 1 810.8,123.0" fill="none" stroke="#ffa31a" stroke-opacity="1" stroke-width="3"/><circle cx="689.2" cy="123.0" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="706.4" cy="107.9" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="727.3" cy="98.3" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="750.0" cy="95.0" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="772.7" cy="98.3" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="793.6" cy="107.9" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><circle cx="810.8" cy="123.0" r="4.5" fill="#ffa31a" stroke="#ffa31a" stroke-width="1.6"/><path d="M670.2,168.7 A80,80 0 0 1 768.7,97.2" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M681.8,216.8 A80,80 0 0 1 719.4,101.1" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M719.4,248.9 A80,80 0 0 1 681.8,133.2" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M768.7,252.8 A80,80 0 0 1 670.2,181.3" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M810.8,227.0 A80,80 0 0 1 689.2,227.0" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M829.8,181.3 A80,80 0 0 1 731.3,252.8" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M818.2,133.2 A80,80 0 0 1 780.6,248.9" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M780.6,101.1 A80,80 0 0 1 818.2,216.8" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><path d="M731.3,97.2 A80,80 0 0 1 829.8,168.7" fill="none" stroke="currentColor" stroke-opacity=".45" stroke-width="1.6"/><text x="750" y="326" text-anchor="middle" class="s">samples stay on the rim</text></svg><figcaption>A disc turning 99&deg; a frame, as in the renders below. Each point&rsquo;s blur is centred on where it is now and spans the motion of one frame. From the motion vector alone that span is a straight line, so at the rim half of it, and half of its samples (one point&rsquo;s shown as dots), lands outside the disc and smears it outward into a fan. Velocity history fits a circle through each point&rsquo;s last three positions, in 3D, and samples along it as it appears on screen. Where the earlier positions are hidden, it takes the turn from the surface around the pixel instead.</figcaption></figure>
<figure><img src="media/spin_rim.png" alt="The disc&rsquo;s rim at 99 degrees a frame: ground truth, old filter, new filter without velocity history, and new filter at full resolution." loading="lazy"><figcaption>The same rim, rendered: one corner of the disc at 99&deg; a frame. Without velocity history the blur fans out past the rim; with it, it stays close to the ground truth.</figcaption></figure>
<p>I added velocity history to fix this in the filter itself, for anything that spins, with no per-object setup such as special materials or extra wheel meshes. Because the circle is fitted in 3D, a wheel seen at a slant blurs along its ellipse. It is on by default (<code>velocity_history</code>).</p>
<p>Below, the quadrant disc from the motion graphics clip spins at a constant {SPIN_SPEEDS[0]}&deg; a frame, with a 360&deg; shutter; ground truth averages {max(64, 2 * SPIN_SPEEDS[0])} instants across it, scored as above. In the truth the quadrants blur into a soft fan of colour, and the white ring and the ring of dots into clean bands, all inside a sharp rim: the disc turns within its own outline. The old filter can’t blur past that outline, so its rim stays sharp, but inside it the quadrants blur into swirls. Without velocity history, the new filter blurs in straight lines that leave the circle and throw streaks outward, and at the slower speeds it scores worst. With it, its default, the quadrants, ring and dots blur into the bands the truth shows, though the rim blurs outward where the truth stays sharp. The table gives all four speeds.</p>
<figure><a href="media/spin_{SPIN_SPEEDS[0]}.jpg"><img src="media/spin_{SPIN_SPEEDS[0]}.jpg" alt="Ground truth, old filter, new filter without velocity history and new filter at its defaults on the spinning disc, two by two." loading="lazy"></a><figcaption>Spinning disc at {SPIN_SPEEDS[0]}&deg; a frame, full frame. Click to view at full resolution.</figcaption></figure>
<div class="tw"><table>
<thead><tr><th>Disc speed</th>{''.join(f'<th>{label}</th>' for _, label, _ in SPIN_CONFIGS)}</tr></thead>
<tbody>{spin_rows}</tbody></table></div>
<p>The <a href="#player" data-scene="wheel">spinning wheels</a> clip at the top shows the same on a car: its wheels spin up from still to {WHEEL_TOP_DEG}&deg; a frame over 4 s, with the speed in the corner of each frame, so you can find where each filter gives out.</p>
<h3 id="gtclip">In motion, against ground truth</h3>
<p>The motion graphics clip again, with its ground truth beside it: each frame rendered without blur at {GTCLIP_SUBFRAMES} instants across the {CLIP_SHUTTER_DEG}&deg; shutter and averaged in HDR, with bloom off in both. The quadrant disc spins up to {QUAD_PEAK_DEG}&deg; a frame and back down twice in the loop. Velocity history fits each point&rsquo;s turn from its last three positions, so the disc blurs along its circles at every speed. Without it, each point blurs along the straight line between where it was and where it is, which cuts across the disc more and more as it spins faster.</p>
<div class="scene hero gtplayer"><div class="media">{player_markup("gtclip", "Motion graphics against ground truth", gt_period, left="Truth", right="New", left_name="ground truth", right_name="new filter", ab_src="gtclip_ab")}</div><p class="cap">Left of the divider: ground truth. Right: the new filter. Both with a {round(GTCLIP_SHUTTER * 360)}&deg; shutter, the plugin&rsquo;s default.</p></div>
{gtclip_error_chart('Error (RMSE, 0&ndash;255) from the ground truth for every frame of the clip. Error without velocity history peaks while the disc spins fastest.')[0]}
{profile_chart('How much of the time a blade covers each point across one blade&rsquo;s blur, at the propeller&rsquo;s fastest frame, at two distances from the hub. A blade covers a point for part of the frame, so the blur ramps up over a blade&rsquo;s width and is flat where the blade passed over the point throughout. Angles are from the middle of the blur.')}
<p>It runs in the prepare pass, which takes 0.3&ndash;0.7 ms a frame in all at 2560&times;1440 on the M5 MacBook Air, and it needs 22 MB of memory. Turned off, none of it is compiled in. In the scenes above where little turns by more than a few degrees a frame, it changes the error by under 3%.</p>
<h2 id="camera">Camera motion</h2>
<p>Many players turn motion blur off because the whole screen smears whenever they turn the view, which makes it hard to see while looking around. Blurring moving objects is a different matter: it makes their motion look smoother, and it doesn’t get in the way when the player turns. Engines are starting to separate the two. The community <a href="https://github.com/sphynx-owner/Godot-Motion-Blur-Addon">Godot Motion Blur Addon</a> has separate multipliers for camera rotation, camera movement and object movement, and suggests lowering camera rotation so players don&rsquo;t feel sick when looking around. Unity HDRP has a <a href="https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@16.0/manual/Post-Processing-Motion-Blur.html">Camera Motion Blur</a> toggle, and URP has a <a href="https://docs.unity3d.com/Manual/urp/Post-Processing-Motion-Blur.html">camera-only mode</a>. In Unreal, users <a href="https://forums.unrealengine.com/t/is-it-possible-to-disable-camera-motion-blur-but-leave-object-motion-blur-intact/530067">ask how to turn off camera blur and keep object blur</a>, and the setting that does it isn’t exposed.</p>
<p>So I made blur from the camera’s own motion adjustable apart from the motion of objects. <code>camera_rotation_blur</code> scales the blur from the camera turning: at 0, turning to follow the jet leaves the ground and sky sharp. <code>camera_translation_blur</code> scales the blur from the camera moving: at 0, tracking alongside the car leaves the ground sharp while its wheels still blur. Both default to 1.</p>
<p>Reprojecting each pixel’s depth with the previous frame’s camera separates camera motion from object motion, and reprojecting it again with only the previous rotation splits that into turning and moving. <code>camera_rotation_blur</code> and <code>camera_translation_blur</code> scale each, so a game can keep the streaks of flying forward while turning the view stays sharp, and moving objects blur either way. With both at the default of 1.0 the path compiles out, so it costs nothing unless used.</p>
<figure><img src="media/camera.jpg" alt="Top: tracking the jet, by default and with camera rotation blur off. Bottom: tracking the car, by default and with camera translation blur off." loading="lazy"><figcaption>Top: the camera turns to follow the jet. Bottom: the camera moves alongside the car.</figcaption></figure>
<h2 id="shutter">Shutter angle and frame rate</h2>
<p>A camera’s shutter is open for part of each frame: a 180&deg; shutter for half of it. The shutter angle is a creative choice: 180&deg; at 24 fps is the common film look, but a cinematographer narrows it for fast action, so each frame is crisp and the motion reads as sharp and staccato (the beach landing in <i>Saving Private Ryan</i> was shot at 45&deg; and 90&deg;), and widens it when motion should feel smooth and fluid. Blur is how far things move while the shutter is open, so at the same shutter angle, doubling the frame rate halves the blur in each frame.</p>
<p>When I wrote Bevy&rsquo;s first motion blur, I made <code>shutter_angle</code> work like a real camera on purpose, and the new filter keeps it. Blur is what a frame captures while the shutter is open; sizing it for some other frame rate makes no physical sense. It is also unfriendly in an interactive 3D app: if you can run at a higher frame rate, each frame should get clearer, and blur should only be there to smooth out motion that is large within a frame, as it is in a camera.</p>
<p>Unreal Engine instead sizes blur for 30 fps by default (<code>r.MotionBlur.TargetFPS</code>), whatever the frame rate: at 120 fps every frame is blurred as if the shutter stayed open for twice the frame’s own length (a 720&deg; shutter). Below, the runner over {SHUTTER_SPAN * 1000:.0f} ms, slowed down {round(round(SHUTTER_SPAN * 120) * SHUTTER_HOLD / SHUTTER_SPAN)}&times;. At 30 fps the two are the same. At 120 fps, Bevy’s blur covers a quarter as much motion, as each frame does, while the fixed blur keeps the 30 fps smear on four times as many frames.</p>
<figure class="grid2"><video src="media/shutter.mp4" poster="media/shutter.jpg" controls loop muted playsinline preload="metadata"></video><figcaption>Left: Bevy with a 180&deg; shutter. Right: blur fixed at 30 fps. Top: 30 fps, each frame held while four 120 fps frames pass below.</figcaption></figure>
<h2 id="perf">Performance</h2>
<p>These plots compare accuracy and GPU time for the old filter at several sample counts and the new one at each resolution. Accuracy is how much of the error from ground truth the blur removes: 0% is the same as motion blur off, 100% is the ground truth.</p>
{plot_figure('cost_median', 'Score against GPU time for the old filter at 1 to 8 samples, and the new one at quarter, half and full resolution.', 'Accuracy against GPU time, median of four scenes.')}
<p>The new filter can blur at quarter, half or full resolution (<code>resolution</code>). At quarter resolution without velocity history it takes as long as the old filter with 2 samples and scores {cost['quarter, no history'][1]:.0f}% to its {cost['old 2'][1]:.0f}%, but the edges of moving objects are visibly rougher, and without the history fast-spinning objects smear past their rims. Half resolution, the default, scores {cost['half'][1]:.0f}%; full resolution costs more for no better a score.</p>
{plot_figure('cost_scenes', 'The same, for each of the four scenes.', 'The same four scenes separately.')}
<p>A fast camera pan is where the old filter does best, since everything moves together and nothing blurs over a still background. Given enough samples it gets as close as the new one, at {pan['old 32'][0] / pan['half'][0]:.1f}&times; the time.</p>
{plot_figure('cost_pan', 'Score against GPU time during a fast camera pan, with the old filter at up to 32 samples.', 'Accuracy against GPU time in a fast camera pan.')}
{plot_figure('defaults', 'Score of both filters at their defaults in 11 scenes.', 'Both filters at default settings in 11 scenes. Below 0% is further from the ground truth than no blur.')}
<h3>At the same sample count</h3>
<p>I also timed both filters at 8 samples. This is the GPU time of the whole blur per frame in milliseconds (lower is better), at 2560&times;1440. The speedups in the text are from an {TEXT_MACHINE}. Each value is the median over 400 frames, taking the lower of two runs. The new filter is otherwise at its defaults: half resolution, with velocity history. It skips pixels with no motion nearby, so it gains the most when little of the screen moves: {speedup['tracers']:.1f}&times; faster than the old filter on the tracers and {speedup['test']:.1f}&times; on the test scene. With the whole screen moving (tracking the jet) it is {speedup['jet_track']:.1f}&times; faster. The close-up of spinning wheels is its worst case, where it takes {100 / speedup['wheel'] - 100:.0f}% longer: long blurs in many directions, over a moving background, take the most work.</p>
{perf_chart}
<details class="tv"><summary>Table</summary><div class="tw"><table>
<thead><tr><th>Scene</th><th>GPU</th><th>Old</th><th>New</th><th>Times faster than old</th></tr></thead>
<tbody>{''.join(trows)}</tbody></table></div></details>
<p>I kept the cost low by splitting the work into passes that skip what doesn&rsquo;t move. Tiles with no motion nearby return at once. The blur itself is gathered at half resolution, but a pixel that isn&rsquo;t moving keeps its full-resolution colour: only the blur passing over it is upsampled, taken from still neighbours on the same surface, so static detail next to motion stays sharp.</p>
<figure><svg class="diagram" viewBox="0 0 900 245" role="img" aria-label="The passes in order on the test scene: the rendered frame, each pixel&rsquo;s blur path, the fastest motion per tile, that motion carried to every tile it reaches, and the blurred result. Prepare writes a velocity history that the next frame reads."><defs><marker id="ap" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker><marker id="ap2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#ffa31a"/></marker><clipPath id="tc"><rect width="160" height="90" rx="6"/></clipPath></defs><text x="90.0" y="20" text-anchor="middle" class="h">Frame</text><text x="90.0" y="38" text-anchor="middle" class="s">colour, depth, motion</text><a href="media/pass_input_full.jpg"><g transform="translate(10.0 50)"><image href="media/pass_input.jpg" width="160" height="90" clip-path="url(#tc)" preserveAspectRatio="xMidYMid slice"/><rect width="160" height="90" rx="6" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1"/></g></a><line x1="173.0" y1="95" x2="186.0" y2="95" stroke="currentColor" stroke-width="1.5" marker-end="url(#ap)"/><text x="270.0" y="20" text-anchor="middle" class="h">Prepare</text><text x="270.0" y="38" text-anchor="middle" class="s">each pixel&rsquo;s blur path</text><a href="media/pass_prepare_full.jpg"><g transform="translate(190.0 50)"><image href="media/pass_prepare.jpg" width="160" height="90" clip-path="url(#tc)" preserveAspectRatio="xMidYMid slice"/><rect width="160" height="90" rx="6" fill="none" stroke="#ffa31a" stroke-opacity="1" stroke-width="2"/></g></a><line x1="353.0" y1="95" x2="366.0" y2="95" stroke="currentColor" stroke-width="1.5" marker-end="url(#ap)"/><text x="450.0" y="20" text-anchor="middle" class="h">Tile max</text><text x="450.0" y="38" text-anchor="middle" class="s">fastest per 16&times;16 tile</text><a href="media/pass_tilemax_full.jpg"><g transform="translate(370.0 50)"><image href="media/pass_tilemax.jpg" width="160" height="90" clip-path="url(#tc)" preserveAspectRatio="xMidYMid slice"/><rect width="160" height="90" rx="6" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1"/></g></a><line x1="533.0" y1="95" x2="546.0" y2="95" stroke="currentColor" stroke-width="1.5" marker-end="url(#ap)"/><text x="630.0" y="20" text-anchor="middle" class="h">Scatter</text><text x="630.0" y="38" text-anchor="middle" class="s">carried as far as it blurs</text><a href="media/pass_scatter_full.jpg"><g transform="translate(550.0 50)"><image href="media/pass_scatter.jpg" width="160" height="90" clip-path="url(#tc)" preserveAspectRatio="xMidYMid slice"/><rect width="160" height="90" rx="6" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1"/></g></a><line x1="713.0" y1="95" x2="726.0" y2="95" stroke="currentColor" stroke-width="1.5" marker-end="url(#ap)"/><text x="810.0" y="20" text-anchor="middle" class="h">Gather &amp; smooth</text><text x="810.0" y="38" text-anchor="middle" class="s">the reconstruction</text><a href="media/pass_gather_full.jpg"><g transform="translate(730.0 50)"><image href="media/pass_gather.jpg" width="160" height="90" clip-path="url(#tc)" preserveAspectRatio="xMidYMid slice"/><rect width="160" height="90" rx="6" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1"/></g></a><rect x="180.0" y="190" width="180" height="46" rx="8" fill="none" stroke="#ffa31a" stroke-width="1.5" stroke-dasharray="5 4"/><text x="270.0" y="210" text-anchor="middle" class="h">Velocity history</text><text x="270.0" y="227" text-anchor="middle" class="s">half res, 2 frames back</text><path d="M305.2,142 L305.2,188" stroke="#ffa31a" stroke-width="1.5" fill="none" marker-end="url(#ap2)"/><text x="313.2" y="170" class="s">writes</text><path d="M234.8,189 L234.8,143" stroke="#ffa31a" stroke-width="1.5" fill="none" marker-end="url(#ap2)"/><text x="226.8" y="170" text-anchor="end" class="s">next frame reads</text></svg><figcaption>The passes, left to right, on the test scene with camera blur off; click an image for full resolution. In the middle three, colour is the direction of motion and brightness its speed. Prepare turns each pixel&rsquo;s motion vector into its blur path, curved where velocity history shows it turning, and stores this frame&rsquo;s motion and depth for the next two frames. Tile max keeps the fastest path in each 16&times;16 tile; scatter carries it to every tile its blur reaches, so the propeller&rsquo;s blades widen into the area their blur will cover. Gather samples along those paths, and smooth evens the result and brings it back to full resolution.</figcaption></figure>
<p>Passes: <b>prepare</b> (motion to blur radius, packed with depth; tile maxima), <b>scatter</b> (tile motion spread along its direction, then again for the fastest motion off that line), <b>gather</b> (the reconstruction itself) and <b>smooth</b> (evens the samples into a streak and, below full resolution, fills in the other pixels). Options: <code>camera_rotation_blur</code>, <code>camera_translation_blur</code>, <code>resolution</code> (half by default), <code>velocity_history</code> (on by default), <code>samples</code> and <code>max_blur</code>. It runs on WebGPU and WebGL2.</p>
<h2 id="limits">Limits</h2>
<ul>
<li><b>Speeding up or slowing down.</b> The blur assumes each point moves at a steady speed during the frame. A foot that stops at the end of a step, for example, gets a blur that is too long or too short.</li>
<li><b>Many directions in one spot.</b> Each pixel blurs along at most two directions of motion. Where more cross, such as between the blades of a fast propeller, the blur can break into straight bars instead of smooth fans.</li>
<li><b>Very fast spins.</b> Past half a turn per frame, a spin looks the same as a slower one going the other way, like a wagon wheel on film. The blur still follows the right circle, but can come out too short: a wheel turning 350&deg; a frame gets the blur of one turning 10&deg;.</li>
<li><b>Hidden objects.</b> Only what&rsquo;s visible in the frame can be blurred. A tracer that is behind a pillar at that instant leaves no streak.</li>
<li><b>Grain.</b> With the default 8 samples, some noise shows where a fast object&rsquo;s blur fades out. TAA removes only part of it.</li>
</ul>
</section>
<footer>Assets used in the renders, unmodified apart from scale: <a href="https://sketchfab.com/3d-models/free-1975-porsche-911-930-turbo-8568d9d14a994b9cae59499f0dbed21e">&ldquo;FREE 1975 Porsche 911 (930) Turbo&rdquo;</a> by Lionsharp Studios, <a href="https://sketchfab.com/3d-models/mig-23-mld-7a13c91f07e042a685b4d265644fdc06">&ldquo;Mig-23 MLD&rdquo;</a> by citizensnip and <a href="https://sketchfab.com/3d-models/volkswagen-idr-with-interior-109ed75bc4df4400a308cbff7cc70f6d">&ldquo;Volkswagen I.D.R &ndash; with interior&rdquo;</a> by CassioFernandes, all <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>; the Soldier character from <a href="https://www.mixamo.com">Mixamo</a>, as included in the <a href="https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf">three.js examples</a>; HDRIs, textures and models from <a href="https://polyhaven.com">Poly Haven</a> (CC0).</footer>
<script>{JS}
// Chart tooltips.
for(const fig of document.querySelectorAll('figure.chart')){{
  const tip=fig.querySelector('.tip');
  fig.querySelectorAll('.hit').forEach(h=>{{
    h.addEventListener('pointerenter',()=>{{tip.textContent=h.dataset.tip;tip.hidden=false;}});
    h.addEventListener('pointermove',e=>{{const r=fig.getBoundingClientRect();tip.style.left=(e.clientX-r.left)+'px';tip.style.top=(e.clientY-r.top)+'px';}});
    h.addEventListener('pointerleave',()=>{{tip.hidden=true;}});
  }});
}}
</script>
</body>
</html>
'''
    (OUT / 'index.html').write_text(html)
    log(f'wrote {OUT / "index.html"}')
    export_site()


STAGES = {'samples': stage_samples, 'render': stage_render, 'shutter': stage_shutter, 'camera': stage_camera, 'gt': stage_gt, 'gtclip': stage_gtclip, 'score': stage_score, 'spin': stage_spin, 'timing': stage_timing,
          'encode': stage_encode, 'html': stage_html}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', help='comma-separated stages: ' + ','.join(STAGES))
    ap.add_argument('--force', action='store_true', help='redo the selected stages even if cached')
    args = ap.parse_args()
    if not EVAL.exists():
        sys.exit(f'build the eval first: cargo build --release --example motion_blur_eval ({EVAL} missing)')
    for name in (args.only.split(',') if args.only else STAGES):
        STAGES[name](args.force)
