#!/usr/bin/env python3
"""Builds the old-vs-new motion blur report from scratch: renders every scene with both filters,
scores them against ground truth, times them, encodes the clips and writes `out/index.html`.

    python3 report/build.py [--only render,gt,score,timing,encode,html] [--force]

Everything expensive is cached in `report/cache`, keyed on what it depends on (the eval binary, the
shader and the settings), so a rebuild only redoes what changed. Ground truth is keyed on the scene
alone, since it renders without blur: delete `cache/gt/<scene>` to capture it again.

Needs: a release build of `examples/motion_blur_eval`, Python 3 with numpy, Pillow and
imageio-ffmpeg (set MB_PYTHON or run with such an interpreter), and a C compiler.
"""
import argparse, hashlib, json, math, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
CRATE = HERE.parent
EVAL = CRATE / 'target/release/examples/motion_blur_eval'
SHADER = CRATE / 'src/motion_blur.wesl'
CACHE = HERE / 'cache'
OUT = HERE / 'out'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = '/System/Library/Fonts/Helvetica.ttc'

# Filter configurations. `new` is the default: half resolution, 8 samples.
CONFIGS = {
    'old': {'MB_IMPL': 'old'},
    'new': {'MB_IMPL': 'new', 'MB_HALFRES': '1'},
    'full': {'MB_IMPL': 'new'},
}

# The showcase: every clip is 60 fps with a 360 degree shutter, open the whole frame. Scene time
# runs at 60 eval frames per second times MB_TIMESCALE, so a time scale of 1 is real time at 60 fps.
CLIP_FPS = 60
CLIP_ENV = {'MB_TIMESCALE': '1.0', 'MB_SHUTTER': '1.0', 'MB_MSAA': '1', 'MB_SPARSE': '1'}
SHOWCASE = [
    # (id, eval scene, first frame, last frame, title, caption)
    ('motion', 'motion', 1, 240, 'Motion graphics', 'Flat 2D shapes under an orthographic camera: a propeller that spins up from rest and back down, sliding bars, a ball bouncing off the edges, a turning ring of dots and a logo sting. Loops every 4 s.'),
    ('tracers', 'tracers', 50, 130, 'Tracers', 'Coloured rounds crossing the sky past a static camera.'),
    ('run', 'run', 20, 100, 'Runner, close up', 'A runner passing just in front of the camera.'),
    ('turn', 'car_turn', 32, 92, 'Car turn', 'A race car cornering at 30 m/s past a static camera.'),
    ('jet', 'jet', 37, 87, 'Jet pass', 'A MiG-23 passing at 250 m/s.'),
    ('blast', 'destruction', 14, 90, 'Blast', 'Blocks flung out of an explosion against the sky.'),
    ('jettrack', 'jet_track', 30, 90, 'Tracking the jet', 'The camera turns to follow the jet.'),
    ('test', 'test', 80, 240, 'Test scene', 'A runner in place, a fast pillar and a box over a plain wall.'),
]

# Shutter angle: the runner and the jet pass at 60 and 120 fps with a 180 degree shutter, and at
# 120 fps with the blur sized for 30 fps whatever the frame rate, as Unreal does by default
# (`r.MotionBlur.TargetFPS` = 30), which at 120 fps is a 720 degree shutter. Scene time runs at
# 60 eval frames per second times MB_TIMESCALE, so a 120 fps clip uses half the time scale. Each
# clip is centered on the middle of its showcase clip, and spans about a second.
# Clips whose scene repeats exactly over the clip are stored this many times over, so the
# browser's restart at the end of the file, which holds a frame for a moment, comes less often.
LOOP_REPEAT = {'motion': 3}

SHUTTER = [
    # (id, eval scene, fps, time scale, shutter, first frame, last frame, label). Every clip is
    # one second long, so a row's clips loop together.
    ('run24', 'run', 24, '2.5', '0.5', 48, 71, '24 fps, 180° (film)'),
    ('run60', 'run', 60, '1.0', '0.5', 30, 89, '60 fps, 180°'),
    ('run120', 'run', 120, '0.5', '0.5', 1, 120, '120 fps, 180°'),
    ('run120fixed', 'run', 120, '0.5', '2.0', 1, 120, '120 fps, blur fixed at 30 fps'),
    ('jet24', 'jet', 24, '2.5', '0.5', 50, 73, '24 fps, 180° (film)'),
    ('jet60', 'jet', 60, '1.0', '0.5', 32, 91, '60 fps, 180°'),
    ('jet120', 'jet', 120, '0.5', '0.5', 2, 121, '120 fps, 180°'),
    ('jet120fixed', 'jet', 120, '0.5', '2.0', 2, 121, '120 fps, blur fixed at 30 fps'),
]
# (eval scene, title, default playback speed)
SHUTTER_ROWS = [('run', 'Runner', 1), ('jet', 'Jet pass', 1)]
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
SCORE_RUNS = {'old': 1, 'new': 2, 'full': 2}
# Comparison sheets: (eval scene, frame, crop x0 y0 x1 y1, caption).
SHEETS = [
    ('test', 67, (520, 600, 1300, 1220),
     'Test scene, frame 67. The new filter blurs the hands, knee and feet past the outline and smears the box’s leading edge over the wall, as the truth does; the old one keeps a hard edge around each.'),
    ('tracers', 60, (700, 240, 1860, 940),
     'Tracers, frame 60. The new streaks match the truth in position and length; the old filter leaves each round a ball.'),
]

# GPU timing: median over 400 frames.
# Each configuration is timed this many times; the lowest median is kept.
TIMING_ROUNDS = 3
# Results per machine, kept in the repository so the page can show machines other than this one.
# The timing stage writes this machine's entry.
TIMING_RESULTS = HERE / 'timing.json'
TIMING = [('tracers', 'Tracers, static camera'), ('test', 'Test scene'), ('jet_track', 'Tracking the jet, whole screen moving')]


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def file_hash(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


_inputs = None
def inputs_hash():
    """What every render depends on: the eval binary and the shader it loads at run time."""
    global _inputs
    if _inputs is None:
        _inputs = file_hash(EVAL) + file_hash(SHADER)
    return _inputs


def stamp_ok(d, key):
    s = d / '.stamp'
    return s.exists() and s.read_text() == key


def write_stamp(d, key):
    (d / '.stamp').write_text(key)


def run_eval(d, env, last_file=None, timeout=900):
    """Runs the eval headless in `d`. With `last_file`, stops it once that file stops changing."""
    d.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, 'MB_HEADLESS': '1', 'BEVY_ASSET_ROOT': str(CRATE), **env}
    with open(d / 'run.log', 'w') as logf:
        p = subprocess.Popen(['nice', '-n', '15', str(EVAL)], cwd=d, env=full_env, stdout=logf, stderr=subprocess.STDOUT)
        t0 = time.time()
        while p.poll() is None:
            if last_file and (d / last_file).exists() and time.time() - (d / last_file).stat().st_mtime > 3:
                p.terminate()
                break
            if time.time() - t0 > timeout:
                p.kill()
                raise RuntimeError(f'eval timed out in {d}')
            time.sleep(0.5)
        p.wait()


# Two renders count as the same when no frame's mean difference exceeds this, in 8-bit levels: runs of
# the same build differ by up to about 1.7, real changes by far more.
SAME_FRAMES = 2.0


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
        for cfg in ('old', 'new'):
            d = CACHE / 'frames' / cfg / cid
            env = {**CLIP_ENV, **CONFIGS[cfg], 'MB_SCENE': scene, 'MB_SHOTS': f'{a}-{b}'}
            key = inputs_hash() + json.dumps(env, sort_keys=True)
            if not force and stamp_ok(d, key):
                continue
            # Render beside the cached frames, then keep the cached ones if they look the same:
            # the GPU's output varies a little from run to run, and frames that stay byte for
            # byte the same let the encode stage skip the clip.
            tmp = d.with_name(cid + '.next')
            shutil.rmtree(tmp, ignore_errors=True)
            t0 = time.time()
            run_eval(tmp, env, last_file=f'screenshot-f{b:03d}.png')
            n = len(list(tmp.glob('screenshot-*.png')))
            if n != b - a + 1:
                raise RuntimeError(f'{cfg}/{cid}: {n} of {b - a + 1} frames, see {tmp}/run.log')
            diff = frames_diff(d, tmp, a, b)
            if diff is not None and diff < SAME_FRAMES:
                shutil.rmtree(tmp)
                verdict = f'same as cached (worst frame {diff:.3f})'
            else:
                shutil.rmtree(d, ignore_errors=True)
                tmp.rename(d)
                verdict = 'new' if diff is None else f'changed (worst frame {diff:.3f})'
            write_stamp(d, key)
            log(f'render {cfg}/{cid}: {n} frames in {time.time() - t0:.0f}s, {verdict}')


def stage_shutter(force):
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    W, H = 960, 540
    for cid, scene, fps, scale, shutter, a, b, _ in SHUTTER:
        d = CACHE / 'frames' / 'shutter' / cid
        env = {**SHUTTER_ENV, 'MB_SCENE': scene, 'MB_TIMESCALE': scale, 'MB_SHUTTER': shutter, 'MB_SHOTS': f'{a}-{b}'}
        key = inputs_hash() + json.dumps(env, sort_keys=True)
        out = media / f'{cid}.mp4'
        if not force and stamp_ok(d, key) and out.exists():
            continue
        shutil.rmtree(d, ignore_errors=True)
        t0 = time.time()
        run_eval(d, env, last_file=f'screenshot-f{b:03d}.png')
        n = len(list(d.glob('screenshot-*.png')))
        if n != b - a + 1:
            raise RuntimeError(f'shutter/{cid}: {n} of {b - a + 1} frames, see {d}/run.log')
        tmp = CACHE / 'encode' / cid
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for i, f in enumerate(range(a, b + 1)):
            im = Image.open(d / f'screenshot-f{f:03d}.png').convert('RGB').resize((W, H), Image.LANCZOS)
            im.save(tmp / f'{i:04d}.png')
            if i == (b - a) // 2:
                im.save(media / f'{cid}.jpg', quality=82)
        subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(tmp / '%04d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'slow',
                        '-movflags', '+faststart', '-an', str(out)], check=True)
        shutil.rmtree(tmp)
        write_stamp(d, key)
        log(f'shutter {cid}: {n} frames in {time.time() - t0:.0f}s, {out.stat().st_size // 1024} KiB')


def stage_gt(force):
    for scene, _, frames, n in GROUND_TRUTH:
        d = CACHE / 'gt' / scene
        key = json.dumps([scene, frames, n, GT_ENV], sort_keys=True)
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
            run_eval(work, {**GT_ENV, 'MB_OFF': '1', 'MB_TIME_OFFSET': str(offset), 'MB_SCENE': scene, 'MB_SHOTS': shots})
            for f in frames:
                subprocess.run([tool('hdracc'), str(d / f'f{f:03d}.acc'), str(work / f'screenshot-f{f:03d}.hdr16')], check=True)
        run_eval(d / 'sharp', {**GT_ENV, 'MB_OFF': '1', 'MB_SCENE': scene, 'MB_SHOTS': shots})
        shutil.rmtree(work)
        write_stamp(d, key)
        log(f'ground truth {scene}: {len(frames)} frames x {n} in {time.time() - t0:.0f}s')


def stage_score(force):
    """Scores each configuration against ground truth, keeping the HDR output of sheet frames."""
    keep = {(s, f) for s, f, *_ in SHEETS}
    for scene, _, frames, _ in GROUND_TRUTH:
        gt = CACHE / 'gt' / scene
        for cfg, runs in SCORE_RUNS.items():
            d = CACHE / 'score' / cfg / scene
            env = {**GT_ENV, **CONFIGS[cfg], 'MB_MAXBLUR': '1', 'MB_SCENE': scene,
                   'MB_SHOTS': ','.join(str(f) for f in frames)}
            key = inputs_hash() + json.dumps([env, runs], sort_keys=True)
            if not force and stamp_ok(d, key):
                continue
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
                    if r == 0 and (scene, f) in keep:
                        shutil.copy(hdr, d / hdr.name)
                    hdr.unlink()
                shutil.rmtree(rd)
            (d / 'scores.json').write_text(json.dumps(scores))
            write_stamp(d, key)
            log(f'score {cfg}/{scene}: ' + ', '.join(f'{f}: {statistics.mean(s["rmse"] for s in v):.2f}' for f, v in scores.items()))


def stage_timing(force):
    """Each configuration is timed TIMING_ROUNDS times, interleaved so that a slow spell on the GPU
    falls on different configurations, and keeps its lowest median: a disturbance only adds time."""
    for rnd in range(TIMING_ROUNDS):
        for scene, _ in TIMING:
            for cfg in ('old', 'full', 'new'):
                d = CACHE / 'timing' / cfg / scene
                rd = d / f'run{rnd}'
                env = {**CONFIGS[cfg], 'MB_GPU_TIMING': '1', 'MB_TIMING_WINDOW': '400', 'MB_SHOTS': '500', 'MB_SCENE': scene}
                key = inputs_hash() + json.dumps(env, sort_keys=True)
                if not force and stamp_ok(rd, key):
                    continue
                shutil.rmtree(rd, ignore_errors=True)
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
                log(f'timing {cfg}/{scene} round {rnd + 1}: {med:.2f} ms (p10 {p10:.2f}, p90 {p90:.2f})')
    for scene, _ in TIMING:
        for cfg in ('old', 'full', 'new'):
            d = CACHE / 'timing' / cfg / scene
            meds = [float((d / f'run{r}' / 'total_ms.txt').read_text()) for r in range(TIMING_ROUNDS)]
            (d / 'total_ms.txt').write_text(str(min(meds)))
            log(f'timing {cfg}/{scene}: {min(meds):.2f} ms (rounds: {", ".join(f"{x:.2f}" for x in meds)})')
    results = json.loads(TIMING_RESULTS.read_text()) if TIMING_RESULTS.exists() else {}
    results[machine_name()] = {cfg: {scene: round(float((CACHE / 'timing' / cfg / scene / 'total_ms.txt').read_text()), 2)
                                     for scene, _ in TIMING} for cfg in ('old', 'new', 'full')}
    TIMING_RESULTS.write_text(json.dumps(results, indent=2) + '\n')
    log(f'timing: wrote {machine_name()} to {TIMING_RESULTS}')


def machine_name():
    """The chip and, on a Mac, the model: 'M5 MacBook Air'."""
    try:
        hw = subprocess.run(['system_profiler', 'SPHardwareDataType'], capture_output=True, text=True, check=True).stdout
        field = lambda k: re.search(rf'{k}: (.+)', hw).group(1).strip()
        return f"{field('Chip').removeprefix('Apple ')} {field('Model Name')}"
    except (OSError, subprocess.CalledProcessError, AttributeError):
        import platform
        return platform.processor() or platform.machine()


def stage_encode(force):
    """Two videos per scene, old and new, which the page plays together: the browser presents
    every frame itself, so playback holds the display rate."""
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    W, H = 1600, 900
    for cid, _, a, b, *_ in SHOWCASE:
        for cfg in ('old', 'new'):
            out = media / f'{cid}_{cfg}.mp4'
            # Keyed on the frames themselves: a rebuilt eval that renders a clip the same, as any
            # change to another scene does, leaves its video alone.
            key = frames_hash(CACHE / 'frames' / cfg / cid, a, b) + f'{W}x{H}crf22x{LOOP_REPEAT.get(cid, 1)}'
            stamp = CACHE / 'encode' / f'{cid}_{cfg}.stamp'
            if not force and out.exists() and stamp.exists() and stamp.read_text() == key:
                continue
            tmp = CACHE / 'encode' / f'{cid}_{cfg}'
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            for i, f in enumerate(range(a, b + 1)):
                im = Image.open(CACHE / 'frames' / cfg / cid / f'screenshot-f{f:03d}.png').convert('RGB').resize((W, H), Image.LANCZOS)
                for k in range(LOOP_REPEAT.get(cid, 1)):
                    im.save(tmp / f'{k * (b - a + 1) + i:04d}.png')
                if i == 0:
                    im.save(media / f'{cid}_{cfg}.jpg', quality=82)
            subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-framerate', str(CLIP_FPS), '-i', str(tmp / '%04d.png'),
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'slow',
                            '-movflags', '+faststart', '-an', str(out)], check=True)
            shutil.rmtree(tmp)
            stamp.write_text(key)
            log(f'encode {cid}_{cfg}: {out.stat().st_size // 1024} KiB')


# ---------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------

def display(a):
    """The fixed display curve scores are measured in: Reinhard, then sRGB."""
    v = np.nan_to_num(a).clip(0) / (1 + np.nan_to_num(a).clip(0))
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
:root{color-scheme:dark;--bg:#081a2e;--ink:#e9f3fb;--mute:#9fb6cc;--sky:#8fd3ff;--line:#1d3d5e;--card:#0e2f50}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Hanken Grotesk",system-ui,sans-serif;overflow-x:clip}
header,section,.show{max-width:1280px;margin:0 auto;padding:0 28px}
section .chart,section details,section .tw,section figure{max-width:1000px}
@media (max-width:640px){header,section,.show{padding:0 18px}}
header{padding-top:36px}
h1{font-weight:300;font-size:clamp(30px,4.5vw,48px);line-height:1.08;margin:0 0 10px}
h2{font-weight:600;font-size:clamp(22px,2.6vw,28px);margin:64px 0 10px}
p{max-width:72ch;margin:0 0 12px;color:var(--mute)}
p b{color:var(--ink)}
.lede{font-size:18px}
nav{display:flex;gap:18px;padding:10px 0 0;font-size:15px}
a{color:var(--sky)}
.show{margin-top:40px}.show.fps{margin-top:24px}
.chart{margin:18px 0 8px;position:relative}.charthead{margin:28px 0 -6px;font-size:17px;font-weight:600}.chart figcaption{color:var(--mute);font-size:14px;margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;color:var(--ink);margin-bottom:6px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
svg.bars{width:100%;height:auto;display:block}
svg.bars .grid{stroke:var(--line);stroke-width:1}svg.bars .tick{fill:var(--mute);font-size:13px;text-anchor:middle}
svg.bars .glabel{fill:var(--ink);font-size:14px;text-anchor:end}
svg.bars .hit{fill:transparent;cursor:default}svg.bars .hit:hover{fill:rgba(255,255,255,.08)}
svg.bars .ytick{fill:var(--mute);font-size:13px;text-anchor:end}svg.bars .elabel{fill:var(--ink);font-size:13px}
svg.bars .axis{fill:var(--mute);font-size:13px;text-anchor:middle}
svg.bars .tick.sub{fill:var(--mute);font-size:12px}
svg.bars .track{stroke:#3a5c7e;stroke-width:2}svg.bars .dot{stroke:var(--bg);stroke-width:2}
.chart .tip{position:absolute;pointer-events:none;background:#020b16;border:1px solid var(--line);color:var(--ink);font-size:13px;padding:4px 8px;border-radius:6px;white-space:nowrap;transform:translate(-50%,-130%)}
details.tv summary{cursor:pointer;color:var(--mute);font-size:14px}
.fpsrow{margin:0 0 22px}.fpsrow .ctl{margin-top:8px;border-radius:10px}.fpsrow h3{margin:0 0 8px}
.fpsgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.fpsgrid figure{margin:0}.fpsgrid video{width:100%;display:block;border-radius:6px;background:#000}
.fpsgrid figcaption{font-size:13px;color:#9aa6b2;margin-top:4px;text-align:center}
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
 header{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);column-gap:56px;align-items:start}
 header h1{grid-row:span 2}
 header .lede{font-size:16px;margin:6px 0 0}
}
.stage{position:relative;aspect-ratio:16/9;overflow:hidden;background:#000;cursor:pointer}
.stage video{position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none}
.stage .vn{clip-path:inset(0 0 0 var(--cut,50%))}.stage.new .vn{clip-path:none}.stage.old .vn{visibility:hidden}
.badge{position:absolute;top:14px;padding:6px 16px;border-radius:8px;font:800 clamp(13px,1.6vw,20px)/1.2 system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;pointer-events:none;box-shadow:0 2px 10px rgba(0,0,0,.45)}
.badge.bt{left:14px;background:rgba(20,22,26,.82);color:#e9eef3;text-transform:none;letter-spacing:0}
.badge.bo{left:14px;background:rgba(20,22,26,.82);color:#d8dde3}.badge.bn{right:14px;background:#ffa31a;color:#1a1000}
.stage.old .badge.bn,.stage.new .badge.bo{display:none}
.stage.new .badge.bn{right:auto;left:14px}
.divider{position:absolute;top:0;bottom:0;width:2px;margin-left:-1px;background:rgba(255,255,255,.85);box-shadow:0 0 4px rgba(0,0,0,.5);pointer-events:none}
.divider::after{content:'';position:absolute;top:50%;left:50%;width:28px;height:28px;margin:-14px 0 0 -14px;border-radius:50%;background:rgba(8,26,46,.85);border:2px solid rgba(255,255,255,.85)}
.stage.old .divider,.stage.new .divider{display:none}
.stage.split{cursor:ew-resize;touch-action:pan-y}
.tw{overflow-x:auto}
table{border-collapse:collapse;font-size:15px;min-width:520px;margin:8px 0 12px}
th{color:var(--mute);font-weight:600;text-align:right;padding:6px 12px}
td{text-align:right;padding:6px 12px;border-top:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
td.best{color:var(--sky);font-weight:700}
table.lineage td{text-align:left;vertical-align:top}table.lineage td:last-child{color:var(--mute);min-width:240px}table.lineage th{text-align:left}
figure{margin:16px 0}
figure img{display:block;width:100%;height:auto;border-radius:4px}
figcaption{color:var(--mute);font-size:14px;margin-top:6px;max-width:80ch}
ul{color:var(--mute);max-width:72ch;padding-left:20px}
li{margin:0 0 8px}
footer{max-width:1100px;margin:60px auto 110px;padding:16px 20px 0;border-top:1px solid var(--line);color:var(--mute);font-size:13px}
footer{margin-bottom:40px}
.ctl{display:flex;align-items:center;gap:4px;padding:6px 8px;background:var(--card);font:600 13px/1 system-ui,sans-serif}
.ctl button,.ctl select{font:inherit;min-width:34px;min-height:32px;padding:0 9px;border-radius:999px;border:0;background:transparent;color:var(--ink);cursor:pointer}
.ctl button:hover,.ctl select:hover{background:rgba(143,211,255,.15)}
.ctl button[aria-pressed=true]{background:#e9eef3;color:#0b1a29}
.ctl button[data-show=new][aria-pressed=true]{background:#ffa31a;color:#1a1000}
.ctl select{background:rgba(143,211,255,.08);padding:0 6px}
.ctl select option{background:var(--bg)}
.ctl input[type=range]{flex:1;min-width:60px;accent-color:var(--sky);margin:0 6px;cursor:pointer}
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
    return {st,ctl,v:st.querySelector('.vo'),f:st.querySelector('.vn'),dv:st.querySelector('.divider'),
      pp:ctl.querySelector('.pp'),scrub:ctl.querySelector('.scrub'),fr:ctl.querySelector('.fr'),rate:ctl.querySelector('.rate'),
      ab:[...ctl.querySelectorAll('[data-show]')],x:0.5,show:'split',paused:false,visible:false,fps:+st.dataset.fps||60,period:+st.dataset.period||0};});
  const both=c=>[c.v,c.f];
  // A clip stored several times over counts frames within one period.
  const frames=c=>c.period||Math.round((c.v.duration||0)*c.fps);
  const frameOf=c=>{const f=Math.floor(c.v.currentTime*c.fps+1e-3);return c.period?f%c.period:f;};
  const ui=c=>{const n=frames(c);if(n>0){const f=Math.min(frameOf(c),n-1);c.scrub.max=n-1;c.scrub.value=f;c.fr.textContent=(f+1)+'/'+n;}};
  const place=c=>{c.st.style.setProperty('--cut',(c.x*100)+'%');c.dv.style.left=(c.x*100)+'%';};
  const apply=c=>{const r=+c.rate.value;both(c).forEach(v=>{v.defaultPlaybackRate=r;v.playbackRate=r;});
    if(!c.paused&&c.visible){c.f.currentTime=c.v.currentTime;both(c).forEach(v=>v.play().catch(()=>{}));}
    else{both(c).forEach(v=>v.pause());c.f.currentTime=c.v.currentTime;}
    c.pp.textContent=c.paused?'▶':'❚❚';c.pp.setAttribute('aria-label',c.paused?'Play':'Pause');};
  const setPaused=(c,p)=>{c.paused=p;apply(c);};
  const seek=(c,f)=>{const n=frames(c);if(!(n>0))return;f=((f%n)+n)%n;both(c).forEach(v=>v.currentTime=(f+0.5)/c.fps);ui(c);};
  // Steps by one frame, landing mid-frame so the browser shows exactly that frame.
  const step=(c,d)=>{setPaused(c,true);seek(c,frameOf(c)+d);};
  const setShow=(c,s)=>{c.show=s;c.st.classList.remove('split','old','new');c.st.classList.add(s);
    c.ab.forEach(b=>b.setAttribute('aria-pressed',b.dataset.show===s));};
  const flip=c=>setShow(c,c.show==='old'?'new':'old');
  // Keeps the new video on the old one's frame, across a loop too. A small drift is taken up by
  // running the new one a few percent fast or slow, which shows no jump; only one of more than
  // three frames moves it back in line at once.
  const sync=c=>{const r=+c.rate.value;if(c.v.paused||c.f.seeking||c.v.seeking){c.f.playbackRate=r;return;}
    const D=c.v.duration;if(!D)return;let d=c.f.currentTime-c.v.currentTime;d-=D*Math.round(d/D);
    if(Math.abs(d)>3/c.fps){c.f.currentTime=c.v.currentTime;c.f.playbackRate=r;return;}
    c.f.playbackRate=Math.abs(d)<0.25/c.fps?r:r*(1-Math.max(-0.1,Math.min(0.1,d*4)));};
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
    c.paused=reduce;place(c);
    ['loadedmetadata','seeked'].forEach(e=>c.v.addEventListener(e,()=>ui(c)));
    c.v.addEventListener('timeupdate',()=>{ui(c);sync(c);});
    const tick=()=>{ui(c);sync(c);c.v.requestVideoFrameCallback(tick);};
    if(c.v.requestVideoFrameCallback)c.v.requestVideoFrameCallback(tick);else setInterval(()=>sync(c),250);
    c.pp.addEventListener('click',()=>setPaused(c,!c.paused));
    c.ctl.querySelector('.sb').addEventListener('click',()=>step(c,-1));
    c.ctl.querySelector('.sf').addEventListener('click',()=>step(c,1));
    c.scrub.addEventListener('input',()=>{setPaused(c,true);seek(c,+c.scrub.value);});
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
}
'''


# Methods and their colors; checked for separation (also under colour blindness) and contrast on
# the page's background.
METHODS = [('No blur', '#7f8e9e'), ('Old', '#338ced'), ('New, half res (default)', '#0aac23'), ('New, full res', '#0aac23')]
# What the charts compare: the old filter and the new one at its defaults.
CHART_METHODS = [('Old', '#338ced'), ('New', '#0aac23')]
# Methods drawn hatched.
HOLLOW = {'New, full res'}


SCENE_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b']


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


def stage_html(force):
    media = OUT / 'media'
    media.mkdir(parents=True, exist_ok=True)
    for scene, frame, box, _ in SHEETS:
        make_sheet(scene, frame, box, media / f'gt_{scene}_{frame}.jpg')

    scenes = '\n'.join(f'''<div class="scene{' hero' if i == 0 else ''}"><div class="txt"><span class="num">{i + 1:02d}</span><h3>{title}</h3><p>{cap}</p></div><div class="media">
<div class="stage split"{f' data-period="{b - a + 1}"' if cid in LOOP_REPEAT else ''} role="img" aria-label="{title}: old filter on the left, new on the right; Split, Old and New below change the view"><video class="vo" src="media/{cid}_old.mp4" poster="media/{cid}_old.jpg" muted loop playsinline preload="auto"></video><video class="vn" src="media/{cid}_new.mp4" poster="media/{cid}_new.jpg" muted loop playsinline preload="auto"></video><i class="divider"></i><span class="badge bo">Old</span><span class="badge bn">New</span></div>
<div class="ctl" role="group" aria-label="{title} playback"><button type="button" class="pp" aria-label="Pause">❚❚</button><button type="button" class="sb" aria-label="Back one frame">⏮</button><button type="button" class="sf" aria-label="Forward one frame">⏭</button><input type="range" class="scrub" min="0" max="0" step="1" value="0" aria-label="Frame"><span class="fr">0/0</span><select class="rate" aria-label="Speed"><option value="0.125">⅛×</option><option value="0.25">¼×</option><option value="0.5">½×</option><option value="1" selected>1×</option></select><i class="sep"></i><span class="ab" role="group" aria-label="Filter shown"><button type="button" data-show="split" aria-pressed="true">Split</button><button type="button" data-show="old" aria-pressed="false">Old</button><button type="button" data-show="new" aria-pressed="false">New</button></span></div></div></div>'''
                       for i, (cid, _, a, b, title, cap) in enumerate(SHOWCASE))
    shutter_clips = '\n'.join(
        f'<div class="fpsrow" data-rate="{rate}"><h3>{name}</h3><div class="fpsgrid">'
        + ''.join(f'<figure><video src="media/{cid}.mp4" poster="media/{cid}.jpg" muted playsinline preload="auto"></video><figcaption>{label}</figcaption></figure>'
                  for cid, sc, _, _, _, _, _, label in SHUTTER if sc == scene)
        + '</div>'
        + f'''<div class="ctl" role="group" aria-label="{name} playback"><button type="button" class="pp" aria-label="Pause">❚❚</button><button type="button" class="sb" aria-label="Back one frame">⏮</button><button type="button" class="sf" aria-label="Forward one frame">⏭</button><input type="range" class="scrub" min="0" max="119" step="1" value="0" aria-label="Frame"><span class="fr">1/120</span><select class="rate" aria-label="Speed">'''
        + ''.join(f'<option value="{r}"{" selected" if r == rate else ""}>{t}</option>' for r, t in ((0.125, '⅛×'), (0.25, '¼×'), (0.5, '½×'), (1, '1×')))
        + '</select></div></div>'
        for scene, name, rate in SHUTTER_ROWS)

    rows, groups = [], []
    for scene, title, frames, n in GROUND_TRUTH:
        for f in frames:
            nb = json.loads((CACHE / 'score' / 'old' / scene / 'scores.json').read_text())[str(f)][0]['noblur_rmse']
            vals = [nb] + [mean_rmse(c, scene, f) for c in ('old', 'new', 'full')]
            best = min(vals[1:])
            cells = ''.join(f'<td{" class=best" if v == best and i else ""}>{v:.1f}</td>' for i, v in enumerate(vals))
            rows.append(f'<tr><td>{title}, {f}</td>{cells}</tr>')
            groups.append((f'{title}, frame {f}', vals))
    accuracy_chart = column_bar_chart([(g, v[1:3]) for g, v in groups], CHART_METHODS, 'Error (RMSE) from ground truth, 0&ndash;255 display scale. Lower is better.', axis='Error, RMSE (0&ndash;255)',
                               label='Error from ground truth per scene and frame, lower is better')
    sheets = '\n'.join(f'<figure><img src="media/gt_{s}_{f}.jpg" alt="Ground truth, old and new filter side by side." loading="lazy"><figcaption>{c} Scores are for the whole frame.</figcaption></figure>'
                       for s, f, _, c in SHEETS)

    trows, tgroups = [], []
    results = json.loads(TIMING_RESULTS.read_text())
    machines = sorted(results, key=lambda m: -results[m]['old'][TIMING[0][0]])
    for scene, title in TIMING:
        for mach in machines:
            vals = [results[mach][c].get(scene) for c in ('old', 'new', 'full')]
            best = min((v for v in vals if v is not None), default=None)
            short = mach
            trows.append(f'<tr><td>{title.split(", ")[0]}</td><td>{short}</td>' + ''.join(
                '<td>&ndash;</td>' if v is None else f'<td{" class=best" if v == best else ""}>{v:.2f}</td>'
                for v in vals) + (f'<td>{vals[0] / vals[1]:.1f}&times;</td>' if vals[0] and vals[1] else '<td>&ndash;</td>') + '</tr>')
            tgroups.append((f'{title.split(", ")[0]}, {short}', vals))
    # One chart per machine, on the same scale, so the machines compare by eye.
    peak = max(results[m][c][sc] for m in machines for c in ('old', 'new') for sc, _ in TIMING)
    perf_chart = '\n'.join(
        f'<h3 class="charthead">{mach}</h3>' + column_bar_chart(
            [(title, [results[mach][c][scene] for c in ('old', 'new')]) for scene, title in TIMING], CHART_METHODS,
            f'{mach}: median GPU milliseconds per frame. Lower is better.', ' ms', 2, axis='GPU time per frame (ms)',
            label=f'GPU time of the blur per scene on the {mach}, lower is better', ymax=peak)
        for mach in machines)

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bevy motion blur: old vs new</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<header>
<h1>Bevy motion blur, old vs new</h1>
<p class="lede">Bevy’s current motion blur can only smear a moving object inside its own outline. The new filter, a Guertin 2014 reconstruction filter with Unreal 5–style velocity scatter, blurs it out over whatever is behind it. Each scene below shows the old filter left of the divider and the new one right of it, on the same frames: drag the divider, or pick <b>Old</b> or <b>New</b> under a clip to see either whole and click it to flip. Each clip has its own scrubber, frame step and speed.</p>
<nav><a href="#shutter">Shutter angle</a><a href="#accuracy">Error</a><a href="#perf">Performance</a><a href="#how">How it works</a><a href="#limits">Limits</a></nav>
</header>
<div class="show">
{scenes}
</div>
<section>
<p>Clips are 60 fps with a 360&deg; shutter, open for the whole of each frame, and play at real speed, rendered at 2560&times;1440 with MSAA and no TAA. The new filter is at its defaults: 8 samples, half resolution. Keys act on the clip in the middle of the window: <b>s</b> for split, <b>o</b>/<b>n</b> or <b>f</b> to flip, space to pause, &larr; &rarr; to step a frame, [ ] for speed.</p>
<h2 id="shutter">Shutter angle and frame rate</h2>
<p>A camera’s shutter is open for part of each frame: a 180&deg; shutter for half of it. Film is shot at 24 fps with a 180&deg; shutter, which is where the familiar look of motion blur in movies comes from. Blur is how far things move while the shutter is open, so at the same shutter angle, doubling the frame rate halves the blur in each frame. Motion reads the same overall, with each frame sharper and twice as many of them. <code>shutter_angle</code> works the same way: it is the fraction of the frame the shutter is open, and the blur follows each frame’s own motion.</p>
<p>Some engines instead keep blur the same length at any frame rate. Unreal Engine sizes it for 30 fps by default (<code>r.MotionBlur.TargetFPS</code>), so at 120 fps every frame is blurred as if the shutter stayed open for twice the frame’s own length (a 720&deg; shutter): fast motion smears. Each clip plays at its own frame rate, and each row’s clips loop together. On a 60&nbsp;Hz display the 120 fps clips show every other frame at 1×; at ½× or slower they show every frame.</p>
</section>
<div class="show fps">
{shutter_clips}
</div>
<section>
<h2 id="accuracy">Error from ground truth</h2>
<p>Ground truth is each frame rendered without blur at many instants across the shutter and averaged in HDR: what a camera would record. Scores are RMSE from it on a 0&ndash;255 display scale, over the pixels where either image differs from the unblurred frame, with the blur cap and bloom off. Lower is better. The new filter is shown at its default, half resolution; at full resolution its error is within 2 of that in every scene (see the table).</p>
{accuracy_chart}
<details class="tv"><summary>Table</summary><div class="tw"><table>
<thead><tr><th>Scene, frame</th><th>No blur</th><th>Old</th><th>New, half res (default)</th><th>New, full res</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></details>
{sheets}
<h2 id="perf">Performance</h2>
<p>GPU time of the whole blur per frame in milliseconds (lower is better), at 2560&times;1440 on two Macs at either end of Apple’s range: an M5 MacBook Air and an M4 Max. Each value is the median over 400 frames, taking the lowest of three runs. The new filter skips pixels with no motion nearby, so it gains the most when little of the screen moves, and it gains far more on the Air’s small GPU. On the M5 MacBook Air it is 1.5&ndash;2.7&times; faster than the old filter; on the M4 Max it is 1.0&ndash;1.7&times; faster, and with the whole screen moving (tracking the jet) the two cost about the same. The new filter is shown at its default, half resolution. Full resolution costs up to 55% more, the most when the whole screen moves, and on the M4 Max that makes it slower than the old filter there (see the table). On the M4 Max the test scene’s frame times spread by 35% or more within every run, so its numbers there are rough.</p>
{perf_chart}
<details class="tv"><summary>Table</summary><div class="tw"><table>
<thead><tr><th>Scene</th><th>GPU</th><th>Old</th><th>New, half res (default)</th><th>New, full res</th><th>Default, times faster than old</th></tr></thead>
<tbody>{''.join(trows)}</tbody></table></div></details>
<h2 id="how">How it works</h2>
<p>Two families of post-process motion blur are in use. Both are gathers: each pixel averages samples taken from the frame. What differs is which motion a pixel samples along.</p>
<ul>
<li><b>Per-pixel blur</b> (Bevy’s current filter, GPU Gems 3 era): each pixel samples along its own motion. A background pixel has none, so it never picks up an object passing over it, and blur stays inside the object’s outline.</li>
<li><b>Reconstruction blur</b> (the new filter): each pixel also samples along the fastest motion near it, and weighs each sample by whether it actually crosses the pixel during the shutter. That rebuilds what the pixel would have seen, background included.</li>
</ul>
<p>The new filter follows what shipping engines do, and borrows from each:</p>
<div class="tw"><table class="lineage">
<thead><tr><th>Part</th><th>From</th></tr></thead>
<tbody>
<tr><td>Tile max velocity, gather along the neighbourhood’s largest motion, depth and coverage weights</td><td>McGuire et al. 2012, <i>A Reconstruction Filter for Plausible Motion Blur</i></td></tr>
<tr><td>Samples alternating between the neighbourhood’s motion and the pixel’s own; weights that keep thin and sharp features</td><td>Guertin, McGuire, Luebke 2014, <i>A Fast and Stable Feature-Aware Motion Blur Filter</i></td></tr>
<tr><td>Jittered, mirrored sampling with blue noise; foreground and background blended separately; blur gathered at half resolution</td><td>Jimenez 2014, <i>Next Generation Post Processing in Call of Duty: Advanced Warfare</i></td></tr>
<tr><td>Each tile’s largest motion scattered to every tile it reaches, instead of a fixed 3&times;3 dilation, so thin fast objects reach far</td><td>Unreal Engine 5</td></tr>
<tr><td>Skipping tiles with no motion nearby</td><td>All of the above</td></tr>
</tbody></table></div>
<p>A few details are less common. None is claimed as new, but each fixes something visible:</p>
<ul>
<li><b>Static detail survives half resolution.</b> A pixel that isn’t moving keeps its full-resolution colour; only the blur passing over it is upsampled, taken from static neighbours on the same surface. Upsampling the whole blurred colour, the usual approach, softens everything near motion.</li>
<li><b>Sweep test with an angle tolerance.</b> A sample only counts if its line of motion passes within a pixel, or a few degrees, of the pixel being shaded. The tolerance matters on turning objects: the fastest motion nearby can come from another part of the object and point a few degrees off, and without slack the blur ahead of a cornering car stops at its nose.</li>
<li><b>Edges move with the object in front.</b> With MSAA, each pixel takes the motion of its nearest sample rather than sample 0, so a bright object’s edge no longer drags a one-pixel line of background along with it.</li>
<li><b>Camera rotation and translation, separately.</b> Reprojecting each pixel’s depth with the previous frame’s camera separates camera motion from object motion, and reprojecting it again with only the previous rotation splits that into turning and moving. <code>camera_rotation_blur</code> and <code>camera_translation_blur</code> scale each, so a game can keep the streaks of flying forward while turning the view stays sharp, and moving objects blur either way. Unity and Unreal scale camera blur as a whole; with both at the default of 1.0 the path compiles out, so it costs nothing unless used.</li>
</ul>
<p>Passes: <b>prepare</b> (motion to blur radius, packed with depth; tile maxima), <b>scatter</b> (tile motion spread along its direction), <b>gather</b> (the reconstruction itself) and <b>smooth</b> (evens the samples into a streak and, at half resolution, fills in the full-resolution pixels). Options: <code>camera_rotation_blur</code>, <code>camera_translation_blur</code>, <code>half_resolution</code> (on by default), <code>samples</code> and <code>max_blur</code>. It runs on WebGPU and WebGL2.</p>
<h2 id="limits">Limits</h2>
<ul>
<li>Motion vectors cover one frame and the blur follows a straight line, so motion that speeds up or turns within a frame, like a foot at the end of its swing, blurs to the wrong length.</li>
<li>Anything hidden at the rendered instant, such as a tracer behind a pillar, has no pixels to blur.</li>
<li>At 8 samples some grain remains where a fast object’s blur fades out; TAA only partly removes it there.</li>
</ul>
</section>
<footer>Assets: Poly Haven textures and HDRIs (CC0); “Mig-23 MLD” by citizensnip and “Volkswagen I.D.R” by CassioFernandes (CC-BY 4.0, via Sketchfab); Soldier (Mixamo, via the three.js examples).</footer>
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
// Frame rate rows: one set of controls drives all of a row's clips, which run on the clock of the
// 120 fps clip: they start together, restart together once all have ended, and one more than
// 0.1 s off is moved back in line. Steps and the scrubber move by 120ths of a second.
for(const row of document.querySelectorAll('.fpsrow')){{
  const vs=[...row.querySelectorAll('video')],m=vs[vs.length-2],ctl=row.querySelector('.ctl');
  const pp=ctl.querySelector('.pp'),scrub=ctl.querySelector('.scrub'),fr=ctl.querySelector('.fr'),rate=ctl.querySelector('.rate');
  let visible=false,paused=matchMedia('(prefers-reduced-motion: reduce)').matches;
  const N=120;
  const show=()=>{{const f=Math.min(N-1,Math.floor(m.currentTime*N+1e-3));scrub.value=f;fr.textContent=(f+1)+'/'+N;}};
  const apply=()=>{{const r=+rate.value;vs.forEach(v=>{{v.defaultPlaybackRate=r;v.playbackRate=r;}});
    if(!paused&&visible){{if(vs.every(v=>v.ended))vs.forEach(v=>v.currentTime=0);vs.forEach(v=>{{if(!v.ended)v.play().catch(()=>{{}});}});}}else vs.forEach(v=>v.pause());
    pp.textContent=paused?'▶':'❚❚';pp.setAttribute('aria-label',paused?'Play':'Pause');}};
  const seek=f=>{{paused=true;apply();f=((f%N)+N)%N;vs.forEach(v=>v.currentTime=Math.min((f+0.5)/N,v.duration-1e-3||0));show();}};
  vs.forEach(v=>v.addEventListener('ended',()=>{{if(vs.every(x=>x.ended)&&!paused&&visible){{vs.forEach(x=>x.currentTime=0);apply();}}}}));
  setInterval(()=>{{if(visible&&!paused&&!m.paused&&!m.ended){{const t=m.currentTime;vs.forEach(v=>{{if(v!==m&&!v.ended&&!v.seeking&&Math.abs(v.currentTime-t)>0.1)v.currentTime=t;}});}}}},250);
  const tick=()=>{{show();m.requestVideoFrameCallback(tick);}};if(m.requestVideoFrameCallback)m.requestVideoFrameCallback(tick);
  ['seeked','timeupdate'].forEach(e=>m.addEventListener(e,show));
  pp.addEventListener('click',()=>{{paused=!paused;apply();}});
  ctl.querySelector('.sb').addEventListener('click',()=>seek(Math.floor(m.currentTime*N+1e-3)-1));
  ctl.querySelector('.sf').addEventListener('click',()=>seek(Math.floor(m.currentTime*N+1e-3)+1));
  scrub.addEventListener('input',()=>seek(+scrub.value));
  rate.addEventListener('change',apply);
  addEventListener('mbfocus',e=>{{visible=e.detail===row;apply();}});
}}
</script>
</body>
</html>
'''
    (OUT / 'index.html').write_text(html)
    log(f'wrote {OUT / "index.html"}')


STAGES = {'render': stage_render, 'shutter': stage_shutter, 'gt': stage_gt, 'score': stage_score, 'timing': stage_timing,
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
