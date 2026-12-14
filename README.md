# Motion blur reconstruction filter for Bevy

A per-object motion blur post process: a reconstruction filter (McGuire et al. 2012, Guertin et
al. 2014) with velocity scatter, as a standalone Bevy plugin (`src/`).

`examples/motion_blur_eval.rs` renders test scenes with either this filter or Bevy's built-in one,
for comparisons, ground truth and GPU timing. `report/build.py` turns those runs into the report.

## Bevy version

The crate depends on the `motion-blur-eval-base` branch of `aevyrie/bevy`: stock Bevy `main`
(`7092ee83a`) plus GPU timestamp queries around the built-in motion blur pass. That lets one
build time both the built-in filter (the baseline) and this one. The filter itself needs only
stock Bevy.

## Running the GPU timing

Needs Rust, Python 3 and a GPU. From the repository root:

```bash
cargo build --release --example motion_blur_eval
python3 report/fetch_assets.py
python3 -m venv .venv && .venv/bin/pip install numpy pillow imageio-ffmpeg
.venv/bin/python report/build.py --only timing --force
```

`fetch_assets.py` downloads the few models and textures the timed scenes use into `assets/`.

The timing runs three scenes (`tracers`, `test`, `jet_track`) in three configurations: the
built-in filter (`old`), and this filter at full and at half resolution (`full`, `new`). Each run
is headless at 2560×1440 and measures the median GPU time over 400 frames. Each configuration is
timed 3 times, interleaved with the others, and keeps its lowest median, since a disturbance only
adds time. The 27 runs take about 9 minutes. Every run's median is printed, and the results are
kept in `report/cache/timing/<config>/<scene>/`. Close other GPU-heavy apps while it runs.

Runs are occasionally disturbed: a burst of slow frames, from other GPU work or clock changes, can
pull a median up by 2× or more. The last `MBTIMING[final]` line of each run's `run.log` gives
`min`, `p10`, `med` and `p90`: in a clean run they are within about 20% of each other. If one is
not, that run was disturbed; the other rounds usually cover for it. `--force` redoes every run.

## Running one scene

The eval is configured with environment variables. For example, to watch the jet scene with this
filter:

```bash
MB_SCENE=jet_track MB_IMPL=new cargo run --release --example motion_blur_eval
```

`MB_IMPL=old` uses Bevy's built-in filter instead, and `MB_HALFRES=1` runs this one at half
resolution, its default in the report. The scene names and other `MB_*` options are in
`examples/motion_blur_eval.rs`. Only the timed scenes' assets are fetched by
`fetch_assets.py`; the other scenes need further downloads.

## Web demo

The web demo runs the eval in the browser, with HTML controls over the viewport for the scene, the
implementation and the blur settings. It needs a browser with WebGPU, and the assets from
`fetch_assets.py`. It offers only the scenes whose assets that script fetches. To build and serve it:

```bash
rustup target add wasm32-unknown-unknown
web/build.sh
python3 -m http.server -d target-web
```

Then open <http://localhost:8000>. Switching scenes reloads the page, and the page keeps the blur
settings across the reload.

## Asset credits

- MiG-23 model by citizensnip, CC-BY-4.0 (via Objaverse).
- Car model by CassioFernandes, CC-BY-4.0 (via Objaverse).
- Sky: "Kloofendal 48d Partly Cloudy (Pure Sky)", Poly Haven, CC0.
- Runner: the "Soldier" model from the three.js examples.
- Checker texture and environment maps from Bevy's example assets.
