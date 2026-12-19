#!/usr/bin/env python3
"""Download the assets the timing scenes (tracers, test, jet_track) need into `assets/`.

Standard library only. Files that already exist are skipped, so it is safe to rerun.

The other eval scenes need more: Sponza, the Poly Haven forest models (which the forest scenes
load as offline-decimated `_lod` copies), the ground textures and the Sketchfab dioramas. Those
are not fetched here.
"""
import pathlib
import sys
import urllib.request

CRATE = pathlib.Path(__file__).resolve().parent.parent
ASSETS = CRATE / 'assets'

# The Bevy commit the eval's Bevy branch is based on, for Bevy's own example assets.
BEVY = 'https://raw.githubusercontent.com/bevyengine/bevy/7092ee83ae8dcbd8d6cd4e8f2429ff68fd7b3771/assets'

FILES = {
    # Bevy example assets.
    'textures/uv_checker_bw.png': f'{BEVY}/textures/uv_checker_bw.png',
    'environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2': f'{BEVY}/environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2',
    'environment_maps/pisa_specular_rgb9e5_zstd.ktx2': f'{BEVY}/environment_maps/pisa_specular_rgb9e5_zstd.ktx2',
    # Sky: "Kloofendal 48d Partly Cloudy (Pure Sky)", Poly Haven, CC0.
    'eval_dl/sky_kloofendal_2k.hdr':
        'https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/kloofendal_48d_partly_cloudy_puresky_2k.hdr',
    # Jet: MiG-23 by citizensnip, CC-BY-4.0, via the Objaverse dataset.
    'eval_dl/mig23.glb':
        'https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-005/7a13c91f07e042a685b4d265644fdc06.glb',
    # Car (car_turn scene): by CassioFernandes, CC-BY-4.0, via the Objaverse dataset.
    'eval_dl/idr.glb':
        'https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/000-028/109ed75bc4df4400a308cbff7cc70f6d.glb',
    # Ground: "Gravelly Sand" by Dario Barresi, Poly Haven, CC0.
    'eval_dl/gravelly_sand/gravelly_sand_diff_2k.png': 'https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/gravelly_sand/gravelly_sand_diff_2k.png',
    'eval_dl/gravelly_sand/gravelly_sand_nor_gl_2k.png': 'https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/gravelly_sand/gravelly_sand_nor_gl_2k.png',
    'eval_dl/gravelly_sand/gravelly_sand_arm_2k.png': 'https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/gravelly_sand/gravelly_sand_arm_2k.png',
    # Runner: the three.js example "Soldier" model. (Older local copies had its JPEG textures
    # re-encoded as PNG; with Bevy's `jpeg` feature on, the original loads as it is.)
    'eval_dl/Soldier.glb': 'https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Soldier.glb',
}


def main():
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / 'eval_dl').mkdir(exist_ok=True)

    # The eval loads the filter's shader through the asset server, so that it can be edited live.
    wesl = ASSETS / 'eval_dl' / 'motion_blur.wesl'
    if not wesl.exists():
        wesl.symlink_to(CRATE / 'src' / 'motion_blur.wesl')

    for rel, url in FILES.items():
        dest = ASSETS / rel
        if dest.exists():
            print(f'have  {rel}')
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f'fetch {rel}', flush=True)
        req = urllib.request.Request(url, headers={'User-Agent': 'asset-fetch'})
        tmp = dest.with_suffix(dest.suffix + '.part')
        with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)


if __name__ == '__main__':
    sys.exit(main())
