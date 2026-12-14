#!/bin/sh
# Builds the web demo into target-web/. Serve it with `python3 -m http.server -d target-web`.
#
# The wasm-bindgen CLI must be the same version as the wasm-bindgen crate in Cargo.lock. Set
# WASM_BINDGEN to its path when the one on PATH is a different version.
set -e
cd "$(dirname "$0")/.."

RUSTFLAGS='--cfg getrandom_backend="wasm_js"' \
    cargo build --release --target wasm32-unknown-unknown --example motion_blur_eval
"${WASM_BINDGEN:-wasm-bindgen}" --target web --no-typescript --out-dir target-web \
    target/wasm32-unknown-unknown/release/examples/motion_blur_eval.wasm
cp web/index.html target-web/
# Bevy loads assets from `assets/` next to the page.
ln -sfn ../assets target-web/assets
