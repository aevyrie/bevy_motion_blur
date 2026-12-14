//! TEMP-MB-TIMING: no-op stand-in for `gpu_timing.rs` on the web, which has no timestamp queries.
#![allow(dead_code)]
use bevy::ecs::resource::Resource;
use bevy::render::{render_resource::TextureView, renderer::RenderContext};

#[derive(Resource)]
pub struct MbTiming;
pub struct FrameStamps;

pub fn install(_: &mut bevy::app::SubApp, _: &'static [&'static str]) {}
pub fn tw<T>(_: &Option<FrameStamps>, _: u32) -> Option<T> {
    None
}
pub fn ctw<T>(_: &Option<FrameStamps>, _: u32) -> Option<T> {
    None
}
impl MbTiming {
    pub fn begin_frame(&self, _: &mut RenderContext, _: &TextureView) -> Option<FrameStamps> {
        None
    }
    pub fn finish(&self, _: Option<FrameStamps>) {}
}
