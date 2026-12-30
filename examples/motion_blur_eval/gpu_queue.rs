//! The machine's GPU queue (gpuq), when one is running: a small client for its HTTP protocol, so
//! the eval builds anywhere and only queues where a queue exists.
//!
//! - **Ready** once the pipeline cache has had nothing waiting and no new pipeline for
//!   `SETTLE_FRAMES` frames in a row (or after `WARMUP_TIMEOUT`), with or without a queue.
//! - **Warm-up** runs outside the queue, its frames kept at least `IDLE_INTERVAL` apart so it
//!   barely loads the GPU.
//! - **Work** ([`GpuQueue::start_work`]) runs in slots: one is requested before the next frame
//!   renders, and released after about `RELEASE_AFTER` and at exit, each time once the GPU is idle.
//!
//! The queue is at `GPUQ_ADDR`, by default 127.0.0.1:47474. With none answering there, or with the
//! GPU already locked around the process (`SURFACE_RC_GPU_LOCKED`), frames render unqueued. If one
//! answers at first and stops, the run ends.

use bevy::prelude::*;
use bevy::render::render_resource::{PipelineCache, PollType};
use bevy::render::renderer::RenderDevice;
use bevy::render::{Render, RenderApp, RenderSystems};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SETTLE_FRAMES: u32 = 10;
const WARMUP_TIMEOUT: Duration = Duration::from_secs(120);
const IDLE_INTERVAL: Duration = Duration::from_millis(100);
const RELEASE_AFTER: Duration = Duration::from_secs(10);

pub struct GpuQueuePlugin {
    /// shown in the queue
    pub name: String,
    /// alone on the GPU (timings) rather than in a shared slot (renders)
    pub exclusive: bool,
}

#[derive(Resource, Clone)]
pub struct GpuQueue(Arc<Shared>);

struct Shared {
    addr: Option<SocketAddr>,
    name: String,
    exclusive: bool,
    start: Instant,
    ready: AtomicBool,
    working: AtomicBool,
    exiting: AtomicBool,
    slot: Mutex<Option<Slot>>,
}

struct Slot {
    // Held open for the length of the slot: the queue ends a slot whose request it sees closed.
    _stream: TcpStream,
    token: String,
    since: Instant,
}

impl GpuQueue {
    /// Warm-up is done: every pipeline the scene queued is compiled.
    pub fn is_ready(&self) -> bool {
        self.0.ready.load(Relaxed)
    }

    /// From the next frame on, frames are work and render in slots.
    pub fn start_work(&self) {
        self.0.working.store(true, Relaxed);
    }
}

impl Plugin for GpuQueuePlugin {
    fn build(&self, app: &mut App) {
        let addr = daemon_addr();
        if addr.is_none() {
            warn!("no GPU queue: rendering unqueued");
        }
        let queue = GpuQueue(Arc::new(Shared {
            addr,
            name: self.name.clone(),
            exclusive: self.exclusive,
            start: Instant::now(),
            ready: AtomicBool::new(false),
            working: AtomicBool::new(false),
            exiting: AtomicBool::new(false),
            slot: Mutex::new(None),
        }));
        app.insert_resource(queue.clone()).add_systems(Last, note_exit);
        app.sub_app_mut(RenderApp)
            .insert_resource(queue)
            .add_systems(Render, begin_frame.before(RenderSystems::ExtractCommands))
            .add_systems(Render, end_frame.in_set(RenderSystems::Cleanup));
    }
}

fn daemon_addr() -> Option<SocketAddr> {
    if std::env::var("SURFACE_RC_GPU_LOCKED").is_ok_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    let addr = std::env::var("GPUQ_ADDR").unwrap_or_else(|_| "127.0.0.1:47474".into());
    let addr = addr.to_socket_addrs().ok()?.next()?;
    TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
    Some(addr)
}

fn note_exit(mut exit: MessageReader<AppExit>, queue: Res<GpuQueue>) {
    if exit.read().next().is_some() {
        queue.0.exiting.store(true, Relaxed);
    }
}

/// Render world, before anything is recorded: holds a slot for work frames, spaces out the rest.
fn begin_frame(queue: Res<GpuQueue>, device: Res<RenderDevice>, mut last: Local<Option<Instant>>) {
    let sh = &queue.0;
    // A slot taken while exiting would never be released.
    if sh.addr.is_none() || sh.exiting.load(Relaxed) {
        return;
    }
    if !sh.working.load(Relaxed) {
        if let Some(t) = *last
            && t.elapsed() < IDLE_INTERVAL
        {
            std::thread::sleep(IDLE_INTERVAL - t.elapsed());
        }
        *last = Some(Instant::now());
        return;
    }
    let mut slot = sh.slot.lock().unwrap();
    if slot.as_ref().is_some_and(|s| s.since.elapsed() >= RELEASE_AFTER) {
        release(sh, &device, &mut slot);
    }
    if slot.is_none() {
        // Carrying on without a slot would skew this run's timings and everyone else's.
        *slot = Some(acquire(sh).expect("the GPU queue stopped answering"));
    }
}

/// Render world, after the frame was submitted: detects ready, and releases the slot at exit.
fn end_frame(
    queue: Res<GpuQueue>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut settle: Local<(u32, Option<usize>)>,
) {
    let sh = &queue.0;
    if !sh.ready.load(Relaxed) {
        let total = cache.pipelines().count();
        let waiting = cache.waiting_pipelines().count();
        settle.0 = if waiting == 0 && settle.1 == Some(total) { settle.0 + 1 } else { 0 };
        settle.1 = Some(total);
        let t = sh.start.elapsed();
        if settle.0 >= SETTLE_FRAMES || t >= WARMUP_TIMEOUT {
            sh.ready.store(true, Relaxed);
            info!("warm-up done after {:.1} s ({waiting} of {total} pipelines waiting)", t.as_secs_f32());
        }
    }
    if sh.exiting.load(Relaxed) {
        release(sh, &device, &mut sh.slot.lock().unwrap());
    }
}

/// Queues until a slot is granted, then takes it. None if the queue stops answering.
fn acquire(sh: &Shared) -> Option<Slot> {
    let addr = sh.addr?;
    let t0 = Instant::now();
    let project = env!("CARGO_MANIFEST_DIR").rsplit('/').next().unwrap_or_default();
    let query = format!(
        "pid={}&label=motion_blur_eval&name={}&project={}&exclusive={}",
        std::process::id(),
        url_encode(&sh.name),
        url_encode(project),
        sh.exclusive as u8
    );
    loop {
        let mut stream = TcpStream::connect(addr).ok()?;
        write!(stream, "POST /request?{query} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n").ok()?;
        let mut reader = BufReader::new(stream.try_clone().ok()?);
        let (mut event, mut line) = (String::new(), String::new());
        loop {
            line.clear();
            if reader.read_line(&mut line).ok()? == 0 {
                return None;
            }
            let line = line.trim_end();
            if let Some(e) = line.strip_prefix("event: ") {
                event = e.into();
                continue;
            }
            let Some(data) = line.strip_prefix("data: ") else { continue };
            match event.as_str() {
                "grant" => {
                    let token = json_str(data, "token")?;
                    if post(addr, &format!("/ack?token={token}")) != Some(200) {
                        break; // too late: request again
                    }
                    info!("GPU queue: slot after waiting {:.2} s", t0.elapsed().as_secs_f32());
                    return Some(Slot { _stream: stream, token, since: Instant::now() });
                }
                "missed" => break,
                "killed" => {
                    warn!("the GPU queue ended the request: {data}");
                    return None;
                }
                _ => {}
            }
        }
    }
}

/// Waits for the GPU to go idle, then ends the slot.
fn release(sh: &Shared, device: &RenderDevice, slot: &mut Option<Slot>) {
    let Some(s) = slot.take() else { return };
    let _ = device.poll(PollType::wait_indefinitely());
    if let Some(addr) = sh.addr {
        post(addr, &format!("/done?token={}", s.token));
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let (Some(addr), Some(s)) = (self.addr, self.slot.get_mut().unwrap().take()) {
            post(addr, &format!("/done?token={}", s.token));
        }
    }
}

/// POSTs to the queue and returns the response's status.
fn post(addr: SocketAddr, path: &str) -> Option<u16> {
    let mut s = TcpStream::connect(addr).ok()?;
    write!(s, "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").ok()?;
    let mut response = String::new();
    s.read_to_string(&mut response).ok()?;
    response.split(' ').nth(1)?.parse().ok()
}

/// The string value of `key` in a flat JSON object.
fn json_str(json: &str, key: &str) -> Option<String> {
    let rest = &json[json.find(&format!("\"{key}\":\""))? + key.len() + 4..];
    Some(rest[..rest.find('"')?].to_string())
}

fn url_encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}
