use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::analysis_store::{SectionBoundary, TrackAnalysis, TrackFeatures, STEM_DIR};
use crate::gpu_socket_client::{socket_path, GpuSocketClient};

pub fn worker_script_path() -> PathBuf {
    if let Ok(v) = std::env::var("AI_DJ_WORKER_SCRIPT") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let cand = ancestor.join("gpu_stem_worker.py");
            if cand.exists() {
                return cand;
            }
        }
    }
    PathBuf::from("gpu_stem_worker.py")
}

pub fn python_bin() -> String {
    std::env::var("AI_DJ_PYTHON_BIN")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "/tmp/dj-ml-venv/bin/python".to_string())
}

struct WorkerProc {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

enum WorkerBackend {
    Socket(GpuSocketClient),
    Child(WorkerProc),
}

pub struct GpuWorker {
    backend: Mutex<Option<WorkerBackend>>,
    /// Dedicated high-priority socket client for live user requests so they never block
    /// behind a background prewarm socket call in Rust before reaching the GPU priority queue!
    live_socket: Mutex<Option<GpuSocketClient>>,
    ready: AtomicBool,
    gen_file: PathBuf,
}

impl GpuWorker {
    pub fn new(gen_file: PathBuf) -> Self {
        let _ = fs::create_dir_all(STEM_DIR.as_str());
        Self {
            backend: Mutex::new(None),
            live_socket: Mutex::new(None),
            ready: AtomicBool::new(false),
            gen_file,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    pub fn write_gen_token(&self, gen: u64) {
        if let Some(p) = self.gen_file.parent() {
            let _ = fs::create_dir_all(p);
        }
        let tmp = self.gen_file.with_extension("gen.tmp");
        if fs::write(&tmp, gen.to_string()).is_ok() {
            let _ = fs::rename(&tmp, &self.gen_file);
        }
    }

    /// Connect to persistent warm Unix-socket GPU daemon (<0.5ms!) if running,
    /// otherwise spawn & warm up child MPS GPU worker (Beat This! + BS-RoFormer BF16 + htdemucs_ft FP16).
    pub fn ensure_started(&self) -> Result<(), String> {
        let mut guard = self.backend.lock().map_err(|e| e.to_string())?;
        if let Some(ref mut bk) = *guard {
            match bk {
                WorkerBackend::Socket(client) => {
                    if client.ping().is_ok() {
                        self.ready.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                    self.ready.store(false, Ordering::Relaxed);
                    *guard = None;
                }
                WorkerBackend::Child(wp) => {
                    if wp.child.try_wait().ok().flatten().is_none() {
                        return Ok(());
                    }
                    self.ready.store(false, Ordering::Relaxed);
                    *guard = None;
                }
            }
        }

        // Fast path: attach to already-warm persistent GPU daemon socket (~0.1ms!)
        if let Ok(client) = GpuSocketClient::connect_default() {
            eprintln!(
                "[ai-copilot-rs] Connected to persistent warm MPS GPU daemon at {}",
                socket_path().display()
            );
            self.ready.store(true, Ordering::Relaxed);
            *guard = Some(WorkerBackend::Socket(client));
            return Ok(());
        }

        eprintln!("[ai-copilot-rs] Spawning resident MPS GPU worker (Beat This! + BS-RoFormer + htdemucs_ft)...");
        let mut child = Command::new(python_bin())
            .arg("-u")
            .arg(worker_script_path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to spawn gpu_stem_worker.py: {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "missing worker stdin".to_string())?;
        let stdout_raw = child
            .stdout
            .take()
            .ok_or_else(|| "missing worker stdout".to_string())?;
        let mut stdout = BufReader::new(stdout_raw);

        let mut line = String::new();
        loop {
            line.clear();
            let n = stdout
                .read_line(&mut line)
                .map_err(|e| format!("worker handshake read failed: {e}"))?;
            if n == 0 {
                return Err("gpu_stem_worker exited before ready".to_string());
            }
            if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                if v.get("event").and_then(|e| e.as_str()) == Some("ready") {
                    eprintln!(
                        "[ai-copilot-rs] Resident MPS GPU worker READY ({})",
                        line.trim()
                    );
                    self.ready.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }

        *guard = Some(WorkerBackend::Child(WorkerProc {
            child,
            stdin,
            stdout,
        }));
        Ok(())
    }

    fn send_cmd(&self, payload: Value) -> Result<Value, String> {
        let is_high_prio = payload.get("priority").and_then(|v| v.as_i64()).unwrap_or(0) == 0;

        // Fast path for live high-priority requests: use dedicated persistent Unix socket client
        // so live clicks never block behind a background prewarm mutex or pay a ping() round-trip!
        if is_high_prio {
            if let Ok(mut live_guard) = self.live_socket.lock() {
                for attempt in 0..2 {
                    if live_guard.is_none() {
                        if let Ok(client) = GpuSocketClient::connect_default() {
                            self.ready.store(true, Ordering::Relaxed);
                            *live_guard = Some(client);
                        } else {
                            break; // Socket daemon not running -> fall through to backend
                        }
                    }
                    if let Some(ref mut client) = *live_guard {
                        match client.send_cmd(&payload) {
                            Ok(v) => return Ok(v),
                            Err(_) => {
                                *live_guard = None;
                                if attempt == 1 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        for attempt in 0..2 {
            // Fast path: skip ensure_started() ping round-trip when backend is already connected!
            let need_start = {
                let guard = self.backend.lock().map_err(|e| e.to_string())?;
                guard.is_none()
            };
            if need_start {
                self.ensure_started()?;
            }
            let mut guard = self.backend.lock().map_err(|e| e.to_string())?;
            let res = match guard.as_mut() {
                Some(WorkerBackend::Socket(client)) => client.send_cmd(&payload),
                Some(WorkerBackend::Child(wp)) => {
                    let msg = format!("{}\n", payload);
                    if let Err(e) = wp
                        .stdin
                        .write_all(msg.as_bytes())
                        .and_then(|_| wp.stdin.flush())
                    {
                        Err(format!("gpu worker write failed: {e}"))
                    } else {
                        let mut resp_line = String::new();
                        match wp.stdout.read_line(&mut resp_line) {
                            Ok(0) => Err("gpu worker EOF".to_string()),
                            Ok(_) => serde_json::from_str::<Value>(resp_line.trim())
                                .map_err(|e| format!("gpu worker bad json: {e} ({})", resp_line.trim())),
                            Err(e) => Err(format!("gpu worker read failed: {e}")),
                        }
                    }
                }
                None => Err("gpu worker unavailable".to_string()),
            };
            match res {
                Ok(v) => return Ok(v),
                Err(e) => {
                    self.ready.store(false, Ordering::Relaxed);
                    *guard = None;
                    drop(guard);
                    if attempt == 1 {
                        return Err(e);
                    }
                }
            }
        }
        Err("gpu worker send_cmd exhausted retries".to_string())
    }

    /// Full Beat This! + tempo validation + Camelot key + 8-bar section analysis (~0.6-1.2s on MPS).
    pub fn analyze_track(&self, path: &Path) -> Result<TrackAnalysis, String> {
        let resp = self.send_cmd(json!({
            "cmd": "analyze",
            "path": path.to_string_lossy(),
        }))?;
        if !resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(resp
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("analyze failed")
                .to_string());
        }

        let content_hash = resp
            .get("content_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing content_hash".to_string())?
            .to_string();
        let canonical_path = resp
            .get("canonical_path")
            .and_then(|v| v.as_str())
            .unwrap_or(&path.to_string_lossy())
            .to_string();
        let duration = resp.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bpm = resp.get("bpm").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let bpm_confidence = resp
            .get("bpm_confidence")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let key_name = resp
            .get("key_name")
            .and_then(|v| v.as_str())
            .unwrap_or("Unknown")
            .to_string();
        let camelot = resp
            .get("camelot")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let beats: Vec<f64> = serde_json::from_value(
            resp.get("beats").cloned().unwrap_or_else(|| json!([])),
        )
        .unwrap_or_default();
        let downbeats: Vec<f64> = serde_json::from_value(
            resp.get("downbeats").cloned().unwrap_or_else(|| json!([])),
        )
        .unwrap_or_default();
        let sections: Vec<SectionBoundary> = serde_json::from_value(
            resp.get("sections").cloned().unwrap_or_else(|| json!([])),
        )
        .unwrap_or_default();
        let features: Option<TrackFeatures> = resp
            .get("features")
            .and_then(|v| serde_json::from_value::<TrackFeatures>(v.clone()).ok());
        let updated_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;

        Ok(TrackAnalysis {
            content_hash,
            canonical_path,
            duration,
            bpm,
            bpm_confidence,
            key_name,
            camelot,
            beats,
            downbeats,
            sections,
            features,
            updated_at,
        })
    }

    /// Track A: VOCALS ONLY via BS-RoFormer-1296 BF16 (NEVER runs htdemucs_ft on Track A!).
    pub fn separate_vocals_only(
        &self,
        in_f32: &Path,
        out_voc_f32: &Path,
        n_frames: usize,
        gen: u64,
    ) -> Result<bool, String> {
        self.separate_vocals_only_prio(in_f32, out_voc_f32, n_frames, gen, 0)
    }

    pub fn separate_vocals_only_prio(
        &self,
        in_f32: &Path,
        out_voc_f32: &Path,
        n_frames: usize,
        gen: u64,
        priority: i32,
    ) -> Result<bool, String> {
        let resp = self.send_cmd(json!({
            "cmd": "sep_vocals",
            "in_f32": in_f32.to_string_lossy(),
            "out_voc_f32": out_voc_f32.to_string_lossy(),
            "n_frames": n_frames,
            "gen": gen,
            "gen_file": self.gen_file.to_string_lossy(),
            "priority": priority,
        }))?;
        if resp
            .get("cancelled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Ok(false);
        }
        if resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(true)
        } else {
            Err(resp
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("sep_vocals failed")
                .to_string())
        }
    }

    /// Track B: BS-RoFormer-1296 BF16 (vocals + clean inst) -> htdemucs_ft FP16 on clean inst ONLY!
    pub fn separate_track_b_stems(
        &self,
        in_f32: &Path,
        out_dir: &Path,
        n_frames: usize,
        gen: u64,
    ) -> Result<bool, String> {
        self.separate_track_b_stems_prio(in_f32, out_dir, n_frames, gen, 0)
    }

    pub fn separate_track_b_stems_prio(
        &self,
        in_f32: &Path,
        out_dir: &Path,
        n_frames: usize,
        gen: u64,
        priority: i32,
    ) -> Result<bool, String> {
        let resp = self.send_cmd(json!({
            "cmd": "sep_b_stems",
            "in_f32": in_f32.to_string_lossy(),
            "out_dir": out_dir.to_string_lossy(),
            "n_frames": n_frames,
            "gen": gen,
            "gen_file": self.gen_file.to_string_lossy(),
            "priority": priority,
        }))?;
        if resp
            .get("cancelled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Ok(false);
        }
        if resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(true)
        } else {
            Err(resp
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("sep_b_stems failed")
                .to_string())
        }
    }
}
