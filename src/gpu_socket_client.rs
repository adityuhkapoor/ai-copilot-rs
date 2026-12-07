//! Zero-latency Unix-domain-socket client for the persistent `gpu_worker_server.py` daemon.
//!
//! Connects to `/tmp/ai-dj-gpu-worker.sock` (override via `AI_DJ_GPU_SOCK`) in <0.5ms so
//! `ai-copilot-rs` restarts and blue-green rollouts skip the ~15s MPS model cold-load.
//!
//! # Wiring Plan into `src/lib.rs` and `src/gpu_worker.rs`
//!
//! 1. In `src/lib.rs`, add:
//!    ```ignore
//!    pub mod gpu_socket_client;
//!    ```
//!
//! 2. In `src/gpu_worker.rs`, replace `proc: Mutex<Option<WorkerProc>>` with:
//!    ```ignore
//!    use crate::gpu_socket_client::{GpuSocketClient, socket_path};
//!
//!    enum WorkerBackend {
//!        Socket(GpuSocketClient),
//!        Child(WorkerProc),
//!    }
//!    ```
//!
//! 3. In `GpuWorker::ensure_started(&self)`:
//!    - First check if current backend is alive (`Socket`: fast `ping()`, `Child`: `try_wait()`).
//!    - Next try `GpuSocketClient::connect_default()` (takes ~0.2ms if daemon is warm!).
//!      If `Ok(client)`, set `self.ready = true`, store `WorkerBackend::Socket(client)`, return `Ok(())`.
//!    - Otherwise fall back to existing `Command::new(PYTHON_BIN)...` child spawn path.
//!
//! 4. In `GpuWorker::send_cmd(&self, payload: Value)`:
//!    - Match on `WorkerBackend::Socket(c)` -> `c.send_cmd(&payload)` (on IO error, clear backend
//!      and retry once via `ensure_started()` before failing).
//!    - Match on `WorkerBackend::Child(wp)` -> existing stdin/stdout path.

use std::env;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

pub const DEFAULT_GPU_SOCKET_PATH: &str = "/tmp/ai-dj-gpu-worker.sock";
const PING_TIMEOUT: Duration = Duration::from_secs(2);
const CMD_READ_TIMEOUT: Duration = Duration::from_secs(180);
const CMD_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

pub fn socket_path() -> PathBuf {
    env::var("AI_DJ_GPU_SOCK")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_GPU_SOCKET_PATH))
}

/// Persistent JSON-lines client over a Unix domain socket to `gpu_worker_server.py`.
pub struct GpuSocketClient {
    path: PathBuf,
    writer: UnixStream,
    reader: BufReader<UnixStream>,
}

impl GpuSocketClient {
    /// Try connecting to the default GPU worker daemon socket (`AI_DJ_GPU_SOCK` or `/tmp/ai-dj-gpu-worker.sock`)
    /// and verify readiness with an immediate `ping`.
    pub fn connect_default() -> Result<Self, String> {
        Self::connect(&socket_path())
    }

    /// Connect to a specific Unix socket path and verify the daemon responds cleanly to `ping`.
    pub fn connect(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!("gpu worker socket not found: {}", path.display()));
        }
        let stream = UnixStream::connect(path)
            .map_err(|e| format!("failed to connect to {}: {e}", path.display()))?;
        let reader_stream = stream
            .try_clone()
            .map_err(|e| format!("failed to clone unix stream: {e}"))?;

        let mut client = Self {
            path: path.to_path_buf(),
            writer: stream,
            reader: BufReader::new(reader_stream),
        };

        // Fast handshake ping with tight timeout so fallback to child spawn is instantaneous.
        client.set_timeouts(PING_TIMEOUT, PING_TIMEOUT)?;
        let resp = client.send_cmd_raw(&json!({"cmd": "ping"}))?;
        if !resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(format!("gpu worker socket ping not ok: {resp}"));
        }
        // Switch to full inference read timeout for analyze / sep_vocals / sep_b_stems.
        client.set_timeouts(CMD_WRITE_TIMEOUT, CMD_READ_TIMEOUT)?;
        Ok(client)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Quick non-blocking health check (bypasses server GPU lock).
    pub fn ping(&mut self) -> Result<Value, String> {
        self.set_timeouts(PING_TIMEOUT, PING_TIMEOUT)?;
        let res = self.send_cmd_raw(&json!({"cmd": "ping"}));
        let _ = self.set_timeouts(CMD_WRITE_TIMEOUT, CMD_READ_TIMEOUT);
        res
    }

    /// Send a JSON-lines command (`analyze`, `sep_vocals`, `sep_b_stems`, `status`, `ping`).
    pub fn send_cmd(&mut self, payload: &Value) -> Result<Value, String> {
        self.send_cmd_raw(payload)
    }

    fn set_timeouts(&self, write_t: Duration, read_t: Duration) -> Result<(), String> {
        self.writer
            .set_write_timeout(Some(write_t))
            .map_err(|e| format!("set_write_timeout failed: {e}"))?;
        self.reader
            .get_ref()
            .set_read_timeout(Some(read_t))
            .map_err(|e| format!("set_read_timeout failed: {e}"))?;
        Ok(())
    }

    fn send_cmd_raw(&mut self, payload: &Value) -> Result<Value, String> {
        let mut msg = serde_json::to_string(payload)
            .map_err(|e| format!("failed to serialize gpu command: {e}"))?;
        msg.push('\n');

        self.writer
            .write_all(msg.as_bytes())
            .and_then(|_| self.writer.flush())
            .map_err(|e| format!("gpu socket write failed: {e}"))?;

        let mut resp_line = String::new();
        let n = self
            .reader
            .read_line(&mut resp_line)
            .map_err(|e| format!("gpu socket read failed: {e}"))?;
        if n == 0 {
            return Err("gpu socket EOF".to_string());
        }
        serde_json::from_str::<Value>(resp_line.trim())
            .map_err(|e| format!("gpu socket bad json: {e} ({})", resp_line.trim()))
    }
}
