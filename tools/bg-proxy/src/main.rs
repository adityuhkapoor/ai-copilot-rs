use std::collections::HashMap;
use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_LISTEN: &str = "127.0.0.1:8790";
const DEFAULT_BACKEND_PORT: u16 = 8791;
const DEFAULT_DRAIN_TIMEOUT_MS: u64 = 15_000;
const HEALTH_TIMEOUT: Duration = Duration::from_secs(3);
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const REQUEST_IO_TIMEOUT: Duration = Duration::from_secs(180);

struct ProxyState {
    listen_addr: String,
    listen_port: u16,
    active_port: AtomicU16,
    inflight: Mutex<HashMap<u16, Arc<AtomicUsize>>>,
    total_requests: AtomicU64,
    switches: AtomicU64,
    started_at: Instant,
}

impl ProxyState {
    fn new(listen_addr: String, listen_port: u16, initial_port: u16) -> Self {
        let mut map = HashMap::new();
        map.insert(initial_port, Arc::new(AtomicUsize::new(0)));
        Self {
            listen_addr,
            listen_port,
            active_port: AtomicU16::new(initial_port),
            inflight: Mutex::new(map),
            total_requests: AtomicU64::new(0),
            switches: AtomicU64::new(0),
            started_at: Instant::now(),
        }
    }

    fn counter_for(&self, port: u16) -> Arc<AtomicUsize> {
        let mut guard = self.inflight.lock().unwrap();
        guard
            .entry(port)
            .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
            .clone()
    }

    fn inflight_snapshot(&self) -> Vec<(u16, usize)> {
        let guard = self.inflight.lock().unwrap();
        let mut out: Vec<(u16, usize)> = guard
            .iter()
            .map(|(&p, c)| (p, c.load(Ordering::Acquire)))
            .collect();
        out.sort_by_key(|&(p, _)| p);
        out
    }
}

struct InflightGuard {
    counter: Arc<AtomicUsize>,
}

impl InflightGuard {
    fn acquire(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self { counter }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn parse_query(target: &str) -> (&str, HashMap<String, String>) {
    let mut params = HashMap::new();
    if let Some((path, qs)) = target.split_once('?') {
        for pair in qs.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                params.insert(k.to_string(), v.to_string());
            } else if !pair.is_empty() {
                params.insert(pair.to_string(), String::new());
            }
        }
        (path, params)
    } else {
        (target, params)
    }
}

fn send_http_json(stream: &mut TcpStream, status_line: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status_line}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn health_check_backend(port: u16) -> Result<(f64, String), String> {
    let t0 = Instant::now();
    let addr = format!("127.0.0.1:{port}");
    let sock_addr: std::net::SocketAddr = addr
        .parse()
        .map_err(|e| format!("invalid address {addr}: {e}"))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, HEALTH_TIMEOUT)
        .map_err(|e| format!("connect 127.0.0.1:{port} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(HEALTH_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HEALTH_TIMEOUT));

    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("health write failed: {e}"))?;
    stream.flush().map_err(|e| format!("health flush failed: {e}"))?;

    let mut raw = Vec::with_capacity(1024);
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("health read failed: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from backend".to_string())?;
    let first_line = head.lines().next().unwrap_or("");
    if !first_line.contains(" 200 ") {
        return Err(format!("non-200 health status: {first_line}"));
    }
    let body_trimmed = body.trim();
    if !body_trimmed.contains("\"ok\":true") && !body_trimmed.contains("\"ok\": true") {
        return Err(format!("health body missing ok:true: {body_trimmed}"));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((elapsed_ms, body_trimmed.to_string()))
}

fn read_http_head(reader: &mut BufReader<TcpStream>) -> io::Result<Vec<String>> {
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if lines.is_empty() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty request"));
            }
            break;
        }
        let trimmed = line.trim_end_matches(|c| c == '\r' || c == '\n');
        if trimmed.is_empty() {
            break;
        }
        lines.push(trimmed.to_string());
        if lines.len() > 256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "too many HTTP headers",
            ));
        }
    }
    Ok(lines)
}

fn handle_control(
    method: &str,
    target: &str,
    client_write: &mut TcpStream,
    state: &Arc<ProxyState>,
) {
    let (path, qs) = parse_query(target);

    if method == "OPTIONS" {
        send_http_json(client_write, "200 OK", "{}");
        return;
    }

    match (method, path) {
        ("GET", "/_bg/status") | ("GET", "/_bg/health") => {
            let active = state.active_port.load(Ordering::Acquire);
            let snap = state.inflight_snapshot();
            let inflight_json: Vec<String> = snap
                .iter()
                .map(|(p, c)| format!("\"{p}\":{c}"))
                .collect();
            let body = format!(
                "{{\"ok\":true,\"listen\":\"{}\",\"active_port\":{},\"inflight\":{{{}}},\"total_requests\":{},\"switches\":{},\"uptime_sec\":{:.2}}}",
                state.listen_addr,
                active,
                inflight_json.join(","),
                state.total_requests.load(Ordering::Relaxed),
                state.switches.load(Ordering::Relaxed),
                state.started_at.elapsed().as_secs_f64()
            );
            send_http_json(client_write, "200 OK", &body);
        }
        ("POST", "/_bg/switch") => {
            let new_port: u16 = match qs.get("port").and_then(|s| s.parse::<u16>().ok()) {
                Some(p) if p > 0 && p != state.listen_port => p,
                _ => {
                    send_http_json(
                        client_write,
                        "400 Bad Request",
                        "{\"ok\":false,\"error\":\"invalid or missing ?port=<port>\"}",
                    );
                    return;
                }
            };
            let drain_timeout_ms: u64 = qs
                .get("drain_timeout_ms")
                .and_then(|s| s.parse().ok())
                .unwrap_or(DEFAULT_DRAIN_TIMEOUT_MS);
            let skip_health = qs.get("skip_health").map(|v| v == "1").unwrap_or(false);

            let health_ms = if skip_health {
                0.0
            } else {
                match health_check_backend(new_port) {
                    Ok((ms, _)) => ms,
                    Err(e) => {
                        let safe_err = e.replace('"', "'");
                        send_http_json(
                            client_write,
                            "503 Service Unavailable",
                            &format!("{{\"ok\":false,\"error\":\"health check failed: {safe_err}\"}}"),
                        );
                        return;
                    }
                }
            };

            // Ensure counter exists for new_port before flipping.
            let _ = state.counter_for(new_port);
            let prev_port = state.active_port.swap(new_port, Ordering::AcqRel);
            state.switches.fetch_add(1, Ordering::Relaxed);

            // Drain in-flight requests on previous backend port.
            let t_drain = Instant::now();
            let mut remaining = 0usize;
            if prev_port != new_port {
                let old_counter = state.counter_for(prev_port);
                let deadline = Instant::now() + Duration::from_millis(drain_timeout_ms);
                loop {
                    remaining = old_counter.load(Ordering::Acquire);
                    if remaining == 0 || Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
            }
            let drain_ms = t_drain.elapsed().as_secs_f64() * 1000.0;
            let drained = remaining == 0;

            eprintln!(
                "[bg-proxy] SWITCH {prev_port} -> {new_port} (health={health_ms:.2}ms, drain={drain_ms:.2}ms, drained={drained}, remaining={remaining})"
            );

            let body = format!(
                "{{\"ok\":true,\"previous_port\":{prev_port},\"active_port\":{new_port},\"drained\":{drained},\"remaining_inflight_old\":{remaining},\"health_ms\":{health_ms:.2},\"drain_ms\":{drain_ms:.2}}}"
            );
            send_http_json(client_write, "200 OK", &body);
        }
        _ => {
            send_http_json(
                client_write,
                "404 Not Found",
                "{\"ok\":false,\"error\":\"unknown _bg control endpoint\"}",
            );
        }
    }
}

fn forward_chunked_body<R: BufRead, W: Write>(reader: &mut R, writer: &mut W) -> io::Result<()> {
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        writer.write_all(size_line.as_bytes())?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        if chunk_size == 0 {
            // Forward trailing headers up to empty line.
            loop {
                let mut trailer = String::new();
                let m = reader.read_line(&mut trailer)?;
                if m == 0 {
                    break;
                }
                writer.write_all(trailer.as_bytes())?;
                if trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            break;
        }
        let mut buf = vec![0u8; chunk_size + 2];
        reader.read_exact(&mut buf)?;
        writer.write_all(&buf)?;
    }
    Ok(())
}

fn handle_client(stream: TcpStream, state: Arc<ProxyState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(REQUEST_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(REQUEST_IO_TIMEOUT));

    let mut client_write = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut client_reader = BufReader::new(stream);

    let head_lines = match read_http_head(&mut client_reader) {
        Ok(lines) if !lines.is_empty() => lines,
        _ => return,
    };

    let req_line = &head_lines[0];
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let version = parts.next().unwrap_or("HTTP/1.1");

    // Control plane endpoints handled directly by proxy (never forwarded to backend).
    if target.starts_with("/_bg/") || target == "/_bg" {
        handle_control(method, target, &mut client_write, &state);
        let _ = client_write.shutdown(Shutdown::Both);
        return;
    }

    state.total_requests.fetch_add(1, Ordering::Relaxed);

    let backend_port = state.active_port.load(Ordering::Acquire);
    let counter = state.counter_for(backend_port);
    let _guard = InflightGuard::acquire(counter);

    let upstream_addr: std::net::SocketAddr = match format!("127.0.0.1:{backend_port}").parse() {
        Ok(a) => a,
        Err(_) => {
            send_http_json(
                &mut client_write,
                "502 Bad Gateway",
                "{\"ok\":false,\"error\":\"invalid backend port\"}",
            );
            return;
        }
    };

    let mut upstream = match TcpStream::connect_timeout(&upstream_addr, UPSTREAM_CONNECT_TIMEOUT) {
        Ok(s) => s,
        Err(e) => {
            let safe_err = e.to_string().replace('"', "'");
            send_http_json(
                &mut client_write,
                "502 Bad Gateway",
                &format!(
                    "{{\"ok\":false,\"error\":\"backend 127.0.0.1:{backend_port} unavailable: {safe_err}\"}}"
                ),
            );
            return;
        }
    };
    let _ = upstream.set_nodelay(true);
    let _ = upstream.set_read_timeout(Some(REQUEST_IO_TIMEOUT));
    let _ = upstream.set_write_timeout(Some(REQUEST_IO_TIMEOUT));

    // Parse request headers, force Connection: close upstream so each request routes cleanly
    // across atomic blue-green switches without pinning stale keep-alive sockets.
    let mut content_length: Option<u64> = None;
    let mut is_chunked = false;
    let mut out_head = format!("{method} {target} {version}\r\n");
    for line in &head_lines[1..] {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "connection" || kl == "proxy-connection" {
                continue;
            }
            if kl == "content-length" {
                content_length = vt.parse::<u64>().ok();
            } else if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            out_head.push_str(line);
            out_head.push_str("\r\n");
        }
    }
    out_head.push_str("Connection: close\r\n\r\n");

    if upstream.write_all(out_head.as_bytes()).is_err() {
        send_http_json(
            &mut client_write,
            "502 Bad Gateway",
            "{\"ok\":false,\"error\":\"failed writing request headers to backend\"}",
        );
        return;
    }

    if is_chunked {
        if forward_chunked_body(&mut client_reader, &mut upstream).is_err() {
            return;
        }
    } else if let Some(len) = content_length {
        if len > 0 {
            let mut limited = (&mut client_reader).take(len);
            if io::copy(&mut limited, &mut upstream).is_err() {
                return;
            }
        }
    }
    let _ = upstream.flush();

    // Read upstream response headers, rewrite Connection: close to client, and stream body.
    let mut upstream_reader = BufReader::new(upstream);
    let resp_head = match read_http_head(&mut upstream_reader) {
        Ok(lines) if !lines.is_empty() => lines,
        _ => {
            send_http_json(
                &mut client_write,
                "502 Bad Gateway",
                "{\"ok\":false,\"error\":\"empty response from backend\"}",
            );
            return;
        }
    };

    let mut resp_buf = format!("{}\r\n", resp_head[0]);
    for line in &resp_head[1..] {
        if let Some((k, _)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            if kl == "connection" || kl == "keep-alive" {
                continue;
            }
        }
        resp_buf.push_str(line);
        resp_buf.push_str("\r\n");
    }
    resp_buf.push_str("Connection: close\r\n\r\n");

    if client_write.write_all(resp_buf.as_bytes()).is_err() {
        return;
    }
    let _ = io::copy(&mut upstream_reader, &mut client_write);
    let _ = client_write.flush();
    let _ = client_write.shutdown(Shutdown::Both);
}

fn main() {
    let mut listen_addr =
        env::var("BG_PROXY_LISTEN").unwrap_or_else(|_| DEFAULT_LISTEN.to_string());
    let mut backend_port: u16 = env::var("BG_PROXY_BACKEND_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_BACKEND_PORT);

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" if i + 1 < args.len() => {
                listen_addr = args[i + 1].clone();
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                if let Ok(p) = args[i + 1].parse::<u16>() {
                    backend_port = p;
                }
                i += 2;
            }
            "-h" | "--help" => {
                eprintln!(
                    "Usage: bg-proxy [--listen 127.0.0.1:8790] [--backend 8791]\n\
                     Control endpoints:\n\
                       GET  /_bg/status\n\
                       POST /_bg/switch?port=<port>[&drain_timeout_ms=15000][&skip_health=0]"
                );
                std::process::exit(0);
            }
            _ => i += 1,
        }
    }

    let listener = TcpListener::bind(&listen_addr)
        .unwrap_or_else(|e| panic!("failed to bind {listen_addr}: {e}"));
    let listen_port = listener.local_addr().map(|a| a.port()).unwrap_or(8790);

    let state = Arc::new(ProxyState::new(listen_addr.clone(), listen_port, backend_port));
    eprintln!(
        "[bg-proxy] Listening on http://{listen_addr} -> active backend 127.0.0.1:{backend_port} (control: GET /_bg/status, POST /_bg/switch?port=XXXX)"
    );

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                thread::spawn(move || handle_client(stream, st));
            }
            Err(e) => {
                eprintln!("[bg-proxy] accept error: {e}");
            }
        }
    }
}
