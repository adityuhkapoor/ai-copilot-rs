use std::collections::HashMap;
use std::env;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use serde::Deserialize;
use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use url::Url;

use ai_copilot_rs::engine::{CopilotEngine, PrepareRequest};
use ai_copilot_rs::{planner, ratings};

static RATINGS: OnceLock<Result<ratings::RatingStore, String>> = OnceLock::new();
fn ratings_store() -> Result<&'static ratings::RatingStore, String> {
    RATINGS
        .get_or_init(ratings::RatingStore::open)
        .as_ref()
        .map_err(|e| e.clone())
}

#[derive(Deserialize)]
struct AnalyzeRequest {
    path: String,
}

fn send_json(req: Request, status: u16, body: String) {
    let mut resp = Response::from_string(body).with_status_code(StatusCode(status));
    if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]) {
        resp.add_header(h);
    }
    if let Ok(h) = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]) {
        resp.add_header(h);
    }
    if let Ok(h) = Header::from_bytes(
        &b"Access-Control-Allow-Methods"[..],
        &b"GET, POST, OPTIONS"[..],
    ) {
        resp.add_header(h);
    }
    if let Ok(h) = Header::from_bytes(
        &b"Access-Control-Allow-Headers"[..],
        &b"Content-Type"[..],
    ) {
        resp.add_header(h);
    }
    let _ = req.respond(resp);
}

fn parse_query(url_str: &str) -> (String, HashMap<String, String>) {
    let full = format!("http://127.0.0.1{}", url_str);
    match Url::parse(&full) {
        Ok(u) => {
            let path = u.path().to_string();
            let mut map = HashMap::new();
            for (k, v) in u.query_pairs() {
                map.insert(k.into_owned(), v.into_owned());
            }
            (path, map)
        }
        Err(_) => (url_str.to_string(), HashMap::new()),
    }
}

fn handle_request(mut req: Request, engine: &Arc<CopilotEngine>) {
    let method = req.method().clone();
    let raw_url = req.url().to_string();
    let (path, qs) = parse_query(&raw_url);

    if method == Method::Options {
        send_json(req, 200, "{}".to_string());
        return;
    }

    match (method, path.as_str()) {
        (Method::Get, "/api/health") => {
            let (has_hp, prewarm_len) = engine.queue_depth();
            let body = json!({
                "ok": true,
                "engine": "ai-copilot-rs",
                "version": "2.1-7factor",
                "analyzed_tracks": engine.store.count(),
                "features_indexed": engine.store.features_count(),
                "profiled": engine.index.profiles_by_path.len(),
                "sources": engine.index.edges_by_a_path.len(),
                "gpu_worker_ready": engine.gpu.is_ready(),
                "generation": engine.current_generation(),
                "stage2_active": has_hp,
                "prewarm_queued": prewarm_len,
            })
            .to_string();
            send_json(req, 200, body);
        }
        (Method::Post, "/api/analyze") => {
            let mut body_str = String::new();
            if let Err(e) = req.as_reader().read_to_string(&mut body_str) {
                send_json(req, 400, json!({"ok": false, "error": format!("read failed: {e}")}).to_string());
                return;
            }
            let areq: AnalyzeRequest = match serde_json::from_str(&body_str) {
                Ok(r) => r,
                Err(e) => {
                    send_json(req, 400, json!({"ok": false, "error": format!("invalid json: {e}")}).to_string());
                    return;
                }
            };
            match engine.ensure_analyzed(&areq.path) {
                Ok(a) => {
                    let body = json!({
                        "ok": true,
                        "content_hash": a.content_hash,
                        "canonical_path": a.canonical_path,
                        "duration": a.duration,
                        "bpm": a.bpm,
                        "bpm_confidence": a.bpm_confidence,
                        "key_name": a.key_name,
                        "camelot": a.camelot,
                        "beats_count": a.beats.len(),
                        "downbeats_count": a.downbeats.len(),
                        "sections_count": a.sections.len(),
                    })
                    .to_string();
                    send_json(req, 200, body);
                }
                Err(e) => {
                    send_json(req, 400, json!({"ok": false, "error": e}).to_string());
                }
            }
        }
        (Method::Post, "/api/reload_store") => {
            let cnt = engine.store.refresh_from_disk();
            send_json(req, 200, json!({"ok": true, "analyzed_tracks": cnt}).to_string());
        }
        (Method::Get, "/api/suggest") => {
            let a_path = qs.get("path").cloned().unwrap_or_default();
            let artist = qs.get("artist").cloned().unwrap_or_default();
            let no_prewarm = qs.get("no_prewarm").map(|v| v == "1").unwrap_or(false);
            let min_rating = qs
                .get("min_rating")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(8.2);
            if a_path.is_empty() {
                send_json(req, 200, json!({"suggestions": []}).to_string());
                return;
            }
            match engine.suggest_for_track(&a_path, &artist, no_prewarm, min_rating) {
                Ok((a, sugs)) => {
                    let body = json!({
                        "analyzing": false,
                        "a_true_bpm": a.bpm,
                        "a_bpm_confidence": a.bpm_confidence,
                        "a_camelot": a.camelot,
                        "a_key": a.key_name,
                        "suggestions": sugs,
                    })
                    .to_string();
                    send_json(req, 200, body);
                }
                Err(e) => {
                    send_json(req, 200, json!({"analyzing": false, "error": e, "suggestions": []}).to_string());
                }
            }
        }
        (Method::Get, "/api/bridge_status") => {
            let key = qs.get("key").cloned().unwrap_or_default();
            if key.is_empty() {
                send_json(req, 400, json!({"error": "missing key"}).to_string());
                return;
            }
            match engine.get_bridge_status(&key) {
                Some(meta) => {
                    let body = serde_json::to_string(&meta).unwrap_or_else(|_| "{}".to_string());
                    send_json(req, 200, body);
                }
                None => {
                    send_json(
                        req,
                        404,
                        json!({"ready": false, "error": "unknown bridge key", "key": key}).to_string(),
                    );
                }
            }
        }
        (Method::Post, "/api/cancel") => {
            let new_gen = engine.cancel_inflight();
            send_json(req, 200, json!({"ok": true, "generation": new_gen}).to_string());
        }
        (Method::Post, "/api/prepare") => {
            let mut body_str = String::new();
            if let Err(e) = req.as_reader().read_to_string(&mut body_str) {
                send_json(
                    req,
                    400,
                    json!({"ready": false, "gate_passed": false, "error": format!("read body failed: {e}")}).to_string(),
                );
                return;
            }
            let prep_req: PrepareRequest = match serde_json::from_str(&body_str) {
                Ok(r) => r,
                Err(e) => {
                    send_json(
                        req,
                        400,
                        json!({"ready": false, "gate_passed": false, "error": format!("invalid json: {e}")}).to_string(),
                    );
                    return;
                }
            };
            match engine.prepare_bridge(&prep_req, prep_req.background) {
                Ok(meta) => {
                    let body = serde_json::to_string(&meta).unwrap_or_else(|_| "{}".to_string());
                    send_json(req, 200, body);
                }
                Err(e) => {
                    eprintln!("[ai-copilot-rs] /api/prepare error: {e}");
                    let status = if e.contains("cancelled") { 200 } else { 500 };
                    send_json(
                        req,
                        status,
                        json!({"ready": false, "gate_passed": false, "cancelled": e.contains("cancelled"), "error": e}).to_string(),
                    );
                }
            }
        }
        (Method::Post, "/api/plan") => {
            let mut body = String::new();
            let _ = req.as_reader().read_to_string(&mut body);
            let res = serde_json::from_str::<planner::PlanRequest>(&body)
                .map_err(|e| format!("invalid json: {e}"))
                .and_then(|p| planner::plan_from_store(&engine.store, &p.a_path, &p.b_path, &p.options));
            match res {
                Ok(r) => send_json(
                    req,
                    200,
                    json!({"ok": true, "plan": r.plan, "features": r.features, "debug": r.debug}).to_string(),
                ),
                Err(e) => send_json(req, 422, json!({"ok": false, "error": e}).to_string()),
            }
        }
        (Method::Post, "/api/rate") => {
            let mut body = String::new();
            let _ = req.as_reader().read_to_string(&mut body);
            let res = serde_json::from_str::<ratings::NewRating>(&body)
                .map_err(|e| format!("invalid json: {e}"))
                .and_then(|mut r| {
                    if r.a_hash.is_empty() {
                        r.a_hash = engine
                            .store
                            .get_by_path_or_hash(&r.a_path)
                            .map(|t| t.content_hash)
                            .unwrap_or_default();
                    }
                    if r.b_hash.is_empty() {
                        r.b_hash = engine
                            .store
                            .get_by_path_or_hash(&r.b_path)
                            .map(|t| t.content_hash)
                            .unwrap_or_default();
                    }
                    ratings_store()?.log_rating(&r)
                });
            match res {
                Ok(id) => send_json(req, 200, json!({"ok": true, "id": id}).to_string()),
                Err(e) => send_json(req, 400, json!({"ok": false, "error": e}).to_string()),
            }
        }
        (Method::Get, "/api/ratings/stats") => {
            let res = ratings_store().and_then(|s| Ok((s.summary_stats()?, s.fit_linear_weights()?)));
            match res {
                Ok((summary, weights)) => send_json(
                    req,
                    200,
                    json!({"ok": true, "summary": summary, "weights": weights}).to_string(),
                ),
                Err(e) => send_json(req, 500, json!({"ok": false, "error": e}).to_string()),
            }
        }
        _ => {
            send_json(req, 404, json!({"error": "not found"}).to_string());
        }
    }
}

fn main() {
    let t_boot = Instant::now();
    let mut port: u16 = env::var("AI_COPILOT_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8790);

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--port" && i + 1 < args.len() {
            if let Ok(p) = args[i + 1].parse::<u16>() {
                port = p;
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    let engine = CopilotEngine::new(port);
    let addr = format!("127.0.0.1:{port}");
    let server = Arc::new(Server::http(&addr).expect("failed to bind HTTP server"));

    eprintln!(
        "[ai-copilot-rs] Booted v2.0-gated in {:.1}ms: {} verified tracks in analysis.sqlite, {} profiles",
        t_boot.elapsed().as_secs_f64() * 1000.0,
        engine.store.count(),
        engine.index.profiles_by_path.len(),
    );
    eprintln!("[ai-copilot-rs] Listening on http://{addr}");

    let mut handles = Vec::new();
    for wid in 0..8 {
        let srv = Arc::clone(&server);
        let eng = Arc::clone(&engine);
        let h = std::thread::Builder::new()
            .name(format!("http-worker-{wid}"))
            .spawn(move || {
                for req in srv.incoming_requests() {
                    handle_request(req, &eng);
                }
            })
            .expect("spawn http worker");
        handles.push(h);
    }
    for h in handles {
        let _ = h.join();
    }
}
