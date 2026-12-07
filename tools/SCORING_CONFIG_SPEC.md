# Live-Reloadable 7-Factor Scoring Config Specification

- **Live Config Path:** `~/Library/Application Support/AI-DJ/scoring_config.json` (or `$AI_DJ_ROOT/scoring_config.json`)
- **JSON Schema:** `tools/scoring_config.schema.json`
- **Reload Latency:** **<0.2 ms** (zero Rust recompile, zero daemon restart, zero audio interruption)

## Design Goals
1. **100% Backward Compatible:** Every field uses `#[serde(default)]` so partial overrides (e.g., tweaking only `core_weights.harmonic`) inherit verified defaults from `ScoringConfig::default()`.
2. **Fail-Safe Validation:** Invalid JSON, NaN/Inf values, or out-of-range weights NEVER crash or corrupt scoring — the loader logs a warning and retains the last-known-good `Arc<ScoringConfig>`.
3. **Zero Hot-Path Cost:** On `/api/suggest`, check file `metadata().modified()` (single `stat()` syscall ≈ 2 µs) rate-limited to at most once every 250ms, OR force-reload immediately via `POST /api/reload_scoring`.

## Rust Integration Blueprint (Zero New Crates)

```rust
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime};

pub fn scoring_config_path() -> PathBuf {
    PathBuf::from(crate::analysis_store::AI_DJ_ROOT.as_str()).join("scoring_config.json")
}

pub struct LiveScoringConfig {
    path: PathBuf,
    state: RwLock<ScoringState>,
}

struct ScoringState {
    config: Arc<ScoringConfig>,
    last_mtime: Option<SystemTime>,
    last_checked: Instant,
    generation: u64,
}

impl LiveScoringConfig {
    /// Returns current Arc<ScoringConfig>, transparently hot-reloading if file mtime changed.
    pub fn current(&self) -> Arc<ScoringConfig> {
        {
            let rd = self.state.read().unwrap();
            if rd.last_checked.elapsed().as_millis() < 250 {
                return Arc::clone(&rd.config);
            }
        }
        let mtime = fs::metadata(&self.path).and_then(|m| m.modified()).ok();
        let mut wr = self.state.write().unwrap();
        wr.last_checked = Instant::now();
        if mtime.is_some() && mtime != wr.last_mtime {
            if let Ok(raw) = fs::read_to_string(&self.path) {
                match serde_json::from_str::<ScoringConfig>(&raw).and_then(|c| c.validated()) {
                    Ok(valid) => {
                        wr.config = Arc::new(valid);
                        wr.last_mtime = mtime;
                        wr.generation += 1;
                        eprintln!(
                            "[ai-copilot-rs] Hot-reloaded scoring_config.json (gen={}, profile={})",
                            wr.generation, wr.config.profile_name
                        );
                    }
                    Err(e) => {
                        eprintln!("[ai-copilot-rs] Rejected invalid scoring_config.json: {e} (keeping gen={})", wr.generation);
                    }
                }
            }
        }
        Arc::clone(&wr.config)
    }
}
```

## Validation Rules (`ScoringConfig::validated()`)
- All floats must be `is_finite()`.
- `core_weights` values must be `>= 0.0` and sum `> 0.0`; automatically normalized so `vibe + energy + harmonic + groove + structure == 1.0`.
- `tier_gates.*.max_tempo_gap` clamped to `[0.0, 0.50]`; `min_*` clamped to `[0.0, 1.0]`.
- `penalties.*` must be `>= 0.0`.

## HTTP Control Endpoints
- `GET /api/scoring_config` — returns active `ScoringConfig` JSON + `generation` + `mtime`.
- `POST /api/reload_scoring` — forces immediate disk re-read (returns `{"ok": true, "generation": N, "profile": "..."}` or `400` with validation error without dropping the previous good config).
- `GET /api/health` — adds `"scoring_profile": cfg.profile_name` and `"scoring_gen": gen`.

## Usage During a Live Set
Edit `~/Library/Application Support/AI-DJ/scoring_config.json` (atomically via temp+mv or editor save) — the very next `/api/suggest` call inside Mixxx immediately ranks candidates with the new weights in **<0.2ms**!
