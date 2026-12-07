use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{LazyLock, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

fn default_ai_dj_root() -> String {
    if let Ok(v) = std::env::var("AI_DJ_ROOT") {
        if !v.trim().is_empty() {
            return v;
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    if cfg!(target_os = "macos") {
        format!("{home}/Library/Application Support/AI-DJ")
    } else {
        format!("{home}/.local/share/ai-dj")
    }
}

pub static AI_DJ_ROOT: LazyLock<String> = LazyLock::new(default_ai_dj_root);
pub static ANALYSIS_DB_PATH: LazyLock<String> =
    LazyLock::new(|| format!("{}/analysis.sqlite", *AI_DJ_ROOT));
pub static BRIDGE_DIR: LazyLock<String> =
    LazyLock::new(|| format!("{}/bridges", *AI_DJ_ROOT));
pub static STEM_DIR: LazyLock<String> =
    LazyLock::new(|| format!("{}/stems", *AI_DJ_ROOT));
pub static STEM_CACHE_DIR: LazyLock<String> =
    LazyLock::new(|| format!("{}/stems_cache", *AI_DJ_ROOT));
pub static PROFILES_INDEX_PATH: LazyLock<String> =
    LazyLock::new(|| format!("{}/profiles_index.json", *AI_DJ_ROOT));

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionBoundary {
    pub t: f64,
    pub bar_idx: usize,
    pub lufs: f64,
    pub sub150_db: f64,
    pub vocal_ratio: f64,
    pub energy_jump: f64,
    pub is_drop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionFeature {
    pub t: f64,
    #[serde(default)]
    pub chroma: Vec<f64>,
    #[serde(default)]
    pub local_camelot: String,
    #[serde(default)]
    pub key_strength: f64,
    #[serde(default)]
    pub perc_ratio: f64,
    #[serde(default)]
    pub onset_density: f64,
    #[serde(default)]
    pub centroid_hz: f64,
    #[serde(default)]
    pub breath_dip_db: f64,
    #[serde(default)]
    pub pre_chroma: Vec<f64>,
    #[serde(default)]
    pub pre_camelot: String,
    #[serde(default)]
    pub pre_vocal_ratio: f64,
    #[serde(default)]
    pub pre_perc_ratio: f64,
    #[serde(default)]
    pub pre_lufs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackFeatures {
    #[serde(default)]
    pub energy_lufs: f64,
    #[serde(default)]
    pub sub_ratio: f64,
    #[serde(default)]
    pub brightness_hz: f64,
    #[serde(default)]
    pub rolloff_hz: f64,
    #[serde(default)]
    pub flatness: f64,
    #[serde(default)]
    pub perc_ratio: f64,
    #[serde(default)]
    pub dynamic_range_db: f64,
    #[serde(default)]
    pub onset_density: f64,
    #[serde(default)]
    pub half_time_score: f64,
    #[serde(default)]
    pub groove_hist: Vec<f64>,
    #[serde(default)]
    pub vibe_vec: Vec<f64>,
    #[serde(default)]
    pub section_features: Vec<SectionFeature>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackAnalysis {
    pub content_hash: String,
    pub canonical_path: String,
    pub duration: f64,
    pub bpm: f64,
    pub bpm_confidence: f64,
    pub key_name: String,
    pub camelot: String,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub sections: Vec<SectionBoundary>,
    #[serde(default)]
    pub features: Option<TrackFeatures>,
    pub updated_at: i64,
}

impl TrackAnalysis {
    /// Nearest local section feature to timestamp `t` (within 6.0s).
    pub fn section_feature_near(&self, t: f64) -> Option<&SectionFeature> {
        let f = self.features.as_ref()?;
        f.section_features
            .iter()
            .min_by(|x, y| {
                (x.t - t)
                    .abs()
                    .partial_cmp(&(y.t - t).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .filter(|sf| (sf.t - t).abs() <= 8.0)
    }

    /// Nearest section boundary to timestamp `t`.
    pub fn section_near(&self, t: f64) -> Option<&SectionBoundary> {
        self.sections.iter().min_by(|x, y| {
            (x.t - t)
                .abs()
                .partial_cmp(&(y.t - t).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }
}

/// Cosine similarity between two equal-length vectors (returns 0.5 neutral if empty/zero).
pub fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.5;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-9 || !denom.is_finite() {
        return 0.5;
    }
    (dot / denom).clamp(-1.0, 1.0)
}

/// Mean-centered Pearson correlation between 12-dim chroma profiles (returned in `-1.0..=1.0`),
/// optionally shifting Track B's chroma by `shift_st` semitones (positive shifts B up, matching `b_harmonic_shift_st`).
/// Using Pearson correlation avoids the non-negative cosine trap where flat broadband spectra
/// falsely score 0.85+ even across clashing keys!
pub fn chroma_cosine_shifted(ca: &[f64], cb: &[f64], shift_st: i32) -> f64 {
    if ca.len() != 12 || cb.len() != 12 {
        return 0.0;
    }
    let ma = ca.iter().sum::<f64>() / 12.0;
    let mb = cb.iter().sum::<f64>() / 12.0;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for pc in 0..12 {
        let src_b = ((pc as i32 - shift_st).rem_euclid(12)) as usize;
        let da = ca[pc] - ma;
        let db = cb[src_b] - mb;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-9 || !denom.is_finite() {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0)
}

/// Fast (<1ms) content hash immune to duplicate file paths:
/// sha256(file_size_u64_le || first_1MB || last_256KB)
pub fn audio_content_hash(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open for hash failed: {e}"))?;
    let meta = f.metadata().map_err(|e| format!("stat failed: {e}"))?;
    let file_size = meta.len();

    let mut hasher = Sha256::new();
    hasher.update(file_size.to_le_bytes());

    let head_len = (file_size as usize).min(1024 * 1024);
    let mut head = vec![0u8; head_len];
    f.read_exact(&mut head)
        .map_err(|e| format!("read head failed: {e}"))?;
    hasher.update(&head);

    let tail_len = (file_size as usize).min(256 * 1024);
    if file_size > 0 && tail_len > 0 {
        let tail_start = file_size.saturating_sub(tail_len as u64);
        f.seek(SeekFrom::Start(tail_start))
            .map_err(|e| format!("seek tail failed: {e}"))?;
        let mut tail = vec![0u8; tail_len];
        f.read_exact(&mut tail)
            .map_err(|e| format!("read tail failed: {e}"))?;
        hasher.update(&tail);
    }

    let d = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in d {
        hex.push_str(&format!("{:02x}", b));
    }
    Ok(hex)
}

/// Parse Camelot string (e.g. "8A", "11B") -> (wheel_num 1..=12, is_major).
pub fn parse_camelot(cam: &str) -> Option<(i32, bool)> {
    let s = cam.trim().to_ascii_uppercase();
    if s.len() < 2 {
        return None;
    }
    let last = s.chars().last()?;
    let is_major = match last {
        'B' => true,
        'A' => false,
        _ => return None,
    };
    let num: i32 = s[..s.len() - 1].parse().ok()?;
    if (1..=12).contains(&num) {
        Some((num, is_major))
    } else {
        None
    }
}

/// Convert Camelot (num, is_major) to relative major pitch class (0..11, C=0).
fn camelot_major_pc(num: i32) -> i32 {
    ((num - 8).rem_euclid(12) * 7).rem_euclid(12)
}

/// Compute harmonic compatibility between Track A and Track B Camelot keys.
/// Returns `(compat_score 0.0..=1.0, recommended_b_shift_st -2..=+2, clash_semitones)`.
/// Note: `recommended_b_shift_st` is the semitone shift applied to **Track B's harmonic stems**
/// (NEVER Track A's vocal!).
pub fn camelot_compatibility(cam_a: &str, cam_b: &str) -> (f64, i32, i32) {
    let (Some((na, ma)), Some((nb, mb))) = (parse_camelot(cam_a), parse_camelot(cam_b)) else {
        return (0.60, 0, 0);
    };

    // Wheel circular distance (0..=6)
    let raw_diff = (nb - na).rem_euclid(12);
    let wheel_dist = raw_diff.min(12 - raw_diff);

    // Exact native harmonic match (same key, relative maj/min, or ±1 circle of fifths same mode)
    if wheel_dist == 0 {
        return (if ma == mb { 1.0 } else { 0.95 }, 0, 0);
    }
    if wheel_dist == 1 && ma == mb {
        return (0.90, 0, 0);
    }
    if wheel_dist == 1 && ma != mb {
        return (0.80, 0, 1);
    }

    // Check semitone shift needed on Track B to reach exact same relative key center (na)
    let pc_a = camelot_major_pc(na);
    let pc_b = camelot_major_pc(nb);
    let mut delta_st = (pc_a - pc_b).rem_euclid(12);
    if delta_st > 6 {
        delta_st -= 12;
    }

    // Also check shifting B to reach na ± 1 (fifth away) with smallest |shift|
    let mut best_shift = delta_st;
    for target_num in [
        ((na - 2).rem_euclid(12)) + 1,
        ((na).rem_euclid(12)) + 1,
    ] {
        let t_pc = camelot_major_pc(target_num);
        let mut d = (t_pc - pc_b).rem_euclid(12);
        if d > 6 {
            d -= 12;
        }
        if d.abs() < best_shift.abs() {
            best_shift = d;
        }
    }

    let abs_st = best_shift.abs();
    if abs_st <= 1 {
        (0.78, best_shift, abs_st)
    } else if abs_st == 2 {
        (0.65, best_shift, abs_st)
    } else {
        (0.35, 0, abs_st)
    }
}

/// Subtract the library-wide mean vector across all tracks so vibe cosine similarity is
/// truly zero-centered with wide dynamic range (fixes shared-offset compression where mean norm was 0.71!).
fn center_vibe_vectors(feats: &mut HashMap<String, TrackFeatures>) {
    let mut sum = [0.0f64; 24];
    let mut cnt = 0usize;
    for tf in feats.values() {
        if tf.vibe_vec.len() == 24 {
            for i in 0..24 {
                sum[i] += tf.vibe_vec[i];
            }
            cnt += 1;
        }
    }
    if cnt < 10 {
        return;
    }
    let mut mean = [0.0f64; 24];
    for i in 0..24 {
        mean[i] = sum[i] / (cnt as f64);
    }
    for tf in feats.values_mut() {
        if tf.vibe_vec.len() == 24 {
            let mut norm2 = 0.0f64;
            for i in 0..24 {
                tf.vibe_vec[i] -= mean[i];
                norm2 += tf.vibe_vec[i] * tf.vibe_vec[i];
            }
            let norm = norm2.sqrt();
            if norm > 1e-9 && norm.is_finite() {
                for i in 0..24 {
                    tf.vibe_vec[i] /= norm;
                }
            }
        }
    }
}

pub struct AnalysisStore {
    conn: Mutex<Connection>,
    by_hash: RwLock<HashMap<String, TrackAnalysis>>,
    by_path: RwLock<HashMap<String, TrackAnalysis>>,
}

impl AnalysisStore {
    pub fn open() -> Result<Self, String> {
        fs::create_dir_all(AI_DJ_ROOT.as_str()).map_err(|e| format!("mkdir AI-DJ failed: {e}"))?;
        let conn = Connection::open(ANALYSIS_DB_PATH.as_str())
            .map_err(|e| format!("open analysis.sqlite failed: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS track_analysis (
                 content_hash TEXT PRIMARY KEY,
                 canonical_path TEXT NOT NULL,
                 duration REAL NOT NULL,
                 bpm REAL NOT NULL,
                 bpm_confidence REAL NOT NULL,
                 key_name TEXT NOT NULL,
                 camelot TEXT NOT NULL,
                 beats_json TEXT NOT NULL,
                 downbeats_json TEXT NOT NULL,
                 sections_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_track_analysis_path ON track_analysis(canonical_path);
             CREATE TABLE IF NOT EXISTS track_features (
                 content_hash TEXT PRIMARY KEY,
                 schema_version INTEGER NOT NULL,
                 energy_lufs REAL NOT NULL,
                 sub_ratio REAL NOT NULL,
                 brightness_hz REAL NOT NULL,
                 rolloff_hz REAL NOT NULL,
                 flatness REAL NOT NULL,
                 perc_ratio REAL NOT NULL,
                 dynamic_range_db REAL NOT NULL,
                 onset_density REAL NOT NULL,
                 half_time_score REAL NOT NULL,
                 groove_hist_json TEXT NOT NULL,
                 vibe_vec_json TEXT NOT NULL,
                 section_features_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );",
        )
        .map_err(|e| format!("init analysis.sqlite schema failed: {e}"))?;

        let mut feats_by_hash: HashMap<String, TrackFeatures> = HashMap::new();
        if let Ok(mut fstmt) = conn.prepare(
            "SELECT content_hash, energy_lufs, sub_ratio, brightness_hz, rolloff_hz,
                    flatness, perc_ratio, dynamic_range_db, onset_density, half_time_score,
                    groove_hist_json, vibe_vec_json, section_features_json
             FROM track_features",
        ) {
            if let Ok(frows) = fstmt.query_map([], |row| {
                let gh_s: String = row.get(10)?;
                let vv_s: String = row.get(11)?;
                let sf_s: String = row.get(12)?;
                Ok((
                    row.get::<_, String>(0)?,
                    TrackFeatures {
                        energy_lufs: row.get(1)?,
                        sub_ratio: row.get(2)?,
                        brightness_hz: row.get(3)?,
                        rolloff_hz: row.get(4)?,
                        flatness: row.get(5)?,
                        perc_ratio: row.get(6)?,
                        dynamic_range_db: row.get(7)?,
                        onset_density: row.get(8)?,
                        half_time_score: row.get(9)?,
                        groove_hist: serde_json::from_str(&gh_s).unwrap_or_default(),
                        vibe_vec: serde_json::from_str(&vv_s).unwrap_or_default(),
                        section_features: serde_json::from_str(&sf_s).unwrap_or_default(),
                    },
                ))
            }) {
                for (h, tf) in frows.flatten() {
                    feats_by_hash.insert(h, tf);
                }
            }
        }
        center_vibe_vectors(&mut feats_by_hash);

        let mut by_hash = HashMap::new();
        let mut by_path = HashMap::new();

        {
            let mut stmt = conn
                .prepare(
                    "SELECT content_hash, canonical_path, duration, bpm, bpm_confidence,
                            key_name, camelot, beats_json, downbeats_json, sections_json, updated_at
                     FROM track_analysis",
                )
                .map_err(|e| format!("prepare load analysis failed: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    let chash: String = row.get(0)?;
                    let beats_s: String = row.get(7)?;
                    let db_s: String = row.get(8)?;
                    let sec_s: String = row.get(9)?;
                    Ok(TrackAnalysis {
                        features: feats_by_hash.get(&chash).cloned(),
                        content_hash: chash,
                        canonical_path: row.get(1)?,
                        duration: row.get(2)?,
                        bpm: row.get(3)?,
                        bpm_confidence: row.get(4)?,
                        key_name: row.get(5)?,
                        camelot: row.get(6)?,
                        beats: serde_json::from_str(&beats_s).unwrap_or_default(),
                        downbeats: serde_json::from_str(&db_s).unwrap_or_default(),
                        sections: serde_json::from_str(&sec_s).unwrap_or_default(),
                        updated_at: row.get(10)?,
                    })
                })
                .map_err(|e| format!("query analysis failed: {e}"))?;
            for r in rows.flatten() {
                by_path.insert(r.canonical_path.clone(), r.clone());
                by_hash.insert(r.content_hash.clone(), r);
            }
        }

        Ok(Self {
            conn: Mutex::new(conn),
            by_hash: RwLock::new(by_hash),
            by_path: RwLock::new(by_path),
        })
    }

    pub fn count(&self) -> usize {
        self.by_hash.read().map(|m| m.len()).unwrap_or(0)
    }

    pub fn all_analyses(&self) -> Vec<TrackAnalysis> {
        self.by_hash
            .read()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Fast lookup by canonical path first, then by content hash (so duplicate file paths share one truth!).
    pub fn get_by_path_or_hash(&self, canonical_path: &str) -> Option<TrackAnalysis> {
        if let Ok(map) = self.by_path.read() {
            if let Some(a) = map.get(canonical_path) {
                return Some(a.clone());
            }
        }
        // Check by content hash in case file was duplicated or moved
        if let Ok(hash) = audio_content_hash(Path::new(canonical_path)) {
            if let Ok(map) = self.by_hash.read() {
                if let Some(a) = map.get(&hash) {
                    let mut cloned = a.clone();
                    cloned.canonical_path = canonical_path.to_string();
                    if let Ok(mut pm) = self.by_path.write() {
                        pm.insert(canonical_path.to_string(), cloned.clone());
                    }
                    return Some(cloned);
                }
            }
            // Also check SQLite in case another process (e.g. batch_index_crates.py) inserted it!
            if let Some(a) = self.load_from_sqlite_by_hash(&hash) {
                let mut cloned = a.clone();
                if let Ok(mut hm) = self.by_hash.write() {
                    hm.insert(cloned.content_hash.clone(), cloned.clone());
                }
                cloned.canonical_path = canonical_path.to_string();
                if let Ok(mut pm) = self.by_path.write() {
                    pm.insert(canonical_path.to_string(), cloned.clone());
                }
                return Some(cloned);
            }
        }
        None
    }

    fn load_features_from_sqlite(&self, conn: &Connection, hash: &str) -> Option<TrackFeatures> {
        let mut stmt = conn
            .prepare_cached(
                "SELECT energy_lufs, sub_ratio, brightness_hz, rolloff_hz,
                        flatness, perc_ratio, dynamic_range_db, onset_density, half_time_score,
                        groove_hist_json, vibe_vec_json, section_features_json
                 FROM track_features WHERE content_hash = ?1 LIMIT 1",
            )
            .ok()?;
        stmt.query_row([hash], |row| {
            let gh_s: String = row.get(9)?;
            let vv_s: String = row.get(10)?;
            let sf_s: String = row.get(11)?;
            Ok(TrackFeatures {
                energy_lufs: row.get(0)?,
                sub_ratio: row.get(1)?,
                brightness_hz: row.get(2)?,
                rolloff_hz: row.get(3)?,
                flatness: row.get(4)?,
                perc_ratio: row.get(5)?,
                dynamic_range_db: row.get(6)?,
                onset_density: row.get(7)?,
                half_time_score: row.get(8)?,
                groove_hist: serde_json::from_str(&gh_s).unwrap_or_default(),
                vibe_vec: serde_json::from_str(&vv_s).unwrap_or_default(),
                section_features: serde_json::from_str(&sf_s).unwrap_or_default(),
            })
        })
        .ok()
    }

    fn load_from_sqlite_by_hash(&self, hash: &str) -> Option<TrackAnalysis> {
        let conn = self.conn.lock().ok()?;
        let features = self.load_features_from_sqlite(&conn, hash);
        let mut stmt = conn
            .prepare_cached(
                "SELECT content_hash, canonical_path, duration, bpm, bpm_confidence,
                        key_name, camelot, beats_json, downbeats_json, sections_json, updated_at
                 FROM track_analysis WHERE content_hash = ?1 LIMIT 1",
            )
            .ok()?;
        stmt.query_row([hash], |row| {
            let beats_s: String = row.get(7)?;
            let db_s: String = row.get(8)?;
            let sec_s: String = row.get(9)?;
            Ok(TrackAnalysis {
                content_hash: row.get(0)?,
                canonical_path: row.get(1)?,
                duration: row.get(2)?,
                bpm: row.get(3)?,
                bpm_confidence: row.get(4)?,
                key_name: row.get(5)?,
                camelot: row.get(6)?,
                beats: serde_json::from_str(&beats_s).unwrap_or_default(),
                downbeats: serde_json::from_str(&db_s).unwrap_or_default(),
                sections: serde_json::from_str(&sec_s).unwrap_or_default(),
                features: features.clone(),
                updated_at: row.get(10)?,
            })
        })
        .ok()
    }

    /// Reload any rows newly written by background indexer (`batch_index_crates.py` / `enrich_library_features.py`).
    pub fn refresh_from_disk(&self) -> usize {
        let Ok(conn) = self.conn.lock() else {
            return self.count();
        };
        let mut feats_by_hash: HashMap<String, TrackFeatures> = HashMap::new();
        if let Ok(mut fstmt) = conn.prepare(
            "SELECT content_hash, energy_lufs, sub_ratio, brightness_hz, rolloff_hz,
                    flatness, perc_ratio, dynamic_range_db, onset_density, half_time_score,
                    groove_hist_json, vibe_vec_json, section_features_json
             FROM track_features",
        ) {
            if let Ok(frows) = fstmt.query_map([], |row| {
                let gh_s: String = row.get(10)?;
                let vv_s: String = row.get(11)?;
                let sf_s: String = row.get(12)?;
                Ok((
                    row.get::<_, String>(0)?,
                    TrackFeatures {
                        energy_lufs: row.get(1)?,
                        sub_ratio: row.get(2)?,
                        brightness_hz: row.get(3)?,
                        rolloff_hz: row.get(4)?,
                        flatness: row.get(5)?,
                        perc_ratio: row.get(6)?,
                        dynamic_range_db: row.get(7)?,
                        onset_density: row.get(8)?,
                        half_time_score: row.get(9)?,
                        groove_hist: serde_json::from_str(&gh_s).unwrap_or_default(),
                        vibe_vec: serde_json::from_str(&vv_s).unwrap_or_default(),
                        section_features: serde_json::from_str(&sf_s).unwrap_or_default(),
                    },
                ))
            }) {
                for (h, tf) in frows.flatten() {
                    feats_by_hash.insert(h, tf);
                }
            }
        }
        center_vibe_vectors(&mut feats_by_hash);
        let Ok(mut stmt) = conn.prepare(
            "SELECT content_hash, canonical_path, duration, bpm, bpm_confidence,
                    key_name, camelot, beats_json, downbeats_json, sections_json, updated_at
             FROM track_analysis",
        ) else {
            return self.count();
        };
        let Ok(rows) = stmt.query_map([], |row| {
            let chash: String = row.get(0)?;
            let beats_s: String = row.get(7)?;
            let db_s: String = row.get(8)?;
            let sec_s: String = row.get(9)?;
            Ok(TrackAnalysis {
                features: feats_by_hash.get(&chash).cloned(),
                content_hash: chash,
                canonical_path: row.get(1)?,
                duration: row.get(2)?,
                bpm: row.get(3)?,
                bpm_confidence: row.get(4)?,
                key_name: row.get(5)?,
                camelot: row.get(6)?,
                beats: serde_json::from_str(&beats_s).unwrap_or_default(),
                downbeats: serde_json::from_str(&db_s).unwrap_or_default(),
                sections: serde_json::from_str(&sec_s).unwrap_or_default(),
                updated_at: row.get(10)?,
            })
        }) else {
            return self.count();
        };
        if let (Ok(mut hm), Ok(mut pm)) = (self.by_hash.write(), self.by_path.write()) {
            for r in rows.flatten() {
                pm.insert(r.canonical_path.clone(), r.clone());
                hm.insert(r.content_hash.clone(), r);
            }
            return hm.len();
        }
        self.count()
    }

    pub fn features_count(&self) -> usize {
        self.by_hash
            .read()
            .map(|m| m.values().filter(|t| t.features.is_some()).count())
            .unwrap_or(0)
    }

    pub fn upsert(&self, mut record: TrackAnalysis) -> Result<(), String> {
        if record.updated_at <= 0 {
            record.updated_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
        }
        let beats_json = serde_json::to_string(&record.beats).unwrap_or_else(|_| "[]".to_string());
        let db_json = serde_json::to_string(&record.downbeats).unwrap_or_else(|_| "[]".to_string());
        let sec_json = serde_json::to_string(&record.sections).unwrap_or_else(|_| "[]".to_string());

        {
            let conn = self.conn.lock().map_err(|e| e.to_string())?;
            conn.execute(
                "INSERT OR REPLACE INTO track_analysis (
                     content_hash, canonical_path, duration, bpm, bpm_confidence,
                     key_name, camelot, beats_json, downbeats_json, sections_json, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    record.content_hash,
                    record.canonical_path,
                    record.duration,
                    record.bpm,
                    record.bpm_confidence,
                    record.key_name,
                    record.camelot,
                    beats_json,
                    db_json,
                    sec_json,
                    record.updated_at,
                ],
            )
            .map_err(|e| format!("upsert analysis failed: {e}"))?;

            if let Some(ref tf) = record.features {
                let gh_json =
                    serde_json::to_string(&tf.groove_hist).unwrap_or_else(|_| "[]".to_string());
                let vv_json =
                    serde_json::to_string(&tf.vibe_vec).unwrap_or_else(|_| "[]".to_string());
                let sf_json = serde_json::to_string(&tf.section_features)
                    .unwrap_or_else(|_| "[]".to_string());
                let _ = conn.execute(
                    "INSERT OR REPLACE INTO track_features (
                         content_hash, schema_version, energy_lufs, sub_ratio,
                         brightness_hz, rolloff_hz, flatness, perc_ratio,
                         dynamic_range_db, onset_density, half_time_score,
                         groove_hist_json, vibe_vec_json, section_features_json, updated_at
                     ) VALUES (?1, 1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                    params![
                        record.content_hash,
                        tf.energy_lufs,
                        tf.sub_ratio,
                        tf.brightness_hz,
                        tf.rolloff_hz,
                        tf.flatness,
                        tf.perc_ratio,
                        tf.dynamic_range_db,
                        tf.onset_density,
                        tf.half_time_score,
                        gh_json,
                        vv_json,
                        sf_json,
                        record.updated_at,
                    ],
                );
            }
        }

        if let Ok(mut hm) = self.by_hash.write() {
            hm.insert(record.content_hash.clone(), record.clone());
        }
        if let Ok(mut pm) = self.by_path.write() {
            pm.insert(record.canonical_path.clone(), record);
        }
        Ok(())
    }
}
