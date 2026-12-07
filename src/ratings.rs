//! Persistent user mix ratings + pure-Rust ridge-regression weight learner.
//!
//! Lives in the shared `analysis.sqlite` (table `mix_ratings`). The daemon and the Python indexers
//! share that WAL file, so every connection sets `busy_timeout`.
//!
//! The learner fits `rating_1_to_10 ~ intercept + Σ w_k · feature_k` over the flat feature maps the
//! planner emits (`planner::PlanResult::features`), once `>= MIN_RATINGS_FOR_FIT` mixes are rated.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::analysis_store::{AI_DJ_ROOT, ANALYSIS_DB_PATH};

/// Minimum number of rated mixes before [`RatingStore::fit_linear_weights`] returns weights.
pub const MIN_RATINGS_FOR_FIT: usize = 25;
/// Default L2 penalty (on standardized features).
pub const DEFAULT_RIDGE_LAMBDA: f64 = 1.0;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS mix_ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL,
    a_hash TEXT NOT NULL,
    b_hash TEXT NOT NULL,
    a_path TEXT NOT NULL,
    b_path TEXT NOT NULL,
    technique TEXT NOT NULL,
    rating_1_to_10 REAL NOT NULL CHECK (rating_1_to_10 >= 1.0 AND rating_1_to_10 <= 10.0),
    thumbs_up INTEGER,
    features_json TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_mix_ratings_pair ON mix_ratings(a_hash, b_hash);
CREATE INDEX IF NOT EXISTS idx_mix_ratings_technique ON mix_ratings(technique);
";

/// Body of `POST /api/rate`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NewRating {
    /// Content hashes; the `/api/rate` handler fills them from `AnalysisStore` when omitted.
    #[serde(default)]
    pub a_hash: String,
    #[serde(default)]
    pub b_hash: String,
    pub a_path: String,
    pub b_path: String,
    pub technique: String,
    pub rating_1_to_10: f64,
    #[serde(default)]
    pub thumbs_up: Option<bool>,
    /// Flat planner feature map (`PlanResult::features`).
    #[serde(default)]
    pub features: BTreeMap<String, f64>,
    /// The executed `TransitionPlan` JSON.
    #[serde(default)]
    pub plan: serde_json::Value,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RatingRow {
    pub id: i64,
    pub created_at: i64,
    pub a_hash: String,
    pub b_hash: String,
    pub a_path: String,
    pub b_path: String,
    pub technique: String,
    pub rating_1_to_10: f64,
    pub thumbs_up: Option<bool>,
    pub features: BTreeMap<String, f64>,
    pub plan: serde_json::Value,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TechniqueStats {
    pub count: usize,
    pub mean_rating: f64,
    /// Share of thumbs-up among ratings that set `thumbs_up` (None if none did).
    pub thumbs_up_rate: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RatingSummary {
    pub count: usize,
    pub mean_rating: Option<f64>,
    pub thumbs_up: usize,
    pub thumbs_down: usize,
    /// Ratings rounded to the nearest integer, keys "1".."10" (always all 10 present).
    pub histogram: BTreeMap<String, usize>,
    pub by_technique: BTreeMap<String, TechniqueStats>,
    pub last_created_at: Option<i64>,
    pub min_ratings_for_fit: usize,
    pub weights_ready: bool,
}

/// Learned linear model in RAW feature units: `pred = intercept + Σ weights[k] * x[k]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LinearWeights {
    pub n_samples: usize,
    pub lambda: f64,
    pub intercept: f64,
    pub weights: BTreeMap<String, f64>,
    /// Weights on z-scored features (comparable importances).
    pub standardized_weights: BTreeMap<String, f64>,
    pub feature_means: BTreeMap<String, f64>,
    pub feature_stds: BTreeMap<String, f64>,
    /// Constant columns (std ≈ 0) that were excluded from the fit.
    pub dropped_features: Vec<String>,
    pub r2_train: f64,
    pub rmse_train: f64,
}

impl LinearWeights {
    /// Predict a rating; missing features are imputed with their training mean.
    pub fn predict(&self, features: &BTreeMap<String, f64>) -> f64 {
        self.weights.iter().fold(self.intercept, |acc, (k, w)| {
            let x = features
                .get(k)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| self.feature_means.get(k).copied().unwrap_or(0.0));
            acc + w * x
        })
    }
}

pub struct RatingStore {
    conn: Mutex<Connection>,
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl RatingStore {
    /// Open the shared `analysis.sqlite` (creates `mix_ratings` if missing).
    pub fn open() -> Result<Self, String> {
        std::fs::create_dir_all(AI_DJ_ROOT.as_str()).map_err(|e| format!("mkdir AI-DJ failed: {e}"))?;
        Self::open_at(Path::new(ANALYSIS_DB_PATH.as_str()))
    }

    pub fn open_at(path: &Path) -> Result<Self, String> {
        let conn = Connection::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
            .map_err(|e| format!("pragma failed: {e}"))?;
        Self::from_connection(conn)
    }

    /// Wrap an existing connection (e.g. `Connection::open_in_memory()` in tests).
    pub fn from_connection(conn: Connection) -> Result<Self, String> {
        conn.busy_timeout(std::time::Duration::from_millis(5000))
            .map_err(|e| format!("busy_timeout failed: {e}"))?;
        conn.execute_batch(SCHEMA)
            .map_err(|e| format!("init mix_ratings schema failed: {e}"))?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>, String> {
        self.conn
            .lock()
            .map_err(|e| format!("ratings lock poisoned: {e}"))
    }

    /// Validate and insert a rating; returns the new row id.
    pub fn log_rating(&self, r: &NewRating) -> Result<i64, String> {
        self.log_rating_at(r, now_secs())
    }

    pub fn log_rating_at(&self, r: &NewRating, created_at: i64) -> Result<i64, String> {
        if !r.rating_1_to_10.is_finite() || !(1.0..=10.0).contains(&r.rating_1_to_10) {
            return Err(format!(
                "rating_1_to_10 must be within 1..=10 (got {})",
                r.rating_1_to_10
            ));
        }
        if r.a_hash.is_empty() || r.b_hash.is_empty() || r.technique.is_empty() {
            return Err("a_hash, b_hash and technique are required".into());
        }
        if let Some((k, v)) = r.features.iter().find(|(_, v)| !v.is_finite()) {
            return Err(format!("feature {k} is not finite ({v})"));
        }
        let features_json = serde_json::to_string(&r.features).map_err(|e| e.to_string())?;
        let plan_json = serde_json::to_string(&r.plan).map_err(|e| e.to_string())?;
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO mix_ratings (created_at, a_hash, b_hash, a_path, b_path, technique,
                 rating_1_to_10, thumbs_up, features_json, plan_json, notes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                created_at,
                r.a_hash,
                r.b_hash,
                r.a_path,
                r.b_path,
                r.technique,
                r.rating_1_to_10,
                r.thumbs_up.map(|t| t as i64),
                features_json,
                plan_json,
                r.notes,
            ],
        )
        .map_err(|e| format!("insert rating failed: {e}"))?;
        Ok(conn.last_insert_rowid())
    }

    pub fn count(&self) -> Result<usize, String> {
        let conn = self.lock()?;
        conn.query_row("SELECT COUNT(*) FROM mix_ratings", [], |r| r.get::<_, i64>(0))
            .map(|n| n as usize)
            .map_err(|e| e.to_string())
    }

    pub fn get(&self, id: i64) -> Result<Option<RatingRow>, String> {
        let conn = self.lock()?;
        conn.query_row(&format!("{SELECT_ROW} WHERE id = ?1"), [id], row_from_sql)
            .optional()
            .map_err(|e| e.to_string())
    }

    /// All rows ordered by id.
    pub fn all(&self) -> Result<Vec<RatingRow>, String> {
        let conn = self.lock()?;
        let mut st = conn
            .prepare(&format!("{SELECT_ROW} ORDER BY id"))
            .map_err(|e| e.to_string())?;
        let rows = st
            .query_map([], row_from_sql)
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok(rows)
    }

    pub fn summary_stats(&self) -> Result<RatingSummary, String> {
        let rows = self.all()?;
        let mut histogram: BTreeMap<String, usize> = BTreeMap::new();
        for k in 1..=10 {
            histogram.insert(k.to_string(), 0);
        }
        let mut by_t: BTreeMap<String, (usize, f64, usize, usize)> = BTreeMap::new();
        let (mut up, mut down, mut sum) = (0usize, 0usize, 0.0f64);
        for r in &rows {
            sum += r.rating_1_to_10;
            let bin = (r.rating_1_to_10.round() as i64).clamp(1, 10).to_string();
            *histogram.entry(bin).or_default() += 1;
            let e = by_t.entry(r.technique.clone()).or_default();
            e.0 += 1;
            e.1 += r.rating_1_to_10;
            match r.thumbs_up {
                Some(true) => {
                    up += 1;
                    e.2 += 1;
                }
                Some(false) => {
                    down += 1;
                    e.3 += 1;
                }
                None => {}
            }
        }
        let n = rows.len();
        Ok(RatingSummary {
            count: n,
            mean_rating: (n > 0).then(|| round4(sum / n as f64)),
            thumbs_up: up,
            thumbs_down: down,
            histogram,
            by_technique: by_t
                .into_iter()
                .map(|(k, (c, s, u, d))| {
                    (
                        k,
                        TechniqueStats {
                            count: c,
                            mean_rating: round4(s / c as f64),
                            thumbs_up_rate: (u + d > 0).then(|| round4(u as f64 / (u + d) as f64)),
                        },
                    )
                })
                .collect(),
            last_created_at: rows.iter().map(|r| r.created_at).max(),
            min_ratings_for_fit: MIN_RATINGS_FOR_FIT,
            weights_ready: n >= MIN_RATINGS_FOR_FIT,
        })
    }

    /// Write one JSON object per rating (`{"id", ..., "rating", "features", "plan"}`) to `out`.
    pub fn export_training_jsonl_to<W: Write>(&self, out: &mut W) -> Result<usize, String> {
        let rows = self.all()?;
        for r in &rows {
            let line = serde_json::json!({
                "id": r.id,
                "created_at": r.created_at,
                "a_hash": r.a_hash,
                "b_hash": r.b_hash,
                "a_path": r.a_path,
                "b_path": r.b_path,
                "technique": r.technique,
                "rating": r.rating_1_to_10,
                "thumbs_up": r.thumbs_up,
                "features": r.features,
                "plan": r.plan,
                "notes": r.notes,
            });
            serde_json::to_writer(&mut *out, &line).map_err(|e| e.to_string())?;
            out.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        Ok(rows.len())
    }

    /// Export the training set to a `.jsonl` file; returns the number of rows written.
    pub fn export_training_jsonl(&self, path: &Path) -> Result<usize, String> {
        let f = File::create(path).map_err(|e| format!("create {} failed: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        self.export_training_jsonl_to(&mut w)
    }

    /// Ridge fit with [`DEFAULT_RIDGE_LAMBDA`]; `Ok(None)` until `>= MIN_RATINGS_FOR_FIT` ratings.
    pub fn fit_linear_weights(&self) -> Result<Option<LinearWeights>, String> {
        self.fit_linear_weights_with_lambda(DEFAULT_RIDGE_LAMBDA)
    }

    pub fn fit_linear_weights_with_lambda(&self, lambda: f64) -> Result<Option<LinearWeights>, String> {
        let rows = self.all()?;
        if rows.len() < MIN_RATINGS_FOR_FIT {
            return Ok(None);
        }
        let data: Vec<(BTreeMap<String, f64>, f64)> =
            rows.into_iter().map(|r| (r.features, r.rating_1_to_10)).collect();
        Ok(fit_ridge(&data, lambda))
    }
}

const SELECT_ROW: &str = "SELECT id, created_at, a_hash, b_hash, a_path, b_path, technique,
    rating_1_to_10, thumbs_up, features_json, plan_json, notes FROM mix_ratings";

fn row_from_sql(r: &rusqlite::Row<'_>) -> rusqlite::Result<RatingRow> {
    let f: String = r.get(9)?;
    let p: String = r.get(10)?;
    Ok(RatingRow {
        id: r.get(0)?,
        created_at: r.get(1)?,
        a_hash: r.get(2)?,
        b_hash: r.get(3)?,
        a_path: r.get(4)?,
        b_path: r.get(5)?,
        technique: r.get(6)?,
        rating_1_to_10: r.get(7)?,
        thumbs_up: r.get::<_, Option<i64>>(8)?.map(|v| v != 0),
        features: serde_json::from_str(&f).unwrap_or_default(),
        plan: serde_json::from_str(&p).unwrap_or(serde_json::Value::Null),
        notes: r.get(11)?,
    })
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

/// Pure-Rust ridge regression on standardized features with an unpenalized intercept.
///
/// * Columns = sorted union of feature keys; missing / non-finite values are mean-imputed.
/// * Zero-variance columns are dropped (reported in `dropped_features`).
/// * Solves `(ZᵀZ + λ·n·I) β = Zᵀ(y − ȳ)` via Cholesky (SPD for λ > 0), then maps back to raw units.
///
/// Returns `None` for fewer than [`MIN_RATINGS_FOR_FIT`] rows, `lambda <= 0`, or a degenerate system.
pub fn fit_ridge(data: &[(BTreeMap<String, f64>, f64)], lambda: f64) -> Option<LinearWeights> {
    let rows: Vec<&(BTreeMap<String, f64>, f64)> = data.iter().filter(|(_, y)| y.is_finite()).collect();
    let n = rows.len();
    if n < MIN_RATINGS_FOR_FIT || !(lambda > 0.0) || !lambda.is_finite() {
        return None;
    }
    let keys: Vec<String> = rows
        .iter()
        .flat_map(|(f, _)| f.keys().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    // Column means over present finite values, then mean-impute.
    let mut means = vec![0.0f64; keys.len()];
    for (j, k) in keys.iter().enumerate() {
        let vals: Vec<f64> = rows
            .iter()
            .filter_map(|(f, _)| f.get(k).copied().filter(|v| v.is_finite()))
            .collect();
        means[j] = if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        };
    }
    let x: Vec<Vec<f64>> = rows
        .iter()
        .map(|(f, _)| {
            keys.iter()
                .enumerate()
                .map(|(j, k)| f.get(k).copied().filter(|v| v.is_finite()).unwrap_or(means[j]))
                .collect()
        })
        .collect();
    let y: Vec<f64> = rows.iter().map(|(_, y)| *y).collect();
    let y_mean = y.iter().sum::<f64>() / n as f64;

    let mut stds = vec![0.0f64; keys.len()];
    for j in 0..keys.len() {
        let var = x.iter().map(|r| (r[j] - means[j]).powi(2)).sum::<f64>() / n as f64;
        stds[j] = var.sqrt();
    }
    let active: Vec<usize> = (0..keys.len()).filter(|&j| stds[j] > 1e-9).collect();
    let dropped: Vec<String> = (0..keys.len())
        .filter(|j| !active.contains(j))
        .map(|j| keys[j].clone())
        .collect();
    let p = active.len();

    // Normal equations on z-scores.
    let z = |i: usize, a: usize| (x[i][active[a]] - means[active[a]]) / stds[active[a]];
    let mut ata = vec![vec![0.0f64; p]; p];
    let mut aty = vec![0.0f64; p];
    for i in 0..n {
        let yc = y[i] - y_mean;
        for a in 0..p {
            let za = z(i, a);
            aty[a] += za * yc;
            for b in a..p {
                ata[a][b] += za * z(i, b);
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            ata[a][b] = ata[b][a];
        }
        ata[a][a] += lambda * n as f64;
    }
    let beta = if p == 0 {
        Vec::new()
    } else {
        cholesky_solve(&ata, &aty)?
    };

    let mut weights = BTreeMap::new();
    let mut std_weights = BTreeMap::new();
    let mut intercept = y_mean;
    for (a, &j) in active.iter().enumerate() {
        let w_raw = beta[a] / stds[j];
        intercept -= w_raw * means[j];
        weights.insert(keys[j].clone(), w_raw);
        std_weights.insert(keys[j].clone(), beta[a]);
    }
    let mut model = LinearWeights {
        n_samples: n,
        lambda,
        intercept,
        weights,
        standardized_weights: std_weights,
        feature_means: keys.iter().cloned().zip(means.iter().copied()).collect(),
        feature_stds: keys.iter().cloned().zip(stds.iter().copied()).collect(),
        dropped_features: dropped,
        r2_train: 0.0,
        rmse_train: 0.0,
    };
    let (mut sse, mut sst) = (0.0, 0.0);
    for (f, yi) in &rows {
        let e = yi - model.predict(f);
        sse += e * e;
        sst += (yi - y_mean).powi(2);
    }
    model.rmse_train = (sse / n as f64).sqrt();
    model.r2_train = if sst > 1e-12 { 1.0 - sse / sst } else { 0.0 };
    Some(model)
}

/// Solve `A x = b` for symmetric positive-definite `A` (Cholesky). `None` if not SPD.
fn cholesky_solve(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = a.len();
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = a[i][i] - s;
                if !(d > 0.0) || !d.is_finite() {
                    return None;
                }
                l[i][j] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i][k] * y[k]).sum();
        y[i] = (b[i] - s) / l[i][i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k][i] * x[k]).sum();
        x[i] = (y[i] - s) / l[i][i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem() -> RatingStore {
        RatingStore::from_connection(Connection::open_in_memory().unwrap()).unwrap()
    }

    fn rating(i: usize, technique: &str, r: f64, thumbs: Option<bool>, feats: &[(&str, f64)]) -> NewRating {
        NewRating {
            a_hash: format!("a{i}"),
            b_hash: format!("b{i}"),
            a_path: format!("/m/a{i}.flac"),
            b_path: format!("/m/b{i}.flac"),
            technique: technique.into(),
            rating_1_to_10: r,
            thumbs_up: thumbs,
            features: feats.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            plan: serde_json::json!({"schema_version": 1, "technique": technique}),
            notes: (i % 2 == 0).then(|| "tight".to_string()),
        }
    }

    /// Deterministic pseudo-random in [-1, 1).
    fn prng(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn log_and_read_back_roundtrip() {
        let s = mem();
        let r = rating(1, "bass_swap_live", 8.5, Some(true), &[("vibe", 0.7)]);
        let id = s.log_rating_at(&r, 1_700_000_000).unwrap();
        let row = s.get(id).unwrap().unwrap();
        assert_eq!(row.created_at, 1_700_000_000);
        assert_eq!(row.technique, "bass_swap_live");
        assert_eq!(row.rating_1_to_10, 8.5);
        assert_eq!(row.thumbs_up, Some(true));
        assert_eq!(row.features["vibe"], 0.7);
        assert_eq!(row.plan["schema_version"], 1);
        assert_eq!(row.notes, None);
        assert_eq!(s.count().unwrap(), 1);
        assert!(s.get(999).unwrap().is_none());
    }

    #[test]
    fn rejects_invalid_ratings() {
        let s = mem();
        assert!(s.log_rating(&rating(1, "x", 0.5, None, &[])).is_err());
        assert!(s.log_rating(&rating(1, "x", 10.5, None, &[])).is_err());
        assert!(s.log_rating(&rating(1, "x", f64::NAN, None, &[])).is_err());
        assert!(s.log_rating(&rating(1, "", 5.0, None, &[])).is_err());
        assert!(s
            .log_rating(&rating(1, "x", 5.0, None, &[("bad", f64::INFINITY)]))
            .is_err());
        assert_eq!(s.count().unwrap(), 0);
        // Schema CHECK also guards direct inserts.
        let c = s.lock().unwrap();
        assert!(c
            .execute(
                "INSERT INTO mix_ratings (created_at,a_hash,b_hash,a_path,b_path,technique,rating_1_to_10,features_json,plan_json)
                 VALUES (0,'a','b','','','t',11,'{}','{}')",
                [],
            )
            .is_err());
    }

    #[test]
    fn summary_stats_aggregate() {
        let s = mem();
        s.log_rating(&rating(1, "bass_swap_live", 9.0, Some(true), &[]))
            .unwrap();
        s.log_rating(&rating(2, "bass_swap_live", 7.0, Some(false), &[]))
            .unwrap();
        s.log_rating(&rating(3, "intro_over_outro", 4.4, None, &[]))
            .unwrap();
        let st = s.summary_stats().unwrap();
        assert_eq!(st.count, 3);
        assert_eq!(st.mean_rating, Some(round4((9.0 + 7.0 + 4.4) / 3.0)));
        assert_eq!((st.thumbs_up, st.thumbs_down), (1, 1));
        assert_eq!(st.histogram.len(), 10);
        assert_eq!(
            (st.histogram["9"], st.histogram["7"], st.histogram["4"]),
            (1, 1, 1)
        );
        let bs = &st.by_technique["bass_swap_live"];
        assert_eq!((bs.count, bs.mean_rating, bs.thumbs_up_rate), (2, 8.0, Some(0.5)));
        assert_eq!(st.by_technique["intro_over_outro"].thumbs_up_rate, None);
        assert!(!st.weights_ready);
        assert_eq!(st.min_ratings_for_fit, 25);

        let empty = mem().summary_stats().unwrap();
        assert_eq!(
            (empty.count, empty.mean_rating, empty.last_created_at),
            (0, None, None)
        );
    }

    #[test]
    fn export_jsonl_lines() {
        let s = mem();
        s.log_rating(&rating(1, "bass_swap_live", 9.0, Some(true), &[("vibe", 0.9)]))
            .unwrap();
        s.log_rating(&rating(2, "phrase_filter_echo_exit", 6.0, None, &[("vibe", 0.4)]))
            .unwrap();
        let mut buf = Vec::new();
        assert_eq!(s.export_training_jsonl_to(&mut buf).unwrap(), 2);
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["rating"], 9.0);
        assert_eq!(lines[0]["features"]["vibe"], 0.9);
        assert_eq!(lines[1]["thumbs_up"], serde_json::Value::Null);
        assert_eq!(lines[1]["plan"]["technique"], "phrase_filter_echo_exit");
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn export_jsonl_to_file() {
        let s = mem();
        s.log_rating(&rating(1, "t", 5.0, None, &[])).unwrap();
        let dir = std::env::temp_dir().join(format!("ratings_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("train.jsonl");
        assert_eq!(s.export_training_jsonl(&path).unwrap(), 1);
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fit_requires_min_ratings() {
        let s = mem();
        let mut seed = 7u64;
        for i in 0..MIN_RATINGS_FOR_FIT - 1 {
            let x = prng(&mut seed);
            s.log_rating(&rating(i, "t", 5.0 + 2.0 * x, None, &[("x", x)]))
                .unwrap();
        }
        assert!(s.fit_linear_weights().unwrap().is_none());
        s.log_rating(&rating(99, "t", 5.0, None, &[("x", 0.0)])).unwrap();
        assert!(s.fit_linear_weights().unwrap().is_some());
        assert!(s.summary_stats().unwrap().weights_ready);
    }

    #[test]
    fn ridge_recovers_known_weights() {
        // y = 3 + 2*x1 - 1.5*x2 + 0*x3 (+ tiny noise); x4 is constant and must be dropped;
        // x5 is missing on some rows and must be mean-imputed without breaking the fit.
        let mut seed = 42u64;
        let mut data = Vec::new();
        for i in 0..200 {
            let (x1, x2, x3) = (
                prng(&mut seed) * 2.0,
                prng(&mut seed) * 3.0 + 1.0,
                prng(&mut seed),
            );
            let noise = 0.01 * prng(&mut seed);
            let mut f: BTreeMap<String, f64> = [("x1", x1), ("x2", x2), ("x3", x3), ("x4", 1.0)]
                .iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect();
            let x5 = prng(&mut seed);
            if i % 5 != 0 {
                f.insert("x5".into(), x5);
            }
            data.push((f, 3.0 + 2.0 * x1 - 1.5 * x2 + noise));
        }
        let m = fit_ridge(&data, 1e-6).unwrap();
        assert!((m.weights["x1"] - 2.0).abs() < 0.01, "{m:?}");
        assert!((m.weights["x2"] + 1.5).abs() < 0.01, "{m:?}");
        assert!(m.weights["x3"].abs() < 0.01, "{m:?}");
        assert!(m.weights["x5"].abs() < 0.02, "{m:?}");
        assert!((m.intercept - 3.0).abs() < 0.03, "{m:?}");
        assert_eq!(m.dropped_features, vec!["x4".to_string()]);
        assert!(m.r2_train > 0.999);
        assert!(m.rmse_train < 0.02);
        let f: BTreeMap<String, f64> = [("x1".to_string(), 1.0), ("x2".to_string(), 1.0)]
            .into_iter()
            .collect();
        assert!((m.predict(&f) - 3.5).abs() < 0.05);

        // Strong ridge shrinks weights towards 0 but leaves the intercept at the mean (unpenalized).
        let strong = fit_ridge(&data, 1e6).unwrap();
        assert!(strong.weights["x1"].abs() < 0.01);
        let y_mean = data.iter().map(|(_, y)| y).sum::<f64>() / data.len() as f64;
        let at_means: BTreeMap<String, f64> = strong.feature_means.clone();
        assert!((strong.predict(&at_means) - y_mean).abs() < 1e-6);
    }

    #[test]
    fn ridge_rejects_bad_inputs() {
        let data: Vec<(BTreeMap<String, f64>, f64)> =
            (0..30).map(|i| (BTreeMap::new(), i as f64 / 3.0 + 1.0)).collect();
        assert!(fit_ridge(&data, 0.0).is_none());
        assert!(fit_ridge(&data, f64::NAN).is_none());
        assert!(fit_ridge(&data[..10], 1.0).is_none());
        // No features at all: intercept-only model == mean.
        let m = fit_ridge(&data, 1.0).unwrap();
        assert!(m.weights.is_empty());
        let mean = data.iter().map(|(_, y)| y).sum::<f64>() / 30.0;
        assert!((m.intercept - mean).abs() < 1e-12);
    }

    #[test]
    fn store_fit_end_to_end_from_planner_style_features() {
        let s = mem();
        let mut seed = 3u64;
        for i in 0..40 {
            let vibe = 0.5 + 0.5 * prng(&mut seed).abs();
            let gap = 6.0 * prng(&mut seed).abs();
            let r = (2.0 + 8.0 * vibe - 0.5 * gap).clamp(1.0, 10.0);
            s.log_rating(&rating(
                i,
                "bass_swap_live",
                r,
                Some(r >= 6.0),
                &[("vibe", vibe), ("tempo_gap_pct", gap)],
            ))
            .unwrap();
        }
        let m = s.fit_linear_weights_with_lambda(1e-4).unwrap().unwrap();
        assert_eq!(m.n_samples, 40);
        assert!(m.weights["vibe"] > 4.0, "{m:?}");
        assert!(m.weights["tempo_gap_pct"] < -0.2, "{m:?}");
    }

    #[test]
    fn open_at_file_creates_table_and_persists() {
        let dir = std::env::temp_dir().join(format!("ratings_db_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.sqlite");
        {
            let s = RatingStore::open_at(&path).unwrap();
            s.log_rating(&rating(1, "t", 7.0, None, &[])).unwrap();
        }
        let s = RatingStore::open_at(&path).unwrap();
        assert_eq!(s.count().unwrap(), 1);
        drop(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
