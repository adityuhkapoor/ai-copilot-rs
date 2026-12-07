use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use ai_copilot_rs::gate::{verify_bridge_wav, GatePlan};

fn print_usage() {
    eprintln!("Usage: ai-audio-gate --wav <path> --plan <plan.json> [--out-verdict <verdict.json>]");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut wav_path: Option<PathBuf> = None;
    let mut plan_path: Option<PathBuf> = None;
    let mut out_verdict: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--wav" if i + 1 < args.len() => {
                wav_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--plan" if i + 1 < args.len() => {
                plan_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out-verdict" if i + 1 < args.len() => {
                out_verdict = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                process::exit(2);
            }
        }
    }

    let (wav_path, plan_path) = match (wav_path, plan_path) {
        (Some(w), Some(p)) => (w, p),
        _ => {
            print_usage();
            process::exit(2);
        }
    };

    let plan_raw = match fs::read_to_string(&plan_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed reading plan {}: {e}", plan_path.display());
            process::exit(2);
        }
    };
    let plan: GatePlan = match serde_json::from_str(&plan_raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Failed parsing plan JSON {}: {e}", plan_path.display());
            process::exit(2);
        }
    };

    match verify_bridge_wav(&wav_path, &plan) {
        Ok(verdict) => {
            let json_out = serde_json::to_string_pretty(&verdict)
                .unwrap_or_else(|_| "{\"passed\":false}".to_string());
            if let Some(out_path) = out_verdict {
                if let Some(parent) = out_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if let Err(e) = fs::write(&out_path, &json_out) {
                    eprintln!("Failed writing verdict {}: {e}", out_path.display());
                }
            }
            println!("{json_out}");
            if verdict.passed {
                process::exit(0);
            } else {
                process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("ai-audio-gate error: {e}");
            process::exit(2);
        }
    }
}
