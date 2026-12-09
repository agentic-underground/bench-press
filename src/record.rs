//! One JSON record per run, appended as a line to a JSONL file and flushed before the next run.
//!
//! Records hold no hostnames and no filesystem paths: a model is named by its file name and
//! sha256, a machine by its class (cpu / 3060 / 3090), a runtime by its name and commit.

use crate::timing::Timings;
use serde::{Deserialize, Serialize};
use std::io::Write;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub schema: u32,
    pub started_utc: String,
    pub runtime: String,
    pub runtime_commit: String,
    pub runtime_version: String,
    pub model_file: String,
    pub model_sha256: String,
    pub machine_class: String,
    /// cpu | gpu: where the weights were placed.
    pub placement: String,
    /// Context the runtime was given: llama-server -c, lemur --ctx (a lemur without --ctx gets
    /// none, and this is the length the task was sized to).
    pub ctx: usize,
    pub suite: String,
    pub task_id: String,
    pub dataset_version: String,
    /// The runtime's flags, prompt and paths elided.
    pub flags: Vec<String>,
    pub thinking: bool,
    pub max_tokens: usize,
    /// Prompt tokens by the harness's tokenizer (Qwen3 tokenizer.json).
    pub prompt_tokens: usize,
    /// Prompt tokens by the runtime's own account, when it gives one.
    pub runtime_prompt_tokens: Option<usize>,
    /// ok | refused (runtime declined in a clean error) | failed (crash, signal, harness error).
    pub status: String,
    pub exit_code: Option<i32>,
    /// First line of the runtime's error, for refused/failed.
    pub error: Option<String>,
    pub warmup: bool,
    pub correct: bool,
    pub score: f64,
    pub timings: Option<Timings>,
    pub output_sha256: String,
    /// The output itself, so a wrong answer can be read. Public-benchmark answers only.
    pub output: String,
    /// Free text from --note: conditions of the run the fields above cannot hold (another process
    /// on the card, a provisional measurement). Never a hostname or path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// GPU memory over the run, sampled at 1 Hz from nvidia-smi (gpu placement only): the run's
    /// own peak, and every other process seen on any card, by file name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram: Option<crate::vram::VramUse>,
    /// The runtime was told to generate all `max_tokens`, past end-of-sequence (a decode
    /// measurement). Absent in a record means it was not.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignore_eos: bool,
    /// lemur's VRAM expert cache over the run, by its own count (MoE models with --vram-experts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<crate::runtime::ExpertUse>,
}

pub const SCHEMA: u32 = 1;

pub fn append(path: &std::path::Path, r: &Record) -> anyhow::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(r)?)?;
    f.sync_data()?;
    Ok(())
}

pub fn read_all(path: &std::path::Path) -> anyhow::Result<Vec<Record>> {
    let text = std::fs::read_to_string(path)?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Ok(serde_json::from_str(l)?)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line written before `note` existed: the 4k desktop records in runs/ruler-niah.jsonl.
    const OLD: &str = r#"{"schema":1,"started_utc":"2026-12-08T10:00:00Z","runtime":"lemur","runtime_commit":"4e3ce64","runtime_version":"lemur 0.1","model_file":"Qwen3-0.6B-Q8_0.gguf","model_sha256":"ab","machine_class":"cpu","placement":"cpu","ctx":4096,"suite":"ruler-niah","task_id":"t","dataset_version":"d","flags":[],"thinking":false,"max_tokens":128,"prompt_tokens":3960,"runtime_prompt_tokens":null,"status":"ok","exit_code":0,"error":null,"warmup":false,"correct":true,"score":1.0,"timings":null,"output_sha256":"x","output":"5193295"}"#;

    #[test]
    fn a_record_from_before_notes_still_reads() {
        let r: Record = serde_json::from_str(OLD).unwrap();
        assert_eq!(r.note, None);
    }

    #[test]
    fn a_note_is_written_and_read_back() {
        let mut r: Record = serde_json::from_str(OLD).unwrap();
        r.note = Some("other process holds 1548 MiB on the card".into());
        let back: Record = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back.note.as_deref(), Some("other process holds 1548 MiB on the card"));
    }

    #[test]
    fn a_forced_generation_is_marked_and_an_old_record_was_not_forced() {
        let mut r: Record = serde_json::from_str(OLD).unwrap();
        assert!(!r.ignore_eos);
        assert!(!serde_json::to_string(&r).unwrap().contains("ignore_eos"), "absent when not forced");
        r.ignore_eos = true;
        let back: Record = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert!(back.ignore_eos);
    }

    #[test]
    fn a_runs_vram_is_written_and_read_back() {
        let mut r: Record = serde_json::from_str(OLD).unwrap();
        assert!(r.vram.is_none(), "a record from before the sampler has no vram");
        let mut v = crate::vram::VramUse { peak_mib: 9120, samples: 64, ..Default::default() };
        v.others.insert(1493, ("Xorg".into(), 1548));
        r.vram = Some(v.clone());
        let back: Record = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back.vram, Some(v));
    }
}
