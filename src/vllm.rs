//! vLLM, run the only way a rival runs here: a Docker container with `--network=none`, the weights
//! mounted read-only, one GPU, and no published port. The timing client (`vllm_client.py`, embedded
//! in this binary) runs inside the container by `docker exec`, so the request stays on the
//! container's own loopback and its clock is not charged for `docker exec`.
//!
//! The rates are vLLM's own account, as llama-server's are: the change across one request in
//! `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:prompt_tokens`
//! and `vllm:generation_tokens`. One request at a time makes that change this request's alone,
//! and a change in the request count of anything but exactly 1 refuses the timing.

use crate::runtime::{Outcome, Request, Runtime};
use crate::timing::Timings;
use anyhow::{anyhow, bail, Context};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const CLIENT: &str = include_str!("vllm_client.py");
/// The name the model is served under: the record names the model by its file, not by this.
const SERVED: &str = "m";

pub struct Vllm {
    /// The image, pinned by digest: vllm/vllm-openai@sha256:…
    pub image: String,
    /// A GGUF file, or a model directory (safetensors, compressed-tensors).
    pub model: PathBuf,
    /// The tokenizer directory a GGUF is served with; None for a model directory.
    pub tokenizer: Option<PathBuf>,
    /// The GPU, by index on the host.
    pub card: u32,
    pub ctx: usize,
    pub extra: Vec<String>,
    /// The container's name; also where its log goes on drop.
    pub name: String,
    pub log: PathBuf,
    /// A host directory for the client script, mounted read-only.
    pub scratch: PathBuf,
    started: bool,
}

impl Vllm {
    #[allow(clippy::too_many_arguments)]
    pub fn new(image: String, model: PathBuf, tokenizer: Option<PathBuf>, card: u32, ctx: usize, extra: Vec<String>, name: String, log: PathBuf, scratch: PathBuf) -> Self {
        Vllm { image, model, tokenizer, card, ctx, extra, name, log, scratch, started: false }
    }

    /// Where the weights appear inside the container, and what `vllm serve` is pointed at.
    /// A GGUF file is mounted under /model by its own name (vLLM knows a GGUF by its extension);
    /// a model directory is mounted as /model.
    fn model_in_container(&self) -> String {
        if self.model.extension().is_some_and(|e| e == "gguf") {
            format!("/model/{}", file_name(&self.model))
        } else {
            "/model".into()
        }
    }

    fn model_mount(&self) -> String {
        format!("{}:{}:ro", self.model.display(), self.model_in_container())
    }

    /// `vllm serve`'s own arguments: greedy single-stream serving with no prefix cache, as
    /// llama-server runs with cache_prompt=false and one slot.
    pub fn serve_args(&self) -> Vec<String> {
        let mut a = vec![self.model_in_container()];
        if self.tokenizer.is_some() {
            a.extend(["--tokenizer".into(), "/tokenizer".into()]);
        }
        a.extend(
            [
                "--host", "127.0.0.1", "--port", "8000", "--served-model-name", SERVED, "--max-model-len", &self.ctx.to_string(),
                "--max-num-seqs", "1", "--no-enable-prefix-caching", "--generation-config", "vllm",
            ]
            .map(String::from),
        );
        a.extend(self.extra.iter().cloned());
        a
    }

    fn client_dir(&self) -> PathBuf {
        self.scratch.join(format!("{}-client", self.name))
    }

    /// `docker run`'s arguments. They hold host paths (the mounts), so the record gets `flags()`.
    pub fn docker_args(&self) -> Vec<String> {
        let mut a: Vec<String> = ["run", "-d", "--name", &self.name, "--network=none", "--gpus", &format!("device={}", self.card), "--shm-size", "8g"]
            .map(String::from)
            .to_vec();
        for (k, v) in [("HF_HUB_OFFLINE", "1"), ("VLLM_NO_USAGE_STATS", "1"), ("DO_NOT_TRACK", "1")] {
            a.extend(["-e".into(), format!("{k}={v}")]);
        }
        a.extend(["-v".into(), self.model_mount()]);
        if let Some(t) = &self.tokenizer {
            a.extend(["-v".into(), format!("{}:/tokenizer:ro", t.display())]);
        }
        a.extend(["-v".into(), format!("{}:/bp:ro", self.client_dir().display())]);
        a.extend(["--entrypoint".into(), "vllm".into(), self.image.clone(), "serve".into()]);
        a.extend(self.serve_args());
        a
    }

    fn docker(&self, args: &[&str]) -> anyhow::Result<std::process::Output> {
        Command::new("docker").args(args).stdin(Stdio::null()).output().with_context(|| format!("docker {}", args.first().unwrap_or(&"")))
    }

    fn running(&self) -> bool {
        self.docker(&["inspect", "-f", "{{.State.Running}}", &self.name]).is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "true")
    }

    fn save_log(&self) {
        if let (Some(d), Ok(o)) = (self.log.parent(), self.docker(&["logs", &self.name])) {
            let _ = std::fs::create_dir_all(d);
            let mut text = o.stdout;
            text.extend(o.stderr);
            let _ = std::fs::write(&self.log, text);
        }
    }

    pub fn start(&mut self) -> anyhow::Result<()> {
        let dir = self.client_dir();
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("client.py"), CLIENT)?;
        let _ = self.docker(&["rm", "-f", &self.name]);
        let args = self.docker_args();
        let o = Command::new("docker").args(&args).stdin(Stdio::null()).output().context("docker run")?;
        if !o.status.success() {
            bail!("docker run failed: {}", String::from_utf8_lossy(&o.stderr).trim());
        }
        self.started = true;
        let deadline = Instant::now() + Duration::from_secs(1200);
        while Instant::now() < deadline {
            if !self.running() {
                self.save_log();
                bail!("the vLLM container stopped while loading; its log is at {}", self.log.display());
            }
            let h = self.docker(&["exec", &self.name, "python3", "/bp/client.py", "health"])?;
            if h.status.success() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        self.save_log();
        bail!("vLLM did not become healthy in 1200 s; its log is at {}", self.log.display())
    }
}

impl Drop for Vllm {
    fn drop(&mut self) {
        if self.started {
            self.save_log();
            let _ = self.docker(&["rm", "-f", &self.name]);
        }
    }
}

/// The image's identity for the record: (its digest, "vllm <version>" as the image's own vLLM
/// reports it). Runs nothing but Python's import, with no network and no GPU.
pub fn image_identity(image: &str) -> anyhow::Result<(String, String)> {
    let o = Command::new("docker").args(["image", "inspect", "-f", "{{index .RepoDigests 0}}", image]).stdin(Stdio::null()).output().context("docker image inspect")?;
    if !o.status.success() {
        bail!("no image {image} here: {}", String::from_utf8_lossy(&o.stderr).trim());
    }
    let digest = String::from_utf8_lossy(&o.stdout).trim().rsplit('@').next().unwrap_or("").to_string();
    let o = Command::new("docker")
        .args(["run", "--rm", "--network=none", "--entrypoint", "python3", image, "-c", "import vllm; print('vllm', vllm.__version__)"])
        .stdin(Stdio::null())
        .output()
        .context("docker run (version)")?;
    let version = String::from_utf8_lossy(&o.stdout).lines().find(|l| l.starts_with("vllm ")).unwrap_or("").to_string();
    if !digest.starts_with("sha256:") || version.is_empty() {
        bail!("cannot name the image {image}: digest {digest:?}, version {version:?}");
    }
    Ok((digest, version))
}

fn file_name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

impl Runtime for Vllm {
    fn name(&self) -> &'static str {
        "vLLM"
    }

    fn vram_is_sampled(&self) -> bool {
        false
    }

    /// As recorded: the sandbox and the serve flags, with every host path left out.
    fn flags(&self) -> Vec<String> {
        let mut f: Vec<String> = ["docker run", "--network=none", "--gpus device=<card>", "--shm-size 8g", "-v <model>:ro"].map(String::from).to_vec();
        if self.tokenizer.is_some() {
            f.push("-v <tokenizer>:ro".into());
        }
        f.push("vllm serve".into());
        f.extend(self.serve_args().into_iter().skip(1).filter(|a| a != "/tokenizer"));
        f.push("/v1/completions temperature=0 stream=true; rates from /metrics".into());
        f
    }

    fn run(&mut self, req: &Request, _prompt_tokens: usize) -> anyhow::Result<Outcome> {
        if !self.started {
            self.start()?;
        }
        let body = serde_json::json!({"model": SERVED, "prompt": req.prompt, "max_tokens": req.max_tokens, "ignore_eos": req.ignore_eos});
        let mut child = Command::new("docker")
            .args(["exec", "-i", &self.name, "python3", "/bp/client.py", "run"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("docker exec")?;
        child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?.write_all(body.to_string().as_bytes())?;
        let o = child.wait_with_output()?;
        let stdout = String::from_utf8_lossy(&o.stdout);
        let Some(line) = stdout.lines().rev().find(|l| l.starts_with('{')) else {
            bail!("the client printed no result (exit {:?}): {}", o.status.code(), String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or(""));
        };
        let v: serde_json::Value = serde_json::from_str(line)?;
        if let Some(code) = v["http_status"].as_i64() {
            return Ok(Outcome {
                output: String::new(),
                status: "refused",
                exit_code: Some(code as i32),
                error: v["error"].as_str().map(|e| e.lines().next().unwrap_or("").to_string()),
                timings: None,
                runtime_prompt_tokens: None,
                experts: None,
            });
        }
        let f = |k: &str| v[k].as_f64().ok_or_else(|| anyhow!("the client's result has no {k}"));
        let s = |k: &str| v[k].as_str().ok_or_else(|| anyhow!("the client's result has no {k}"));
        let (timings, prompt) = timings_from_metrics(s("metrics_before")?, s("metrics_after")?, f("ttft_s")?, f("e2e_s")?)?;
        let usage_prompt = v.pointer("/usage/prompt_tokens").and_then(|x| x.as_u64()).map(|x| x as usize);
        if usage_prompt.is_some_and(|u| u != prompt) {
            bail!("vLLM's usage says {usage_prompt:?} prompt tokens but its counters moved by {prompt}");
        }
        Ok(Outcome { output: s("output")?.to_string(), status: "ok", exit_code: None, error: None, timings: Some(timings), runtime_prompt_tokens: Some(prompt), experts: None })
    }
}

/// Prometheus text → the sum of each series over its label sets.
pub fn parse_metrics(text: &str) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let name_end = line.find(['{', ' ']).unwrap_or(line.len());
        let Some(value) = line.rsplit(' ').next().and_then(|x| x.parse::<f64>().ok()) else { continue };
        *m.entry(line[..name_end].to_string()).or_insert(0.0) += value;
    }
    m
}

/// vLLM's account of one request: the change in its counters from `before` to `after`.
/// Decode: the tokens after the first (which the prefill produces) over the time from the first
/// token to the last, which is what vLLM's request_decode_time measures.
pub fn timings_from_metrics(before: &str, after: &str, ttft_s: f64, e2e_s: f64) -> anyhow::Result<(Timings, usize)> {
    let (b, a) = (parse_metrics(before), parse_metrics(after));
    let d = |k: &str| -> anyhow::Result<f64> {
        let (x, y) = (b.get(k).copied().unwrap_or(0.0), a.get(k).ok_or_else(|| anyhow!("vLLM's metrics have no {k}"))?);
        Ok(y - x)
    };
    let requests = d("vllm:request_prefill_time_seconds_count")?;
    if requests != 1.0 {
        bail!("vLLM's request count moved by {requests}, not 1: the counters are not this request's alone");
    }
    let (prefill_s, decode_s) = (d("vllm:request_prefill_time_seconds_sum")?, d("vllm:request_decode_time_seconds_sum")?);
    let (prompt, generated) = (d("vllm:prompt_tokens_total")? as usize, d("vllm:generation_tokens_total")? as usize);
    let t = Timings {
        load_s: None,
        ttft_s,
        e2e_s,
        prompt_tokens_per_s: (prefill_s > 0.0).then(|| prompt as f64 / prefill_s),
        decode_tokens_per_s: if decode_s > 0.0 { generated.saturating_sub(1) as f64 / decode_s } else { 0.0 },
        generated_tokens: generated,
        source: "vllm metrics".into(),
    };
    Ok((t, prompt))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(model: &str, tokenizer: Option<&str>) -> Vllm {
        Vllm::new(
            "vllm/vllm-openai@sha256:e4f8".into(), model.into(), tokenizer.map(PathBuf::from), 1, 4096,
            vec!["--gpu-memory-utilization".into(), "0.8".into()], "bp-vllm-1".into(), "/l/v.log".into(), "/scratch/bp".into(),
        )
    }

    #[test]
    fn the_container_has_no_network_and_publishes_no_port() {
        let a = v("/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok")).docker_args();
        assert!(a.iter().any(|x| x == "--network=none"), "{a:?}");
        for bad in ["-p", "--publish", "-P", "--publish-all", "--network=host", "--net=host", "--privileged"] {
            assert!(!a.iter().any(|x| x == bad || x.starts_with(&format!("{bad}="))), "{bad} in {a:?}");
        }
        let host = a.iter().position(|x| x == "--host").map(|i| a[i + 1].as_str());
        assert_eq!(host, Some("127.0.0.1"));
    }

    #[test]
    fn every_mount_is_read_only_and_the_gpu_is_the_one_asked_for() {
        let a = v("/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok")).docker_args();
        let mounts: Vec<&String> = a.iter().enumerate().filter(|(i, _)| *i > 0 && a[i - 1] == "-v").map(|(_, m)| m).collect();
        assert_eq!(mounts.len(), 3, "{a:?}");
        assert!(mounts.iter().all(|m| m.ends_with(":ro")), "{mounts:?}");
        let gpus = a.iter().position(|x| x == "--gpus").map(|i| a[i + 1].as_str());
        assert_eq!(gpus, Some("device=1"));
    }

    #[test]
    fn a_gguf_is_served_from_its_mount_with_its_tokenizer_and_a_directory_without() {
        let g = v("/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok")).serve_args();
        assert_eq!(g[0], "/model/Qwen3-0.6B-Q8_0.gguf");
        assert!(g.windows(2).any(|w| w == ["--tokenizer", "/tokenizer"]), "{g:?}");
        let d = v("/w/Qwen3-0.6B-W8A8-INT8", None).serve_args();
        assert_eq!(d[0], "/model");
        assert!(!d.iter().any(|x| x == "--tokenizer"), "{d:?}");
    }

    #[test]
    fn it_serves_one_stream_without_a_prefix_cache_and_keeps_the_extra_flags_last() {
        let s = v("/w/m.gguf", Some("/deps/tok")).serve_args();
        assert!(s.iter().any(|x| x == "--no-enable-prefix-caching"), "{s:?}");
        assert!(s.windows(2).any(|w| w == ["--max-num-seqs", "1"]), "{s:?}");
        assert!(s.windows(2).any(|w| w == ["--max-model-len", "4096"]), "{s:?}");
        assert_eq!(&s[s.len() - 2..], ["--gpu-memory-utilization", "0.8"]);
    }

    #[test]
    fn the_recorded_flags_carry_no_host_path() {
        let r = v("/w/secret-dir/Qwen3-0.6B-Q8_0.gguf", Some("/deps/private/tok"));
        let f = r.flags().join(" ");
        assert!(f.contains("--network=none"), "{f}");
        for p in ["/w/", "secret-dir", "/deps/", "private", "/scratch/"] {
            assert!(!f.contains(p), "{p} in {f}");
        }
    }

    const BEFORE: &str = "# HELP x\n\
vllm:request_prefill_time_seconds_sum{engine=\"0\",model_name=\"m\"} 1.5\n\
vllm:request_prefill_time_seconds_count{engine=\"0\",model_name=\"m\"} 3.0\n\
vllm:request_decode_time_seconds_sum{engine=\"0\",model_name=\"m\"} 10.0\n\
vllm:prompt_tokens_total{engine=\"0\",model_name=\"m\"} 900.0\n\
vllm:generation_tokens_total{engine=\"0\",model_name=\"m\"} 300.0\n";

    fn after(prefill_count: f64) -> String {
        format!(
            "vllm:request_prefill_time_seconds_sum{{engine=\"0\",model_name=\"m\"}} 1.75\n\
vllm:request_prefill_time_seconds_count{{engine=\"0\",model_name=\"m\"}} {prefill_count}\n\
vllm:request_decode_time_seconds_sum{{engine=\"0\",model_name=\"m\"}} 12.0\n\
vllm:prompt_tokens_total{{engine=\"0\",model_name=\"m\"}} 1900.0\n\
vllm:generation_tokens_total{{engine=\"0\",model_name=\"m\"}} 557.0\n"
        )
    }

    #[test]
    fn series_are_summed_over_their_label_sets_and_comments_skipped() {
        let m = parse_metrics("# TYPE a counter\na_total{x=\"1\"} 2.0\na_total{x=\"2\"} 3.5\nb 7\n");
        assert_eq!(m.get("a_total"), Some(&5.5));
        assert_eq!(m.get("b"), Some(&7.0));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn the_rates_are_the_servers_own_change_across_one_request() {
        let (t, prompt) = timings_from_metrics(BEFORE, &after(4.0), 0.3, 2.4).unwrap();
        // 1000 prompt tokens in 0.25 s; 257 tokens, the first from the prefill, the other 256 in 2.0 s.
        assert_eq!(prompt, 1000);
        assert_eq!(t.prompt_tokens_per_s, Some(4000.0));
        assert_eq!(t.decode_tokens_per_s, 128.0);
        assert_eq!(t.generated_tokens, 257);
        assert_eq!((t.ttft_s, t.e2e_s, t.load_s), (0.3, 2.4, None));
        assert_eq!(t.source, "vllm metrics");
    }

    #[test]
    fn a_change_of_other_than_one_request_refuses_the_timing() {
        assert!(timings_from_metrics(BEFORE, &after(3.0), 0.3, 2.4).is_err(), "not booked yet");
        assert!(timings_from_metrics(BEFORE, &after(5.0), 0.3, 2.4).is_err(), "someone else's request");
    }
}
