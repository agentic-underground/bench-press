//! A served runtime, run the only way a rival runs here: a Docker container with `--network=none`,
//! the weights mounted read-only, one GPU, no published port. vLLM, SGLang, mistral.rs, Ollama and
//! llama-server each supply only their serve command, health path and API.
//!
//! The timing client (`client.py`, embedded in this binary) runs in a SIDECAR container that joins
//! the server container's network namespace (`--network=container:<server>`): that namespace holds
//! only loopback, so nothing gains a network, and one client times every engine the same way. Its
//! clock starts at the request, inside the sandbox, so starting the sidecar is not timed.
//!
//! The rates are the engine's own account where it gives one, as lemur's trace and llama-server's
//! timings are: vLLM's /metrics counters across the request (a change of anything but one request
//! refuses the timing), llama-server's and Ollama's final event. SGLang and mistral.rs give none,
//! so theirs come from the client's stream: prompt tokens over time to first text, and the tokens
//! after the first over first-to-last text. Every record also carries that client-stream decode
//! rate, so the two accounts can be compared wherever both exist.

use crate::runtime::{Outcome, Request, Runtime};
use crate::timing::Timings;
use anyhow::{anyhow, bail, Context};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const CLIENT: &str = include_str!("client.py");
/// The name the model is served under: the record names the model by its file, not by this.
const SERVED: &str = "m";
/// The sidecar's image: on hand, Python only.
pub const CLIENT_IMAGE: &str = "python:3.12-slim";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Engine {
    Vllm,
    Sglang,
    MistralRs,
    Ollama,
    LlamaServer,
}

impl Engine {
    /// The runtime's record name, as the chart and board know it.
    pub fn record_name(self) -> &'static str {
        match self {
            Engine::Vllm => "vllm",
            Engine::Sglang => "sglang",
            Engine::MistralRs => "mistral.rs",
            Engine::Ollama => "ollama",
            Engine::LlamaServer => "llama.cpp",
        }
    }
    fn api(self) -> &'static str {
        match self {
            Engine::Vllm | Engine::Sglang | Engine::MistralRs => "openai",
            Engine::Ollama => "ollama",
            Engine::LlamaServer => "llama",
        }
    }
    fn health(self) -> &'static str {
        match self {
            Engine::Ollama => "/",
            // The OpenAI model list: answered once the model is loaded, by every OpenAI-style server.
            Engine::MistralRs => "/v1/models",
            _ => "/health",
        }
    }
}

pub struct Served {
    pub engine: Engine,
    /// The image, pinned by digest. For llama-server: a base image its host build runs in.
    pub image: String,
    pub model: PathBuf,
    /// The tokenizer directory a GGUF is served with, where the engine takes one.
    pub tokenizer: Option<PathBuf>,
    /// llama-server only: the host build directory, mounted read-only at /rt.
    pub build_dir: Option<PathBuf>,
    /// Extra host library files or directories mounted read-only and put on LD_LIBRARY_PATH.
    pub libs: Vec<PathBuf>,
    /// The GPU by host index; None: no GPU at all (llama-server on the CPU).
    pub card: Option<u32>,
    pub ctx: usize,
    pub extra: Vec<String>,
    /// The container's name; also where its log goes on drop.
    pub name: String,
    pub log: PathBuf,
    /// A host directory for the client script and Ollama's Modelfile, mounted read-only.
    pub scratch: PathBuf,
    started: bool,
}

impl Served {
    #[allow(clippy::too_many_arguments)]
    pub fn new(engine: Engine, image: String, model: PathBuf, tokenizer: Option<PathBuf>, card: Option<u32>, ctx: usize, extra: Vec<String>, name: String, log: PathBuf, scratch: PathBuf) -> Self {
        Served { engine, image, model, tokenizer, build_dir: None, libs: vec![], card, ctx, extra, name, log, scratch, started: false }
    }

    fn is_gguf(&self) -> bool {
        self.model.extension().is_some_and(|e| e == "gguf")
    }

    /// A GGUF file is mounted under /model by its own name; a model directory is mounted as /model.
    fn model_in_container(&self) -> String {
        if self.is_gguf() {
            format!("/model/{}", file_name(&self.model))
        } else {
            "/model".into()
        }
    }

    fn lib_mounts(&self) -> Vec<(String, String)> {
        self.libs.iter().enumerate().map(|(i, p)| {
            let inside = if p.is_dir() { format!("/libs{i}") } else { format!("/libs{i}/{}", file_name(p)) };
            (p.display().to_string(), inside)
        }).collect()
    }

    fn ld_library_path(&self) -> Option<String> {
        let mut dirs: Vec<String> = self.build_dir.iter().map(|_| "/rt".to_string()).collect();
        dirs.extend((0..self.libs.len()).map(|i| format!("/libs{i}")));
        (!dirs.is_empty()).then(|| dirs.join(":"))
    }

    /// The entrypoint and the engine's own arguments: single-stream, greedy, no prefix cache.
    pub fn serve_command(&self) -> (String, Vec<String>) {
        let m = self.model_in_container();
        let ctx = self.ctx.to_string();
        let tok = self.tokenizer.is_some();
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
        let (entry, mut a) = match self.engine {
            Engine::Vllm => {
                let mut a = s(&["serve", &m]);
                if tok {
                    a.extend(s(&["--tokenizer", "/tokenizer"]));
                }
                a.extend(s(&["--host", "127.0.0.1", "--port", "8000", "--served-model-name", SERVED, "--max-model-len", &ctx,
                    "--max-num-seqs", "1", "--no-enable-prefix-caching", "--generation-config", "vllm"]));
                ("vllm".to_string(), a)
            }
            Engine::Sglang => {
                let mut a = s(&["-m", "sglang.launch_server", "--model-path", &m]);
                if tok {
                    a.extend(s(&["--tokenizer-path", "/tokenizer"]));
                }
                a.extend(s(&["--host", "127.0.0.1", "--port", "8000", "--served-model-name", SERVED, "--context-length", &ctx,
                    "--max-running-requests", "1", "--disable-radix-cache"]));
                ("python3".to_string(), a)
            }
            Engine::MistralRs => {
                // mistral.rs 0.9: `mistralrs serve`; -m a directory, -f the GGUF in it by name,
                // -t a tokenizer.json FILE. No Hugging Face token, no UI, no prefix cache.
                let mut a = s(&["serve", "--host", "127.0.0.1", "--port", "8000", "--max-seqs", "1", "--prefix-cache-n", "0", "--no-ui",
                    "--token-source", "none", "--max-model-len", &ctx, "-m", "/model"]);
                if self.is_gguf() {
                    a.extend(s(&["-f", &file_name(&self.model)]));
                    if tok {
                        a.extend(s(&["-t", "/tokenizer/tokenizer.json"]));
                    }
                }
                ("mistralrs".to_string(), a)
            }
            Engine::Ollama => ("/bin/ollama".to_string(), s(&["serve"])),
            Engine::LlamaServer => (
                "/rt/llama-server".to_string(),
                s(&["-m", &m, "-c", &ctx, "-np", "1", "-ngl", if self.card.is_some() { "999" } else { "0" }, "--host", "127.0.0.1", "--port", "8000"]),
            ),
        };
        a.extend(self.extra.iter().cloned());
        (entry, a)
    }

    fn env(&self) -> Vec<(String, String)> {
        let mut e: Vec<(String, String)> = [("HF_HUB_OFFLINE", "1"), ("VLLM_NO_USAGE_STATS", "1"), ("DO_NOT_TRACK", "1")]
            .iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        if self.engine == Engine::Ollama {
            for (k, v) in [("OLLAMA_HOST", "127.0.0.1:8000"), ("OLLAMA_MODELS", "/work/models"), ("OLLAMA_NUM_PARALLEL", "1"),
                ("OLLAMA_KEEP_ALIVE", "-1"), ("OLLAMA_CONTEXT_LENGTH", &self.ctx.to_string())] {
                e.push((k.into(), v.into()));
            }
        }
        if let Some(p) = self.ld_library_path() {
            e.push(("LD_LIBRARY_PATH".into(), p));
        }
        e
    }

    fn client_dir(&self) -> PathBuf {
        self.scratch.join(format!("{}-client", self.name))
    }

    /// `docker run`'s arguments. They hold host paths (the mounts), so the record gets `flags()`.
    pub fn docker_args(&self) -> Vec<String> {
        let mut a: Vec<String> = ["run", "-d", "--name", &self.name, "--network=none", "--shm-size", "8g"].map(String::from).to_vec();
        if let Some(c) = self.card {
            a.extend(["--gpus".into(), format!("device={c}")]);
        }
        for (k, v) in self.env() {
            a.extend(["-e".into(), format!("{k}={v}")]);
        }
        a.extend(["-v".into(), format!("{}:{}:ro", self.model.display(), self.model_in_container())]);
        if let Some(t) = &self.tokenizer {
            a.extend(["-v".into(), format!("{}:/tokenizer:ro", t.display())]);
        }
        if let Some(b) = &self.build_dir {
            a.extend(["-v".into(), format!("{}:/rt:ro", b.display())]);
        }
        for (host, inside) in self.lib_mounts() {
            a.extend(["-v".into(), format!("{host}:{inside}:ro")]);
        }
        a.extend(["-v".into(), format!("{}:/bp:ro", self.client_dir().display())]);
        if self.engine == Engine::Ollama {
            a.extend(["--tmpfs".into(), "/work:size=8g".into()]);
        }
        let (entry, args) = self.serve_command();
        a.extend(["--entrypoint".into(), entry, self.image.clone()]);
        a.extend(args);
        a
    }

    /// The sidecar: the client in its own container, on the server's namespace (loopback only).
    pub fn sidecar_args(&self, client_args: &[&str]) -> Vec<String> {
        let mut a: Vec<String> = ["run", "--rm", "-i", &format!("--network=container:{}", self.name)].map(String::from).to_vec();
        a.extend(["-v".into(), format!("{}:/bp:ro", self.client_dir().display()), CLIENT_IMAGE.into(), "python3".into(), "/bp/client.py".into()]);
        a.extend(client_args.iter().map(|s| s.to_string()));
        a
    }

    fn docker(&self, args: &[String]) -> anyhow::Result<std::process::Output> {
        Command::new("docker").args(args).stdin(Stdio::null()).output().with_context(|| format!("docker {}", args.first().map_or("", |s| s.as_str())))
    }

    fn running(&self) -> bool {
        self.docker(&["inspect".into(), "-f".into(), "{{.State.Running}}".into(), self.name.clone()])
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "true")
    }

    fn save_log(&self) {
        if let (Some(d), Ok(o)) = (self.log.parent(), self.docker(&["logs".into(), self.name.clone()])) {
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
        if self.engine == Engine::Ollama {
            // Raw prompts (the harness templates them); the context the task was sized to.
            std::fs::write(dir.join("Modelfile"), format!("FROM {}\nPARAMETER num_ctx {}\n", self.model_in_container(), self.ctx))?;
        }
        let _ = self.docker(&["rm".into(), "-f".into(), self.name.clone()]);
        let o = self.docker(&self.docker_args())?;
        if !o.status.success() {
            bail!("docker run failed: {}", String::from_utf8_lossy(&o.stderr).trim());
        }
        self.started = true;
        let deadline = Instant::now() + Duration::from_secs(1200);
        let health = self.sidecar_args(&["health", self.engine.health()]);
        loop {
            if !self.running() {
                self.save_log();
                bail!("the {} container stopped while loading; its log is at {}", self.engine.record_name(), self.log.display());
            }
            if self.docker(&health)?.status.success() {
                break;
            }
            if Instant::now() > deadline {
                self.save_log();
                bail!("{} did not become healthy in 1200 s; its log is at {}", self.engine.record_name(), self.log.display());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        if self.engine == Engine::Ollama {
            let o = self.docker(&["exec".into(), self.name.clone(), "/bin/ollama".into(), "create".into(), SERVED.into(), "-f".into(), "/bp/Modelfile".into()])?;
            if !o.status.success() {
                self.save_log();
                bail!("ollama create failed: {}", String::from_utf8_lossy(&o.stderr).trim());
            }
        }
        Ok(())
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        if self.started {
            self.save_log();
            let _ = self.docker(&["rm".into(), "-f".into(), self.name.clone()]);
        }
    }
}

impl Runtime for Served {
    fn name(&self) -> &'static str {
        self.engine.record_name()
    }

    fn vram_is_sampled(&self) -> bool {
        false
    }

    /// As recorded: the sandbox and the serve command, with every host path left out.
    fn flags(&self) -> Vec<String> {
        let gpu = if self.card.is_some() { "--gpus device=<card>" } else { "no GPU" };
        let mut f: Vec<String> = ["docker run", "--network=none", gpu, "-v <model>:ro"].map(String::from).to_vec();
        if self.tokenizer.is_some() {
            f.push("-v <tokenizer>:ro".into());
        }
        if self.build_dir.is_some() {
            f.push("-v <build>:ro".into());
        }
        let (entry, args) = self.serve_command();
        f.push(entry);
        f.extend(args.into_iter().filter(|a| a != "/tokenizer"));
        f.push(format!("client: {} api, sidecar on the server's loopback; rates: {}", self.engine.api(), self.source()));
        f
    }

    fn run(&mut self, req: &Request, _prompt_tokens: usize) -> anyhow::Result<Outcome> {
        if !self.started {
            self.start()?;
        }
        let body = request_body(self.engine, req);
        let mut child = Command::new("docker").args(self.sidecar_args(&["run"])).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().context("docker run (client)")?;
        child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?.write_all(body.to_string().as_bytes())?;
        let o = child.wait_with_output()?;
        let stdout = String::from_utf8_lossy(&o.stdout);
        let Some(line) = stdout.lines().rev().find(|l| l.starts_with('{')) else {
            bail!("the client printed no result (exit {:?}): {}", o.status.code(), String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or(""));
        };
        let v: serde_json::Value = serde_json::from_str(line)?;
        if let Some(code) = v["http_status"].as_i64() {
            return Ok(Outcome {
                output: String::new(), status: "refused", exit_code: Some(code as i32),
                error: v["error"].as_str().map(|e| e.lines().next().unwrap_or("").to_string()),
                timings: None, runtime_prompt_tokens: None, experts: None,
            });
        }
        let (timings, prompt) = timings_of(self.engine, &v)?;
        Ok(Outcome { output: v["output"].as_str().unwrap_or("").to_string(), status: "ok", exit_code: None, error: None, timings: Some(timings), runtime_prompt_tokens: Some(prompt), experts: None })
    }
}

impl Served {
    fn source(&self) -> &'static str {
        match self.engine {
            Engine::Vllm => "vllm metrics",
            Engine::LlamaServer => "llama-server timings",
            Engine::Ollama => "ollama durations",
            Engine::Sglang | Engine::MistralRs => "client stream",
        }
    }
}

/// What the client is sent. mistral.rs serves the model under a name of its own choosing and has no
/// flag to set one, so it is sent an empty name, which the client resolves from /v1/models.
pub fn request_body(engine: Engine, req: &Request) -> serde_json::Value {
    let model = if engine == Engine::MistralRs { "" } else { SERVED };
    serde_json::json!({"api": engine.api(), "model": model, "prompt": req.prompt, "max_tokens": req.max_tokens,
        "ignore_eos": req.ignore_eos, "metrics": engine == Engine::Vllm})
}

/// The client's own stream account: (prompt tok/s, decode tok/s) from its times and a token count.
pub fn client_rates(prompt: usize, generated: usize, ttft_s: f64, last_s: f64) -> (Option<f64>, Option<f64>) {
    let p = (ttft_s > 0.0).then(|| prompt as f64 / ttft_s);
    let d = (generated > 1 && last_s > ttft_s).then(|| (generated - 1) as f64 / (last_s - ttft_s));
    (p, d)
}

/// One run's timings from the client's result, by the engine's own account where it has one.
pub fn timings_of(engine: Engine, v: &serde_json::Value) -> anyhow::Result<(Timings, usize)> {
    let f = |k: &str| v[k].as_f64().ok_or_else(|| anyhow!("the client's result has no {k}"));
    let (ttft, last, e2e) = (f("ttft_s")?, f("last_s")?, f("e2e_s")?);
    let u = |p: &str| v.pointer(p).and_then(|x| x.as_u64()).map(|x| x as usize);
    let (mut t, prompt) = match engine {
        Engine::Vllm => {
            let s = |k: &str| v[k].as_str().ok_or_else(|| anyhow!("the client's result has no {k}"));
            let (t, prompt) = timings_from_metrics(s("metrics_before")?, s("metrics_after")?, ttft, e2e)?;
            if u("/usage/prompt_tokens").is_some_and(|x| x != prompt) {
                bail!("vLLM's usage and its counters disagree on the prompt tokens");
            }
            (t, prompt)
        }
        Engine::LlamaServer => {
            let fin = v.get("final").filter(|x| !x.is_null()).ok_or_else(|| anyhow!("llama-server's stream ended without a final event"))?;
            let t = crate::timing::from_llama_final(fin, ttft, e2e)?;
            let prompt = fin.pointer("/timings/prompt_n").and_then(|x| x.as_u64()).ok_or_else(|| anyhow!("no prompt_n"))? as usize;
            (t, prompt)
        }
        Engine::Ollama => {
            let fin = v.get("final").filter(|x| !x.is_null()).ok_or_else(|| anyhow!("Ollama's stream ended without its final event"))?;
            let n = |k: &str| fin[k].as_f64().ok_or_else(|| anyhow!("Ollama's final event has no {k}"));
            let (pc, pd, ec, ed) = (n("prompt_eval_count")?, n("prompt_eval_duration")?, n("eval_count")?, n("eval_duration")?);
            let t = Timings {
                load_s: None, ttft_s: ttft, e2e_s: e2e,
                prompt_tokens_per_s: (pd > 0.0).then(|| pc / (pd / 1e9)),
                decode_tokens_per_s: if ed > 0.0 { ec / (ed / 1e9) } else { 0.0 },
                generated_tokens: ec as usize, source: "ollama durations".into(), client_decode_tokens_per_s: None,
            };
            (t, pc as usize)
        }
        Engine::Sglang | Engine::MistralRs => {
            let prompt = u("/usage/prompt_tokens").ok_or_else(|| anyhow!("no usage.prompt_tokens"))?;
            let generated = u("/usage/completion_tokens").ok_or_else(|| anyhow!("no usage.completion_tokens"))?;
            let (p, d) = client_rates(prompt, generated, ttft, last);
            let t = Timings {
                load_s: None, ttft_s: ttft, e2e_s: e2e, prompt_tokens_per_s: p, decode_tokens_per_s: d.unwrap_or(0.0),
                generated_tokens: generated, source: "client stream".into(), client_decode_tokens_per_s: None,
            };
            (t, prompt)
        }
    };
    t.client_decode_tokens_per_s = client_rates(prompt, t.generated_tokens, ttft, last).1;
    Ok((t, prompt))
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
        client_decode_tokens_per_s: None,
    };
    Ok((t, prompt))
}

/// An image's digest, for the record, and its runtime version as the image itself reports it.
/// `card`: mistral.rs will not start, even for --version, without the driver library a GPU brings.
pub fn image_identity(engine: Engine, image: &str, card: u32) -> anyhow::Result<(String, String)> {
    let o = Command::new("docker").args(["image", "inspect", "-f", "{{index .RepoDigests 0}}|{{.Id}}", image]).stdin(Stdio::null()).output().context("docker image inspect")?;
    if !o.status.success() {
        bail!("no image {image} here: {}", String::from_utf8_lossy(&o.stderr).trim());
    }
    let text = String::from_utf8_lossy(&o.stdout).trim().to_string();
    // A pulled image has a repo digest; a locally built one only its id.
    let digest = text.split('|').map(|s| s.rsplit('@').next().unwrap_or("")).find(|s| s.starts_with("sha256:")).unwrap_or("").to_string();
    let probe: Option<(&str, Vec<&str>)> = match engine {
        Engine::Vllm => Some(("python3", vec!["-c", "import vllm; print('vllm', vllm.__version__)"])),
        Engine::Sglang => Some(("python3", vec!["-c", "import sglang; print('sglang', sglang.__version__)"])),
        Engine::MistralRs => Some(("mistralrs", vec!["--version"])),
        Engine::Ollama => Some(("/bin/ollama", vec!["--version"])),
        Engine::LlamaServer => None,
    };
    let version = match probe {
        Some((entry, args)) => {
            let mut run: Vec<String> = ["run", "--rm", "--network=none"].map(String::from).to_vec();
            if engine == Engine::MistralRs {
                run.extend(["--gpus".into(), format!("device={card}")]);
            }
            run.extend(["--entrypoint".into(), entry.into(), image.into()]);
            let o = Command::new("docker").args(&run).args(&args).stdin(Stdio::null()).output().context("docker run (version)")?;
            let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            s.lines().map(str::trim).find(|l| !l.is_empty() && !l.contains("WARN") && !l.contains("INFO")).unwrap_or("").to_string()
        }
        None => String::new(),
    };
    if !digest.starts_with("sha256:") {
        bail!("cannot name the image {image}: no digest in {text:?}");
    }
    Ok((digest, version))
}

fn file_name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served(engine: Engine, model: &str, tokenizer: Option<&str>) -> Served {
        Served::new(
            engine, "img@sha256:e4f8".into(), model.into(), tokenizer.map(PathBuf::from), Some(1), 4096,
            vec!["--gpu-memory-utilization".into(), "0.8".into()], "bp-1".into(), "/l/v.log".into(), "/scratch/bp".into(),
        )
    }
    fn v(model: &str, tokenizer: Option<&str>) -> Served {
        served(Engine::Vllm, model, tokenizer)
    }
    const ALL: [Engine; 5] = [Engine::Vllm, Engine::Sglang, Engine::MistralRs, Engine::Ollama, Engine::LlamaServer];

    #[test]
    fn every_engine_records_under_a_name_the_chart_and_board_know() {
        for e in ALL {
            assert!(crate::chart::FIELD.iter().any(|(n, _)| *n == e.record_name()), "{e:?} records as {:?}", e.record_name());
        }
    }

    #[test]
    fn no_engine_gets_a_network_or_a_published_port() {
        for e in ALL {
            let a = served(e, "/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok")).docker_args();
            assert!(a.iter().any(|x| x == "--network=none"), "{e:?}: {a:?}");
            for bad in ["-p", "--publish", "-P", "--publish-all", "--network=host", "--net=host", "--privileged"] {
                assert!(!a.iter().any(|x| x == bad || x.starts_with(&format!("{bad}="))), "{e:?}: {bad} in {a:?}");
            }
            // Ollama listens where OLLAMA_HOST says; every other engine is told 127.0.0.1 itself.
            let local = a.windows(2).any(|w| w[0] == "--host" && w[1] == "127.0.0.1") || a.iter().any(|x| x == "OLLAMA_HOST=127.0.0.1:8000");
            assert!(local, "{e:?} does not listen on loopback: {a:?}");
        }
    }

    #[test]
    fn the_sidecar_joins_the_servers_namespace_and_nothing_else() {
        let s = v("/w/m.gguf", None).sidecar_args(&["run"]);
        let nets: Vec<&String> = s.iter().filter(|x| x.starts_with("--network")).collect();
        assert_eq!(nets, ["--network=container:bp-1"]);
        assert!(!s.iter().any(|x| x == "--gpus" || x == "-p" || x == "--publish"), "{s:?}");
        let mounts: Vec<&String> = s.iter().enumerate().filter(|(i, _)| *i > 0 && s[i - 1] == "-v").map(|(_, m)| m).collect();
        assert_eq!(mounts.len(), 1);
        assert!(mounts[0].ends_with(":/bp:ro"));
    }

    #[test]
    fn every_mount_is_read_only_and_the_gpu_is_the_one_asked_for() {
        let mut s = served(Engine::LlamaServer, "/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok"));
        s.build_dir = Some("/h/llama".into());
        s.libs = vec!["/usr/lib/libgomp.so.1".into()];
        let a = s.docker_args();
        let mounts: Vec<&String> = a.iter().enumerate().filter(|(i, _)| *i > 0 && a[i - 1] == "-v").map(|(_, m)| m).collect();
        assert_eq!(mounts.len(), 5, "{a:?}");
        assert!(mounts.iter().all(|m| m.ends_with(":ro")), "{mounts:?}");
        assert_eq!(a.windows(2).find(|w| w[0] == "--gpus").map(|w| w[1].as_str()), Some("device=1"));
        assert!(a.iter().any(|x| x == "LD_LIBRARY_PATH=/rt:/libs0"), "{a:?}");
        assert!(a.iter().any(|x| x == "/usr/lib/libgomp.so.1:/libs0/libgomp.so.1:ro"), "{a:?}");
    }

    #[test]
    fn a_gguf_is_served_from_its_mount_with_its_tokenizer_and_a_directory_without() {
        let (_, g) = v("/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok")).serve_command();
        assert_eq!(&g[..2], ["serve", "/model/Qwen3-0.6B-Q8_0.gguf"]);
        assert!(g.windows(2).any(|w| w == ["--tokenizer", "/tokenizer"]), "{g:?}");
        let (_, d) = v("/w/Qwen3-0.6B-W8A8-INT8", None).serve_command();
        assert_eq!(&d[..2], ["serve", "/model"]);
        assert!(!d.iter().any(|x| x == "--tokenizer"), "{d:?}");
    }

    #[test]
    fn mistral_rs_is_asked_for_the_model_by_the_name_it_serves_and_the_others_by_ours() {
        let req = Request { prompt: "p", max_tokens: 256, ignore_eos: true };
        // An empty name: the client asks /v1/models before the clock starts.
        assert_eq!(request_body(Engine::MistralRs, &req)["model"], "");
        assert_eq!(request_body(Engine::Vllm, &req)["model"], "m");
        assert_eq!(request_body(Engine::Vllm, &req)["metrics"], true);
        assert_eq!(request_body(Engine::MistralRs, &req)["metrics"], false);
        assert!(CLIENT.contains("/v1/models"), "the client resolves an empty name");
    }

    #[test]
    fn a_cpu_llama_server_gets_no_gpu_and_offloads_nothing() {
        let mut s = served(Engine::LlamaServer, "/w/Qwen3-0.6B-Q8_0.gguf", None);
        s.card = None;
        let a = s.docker_args();
        assert!(!a.iter().any(|x| x == "--gpus"), "{a:?}");
        assert!(a.windows(2).any(|w| w == ["-ngl", "0"]), "{a:?}");
        assert!(s.flags().iter().any(|f| f == "no GPU"), "{:?}", s.flags());
        let mut g = served(Engine::LlamaServer, "/w/Qwen3-0.6B-Q8_0.gguf", None);
        g.card = Some(0);
        assert!(g.docker_args().windows(2).any(|w| w == ["-ngl", "999"]), "the control: a GPU run offloads every layer");
    }

    #[test]
    fn mistral_rs_is_given_the_gguf_by_name_and_its_tokenizer_file() {
        let (entry, a) = served(Engine::MistralRs, "/w/Qwen3-0.6B-Q8_0.gguf", Some("/deps/tok")).serve_command();
        assert_eq!(entry, "mistralrs");
        assert_eq!(a[0], "serve");
        assert!(a.windows(2).any(|w| w == ["-m", "/model"]), "{a:?}");
        assert!(a.windows(2).any(|w| w == ["-f", "Qwen3-0.6B-Q8_0.gguf"]), "{a:?}");
        assert!(a.windows(2).any(|w| w == ["-t", "/tokenizer/tokenizer.json"]), "{a:?}");
        assert!(a.windows(2).any(|w| w == ["--token-source", "none"]), "{a:?}");
    }

    #[test]
    fn every_engine_serves_one_stream_and_keeps_the_extra_flags_last() {
        let one = |e: Engine, a: &[String]| match e {
            Engine::Vllm => a.windows(2).any(|w| w == ["--max-num-seqs", "1"]) && a.iter().any(|x| x == "--no-enable-prefix-caching"),
            Engine::Sglang => a.windows(2).any(|w| w == ["--max-running-requests", "1"]) && a.iter().any(|x| x == "--disable-radix-cache"),
            Engine::MistralRs => a.windows(2).any(|w| w == ["--max-seqs", "1"]) && a.windows(2).any(|w| w == ["--prefix-cache-n", "0"]),
            Engine::LlamaServer => a.windows(2).any(|w| w == ["-np", "1"]),
            Engine::Ollama => true,
        };
        for e in ALL {
            let s = served(e, "/w/m.gguf", Some("/deps/tok"));
            let (_, a) = s.serve_command();
            assert!(one(e, &a), "{e:?}: {a:?}");
            assert_eq!(&a[a.len() - 2..], ["--gpu-memory-utilization", "0.8"], "{e:?}");
        }
        assert!(served(Engine::Ollama, "/w/m.gguf", None).docker_args().iter().any(|x| x == "OLLAMA_NUM_PARALLEL=1"));
    }

    #[test]
    fn the_recorded_flags_carry_no_host_path() {
        for e in ALL {
            let mut r = served(e, "/w/secret-dir/Qwen3-0.6B-Q8_0.gguf", Some("/deps/private/tok"));
            r.build_dir = Some("/home/someone/llama".into());
            r.libs = vec!["/usr/lib/x86_64-linux-gnu/libgomp.so.1".into()];
            let f = r.flags().join(" ");
            assert!(f.contains("--network=none"), "{f}");
            for p in ["/w/", "secret-dir", "/deps/", "private", "/scratch/", "/home/", "x86_64-linux-gnu"] {
                assert!(!f.contains(p), "{e:?}: {p} in {f}");
            }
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

    #[test]
    fn the_client_stream_rate_counts_the_tokens_after_the_first() {
        // 256 tokens: the first at 0.5 s, the last at 3.05 s → 255 in 2.55 s = 100 tok/s.
        let (p, d) = client_rates(512, 256, 0.5, 3.05);
        assert_eq!(p, Some(1024.0));
        assert!((d.unwrap() - 100.0).abs() < 1e-9, "{d:?}");
        assert_eq!(client_rates(512, 1, 0.5, 0.5).1, None, "one token has no decode rate");
    }

    #[test]
    fn ollamas_durations_are_its_own_account_and_the_client_rate_rides_along() {
        let v = serde_json::json!({"output": "x", "ttft_s": 0.2, "last_s": 2.75, "e2e_s": 2.8, "chunks": 256,
            "final": {"done": true, "prompt_eval_count": 512, "prompt_eval_duration": 128_000_000u64, "eval_count": 256, "eval_duration": 2_560_000_000u64}});
        let (t, prompt) = timings_of(Engine::Ollama, &v).unwrap();
        assert_eq!(prompt, 512);
        assert_eq!(t.prompt_tokens_per_s, Some(4000.0));
        assert_eq!(t.decode_tokens_per_s, 100.0);
        assert_eq!(t.generated_tokens, 256);
        assert_eq!(t.source, "ollama durations");
        assert!((t.client_decode_tokens_per_s.unwrap() - 100.0).abs() < 1e-9, "{:?}", t.client_decode_tokens_per_s);
    }

    #[test]
    fn an_engine_without_its_own_account_is_timed_by_the_client_stream() {
        let v = serde_json::json!({"output": "x", "ttft_s": 0.25, "last_s": 2.8, "e2e_s": 2.85, "chunks": 256,
            "usage": {"prompt_tokens": 512, "completion_tokens": 256}});
        let (t, prompt) = timings_of(Engine::Sglang, &v).unwrap();
        assert_eq!(prompt, 512);
        assert_eq!(t.prompt_tokens_per_s, Some(2048.0));
        assert!((t.decode_tokens_per_s - 100.0).abs() < 1e-9);
        assert_eq!(t.source, "client stream");
        assert!(timings_of(Engine::MistralRs, &serde_json::json!({"ttft_s": 0.1, "last_s": 1.0, "e2e_s": 1.0})).is_err(), "no usage, no timing");
        let half = serde_json::json!({"ttft_s": 0.1, "last_s": 1.0, "e2e_s": 1.0, "usage": {"prompt_tokens": 512}});
        assert!(timings_of(Engine::MistralRs, &half).is_err(), "no generated count, no decode rate");
    }
}
