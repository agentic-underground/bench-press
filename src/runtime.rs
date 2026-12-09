//! Runtime adapters. Every runtime is fed the same templated prompt bytes, greedy, and asked for
//! the same token budget; each reports its own witnessed timings (see timing.rs).
//!
//! Matches lemur's bench/headtohead.py: lemur `run --raw --prompt` with `--vram 0` on CPU or all
//! layers on GPU; llama-server `/completion` with temperature 0, top_k 1, cache_prompt false,
//! `-ngl 0|999`, `-np 1`.

use crate::timing::{self, Timings};
use anyhow::{anyhow, bail, Context};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Linux caps one argv string at 32 pages (MAX_ARG_STRLEN = 128 KiB).
pub const MAX_ARG_STRLEN: usize = 128 * 1024;

pub struct Request<'a> {
    pub prompt: &'a str,
    pub max_tokens: usize,
    /// Generate all `max_tokens`, past the end-of-sequence token: a decode measurement needs a
    /// fixed, long generation, not the ~10 tokens a RULER answer takes.
    pub ignore_eos: bool,
}

/// lemur's generation arguments for `req`.
pub fn lemur_gen_args(req: &Request) -> Vec<String> {
    let mut a = vec!["--max-tokens".to_string(), req.max_tokens.to_string()];
    if req.ignore_eos {
        a.push("--ignore-eos".into());
    }
    a
}

/// llama-server's /completion body for `req`: greedy, no prompt cache, streamed.
pub fn llama_body(req: &Request) -> serde_json::Value {
    let mut b = serde_json::json!({
        "prompt": req.prompt, "n_predict": req.max_tokens, "temperature": 0, "top_k": 1,
        "cache_prompt": false, "stream": true,
    });
    if req.ignore_eos {
        b["ignore_eos"] = serde_json::json!(true);
    }
    b
}

pub struct Outcome {
    pub output: String,
    /// ok | refused | failed
    pub status: &'static str,
    pub exit_code: Option<i32>,
    pub error: Option<String>,
    pub timings: Option<Timings>,
    pub runtime_prompt_tokens: Option<usize>,
    /// lemur's VRAM expert cache over the run (prefill and decode together), from its own line.
    pub experts: Option<ExpertUse>,
}

/// lemur's "lemur: experts — chosen C, in VRAM V, copied in N (M MiB), on the CPU P; preloaded R,
/// evicted E, holding H (B MiB)": how often a chosen expert was already in VRAM.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExpertUse {
    pub chosen: u64,
    pub in_vram: u64,
    pub copied_in: u64,
    pub on_cpu: u64,
    pub preloaded: u64,
    pub evicted: u64,
}

pub fn parse_expert_use(stderr: &str) -> Option<ExpertUse> {
    let line = stderr.lines().find(|l| l.starts_with("lemur: experts"))?;
    let after = |label: &str| -> Option<u64> {
        let rest = &line[line.find(label)? + label.len()..];
        rest.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    Some(ExpertUse {
        chosen: after("chosen")?,
        in_vram: after("in VRAM")?,
        copied_in: after("copied in")?,
        on_cpu: after("on the CPU")?,
        preloaded: after("preloaded")?,
        evicted: after("evicted")?,
    })
}

pub trait Runtime {
    fn name(&self) -> &'static str;
    /// Flags as recorded: prompt and paths elided.
    fn flags(&self) -> Vec<String>;
    fn run(&mut self, req: &Request, prompt_tokens: usize) -> anyhow::Result<Outcome>;
    /// Whether the runtime's GPU processes descend from bench-press, so the VRAM sampler can tell
    /// them from everyone else's. A container's do not: its record carries no VRAM, not a zero.
    fn vram_is_sampled(&self) -> bool {
        true
    }
}

pub struct Lemur {
    pub bin: PathBuf,
    pub model: PathBuf,
    pub placement: Vec<String>,
    pub extra: Vec<String>,
    pub scratch: PathBuf,
    /// Hide every GPU from the child: a --where cpu run must not reach a card at all.
    pub hide_gpu: bool,
    /// The context the task was sized to, passed as --ctx when the binary takes it.
    pub ctx: usize,
    pub caps: LemurCaps,
    /// Run the binary inside a `--network=none` container, as every runtime on a cross-runtime
    /// board runs. None: on the metal.
    pub sandbox: Option<Sandbox>,
}

/// A host build run in a base image: the binary, the weights, the prompt and any libraries the
/// image lacks are mounted read-only; the trace is written inside the container and copied out.
#[derive(Clone, Debug)]
pub struct Sandbox {
    /// The base image, pinned by digest.
    pub image: String,
    /// Host library files or directories, mounted read-only and put on LD_LIBRARY_PATH.
    pub libs: Vec<PathBuf>,
    /// The GPU, by host index; None gives the container no GPU at all.
    pub card: Option<u32>,
    /// The container's name.
    pub name: String,
}

const IN_TRACE: &str = "/tmp/lemur-trace.json";

/// `docker run`'s arguments for one lemur run in `sb`: `args` are lemur's own, already written
/// against the container's paths (/model/<file>, /in/prompt.txt).
pub fn sandbox_docker_args(sb: &Sandbox, bin: &Path, model: &Path, prompt_dir: &Path, args: &[String]) -> Vec<String> {
    let file = |p: &Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let mut a: Vec<String> = ["run", "--name", &sb.name, "--network=none"].map(String::from).to_vec();
    if let Some(c) = sb.card {
        a.extend(["--gpus".into(), format!("device={c}")]);
    }
    a.extend(["-v".into(), format!("{}:/rt/lemur:ro", bin.display())]);
    a.extend(["-v".into(), format!("{}:/model/{}:ro", model.display(), file(model))]);
    a.extend(["-v".into(), format!("{}:/in:ro", prompt_dir.display())]);
    let mut ld = vec![];
    for (i, l) in sb.libs.iter().enumerate() {
        let inside = if l.is_dir() { format!("/libs{i}") } else { format!("/libs{i}/{}", file(l)) };
        a.extend(["-v".into(), format!("{}:{inside}:ro", l.display())]);
        ld.push(format!("/libs{i}"));
    }
    if !ld.is_empty() {
        a.extend(["-e".into(), format!("LD_LIBRARY_PATH={}", ld.join(":"))]);
    }
    a.extend(["--entrypoint".into(), "/rt/lemur".into(), sb.image.clone()]);
    a.extend(args.iter().cloned());
    a
}

/// The environment a runtime child gets. A CUDA build of llama.cpp offloads large prompt batches
/// to a visible GPU even at -ngl 0 (measured: 3738 vs 237 prompt tok/s at 4k on Qwen3-0.6B), so a
/// CPU run hides the cards rather than trusting a layer count.
pub fn child_env(hide_gpu: bool) -> Vec<(&'static str, &'static str)> {
    if hide_gpu {
        vec![("CUDA_VISIBLE_DEVICES", "")]
    } else {
        vec![]
    }
}

/// What this lemur binary accepts, read from its own `run --help`: an older build has neither.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LemurCaps {
    pub prompt_file: bool,
    pub ctx: bool,
}

pub fn caps_from_help(help: &str) -> LemurCaps {
    LemurCaps { prompt_file: help.contains("--prompt-file"), ctx: help.contains("--ctx") }
}

/// Ask the binary itself, once.
pub fn lemur_caps(bin: &Path) -> LemurCaps {
    Command::new(bin).args(["run", "--help"]).stdin(Stdio::null()).output().ok()
        .map(|o| caps_from_help(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default()
}

/// The flags that hand lemur its input: the prompt by file when it can take one (a prompt past
/// the argv cap cannot be an argument), and the context the task was sized to. Err when the prompt
/// cannot be passed at all.
pub fn lemur_input_args(caps: LemurCaps, prompt: &str, prompt_file: &Path, ctx: usize) -> Result<Vec<String>, String> {
    let mut a = if caps.prompt_file {
        vec!["--prompt-file".to_string(), prompt_file.to_string_lossy().into_owned()]
    } else if prompt.len() < MAX_ARG_STRLEN {
        vec!["--prompt".to_string(), prompt.to_string()]
    } else {
        return Err(format!(
            "prompt is {} bytes; one argv string is capped at {MAX_ARG_STRLEN} and this lemur has no --prompt-file",
            prompt.len()
        ));
    };
    if caps.ctx {
        a.extend(["--ctx".to_string(), ctx.to_string()]);
    }
    Ok(a)
}

/// ok | refused | failed, and the line that says why. Refused is lemur DECLINING the task in its
/// own one-line words with a contract code: 7 no VRAM, 8 no placement fits, 9 too long for the
/// context. Everything else that is not 0 — no model, a run that broke, a signal, a panic — failed.
pub fn classify_lemur_exit(code: Option<i32>, stderr: &str) -> (&'static str, Option<String>) {
    if code == Some(0) {
        return ("ok", None);
    }
    let own = stderr.lines().find(|l| l.starts_with("lemur: ") || l.starts_with("lemur-trace: "));
    let refused = matches!(code, Some(7..=9)) && own.is_some() && !stderr.contains("panicked");
    // The trace's summary follows the child's own words, whatever the child did: never the reason.
    let before_trace = stderr.split("── lemur-trace ──").next().unwrap_or("");
    let panic_message = before_trace
        .lines()
        .skip_while(|l| !l.contains("panicked at"))
        .skip(1)
        .find(|l| !l.trim().is_empty());
    let why = panic_message
        .or(own)
        .or_else(|| before_trace.lines().rev().find(|l| !l.trim().is_empty()))
        .map(|l| l.trim().to_string());
    (if refused { "refused" } else { "failed" }, why)
}

fn env_flags(hide_gpu: bool) -> Vec<String> {
    child_env(hide_gpu).into_iter().map(|(k, v)| format!("env {k}={v}")).collect()
}

impl Runtime for Lemur {
    fn name(&self) -> &'static str {
        "lemur"
    }

    fn flags(&self) -> Vec<String> {
        let mut f = match &self.sandbox {
            Some(sb) => {
                let mut f: Vec<String> = vec!["docker run".into(), "--network=none".into()];
                f.push(if sb.card.is_some() { "--gpus device=<card>".into() } else { "no GPU".into() });
                f.extend(["-v <bin>:ro".into(), "-v <model>:ro".into()]);
                f
            }
            None => env_flags(self.hide_gpu),
        };
        f.extend(["run".into(), "--raw".into(), "--trace".into()]);
        if self.caps.prompt_file {
            f.push("--prompt-file <prompt>".into());
        }
        if self.caps.ctx {
            f.extend(["--ctx".into(), self.ctx.to_string()]);
        }
        f.extend(self.placement.iter().cloned());
        f.extend(self.extra.iter().cloned());
        f
    }

    fn run(&mut self, req: &Request, prompt_tokens: usize) -> anyhow::Result<Outcome> {
        std::fs::create_dir_all(&self.scratch)?;
        let trace = self.scratch.join(format!("lemur-trace-{}.json", std::process::id()));
        let prompt_file = self.scratch.join(format!("lemur-prompt-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&trace);
        let input = match lemur_input_args(self.caps, req.prompt, &prompt_file, self.ctx) {
            Ok(a) => a,
            Err(e) => {
                return Ok(Outcome { output: String::new(), status: "failed", exit_code: None, error: Some(e), timings: None, runtime_prompt_tokens: None, experts: None })
            }
        };
        let out = if let Some(sb) = &self.sandbox {
            // The same arguments, against the container's paths; the trace is copied out after.
            let in_dir = self.scratch.join(format!("lemur-in-{}", std::process::id()));
            std::fs::create_dir_all(&in_dir)?;
            let input = lemur_input_args(self.caps, req.prompt, Path::new("/in/prompt.txt"), self.ctx).map_err(|e| anyhow!(e))?;
            if self.caps.prompt_file {
                std::fs::write(in_dir.join("prompt.txt"), req.prompt)?;
            }
            let model_inside = format!("/model/{}", self.model.file_name().unwrap_or_default().to_string_lossy());
            let mut args: Vec<String> = vec!["run".into(), "--model".into(), model_inside, "--raw".into()];
            args.extend(input);
            args.extend(lemur_gen_args(req));
            args.extend(self.placement.iter().cloned());
            args.extend(self.extra.iter().cloned());
            args.extend(["--trace".into(), "--trace-out".into(), IN_TRACE.into()]);
            let docker = |a: &[&str]| Command::new("docker").args(a).stdin(Stdio::null()).output();
            let _ = docker(&["rm", "-f", &sb.name]);
            let out = Command::new("docker").args(sandbox_docker_args(sb, &self.bin, &self.model, &in_dir, &args)).stdin(Stdio::null()).output().context("docker run (lemur)")?;
            let _ = docker(&["cp", &format!("{}:{IN_TRACE}", sb.name), &trace.to_string_lossy()]);
            let _ = docker(&["rm", "-f", &sb.name]);
            let _ = std::fs::remove_dir_all(&in_dir);
            out
        } else {
            if self.caps.prompt_file {
                std::fs::write(&prompt_file, req.prompt)?;
            }
            Command::new(&self.bin)
                .args(["run", "--model"])
                .arg(&self.model)
                .arg("--raw")
                .args(&input)
                .args(lemur_gen_args(req))
                .args(&self.placement)
                .args(&self.extra)
                .args(["--trace", "--trace-out"])
                .arg(&trace)
                .envs(child_env(self.hide_gpu))
                .stdin(Stdio::null())
                .output()
                .with_context(|| format!("spawning {}", self.bin.display()))?
        };
        let mut output = String::from_utf8_lossy(&out.stdout).into_owned();
        // lemur ends its answer with one newline of its own.
        if output.ends_with('\n') {
            output.pop();
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        let code = out.status.code();
        let timings = std::fs::read_to_string(&trace).ok().and_then(|j| timing::from_lemur_trace(&j, prompt_tokens).ok()).map(|(t, _)| t);
        let _ = std::fs::remove_file(&trace);
        let _ = std::fs::remove_file(&prompt_file);
        let (status, error) = classify_lemur_exit(code, &stderr);
        Ok(Outcome { output, status, exit_code: code, error, timings, runtime_prompt_tokens: None, experts: parse_expert_use(&stderr) })
    }
}

pub struct LlamaServer {
    pub bin: PathBuf,
    pub model: PathBuf,
    pub placement: Vec<String>,
    pub extra: Vec<String>,
    pub ctx: usize,
    pub port: u16,
    pub log: PathBuf,
    pub hide_gpu: bool,
    child: Option<Child>,
}

impl LlamaServer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(bin: PathBuf, model: PathBuf, placement: Vec<String>, extra: Vec<String>, ctx: usize, port: u16, log: PathBuf, hide_gpu: bool) -> Self {
        LlamaServer { bin, model, placement, extra, ctx, port, log, hide_gpu, child: None }
    }

    fn server_args(&self) -> Vec<String> {
        let mut a = vec!["-c".into(), self.ctx.to_string(), "-np".into(), "1".into()];
        a.extend(self.placement.iter().cloned());
        a.extend(self.extra.iter().cloned());
        a
    }

    pub fn start(&mut self) -> anyhow::Result<()> {
        if let Some(d) = self.log.parent() {
            std::fs::create_dir_all(d)?;
        }
        let log = std::fs::File::create(&self.log)?;
        let mut child = Command::new(&self.bin)
            .arg("-m")
            .arg(&self.model)
            .args(self.server_args())
            .args(["--host", "127.0.0.1", "--port", &self.port.to_string()])
            .envs(child_env(self.hide_gpu))
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()
            .with_context(|| format!("spawning {}", self.bin.display()))?;
        let deadline = Instant::now() + Duration::from_secs(600);
        let url = format!("http://127.0.0.1:{}/health", self.port);
        while Instant::now() < deadline {
            if let Some(st) = child.try_wait()? {
                bail!("llama-server exited with {st} while loading; see its log");
            }
            if ureq::get(&url).timeout(Duration::from_secs(2)).call().is_ok_and(|r| r.status() == 200) {
                self.child = Some(child);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        let _ = child.kill();
        bail!("llama-server did not become healthy in 600 s")
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Runtime for LlamaServer {
    fn name(&self) -> &'static str {
        "llama.cpp"
    }

    fn flags(&self) -> Vec<String> {
        let mut f = env_flags(self.hide_gpu);
        f.push("llama-server".into());
        f.extend(self.server_args());
        f.push("/completion temperature=0 top_k=1 cache_prompt=false stream=true".into());
        f
    }

    fn run(&mut self, req: &Request, _prompt_tokens: usize) -> anyhow::Result<Outcome> {
        if self.child.is_none() {
            self.start()?;
        }
        let body = llama_body(req);
        let t0 = Instant::now();
        let resp = ureq::post(&format!("http://127.0.0.1:{}/completion", self.port))
            .timeout(Duration::from_secs(3600))
            .send_json(body);
        let resp = match resp {
            Ok(r) => r,
            Err(ureq::Error::Status(code, r)) => {
                let mut msg = String::new();
                let _ = r.into_reader().take(4096).read_to_string(&mut msg);
                return Ok(Outcome {
                    output: String::new(),
                    status: "refused",
                    exit_code: Some(i32::from(code)),
                    error: Some(msg.lines().next().unwrap_or("").to_string()),
                    timings: None,
                    runtime_prompt_tokens: None,
                    experts: None,
                });
            }
            Err(e) => return Err(anyhow!("llama-server request: {e}")),
        };
        let mut output = String::new();
        let mut first: Option<f64> = None;
        let mut fin: Option<serde_json::Value> = None;
        for line in BufReader::new(resp.into_reader()).lines() {
            let line = line?;
            let Some(data) = line.strip_prefix("data: ") else { continue };
            let ev: serde_json::Value = serde_json::from_str(data)?;
            if let Some(c) = ev["content"].as_str().filter(|c| !c.is_empty()) {
                first.get_or_insert_with(|| t0.elapsed().as_secs_f64());
                output.push_str(c);
            }
            if ev["stop"].as_bool() == Some(true) {
                fin = Some(ev);
            }
        }
        let e2e = t0.elapsed().as_secs_f64();
        let fin = fin.ok_or_else(|| anyhow!("llama-server stream ended without a final event"))?;
        let timings = timing::from_llama_final(&fin, first.unwrap_or(e2e), e2e)?;
        let runtime_prompt_tokens = fin.pointer("/timings/prompt_n").and_then(|v| v.as_u64()).map(|v| v as usize);
        Ok(Outcome { output, status: "ok", exit_code: None, error: None, timings: Some(timings), runtime_prompt_tokens, experts: None })
    }
}

/// `model` must be a file, or a model directory; returns its name for records.
pub fn model_name(model: &Path) -> anyhow::Result<String> {
    if !model.is_file() && !model.is_dir() {
        bail!("no model file or directory at {}", model.display());
    }
    Ok(model.file_name().unwrap_or_default().to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sandbox(card: Option<u32>) -> Sandbox {
        Sandbox { image: "debian@sha256:ab".into(), libs: vec!["/h/lemur-cuda".into()], card, name: "bp-lemur-1".into() }
    }

    #[test]
    fn a_sandboxed_lemur_has_no_network_and_only_read_only_mounts() {
        let a = sandbox_docker_args(&sandbox(Some(1)), Path::new("/h/target/lemur"), Path::new("/w/Qwen3-0.6B-Q8_0.gguf"), Path::new("/s/in"), &["run".into()]);
        assert!(a.iter().any(|x| x == "--network=none"), "{a:?}");
        for bad in ["-p", "--publish", "-P", "--network=host", "--privileged"] {
            assert!(!a.iter().any(|x| x == bad), "{bad} in {a:?}");
        }
        let mounts: Vec<&String> = a.iter().enumerate().filter(|(i, _)| *i > 0 && a[i - 1] == "-v").map(|(_, m)| m).collect();
        assert_eq!(mounts.len(), 4, "{a:?}");
        assert!(mounts.iter().all(|m| m.ends_with(":ro")), "{mounts:?}");
        assert!(mounts.contains(&&"/w/Qwen3-0.6B-Q8_0.gguf:/model/Qwen3-0.6B-Q8_0.gguf:ro".to_string()), "{mounts:?}");
        assert_eq!(a.windows(2).find(|w| w[0] == "--gpus").map(|w| w[1].as_str()), Some("device=1"));
        // lemur's own arguments follow the image.
        assert_eq!(&a[a.len() - 2..], ["debian@sha256:ab", "run"]);
    }

    #[test]
    fn a_cpu_sandbox_gets_no_gpu_at_all() {
        let a = sandbox_docker_args(&sandbox(None), Path::new("/b"), Path::new("/m.gguf"), Path::new("/i"), &[]);
        assert!(!a.iter().any(|x| x == "--gpus"), "{a:?}");
    }

    #[test]
    fn a_sandboxed_lemur_records_the_sandbox_and_no_host_path() {
        let mut l = lemur(false);
        l.bin = "/home/someone/lemur".into();
        l.model = "/w/secret/m.gguf".into();
        l.sandbox = Some(sandbox(Some(0)));
        let f = l.flags().join(" ");
        assert!(f.contains("--network=none"), "{f}");
        for p in ["/home/", "/w/", "secret", "lemur-cuda"] {
            assert!(!f.contains(p), "{p} in {f}");
        }
    }

    fn lemur(hide_gpu: bool) -> Lemur {
        Lemur { bin: "l".into(), model: "m".into(), placement: vec![], extra: vec![], scratch: "s".into(), hide_gpu, ctx: 4096, caps: LemurCaps::default(), sandbox: None }
    }

    fn llama(hide_gpu: bool) -> LlamaServer {
        LlamaServer::new("b".into(), "m".into(), vec![], vec![], 4096, 1, "log".into(), hide_gpu)
    }

    #[test]
    fn a_cpu_run_hides_every_gpu() {
        assert_eq!(child_env(true), vec![("CUDA_VISIBLE_DEVICES", "")]);
        assert!(child_env(false).is_empty());
    }

    #[test]
    fn lemurs_expert_cache_line_is_read() {
        let stderr = "lemur-trace: something\nlemur: experts — chosen 1840, in VRAM 1520, copied in 210 (3150 MiB), on the CPU 110; preloaded 0, evicted 95, holding 540 (8100 MiB)\n── lemur-trace ──\n";
        assert_eq!(
            parse_expert_use(stderr),
            Some(ExpertUse { chosen: 1840, in_vram: 1520, copied_in: 210, on_cpu: 110, preloaded: 0, evicted: 95 })
        );
        assert_eq!(parse_expert_use("lemur: --ctx 65536 is past this model's context\n"), None);
    }

    #[test]
    fn ignoring_eos_reaches_both_runtimes_only_when_asked() {
        let ask = |ignore_eos| Request { prompt: "p", max_tokens: 256, ignore_eos };
        assert_eq!(lemur_gen_args(&ask(true)), vec!["--max-tokens", "256", "--ignore-eos"]);
        assert_eq!(lemur_gen_args(&ask(false)), vec!["--max-tokens", "256"]);
        let on = llama_body(&ask(true));
        assert_eq!(on["ignore_eos"], serde_json::json!(true));
        assert_eq!(on["n_predict"], serde_json::json!(256));
        assert_eq!(on["prompt"], serde_json::json!("p"));
        assert!(llama_body(&ask(false)).get("ignore_eos").is_none());
    }

    #[test]
    fn the_hiding_is_recorded_in_the_flags() {
        let env = "env CUDA_VISIBLE_DEVICES=".to_string();
        assert!(lemur(true).flags().contains(&env));
        assert!(llama(true).flags().contains(&env));
        assert!(!lemur(false).flags().contains(&env));
        assert!(!llama(false).flags().contains(&env));
    }
}

#[cfg(test)]
mod lemur_tests {
    use super::*;

    const NEW_HELP: &str = "Usage: lemur run [OPTIONS] --model <MODEL>\n      --prompt <PROMPT>\n      --prompt-file <PATH>\n      --max-tokens <MAX_TOKENS>\n      --ctx <TOKENS>\n";
    const OLD_HELP: &str = "Usage: lemur run [OPTIONS] --model <MODEL> --prompt <PROMPT>\n      --prompt <PROMPT>\n      --max-tokens <MAX_TOKENS>\n";

    #[test]
    fn capabilities_come_from_the_binarys_own_help() {
        assert_eq!(caps_from_help(NEW_HELP), LemurCaps { prompt_file: true, ctx: true });
        assert_eq!(caps_from_help(OLD_HELP), LemurCaps { prompt_file: false, ctx: false });
    }

    #[test]
    fn a_lemur_that_takes_a_file_gets_the_file_and_the_ctx() {
        let caps = LemurCaps { prompt_file: true, ctx: true };
        let a = lemur_input_args(caps, &"x".repeat(MAX_ARG_STRLEN + 1), Path::new("/t/p.txt"), 16384).unwrap();
        assert_eq!(a, vec!["--prompt-file", "/t/p.txt", "--ctx", "16384"]);
    }

    #[test]
    fn an_older_lemur_gets_the_prompt_as_an_argument_while_it_fits() {
        let a = lemur_input_args(LemurCaps::default(), "hi", Path::new("/t/p.txt"), 4096).unwrap();
        assert_eq!(a, vec!["--prompt", "hi"]);
        let e = lemur_input_args(LemurCaps::default(), &"x".repeat(MAX_ARG_STRLEN), Path::new("/t/p.txt"), 4096).unwrap_err();
        assert!(e.contains("--prompt-file"), "{e}");
    }

    #[test]
    fn exit_9_with_lemurs_line_is_a_refusal() {
        let (s, e) = classify_lemur_exit(Some(9), "lemur: --ctx 65536 is past this model's context of 40960 tokens\n");
        assert_eq!(s, "refused");
        assert_eq!(e.as_deref(), Some("lemur: --ctx 65536 is past this model's context of 40960 tokens"));
        assert_eq!(classify_lemur_exit(Some(7), "lemur: not enough VRAM\n").0, "refused");
    }

    #[test]
    fn a_broken_run_is_a_failure_not_a_refusal() {
        assert_eq!(classify_lemur_exit(Some(5), "lemur: context full at 40960 tokens\n").0, "failed");
        assert_eq!(classify_lemur_exit(Some(3), "lemur: no file \"x\"\n").0, "failed");
        assert_eq!(classify_lemur_exit(Some(9), "thread 'main' panicked at src/x.rs\nlemur: boom\n").0, "failed");
        assert_eq!(classify_lemur_exit(None, "").0, "failed");
        assert_eq!(classify_lemur_exit(Some(0), "").0, "ok");
    }

    /// The trace's summary block that `--trace` prints after the child exits, whatever it did.
    const TRACE_BLOCK: &str = "── lemur-trace ── what the kernel saw ─────────────────────────\n tokens   0 generated · decode 0.0 tok/s\n vram     peak 20.0 MiB held by lemur, by NVML's account (6 readings)\n";

    #[test]
    fn a_panic_is_recorded_by_its_message_not_by_the_trace_summary() {
        // Seen on the server: lemur on the GPU without libnvrtc on the library path.
        let stderr = format!(
            "\nthread 'main' (3393788) panicked at /home/u/.cargo/registry/src/x/cudarc-0.19.10/src/lib.rs:200:5:\nUnable to dynamically load the \"nvrtc\" shared library - searched for library names: [\"libnvrtc.so\"].\nnote: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n{TRACE_BLOCK}"
        );
        let (status, why) = classify_lemur_exit(Some(101), &stderr);
        assert_eq!(status, "failed");
        assert!(why.as_deref().is_some_and(|w| w.starts_with("Unable to dynamically load the \"nvrtc\"")), "{why:?}");
    }

    #[test]
    fn a_failure_without_its_own_line_is_recorded_by_the_last_line_before_the_trace() {
        let stderr = format!("Error: the GPU is out of memory\n{TRACE_BLOCK}");
        assert_eq!(classify_lemur_exit(Some(1), &stderr).1.as_deref(), Some("Error: the GPU is out of memory"));
    }
}
