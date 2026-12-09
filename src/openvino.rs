//! OpenVINO GenAI, run the only way a rival runs here: one `docker run --network=none` per run, the
//! model directory mounted read-only, and no GPU (OpenVINO has no NVIDIA device, so its race is a
//! CPU race). The runner (`ov_run.py`, embedded in this binary) loads the pipeline and generates
//! once; the rates are OpenVINO GenAI's own account of that generation, as lemur's trace is
//! lemur's: prompt tokens over its time to first token, and one over its mean time per output token.
//! Loading is reported apart and is in no rate.

use crate::runtime::{Outcome, Request, Runtime};
use crate::timing::Timings;
use anyhow::{anyhow, bail, Context};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub const RUNNER: &str = include_str!("ov_run.py");

pub struct OpenVino {
    /// The image, by digest or local id.
    pub image: String,
    /// The OpenVINO IR directory.
    pub model: PathBuf,
    pub name: String,
    /// A host directory for the runner, mounted read-only.
    pub scratch: PathBuf,
}

impl OpenVino {
    fn runner_dir(&self) -> PathBuf {
        self.scratch.join(format!("{}-runner", self.name))
    }

    pub fn docker_args(&self) -> Vec<String> {
        let mut a: Vec<String> = ["run", "--rm", "-i", "--name", &self.name, "--network=none"].map(String::from).to_vec();
        a.extend(["-v".into(), format!("{}:/model:ro", self.model.display())]);
        a.extend(["-v".into(), format!("{}:/bp:ro", self.runner_dir().display())]);
        a.extend(["--entrypoint".into(), "python3".into(), self.image.clone(), "/bp/ov_run.py".into()]);
        a
    }
}

/// One run's timings from the runner's result: OpenVINO GenAI's own perf metrics.
pub fn timings_from_ov(v: &serde_json::Value) -> anyhow::Result<(Timings, usize)> {
    let f = |k: &str| v[k].as_f64().ok_or_else(|| anyhow!("the OpenVINO runner's result has no {k}"));
    let (ttft_ms, tpot_ms, gen_ms) = (f("ttft_ms")?, f("tpot_ms")?, f("generate_ms")?);
    let (input, generated) = (f("input_tokens")? as usize, f("generated_tokens")? as usize);
    let t = Timings {
        load_s: v["load_ms"].as_f64().map(|ms| ms / 1000.0),
        ttft_s: ttft_ms / 1000.0,
        e2e_s: gen_ms / 1000.0,
        prompt_tokens_per_s: (ttft_ms > 0.0).then(|| input as f64 / (ttft_ms / 1000.0)),
        decode_tokens_per_s: if tpot_ms > 0.0 && generated > 1 { 1000.0 / tpot_ms } else { 0.0 },
        generated_tokens: generated,
        source: "openvino-genai perf metrics".into(),
        client_decode_tokens_per_s: None,
    };
    Ok((t, input))
}

/// The image's id (a locally built image has no repo digest) and its OpenVINO GenAI version.
pub fn image_identity(image: &str) -> anyhow::Result<(String, String)> {
    let o = Command::new("docker").args(["image", "inspect", "-f", "{{.Id}}", image]).stdin(Stdio::null()).output().context("docker image inspect")?;
    if !o.status.success() {
        bail!("no image {image} here: {}", String::from_utf8_lossy(&o.stderr).trim());
    }
    let id = String::from_utf8_lossy(&o.stdout).trim().to_string();
    let o = Command::new("docker")
        .args(["run", "--rm", "--network=none", "--entrypoint", "python3", image, "-c", "import openvino_genai as g; print('openvino-genai', g.__version__)"])
        .stdin(Stdio::null()).output().context("docker run (version)")?;
    let version = String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim().to_string();
    Ok((id, version))
}

impl Runtime for OpenVino {
    fn name(&self) -> &'static str {
        "openvino"
    }

    fn vram_is_sampled(&self) -> bool {
        false
    }

    fn flags(&self) -> Vec<String> {
        ["docker run", "--network=none", "no GPU", "-v <model>:ro", "LLMPipeline(<model>, CPU)", "greedy", "apply_chat_template=False",
            "rates: openvino-genai perf metrics"].map(String::from).to_vec()
    }

    fn run(&mut self, req: &Request, _prompt_tokens: usize) -> anyhow::Result<Outcome> {
        let dir = self.runner_dir();
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("ov_run.py"), RUNNER)?;
        let _ = Command::new("docker").args(["rm", "-f", &self.name]).stdin(Stdio::null()).output();
        let body = serde_json::json!({"prompt": req.prompt, "max_tokens": req.max_tokens, "ignore_eos": req.ignore_eos});
        let mut child = Command::new("docker").args(self.docker_args()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().context("docker run (openvino)")?;
        child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?.write_all(body.to_string().as_bytes())?;
        let o = child.wait_with_output()?;
        let stdout = String::from_utf8_lossy(&o.stdout);
        let Some(line) = stdout.lines().rev().find(|l| l.starts_with('{')) else {
            let err = String::from_utf8_lossy(&o.stderr);
            return Ok(Outcome {
                output: String::new(), status: "failed", exit_code: o.status.code(),
                error: err.lines().rev().find(|l| !l.trim().is_empty()).map(|l| l.trim().to_string()),
                timings: None, runtime_prompt_tokens: None, experts: None,
            });
        };
        let v: serde_json::Value = serde_json::from_str(line)?;
        let (timings, prompt) = timings_from_ov(&v)?;
        Ok(Outcome { output: v["output"].as_str().unwrap_or("").to_string(), status: "ok", exit_code: Some(0), error: None, timings: Some(timings), runtime_prompt_tokens: Some(prompt), experts: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ov() -> OpenVino {
        OpenVino { image: "sha256:5570".into(), model: "/w/secret/Qwen3-0.6B-OV-INT8".into(), name: "bp-ov-1".into(), scratch: "/s".into() }
    }

    #[test]
    fn openvino_runs_without_a_network_a_gpu_or_a_writable_mount() {
        let a = ov().docker_args();
        assert!(a.iter().any(|x| x == "--network=none"), "{a:?}");
        for bad in ["--gpus", "-p", "--publish", "-P", "--network=host", "--privileged"] {
            assert!(!a.iter().any(|x| x == bad), "{bad} in {a:?}");
        }
        let mounts: Vec<&String> = a.iter().enumerate().filter(|(i, _)| *i > 0 && a[i - 1] == "-v").map(|(_, m)| m).collect();
        assert_eq!(mounts.len(), 2);
        assert!(mounts.iter().all(|m| m.ends_with(":ro")), "{mounts:?}");
    }

    #[test]
    fn openvinos_rates_are_its_own_perf_metrics() {
        // 512 prompt tokens to the first token in 128 ms; 4 ms a token after it.
        let v = serde_json::json!({"output": "x", "load_ms": 900.0, "ttft_ms": 128.0, "tpot_ms": 4.0, "generate_ms": 1148.0,
            "input_tokens": 512, "generated_tokens": 256});
        let (t, prompt) = timings_from_ov(&v).unwrap();
        assert_eq!(prompt, 512);
        assert_eq!(t.prompt_tokens_per_s, Some(4000.0));
        assert_eq!(t.decode_tokens_per_s, 250.0);
        assert_eq!(t.generated_tokens, 256);
        assert_eq!((t.ttft_s, t.e2e_s, t.load_s), (0.128, 1.148, Some(0.9)));
        assert_eq!(t.source, "openvino-genai perf metrics");
        assert!(timings_from_ov(&serde_json::json!({"ttft_ms": 1.0})).is_err(), "a partial result is no timing");
    }

    #[test]
    fn the_recorded_flags_carry_no_host_path() {
        let f = ov().flags().join(" ");
        for p in ["/w/", "secret", "/s"] {
            assert!(!f.contains(p), "{p} in {f}");
        }
        assert!(f.contains("--network=none"));
    }
}
