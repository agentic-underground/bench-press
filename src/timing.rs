//! Turning each runtime's own witnessed account of a run into one shape.
//!
//! lemur: the lemur-trace report (`--trace-out`), whose clock is the witness's frame arrival
//! times since spawn. llama-server: the `timings` object of the final streamed event, plus the
//! harness's own clock for time to first token.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Timings {
    /// Spawn → model ready (lemur); None for a server whose model was loaded before the clock.
    pub load_s: Option<f64>,
    /// Ready/request → first generated token: prompt processing plus one decode step.
    pub ttft_s: f64,
    /// Ready/request → last byte: the run without the model load.
    pub e2e_s: f64,
    pub prompt_tokens_per_s: Option<f64>,
    pub decode_tokens_per_s: f64,
    pub generated_tokens: usize,
    /// Who measured: "lemur-trace", "llama-server timings", "vllm metrics", "ollama durations" or
    /// "client stream".
    pub source: String,
    /// A served runtime's decode rate as bench-press's own client saw the stream: the tokens after
    /// the first over first-to-last text. Beside the engine's own account, so the two can be compared.
    #[serde(default)]
    pub client_decode_tokens_per_s: Option<f64>,
}

/// From a lemur-trace JSON report. Prompt rate = prompt tokens / (first token − ready).
pub fn from_lemur_trace(json: &str, prompt_tokens: usize) -> anyhow::Result<(Timings, Option<i32>)> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let f = |p: &str| v.pointer(p).and_then(|x| x.as_f64()).ok_or_else(|| anyhow::anyhow!("lemur trace has no {p}"));
    let (load, first, total) = (f("/timing/load_s")?, f("/timing/first_token_s")?, f("/timing/total_s")?);
    let generated = v.pointer("/tokens/generated").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let prompt_s = first - load;
    let t = Timings {
        load_s: Some(load),
        ttft_s: prompt_s.max(0.0),
        e2e_s: total - load,
        prompt_tokens_per_s: (first > 0.0 && prompt_s > 0.0).then(|| prompt_tokens as f64 / prompt_s),
        decode_tokens_per_s: f("/tokens/decode_tokens_per_s")?,
        generated_tokens: generated,
        source: "lemur-trace".into(),
        client_decode_tokens_per_s: None,
    };
    Ok((t, v["exit_code"].as_i64().map(|c| c as i32)))
}

/// From llama-server's final stream event and the harness's request→first-content time.
pub fn from_llama_final(ev: &serde_json::Value, ttft_s: f64, e2e_s: f64) -> anyhow::Result<Timings> {
    let t = ev.get("timings").ok_or_else(|| anyhow::anyhow!("llama-server's final event has no timings"))?;
    let f = |k: &str| t.get(k).and_then(|x| x.as_f64()).ok_or_else(|| anyhow::anyhow!("llama-server timings have no {k}"));
    Ok(Timings {
        load_s: None,
        ttft_s,
        e2e_s,
        prompt_tokens_per_s: Some(f("prompt_per_second")?),
        decode_tokens_per_s: f("predicted_per_second")?,
        generated_tokens: f("predicted_n")? as usize,
        source: "llama-server timings".into(),
        client_decode_tokens_per_s: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = r#"{"exit_code":0,"timing":{"load_s":0.5,"first_token_s":2.5,"total_s":12.5},
        "tokens":{"generated":100,"decode_tokens_per_s":10.0},"weights":null,"process":{},"vram":null,"experts":null,"cpu":null}"#;

    #[test]
    fn lemur_trace_prompt_rate_excludes_the_load() {
        let (t, code) = from_lemur_trace(TRACE, 4000).unwrap();
        assert_eq!(code, Some(0));
        assert_eq!(t.load_s, Some(0.5));
        assert_eq!(t.ttft_s, 2.0);
        assert_eq!(t.e2e_s, 12.0);
        assert_eq!(t.prompt_tokens_per_s, Some(2000.0));
        assert_eq!(t.decode_tokens_per_s, 10.0);
        assert_eq!(t.generated_tokens, 100);
        assert_eq!(t.source, "lemur-trace");
    }

    #[test]
    fn lemur_trace_without_a_token_has_no_prompt_rate() {
        let j = TRACE.replace(r#""first_token_s":2.5"#, r#""first_token_s":0.0"#);
        let (t, _) = from_lemur_trace(&j, 4000).unwrap();
        assert_eq!(t.prompt_tokens_per_s, None);
    }

    #[test]
    fn llama_final_event_gives_both_rates() {
        let ev: serde_json::Value = serde_json::from_str(
            r#"{"stop":true,"tokens_predicted":64,"timings":{"prompt_n":4000,"prompt_ms":1000.0,
               "prompt_per_second":4000.0,"predicted_n":64,"predicted_ms":2000.0,"predicted_per_second":32.0}}"#,
        )
        .unwrap();
        let t = from_llama_final(&ev, 1.1, 3.2).unwrap();
        assert_eq!(t.prompt_tokens_per_s, Some(4000.0));
        assert_eq!(t.decode_tokens_per_s, 32.0);
        assert_eq!(t.generated_tokens, 64);
        assert_eq!((t.ttft_s, t.e2e_s, t.load_s), (1.1, 3.2, None));
    }

    #[test]
    fn llama_event_without_timings_is_an_error() {
        assert!(from_llama_final(&serde_json::json!({"stop": true}), 1.0, 2.0).is_err());
    }
}
