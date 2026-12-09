//! bench-press — run ONE prompt and check its answer, or a BATCH big enough to measure a runtime's
//! speed precisely. Correctness is the gate: a fast wrong answer is a fail.

use anyhow::{bail, Context};
use bench_press::{livebench, provenance, record, record::Record, ruler, runtime, runtime::Runtime, score, stats, template};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "bench-press", version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run one task once; print the answer, the expected answer, and the timings.
    One(Common),
    /// Warm up, then run samples × reps (and more, until the precision target), and summarise.
    Batch(BatchArgs),
    /// Summarise JSONL run records: median, 95% CI and range per metric, accuracy.
    Summarize { files: Vec<PathBuf> },
    /// Draw the speed chart (SVG) for one model on one machine from JSONL run records.
    Chart(ChartArgs),
    /// Draw the "who is faster" board (SVG) from a JSON file of published numbers; refuses any
    /// number that does not appear in the source document.
    Board {
        /// The board's JSON: title, subtitle, footnote, groups of rows.
        data: PathBuf,
        /// The document every number must appear in (lemur's docs/bench.md).
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn board(data: &Path, source: &Path, out: &Path) -> anyhow::Result<ExitCode> {
    use bench_press::board;
    let b: board::Board = serde_json::from_str(&std::fs::read_to_string(data).with_context(|| format!("reading {}", data.display()))?)
        .with_context(|| format!("parsing {}", data.display()))?;
    let src = std::fs::read_to_string(source).with_context(|| format!("reading {}", source.display()))?;
    let bad = board::check(&b, &src);
    if !bad.is_empty() {
        for m in &bad {
            eprintln!("REFUSED: {m}");
        }
        bail!("{} problem(s); the board was not drawn", bad.len());
    }
    std::fs::write(out, board::svg(&b)).with_context(|| format!("writing {}", out.display()))?;
    for g in &b.groups {
        for r in &g.rows {
            println!("{} · {} · {}", g.heading, r.race, board::verdict(r));
        }
    }
    println!("wrote {}", out.display());
    Ok(ExitCode::SUCCESS)
}

#[derive(Args)]
struct ChartArgs {
    /// Model file name as records hold it, e.g. Qwen3-30B-A3B-Q8_0.gguf.
    #[arg(long)]
    model: String,
    /// Machine class as records hold it, e.g. 3090. Records from any other class are not drawn.
    #[arg(long)]
    machine: String,
    /// Chart title: model, quant and machine, in public words (no hostnames).
    #[arg(long)]
    title: String,
    /// The prompt sizes the suite measures, comma-separated; coverage is counted against these.
    #[arg(long, value_delimiter = ',', required = true)]
    sizes: Vec<usize>,
    /// The runs' conditions, printed under the chart.
    #[arg(long)]
    conditions: String,
    /// Where to write the SVG.
    #[arg(long)]
    out: PathBuf,
    files: Vec<PathBuf>,
}

fn chart(a: &ChartArgs) -> anyhow::Result<ExitCode> {
    use bench_press::chart;
    let mut all = Vec::new();
    for f in &a.files {
        all.extend(record::read_all(f).with_context(|| format!("reading {}", f.display()))?);
    }
    let lines = chart::lines(&all, &a.model, &a.machine);
    // The newest run actually drawn, not the newest record read.
    let drawn: Vec<&Record> = all
        .iter()
        .filter(|r| r.model_file == a.model && r.machine_class == a.machine)
        .filter(|r| lines.iter().any(|l| l.runtime == r.runtime && l.version == r.runtime_commit))
        .collect();
    let date = drawn.iter().map(|r| r.started_utc.get(..10).unwrap_or("")).max().unwrap_or("none").to_string();
    let svg = chart::svg(&lines, &chart::Labels { title: &a.title, sizes: &a.sizes, conditions: &a.conditions, date: &date });
    std::fs::write(&a.out, svg).with_context(|| format!("writing {}", a.out.display()))?;
    for l in &lines {
        let pts: Vec<String> = l.points.iter().map(|p| format!("{}: {:.1}/{} (n={})", p.prompt_tokens, p.decode, p.prefill.map_or("-".into(), |v| format!("{v:.0}")), p.n)).collect();
        println!("{} {} · decode/prefill tok/s · {}", l.runtime, l.version, pts.join(" · "));
    }
    println!("wrote {}", a.out.display());
    Ok(ExitCode::SUCCESS)
}

#[derive(Clone, Copy, ValueEnum)]
enum Rt {
    Lemur,
    LlamaServer,
    /// vLLM in a `--network=none` container; --bin is its image, pinned by digest.
    Vllm,
    /// SGLang, likewise.
    Sglang,
    /// mistral.rs, likewise.
    MistralRs,
    /// Ollama, likewise; the GGUF is imported inside the container, offline.
    Ollama,
    /// llama-server's host build (--bin: its directory) in a `--network=none` container (--image).
    LlamaContainer,
    /// OpenVINO GenAI on the CPU in a `--network=none` container; --bin is its image, --model the IR.
    Openvino,
}

impl Rt {
    fn engine(self) -> Option<bench_press::served::Engine> {
        use bench_press::served::Engine;
        match self {
            Rt::Vllm => Some(Engine::Vllm),
            Rt::Sglang => Some(Engine::Sglang),
            Rt::MistralRs => Some(Engine::MistralRs),
            Rt::Ollama => Some(Engine::Ollama),
            Rt::LlamaContainer => Some(Engine::LlamaServer),
            Rt::Lemur | Rt::LlamaServer | Rt::Openvino => None,
        }
    }
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Where {
    Cpu,
    Gpu,
}

#[derive(Args, Clone)]
struct Common {
    #[arg(long, value_enum)]
    runtime: Rt,
    /// The runtime's binary: target/release/lemur, or llama.cpp's build/bin/llama-server. For a
    /// container runtime (vllm), its image pinned by digest: vllm/vllm-openai@sha256:…
    #[arg(long)]
    bin: PathBuf,
    /// A container runtime's GPU, by host index.
    #[arg(long, default_value_t = 0)]
    card: u32,
    /// The tokenizer directory a container runtime serves a GGUF with.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// llama-container, or lemur in a container: the base image the host build runs in, pinned by
    /// digest, with --network=none.
    #[arg(long)]
    image: Option<String>,
    /// With --image: a host library file or directory to mount read-only and put on
    /// LD_LIBRARY_PATH (repeatable), for what the base image lacks.
    #[arg(long)]
    lib: Vec<PathBuf>,
    #[arg(long)]
    model: PathBuf,
    /// cpu, 3060 or 3090 — a class, never a hostname.
    #[arg(long)]
    machine_class: String,
    #[arg(long, value_enum, default_value = "cpu")]
    r#where: Where,
    /// The model's layer count: lemur's --vram for --where gpu.
    #[arg(long, default_value_t = 28)]
    layers: usize,
    /// Suite: ruler-niah (RULER niah_single_1, thinking off) or livebench-reasoning (LiveBench
    /// zebra_puzzle / spatial / web_of_lies_v2, thinking on).
    #[arg(long, default_value = "ruler-niah")]
    suite: String,
    /// The context: ruler-niah sizes its prompt to it; for every suite it is lemur's --ctx and
    /// llama-server's -c, and prompt + --max-tokens must fit in it.
    #[arg(long, default_value_t = 4096)]
    len: usize,
    /// ruler-niah: the generator's seed. livebench-reasoning: the question's index.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Tokens the answer may take. Default: 128 for ruler-niah (RULER's), 8192 for
    /// livebench-reasoning (thinking needs room).
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Generate all --max-tokens, past end-of-sequence: a decode measurement. ruler-niah then
    /// sizes its haystack so prompt + --max-tokens fits --len.
    #[arg(long)]
    ignore_eos: bool,
    /// livebench-reasoning: include questions LiveBench has since removed from its live set.
    #[arg(long)]
    include_removed: bool,
    /// Extra runtime flags, space-separated, appended after the placement.
    #[arg(long, allow_hyphen_values = true)]
    extra: Option<String>,
    /// JSONL file the records are appended to. Default: $BENCH_PRESS_DATA/runs/<suite>.jsonl
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = 18181)]
    port: u16,
    /// Free text stored in every record of this invocation: run conditions the record's fields
    /// cannot hold. Never a hostname or path.
    #[arg(long)]
    note: Option<String>,
}

#[derive(Args)]
struct BatchArgs {
    #[command(flatten)]
    c: Common,
    /// Distinct tasks (seeds seed..seed+samples).
    #[arg(long, default_value_t = 5)]
    samples: u64,
    /// Timed runs of each task.
    #[arg(long, default_value_t = 2)]
    reps: usize,
    /// Keep adding runs until the decode rate's 95% CI half-width is within this share of its median.
    #[arg(long)]
    until_rel_ci: Option<f64>,
    #[arg(long, default_value_t = 60)]
    max_runs: usize,
}

fn data_dir() -> anyhow::Result<PathBuf> {
    let d = std::env::var_os("BENCH_PRESS_DATA").context("set BENCH_PRESS_DATA to the materials store (see README)")?;
    Ok(PathBuf::from(d))
}

struct Task {
    id: String,
    prompt: String,
    /// What a correct answer is, for a person reading `one`'s output.
    expected: String,
    scorer: Scorer,
    thinking: bool,
    max_tokens: usize,
    prompt_tokens: usize,
    dataset_version: String,
}

enum Scorer {
    /// RULER's string_match_all over the whole output.
    MatchAll(Vec<String>),
    /// LiveBench's scorer for the task, over the answer after the thinking.
    LiveBench { task: String, release_date: String, ground_truth: String },
}

impl Scorer {
    /// (score, correct): correct is a full score.
    fn score(&self, output: &str) -> (f64, bool) {
        match self {
            Scorer::MatchAll(refs) => (score::string_match_all(output, refs), score::correct(output, refs)),
            Scorer::LiveBench { task, release_date, ground_truth } => {
                let s = livebench::score(task, release_date, ground_truth, livebench::final_answer(output)).unwrap_or(0.0);
                (s, s >= 1.0)
            }
        }
    }
}

enum Kind {
    Ruler { words: ruler::Words },
    LiveBench { questions: Vec<livebench::Question> },
}

struct Suite {
    tok: tokenizers::Tokenizer,
    kind: Kind,
    version: String,
    max_tokens: Option<usize>,
}

impl Suite {
    fn load(data: &Path, c: &Common) -> anyhow::Result<Suite> {
        let tok = tokenizers::Tokenizer::from_file(data.join("tokenizers/qwen3/tokenizer.json")).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        let (kind, version) = match c.suite.as_str() {
            "ruler-niah" => {
                let ww = data.join("ruler/wonderwords/wonderwords/assets");
                let words = ruler::Words::from_lists(&std::fs::read_to_string(ww.join("adjectivelist.txt"))?, &std::fs::read_to_string(ww.join("nounlist.txt"))?);
                (Kind::Ruler { words }, format!("ruler@{}+{}", provenance::git_commit(&data.join("ruler/RULER-src")), ruler::GENERATOR_VERSION))
            }
            "livebench-reasoning" => {
                let file = data.join("livebench/reasoning/data/test-00000-of-00001.parquet");
                let questions: Vec<livebench::Question> =
                    livebench::load(&file)?.into_iter().filter(|q| c.include_removed || q.removal_date.is_empty()).collect();
                if questions.is_empty() {
                    bail!("no questions in {}", file.display());
                }
                let sha = provenance::file_sha256(&file, data)?;
                let scorer = provenance::git_commit(&data.join("livebench/LiveBench-src"));
                let set = if c.include_removed { "all" } else { "live" };
                (Kind::LiveBench { questions }, format!("livebench-reasoning@{}+{set}+scorer@LiveBench-{scorer}", &sha[..12]))
            }
            other => bail!("unknown suite {other:?}: ruler-niah or livebench-reasoning"),
        };
        Ok(Suite { tok, kind, version, max_tokens: c.max_tokens })
    }

    fn count(&self, s: &str) -> usize {
        self.tok.encode(s, false).map(|e| e.len()).unwrap_or(0)
    }

    fn len(&self) -> usize {
        match &self.kind {
            Kind::Ruler { .. } => usize::MAX,
            Kind::LiveBench { questions } => questions.len(),
        }
    }

    fn task(&self, len: usize, seed: u64) -> anyhow::Result<Task> {
        let t = match &self.kind {
            Kind::Ruler { words } => {
                // Sized on the chat-templated prompt, so the template's tokens count against the length.
                let count = |s: &str| self.count(&template::qwen3(s, false, ""));
                let max_tokens = self.max_tokens.unwrap_or(ruler::TOKENS_TO_GENERATE);
                let s = ruler::generate(ruler::seq_len_for(len, max_tokens), seed, words, &count);
                let prompt = template::qwen3(&s.input, false, &s.answer_prefix);
                Task {
                    id: format!("niah_single_1/len{len}/seed{seed}"),
                    prompt_tokens: self.count(&prompt),
                    prompt,
                    expected: s.outputs.join(", "),
                    scorer: Scorer::MatchAll(s.outputs),
                    thinking: false,
                    max_tokens,
                    dataset_version: self.version.clone(),
                }
            }
            Kind::LiveBench { questions } => {
                let q = &questions[seed as usize % questions.len()];
                let prompt = template::qwen3(&q.prompt, true, "");
                Task {
                    id: format!("livebench/{}/{}", q.task, &q.question_id[..12.min(q.question_id.len())]),
                    prompt_tokens: self.count(&prompt),
                    prompt,
                    expected: q.ground_truth.clone(),
                    scorer: Scorer::LiveBench { task: q.task.clone(), release_date: q.release_date.clone(), ground_truth: q.ground_truth.clone() },
                    thinking: true,
                    max_tokens: self.max_tokens.unwrap_or(8192),
                    dataset_version: self.version.clone(),
                }
            }
        };
        if t.prompt_tokens + t.max_tokens > len {
            bail!("{}: prompt {} + max tokens {} = {} tokens, past --len {len}", t.id, t.prompt_tokens, t.max_tokens, t.prompt_tokens + t.max_tokens);
        }
        Ok(t)
    }
}

struct Ctx {
    rt: Box<dyn Runtime>,
    base: Record,
    out: PathBuf,
}

fn setup(c: &Common, data: &Path) -> anyhow::Result<Ctx> {
    let model_file = runtime::model_name(&c.model)?;
    let engine = c.runtime.engine();
    let openvino = matches!(c.runtime, Rt::Openvino);
    let container = engine.is_some() || openvino;
    let build_dir = matches!(c.runtime, Rt::LlamaContainer);
    if !container && !c.bin.is_file() {
        bail!("no runtime binary at {}", c.bin.display());
    }
    if build_dir && !c.bin.join("llama-server").is_file() {
        bail!("no llama-server in {}", c.bin.display());
    }
    if build_dir && c.image.is_none() {
        bail!("llama-container needs --image, the base image the build runs in");
    }
    // A container on the CPU gets no GPU at all. llama-server's own build can run so; OpenVINO only so.
    if container && !build_dir && !openvino && c.r#where == Where::Cpu {
        bail!("this container runtime runs here on a GPU only: pass --where gpu --card N");
    }
    if openvino && c.r#where == Where::Gpu {
        bail!("OpenVINO has no NVIDIA device: pass --where cpu");
    }
    if c.tokenizer.as_ref().is_some_and(|t| !t.is_dir()) {
        bail!("no tokenizer directory at {}", c.tokenizer.as_ref().unwrap().display());
    }
    let extra: Vec<String> = c.extra.as_deref().unwrap_or("").split_whitespace().map(String::from).collect();
    let rt: Box<dyn Runtime> = match c.runtime {
        Rt::Lemur => {
            let placement = vec!["--vram".into(), if c.r#where == Where::Gpu { c.layers.to_string() } else { "0".into() }];
            // --image: run the build in that base image, sealed off from the network, as rivals run.
            let sandbox = c.image.clone().map(|image| runtime::Sandbox {
                image,
                libs: c.lib.clone(),
                card: (c.r#where == Where::Gpu).then_some(c.card),
                name: format!("bench-press-lemur-{}", std::process::id()),
            });
            Box::new(runtime::Lemur { bin: c.bin.clone(), model: c.model.clone(), placement, extra, scratch: std::env::temp_dir().join("bench-press"), hide_gpu: c.r#where == Where::Cpu, ctx: c.len, caps: runtime::lemur_caps(&c.bin), sandbox })
        }
        Rt::LlamaServer => {
            let placement = vec!["-ngl".into(), if c.r#where == Where::Gpu { "999".into() } else { "0".into() }];
            let log = data.join("runs/logs").join(format!("llama-server-{}.log", std::process::id()));
            Box::new(runtime::LlamaServer::new(c.bin.clone(), c.model.clone(), placement, extra, c.len, c.port, log, c.r#where == Where::Cpu))
        }
        Rt::Vllm | Rt::Sglang | Rt::MistralRs | Rt::Ollama | Rt::LlamaContainer => {
            let e = engine.expect("a container runtime");
            let name = format!("bench-press-{}-{}", e.record_name().replace('.', ""), std::process::id());
            let log = data.join("runs/logs").join(format!("{name}.log"));
            let scratch = std::env::temp_dir().join("bench-press");
            let image = if build_dir { c.image.clone().unwrap_or_default() } else { c.bin.to_string_lossy().into_owned() };
            let card = (c.r#where == Where::Gpu).then_some(c.card);
            let mut s = bench_press::served::Served::new(e, image, c.model.clone(), c.tokenizer.clone(), card, c.len, extra, name, log, scratch);
            if build_dir {
                s.build_dir = Some(c.bin.clone());
                s.libs = c.lib.clone();
            }
            Box::new(s)
        }
        Rt::Openvino => Box::new(bench_press::openvino::OpenVino {
            image: c.bin.to_string_lossy().into_owned(),
            model: c.model.clone(),
            name: format!("bench-press-openvino-{}", std::process::id()),
            scratch: std::env::temp_dir().join("bench-press"),
        }),
    };
    let (runtime_version, runtime_commit) = if openvino {
        let (id, version) = bench_press::openvino::image_identity(&c.bin.to_string_lossy())?;
        (version, id)
    } else if build_dir {
        // The build is the runtime, named as llama-server names itself; the base image is only where it runs.
        let server = c.bin.join("llama-server");
        let v = provenance::version_with_libs(&server);
        (v.clone(), provenance::runtime_commit(provenance::git_commit(&server), &v))
    } else if let Some(e) = engine {
        let (digest, version) = bench_press::served::image_identity(e, &c.bin.to_string_lossy(), c.card)?;
        (version, digest)
    } else {
        let v = provenance::version_of(&c.bin);
        (v.clone(), provenance::runtime_commit(provenance::git_commit(&c.bin), &v))
    };
    eprintln!("bench-press: hashing {model_file} (cached after the first time)…");
    let base = Record {
        schema: record::SCHEMA,
        started_utc: String::new(),
        runtime: rt.name().into(),
        runtime_commit,
        runtime_version,
        model_file,
        model_sha256: provenance::model_sha256(&c.model, data)?,
        machine_class: c.machine_class.clone(),
        placement: if c.r#where == Where::Gpu { "gpu".into() } else { "cpu".into() },
        ctx: c.len,
        suite: c.suite.clone(),
        task_id: String::new(),
        dataset_version: String::new(),
        flags: rt.flags(),
        thinking: false,
        max_tokens: 0,
        prompt_tokens: 0,
        runtime_prompt_tokens: None,
        status: String::new(),
        exit_code: None,
        error: None,
        warmup: false,
        correct: false,
        score: 0.0,
        timings: None,
        output_sha256: String::new(),
        output: String::new(),
        note: c.note.clone(),
        vram: None,
        ignore_eos: c.ignore_eos,
        experts: None,
    };
    let out = c.out.clone().unwrap_or_else(|| data.join("runs").join(format!("{}.jsonl", c.suite)));
    Ok(Ctx { rt, base, out })
}

fn run_task(ctx: &mut Ctx, t: &Task, warmup: bool) -> anyhow::Result<Record> {
    let started = provenance::utc_now();
    let sampler = (ctx.base.placement == "gpu" && ctx.rt.vram_is_sampled()).then(bench_press::vram::Sampler::start);
    let o = ctx.rt.run(&runtime::Request { prompt: &t.prompt, max_tokens: t.max_tokens, ignore_eos: ctx.base.ignore_eos }, t.prompt_tokens);
    let vram = sampler.and_then(|s| s.stop());
    let o = o?;
    let (sc, full) = t.scorer.score(&o.output);
    let r = Record {
        started_utc: started,
        task_id: t.id.clone(),
        dataset_version: t.dataset_version.clone(),
        max_tokens: t.max_tokens,
        prompt_tokens: t.prompt_tokens,
        runtime_prompt_tokens: o.runtime_prompt_tokens,
        status: o.status.into(),
        exit_code: o.exit_code,
        error: o.error,
        warmup,
        correct: o.status == "ok" && full,
        thinking: t.thinking,
        score: sc,
        timings: o.timings,
        output_sha256: provenance::sha256_hex(o.output.as_bytes()),
        output: o.output,
        vram,
        experts: o.experts,
        ..ctx.base.clone()
    };
    record::append(&ctx.out, &r)?;
    Ok(r)
}

/// Held for the whole bench, so no lemur story test runs this model between the timed runs:
/// the same lock file lemur's bench/headtohead.py and story::model_lock take.
fn model_lock(model: &Path) -> anyhow::Result<std::fs::File> {
    let name = model.file_name().unwrap_or_default().to_string_lossy();
    let f = std::fs::OpenOptions::new().create(true).append(true).open(std::env::temp_dir().join(format!("lemur-story-{name}.lock")))?;
    f.lock()?;
    Ok(f)
}

fn line(r: &Record) -> String {
    let t = r.timings.as_ref();
    let f = |x: Option<f64>| x.map_or("-".into(), |v| format!("{v:.2}"));
    format!(
        "{:<8} {:<28} {:<7} correct={:<5} prompt_tok={} prompt_tok/s={} decode_tok/s={} ttft_s={} e2e_s={} gen={}",
        r.runtime, r.task_id, r.status, r.correct, r.prompt_tokens,
        f(t.and_then(|t| t.prompt_tokens_per_s)), f(t.map(|t| t.decode_tokens_per_s)),
        f(t.map(|t| t.ttft_s)), f(t.map(|t| t.e2e_s)), t.map_or(0, |t| t.generated_tokens)
    ) + &r.vram.as_ref().map_or(String::new(), |v| {
        let others: Vec<String> = v.others.iter().map(|(pid, (n, m))| format!("{n}:{pid}:{m}")).collect();
        format!(" vram_peak_mib={} others=[{}]", v.peak_mib, others.join(","))
    })
}

fn one(c: &Common) -> anyhow::Result<ExitCode> {
    let data = data_dir()?;
    let suite = Suite::load(&data, c)?;
    let t = suite.task(c.len, c.seed)?;
    let _lock = model_lock(&c.model)?;
    let mut ctx = setup(c, &data)?;
    eprintln!("bench-press: {} on {} — {} ({} prompt tokens)", ctx.base.runtime, ctx.base.model_file, t.id, t.prompt_tokens);
    let r = run_task(&mut ctx, &t, false)?;
    println!("expected: {}", t.expected);
    println!("answer:   {}", r.output.trim());
    if let Some(e) = &r.error {
        println!("error:    {e}");
    }
    println!("{}", line(&r));
    println!("record → {}", ctx.out.display());
    Ok(match (r.status.as_str(), r.correct) {
        ("ok", true) => ExitCode::SUCCESS,
        ("ok", false) => ExitCode::from(1),
        _ => ExitCode::from(2),
    })
}

fn batch(b: &BatchArgs) -> anyhow::Result<ExitCode> {
    let data = data_dir()?;
    let suite = Suite::load(&data, &b.c)?;
    let n = (b.samples.max(1) as usize).min(suite.len()) as u64;
    let tasks: Vec<Task> = (0..n).map(|i| suite.task(b.c.len, b.c.seed + i)).collect::<anyhow::Result<_>>()?;
    let _lock = model_lock(&b.c.model)?;
    let mut ctx = setup(&b.c, &data)?;
    eprintln!("bench-press: {} on {} — {} tasks × {} reps → {}", ctx.base.runtime, ctx.base.model_file, tasks.len(), b.reps, ctx.out.display());
    let w = run_task(&mut ctx, &tasks[0], true)?;
    eprintln!("warm-up  {}", line(&w));
    let mut runs = Vec::new();
    let planned = tasks.len() * b.reps.max(1);
    let mut i = 0usize;
    loop {
        let r = run_task(&mut ctx, &tasks[i % tasks.len()], false)?;
        eprintln!("[{:>3}] {}", i + 1, line(&r));
        runs.push(r);
        i += 1;
        if i < planned {
            continue;
        }
        let Some(target) = b.until_rel_ci else { break };
        let d: Vec<f64> = runs.iter().filter_map(|r| r.timings.as_ref()).map(|t| t.decode_tokens_per_s).collect();
        let reached = stats::summarize(&d).and_then(|s| s.rel_halfwidth).is_some_and(|h| h <= target);
        if reached || i >= b.max_runs {
            if !reached {
                eprintln!("bench-press: stopped at --max-runs {} before the decode CI reached ±{:.1}%", b.max_runs, target * 100.0);
            }
            break;
        }
    }
    print!("{}", report(&runs));
    println!("records → {}", ctx.out.display());
    Ok(if runs.iter().all(|r| r.correct) { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

fn report(runs: &[Record]) -> String {
    let mut groups: BTreeMap<String, Vec<&Record>> = BTreeMap::new();
    for r in runs.iter().filter(|r| !r.warmup) {
        let k = format!("{} {} · {} · {} {} · {} · ctx {}", r.runtime, r.runtime_commit, r.model_file, r.machine_class, r.placement, r.suite, r.ctx);
        groups.entry(k).or_default().push(r);
    }
    let mut s = String::new();
    for (k, rs) in groups {
        let ok = rs.iter().filter(|r| r.correct).count();
        let refused = rs.iter().filter(|r| r.status == "refused").count();
        let failed = rs.iter().filter(|r| r.status == "failed").count();
        let verdict = if ok == rs.len() { "PASS" } else { "FAIL" };
        s += &format!("\n## {k}\ncorrect {ok}/{} {verdict}  (refused {refused}, failed {failed})\n", rs.len());
        s += "| metric | n | median | 95% CI | ±% | min–max |\n|---|---|---|---|---|---|\n";
        let t: Vec<_> = rs.iter().filter(|r| r.status == "ok").filter_map(|r| r.timings.as_ref()).collect();
        let metrics: [(&str, Vec<f64>); 4] = [
            ("prompt tok/s", t.iter().filter_map(|t| t.prompt_tokens_per_s).collect()),
            ("decode tok/s", t.iter().map(|t| t.decode_tokens_per_s).collect()),
            ("TTFT s", t.iter().map(|t| t.ttft_s).collect()),
            ("end-to-end s", t.iter().map(|t| t.e2e_s).collect()),
        ];
        for (name, xs) in metrics {
            if let Some(m) = stats::summarize(&xs) {
                let ci = m.ci95.map_or("n<6".into(), |(a, b)| format!("{a:.2}–{b:.2}"));
                let pct = m.rel_halfwidth.map_or("-".into(), |h| format!("{:.1}", h * 100.0));
                s += &format!("| {name} | {} | {:.2} | {ci} | {pct} | {:.2}–{:.2} |\n", m.n, m.median, m.min, m.max);
            }
        }
    }
    s
}

fn main() -> ExitCode {
    let r = match Cli::parse().cmd {
        Cmd::One(c) => one(&c),
        Cmd::Batch(b) => batch(&b),
        Cmd::Chart(a) => chart(&a),
        Cmd::Board { data, source, out } => board(&data, &source, &out),
        Cmd::Summarize { files } => (|| {
            let mut all = Vec::new();
            for f in &files {
                all.extend(record::read_all(f)?);
            }
            print!("{}", report(&all));
            Ok(ExitCode::SUCCESS)
        })(),
    };
    r.unwrap_or_else(|e| {
        eprintln!("bench-press: {e:#}");
        ExitCode::from(3)
    })
}
