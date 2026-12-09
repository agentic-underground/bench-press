//! The README speed chart: for one model on one machine, a line per runtime of decode tok/s (left
//! panel) and prompt tok/s (right panel) against prompt size in tokens. Drawn as a self-contained SVG
//! from run records alone: no scripts, no external fonts, light and dark mode by media query.
//!
//! Rules it keeps (agreed with lemur's LEAD, 2026-12-09):
//! - the title names the machine; records from any other machine class are never drawn;
//! - a line is one runtime at one version: the version of its most recent record, older ones dropped;
//! - partial data is said, not left silent: every legend entry gives "k of N sizes", and a runtime
//!   with no data yet is listed as "not yet measured";
//! - nothing from a record's free text (note, flags, output) is drawn, so no host, path or user name
//!   can reach the picture.
//!
//! Colours are the validated categorical palette (dataviz skill), in a fixed order by runtime, so a
//! runtime keeps its colour when others are added. Light-mode slots 2–5 sit under 3:1 contrast, so
//! every line also carries its own marker shape and a direct label at its last point.

use crate::record::Record;
use std::collections::BTreeMap;
use std::fmt::Write;

/// Every runtime in the field (docs/RUNTIMES.md), in palette order: (record name, display name).
pub const FIELD: [(&str, &str); 8] = [
    ("lemur", "lemur"),
    ("llama.cpp", "llama.cpp"),
    ("ollama", "Ollama"),
    ("vllm", "vLLM"),
    ("sglang", "SGLang"),
    ("exllamav3", "ExLlamaV3"),
    ("mistral.rs", "mistral.rs"),
    ("openvino", "OpenVINO GenAI"),
];
/// The dark steps of the validated palette, checked against SURFACE: all eight clear 3:1, worst
/// adjacent colour-blind separation ΔE 10.1 (validate_palette.js, 2026-12-09).
pub(crate) const SERIES: [&str; 8] = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
pub(crate) const SURFACE: &str = "#0d0b26";

/// One measured prompt size on one line: medians over the runs at that size.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub prompt_tokens: usize,
    pub decode: f64,
    pub prefill: Option<f64>,
    pub n: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub runtime: String,
    pub version: String,
    pub points: Vec<Point>,
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = xs.len() / 2;
    if xs.len() % 2 == 1 { xs[m] } else { (xs[m - 1] + xs[m]) / 2.0 }
}

/// A run's configuration: its flags without the context size (`--ctx N`, `-c N`), which follows the
/// prompt size and so differs along one line by design. Two runs on one line share this exactly.
pub fn config(flags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for f in flags {
        if skip {
            skip = false;
        } else if f == "--ctx" || f == "-c" {
            skip = true;
        } else {
            out.push(f.clone());
        }
    }
    out
}

/// The lines for `model_file` on `machine_class`. A run counts only if it finished (`ok`), answered
/// correctly, was not a warm-up, and was a forced-length generation (`ignore_eos`), the decode
/// measurement. A runtime is kept at the version AND configuration of its latest such run: an
/// experiment at the same commit with other flags (say `--vram-experts 0`) never joins the line.
pub fn lines(records: &[Record], model_file: &str, machine_class: &str) -> Vec<Line> {
    let usable: Vec<&Record> = records
        .iter()
        .filter(|r| r.model_file == model_file && r.machine_class == machine_class)
        .filter(|r| r.status == "ok" && r.correct && !r.warmup && r.ignore_eos && r.timings.is_some())
        .collect();
    let mut out = Vec::new();
    for (name, _) in FIELD {
        let mine: Vec<&&Record> = usable.iter().filter(|r| r.runtime == name).collect();
        let Some(latest) = mine.iter().max_by(|a, b| a.started_utc.cmp(&b.started_utc)) else { continue };
        let version = latest.runtime_commit.clone();
        let cfg = config(&latest.flags);
        let mut by_size: BTreeMap<usize, Vec<&Record>> = BTreeMap::new();
        for r in mine.iter().filter(|r| r.runtime_commit == version && config(&r.flags) == cfg) {
            by_size.entry(r.prompt_tokens).or_default().push(r);
        }
        let points = by_size
            .into_iter()
            .map(|(size, rs)| {
                let t: Vec<_> = rs.iter().map(|r| r.timings.as_ref().unwrap()).collect();
                let pre: Vec<f64> = t.iter().filter_map(|t| t.prompt_tokens_per_s).collect();
                Point {
                    prompt_tokens: size,
                    decode: median(t.iter().map(|t| t.decode_tokens_per_s).collect()),
                    prefill: if pre.is_empty() { None } else { Some(median(pre)) },
                    n: rs.len(),
                }
            })
            .collect();
        // A commit is shown as git shows it short; the record keeps the full one.
        let version = version.chars().take(7).collect();
        out.push(Line { runtime: name.to_string(), version, points });
    }
    out
}

/// What the chart says about itself, besides the data.
pub struct Labels<'a> {
    /// Model, quant and machine, e.g. "Qwen3-30B-A3B · Q8_0 GGUF · one RTX 3090 24 GB".
    pub title: &'a str,
    /// The prompt sizes the suite measures; "k of N sizes" counts against these.
    pub sizes: &'a [usize],
    /// Conditions, e.g. "single stream · 256 tokens forced · f32 KV · median of n=3".
    pub conditions: &'a str,
    /// The date of the newest run, YYYY-MM-DD.
    pub date: &'a str,
}

pub(crate) fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn size_label(n: usize) -> String {
    if n >= 1000 {
        // Thousands of tokens, as a reader counts them: 16 128 is "16.1k", not 15.8 kibi-tokens.
        let k = n as f64 / 1000.0;
        if (k - k.round()).abs() < 0.05 { format!("{}k", k.round()) } else { format!("{k:.1}k") }
    } else {
        n.to_string()
    }
}

/// A marker of shape `slot` centred on (x, y), about 8 px across, ringed in the surface colour.
fn marker(slot: usize, x: f64, y: f64, tip: &str) -> String {
    let r = 4.5;
    let shape = match slot {
        0 => format!(r#"<circle cx="{x:.1}" cy="{y:.1}" r="{r}"/>"#),
        1 => format!(r#"<rect x="{:.1}" y="{:.1}" width="8" height="8"/>"#, x - 4.0, y - 4.0),
        2 => format!(r#"<path d="M{x:.1} {:.1}L{:.1} {:.1}L{:.1} {:.1}Z"/>"#, y - 5.5, x + 5.0, y + 3.5, x - 5.0, y + 3.5),
        3 => format!(r#"<path d="M{x:.1} {:.1}L{:.1} {y:.1}L{x:.1} {:.1}L{:.1} {y:.1}Z"/>"#, y - 5.5, x + 5.5, y + 5.5, x - 5.5),
        4 => format!(r#"<path d="M{x:.1} {:.1}L{:.1} {:.1}L{:.1} {:.1}Z"/>"#, y + 5.5, x + 5.0, y - 3.5, x - 5.0, y - 3.5),
        5 => format!(r#"<circle cx="{x:.1}" cy="{y:.1}" r="{r}" class="hollow"/>"#),
        6 => format!(r#"<rect x="{:.1}" y="{:.1}" width="8" height="8" class="hollow"/>"#, x - 4.0, y - 4.0),
        _ => format!(r#"<path d="M{x:.1} {:.1}L{:.1} {y:.1}L{x:.1} {:.1}L{:.1} {y:.1}Z" class="hollow"/>"#, y - 5.5, x + 5.5, y + 5.5, x - 5.5),
    };
    format!("<g><title>{}</title>{shape}</g>", esc(tip))
}

struct Panel {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    lo: f64,
    hi: f64,
    log_y: bool,
}

impl Panel {
    fn y(&self, v: f64) -> f64 {
        let f = if self.log_y { (v.log10() - self.lo.log10()) / (self.hi.log10() - self.lo.log10()) } else { (v - self.lo) / (self.hi - self.lo) };
        self.y1 - f * (self.y1 - self.y0)
    }
}

fn nice_step(range: f64) -> f64 {
    let raw = range / 5.0;
    let p = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * p).find(|s| *s >= raw).unwrap()
}

/// The SVG. Lines for runtimes outside FIELD are ignored; FIELD runtimes without a line are listed
/// as not yet measured.
pub fn svg(lines: &[Line], l: &Labels) -> String {
    const W: f64 = 1072.0;
    const H: f64 = 470.0;
    let (top, bottom) = (150.0, 380.0);
    let lo_size = *l.sizes.iter().min().unwrap_or(&256) as f64 / 1.6;
    let hi_size = *l.sizes.iter().max().unwrap_or(&16384) as f64 * 1.6;
    let x_of = |p: &Panel, n: f64| p.x0 + (n.log2() - lo_size.log2()) / (hi_size.log2() - lo_size.log2()) * (p.x1 - p.x0);

    let all: Vec<&Point> = lines.iter().flat_map(|ln| ln.points.iter()).collect();
    let dmax = all.iter().map(|p| p.decode).fold(0.0, f64::max);
    let dstep = nice_step(if dmax > 0.0 { dmax * 1.1 } else { 50.0 });
    let dhi = (if dmax > 0.0 { dmax * 1.1 } else { 50.0 } / dstep).ceil() * dstep;
    let pre: Vec<f64> = all.iter().filter_map(|p| p.prefill).filter(|v| *v > 0.0).collect();
    let plo = 10f64.powf(pre.iter().cloned().fold(f64::INFINITY, f64::min).log10().floor().min(1.0));
    let phi = 10f64.powf(pre.iter().cloned().fold(0.0, f64::max).log10().ceil().max(2.0));
    let panels = [
        ("Decode tok/s, after a prompt of this size", Panel { x0: 70.0, x1: 450.0, y0: top, y1: bottom, lo: 0.0, hi: dhi, log_y: false }),
        ("Prompt (prefill) tok/s, log scale", Panel { x0: 600.0, x1: 980.0, y0: top, y1: bottom, lo: plo, hi: phi, log_y: true }),
    ];

    let mut s = String::new();
    // lemur's house style (publish/public/*.svg): its own dark surface, so it reads the same in either
    // GitHub theme; no media query, no script, a system monospace stack.
    let css: String = SERIES
        .iter()
        .enumerate()
        .map(|(i, c)| format!(".s{i}{{stroke:{c};fill:{c}}} .s{i} .hollow{{stroke:{c};fill:{SURFACE}}}\n"))
        .collect();
    let _ = write!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">
<title id="t">{title}: decode and prompt speed against prompt size, by runtime</title>
<desc id="d">One line per runtime; docs/bench.md holds the same numbers with each run's conditions.</desc>
<style>
.bg{{fill:{SURFACE}}} .head{{fill:#ff3f7a}} .ink{{fill:#b9a7e8}} .ink2{{fill:#8f7fc4}} .grid{{stroke:#1f1a4d;stroke-width:1}} .axis{{stroke:#5e2a8c;stroke-width:1}}
.line{{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}} .pts *{{stroke:{SURFACE};stroke-width:2}}
.none{{fill:none;stroke:#5e2a8c;stroke-width:1.5;stroke-dasharray:3 3}}
{css}.pts .hollow{{stroke-width:2.5}}
</style>
<rect class="bg" width="{W}" height="{H}"/>
<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">
<text class="head" x="24" y="34" font-size="18" font-weight="700" letter-spacing="1.5">{title}</text>
<text class="ink" x="24" y="56" font-size="11">tokens per second against prompt size · one request at a time · higher is better</text>
"#,
        title = esc(l.title)
    );

    // Legend: every runtime in the field, in palette order, saying how much of it is measured.
    for (i, (name, display)) in FIELD.iter().enumerate() {
        let (col, row) = (i % 4, i / 4);
        let (x, y) = (24.0 + col as f64 * 262.0, 84.0 + row as f64 * 24.0);
        let line = lines.iter().find(|ln| ln.runtime == *name && !ln.points.is_empty());
        match line {
            Some(ln) => {
                let k = l.sizes.iter().filter(|z| ln.points.iter().any(|p| p.prompt_tokens == **z)).count();
                let _ = write!(
                    s,
                    r#"<line class="line" stroke="{}" x1="{x}" y1="{y}" x2="{}" y2="{y}"/><g class="pts s{i}">{}</g><text class="ink" x="{}" y="{}" font-size="11">{} <tspan class="ink2">{} · {k} of {} sizes</tspan></text>
"#,
                    SERIES[i],
                    x + 24.0,
                    marker(i, x + 12.0, y, display),
                    x + 32.0,
                    y + 4.5,
                    esc(display),
                    esc(&ln.version),
                    l.sizes.len()
                );
            }
            None => {
                let _ = write!(
                    s,
                    r#"<line class="none" x1="{x}" y1="{y}" x2="{}" y2="{y}"/><text class="ink2" x="{}" y="{}" font-size="11">{} · not yet measured</text>
"#,
                    x + 24.0,
                    x + 32.0,
                    y + 4.5,
                    esc(display)
                );
            }
        }
    }

    for (pi, (heading, p)) in panels.iter().enumerate() {
        let _ = write!(s, r#"<text class="ink" x="{}" y="{}" font-size="12" font-weight="700">{}</text>
"#, p.x0, top - 14.0, esc(heading));
        // Gridlines and y ticks.
        let ticks: Vec<f64> = if p.log_y {
            let mut t = Vec::new();
            let mut d = p.lo;
            while d <= p.hi * 1.0001 {
                t.push(d);
                d *= 10.0;
            }
            t
        } else {
            let st = nice_step(p.hi);
            (0..).map(|k| k as f64 * st).take_while(|v| *v <= p.hi + 1e-9).collect()
        };
        for v in ticks {
            let y = p.y(v);
            let lab = if v >= 1000.0 { format!("{}k", v / 1000.0) } else { format!("{v}") };
            let _ = write!(s, r#"<line class="grid" x1="{}" y1="{y:.1}" x2="{}" y2="{y:.1}"/><text class="ink2" x="{}" y="{:.1}" font-size="11" text-anchor="end">{lab}</text>
"#, p.x0, p.x1, p.x0 - 8.0, y + 4.0);
        }
        let _ = write!(s, r#"<line class="axis" x1="{}" y1="{}" x2="{}" y2="{}"/>
"#, p.x0, p.y1, p.x1, p.y1);
        for z in l.sizes {
            let x = x_of(p, *z as f64);
            let _ = write!(s, r#"<line class="axis" x1="{x:.1}" y1="{}" x2="{x:.1}" y2="{}"/><text class="ink2" x="{x:.1}" y="{}" font-size="11" text-anchor="middle">{}</text>
"#, p.y1, p.y1 + 5.0, p.y1 + 20.0, size_label(*z));
        }
        let _ = write!(s, r#"<text class="ink2" x="{}" y="{}" font-size="11" text-anchor="middle">prompt size (tokens)</text>
"#, (p.x0 + p.x1) / 2.0, p.y1 + 40.0);

        // The lines, then their markers, then the direct labels pushed apart so none collide.
        let mut labels: Vec<(f64, f64, usize, String)> = Vec::new();
        let mut any = false;
        for (i, (name, display)) in FIELD.iter().enumerate() {
            let Some(ln) = lines.iter().find(|ln| ln.runtime == *name) else { continue };
            let pts: Vec<(f64, f64, &Point)> = ln
                .points
                .iter()
                .filter_map(|q| {
                    let v = if pi == 0 { Some(q.decode) } else { q.prefill.filter(|v| *v > 0.0) };
                    v.map(|v| (x_of(p, q.prompt_tokens as f64), p.y(v), q))
                })
                .collect();
            if pts.is_empty() {
                continue;
            }
            any = true;
            let d: String = pts.iter().enumerate().map(|(k, (x, y, _))| format!("{}{x:.1} {y:.1}", if k == 0 { "M" } else { "L" })).collect();
            // The stroke is an attribute, never a series class: the class also sets fill, which
            // would close the polyline into a filled shape.
            let _ = write!(s, r#"<path class="line" stroke="{}" d="{d}"/><g class="pts s{i}">"#, SERIES[i]);
            for (x, y, q) in &pts {
                let v = if pi == 0 { q.decode } else { q.prefill.unwrap() };
                s += &marker(i, *x, *y, &format!("{display} {}: {:.1} tok/s at {} prompt tokens (median of {})", ln.version, v, q.prompt_tokens, q.n));
            }
            s += "</g>\n";
            let (x, y, _) = pts.last().unwrap();
            labels.push((*x + 9.0, *y, i, display.to_string()));
        }
        labels.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        for k in 1..labels.len() {
            if labels[k].1 - labels[k - 1].1 < 14.0 {
                labels[k].1 = labels[k - 1].1 + 14.0;
            }
        }
        for (x, y, _, name) in labels {
            let _ = write!(s, r#"<text class="ink" x="{x:.1}" y="{:.1}" font-size="11">{}</text>
"#, y + 4.0, esc(&name));
        }
        if !any {
            let _ = write!(s, r#"<text class="ink2" x="{}" y="{}" font-size="11" text-anchor="middle">no runs yet</text>
"#, (p.x0 + p.x1) / 2.0, (p.y0 + p.y1) / 2.0);
        }
    }

    let _ = write!(
        s,
        r#"<text class="ink2" x="24" y="{}" font-size="11">{} · newest run {}</text>
<text class="ink2" x="24" y="{}" font-size="11">drawn by bench-press from its run records · a run counts only if its answer was correct</text>
</g>
</svg>
"#,
        H - 30.0,
        esc(l.conditions),
        esc(l.date),
        H - 14.0
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::Timings;

    fn rec(runtime: &str, commit: &str, when: &str, machine: &str, prompt: usize, decode: f64, prefill: f64) -> Record {
        let base = r#"{"schema":1,"started_utc":"","runtime":"","runtime_commit":"","runtime_version":"","model_file":"Qwen3-30B-A3B-Q8_0.gguf","model_sha256":"ab","machine_class":"","placement":"gpu","ctx":4096,"suite":"ruler-niah","task_id":"t","dataset_version":"d","flags":["--secret-path /home/someone/x"],"thinking":false,"max_tokens":256,"prompt_tokens":0,"runtime_prompt_tokens":null,"status":"ok","exit_code":0,"error":null,"warmup":false,"correct":true,"score":1.0,"timings":null,"output_sha256":"x","output":"5193295","ignore_eos":true,"note":"ran on secret-box.example by someone"}"#;
        let mut r: Record = serde_json::from_str(base).unwrap();
        r.runtime = runtime.into();
        r.runtime_commit = commit.into();
        r.started_utc = when.into();
        r.machine_class = machine.into();
        r.prompt_tokens = prompt;
        r.timings = Some(Timings {
            load_s: None,
            ttft_s: 1.0,
            e2e_s: 2.0,
            prompt_tokens_per_s: Some(prefill),
            decode_tokens_per_s: decode,
            generated_tokens: 256,
            source: "test".into(),
            client_decode_tokens_per_s: None,
        });
        r
    }

    #[test]
    fn a_line_is_one_runtime_at_its_latest_version_with_medians_per_size() {
        let rs = vec![
            rec("lemur", "old", "2026-12-08T10:00:00Z", "3090", 240, 41.0, 100.0),
            rec("lemur", "new", "2026-12-09T10:00:00Z", "3090", 240, 50.0, 300.0),
            rec("lemur", "new", "2026-12-09T10:01:00Z", "3090", 240, 52.0, 310.0),
            rec("lemur", "new", "2026-12-09T10:02:00Z", "3090", 240, 60.0, 320.0),
            rec("lemur", "new", "2026-12-09T10:03:00Z", "3090", 3840, 30.0, 500.0),
        ];
        let ls = lines(&rs, "Qwen3-30B-A3B-Q8_0.gguf", "3090");
        assert_eq!(ls.len(), 1);
        assert_eq!(ls[0].version, "new", "the older version's run is dropped, not mixed in");
        assert_eq!(ls[0].points[0], Point { prompt_tokens: 240, decode: 52.0, prefill: Some(310.0), n: 3 });
        assert_eq!(ls[0].points[1].prompt_tokens, 3840);
    }

    #[test]
    fn another_machine_a_wrong_answer_a_warmup_and_an_unforced_run_are_never_drawn() {
        let mut wrong = rec("lemur", "a", "2026-12-09T10:00:00Z", "3090", 1024, 99.0, 1.0);
        wrong.correct = false;
        let mut warm = rec("lemur", "a", "2026-12-09T10:00:00Z", "3090", 1024, 99.0, 1.0);
        warm.warmup = true;
        let mut free = rec("lemur", "a", "2026-12-09T10:00:00Z", "3090", 1024, 99.0, 1.0);
        free.ignore_eos = false;
        let other = rec("lemur", "a", "2026-12-09T10:00:00Z", "3060", 1024, 99.0, 1.0);
        let good = rec("lemur", "a", "2026-12-09T10:00:00Z", "3090", 240, 40.0, 1.0);
        let ls = lines(&[wrong, warm, free, other, good], "Qwen3-30B-A3B-Q8_0.gguf", "3090");
        assert_eq!(ls[0].points.len(), 1);
        assert_eq!(ls[0].points[0].decode, 40.0);
    }

    fn labels() -> Labels<'static> {
        Labels { title: "Qwen3-30B-A3B · Q8_0 GGUF · one RTX 3090 24 GB", sizes: &[240, 1024, 3840, 16128], conditions: "256 tokens forced", date: "2026-12-09" }
    }

    #[test]
    fn partial_data_is_said_and_absent_runtimes_are_listed() {
        let rs = vec![
            rec("lemur", "ffd9621", "2026-12-09T10:00:00Z", "3090", 240, 41.0, 100.0),
            rec("lemur", "ffd9621", "2026-12-09T10:00:00Z", "3090", 3840, 30.0, 400.0),
            rec("llama.cpp", "aa16847", "2026-12-09T10:00:00Z", "3090", 240, 29.9, 2000.0),
        ];
        let out = svg(&lines(&rs, "Qwen3-30B-A3B-Q8_0.gguf", "3090"), &labels());
        assert!(out.contains("ffd9621 · 2 of 4 sizes"), "lemur's partial coverage is stated");
        assert!(out.contains("aa16847 · 1 of 4 sizes"));
        for absent in ["vLLM", "SGLang", "ExLlamaV3", "mistral.rs", "OpenVINO GenAI", "Ollama"] {
            assert!(out.contains(&format!("{absent} · not yet measured")), "{absent} is listed as not yet measured");
        }
        assert!(out.contains("one RTX 3090 24 GB"), "the machine is in the title");
    }

    #[test]
    fn no_free_text_from_a_record_reaches_the_picture() {
        let rs = vec![rec("lemur", "ffd9621", "2026-12-09T10:00:00Z", "3090", 240, 41.0, 100.0)];
        let out = svg(&lines(&rs, "Qwen3-30B-A3B-Q8_0.gguf", "3090"), &labels());
        for leak in ["secret-box", "someone", "/home/"] {
            assert!(!out.contains(leak), "{leak} leaked into the SVG");
        }
    }

    #[test]
    fn an_experiment_at_the_same_commit_with_other_flags_never_joins_the_line() {
        let flags = |cache: &str, ctx: &str| -> Vec<String> {
            ["run", "--ctx", ctx, "--vram", "48", "--vram-experts", cache].iter().map(|s| s.to_string()).collect()
        };
        let mut cached = rec("lemur", "dc628a7218fc", "2026-12-08T18:55:00Z", "3090", 240, 41.0, 28.0);
        cached.flags = flags("8", "512");
        let mut longer = rec("lemur", "dc628a7218fc", "2026-12-08T18:56:00Z", "3090", 3840, 25.8, 63.0);
        longer.flags = flags("8", "4096");
        let mut no_cache = rec("lemur", "dc628a7218fc", "2026-12-08T18:50:00Z", "3090", 240, 21.4, 28.0);
        no_cache.flags = flags("0", "512");
        let ls = lines(&[cached, longer, no_cache], "Qwen3-30B-A3B-Q8_0.gguf", "3090");
        assert_eq!(ls[0].points[0].decode, 41.0, "the no-cache run is not averaged into the 240 point");
        assert_eq!(ls[0].points[0].n, 1);
        assert_eq!(ls[0].points.len(), 2, "a different --ctx along the line is the same configuration");
        assert_eq!(ls[0].version, "dc628a7", "a commit is shown short");
    }

    #[test]
    fn a_line_is_a_stroke_never_a_filled_shape() {
        let rs = vec![
            rec("lemur", "ffd9621", "2026-12-09T10:00:00Z", "3090", 240, 41.0, 100.0),
            rec("lemur", "ffd9621", "2026-12-09T10:01:00Z", "3090", 3840, 30.0, 400.0),
        ];
        let out = svg(&lines(&rs, "Qwen3-30B-A3B-Q8_0.gguf", "3090"), &labels());
        let paths: Vec<&str> = out.lines().filter(|l| l.contains(r#"<path class="line""#)).collect();
        assert_eq!(paths.len(), 2, "one line per panel");
        for p in paths {
            assert!(!p.contains("class=\"line s"), "a series class would fill the line: {p}");
        }
    }

    #[test]
    fn sizes_are_labelled_in_thousands_of_tokens() {
        assert_eq!(size_label(240), "240");
        assert_eq!(size_label(1024), "1k");
        assert_eq!(size_label(3840), "3.8k");
        assert_eq!(size_label(16128), "16.1k");
    }

    #[test]
    fn an_empty_chart_still_draws_and_says_so() {
        let out = svg(&[], &labels());
        assert!(out.starts_with("<svg") && out.trim_end().ends_with("</svg>"));
        assert_eq!(out.matches("no runs yet").count(), 2);
        assert_eq!(out.matches("not yet measured").count(), 8);
    }
}
