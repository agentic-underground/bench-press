//! The "who is faster" board: every published race as a row of bars, one per runtime that ran it,
//! scaled within its row, with the faster runtime and its margin named in words. Drawn as a
//! self-contained SVG from a small JSON file of PUBLISHED numbers.
//!
//! The one rule it enforces: **every number on the board appears, character for character, in the
//! source document** (lemur's docs/bench.md). `check` refuses the board otherwise, so a cell can
//! never be typed in without a published row behind it.
//!
//! Losses are drawn exactly like wins: the row's verdict names whichever runtime is faster.

use crate::chart::{esc, FIELD, SERIES, SURFACE};
use serde::Deserialize;
use std::fmt::Write;

#[derive(Deserialize, Debug, Clone)]
pub struct Board {
    pub title: String,
    pub subtitle: String,
    /// Footnote: conditions and where every number comes from, in public words.
    pub footnote: String,
    pub groups: Vec<Group>,
    /// Runtime record name → why it is on no row, e.g. "needs EXL3 weights". Shown beside its name.
    #[serde(default)]
    pub not_raced_because: std::collections::BTreeMap<String, String>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Group {
    /// e.g. "Generating the answer · decode tok/s, higher is better".
    pub heading: String,
    pub rows: Vec<Row>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Row {
    /// e.g. "Qwen3-0.6B · CPU only · 256 tokens".
    pub race: String,
    /// The machine, in public words: "the desktop", "one RTX 3090 (24 GB)".
    pub on: String,
    /// Runtime record name (FIELD) → the number exactly as published, e.g. "82.2".
    pub values: Vec<(String, String)>,
}

impl Row {
    fn parsed(&self) -> Vec<(usize, f64, &str)> {
        self.values
            .iter()
            .filter_map(|(rt, v)| {
                let slot = FIELD.iter().position(|(name, _)| name == rt)?;
                Some((slot, v.parse::<f64>().ok()?, v.as_str()))
            })
            .collect()
    }
}

/// Every problem that makes a board unpublishable. Empty means it may be drawn.
pub fn check(board: &Board, source: &str) -> Vec<String> {
    let mut bad = Vec::new();
    for g in &board.groups {
        for r in &g.rows {
            if r.values.len() < 2 {
                bad.push(format!("{}: a race needs at least two runtimes", r.race));
            }
            for (rt, v) in &r.values {
                if !FIELD.iter().any(|(name, _)| name == rt) {
                    bad.push(format!("{}: unknown runtime {rt:?}", r.race));
                }
                match v.parse::<f64>() {
                    Ok(x) if x > 0.0 => {}
                    _ => bad.push(format!("{}: {rt} value {v:?} is not a positive number", r.race)),
                }
                if !published(source, v) {
                    bad.push(format!("{}: {rt} {v} does not appear in the source document", r.race));
                }
            }
        }
    }
    for rt in board.not_raced_because.keys() {
        if !FIELD.iter().any(|(name, _)| name == rt) {
            bad.push(format!("not_raced_because: unknown runtime {rt:?}"));
        } else if raced(board, rt) {
            bad.push(format!("not_raced_because: {rt} raced, so it cannot also be listed as not raced"));
        }
    }
    bad
}

/// True when `v` appears in `source` as a whole number, not inside a longer one ("2.2" is not found
/// in "82.2", nor "82.2" in "82.25").
fn published(source: &str, v: &str) -> bool {
    let b = source.as_bytes();
    let numeric = |c: u8| c.is_ascii_digit() || c == b'.';
    source.match_indices(v).any(|(i, _)| {
        let before = i.checked_sub(1).map(|j| b[j]);
        let after = b.get(i + v.len()).copied();
        // A trailing full stop ends a sentence, so it does not extend the number.
        let after_ok = match after {
            None => true,
            Some(b'.') => !b.get(i + v.len() + 1).is_some_and(|c| c.is_ascii_digit()),
            Some(c) => !numeric(c),
        };
        !before.is_some_and(numeric) && after_ok
    })
}

/// The row's verdict in words: who is faster, and by how much against the runner-up.
pub fn verdict(row: &Row) -> String {
    let mut v = row.parsed();
    // Stable: runtimes that tie keep the row's own order.
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    match v.as_slice() {
        // A lead that rounds to 1.00× is not a lead: the row says so instead of naming a winner.
        [first, second, ..] if format!("{:.2}", first.1 / second.1) == "1.00" => format!("{} and {} tie", FIELD[first.0].1, FIELD[second.0].1),
        [first, second, ..] => format!("{} {:.2}× {}", FIELD[first.0].1, first.1 / second.1, FIELD[second.0].1),
        _ => String::new(),
    }
}

/// The runtimes in the field that appear in no row.
/// The runtimes in the field that appear in no row, each with its reason when the board gives one.
pub fn not_raced(board: &Board) -> Vec<String> {
    FIELD
        .iter()
        .filter(|(name, _)| !raced(board, name))
        .map(|(name, display)| match board.not_raced_because.get(*name) {
            Some(why) => format!("{display} ({why})"),
            None => display.to_string(),
        })
        .collect()
}

fn raced(board: &Board, name: &str) -> bool {
    board.groups.iter().flat_map(|g| &g.rows).any(|r| r.values.iter().any(|(rt, _)| rt == name))
}

const W: f64 = 1072.0;
/// The race names end before BAR_X (the longest, "after a 16128-token prompt", is 350 px at 13 px),
/// and a bar plus its value label ends before the right-aligned verdict (about 170 px wide).
const BAR_X: f64 = 380.0;
const BAR_MAX: f64 = 340.0;
const BAR_H: f64 = 14.0;
const BAR_GAP: f64 = 6.0;
const ROW_GAP: f64 = 22.0;
const FONT: &str = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace";
const TITLE: &str = "#ff3f7a";
const INK: &str = "#b9a7e8";
const INK2: &str = "#8f7fc4";
const RULE: &str = "#1f1a4d";

pub fn svg(board: &Board) -> String {
    let mut body = String::new();
    let mut y = 96.0;
    for g in &board.groups {
        let _ = write!(body, r#"<text x="24" y="{y:.0}" fill="{TITLE}" font-size="13" font-weight="700">{}</text>"#, esc(&g.heading));
        y += 10.0;
        let _ = write!(body, r#"<line x1="24" x2="{:.0}" y1="{y:.0}" y2="{y:.0}" stroke="{RULE}"/>"#, W - 24.0);
        y += 22.0;
        for r in &g.rows {
            let vals = r.parsed();
            let max = vals.iter().map(|v| v.1).fold(0.0, f64::max);
            let top = y;
            let _ = write!(body, r#"<text x="24" y="{:.0}" fill="{INK}" font-size="13">{}</text>"#, top + 11.0, esc(&r.race));
            let _ = write!(body, r#"<text x="24" y="{:.0}" fill="{INK2}" font-size="11">{}</text>"#, top + 27.0, esc(&r.on));
            for (slot, x, shown) in &vals {
                let w = (x / max * BAR_MAX).max(2.0);
                let _ = write!(
                    body,
                    r#"<rect x="{BAR_X}" y="{y:.0}" width="{w:.1}" height="{BAR_H}" rx="2" fill="{}"><title>{} {}</title></rect>"#,
                    SERIES[*slot], esc(FIELD[*slot].1), esc(shown)
                );
                let _ = write!(
                    body,
                    r#"<text x="{:.1}" y="{:.0}" fill="{INK}" font-size="11">{} {}</text>"#,
                    BAR_X + w + 6.0, y + 11.0, esc(FIELD[*slot].1), esc(shown)
                );
                y += BAR_H + BAR_GAP;
            }
            let _ = write!(
                body,
                r#"<text x="{:.0}" y="{:.0}" fill="{INK}" font-size="12" text-anchor="end" font-weight="700">{}</text>"#,
                W - 24.0, top + 11.0, esc(&verdict(r))
            );
            y = y.max(top + 32.0) + ROW_GAP - BAR_GAP;
        }
        y += 8.0;
    }
    let missing = not_raced(board);
    if !missing.is_empty() {
        let _ = write!(body, r#"<text x="24" y="{:.0}" fill="{INK2}" font-size="12">Not yet raced: {}</text>"#, y + 4.0, esc(&missing.join(" · ")));
        y += 22.0;
    }
    let _ = write!(body, r#"<text x="24" y="{:.0}" fill="{INK2}" font-size="11">{}</text>"#, y + 4.0, esc(&board.footnote));
    let h = y + 24.0;
    format!(
        concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0} {h:.0}" width="{w:.0}" height="{h:.0}" font-family="{font}" role="img" aria-label="{title}">"#,
            r#"<title>{title}</title><rect width="100%" height="100%" rx="8" fill="{surface}"/>"#,
            r#"<text x="24" y="40" fill="{tc}" font-size="20" font-weight="700">{title}</text>"#,
            r#"<text x="24" y="64" fill="{ink2}" font-size="12">{sub}</text>{body}</svg>"#
        ),
        w = W, h = h, font = FONT, title = esc(&board.title), surface = SURFACE, tc = TITLE, ink2 = INK2, sub = esc(&board.subtitle), body = body
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(race: &str, vals: &[(&str, &str)]) -> Row {
        Row { race: race.into(), on: "one RTX 3090 (24 GB)".into(), values: vals.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect() }
    }
    fn board(rows: Vec<Row>) -> Board {
        Board { title: "Who is faster".into(), subtitle: "s".into(), footnote: "f".into(), groups: vec![Group { heading: "Decode".into(), rows }], not_raced_because: Default::default() }
    }

    #[test]
    fn a_runtime_that_could_not_race_says_why() {
        let mut b = board(vec![row("cpu", &[("lemur", "82.2"), ("llama.cpp", "65.4")])]);
        b.not_raced_because.insert("exllamav3".into(), "needs EXL3 weights".into());
        assert!(check(&b, SOURCE).is_empty(), "{:?}", check(&b, SOURCE));
        assert_eq!(not_raced(&b), vec!["Ollama", "vLLM", "SGLang", "ExLlamaV3 (needs EXL3 weights)", "mistral.rs", "OpenVINO GenAI"]);
        assert!(svg(&b).contains("ExLlamaV3 (needs EXL3 weights)"));
    }

    #[test]
    fn a_reason_for_a_runtime_that_raced_or_does_not_exist_is_refused() {
        let mut b = board(vec![row("cpu", &[("lemur", "82.2"), ("llama.cpp", "65.4")])]);
        b.not_raced_because.insert("llama.cpp".into(), "needs a GPU".into());
        b.not_raced_because.insert("tgi".into(), "no image".into());
        let bad = check(&b, SOURCE);
        assert!(bad.iter().any(|m| m.contains("llama.cpp") && m.contains("raced")), "{bad:?}");
        assert!(bad.iter().any(|m| m.contains("tgi") && m.contains("unknown")), "{bad:?}");
        assert_eq!(bad.len(), 2, "{bad:?}");
    }
    const SOURCE: &str = "| **median** | | **82.2** | 65.4 | 77.6 |\nafter 3 840 tokens 25.8 against 29.1.";

    #[test]
    fn a_number_that_is_not_published_is_refused() {
        let b = board(vec![row("cpu", &[("lemur", "82.2"), ("llama.cpp", "66.0")])]);
        let bad = check(&b, SOURCE);
        assert_eq!(bad.len(), 1, "{bad:?}");
        assert!(bad[0].contains("66.0"), "{bad:?}");
    }

    #[test]
    fn a_published_number_is_found_only_as_a_whole_number() {
        assert!(published(SOURCE, "82.2"));
        assert!(published(SOURCE, "29.1"), "a full stop after a number ends the sentence");
        assert!(!published(SOURCE, "2.2"), "2.2 is inside 82.2");
        assert!(!published(SOURCE, "65"), "65 is inside 65.4");
        assert!(check(&board(vec![row("cpu", &[("lemur", "82.2"), ("llama.cpp", "65.4"), ("ollama", "77.6")])]), SOURCE).is_empty());
    }

    #[test]
    fn a_loss_is_named_as_plainly_as_a_win() {
        assert_eq!(verdict(&row("3840", &[("lemur", "25.8"), ("llama.cpp", "29.1")])), "llama.cpp 1.13× lemur");
        assert_eq!(verdict(&row("cpu", &[("lemur", "82.2"), ("llama.cpp", "65.4"), ("ollama", "77.6")])), "lemur 1.06× Ollama");
        let s = svg(&board(vec![row("3840", &[("lemur", "25.8"), ("llama.cpp", "29.1")])]));
        assert!(s.contains("llama.cpp 1.13× lemur"), "the verdict is drawn");
    }

    #[test]
    fn a_tie_is_called_a_tie_whatever_the_order() {
        assert_eq!(verdict(&row("3840", &[("lemur", "29.4"), ("llama.cpp", "29.4")])), "lemur and llama.cpp tie");
        assert_eq!(verdict(&row("3840", &[("llama.cpp", "29.4"), ("lemur", "29.4")])), "llama.cpp and lemur tie");
        // A lead that rounds to 1.00× is no lead to name.
        assert_eq!(verdict(&row("x", &[("lemur", "1000.4"), ("llama.cpp", "1000.0")])), "lemur and llama.cpp tie");
        // The third runtime is behind both: the tie is between the leaders.
        assert_eq!(verdict(&row("x", &[("ollama", "20.0"), ("lemur", "29.4"), ("llama.cpp", "29.4")])), "lemur and llama.cpp tie");
        // The smallest lead that survives rounding is named.
        assert_eq!(verdict(&row("x", &[("lemur", "29.7"), ("llama.cpp", "29.4")])), "lemur 1.01× llama.cpp");
    }

    #[test]
    fn runtimes_that_never_raced_are_listed() {
        let b = board(vec![row("cpu", &[("lemur", "82.2"), ("llama.cpp", "65.4")])]);
        assert_eq!(not_raced(&b), vec!["Ollama", "vLLM", "SGLang", "ExLlamaV3", "mistral.rs", "OpenVINO GenAI"]);
        assert!(svg(&b).contains("Not yet raced: Ollama · vLLM"));
    }

    #[test]
    fn every_bar_is_scaled_within_its_own_row() {
        let s = svg(&board(vec![row("a", &[("lemur", "82.2"), ("llama.cpp", "65.4")]), row("b", &[("lemur", "25.8"), ("llama.cpp", "29.1")])]));
        let full = format!(r#"width="{BAR_MAX:.1}""#);
        assert_eq!(s.matches(&full).count(), 2, "each row's fastest bar spans the full width");
    }
}
