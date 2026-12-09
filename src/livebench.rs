//! LiveBench reasoning (zebra_puzzle, spatial, web_of_lies_v2): questions from the published
//! parquet, scored by a port of LiveBench's own scorers (LiveBench/LiveBench
//! `v1/livebench/process_results/reasoning/*/utils.py` and `process_results/util.py`).
//!
//! The port is checked against golden cases computed by the upstream Python functions themselves
//! (tests/fixtures/livebench_scoring.json), not against a reading of them.
//!
//! One deliberate difference: a thinking model's `<think>…</think>` is cut before scoring
//! (`final_answer`), so a bold "**yes**" tried out while thinking is not taken as the answer.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Question {
    pub question_id: String,
    pub task: String,
    pub ground_truth: String,
    pub prompt: String,
    /// YYYY-MM-DD: picks the zebra scorer, as LiveBench does.
    pub release_date: String,
    /// Empty while the question is in LiveBench's live set.
    pub removal_date: String,
}

/// Read the reasoning questions from LiveBench's parquet.
pub fn load(path: &std::path::Path) -> anyhow::Result<Vec<Question>> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::record::Field;
    let reader = SerializedFileReader::new(std::fs::File::open(path)?)?;
    let mut out = Vec::new();
    for row in reader.get_row_iter(None)? {
        let row = row?;
        let mut q = Question {
            question_id: String::new(),
            task: String::new(),
            ground_truth: String::new(),
            prompt: String::new(),
            release_date: String::new(),
            removal_date: String::new(),
        };
        for (name, field) in row.get_column_iter() {
            match (name.as_str(), field) {
                ("question_id", Field::Str(s)) => q.question_id = s.clone(),
                ("task", Field::Str(s)) => q.task = s.clone(),
                ("ground_truth", Field::Str(s)) => q.ground_truth = s.clone(),
                ("livebench_removal_date", Field::Str(s)) => q.removal_date = s.clone(),
                ("livebench_release_date", Field::TimestampMillis(ms)) => {
                    let (y, m, d) = crate::provenance::civil_from_days(ms.div_euclid(86_400_000));
                    q.release_date = format!("{y:04}-{m:02}-{d:02}");
                }
                ("turns", Field::ListInternal(l)) => {
                    if let Some(Field::Str(s)) = l.elements().first() {
                        q.prompt = s.clone();
                    }
                }
                _ => {}
            }
        }
        anyhow::ensure!(!q.question_id.is_empty() && !q.prompt.is_empty(), "a row without question_id or turns in {}", path.display());
        out.push(q);
    }
    Ok(out)
}

/// The text after the last `</think>`; the whole text when there is none.
pub fn final_answer(output: &str) -> &str {
    match output.rfind("</think>") {
        Some(i) => &output[i + "</think>".len()..],
        None => output,
    }
}

/// LiveBench's score for one answer, 0.0..=1.0; None for a task this port does not score.
pub fn score(task: &str, release_date: &str, ground_truth: &str, answer: &str) -> Option<f64> {
    match task {
        // get_zebra_puzzle_evaluator: the old scorer before 2024-11-25 (string compare, as upstream).
        "zebra_puzzle" if release_date < "2024-11-25" => Some(zebra_old(ground_truth, answer)),
        "zebra_puzzle" => Some(zebra(ground_truth, answer)),
        "spatial" => Some(spatial(ground_truth, answer)),
        "web_of_lies_v2" => Some(web_of_lies(ground_truth, answer)),
        _ => None,
    }
}

fn re(p: &str) -> regex::Regex {
    regex::Regex::new(p).expect("a fixed pattern compiles")
}

/// Python re.findall with one group: every group-1 capture.
fn findall(p: &str, s: &str) -> Vec<String> {
    re(p).captures_iter(s).map(|c| c.get(1).map_or("", |m| m.as_str()).to_string()).collect()
}

/// util.last_boxed_only_string.
fn last_boxed_only_string(s: &str) -> Option<String> {
    if s.contains("\\boxed ") {
        let tail = s.rsplit("\\boxed ").next().unwrap_or("");
        return Some(format!("\\boxed {}", tail.split('$').next().unwrap_or("")));
    }
    let idx = s.rfind("\\boxed").or_else(|| s.rfind("\\fbox"))?;
    let mut open = 0i32;
    for (i, b) in s.bytes().enumerate().skip(idx) {
        if b == b'{' {
            open += 1;
        }
        if b == b'}' {
            open -= 1;
            if open == 0 {
                return Some(s[idx..=i].replace('$', "").replace("fbox", "boxed"));
            }
        }
    }
    None
}

/// util.remove_boxed; None where upstream would fail an assertion.
fn remove_boxed(s: &str) -> Option<String> {
    if s.contains("\\boxed ") {
        return s.strip_prefix("\\boxed ").map(String::from);
    }
    s.strip_prefix("\\boxed{")?.strip_suffix('}').map(String::from)
}

/// The <solution>…</solution> texts, falling back to </solution>…</solution> as upstream does.
fn solutions(answer: &str) -> Vec<String> {
    let m = findall(r"<solution>(.*?)</solution>", answer);
    if m.is_empty() {
        findall(r"</solution>(.*?)</solution>", answer)
    } else {
        m
    }
}

/// zebra_puzzle_process_results (release 2024-11-25 on): half for all-correct, half for the share.
fn zebra(ground_truth: &str, answer: &str) -> f64 {
    let gt: Vec<&str> = ground_truth.split(',').collect();
    let mut found = solutions(answer);
    let mut answer = answer.to_string();
    if found.is_empty() {
        answer = answer.replace("\\\\fbox{", "\\\\boxed{");
        if let Some(b) = last_boxed_only_string(&answer).and_then(|b| remove_boxed(&b)) {
            found.push(b.replace("\\text{", "").replace('}', "").replace('\\', ""));
        }
    }
    if found.is_empty() {
        let last_line = answer.trim().split('\n').last().unwrap_or("");
        if last_line.matches(',').count() == gt.len() - 1 {
            found.push(last_line.to_string());
        }
    }
    if found.is_empty() {
        return 0.0;
    }
    let sol: Vec<String> = if found.len() > 1 {
        let all: Vec<String> = found.iter().flat_map(|m| m.split(',').map(String::from)).collect();
        all[all.len().saturating_sub(gt.len())..].to_vec()
    } else {
        found[0].split(',').map(String::from).collect()
    };
    let total = gt.len();
    let correct = (0..total)
        .filter(|&i| {
            let Some(s) = sol.get(i) else { return false };
            let g = gt[i].trim().to_lowercase().replace('-', " ");
            let l = s.trim().to_lowercase().replace('-', " ").replace("position", "");
            g == l || l.contains(&g)
        })
        .count();
    (f64::from(u8::from(correct == total)) + correct as f64 / total as f64) / 2.0
}

const NUMBER_TO_WORD: [(&str, &str); 9] =
    [("1", "one"), ("2", "two"), ("3", "three"), ("4", "four"), ("5", "five"), ("6", "six"), ("7", "seven"), ("8", "eight"), ("9", "nine")];

/// zebra_puzzle_process_results_old (before 2024-11-25): the last ***bold*** word, else the last word.
fn zebra_old(ground_truth: &str, answer: &str) -> f64 {
    let bold = findall(r"\*\*\*(\w+)\*\*\*", answer);
    let last = match bold.last() {
        Some(b) => b.clone(),
        None => re(r"\b\w+\b").find_iter(answer).last().map_or(String::new(), |m| m.as_str().to_string()),
    };
    let gt = ground_truth.to_lowercase();
    let as_word = NUMBER_TO_WORD.iter().find(|(n, _)| *n == last).map(|(_, w)| *w);
    let hit = last.to_lowercase() == gt || as_word == Some(gt.as_str()) || format!("{} movies", last.to_lowercase()) == gt;
    f64::from(u8::from(hit))
}

const WORD_TO_NUMBER: [(&str, &str); 21] = [
    ("zero", "0"), ("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"),
    ("eight", "8"), ("nine", "9"), ("ten", "10"), ("eleven", "11"), ("twelve", "12"), ("thirteen", "13"), ("fourteen", "14"),
    ("fifteen", "15"), ("sixteen", "16"), ("seventeen", "17"), ("eighteen", "18"), ("nineteen", "19"), ("twenty", "20"),
];

/// spatial_process_results: exact, or one of the last three **bold** texts, or the last \boxed{}.
fn spatial(ground_truth: &str, answer: &str) -> f64 {
    if answer == ground_truth {
        return 1.0;
    }
    let gt = ground_truth.trim().to_lowercase();
    let bold = findall(r"\*\*([^\*]+)\*\*", answer);
    let mut hit = bold.iter().rev().take(3).map(|w| w.trim().to_lowercase()).any(|w| {
        w == gt
            || WORD_TO_NUMBER.iter().any(|(word, n)| *word == w && *n == gt)
            || ["tetrahedra", "tetrahedron", "triangle", "square"]
                .iter()
                .any(|a| gt == *a && w.contains(a) && w.chars().count() < 2 * a.chars().count() + 5)
    });
    if !hit {
        let answer = answer.replace("\\\\fbox{", "\\\\boxed{");
        if let Some(p) = last_boxed_only_string(&answer).and_then(|b| remove_boxed(&b)) {
            let p = p.replace("\\textbf{", "").replace("\\mathbf{", "").replace("\\text{", "").replace('}', "");
            hit = p == ground_truth;
        }
    }
    f64::from(u8::from(hit))
}

/// web_of_lies_process_results: <solution>, else the last three bold yes/no/unknown, else \boxed{},
/// else the last plain "x, y, z" triple.
fn web_of_lies(ground_truth: &str, answer: &str) -> f64 {
    let mut parsed: Option<String> = solutions(answer).last().cloned();
    let bold = findall(r"\*\*(.*?)\*\*", answer);
    if parsed.is_none() && !bold.is_empty() {
        let words: Vec<String> =
            bold.iter().flat_map(|m| m.split_whitespace().map(|w| w.to_lowercase().trim().replace([',', '.'], ""))).collect();
        let mut picked: Vec<String> = Vec::new();
        for w in words.iter().rev() {
            if picked.len() == 3 {
                break;
            }
            if ["yes", "no", "unknown"].contains(&w.as_str()) {
                picked.insert(0, w.clone());
            }
        }
        parsed = (!picked.is_empty()).then(|| picked.join(", "));
    }
    let mut answer = answer.to_string();
    if parsed.as_deref().map_or(true, |p| p.trim().is_empty()) {
        answer = answer.replace("\\\\boxed{\\\\textbf{", "\\\\boxed{").replace("\\\\fbox{", "\\\\boxed{").replace("\\textbf{", "\\boxed{");
        if let Some(b) = last_boxed_only_string(&answer) {
            parsed = remove_boxed(&b);
        }
    }
    if parsed.is_none() {
        let lower = answer.to_lowercase();
        let opts = ["yes", "no", "unknown"];
        let mut best: Option<(usize, String)> = None;
        for a in opts {
            for b in opts {
                for c in opts {
                    let comb = format!("{a}, {b}, {c}");
                    if let Some(i) = lower.find(&comb) {
                        if best.as_ref().map_or(true, |(bi, _)| i > *bi) {
                            best = Some((i, comb));
                        }
                    }
                }
            }
        }
        parsed = best.map(|(_, c)| c);
    }
    let gt = ground_truth.to_lowercase();
    let hit = parsed.as_deref().is_some_and(|p| {
        !p.is_empty()
            && (p == gt || (p.matches("yes").count() + p.matches("no").count() + p.matches("unknown").count() == 3 && p.contains(&gt)))
    });
    f64::from(u8::from(hit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Golden {
        cases: Vec<Case>,
    }
    #[derive(Deserialize)]
    struct Case {
        task: String,
        release_date: String,
        ground_truth: String,
        answer: String,
        score: f64,
    }

    #[test]
    fn every_golden_case_scores_as_livebench_scores_it() {
        let g: Golden = serde_json::from_str(include_str!("../tests/fixtures/livebench_scoring.json")).unwrap();
        assert_eq!(g.cases.len(), 43, "the fixture is the 43 cases lbgolden.py wrote");
        let wrong: Vec<String> = g
            .cases
            .iter()
            .filter_map(|c| {
                let got = score(&c.task, &c.release_date, &c.ground_truth, &c.answer);
                (got != Some(c.score)).then(|| format!("{} {:?} gt={:?}: livebench {} ours {:?}", c.task, c.answer, c.ground_truth, c.score, got))
            })
            .collect();
        assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), g.cases.len(), wrong.join("\n"));
    }

    #[test]
    fn thinking_is_cut_before_scoring() {
        assert_eq!(final_answer("<think>\n**yes** maybe\n</think>\n\n**no**"), "\n\n**no**");
        assert_eq!(final_answer("plain"), "plain");
    }

    #[test]
    fn an_unknown_task_is_not_scored() {
        assert_eq!(score("sudoku", "2024-11-25", "x", "x"), None);
    }
}
