//! RULER's needle-in-a-haystack task (`niah_single_1`: noise haystack, word key, 7-digit value),
//! ported from NVIDIA/RULER scripts/data/synthetic/niah.py and constants.py.
//!
//! Faithful to RULER: the template, needle sentence, noise haystack, answer prefix, the
//! singularising of the template for one needle, 40 insertion depths, keys drawn from the
//! wonderwords adjective × noun lists, and sizing by binary search so prompt + tokens to generate
//! fits the sequence length. NOT byte-identical to RULER's output: the random stream is ChaCha8
//! seeded here, not Python's Mersenne Twister, so a given seed draws different keys and depths.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Bumped whenever a change here alters the prompts a seed produces.
pub const GENERATOR_VERSION: &str = "niah-single-1/v1";

pub const NOISE: &str = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.";
pub const TOKENS_TO_GENERATE: usize = 128;

/// RULER's template with its single-needle rewrites already applied (Some→A, are→is, numbers→number).
pub const TEMPLATE_HEAD: &str =
    "A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the number afterwards.\n";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Sample {
    /// The user message: template with context, without the answer prefix.
    pub input: String,
    /// RULER's answer prefix, fed after the assistant turn opens.
    pub answer_prefix: String,
    pub outputs: Vec<String>,
    pub key: String,
    /// Where the needle sits, as a share of the haystack sentences (0 = first, 1 = last).
    pub depth: f64,
    pub haystack_sentences: usize,
    /// Tokens of input + answer prefix, by the counter used to size it.
    pub prompt_tokens: usize,
}

pub struct Words {
    pub keys: Vec<String>,
}

impl Words {
    /// wonderwords' adjectivelist.txt × nounlist.txt, joined "adj-noun", deduplicated and sorted,
    /// as niah.py builds them.
    pub fn from_lists(adjs: &str, nouns: &str) -> Words {
        let lines = |s: &str| s.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect::<Vec<_>>();
        let mut keys: Vec<String> =
            lines(adjs).iter().flat_map(|a| lines(nouns).into_iter().map(move |n| format!("{a}-{n}"))).collect();
        keys.sort();
        keys.dedup();
        Words { keys }
    }
}

/// One sample with `n` noise sentences. `rng` draws key, value and depth in that order.
pub fn build(n: usize, words: &Words, rng: &mut ChaCha8Rng) -> Sample {
    let key = words.keys[rng.gen_range(0..words.keys.len())].clone();
    let value = rng.gen_range(1_000_000u32..=9_999_999).to_string();
    // niah.py, noise haystack: random.sample(range(num_haystack), 1), then list.insert there.
    let idx = rng.gen_range(0..n.max(1));
    let mut sentences = vec![NOISE.to_string(); n];
    sentences.insert(idx, format!("One of the special magic numbers for {key} is: {value}."));
    let input = format!(
        "{TEMPLATE_HEAD}{}\nWhat is the special magic number for {key} mentioned in the provided text?",
        sentences.join("\n")
    );
    let answer_prefix = format!(" The special magic number for {key} mentioned in the provided text is");
    Sample {
        input,
        answer_prefix,
        outputs: vec![value],
        key,
        depth: if n == 0 { 0.0 } else { idx as f64 / n as f64 },
        haystack_sentences: n,
        prompt_tokens: 0,
    }
}

/// The `seq_len` to hand `generate` so that the prompt + `max_tokens` fits `len`: RULER sizes for
/// TOKENS_TO_GENERATE, so a longer generation takes its excess from the haystack. A shorter one
/// keeps RULER's own size.
pub fn seq_len_for(len: usize, max_tokens: usize) -> usize {
    len.saturating_sub(max_tokens.saturating_sub(TOKENS_TO_GENERATE))
}

/// The largest sample whose prompt + TOKENS_TO_GENERATE fits `seq_len` tokens by `count`.
pub fn generate(seq_len: usize, seed: u64, words: &Words, count: &dyn Fn(&str) -> usize) -> Sample {
    let at = |n: usize| {
        let mut s = build(n, words, &mut ChaCha8Rng::seed_from_u64(seed));
        s.prompt_tokens = count(&format!("{}{}", s.input, s.answer_prefix));
        s
    };
    let fits = |s: &Sample| s.prompt_tokens + TOKENS_TO_GENERATE <= seq_len;
    // Sized as niah.py does: estimate tokens per sentence, then binary-search the count.
    let probe = 25;
    let per = (at(probe).prompt_tokens as f64 / probe as f64).max(1.0);
    let (mut lo, mut hi) = (1usize, ((seq_len as f64 / per) * 3.0) as usize + probe * 2);
    let mut best = None;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let s = at(mid);
        if fits(&s) {
            best = Some(s);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    best.unwrap_or_else(|| at(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words() -> Words {
        Words::from_lists("brave\nquiet\n", "otter\nlemur\n")
    }

    /// A stand-in tokenizer: one token per whitespace-separated word.
    fn wc(s: &str) -> usize {
        s.split_whitespace().count()
    }

    #[test]
    fn a_long_generation_takes_its_excess_from_the_haystack() {
        assert_eq!(seq_len_for(4096, 256), 4096 - 128);
        assert_eq!(seq_len_for(16384, 256), 16384 - 128);
        assert_eq!(seq_len_for(4096, TOKENS_TO_GENERATE), 4096);
        assert_eq!(seq_len_for(4096, 32), 4096, "a shorter generation keeps RULER's size");
        // The prompt it sizes then fits the length with the whole generation.
        let s = generate(seq_len_for(1024, 256), 0, &words(), &wc);
        assert!(s.prompt_tokens + 256 <= 1024, "{} + 256 > 1024", s.prompt_tokens);
        assert!(s.prompt_tokens + 256 > 1024 - 64, "sized to fill the length, not a fallback: {}", s.prompt_tokens);
    }

    #[test]
    fn keys_are_adjective_noun_pairs_sorted() {
        assert_eq!(words().keys, vec!["brave-lemur", "brave-otter", "quiet-lemur", "quiet-otter"]);
    }

    #[test]
    fn the_prompt_carries_the_needle_and_asks_for_it() {
        let s = generate(1024, 7, &words(), &wc);
        let v = &s.outputs[0];
        assert_eq!(v.len(), 7);
        assert!(v.chars().all(|c| c.is_ascii_digit()) && !v.starts_with('0'));
        let needle = format!("One of the special magic numbers for {} is: {v}.", s.key);
        assert_eq!(s.input.matches(&needle).count(), 1, "needle appears exactly once");
        assert!(s.input.starts_with(TEMPLATE_HEAD));
        assert!(s.input.ends_with(&format!("\nWhat is the special magic number for {} mentioned in the provided text?", s.key)));
        assert_eq!(s.answer_prefix, format!(" The special magic number for {} mentioned in the provided text is", s.key));
    }

    #[test]
    fn sized_to_fit_and_nearly_fill() {
        for len in [512, 4096] {
            let s = generate(len, 1, &words(), &wc);
            let used = wc(&format!("{}{}", s.input, s.answer_prefix)) + TOKENS_TO_GENERATE;
            assert!(used <= len, "{used} > {len}");
            // One more noise sentence (19 words) must not fit.
            assert!(used + 19 > len, "{used} leaves room in {len}");
            assert_eq!(s.prompt_tokens + TOKENS_TO_GENERATE, used);
        }
    }

    #[test]
    fn a_seed_is_reproducible_and_seeds_differ() {
        let a = generate(1024, 3, &words(), &wc);
        assert_eq!(a, generate(1024, 3, &words(), &wc));
        let others: Vec<Sample> = (4..10).map(|s| generate(1024, s, &words(), &wc)).collect();
        assert!(others.iter().any(|o| o.outputs != a.outputs));
    }
}
