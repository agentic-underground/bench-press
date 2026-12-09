//! Scoring. RULER's `string_match_all`: the share of reference answers that appear, case
//! ignored, in the output. A run is correct only when every reference appears (score 1.0).

pub fn string_match_all(output: &str, refs: &[String]) -> f64 {
    if refs.is_empty() {
        return 0.0;
    }
    let out = output.to_lowercase();
    let hits = refs.iter().filter(|r| out.contains(&r.to_lowercase())).count();
    hits as f64 / refs.len() as f64
}

pub fn correct(output: &str, refs: &[String]) -> bool {
    !refs.is_empty() && string_match_all(output, refs) >= 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_needle_in_the_output_is_correct() {
        assert!(correct(" 4823019.", &r(&["4823019"])));
    }

    #[test]
    fn a_neighbouring_number_is_wrong() {
        assert!(!correct(" 4823018.", &r(&["4823019"])));
    }

    #[test]
    fn every_reference_must_appear() {
        assert_eq!(string_match_all("alpha and BETA", &r(&["alpha", "beta", "gamma"])), 2.0 / 3.0);
        assert!(!correct("alpha and BETA", &r(&["alpha", "beta", "gamma"])));
    }

    #[test]
    fn no_references_is_never_correct() {
        assert!(!correct("anything", &[]));
    }
}
