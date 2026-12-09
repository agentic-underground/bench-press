//! Summary statistics for a batch: the median, its spread, and a distribution-free confidence
//! interval for the median from order statistics (no normality assumed — run times are skewed).

use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub q1: f64,
    pub q3: f64,
    /// ~95% CI for the median, from the binomial order-statistic method. None when n < 6, where
    /// no pair of order statistics reaches 95% coverage.
    pub ci95: Option<(f64, f64)>,
    /// Half the CI's width as a share of the median: the precision a batch has reached.
    pub rel_halfwidth: Option<f64>,
}

pub fn summarize(xs: &[f64]) -> Option<Summary> {
    if xs.is_empty() {
        return None;
    }
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let median = quantile(&v, 0.5);
    let ci95 = median_ci(n).map(|(j, k)| (v[j - 1], v[k - 1]));
    let rel_halfwidth = ci95.map(|(lo, hi)| if median != 0.0 { (hi - lo) / 2.0 / median.abs() } else { 0.0 });
    Some(Summary { n, median, min: v[0], max: v[n - 1], q1: quantile(&v, 0.25), q3: quantile(&v, 0.75), ci95, rel_halfwidth })
}

/// Linear interpolation between closest ranks, on sorted `v`.
fn quantile(v: &[f64], q: f64) -> f64 {
    let pos = q * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// 1-based ranks (j, n+1-j) with the largest j whose interval [x(j), x(n+1-j)] covers the median
/// with probability >= 95%: coverage = 1 - 2·P(Binomial(n, ½) <= j-1).
fn median_ci(n: usize) -> Option<(usize, usize)> {
    // P(X <= i) for X ~ Binomial(n, 1/2), accumulated in log space to survive large n.
    let ln_half_n = n as f64 * 0.5f64.ln();
    let mut ln_c = 0.0f64; // ln C(n, 0)
    let mut cdf = 0.0f64;
    let mut best = None;
    for i in 0..n / 2 {
        cdf += (ln_c + ln_half_n).exp();
        if 1.0 - 2.0 * cdf >= 0.95 {
            best = Some((i + 1, n - i));
        } else {
            break;
        }
        ln_c += ((n - i) as f64).ln() - ((i + 1) as f64).ln();
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_odd_and_even() {
        assert_eq!(summarize(&[3.0, 1.0, 2.0]).unwrap().median, 2.0);
        assert_eq!(summarize(&[4.0, 1.0, 3.0, 2.0]).unwrap().median, 2.5);
    }

    #[test]
    fn empty_has_no_summary() {
        assert!(summarize(&[]).is_none());
    }

    #[test]
    fn too_few_runs_have_no_ci() {
        assert!(summarize(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap().ci95.is_none());
    }

    #[test]
    fn ci_brackets_the_median_and_narrows_with_n() {
        let small: Vec<f64> = (1..=10).map(f64::from).collect();
        let big: Vec<f64> = (1..=100).map(|i| f64::from(i % 10 + 1)).collect();
        let s = summarize(&small).unwrap();
        let (lo, hi) = s.ci95.unwrap();
        assert!(lo <= s.median && s.median <= hi);
        // n=10: the order statistics are x(2) and x(9) (coverage 97.9%).
        assert_eq!((lo, hi), (2.0, 9.0));
        let b = summarize(&big).unwrap();
        let (blo, bhi) = b.ci95.unwrap();
        assert!(bhi - blo < hi - lo);
    }

    #[test]
    fn identical_runs_have_zero_spread() {
        let s = summarize(&[7.0; 12]).unwrap();
        assert_eq!(s.rel_halfwidth, Some(0.0));
    }
}
