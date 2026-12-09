//! The LiveBench reasoning parquet, read by bench-press's loader, has the rows an independent reader
//! (pyarrow, 2026-12-09) counted in it. Needs the materials store, so it is #[ignore]d:
//!     BENCH_PRESS_DATA=<store> cargo test --test livebench_data -- --ignored

use bench_press::livebench;
use std::collections::BTreeMap;

#[test]
#[ignore = "needs $BENCH_PRESS_DATA"]
fn the_reasoning_parquet_reads_as_pyarrow_counted_it() {
    let data = std::env::var_os("BENCH_PRESS_DATA").expect("set BENCH_PRESS_DATA");
    let path = std::path::Path::new(&data).join("livebench/reasoning/data/test-00000-of-00001.parquet");
    let qs = livebench::load(&path).unwrap();
    let mut by: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    for q in &qs {
        assert!(!q.ground_truth.is_empty() && q.prompt.len() > 100, "{q:?}");
        *by.entry((q.task.clone(), q.release_date.clone(), q.removal_date.clone())).or_default() += 1;
    }
    let want: BTreeMap<(String, String, String), usize> = [
        (("spatial", "2024-07-26", ""), 50),
        (("web_of_lies_v2", "2024-06-24", "2025-04-02"), 50),
        (("zebra_puzzle", "2024-06-24", "2024-11-25"), 50),
        (("zebra_puzzle", "2024-11-25", ""), 50),
    ]
    .into_iter()
    .map(|((t, r, x), n)| ((t.to_string(), r.to_string(), x.to_string()), n))
    .collect();
    assert_eq!(by, want);
    // Every question is one this port can score.
    assert!(qs.iter().all(|q| livebench::score(&q.task, &q.release_date, &q.ground_truth, "").is_some()));
}
