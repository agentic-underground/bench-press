//! GPU memory during a run, by nvidia-smi's per-process account, sampled once a second: the peak
//! held by the run's own processes (bench-press's descendants: lemur, its traced child, or
//! llama-server) and every OTHER process seen on any card, so a record shows whether the card was
//! shared and what each runtime held.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub struct App {
    pub pid: u32,
    pub name: String,
    pub mib: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VramUse {
    /// The most the run's own processes held at once, summed over them, in MiB.
    pub peak_mib: u64,
    /// Every other process seen during the run: pid → (name, its peak MiB).
    pub others: BTreeMap<u32, (String, u64)>,
    /// How many samples were taken: 0 means nothing was measured.
    pub samples: usize,
}

/// `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`.
pub fn parse_compute_apps(csv: &str) -> Vec<App> {
    csv.lines()
        .filter_map(|l| {
            let mut f = l.split(',').map(str::trim);
            let pid = f.next()?.parse().ok()?;
            let name = f.next()?.to_string();
            let mib = f.next()?.parse().ok()?;
            Some(App { pid, name, mib })
        })
        .collect()
}

/// Whether `pid` is `root` or descends from it, walking parents through `ppid_of`.
pub fn descends_from(pid: u32, root: u32, ppid_of: &dyn Fn(u32) -> Option<u32>) -> bool {
    let mut p = pid;
    for _ in 0..64 {
        if p == root {
            return true;
        }
        match ppid_of(p) {
            Some(q) if q != p && q != 0 => p = q,
            _ => return false,
        }
    }
    false
}

/// Fold samples into the run's peak and the other processes' peaks.
pub fn reduce(samples: &[Vec<App>], ours: &dyn Fn(u32) -> bool) -> VramUse {
    let mut v = VramUse { samples: samples.len(), ..VramUse::default() };
    for s in samples {
        let mine: u64 = s.iter().filter(|a| ours(a.pid)).map(|a| a.mib).sum();
        v.peak_mib = v.peak_mib.max(mine);
        for a in s.iter().filter(|a| !ours(a.pid)) {
            // A record holds no paths: another process is named by its file name.
            let name = a.name.rsplit('/').next().unwrap_or(&a.name).to_string();
            let e = v.others.entry(a.pid).or_insert_with(|| (name, 0));
            e.1 = e.1.max(a.mib);
        }
    }
    v
}

/// A process's parent, from /proc/<pid>/stat (the field after the parenthesised command name).
pub fn ppid(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit_once(')')?.1.split_whitespace().nth(1)?.parse().ok()
}

/// Samples nvidia-smi once a second on a thread until `stop`. Ancestry is resolved at each sample,
/// while the processes still exist.
pub struct Sampler {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<VramUse>>,
}

impl Sampler {
    pub fn start() -> Sampler {
        use std::sync::atomic::Ordering;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let root = std::process::id();
        let thread = std::thread::spawn(move || {
            let mut samples: Vec<Vec<App>> = Vec::new();
            let mut ours_seen: std::collections::BTreeSet<u32> = Default::default();
            loop {
                let out = std::process::Command::new("nvidia-smi")
                    .args(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
                    .output();
                let Ok(out) = out else { break };
                let apps = parse_compute_apps(&String::from_utf8_lossy(&out.stdout));
                for a in &apps {
                    if descends_from(a.pid, root, &ppid) {
                        ours_seen.insert(a.pid);
                    }
                }
                samples.push(apps);
                // Sleep a second in short steps, so stop() returns promptly.
                for _ in 0..10 {
                    if flag.load(Ordering::Relaxed) {
                        return reduce(&samples, &|p| ours_seen.contains(&p));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
            reduce(&samples, &|p| ours_seen.contains(&p))
        });
        Sampler { stop, thread: Some(thread) }
    }

    /// The run's GPU memory; None when nothing was sampled (no nvidia-smi).
    pub fn stop(mut self) -> Option<VramUse> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let v = self.thread.take()?.join().ok()?;
        (v.samples > 0).then_some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_rows_parse() {
        let apps = parse_compute_apps("1493, /usr/bin/Xorg, 1548\n3393788, /home/u/lemur, 9120\n\n");
        assert_eq!(
            apps,
            vec![
                App { pid: 1493, name: "/usr/bin/Xorg".into(), mib: 1548 },
                App { pid: 3393788, name: "/home/u/lemur".into(), mib: 9120 }
            ]
        );
        // "No running processes found" and junk rows are no apps, not an error.
        assert!(parse_compute_apps("No running processes found\n").is_empty());
    }

    #[test]
    fn a_traced_grandchild_is_ours_and_a_stranger_is_not() {
        // bench-press 100 → lemur-trace 200 → lemur 300; 1493 hangs off init.
        let parent: BTreeMap<u32, u32> = [(200, 100), (300, 200), (1493, 1), (100, 50)].into_iter().collect();
        let ppid = |p: u32| parent.get(&p).copied();
        assert!(descends_from(300, 100, &ppid));
        assert!(descends_from(100, 100, &ppid));
        assert!(!descends_from(1493, 100, &ppid));
        assert!(!descends_from(50, 100, &ppid), "the parent of the root is not ours");
    }

    #[test]
    fn the_peak_is_ours_summed_per_sample_and_strangers_are_listed() {
        let s = vec![
            // A record holds no paths: another process is named by its file name.
            vec![App { pid: 300, name: "lemur".into(), mib: 100 }, App { pid: 1493, name: "/usr/lib/xorg/Xorg".into(), mib: 1548 }],
            vec![
                App { pid: 300, name: "lemur".into(), mib: 300 },
                App { pid: 301, name: "lemur".into(), mib: 50 },
                App { pid: 1493, name: "Xorg".into(), mib: 1500 },
            ],
            vec![App { pid: 777, name: "nsys".into(), mib: 64 }],
        ];
        let v = reduce(&s, &|p| p == 300 || p == 301);
        assert_eq!(v.peak_mib, 350, "300 + 50 in the same sample");
        assert_eq!(v.samples, 3);
        assert_eq!(v.others.get(&1493), Some(&("Xorg".to_string(), 1548)));
        assert_eq!(v.others.get(&777), Some(&("nsys".to_string(), 64)));
        assert_eq!(v.others.len(), 2);
    }
}
