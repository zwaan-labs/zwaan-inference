//! Linux `/proc/meminfo`, PSI memory pressure, and cgroup v2 memory limit parsers.
//! Parsing functions are kept OS-agnostic so synthetic tests run on every platform.

use std::fs;
use std::path::Path;

use super::{round1, RamMetrics};

pub fn parse_psi_memory_text(text: &str) -> (Option<f64>, Option<f64>) {
    let mut some10 = None;
    let mut full10 = None;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let kind = it.next().unwrap_or("");
        for tok in it {
            if let Some(val) = tok.strip_prefix("avg10=") {
                if let Ok(v) = val.parse::<f64>() {
                    if kind == "some" {
                        some10 = Some(round1(v));
                    } else if kind == "full" {
                        full10 = Some(round1(v));
                    }
                }
            }
        }
    }
    (some10, full10)
}

pub fn read_cgroup_v2_memory_from(
    proc_cgroup_path: &Path,
    cgroup_root: &Path,
) -> (Option<f64>, Option<f64>) {
    let Ok(text) = fs::read_to_string(proc_cgroup_path) else {
        return (None, None);
    };
    let Some(rel) = text.lines().find_map(|l| l.strip_prefix("0::")) else {
        return (None, None);
    };
    let mut cur_dir = cgroup_root.join(rel.trim().trim_start_matches('/'));
    let mut strictest_limit: Option<u64> = None;
    let mut strictest_avail: Option<u64> = None;

    for _ in 0..16 {
        if let Ok(max_raw) = fs::read_to_string(cur_dir.join("memory.max")) {
            let trimmed = max_raw.trim();
            if trimmed != "max" {
                if let Ok(lim) = trimmed.parse::<u64>() {
                    if lim > 0 && lim < (1u64 << 50) {
                        let cur = fs::read_to_string(cur_dir.join("memory.current"))
                            .ok()
                            .and_then(|s| s.trim().parse::<u64>().ok())
                            .unwrap_or(0);
                        let inactive_file = fs::read_to_string(cur_dir.join("memory.stat"))
                            .ok()
                            .and_then(|s| {
                                s.lines().find_map(|line| {
                                    let mut it = line.split_whitespace();
                                    (it.next() == Some("inactive_file"))
                                        .then(|| it.next().and_then(|v| v.parse::<u64>().ok()))
                                        .flatten()
                                })
                            })
                            .unwrap_or(0);
                        let avail = lim
                            .saturating_sub(cur)
                            .saturating_add(inactive_file)
                            .min(lim);
                        if strictest_limit.is_none_or(|prev| lim < prev) {
                            strictest_limit = Some(lim);
                        }
                        if strictest_avail.is_none_or(|prev| avail < prev) {
                            strictest_avail = Some(avail);
                        }
                    }
                }
            }
        }
        if cur_dir == cgroup_root {
            break;
        }
        let Some(parent) = cur_dir.parent() else {
            break;
        };
        if !parent.starts_with(cgroup_root) {
            break;
        }
        cur_dir = parent.to_path_buf();
    }
    (
        strictest_limit.map(|b| round1(b as f64 / 1_048_576.0)),
        strictest_avail.map(|b| round1(b as f64 / 1_048_576.0)),
    )
}

pub fn parse_proc_stat_majflt(text: &str) -> Option<u64> {
    // Process comm field in `/proc/self/stat` can contain spaces and `)`; anchor at the last `)`.
    let after_comm = text.rsplit_once(')')?.1;
    // Fields after `)` start at field 3 (`state`); `majflt` is field 12 => index 9 (0-based).
    after_comm.split_whitespace().nth(9)?.parse::<u64>().ok()
}

pub fn parse_proc_io_read_bytes(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let mut it = line.split_whitespace();
        (it.next() == Some("read_bytes:")).then(|| it.next().and_then(|v| v.parse::<u64>().ok()))?
    })
}

pub fn read_ram_metrics_from(meminfo_path: &Path) -> Option<RamMetrics> {
    let text = fs::read_to_string(meminfo_path).ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut swap_total_kb: u64 = 0;
    let mut swap_free_kb: u64 = 0;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(k) = it.next() else { continue };
        let Some(v) = it.next().and_then(|n| n.parse::<u64>().ok()) else {
            continue;
        };
        match k {
            "MemTotal:" => total_kb = Some(v),
            "MemAvailable:" => avail_kb = Some(v),
            "SwapTotal:" => swap_total_kb = v,
            "SwapFree:" => swap_free_kb = v,
            _ => {}
        }
    }
    let total_mib = (total_kb? as f64) / 1024.0;
    let avail_mib = (avail_kb? as f64) / 1024.0;
    let used_mib = (total_mib - avail_mib).max(0.0);
    Some(RamMetrics {
        total_mib: round1(total_mib),
        available_mib: round1(avail_mib),
        used_mib: round1(used_mib),
        total_gib: round1(total_mib / 1024.0),
        used_gib: round1(used_mib / 1024.0),
        swap_total_mib: round1((swap_total_kb as f64) / 1024.0),
        swap_free_mib: round1((swap_free_kb as f64) / 1024.0),
        cgroup_limit_mib: None,
        cgroup_available_mib: None,
        psi_some_avg10: None,
        psi_full_avg10: None,
        available_is_estimated: None,
        memory_pressure_level: None,
        ..Default::default()
    })
}

#[cfg(not(any(windows, target_os = "macos")))]
pub(crate) fn read_ram_metrics_linux() -> Option<RamMetrics> {
    let mut m = read_ram_metrics_from(Path::new("/proc/meminfo"))?;
    let (cg_lim, cg_avail) =
        read_cgroup_v2_memory_from(Path::new("/proc/self/cgroup"), Path::new("/sys/fs/cgroup"));
    m.cgroup_limit_mib = cg_lim;
    m.cgroup_available_mib = cg_avail;
    if let Ok(psi_text) = fs::read_to_string("/proc/pressure/memory") {
        let (s10, f10) = parse_psi_memory_text(&psi_text);
        m.psi_some_avg10 = s10;
        m.psi_full_avg10 = f10;
    }
    if let Ok(stat_text) = fs::read_to_string("/proc/self/stat") {
        m.major_page_faults = parse_proc_stat_majflt(&stat_text);
    }
    if let Ok(io_text) = fs::read_to_string("/proc/self/io") {
        m.disk_read_bytes = parse_proc_io_read_bytes(&io_text);
    }
    Some(m)
}
