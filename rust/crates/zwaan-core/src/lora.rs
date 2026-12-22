use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::LoraScaleEntry;
use crate::gguf::inspect_gguf_layout;
use crate::planner::{plan_universal_placement, UniversalPlanRequest};

pub const DEFAULT_MAX_LORAS: usize = 4;
pub const DEFAULT_LORA_VRAM_OVERHEAD_MIB: f64 = 32.0;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiscoveredLora {
    pub name: String,
    pub path: String,
    pub architecture: String,
    pub size_mib: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraVerification {
    pub compatible: bool,
    pub reason: String,
}

fn normalize_model_tag(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Verify architecture, base-model metadata (when both present), target tensor presence,
/// and exact LoRA A/B matrix dimensions against a base GGUF.
pub fn verify_lora_compatibility(lora_path: &Path, base_model_path: &Path) -> LoraVerification {
    let Ok(lora) = inspect_gguf_layout(lora_path, true) else {
        return LoraVerification {
            compatible: false,
            reason: "unreadable LoRA GGUF header".into(),
        };
    };
    if !lora.is_lora {
        return LoraVerification {
            compatible: false,
            reason: "GGUF is not a LoRA adapter".into(),
        };
    }
    let Ok(base) = inspect_gguf_layout(base_model_path, true) else {
        return LoraVerification {
            compatible: false,
            reason: "unreadable base model GGUF header".into(),
        };
    };

    if lora.architecture.is_empty() || lora.architecture != base.architecture {
        return LoraVerification {
            compatible: false,
            reason: format!(
                "architecture mismatch (lora={:?}, base={:?})",
                lora.architecture, base.architecture
            ),
        };
    }

    // If BOTH LoRA and base declare a base-model fingerprint/name, reject conflicting families.
    if let (Some(lora_base), Some(base_id)) = (
        lora.base_model_name.as_deref(),
        base.general_basename
            .as_deref()
            .or(base.general_name.as_deref()),
    ) {
        let lb = normalize_model_tag(lora_base);
        let bi = normalize_model_tag(base_id);
        if !lb.is_empty() && !bi.is_empty() && !lb.contains(&bi) && !bi.contains(&lb) {
            return LoraVerification {
                compatible: false,
                reason: format!("base model mismatch (lora={lora_base:?}, base={base_id:?})"),
            };
        }
    }

    let Some(lora_shapes) = lora.tensor_shapes.as_ref().filter(|m| !m.is_empty()) else {
        return LoraVerification {
            compatible: false,
            reason: "missing tensor shape metadata".into(),
        };
    };
    let Some(base_shapes) = base.tensor_shapes.as_ref().filter(|m| !m.is_empty()) else {
        return LoraVerification {
            compatible: false,
            reason: "missing tensor shape metadata".into(),
        };
    };

    type LoraPair<'a> = (Option<&'a [u64]>, Option<&'a [u64]>);
    let mut pairs: BTreeMap<&str, LoraPair<'_>> = BTreeMap::new();
    for (name, dims) in lora_shapes {
        if let Some(target) = name.strip_suffix(".lora_a") {
            pairs.entry(target).or_insert((None, None)).0 = Some(dims.as_slice());
        } else if let Some(target) = name.strip_suffix(".lora_b") {
            pairs.entry(target).or_insert((None, None)).1 = Some(dims.as_slice());
        }
    }
    if pairs.is_empty() {
        return LoraVerification {
            compatible: false,
            reason: "no .lora_a/.lora_b tensors found".into(),
        };
    }

    for (target, (a_opt, b_opt)) in pairs {
        let Some(base_dims) = base_shapes.get(target) else {
            return LoraVerification {
                compatible: false,
                reason: format!("missing base tensor {target:?}"),
            };
        };
        if base_dims.len() < 2 {
            return LoraVerification {
                compatible: false,
                reason: format!("non-matrix base tensor {target:?}: {base_dims:?}"),
            };
        }
        let (Some(a_dims), Some(b_dims)) = (a_opt, b_opt) else {
            return LoraVerification {
                compatible: false,
                reason: format!("incomplete LoRA pair for {target:?}"),
            };
        };
        if a_dims.len() < 2 || b_dims.len() < 2 {
            return LoraVerification {
                compatible: false,
                reason: format!("invalid LoRA rank dims for {target:?}"),
            };
        }
        if a_dims[0] != base_dims[0] {
            return LoraVerification {
                compatible: false,
                reason: format!(
                    "input dim mismatch on {target:?}: lora_a={a_dims:?}, base={base_dims:?}"
                ),
            };
        }
        if b_dims[1] != base_dims[1] {
            return LoraVerification {
                compatible: false,
                reason: format!(
                    "output dim mismatch on {target:?}: lora_b={b_dims:?}, base={base_dims:?}"
                ),
            };
        }
        if a_dims[1] != b_dims[0] {
            return LoraVerification {
                compatible: false,
                reason: format!(
                    "rank mismatch on {target:?}: lora_a={a_dims:?}, lora_b={b_dims:?}"
                ),
            };
        }
        if a_dims[2..] != base_dims[2..] || b_dims[2..] != base_dims[2..] {
            return LoraVerification {
                compatible: false,
                reason: format!(
                    "extra dim mismatch on {target:?}: a={a_dims:?}, b={b_dims:?}, base={base_dims:?}"
                ),
            };
        }
    }

    LoraVerification {
        compatible: true,
        reason: "ok".into(),
    }
}

fn collect_ggufs_depth(root: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if !root.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    let mut subdirs = Vec::new();
    for p in paths {
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        {
            out.push(p);
        } else if depth > 0
            && p.is_dir()
            && !p
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with('.'))
                .unwrap_or(false)
        {
            subdirs.push(p);
        }
    }
    for sub in subdirs {
        collect_ggufs_depth(&sub, depth - 1, out);
    }
}

pub fn discover_local_loras(
    extra_dirs: &[PathBuf],
    repo_root: Option<&Path>,
    base_model_path: Option<&Path>,
    architecture: Option<&str>,
    max_adapters: usize,
) -> Vec<DiscoveredLora> {
    let mut roots: Vec<PathBuf> = extra_dirs.to_vec();
    if let Ok(env_dirs) = std::env::var("ZWAAN_LORA_DIRS") {
        for part in std::env::split_paths(&env_dirs) {
            if !part.as_os_str().is_empty() {
                roots.push(part);
            }
        }
    }
    if let Some(rr) = repo_root {
        roots.push(rr.join("scratch/models/loras"));
        roots.push(rr.join("scratch/models"));
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        roots.push(home.join(".argus_runtime/loras"));
        roots.push(home.join("models/loras"));
    }

    let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut seen_stems: BTreeSet<String> = BTreeSet::new();
    let mut found: Vec<DiscoveredLora> = Vec::new();

    for root in roots {
        let mut candidates = Vec::new();
        collect_ggufs_depth(&root, 2, &mut candidates);
        for p in candidates {
            let Ok(rp) = fs::canonicalize(&p) else {
                continue;
            };
            let Ok(sz) = fs::metadata(&rp).map(|m| m.len()) else {
                continue;
            };
            if !seen_paths.insert(rp.clone()) || !(64 * 1024..=1024 * 1024 * 1024).contains(&sz) {
                continue;
            }
            let stem = rp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let stem_low = stem.to_ascii_lowercase();
            if stem_low.is_empty() || seen_stems.contains(&stem_low) {
                continue;
            }
            let Ok(layout) = inspect_gguf_layout(&rp, false) else {
                continue;
            };
            if !layout.is_lora {
                continue;
            }
            if let Some(req_arch) = architecture {
                if layout.architecture != req_arch {
                    continue;
                }
            }
            if let Some(base) = base_model_path {
                if !verify_lora_compatibility(&rp, base).compatible {
                    continue;
                }
            }
            seen_stems.insert(stem_low);
            found.push(DiscoveredLora {
                name: stem,
                path: rp.to_string_lossy().into_owned(),
                architecture: layout.architecture,
                size_mib: ((sz as f64 / 1_048_576.0) * 10.0).round() / 10.0,
            });
        }
    }

    found.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
    });

    if max_adapters > 0 {
        found.truncate(max_adapters);
    }
    found
}

pub fn estimate_lora_vram_mib(lora_paths: &[String]) -> f64 {
    let mut total = 0.0;
    let mut count = 0usize;
    for p in lora_paths {
        if let Ok(m) = fs::metadata(p) {
            total += m.len() as f64 / 1_048_576.0;
            count += 1;
        }
    }
    if count > 0 {
        total + DEFAULT_LORA_VRAM_OVERHEAD_MIB
    } else {
        0.0
    }
}

#[derive(Debug, Clone)]
pub struct MultiLoraPlanRequest<'a> {
    pub free_vram_mib: Option<f64>,
    pub num_ctx: u32,
    pub kv_cache_type: &'a str,
    pub configured_lora_scales: Option<&'a [LoraScaleEntry]>,
    pub configured_lora_paths: Option<&'a [String]>,
    pub extra_dirs: &'a [PathBuf],
    pub repo_root: Option<&'a Path>,
    pub max_adapters: usize,
    pub vram_reserve_mib: f64,
}

impl<'a> Default for MultiLoraPlanRequest<'a> {
    fn default() -> Self {
        Self {
            free_vram_mib: None,
            num_ctx: 32_768,
            kv_cache_type: "f16",
            configured_lora_scales: None,
            configured_lora_paths: None,
            extra_dirs: &[],
            repo_root: None,
            max_adapters: DEFAULT_MAX_LORAS,
            vram_reserve_mib: 512.0,
        }
    }
}

pub fn plan_multi_lora_scales(
    base_model_path: &Path,
    req: &MultiLoraPlanRequest<'_>,
) -> Vec<(String, f64)> {
    if !base_model_path.is_file() {
        return Vec::new();
    }

    let mut candidates: Vec<(String, f64)> = Vec::new();
    if let Some(scales) = req.configured_lora_scales.filter(|s| !s.is_empty()) {
        for entry in scales {
            let (raw_p, scale) = entry.as_pair();
            let p = Path::new(raw_p);
            if !p.is_file() {
                continue;
            }
            if verify_lora_compatibility(p, base_model_path).compatible {
                let canon = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
                candidates.push((canon.to_string_lossy().into_owned(), scale));
            }
        }
    } else if let Some(paths) = req.configured_lora_paths.filter(|s| !s.is_empty()) {
        for (idx, raw_p) in paths.iter().enumerate() {
            let p = Path::new(raw_p);
            if !p.is_file() {
                continue;
            }
            if verify_lora_compatibility(p, base_model_path).compatible {
                let canon = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
                candidates.push((
                    canon.to_string_lossy().into_owned(),
                    if idx == 0 { 1.0 } else { 0.0 },
                ));
            }
        }
    } else {
        let discovered = discover_local_loras(
            req.extra_dirs,
            req.repo_root,
            Some(base_model_path),
            None,
            req.max_adapters,
        );
        for (idx, item) in discovered.into_iter().enumerate() {
            let scale = if idx == 0 { 1.0 } else { 0.0 };
            candidates.push((item.path, scale));
        }
    }

    candidates.truncate(req.max_adapters);
    let Some(free_vram_mib) = req.free_vram_mib else {
        return candidates;
    };
    if candidates.is_empty() {
        return candidates;
    }

    let layout = inspect_gguf_layout(base_model_path, false).ok();
    let budget_mib = if let Some(ref lay) = layout {
        let ureq = UniversalPlanRequest {
            free_vram_mib,
            gpu_usable: free_vram_mib > 0.0,
            num_ctx: req.num_ctx,
            kv_cache_type: req.kv_cache_type,
            vram_reserve_mib: Some(req.vram_reserve_mib),
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            vision_enabled: false,
            ..Default::default()
        };
        plan_universal_placement(Some(lay), &ureq)
            .map(|p| (p.remaining_idle_vram_mib - req.vram_reserve_mib).max(0.0))
            .unwrap_or(0.0)
    } else {
        (free_vram_mib - req.vram_reserve_mib).max(0.0)
    };

    let mut selected = Vec::new();
    let mut used_mib = DEFAULT_LORA_VRAM_OVERHEAD_MIB;
    for (p, scale) in candidates {
        let Ok(sz) = fs::metadata(&p).map(|m| m.len()) else {
            continue;
        };
        let sz_mib = sz as f64 / 1_048_576.0;
        if used_mib + sz_mib > budget_mib {
            break;
        }
        selected.push((p, scale));
        used_mib += sz_mib;
    }
    selected
}
