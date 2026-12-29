//! Cross-vendor `llama-server` binary discovery, compiled backend inspection,
//! libargus marker probing, and multi-distro dynamic library path assembly.

use std::fs::{self, File};
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::hw_discovery::{CpuIsaCapabilities, GpuBackendKind};

pub const PINNED_UPSTREAM_LLAMA_REV: &str = "1579b02545274244eb159d204218d8dfab37baf0";

/// Provenance & binary cache fingerprint written beside `llama-server` by `scripts/build_backend.sh`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BinaryBuildFingerprint {
    #[serde(default)]
    pub schema_version: u32,
    pub profile: String,
    pub cpu_isa: String,
    pub gpu_arch: String,
    pub backend: String,
    pub compiler_version: String,
    pub runtime_version: String,
    pub upstream_commit: String,
    pub fingerprint: String,
}

impl BinaryBuildFingerprint {
    pub fn canonical_cache_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.profile,
            self.cpu_isa,
            self.gpu_arch,
            self.backend,
            self.compiler_version,
            self.runtime_version,
            self.upstream_commit
        )
    }
}

/// Read sibling `argus_build_fingerprint.json` next to `llama-server`, if present.
pub fn read_binary_build_fingerprint(binary_path: &Path) -> Option<BinaryBuildFingerprint> {
    let parent = binary_path.parent()?;
    let fp_path = parent.join("argus_build_fingerprint.json");
    let text = fs::read_to_string(fp_path).ok()?;
    serde_json::from_str::<BinaryBuildFingerprint>(&text).ok()
}

/// Guard against running an AVX-512 native binary on an AVX2-only CPU (prevents T4-style SIGILL).
pub fn binary_build_fingerprint_matches_host(
    fp: &BinaryBuildFingerprint,
    host_isa: &CpuIsaCapabilities,
) -> std::result::Result<(), String> {
    let isa = fp.cpu_isa.to_ascii_lowercase();
    if isa.contains("avx512vnni") && !host_isa.avx512vnni {
        return Err(format!(
            "binary requires CPU ISA '{}' (profile='{}'), but host only supports '{}'; rebuild with `--profile portable`",
            fp.cpu_isa,
            fp.profile,
            host_isa.summary_tag()
        ));
    }
    if isa.contains("avx512") && !host_isa.avx512f {
        return Err(format!(
            "binary requires CPU ISA '{}' (profile='{}'), but host only supports '{}'; rebuild with `--profile portable`",
            fp.cpu_isa,
            fp.profile,
            host_isa.summary_tag()
        ));
    }
    if isa.contains("avx2") && !host_isa.avx2 {
        return Err(format!(
            "binary requires CPU ISA '{}' (profile='{}'), but host only supports '{}'",
            fp.cpu_isa,
            fp.profile,
            host_isa.summary_tag()
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BinaryBackendInfo {
    pub binary_path: String,
    pub compiled_backends: Vec<GpuBackendKind>,
    pub primary_backend: GpuBackendKind,
    pub has_ref_extensions: bool,
    pub is_local_ref_build: bool,
    pub supports_lazy_mode: bool,
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| {
            #[cfg(unix)]
            {
                m.is_file() && (m.permissions().mode() & 0o111 != 0)
            }
            #[cfg(not(unix))]
            {
                m.is_file()
            }
        })
        .unwrap_or(false)
}

fn build_dir_order(preferred: Option<GpuBackendKind>) -> Vec<&'static str> {
    let mut order = Vec::with_capacity(8);
    if let Some(kind) = preferred {
        match kind {
            GpuBackendKind::Cuda => {
                order.push("build-cuda");
                order.push("build-cuda-portable");
            }
            GpuBackendKind::Rocm => {
                order.push("build-rocm");
                order.push("build-rocm-portable");
            }
            GpuBackendKind::Vulkan => {
                order.push("build-vulkan");
                order.push("build-vulkan-portable");
            }
            GpuBackendKind::CpuOnly => {
                order.push("build-cpu");
                order.push("build-cpu-portable");
            }
            _ => {}
        }
    }
    for dir in [
        "build-cuda",
        "build-cuda-portable",
        "build-rocm",
        "build-rocm-portable",
        "build-vulkan",
        "build-vulkan-portable",
        "build-cpu",
        "build-cpu-portable",
    ] {
        if !order.contains(&dir) {
            order.push(dir);
        }
    }
    order
}

/// Locate the preferred local ARGUS `llama-server` binary across v2.4.0 and v2.3.0 build trees.
pub fn default_ref_llama_server_for_backend(
    preferred: Option<GpuBackendKind>,
    repo_root: Option<&Path>,
) -> Option<PathBuf> {
    for key in ["ZWAAN_LLAMA_SERVER", "ARGUS_LLAMA_SERVER"] {
        if let Ok(env_bin) = std::env::var(key) {
            if !env_bin.trim().is_empty() {
                return Some(PathBuf::from(env_bin));
            }
        }
    }
    let rr = repo_root?;
    let dirs = build_dir_order(preferred);
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    for tree in ["scratch/llama.cpp-v240", "scratch/llama.cpp-next"] {
        for bdir in &dirs {
            let p = rr.join(tree).join(bdir).join("bin").join(exe_name);
            if is_executable_file(&p) {
                return Some(p);
            }
        }
    }
    None
}

pub fn default_ref_llama_server(repo_root: Option<&Path>) -> Option<PathBuf> {
    default_ref_llama_server_for_backend(None, repo_root)
}

pub fn resolve_llama_server_binary_for_backend(
    explicit: Option<&str>,
    preferred: Option<GpuBackendKind>,
    repo_root: Option<&Path>,
) -> String {
    if let Some(ex) = explicit {
        if !ex.trim().is_empty() {
            return ex.to_string();
        }
    }
    if let Some(local) = default_ref_llama_server_for_backend(preferred, repo_root) {
        if is_executable_file(&local) {
            return local.to_string_lossy().into_owned();
        }
    }
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(exe_name);
            if is_executable_file(&cand) {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    exe_name.into()
}

pub fn resolve_llama_server_binary(explicit: Option<&str>, repo_root: Option<&Path>) -> String {
    resolve_llama_server_binary_for_backend(explicit, None, repo_root)
}

/// Scan a file once in bounded chunks for both `ARGUS_AUTO` and `--lazy-mode` byte markers.
fn scan_binary_markers(path: &Path) -> (bool, bool) {
    let Ok(mut file) = File::open(path) else {
        return (false, false);
    };
    let mut buf = vec![0u8; 1024 * 1024];
    let mut overlap = Vec::<u8>::new();
    let mut found_argus = false;
    let mut found_lazy = false;
    while let Ok(n) = file.read(&mut buf) {
        if n == 0 {
            break;
        }
        let mut window = Vec::with_capacity(overlap.len() + n);
        window.extend_from_slice(&overlap);
        window.extend_from_slice(&buf[..n]);
        if !found_argus && window.windows(10).any(|w| w == b"ARGUS_AUTO") {
            found_argus = true;
        }
        if !found_lazy && window.windows(11).any(|w| w == b"--lazy-mode") {
            found_lazy = true;
        }
        if found_argus && found_lazy {
            break;
        }
        overlap.clear();
        let keep = n.min(16);
        overlap.extend_from_slice(&buf[n - keep..n]);
    }
    (found_argus, found_lazy)
}

/// Inspect compiled GGML backends (`libggml-{cuda,hip,vulkan,metal}.so*`) and libargus/CLI markers
/// without executing the binary.
pub fn inspect_binary_backends(
    binary_path: &Path,
    expected_argus_bin: Option<&Path>,
) -> BinaryBackendInfo {
    let mut compiled = Vec::new();
    let mut scan_targets = Vec::new();
    let mut has_ref_extensions = false;
    let mut supports_lazy_mode = false;

    if binary_path.is_file() {
        scan_targets.push(binary_path.to_path_buf());
        if let Some(parent) = binary_path.parent() {
            if let Ok(entries) = fs::read_dir(parent) {
                let mut libs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
                libs.sort();
                let mut llama_so: Option<PathBuf> = None;
                let mut llama_common_so: Option<PathBuf> = None;
                for p in &libs {
                    let fname = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if (fname.starts_with("libggml-cuda.so") || fname == "ggml-cuda.dll")
                        && !compiled.contains(&GpuBackendKind::Cuda)
                    {
                        compiled.push(GpuBackendKind::Cuda);
                    } else if (fname.starts_with("libggml-hip.so") || fname == "ggml-hip.dll")
                        && !compiled.contains(&GpuBackendKind::Rocm)
                    {
                        compiled.push(GpuBackendKind::Rocm);
                    } else if (fname.starts_with("libggml-vulkan.so") || fname == "ggml-vulkan.dll")
                        && !compiled.contains(&GpuBackendKind::Vulkan)
                    {
                        compiled.push(GpuBackendKind::Vulkan);
                    } else if (fname.starts_with("libggml-metal.dylib")
                        || fname.starts_with("libggml-metal.so"))
                        && !compiled.contains(&GpuBackendKind::Metal)
                    {
                        compiled.push(GpuBackendKind::Metal);
                    } else if (fname.starts_with("libllama-common.so")
                        || fname == "llama-common.dll")
                        && (llama_common_so.is_none() || (p.is_file() && !p.is_symlink()))
                    {
                        llama_common_so = Some(p.clone());
                    } else if (fname.starts_with("libllama.so") || fname == "llama.dll")
                        && (llama_so.is_none() || (p.is_file() && !p.is_symlink()))
                    {
                        llama_so = Some(p.clone());
                    }
                }
                if let Some(so) = llama_so {
                    scan_targets.push(so);
                }
                if let Some(so) = llama_common_so {
                    scan_targets.push(so);
                }
            }
        }
    }

    // Fallback hint from canonical build directory name for static-linked builds or mock scripts.
    if compiled.is_empty() {
        let p_low = binary_path.to_string_lossy().to_ascii_lowercase();
        if p_low.contains("build-cuda") {
            compiled.push(GpuBackendKind::Cuda);
        } else if p_low.contains("build-rocm") || p_low.contains("build-hip") {
            compiled.push(GpuBackendKind::Rocm);
        } else if p_low.contains("build-vulkan") {
            compiled.push(GpuBackendKind::Vulkan);
        }
    }

    for cand in scan_targets {
        let Ok(meta) = fs::metadata(&cand) else {
            continue;
        };
        if meta.len() < 4096 {
            if expected_argus_bin
                .map(|e| fs::canonicalize(e).ok() == fs::canonicalize(binary_path).ok())
                .unwrap_or(false)
            {
                has_ref_extensions = true;
            }
            continue;
        }
        let (a, l) = scan_binary_markers(&cand);
        has_ref_extensions |= a;
        supports_lazy_mode |= l;
        if has_ref_extensions && supports_lazy_mode {
            break;
        }
    }

    let is_local_ref_build = expected_argus_bin
        .map(|d| fs::canonicalize(d).ok() == fs::canonicalize(binary_path).ok() || d == binary_path)
        .unwrap_or(false)
        || has_ref_extensions;
    let primary_backend = compiled.first().copied().unwrap_or(GpuBackendKind::CpuOnly);

    BinaryBackendInfo {
        binary_path: binary_path.to_string_lossy().into_owned(),
        compiled_backends: compiled,
        primary_backend,
        has_ref_extensions,
        is_local_ref_build,
        supports_lazy_mode,
    }
}

pub fn binary_has_ref_extensions(binary_path: &Path, expected_argus_bin: Option<&Path>) -> bool {
    inspect_binary_backends(binary_path, expected_argus_bin).has_ref_extensions
}

#[cfg(any(windows, test))]
const REQUIRED_CUDA12_DLLS: &[&str] = &["cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"];
#[cfg(any(windows, test))]
const REQUIRED_CUDA13_DLLS: &[&str] = &["cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"];

#[cfg(any(windows, test))]
fn has_dll_set(dir: &Path, dlls: &[&str]) -> bool {
    dir.is_dir() && dlls.iter().all(|dll| dir.join(dll).is_file())
}

#[cfg(any(windows, test))]
pub(crate) fn detect_cuda13_runtime_dirs_from(
    cuda_path_env: Option<&str>,
    path_env: Option<&str>,
    cuda_root: &Path,
) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !found.iter().any(|p| p == &dir) {
            found.push(dir);
        }
    };
    if let Some(raw) = cuda_path_env.map(str::trim).filter(|s| !s.is_empty()) {
        for rel in ["bin/x64", "bin"] {
            let cand = Path::new(raw).join(rel);
            if has_dll_set(&cand, REQUIRED_CUDA13_DLLS) {
                push_unique(cand);
            }
        }
    }
    if let Some(raw_path) = path_env {
        for seg in raw_path.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let cand = Path::new(seg);
            if has_dll_set(cand, REQUIRED_CUDA13_DLLS) {
                push_unique(cand.to_path_buf());
            }
        }
    }
    if cuda_root.is_dir() {
        let mut cands: Vec<(Vec<u32>, PathBuf)> = Vec::new();
        if let Ok(entries) = fs::read_dir(cuda_root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(ver) = parse_cuda_version_tuple(name) else {
                    continue;
                };
                if ver.first().copied() != Some(13) {
                    continue;
                }
                for rel in ["bin/x64", "bin"] {
                    let bin = path.join(rel);
                    if has_dll_set(&bin, REQUIRED_CUDA13_DLLS) {
                        cands.push((ver.clone(), bin));
                        break;
                    }
                }
            }
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, dir) in cands {
            push_unique(dir);
        }
    }
    found
}

/// Produce explicit side-by-side CUDA 12/13 diagnostic text when CUDA 12 DLLs are missing (Z10B-12).
#[cfg(any(windows, test))]
pub(crate) fn cuda_runtime_diagnostic_from(
    cuda_path_env: Option<&str>,
    path_env: Option<&str>,
    cuda_root: &Path,
) -> Option<String> {
    if find_cuda12_bin_dir_from(cuda_path_env, path_env, cuda_root).is_some() {
        return None;
    }
    let cuda13_dirs = detect_cuda13_runtime_dirs_from(cuda_path_env, path_env, cuda_root);
    if cuda13_dirs.is_empty() {
        return Some(
            "CUDA 12.x runtime DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll) were not found. Install the CUDA 12.8 runtime or set CUDA_PATH to a CUDA 12.x install."
                .into(),
        );
    }
    let dirs = cuda13_dirs
        .iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "CUDA 12.x runtime DLLs not found, but CUDA 13.x runtime DLLs (*_13.dll) were detected at: {dirs}. Zwaan CUDA 12.8 builds require CUDA 12.x DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll) and are NOT binary-compatible with CUDA 13.x. Install CUDA 12.8 side-by-side and point CUDA_PATH to the v12.8 directory (leaving CUDA 13.x intact if other tools use it)."
    ))
}

#[cfg(any(windows, test))]
fn parse_cuda_version_tuple(dirname: &str) -> Option<Vec<u32>> {
    let raw = dirname
        .trim()
        .strip_prefix('v')
        .or_else(|| dirname.trim().strip_prefix('V'))
        .unwrap_or_else(|| dirname.trim());
    let parts: Vec<&str> = raw.split('.').collect();
    if parts.is_empty()
        || parts
            .iter()
            .any(|p| p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    parts.into_iter().map(|p| p.parse::<u32>().ok()).collect()
}

#[cfg(any(windows, test))]
fn has_required_cuda12_dlls(dir: &Path) -> bool {
    has_dll_set(dir, REQUIRED_CUDA12_DLLS)
}

#[cfg(any(windows, test))]
fn find_cuda12_bin_dir_from(
    cuda_path_env: Option<&str>,
    path_env: Option<&str>,
    cuda_root: &Path,
) -> Option<PathBuf> {
    if let Some(raw) = cuda_path_env.map(str::trim).filter(|s| !s.is_empty()) {
        let cand = Path::new(raw).join("bin");
        if has_required_cuda12_dlls(&cand) {
            return Some(cand);
        }
    }
    if let Some(raw_path) = path_env {
        for seg in raw_path.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let cand = Path::new(seg);
            if has_required_cuda12_dlls(cand) {
                return Some(cand.to_path_buf());
            }
        }
    }
    if cuda_root.is_dir() {
        let mut cands: Vec<(Vec<u32>, PathBuf)> = Vec::new();
        if let Ok(entries) = fs::read_dir(cuda_root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(ver) = parse_cuda_version_tuple(name) else {
                    continue;
                };
                if ver.first().copied() != Some(12) {
                    continue;
                }
                let bin = path.join("bin");
                if has_required_cuda12_dlls(&bin) {
                    cands.push((ver, bin));
                }
            }
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0));
        if let Some((_, best)) = cands.into_iter().next() {
            return Some(best);
        }
    }
    None
}

/// Build dynamic library search path (`LD_LIBRARY_PATH` on Unix, `PATH` on Windows)
/// covering local `bin/` and validated CUDA/ROCm toolkit directories without adding non-existent paths.
pub fn build_runtime_ld_library_path(binary_path: &Path) -> Option<String> {
    let bin_dir = binary_path.parent()?.to_str()?;
    let mut parts: Vec<String> = vec![bin_dir.to_string()];
    #[cfg(windows)]
    {
        let cuda_path_env = std::env::var("CUDA_PATH").ok();
        let cur_path = std::env::var("PATH").ok();
        let cuda_root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Some(cuda_bin) =
            find_cuda12_bin_dir_from(cuda_path_env.as_deref(), cur_path.as_deref(), cuda_root)
        {
            if let Some(s) = cuda_bin.to_str() {
                if !parts.iter().any(|p| p == s) {
                    parts.push(s.to_string());
                }
            }
        }
        if let Some(ref cur) = cur_path {
            for seg in cur.split(';').filter(|s| !s.trim().is_empty()) {
                if !parts.iter().any(|p| p == seg) {
                    parts.push(seg.to_string());
                }
            }
        }
        Some(parts.join(";"))
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(cur_dyld) = std::env::var("DYLD_LIBRARY_PATH") {
            for seg in cur_dyld.split(':').filter(|s| !s.trim().is_empty()) {
                if !parts.iter().any(|p| p == seg) {
                    parts.push(seg.to_string());
                }
            }
        }
        Some(parts.join(":"))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        for candidate in [
            "/opt/cuda/lib64",
            "/usr/local/cuda/lib64",
            "/opt/rocm/lib",
            "/opt/rocm/lib64",
        ] {
            if Path::new(candidate).is_dir() && !parts.iter().any(|p| p == candidate) {
                parts.push(candidate.to_string());
            }
        }
        if let Ok(cur_ld) = std::env::var("LD_LIBRARY_PATH") {
            for seg in cur_ld.split(':').filter(|s| !s.trim().is_empty()) {
                if !parts.iter().any(|p| p == seg) {
                    parts.push(seg.to_string());
                }
            }
        }
        Some(parts.join(":"))
    }
}

#[cfg(test)]
mod cuda12_selection_tests {
    use super::*;
    use tempfile::TempDir;

    fn touch_cuda12(bin: &Path) {
        fs::create_dir_all(bin).unwrap();
        for dll in REQUIRED_CUDA12_DLLS {
            fs::write(bin.join(dll), b"MZ").unwrap();
        }
    }

    #[test]
    fn diagnoses_cuda13_x64_when_cuda12_absent() {
        let tmp = TempDir::new().unwrap();
        let cuda13_x64 = tmp.path().join("v13.0").join("bin").join("x64");
        fs::create_dir_all(&cuda13_x64).unwrap();
        for dll in REQUIRED_CUDA13_DLLS {
            fs::write(cuda13_x64.join(dll), b"MZ").unwrap();
        }
        assert!(find_cuda12_bin_dir_from(None, None, tmp.path()).is_none());
        let diag = cuda_runtime_diagnostic_from(None, None, tmp.path()).unwrap();
        assert!(diag.contains("side-by-side"));
        assert!(diag.contains("*_13.dll"));
        assert!(diag.contains("v13.0"));
    }

    #[test]
    fn skips_cuda13_and_incomplete_dirs_and_sorts_v12_numerically() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("CUDA");
        let v13 = root.join("v13.0").join("bin");
        fs::create_dir_all(&v13).unwrap();
        fs::write(v13.join("cublas64_13.dll"), b"MZ").unwrap();
        fs::write(v13.join("cudart64_13.dll"), b"MZ").unwrap();

        let v12_9_partial = root.join("v12.9").join("bin");
        fs::create_dir_all(&v12_9_partial).unwrap();
        fs::write(v12_9_partial.join("cudart64_12.dll"), b"MZ").unwrap();

        let v12_8 = root.join("v12.8").join("bin");
        touch_cuda12(&v12_8);

        let v13_str = root.join("v13.0").to_string_lossy().to_string();
        let picked = find_cuda12_bin_dir_from(Some(&v13_str), Some(v13.to_str().unwrap()), &root);
        assert_eq!(picked, Some(v12_8.clone()));

        let v12_10 = root.join("v12.10").join("bin");
        touch_cuda12(&v12_10);
        let picked_numeric = find_cuda12_bin_dir_from(Some(&v13_str), None, &root);
        assert_eq!(picked_numeric, Some(v12_10));
    }

    #[test]
    fn handles_unicode_path_and_returns_none_for_invalid_root() {
        let tmp = TempDir::new().unwrap();
        let uni = tmp.path().join("Türkçe Yol CUDA").join("v12.8").join("bin");
        touch_cuda12(&uni);
        let uni_root = tmp.path().join("Türkçe Yol CUDA").join("v12.8");
        let picked = find_cuda12_bin_dir_from(
            Some(uni_root.to_str().unwrap()),
            None,
            Path::new("/nonexistent"),
        );
        assert_eq!(picked, Some(uni));
        assert_eq!(
            find_cuda12_bin_dir_from(Some("Z:\\invalid\\cuda"), None, &tmp.path().join("missing")),
            None
        );
    }
}
