//! Unified, D3cold-safe multi-vendor GPU telemetry & discovery providers:
//! - NVIDIA (`0x10de`): sysfs D3cold guard -> dynamic `libnvidia-ml.so.1` -> `nvidia-smi` fallback
//! - AMD (`0x1002`): `amdgpu` sysfs (`mem_info_vram_*`, `gpu_busy_percent`, `hwmon` temp/power) + ROCm version
//! - Intel / Vulkan (`0x8086` + discrete Vulkan): DRM sysfs `hwmon` + Vulkan ICD availability & UMA budget

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Process-wide cached `libnvidia-ml.so.1` handle and resolved symbol pointers.
///
/// Repeated `dlopen` + `dlclose` cycles of `libnvidia-ml.so.1` leak 1 `anon_inode:[eventfd]`
/// per poll on NVIDIA Linux drivers (exhausting default `RLIMIT_NOFILE=1024` in ~84 minutes of
/// 5 s background telemetry polling and causing `EMFILE` accept errors). Keeping the shared
/// library and its resolved `dlsym` pointers mapped once (lazily, ONLY when a non-suspended
/// NVIDIA GPU is queried) while calling `nvmlInit_v2()` / `nvmlShutdown()` per poll preserves
/// D3cold sleep safety with zero FD leaks and zero per-poll symbol lookup overhead.
struct NvmlApi {
    _lib: libloading::Library,
    init: unsafe extern "C" fn() -> NvmlReturn,
    shutdown: unsafe extern "C" fn() -> NvmlReturn,
    by_bus: unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn,
    get_name: unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn,
    get_mem: unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
    get_drv: Option<unsafe extern "C" fn(*mut c_char, c_uint) -> NvmlReturn>,
    get_util: Option<unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn>,
    get_temp: Option<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn>,
    get_power: Option<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn>,
    get_power_lim: Option<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn>,
    get_uuid: Option<unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn>,
}

static NVML_API: OnceLock<Option<NvmlApi>> = OnceLock::new();
static NVML_LOCK: Mutex<()> = Mutex::new(());

#[repr(C)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

type NvmlReturn = c_int;
type NvmlDevice = *mut c_void;
const NVML_SUCCESS: NvmlReturn = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;

#[derive(Debug, Clone, Default)]
pub struct NvmlDeviceInfo {
    pub bus_id: String,
    pub uuid: Option<String>,
    pub pci_device_id: Option<String>,
    pub name: String,
    pub total_mib: f64,
    pub free_mib: f64,
    pub used_mib: f64,
    pub utilization_pct: f64,
    pub driver_version: Option<String>,
    pub temperature_c: Option<u32>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub pcie_max_speed_gts: f64,
    pub pcie_max_width: u32,
    pub pcie_max_bw_gbs: f64,
}

#[derive(Debug, Clone, Default)]
pub struct AmdSysfsInfo {
    pub name: String,
    pub total_mib: f64,
    pub free_mib: f64,
    pub used_mib: f64,
    pub utilization_pct: f64,
    pub driver_version: Option<String>,
    pub temperature_c: Option<u32>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub rocm_runtime_present: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VulkanIcdPresence {
    pub has_intel_icd: bool,
    pub has_amd_icd: bool,
    pub has_nvidia_icd: bool,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Normalize PCI bus IDs (`00000000:01:00.0`, `0000:01:00.0`, `01:00.0`) to canonical lowercase `dddd:bb:dd.f`.
pub fn normalize_pci_bus_id(raw: &str) -> String {
    let s: String = raw
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if s.is_empty() {
        return s;
    }
    let parts: Vec<&str> = s.split(':').collect();
    match parts.as_slice() {
        [bus, devfn] => format!("0000:{bus}:{devfn}"),
        [dom, bus, devfn] => {
            let trimmed = dom.trim_start_matches('0');
            let dom4 = if trimmed.len() <= 4 {
                format!("{trimmed:0>4}")
            } else {
                trimmed.to_string()
            };
            format!("{dom4}:{bus}:{devfn}")
        }
        _ => s,
    }
}

/// True when a Linux PCI sysfs `class` string identifies a display/3D/compute accelerator.
pub(crate) fn is_gpu_pci_class(cls: &str) -> bool {
    let c = cls.trim().to_ascii_lowercase();
    c.starts_with("0x0300") || c.starts_with("0x0302") || c.starts_with("0x0380")
}

fn vulkan_icd_library_exists(lib_path: &str, icd_dir: &Path, lib_dirs: &[PathBuf]) -> bool {
    let p = Path::new(lib_path);
    if p.is_absolute() {
        return p.is_file();
    }
    if lib_path.contains('/') || lib_path.contains('\\') {
        return icd_dir.join(p).is_file();
    }
    lib_dirs.iter().any(|d| d.join(p).is_file())
}

/// Inspect Vulkan ICD directories and verify each manifest's `ICD.library_path` resolves on disk.
pub fn detect_vulkan_icds_from_with_lib_dirs(
    dirs: &[&Path],
    lib_dirs: &[PathBuf],
) -> VulkanIcdPresence {
    let mut out = VulkanIcdPresence::default();
    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if !name.ends_with(".json") {
                continue;
            }
            let Ok(text) = fs::read_to_string(entry.path()) else {
                continue;
            };
            let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let Some(lib_path) = json
                .pointer("/ICD/library_path")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if !vulkan_icd_library_exists(lib_path, dir, lib_dirs) {
                continue;
            }
            if name.contains("intel") {
                out.has_intel_icd = true;
            }
            if name.contains("radeon") || name.contains("amd") {
                out.has_amd_icd = true;
            }
            if name.contains("nvidia") {
                out.has_nvidia_icd = true;
            }
        }
    }
    out
}

/// Inspect standard Linux Vulkan ICD directories without waking any GPU or loading Vulkan drivers.
pub fn detect_vulkan_icds_from(dirs: &[&Path]) -> VulkanIcdPresence {
    let mut lib_dirs: Vec<PathBuf> = [
        "/usr/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/local/lib",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect();
    if let Ok(ld) = std::env::var("LD_LIBRARY_PATH") {
        for seg in ld.split(':').filter(|s| !s.trim().is_empty()) {
            let p = PathBuf::from(seg);
            if !lib_dirs.contains(&p) {
                lib_dirs.push(p);
            }
        }
    }
    detect_vulkan_icds_from_with_lib_dirs(dirs, &lib_dirs)
}

pub fn detect_vulkan_icds() -> VulkanIcdPresence {
    detect_vulkan_icds_from(&[
        Path::new("/usr/share/vulkan/icd.d"),
        Path::new("/etc/vulkan/icd.d"),
    ])
}

/// Detect installed ROCm version from `/opt/rocm/.info/version` or `/sys/module/amdgpu/version`.
pub fn detect_rocm_version_from(rocm_version_file: &Path, amdgpu_mod_ver: &Path) -> Option<String> {
    if let Ok(s) = fs::read_to_string(rocm_version_file) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(format!("rocm-{trimmed}"));
        }
    }
    if let Ok(s) = fs::read_to_string(amdgpu_mod_ver) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(format!("amdgpu-{trimmed}"));
        }
    }
    None
}

/// Read temperature (C) and power draw/limit (W) from Linux PCI device `hwmon/hwmon*` directory.
pub fn read_pci_hwmon_metrics(pci_dev_dir: &Path) -> (Option<u32>, Option<f64>, Option<f64>) {
    let hwmon_root = pci_dev_dir.join("hwmon");
    let Ok(entries) = fs::read_dir(&hwmon_root) else {
        return (None, None, None);
    };
    let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    dirs.sort();
    let mut temp_c = None;
    let mut power_draw_w = None;
    let mut power_limit_w = None;

    for dir in dirs {
        if temp_c.is_none() {
            for cand in ["temp1_input", "temp2_input"] {
                if let Ok(raw) = fs::read_to_string(dir.join(cand)) {
                    if let Ok(milli_c) = raw.trim().parse::<u64>() {
                        if milli_c > 0 && milli_c < 200_000 {
                            temp_c = Some((milli_c / 1000) as u32);
                            break;
                        }
                    }
                }
            }
        }
        if power_draw_w.is_none() {
            for cand in ["power1_average", "power1_input"] {
                if let Ok(raw) = fs::read_to_string(dir.join(cand)) {
                    if let Ok(micro_w) = raw.trim().parse::<u64>() {
                        power_draw_w = Some(round1(micro_w as f64 / 1_000_000.0));
                        break;
                    }
                }
            }
        }
        if power_limit_w.is_none() {
            for cand in ["power1_cap", "power1_cap_max"] {
                if let Ok(raw) = fs::read_to_string(dir.join(cand)) {
                    if let Ok(micro_w) = raw.trim().parse::<u64>() {
                        if micro_w > 0 {
                            power_limit_w = Some(round1(micro_w as f64 / 1_000_000.0));
                            break;
                        }
                    }
                }
            }
        }
    }
    (temp_c, power_draw_w, power_limit_w)
}

/// Read AMD GPU VRAM, utilization, thermal/power, and product name purely from Linux sysfs (D3cold-safe).
pub fn read_amd_sysfs_info(
    pci_dev_dir: &Path,
    bus_id: &str,
    device_id: &str,
    rocm_version_file: &Path,
    amdgpu_mod_ver: &Path,
    kfd_dev_path: &Path,
) -> AmdSysfsInfo {
    let total_mib = fs::read_to_string(pci_dev_dir.join("mem_info_vram_total"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|b| round1(b as f64 / 1_048_576.0))
        .unwrap_or(0.0);
    let used_mib = fs::read_to_string(pci_dev_dir.join("mem_info_vram_used"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|b| round1(b as f64 / 1_048_576.0))
        .unwrap_or(0.0);
    let free_mib = round1((total_mib - used_mib).max(0.0));
    let utilization_pct = fs::read_to_string(pci_dev_dir.join("gpu_busy_percent"))
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(round1)
        .unwrap_or_else(|| {
            if total_mib > 0.0 {
                round1((used_mib / total_mib) * 100.0)
            } else {
                0.0
            }
        });
    let product_name = fs::read_to_string(pci_dev_dir.join("product_name"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let name = product_name.unwrap_or_else(|| format!("AMD GPU ({bus_id} {device_id})"));
    let (temperature_c, power_draw_w, power_limit_w) = read_pci_hwmon_metrics(pci_dev_dir);
    let driver_version = detect_rocm_version_from(rocm_version_file, amdgpu_mod_ver);
    // Require HSA (/dev/kfd) or ROCm userspace marker; amdgpu sysfs VRAM alone does not imply ROCm.
    let rocm_runtime_present = kfd_dev_path.exists() || rocm_version_file.is_file();

    AmdSysfsInfo {
        name,
        total_mib,
        free_mib,
        used_mib,
        utilization_pct,
        driver_version,
        temperature_c,
        power_draw_w,
        power_limit_w,
        rocm_runtime_present,
    }
}

/// Conservative UMA usable memory estimate for integrated GPUs (e.g., Intel Iris Xe, AMD APU)
/// based on `/proc/meminfo` (capped at 50% of total RAM to protect OS/desktop stability).
pub fn estimate_uma_vram_from_meminfo(meminfo_path: &Path) -> (f64, f64, f64) {
    let Ok(text) = fs::read_to_string(meminfo_path) else {
        return (0.0, 0.0, 0.0);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(k) = it.next() else { continue };
        let Some(v) = it.next().and_then(|n| n.parse::<u64>().ok()) else {
            continue;
        };
        match k {
            "MemTotal:" => total_kb = v,
            "MemAvailable:" => avail_kb = v,
            _ => {}
        }
    }
    if total_kb == 0 {
        return (0.0, 0.0, 0.0);
    }
    let ram_total_mib = total_kb as f64 / 1024.0;
    let ram_avail_mib = avail_kb as f64 / 1024.0;
    let uma_total = round1((ram_total_mib * 0.50).max(0.0));
    // Keep at least 20% of RAM or 3 GiB free for OS/desktop when advertising free UMA budget.
    let os_reserve = (ram_total_mib * 0.20).max(3072.0);
    let uma_free = round1((ram_avail_mib - os_reserve).max(0.0).min(uma_total));
    let uma_used = round1((uma_total - uma_free).max(0.0));
    (uma_total, uma_free, uma_used)
}

/// Query active NVIDIA GPUs via dynamically loaded `libnvidia-ml.so.1`.
///
/// SAFETY: All signatures match the stable NVIDIA Management Library (NVML) C ABI.
/// Callers MUST pass only PCI bus IDs verified as non-suspended (`runtime_status != "suspended"`).
pub fn query_nvml_by_bus_ids(active_bus_ids: &[String]) -> BTreeMap<String, NvmlDeviceInfo> {
    let mut map = BTreeMap::new();
    if active_bus_ids.is_empty() {
        return map;
    }
    let _nvml_guard = NVML_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(api) = NVML_API
        // SAFETY: Loading NVML once and retaining `_lib` alongside the resolved fn pointers inside a static `OnceLock` keeps every pointer valid for process lifetime.
        .get_or_init(|| unsafe {
            let lib = libloading::Library::new("libnvidia-ml.so.1")
                .or_else(|_| libloading::Library::new("libnvidia-ml.so"))
                .ok()?;
            let init = *lib
                .get::<unsafe extern "C" fn() -> NvmlReturn>(b"nvmlInit_v2")
                .ok()?;
            let shutdown = *lib
                .get::<unsafe extern "C" fn() -> NvmlReturn>(b"nvmlShutdown")
                .ok()?;
            let by_bus = *lib
                .get::<unsafe extern "C" fn(*const c_char, *mut NvmlDevice) -> NvmlReturn>(
                    b"nvmlDeviceGetHandleByPciBusId_v2",
                )
                .ok()?;
            let get_name = *lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn>(
                    b"nvmlDeviceGetName",
                )
                .ok()?;
            let get_mem = *lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn>(
                    b"nvmlDeviceGetMemoryInfo",
                )
                .ok()?;
            let get_drv = lib
                .get::<unsafe extern "C" fn(*mut c_char, c_uint) -> NvmlReturn>(
                    b"nvmlSystemGetDriverVersion",
                )
                .ok()
                .map(|s| *s);
            let get_util = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn>(
                    b"nvmlDeviceGetUtilizationRates",
                )
                .ok()
                .map(|s| *s);
            let get_temp = lib
                .get::<unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn>(
                    b"nvmlDeviceGetTemperature",
                )
                .ok()
                .map(|s| *s);
            let get_power = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn>(
                    b"nvmlDeviceGetPowerUsage",
                )
                .ok()
                .map(|s| *s);
            let get_power_lim = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn>(
                    b"nvmlDeviceGetEnforcedPowerLimit",
                )
                .ok()
                .map(|s| *s);
            let get_uuid = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn>(
                    b"nvmlDeviceGetUUID",
                )
                .ok()
                .map(|s| *s);
            Some(NvmlApi {
                _lib: lib,
                init,
                shutdown,
                by_bus,
                get_name,
                get_mem,
                get_drv,
                get_util,
                get_temp,
                get_power,
                get_power_lim,
                get_uuid,
            })
        })
        .as_ref()
    else {
        return map;
    };

    // SAFETY: NVML function signatures match the stable C ABI, `NVML_LOCK` serializes init/shutdown, and all output pointers are valid stack locals.
    unsafe {
        if (api.init)() != NVML_SUCCESS {
            return map;
        }
        let driver_version = api.get_drv.and_then(|f| {
            let mut buf = [0 as c_char; 80];
            if f(buf.as_mut_ptr(), buf.len() as c_uint) == NVML_SUCCESS {
                Some(CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned())
            } else {
                None
            }
        });

        for bus_id in active_bus_ids {
            let Ok(c_bus) = CString::new(bus_id.as_str()) else {
                continue;
            };
            let mut handle: NvmlDevice = std::ptr::null_mut();
            if (api.by_bus)(c_bus.as_ptr(), &mut handle) != NVML_SUCCESS || handle.is_null() {
                continue;
            }
            let mut name_buf = [0 as c_char; 96];
            let name = if (api.get_name)(handle, name_buf.as_mut_ptr(), name_buf.len() as c_uint)
                == NVML_SUCCESS
            {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("NVIDIA GPU ({bus_id})")
            };
            let mut mem = NvmlMemory {
                total: 0,
                free: 0,
                used: 0,
            };
            if (api.get_mem)(handle, &mut mem) != NVML_SUCCESS {
                continue;
            }
            let total_mib = mem.total as f64 / 1_048_576.0;
            let free_mib = mem.free as f64 / 1_048_576.0;
            let used_mib = mem.used as f64 / 1_048_576.0;
            let mut util_pct = if total_mib > 0.0 {
                (used_mib / total_mib) * 100.0
            } else {
                0.0
            };
            if let Some(f) = api.get_util {
                let mut u = NvmlUtilization { gpu: 0, memory: 0 };
                if f(handle, &mut u) == NVML_SUCCESS {
                    util_pct = f64::from(u.gpu);
                }
            }
            let temperature_c = api.get_temp.and_then(|f| {
                let mut t: c_uint = 0;
                (f(handle, NVML_TEMPERATURE_GPU, &mut t) == NVML_SUCCESS).then_some(t)
            });
            let power_draw_w = api.get_power.and_then(|f| {
                let mut mw: c_uint = 0;
                (f(handle, &mut mw) == NVML_SUCCESS).then(|| round1(f64::from(mw) / 1000.0))
            });
            let power_limit_w = api.get_power_lim.and_then(|f| {
                let mut mw: c_uint = 0;
                (f(handle, &mut mw) == NVML_SUCCESS).then(|| round1(f64::from(mw) / 1000.0))
            });
            let uuid = api.get_uuid.and_then(|f| {
                let mut ubuf = [0 as c_char; 96];
                (f(handle, ubuf.as_mut_ptr(), ubuf.len() as c_uint) == NVML_SUCCESS).then(|| {
                    CStr::from_ptr(ubuf.as_ptr())
                        .to_string_lossy()
                        .trim()
                        .to_string()
                })
            });
            let canonical_bus = normalize_pci_bus_id(bus_id);
            map.insert(
                canonical_bus.clone(),
                NvmlDeviceInfo {
                    bus_id: canonical_bus,
                    uuid: uuid.filter(|s| !s.is_empty()),
                    pci_device_id: None,
                    name,
                    total_mib: round1(total_mib),
                    free_mib: round1(free_mib),
                    used_mib: round1(used_mib),
                    utilization_pct: round1(util_pct),
                    driver_version: driver_version.clone(),
                    temperature_c,
                    power_draw_w,
                    power_limit_w,
                    pcie_max_speed_gts: 0.0,
                    pcie_max_width: 0,
                    pcie_max_bw_gbs: 0.0,
                },
            );
        }
        let _ = (api.shutdown)();
    }
    map
}

/// Normalize `nvidia-smi`'s `pci.device_id` (`0x25A010DE` -> `0x25a0`, matching Linux sysfs).
fn normalize_nvidia_pci_device_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("[N/A]") {
        return None;
    }
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.len() >= 4 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        // nvidia-smi emits 8 hex digits as <device_id><vendor_id> (e.g. 25A010DE).
        let dev4 = if hex.len() == 8 { &hex[..4] } else { hex };
        return Some(format!("0x{}", dev4.to_ascii_lowercase()));
    }
    None
}

fn pcie_gen_to_speed_gts(gen: u32) -> f64 {
    match gen {
        1 => 2.5,
        2 => 5.0,
        3 => 8.0,
        4 => 16.0,
        5 => 32.0,
        _ => 0.0,
    }
}

/// Spawn a subprocess and return stdout UTF-8 if it exits 0 before `timeout`; kills and reaps otherwise.
pub(crate) fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> Option<String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = std::time::Instant::now() + timeout;
    let mut poll_ms = 1u64;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            if !status.success() {
                return None;
            }
            let out = child.wait_with_output().ok()?;
            return Some(String::from_utf8_lossy(&out.stdout).into_owned());
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        let rem = deadline.saturating_duration_since(now);
        std::thread::sleep(Duration::from_millis(poll_ms).min(rem));
        poll_ms = (poll_ms * 2).min(20);
    }
}

fn parse_nvidia_smi_csv(text: &str) -> Vec<NvmlDeviceInfo> {
    let mut devices = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 5 {
            continue;
        }
        let Ok(free) = parts[3].parse::<f64>() else {
            continue;
        };
        let Ok(total) = parts[4].parse::<f64>() else {
            continue;
        };
        if !total.is_finite() || !free.is_finite() || total <= 0.0 || free < 0.0 {
            continue;
        }
        let derived_used = (total - free).max(0.0);
        // Windows WDDM drivers frequently report memory.used = 0 or [N/A] while
        // memory.total - memory.free reflects reserved/driver VRAM (e.g. 131 MiB).
        let used = match parts[2].parse::<f64>() {
            Ok(u) if u.is_finite() && u > 0.0 => u,
            Ok(u) if u.is_finite() && u == 0.0 && derived_used > 0.0 => derived_used,
            Ok(u) if u.is_finite() && u == 0.0 => 0.0,
            _ => derived_used,
        };
        let temp = parts
            .get(5)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|t| t.is_finite() && *t >= 0.0)
            .map(|t| t.round() as u32);
        let util = parts
            .get(6)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|u| u.is_finite() && *u >= 0.0)
            .unwrap_or(if total > 0.0 {
                (used / total) * 100.0
            } else {
                0.0
            });
        let uuid = parts
            .get(7)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("[N/A]"));
        let pcie_max_gen = parts
            .get(8)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let pcie_max_width = parts
            .get(9)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let pcie_max_speed_gts = pcie_gen_to_speed_gts(pcie_max_gen);
        let pcie_max_bw_gbs = super::gpu::estimate_pcie_bw_gbs(pcie_max_speed_gts, pcie_max_width);
        let driver_version = parts
            .get(10)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("[N/A]"));
        let pci_device_id = parts
            .get(11)
            .and_then(|s| normalize_nvidia_pci_device_id(s));
        devices.push(NvmlDeviceInfo {
            bus_id: normalize_pci_bus_id(parts[0]),
            uuid,
            pci_device_id,
            name: parts[1].to_string(),
            used_mib: round1(used),
            free_mib: round1(free),
            total_mib: round1(total),
            utilization_pct: round1(util),
            driver_version,
            temperature_c: temp,
            power_draw_w: None,
            power_limit_w: None,
            pcie_max_speed_gts,
            pcie_max_width,
            pcie_max_bw_gbs,
        });
    }
    devices
}

/// Fallback NVIDIA CLI query (invoked ONLY when no NVIDIA GPU is suspended in D3cold).
pub fn query_nvidia_smi_fallback() -> Option<Vec<NvmlDeviceInfo>> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=pci.bus_id,name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu,uuid,pcie.link.gen.max,pcie.link.width.max,driver_version,pci.device_id",
        "--format=csv,noheader,nounits",
    ]);
    let text = run_command_with_timeout(&mut cmd, Duration::from_millis(1500))?;
    let devices = parse_nvidia_smi_csv(&text);
    (!devices.is_empty()).then_some(devices)
}

#[cfg(test)]
mod nvidia_smi_parse_tests {
    use super::*;

    #[test]
    fn reconciles_wddm_zero_and_na_used_vram_and_float_temp() {
        let sample = "00000000:01:00.0, NVIDIA GeForce RTX 3050 Ti Laptop GPU, 0, 3965, 4096, 42.97, 0, GPU-2a47127d\n";
        let devs = parse_nvidia_smi_csv(sample);
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].used_mib, 131.0);
        assert_eq!(devs[0].free_mib, 3965.0);
        assert_eq!(devs[0].total_mib, 4096.0);
        assert_eq!(devs[0].temperature_c, Some(43));

        let na = "00000000:01:00.0, Test GPU, [N/A], 3000, 4096, [N/A], [N/A], [N/A]\n";
        let devs_na = parse_nvidia_smi_csv(na);
        assert_eq!(devs_na[0].used_mib, 1096.0);
        assert_eq!(devs_na[0].temperature_c, None);
    }

    #[test]
    fn parses_extended_pcie_driver_and_device_id_columns() {
        let sample = "00000000:01:00.0, NVIDIA GeForce RTX 3050 Ti Laptop GPU, 131, 3965, 4096, 41, 2, GPU-abc, 4, 8, 621.24, 0x25A010DE\n";
        let devs = parse_nvidia_smi_csv(sample);
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].pci_device_id.as_deref(), Some("0x25a0"));
        assert_eq!(devs[0].driver_version.as_deref(), Some("621.24"));
        assert_eq!(devs[0].pcie_max_speed_gts, 16.0);
        assert_eq!(devs[0].pcie_max_width, 8);
        assert!(devs[0].pcie_max_bw_gbs > 10.0);
        assert_eq!(normalize_nvidia_pci_device_id("[N/A]"), None);
        assert_eq!(
            normalize_nvidia_pci_device_id("0x25A0").as_deref(),
            Some("0x25a0")
        );
    }

    #[test]
    fn validates_vulkan_icd_library_path_and_rejects_stale_manifests() {
        let tmp = tempfile::TempDir::new().unwrap();
        let icd_dir = tmp.path().join("icd.d");
        let lib_dir = tmp.path().join("lib");
        fs::create_dir_all(&icd_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        fs::write(icd_dir.join("intel_empty.json"), "{}").unwrap();
        fs::write(
            icd_dir.join("amd_stale.json"),
            r#"{"ICD":{"library_path":"/nonexistent/libvulkan_radeon.so"}}"#,
        )
        .unwrap();
        let stale = detect_vulkan_icds_from_with_lib_dirs(
            &[icd_dir.as_path()],
            std::slice::from_ref(&lib_dir),
        );
        assert!(!stale.has_intel_icd);
        assert!(!stale.has_amd_icd);

        let real_so = lib_dir.join("libvulkan_intel.so");
        fs::write(&real_so, b"").unwrap();
        let rel_dir = icd_dir.join("sub");
        fs::create_dir_all(&rel_dir).unwrap();
        fs::write(rel_dir.join("libvulkan_radeon.so"), b"").unwrap();

        fs::write(icd_dir.join("intel_bad_json.json"), "{not-json").unwrap();
        fs::write(
            icd_dir.join("intel_missing_rel.json"),
            r#"{"ICD":{"library_path":"./sub/missing.so"}}"#,
        )
        .unwrap();
        fs::write(
            icd_dir.join("amd_missing_soname.json"),
            r#"{"ICD":{"library_path":"libvulkan_nonexistent.so"}}"#,
        )
        .unwrap();
        let neg = detect_vulkan_icds_from_with_lib_dirs(
            &[icd_dir.as_path()],
            std::slice::from_ref(&lib_dir),
        );
        assert!(!neg.has_intel_icd);
        assert!(!neg.has_amd_icd);

        let intel_manifest = serde_json::json!({
            "ICD": { "library_path": real_so.to_string_lossy() }
        })
        .to_string();
        fs::write(icd_dir.join("intel_icd.json"), intel_manifest).unwrap();
        // Verify JSON escaping handles Windows backslash paths cleanly.
        let win_escaped = serde_json::json!({
            "ICD": { "library_path": r"C:\Users\runneradmin\AppData\Local\Temp\libvulkan_intel.so" }
        })
        .to_string();
        let win_parsed: serde_json::Value = serde_json::from_str(&win_escaped).unwrap();
        assert_eq!(
            win_parsed
                .pointer("/ICD/library_path")
                .and_then(|v| v.as_str()),
            Some(r"C:\Users\runneradmin\AppData\Local\Temp\libvulkan_intel.so")
        );
        fs::write(
            icd_dir.join("amd_rel_icd.json"),
            r#"{"ICD":{"library_path":"./sub/libvulkan_radeon.so"}}"#,
        )
        .unwrap();
        fs::write(
            icd_dir.join("nvidia_icd.json"),
            r#"{"ICD":{"library_path":"libvulkan_intel.so"}}"#,
        )
        .unwrap();
        let ok = detect_vulkan_icds_from_with_lib_dirs(&[icd_dir.as_path()], &[lib_dir]);
        assert!(ok.has_intel_icd);
        assert!(ok.has_amd_icd);
        assert!(ok.has_nvidia_icd);
    }

    #[test]
    fn nvml_empty_bus_ids_returns_empty_without_probing() {
        assert!(query_nvml_by_bus_ids(&[]).is_empty());
    }
}
