use std::fs;

use tempfile::TempDir;

use super::*;
use crate::hw_discovery::gpu::GpuBackendKind;

#[test]
#[cfg(unix)]
fn d3cold_multi_gpu_never_invokes_nvml_or_nvidia_smi() {
    let tmp = TempDir::new().unwrap();
    for slot in ["0000:01:00.0", "0000:65:00.0"] {
        let p = tmp.path().join(slot);
        fs::create_dir_all(p.join("power")).unwrap();
        fs::write(p.join("vendor"), "0x10de\n").unwrap();
        fs::write(p.join("class"), "0x030200\n").unwrap();
        fs::write(p.join("power/runtime_status"), "suspended\n").unwrap();
    }
    let tel = collect_gpu_telemetry_with_pci(tmp.path(), false);
    assert!(!tel.available);
    assert!(tel.all_suspended);
    assert_eq!(tel.source, "sysfs-d3cold");
    assert_eq!(tel.gpus.len(), 2);
    assert_eq!(tel.gpus[0].bus_id, "0000:01:00.0");
    assert_eq!(tel.gpus[1].bus_id, "0000:65:00.0");
}

#[test]
#[cfg(unix)]
fn amd_mi300x_sysfs_reports_192gb_vram_and_rocm_telemetry() {
    let tmp = TempDir::new().unwrap();
    let pci = tmp.path().join("pci");
    let amd = pci.join("0000:81:00.0");
    fs::create_dir_all(amd.join("power")).unwrap();
    fs::create_dir_all(amd.join("hwmon/hwmon0")).unwrap();
    fs::write(amd.join("vendor"), "0x1002\n").unwrap();
    fs::write(amd.join("device"), "0x74a1\n").unwrap();
    fs::write(amd.join("class"), "0x038000\n").unwrap();
    fs::write(amd.join("product_name"), "AMD Instinct MI300X\n").unwrap();
    fs::write(amd.join("power/runtime_status"), "active\n").unwrap();
    fs::write(amd.join("mem_info_vram_total"), "206158430208\n").unwrap();
    fs::write(amd.join("mem_info_vram_used"), "2147483648\n").unwrap();
    fs::write(amd.join("gpu_busy_percent"), "25\n").unwrap();
    fs::write(amd.join("hwmon/hwmon0/temp1_input"), "52000\n").unwrap();

    let empty_icd = tmp.path().join("icd.d");
    fs::create_dir_all(&empty_icd).unwrap();
    let kfd = tmp.path().join("kfd");
    fs::write(&kfd, "").unwrap();

    let tel = collect_gpu_telemetry_with_paths(
        &pci,
        &tmp.path().join("no_meminfo"),
        &[empty_icd.as_path()],
        &tmp.path().join("no_rocm"),
        &tmp.path().join("no_mod"),
        &kfd,
        false,
    );
    assert!(tel.available);
    assert!(!tel.all_suspended);
    assert_eq!(tel.source, "amdgpu-sysfs");
    assert_eq!(tel.primary_backend(), GpuBackendKind::Rocm);
    assert_eq!(tel.gpu_name, "AMD Instinct MI300X");
    assert!((tel.total_mib - 196_608.0).abs() < 1.0);
    assert!((tel.free_mib - 194_560.0).abs() < 1.0);
    assert_eq!(tel.utilization_pct, 25.0);
    assert_eq!(tel.gpus[0].temperature_c, Some(52));
}

#[test]
#[cfg(unix)]
fn intel_igpu_without_vulkan_icd_falls_back_cpu_and_with_icd_reports_vulkan_uma() {
    let tmp = TempDir::new().unwrap();
    let pci = tmp.path().join("pci");
    let igpu = pci.join("0000:00:02.0");
    fs::create_dir_all(igpu.join("power")).unwrap();
    fs::write(igpu.join("vendor"), "0x8086\n").unwrap();
    fs::write(igpu.join("device"), "0x9a49\n").unwrap();
    fs::write(igpu.join("class"), "0x030000\n").unwrap();
    fs::write(igpu.join("power/runtime_status"), "active\n").unwrap();

    let meminfo = tmp.path().join("meminfo");
    fs::write(
        &meminfo,
        "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n",
    )
    .unwrap();
    let icd_dir = tmp.path().join("icd.d");
    fs::create_dir_all(&icd_dir).unwrap();

    // Without vulkan-intel ICD -> clean CPU-only fallback
    let tel_no_icd = collect_gpu_telemetry_with_paths(
        &pci,
        &meminfo,
        &[icd_dir.as_path()],
        &tmp.path().join("no_rocm"),
        &tmp.path().join("no_mod"),
        &tmp.path().join("no_kfd"),
        true,
    );
    assert!(!tel_no_icd.available);
    assert_eq!(tel_no_icd.source, "cpu-only");
    assert_eq!(tel_no_icd.gpu_name, "CPU");

    // With vulkan-intel ICD pointing to an existing library -> usable Vulkan UMA telemetry
    let fake_vk = tmp.path().join("libvulkan_intel.so");
    fs::write(&fake_vk, b"").unwrap();
    fs::write(
        icd_dir.join("intel_icd.x86_64.json"),
        format!(r#"{{"ICD":{{"library_path":"{}"}}}}"#, fake_vk.display()),
    )
    .unwrap();
    let tel_vk = collect_gpu_telemetry_with_paths(
        &pci,
        &meminfo,
        &[icd_dir.as_path()],
        &tmp.path().join("no_rocm"),
        &tmp.path().join("no_mod"),
        &tmp.path().join("no_kfd"),
        true,
    );
    assert!(tel_vk.available);
    assert_eq!(tel_vk.source, "vulkan-uma");
    assert_eq!(tel_vk.primary_backend(), GpuBackendKind::Vulkan);
    assert!(tel_vk.is_unified_memory());
    assert!(tel_vk.total_mib > 15_000.0);
}

#[test]
#[cfg(unix)]
fn discovers_nvidia_pci_compute_controller_class_0380() {
    let tmp = TempDir::new().unwrap();
    let pci = tmp.path().join("pci");
    for (slot, vendor, cls) in [
        ("0000:01:00.0", "0x10de\n", "0x038000\n"),
        ("0000:02:00.0", "0x10de\n", "0x020000\n"),
        ("0000:03:00.0", "0x1002\n", "0x038000\n"),
    ] {
        let p = pci.join(slot);
        fs::create_dir_all(p.join("power")).unwrap();
        fs::write(p.join("vendor"), vendor).unwrap();
        fs::write(p.join("class"), cls).unwrap();
        fs::write(p.join("power/runtime_status"), "suspended\n").unwrap();
    }
    let devs = discover_nvidia_pci_devices(&pci);
    assert_eq!(devs.len(), 1);
    assert_eq!(devs[0].bus_id, "0000:01:00.0");
    assert_eq!(devs[0].pci_class, "0x038000");
}

#[test]
fn parses_proc_meminfo_accurately() {
    let tmp = TempDir::new().unwrap();
    let f = tmp.path().join("meminfo");
    fs::write(
        &f,
        "MemTotal:       32768000 kB\nMemFree:         2048000 kB\nMemAvailable:   24576000 kB\n",
    )
    .unwrap();
    let ram = read_ram_metrics_from(&f).unwrap();
    assert!((ram.total_mib - 32000.0).abs() < 0.1);
    assert!((ram.available_mib - 24000.0).abs() < 0.1);
    assert!((ram.used_mib - 8000.0).abs() < 0.1);
}

#[test]
fn parses_psi_memory_and_cgroup_v2_limits() {
    let psi = "some avg10=12.50 avg60=3.10 avg300=1.00 total=999\n\
               full avg10=4.20 avg60=1.00 avg300=0.50 total=123\n";
    let (some10, full10) = parse_psi_memory_text(psi);
    assert_eq!(some10, Some(12.5));
    assert_eq!(full10, Some(4.2));

    let tmp = TempDir::new().unwrap();
    let cg_root = tmp.path().join("cgroup");
    let leaf = cg_root.join("user.slice/argus");
    fs::create_dir_all(&leaf).unwrap();
    // Parent caps at 8 GiB, leaf is unlimited ("max") -> ancestor cap must win!
    fs::write(cg_root.join("user.slice/memory.max"), "8589934592\n").unwrap();
    fs::write(cg_root.join("user.slice/memory.current"), "6442450944\n").unwrap();
    fs::write(
        cg_root.join("user.slice/memory.stat"),
        "anon 5368709120\ninactive_file 1073741824\n",
    )
    .unwrap();
    fs::write(leaf.join("memory.max"), "max\n").unwrap();
    let proc_cg = tmp.path().join("proc_cgroup");
    fs::write(&proc_cg, "0::/user.slice/argus\n").unwrap();

    let (lim, avail) = read_cgroup_v2_memory_from(&proc_cg, &cg_root);
    assert_eq!(lim, Some(8192.0));
    // 8192 - 6144 + 1024 inactive_file = 3072 MiB
    assert_eq!(avail, Some(3072.0));
}

#[test]
fn cgroup_v2_distinguishes_saturated_zero_from_unknown() {
    let tmp = TempDir::new().unwrap();
    let cg_root = tmp.path().join("cgroup");
    let leaf = cg_root.join("capped");
    fs::create_dir_all(&leaf).unwrap();
    fs::write(leaf.join("memory.max"), "4294967296\n").unwrap();
    // current >= limit with zero reclaimable inactive_file -> known Some(0.0), not None.
    fs::write(leaf.join("memory.current"), "4500000000\n").unwrap();
    let proc_cg = tmp.path().join("proc_cgroup");
    fs::write(&proc_cg, "0::/capped\n").unwrap();

    let (lim, avail) = read_cgroup_v2_memory_from(&proc_cg, &cg_root);
    assert_eq!(lim, Some(4096.0));
    assert_eq!(avail, Some(0.0));

    let saturated = RamMetrics {
        total_mib: 32_768.0,
        available_mib: 16_384.0,
        cgroup_limit_mib: lim,
        cgroup_available_mib: avail,
        ..Default::default()
    };
    assert_eq!(saturated.effective_available_mib(), 0.0);

    // Missing proc_cgroup or unlimited "max" yields (None, None) and preserves host available_mib.
    let (lim_missing, avail_missing) =
        read_cgroup_v2_memory_from(&tmp.path().join("missing"), &cg_root);
    assert_eq!((lim_missing, avail_missing), (None, None));
    fs::write(leaf.join("memory.max"), "max\n").unwrap();
    assert_eq!(read_cgroup_v2_memory_from(&proc_cg, &cg_root), (None, None));

    let unknown = RamMetrics {
        total_mib: 32_768.0,
        available_mib: 16_384.0,
        cgroup_limit_mib: None,
        cgroup_available_mib: None,
        ..Default::default()
    };
    assert_eq!(unknown.effective_available_mib(), 16_384.0);
}

#[test]
fn deduplicates_multi_backend_views_of_same_physical_gpu_and_selects_by_identity() {
    let cuda_view = GpuDeviceMetrics {
        index: 0,
        bus_id: "00000000:01:00.0".into(),
        uuid: Some("GPU-1111-2222".into()),
        name: "Discrete GPU".into(),
        backend: GpuBackendKind::Cuda,
        supported_backends: vec![GpuBackendKind::Cuda],
        is_unified_memory: false,
        runtime_status: "active".into(),
        used_mib: 200.0,
        free_mib: 3896.0,
        total_mib: 4096.0,
        utilization_pct: 5.0,
        temperature_c: Some(45),
        pcie_max_bw_gbs: 3.2,
    };
    let vulkan_dup = GpuDeviceMetrics {
        index: 1,
        bus_id: "0000:01:00.0".into(),
        uuid: None,
        name: "Discrete GPU (Vulkan)".into(),
        backend: GpuBackendKind::Vulkan,
        supported_backends: vec![GpuBackendKind::Vulkan],
        is_unified_memory: false,
        runtime_status: "active".into(),
        used_mib: 200.0,
        free_mib: 3896.0,
        total_mib: 4096.0,
        utilization_pct: 5.0,
        temperature_c: None,
        pcie_max_bw_gbs: 0.0,
    };
    let igpu = GpuDeviceMetrics {
        index: 2,
        bus_id: "0000:00:02.0".into(),
        uuid: None,
        name: "Integrated GPU".into(),
        backend: GpuBackendKind::Vulkan,
        supported_backends: vec![GpuBackendKind::Vulkan],
        is_unified_memory: true,
        runtime_status: "active".into(),
        used_mib: 0.0,
        free_mib: 8192.0,
        total_mib: 16384.0,
        utilization_pct: 0.0,
        temperature_c: None,
        pcie_max_bw_gbs: 0.0,
    };
    // Put iGPU first to prove selection never depends on enumeration order index 0.
    let dedup = deduplicate_gpu_devices(vec![igpu, vulkan_dup, cuda_view]);
    assert_eq!(
        dedup.len(),
        2,
        "CUDA+Vulkan views of 0000:01:00.0 must merge into 1 physical GPU"
    );
    let dgpu = dedup.iter().find(|g| g.bus_id == "0000:01:00.0").unwrap();
    assert_eq!(dgpu.backend, GpuBackendKind::Cuda);
    assert!(dgpu.supported_backends.contains(&GpuBackendKind::Cuda));
    assert!(dgpu.supported_backends.contains(&GpuBackendKind::Vulkan));
    assert_eq!(dgpu.uuid.as_deref(), Some("GPU-1111-2222"));
    assert!(
        (dgpu.total_mib - 4096.0).abs() < 0.1,
        "VRAM must never be double-counted"
    );

    let tel = GpuTelemetry {
        available: true,
        all_suspended: false,
        source: "nvml".into(),
        gpus: dedup,
        used_mib: 200.0,
        free_mib: 3896.0,
        total_mib: 4096.0,
        utilization_pct: 5.0,
        gpu_name: "Discrete GPU".into(),
    };
    assert_eq!(tel.select_gpu(None, None).unwrap().bus_id, "0000:01:00.0");
    assert_eq!(
        tel.select_gpu(Some("GPU-1111-2222"), None).unwrap().bus_id,
        "0000:01:00.0"
    );
    assert_eq!(
        tel.select_gpu(Some("0000:00:02.0"), None).unwrap().bus_id,
        "0000:00:02.0"
    );
}
