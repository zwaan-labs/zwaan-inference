//! Canonical Rust environment configuration parser, validator, and thread-local policy stack (R2b).
//!
//! Sole owner of `ZWAAN_*` engine policy parsing and scoped per-thread overrides.
//! Eliminates all C++ `std::getenv` calls and transitional fallbacks.

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, OsStr};
use std::sync::atomic::{AtomicU64, Ordering};

use super::internal_abi::{
    write_c_buf, ZwaanInternalPolicyV1, ZWAAN_INTERNAL_POLICY_ABI_VERSION,
    ZWAAN_POLICY_SOURCE_RUST_CANONICAL, ZWAAN_POLICY_TRISTATE_OFF, ZWAAN_POLICY_TRISTATE_ON,
    ZWAAN_POLICY_TRISTATE_UNSET,
};

pub const POLICY_STACK_CAP: usize = 16;

static GLOBAL_POLICY_EPOCH: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static POLICY_STACK: RefCell<Vec<ZwaanInternalPolicyV1>> = const { RefCell::new(Vec::new()) };
    static TLS_POLICY_REV: Cell<u64> = const { Cell::new(0) };
}

fn bump_tls_rev() {
    TLS_POLICY_REV.with(|r| r.set(r.get().wrapping_add(1)));
}

/// Monotonic revision combining process-wide invalidation epoch (high 32 bits)
/// and calling-thread policy stack revision (low 32 bits).
pub fn policy_revision() -> u64 {
    let g = GLOBAL_POLICY_EPOCH.load(Ordering::Acquire);
    let t = TLS_POLICY_REV.with(Cell::get);
    (g << 32) | (t & 0xFFFF_FFFF)
}

/// Number of scoped policy frames currently pushed on the calling thread.
pub fn thread_policy_depth() -> u32 {
    POLICY_STACK.with(|cell| cell.borrow().len() as u32)
}

/// Bump the global policy invalidation epoch so cached context snapshots refresh on next access.
pub fn invalidate_policy_cache() -> u64 {
    GLOBAL_POLICY_EPOCH.fetch_add(1, Ordering::AcqRel);
    policy_revision()
}

fn parse_tristate(v: Option<&str>) -> u8 {
    match v {
        Some("0") => ZWAAN_POLICY_TRISTATE_OFF,
        Some("1") => ZWAAN_POLICY_TRISTATE_ON,
        _ => ZWAAN_POLICY_TRISTATE_UNSET,
    }
}

fn parse_u32_glm(v: Option<&str>) -> u32 {
    let Some(s) = v.filter(|s| !s.is_empty()) else {
        return 0;
    };
    let trimmed = s.trim_start();
    if trimmed.starts_with('-') {
        return 0;
    }
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return 0;
    }
    match trimmed[..digits_len].parse::<u64>() {
        Ok(n) if n <= 0x7FFF_FFFF => n as u32,
        _ => 0,
    }
}

fn parse_tp_poll(v: Option<&str>) -> i32 {
    let Some(s) = v.filter(|s| !s.is_empty()) else {
        return -1;
    };
    match s.parse::<i32>() {
        Ok(n) if (0..=100).contains(&n) => n,
        _ => -1,
    }
}

fn parse_ple_cache_bytes(v: Option<&str>) -> u64 {
    let Some(s) = v.filter(|s| !s.is_empty()) else {
        return 0;
    };
    let trimmed = s.trim_start();
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return 0;
    }
    let Ok(mib) = trimmed[..digits_len].parse::<u64>() else {
        return 0;
    };
    if mib == 0 {
        return 0;
    }
    let max_mib = u64::MAX >> 20;
    if mib > max_mib {
        max_mib << 20
    } else {
        mib << 20
    }
}

fn parse_routing_ring_cap(v: Option<&str>) -> u32 {
    let Some(s) = v.filter(|s| !s.is_empty()) else {
        return 0;
    };
    let trimmed = s.trim_start();
    let sign_len = usize::from(trimmed.starts_with(['+', '-']));
    let digits_len = trimmed[sign_len..]
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return 0;
    }
    match trimmed[..sign_len + digits_len].parse::<i64>() {
        Ok(n) if n > 0 => n as u32,
        _ => 0,
    }
}

fn has_nul<const N: usize>(buf: &[c_char; N]) -> bool {
    buf.contains(&0)
}

pub fn resolve_internal_policy_from_lookup<F>(get: F) -> ZwaanInternalPolicyV1
where
    F: Fn(&str) -> Option<String>,
{
    let mut p = ZwaanInternalPolicyV1 {
        policy_source: ZWAAN_POLICY_SOURCE_RUST_CANONICAL,
        ..ZwaanInternalPolicyV1::default()
    };

    let g = |k: &str| get(k);
    p.ple_cache_bytes = parse_ple_cache_bytes(g("ZWAAN_PLE_CACHE_MIB").as_deref());
    p.cpu_tp_poll = parse_tp_poll(g("ZWAAN_CPU_TP_POLL").as_deref());
    p.routing_ring_cap = parse_routing_ring_cap(g("ZWAAN_ROUTING_RING_CAP").as_deref());
    p.glm_kv_reserve_min_chunks = parse_u32_glm(g("ZWAAN_GLM_KV_RESERVE_MIN_CHUNKS").as_deref());
    p.glm_borrow_quantum = parse_u32_glm(g("ZWAAN_GLM_BORROW_QUANTUM").as_deref());

    p.disable_metal = u8::from(g("ZWAAN_DISABLE_METAL").as_deref() == Some("1"));
    p.draft_ngl_zero = u8::from(g("ZWAAN_DRAFT_NGL").as_deref() == Some("0"));
    p.glm_elastic = u8::from(g("ZWAAN_GLM_ELASTIC").as_deref() == Some("1"));
    p.hybrid_split_disable = u8::from(g("ZWAAN_HYBRID_SPLIT").as_deref() == Some("0"));
    p.kv_rot_disable = u8::from(g("ZWAAN_KV_ROT_DISABLE").as_deref() == Some("1"));
    p.mixed_kv_dtype_mode = parse_tristate(g("ZWAAN_MIXED_KV_DTYPE").as_deref());
    p.native_gpu_argmax_disable = u8::from(g("ZWAAN_NATIVE_GPU_ARGMAX").as_deref() == Some("0"));
    p.parity_trace_layers = u8::from(g("ZWAAN_PARITY_TRACE_LAYERS").as_deref() == Some("1"));
    p.phase_timers = u8::from(g("ZWAAN_PHASE_TIMERS").as_deref() == Some("1"));
    p.pin_p_cores_mode = parse_tristate(g("ZWAAN_PIN_P_CORES").as_deref());
    p.ple_o_direct = u8::from(g("ZWAAN_PLE_O_DIRECT").as_deref() == Some("1"));
    p.quiet_logs = u8::from(g("ZWAAN_QUIET_LOGS").as_deref() == Some("1"));
    p.recr_d2d_backup_disable = u8::from(g("ZWAAN_RECR_D2D_BACKUP").as_deref() == Some("0"));
    p.repack_trace = u8::from(g("ZWAAN_REPACK_TRACE").as_deref() == Some("1"));
    p.routing_trace = u8::from(g("ZWAAN_ROUTING_TRACE").as_deref() == Some("1"));
    p.split_timers = u8::from(g("ZWAAN_SPLIT_TIMERS").as_deref() == Some("1"));

    if let Some(v) = g("ZWAAN_BACKEND_DIR") {
        write_c_buf(&mut p.backend_dir, &v);
    }
    if let Some(v) = g("ZWAAN_DEVICE_BACKEND") {
        write_c_buf(&mut p.device_backend, &v);
    }
    if let Some(v) = g("ZWAAN_DEVICE_PCI_BUS_ID") {
        write_c_buf(&mut p.device_pci_bus_id, &v);
    }
    if let Some(v) = g("ZWAAN_EXPERT_CACHE_MODE") {
        write_c_buf(&mut p.expert_cache_mode, &v);
    }
    if let Some(v) = g("ZWAAN_EXPERT_CACHE_SLOTS") {
        write_c_buf(&mut p.expert_cache_slots_raw, &v);
    }
    if let Some(v) = g("ZWAAN_CPU_REPACK") {
        write_c_buf(&mut p.cpu_repack_raw, &v);
    }
    if let Some(v) = g("ZWAAN_PLE_CONT") {
        write_c_buf(&mut p.ple_cont, &v);
    }
    if let Some(v) = g("ZWAAN_PLE_STORAGE") {
        write_c_buf(&mut p.ple_storage, &v);
    }
    if let Some(v) = g("ZWAAN_SCHED_OP_OFFLOAD") {
        write_c_buf(&mut p.sched_op_offload, &v);
    }
    p
}

pub fn resolve_internal_policy_from_process_env() -> ZwaanInternalPolicyV1 {
    // Borrow via OsStr without allocating a fresh String when an env var is unset or non-UTF8.
    let mut p = ZwaanInternalPolicyV1 {
        policy_source: ZWAAN_POLICY_SOURCE_RUST_CANONICAL,
        ..ZwaanInternalPolicyV1::default()
    };
    let with_env = |k: &str, f: &mut dyn FnMut(&str)| {
        if let Some(val) = std::env::var_os(k) {
            if let Some(s) = OsStr::to_str(&val) {
                f(s);
            }
        }
    };
    macro_rules! read_env {
        ($k:expr, $e:expr) => {
            with_env($k, &mut |s| {
                $e(s);
            })
        };
    }
    read_env!("ZWAAN_PLE_CACHE_MIB", |s| p.ple_cache_bytes =
        parse_ple_cache_bytes(Some(s)));
    read_env!("ZWAAN_CPU_TP_POLL", |s| p.cpu_tp_poll =
        parse_tp_poll(Some(s)));
    read_env!("ZWAAN_ROUTING_RING_CAP", |s| p.routing_ring_cap =
        parse_routing_ring_cap(Some(s)));
    read_env!("ZWAAN_GLM_KV_RESERVE_MIN_CHUNKS", |s| p
        .glm_kv_reserve_min_chunks =
        parse_u32_glm(Some(s)));
    read_env!("ZWAAN_GLM_BORROW_QUANTUM", |s| p.glm_borrow_quantum =
        parse_u32_glm(Some(s)));

    read_env!("ZWAAN_DISABLE_METAL", |s| p.disable_metal =
        u8::from(s == "1"));
    read_env!("ZWAAN_DRAFT_NGL", |s| p.draft_ngl_zero = u8::from(s == "0"));
    read_env!("ZWAAN_GLM_ELASTIC", |s| p.glm_elastic = u8::from(s == "1"));
    read_env!("ZWAAN_HYBRID_SPLIT", |s| p.hybrid_split_disable =
        u8::from(s == "0"));
    read_env!("ZWAAN_KV_ROT_DISABLE", |s| p.kv_rot_disable =
        u8::from(s == "1"));
    read_env!("ZWAAN_MIXED_KV_DTYPE", |s| p.mixed_kv_dtype_mode =
        parse_tristate(Some(s)));
    read_env!("ZWAAN_NATIVE_GPU_ARGMAX", |s| p.native_gpu_argmax_disable =
        u8::from(s == "0"));
    read_env!("ZWAAN_PARITY_TRACE_LAYERS", |s| p.parity_trace_layers =
        u8::from(s == "1"));
    read_env!("ZWAAN_PHASE_TIMERS", |s| p.phase_timers =
        u8::from(s == "1"));
    read_env!("ZWAAN_PIN_P_CORES", |s| p.pin_p_cores_mode =
        parse_tristate(Some(s)));
    read_env!("ZWAAN_PLE_O_DIRECT", |s| p.ple_o_direct =
        u8::from(s == "1"));
    read_env!("ZWAAN_QUIET_LOGS", |s| p.quiet_logs = u8::from(s == "1"));
    read_env!("ZWAAN_RECR_D2D_BACKUP", |s| p.recr_d2d_backup_disable =
        u8::from(s == "0"));
    read_env!("ZWAAN_REPACK_TRACE", |s| p.repack_trace =
        u8::from(s == "1"));
    read_env!("ZWAAN_ROUTING_TRACE", |s| p.routing_trace =
        u8::from(s == "1"));
    read_env!("ZWAAN_SPLIT_TIMERS", |s| p.split_timers =
        u8::from(s == "1"));

    read_env!("ZWAAN_BACKEND_DIR", |s| write_c_buf(&mut p.backend_dir, s));
    read_env!("ZWAAN_DEVICE_BACKEND", |s| write_c_buf(
        &mut p.device_backend,
        s
    ));
    read_env!("ZWAAN_DEVICE_PCI_BUS_ID", |s| write_c_buf(
        &mut p.device_pci_bus_id,
        s
    ));
    read_env!("ZWAAN_EXPERT_CACHE_MODE", |s| write_c_buf(
        &mut p.expert_cache_mode,
        s
    ));
    read_env!("ZWAAN_EXPERT_CACHE_SLOTS", |s| write_c_buf(
        &mut p.expert_cache_slots_raw,
        s
    ));
    read_env!("ZWAAN_CPU_REPACK", |s| write_c_buf(
        &mut p.cpu_repack_raw,
        s
    ));
    read_env!("ZWAAN_PLE_CONT", |s| write_c_buf(&mut p.ple_cont, s));
    read_env!("ZWAAN_PLE_STORAGE", |s| write_c_buf(&mut p.ple_storage, s));
    read_env!("ZWAAN_SCHED_OP_OFFLOAD", |s| write_c_buf(
        &mut p.sched_op_offload,
        s
    ));
    p
}

pub fn validate_internal_policy(p: &ZwaanInternalPolicyV1) -> Result<(), String> {
    if p.struct_size as usize != std::mem::size_of::<ZwaanInternalPolicyV1>() {
        return Err(format!("struct_size mismatch: {}", p.struct_size));
    }
    if p.abi_version != ZWAAN_INTERNAL_POLICY_ABI_VERSION {
        return Err(format!("abi_version mismatch: {}", p.abi_version));
    }
    if p.policy_source != ZWAAN_POLICY_SOURCE_RUST_CANONICAL {
        return Err(format!("invalid policy_source: {}", p.policy_source));
    }
    if !(-1..=100).contains(&p.cpu_tp_poll) {
        return Err(format!("invalid cpu_tp_poll: {}", p.cpu_tp_poll));
    }
    if p.mixed_kv_dtype_mode > ZWAAN_POLICY_TRISTATE_ON
        || p.pin_p_cores_mode > ZWAAN_POLICY_TRISTATE_ON
        || p.rust_op_offload_decided > ZWAAN_POLICY_TRISTATE_ON
    {
        return Err("invalid tristate field".to_string());
    }
    if !(-1..=2).contains(&p.rust_p3_plan_kind) {
        return Err(format!(
            "invalid rust_p3_plan_kind: {}",
            p.rust_p3_plan_kind
        ));
    }
    let nul_ok = has_nul(&p.backend_dir)
        && has_nul(&p.device_backend)
        && has_nul(&p.device_pci_bus_id)
        && has_nul(&p.expert_cache_mode)
        && has_nul(&p.expert_cache_slots_raw)
        && has_nul(&p.cpu_repack_raw)
        && has_nul(&p.ple_cont)
        && has_nul(&p.ple_storage)
        && has_nul(&p.sched_op_offload);
    if !nul_ok {
        return Err("policy string buffer missing NUL terminator".to_string());
    }
    Ok(())
}

/// Push a validated policy frame onto the calling thread's stack (cap `POLICY_STACK_CAP`).
/// Returns `0` on success, `-1` on validation error, `-2` on stack overflow.
pub fn push_thread_policy(policy: &ZwaanInternalPolicyV1) -> i32 {
    if validate_internal_policy(policy).is_err() {
        return -1;
    }
    POLICY_STACK.with(|cell| {
        let mut stack = cell.borrow_mut();
        if stack.len() >= POLICY_STACK_CAP {
            return -2;
        }
        stack.push(*policy);
        bump_tls_rev();
        0
    })
}

/// Pop the top policy frame from the calling thread's stack. Returns `0` on success, `-1` on underflow.
pub fn pop_thread_policy() -> i32 {
    POLICY_STACK.with(|cell| {
        let mut stack = cell.borrow_mut();
        if stack.pop().is_some() {
            bump_tls_rev();
            0
        } else {
            -1
        }
    })
}

/// Return the calling thread's top policy frame if present, else parse process env canonically.
pub fn resolve_effective_policy() -> ZwaanInternalPolicyV1 {
    POLICY_STACK.with(|cell| {
        let stack = cell.borrow();
        if let Some(top) = stack.last() {
            *top
        } else {
            resolve_internal_policy_from_process_env()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::internal_abi::read_c_buf;
    use std::collections::HashMap;

    #[test]
    fn parses_all_env_semantics_and_validates() {
        let mut map = HashMap::new();
        map.insert("ZWAAN_CPU_TP_POLL", "12");
        map.insert("ZWAAN_PLE_CACHE_MIB", "256");
        map.insert("ZWAAN_ROUTING_RING_CAP", "1024");
        map.insert("ZWAAN_GLM_KV_RESERVE_MIN_CHUNKS", "8");
        map.insert("ZWAAN_GLM_BORROW_QUANTUM", "6");
        map.insert("ZWAAN_GLM_ELASTIC", "1");
        map.insert("ZWAAN_HYBRID_SPLIT", "0");
        map.insert("ZWAAN_MIXED_KV_DTYPE", "1");
        map.insert("ZWAAN_PIN_P_CORES", "0");
        map.insert("ZWAAN_DEVICE_BACKEND", "vulkan");
        map.insert("ZWAAN_EXPERT_CACHE_MODE", "lfu");
        let p = resolve_internal_policy_from_lookup(|k| map.get(k).map(|s| (*s).to_string()));
        assert!(validate_internal_policy(&p).is_ok());
        assert_eq!(p.policy_source, ZWAAN_POLICY_SOURCE_RUST_CANONICAL);
        assert_eq!(p.cpu_tp_poll, 12);
        assert_eq!(p.ple_cache_bytes, 256u64 << 20);
        assert_eq!(p.routing_ring_cap, 1024);
        assert_eq!(p.glm_kv_reserve_min_chunks, 8);
        assert_eq!(p.glm_borrow_quantum, 6);
        assert_eq!(p.glm_elastic, 1);
        assert_eq!(p.hybrid_split_disable, 1);
        assert_eq!(p.mixed_kv_dtype_mode, ZWAAN_POLICY_TRISTATE_ON);
        assert_eq!(p.pin_p_cores_mode, ZWAAN_POLICY_TRISTATE_OFF);
        assert_eq!(read_c_buf(&p.device_backend), "vulkan");
        assert_eq!(read_c_buf(&p.expert_cache_mode), "lfu");
    }

    #[test]
    fn rejects_invalid_source_poll_and_missing_nul() {
        let mut bad = ZwaanInternalPolicyV1 {
            policy_source: 0,
            ..ZwaanInternalPolicyV1::default()
        };
        assert!(validate_internal_policy(&bad).is_err());
        bad.policy_source = ZWAAN_POLICY_SOURCE_RUST_CANONICAL;
        bad.cpu_tp_poll = 101;
        assert!(validate_internal_policy(&bad).is_err());
        bad.cpu_tp_poll = 5;
        bad.ple_cont = [b'x' as c_char; 16];
        assert!(validate_internal_policy(&bad).is_err());
    }

    #[test]
    fn thread_local_stack_nested_cap_and_isolation() {
        assert_eq!(pop_thread_policy(), -1);
        for i in 0..POLICY_STACK_CAP as i32 {
            let f = ZwaanInternalPolicyV1 {
                cpu_tp_poll: i,
                ..ZwaanInternalPolicyV1::default()
            };
            assert_eq!(push_thread_policy(&f), 0);
            assert_eq!(resolve_effective_policy().cpu_tp_poll, i);
        }
        let overflow = ZwaanInternalPolicyV1::default();
        assert_eq!(push_thread_policy(&overflow), -2);
        let worker_ok = std::thread::spawn(|| {
            let eff = resolve_effective_policy();
            assert_eq!(eff.policy_source, ZWAAN_POLICY_SOURCE_RUST_CANONICAL);
            assert_ne!(eff.cpu_tp_poll, (POLICY_STACK_CAP - 1) as i32);
            let child = ZwaanInternalPolicyV1 {
                cpu_tp_poll: 77,
                ..ZwaanInternalPolicyV1::default()
            };
            assert_eq!(push_thread_policy(&child), 0);
            assert_eq!(resolve_effective_policy().cpu_tp_poll, 77);
            assert_eq!(pop_thread_policy(), 0);
            true
        })
        .join()
        .unwrap();
        assert!(worker_ok);
        for i in (0..POLICY_STACK_CAP as i32).rev() {
            assert_eq!(resolve_effective_policy().cpu_tp_poll, i);
            assert_eq!(pop_thread_policy(), 0);
        }
        assert_eq!(pop_thread_policy(), -1);
    }

    #[test]
    fn policy_revision_tracks_push_pop_invalidate_and_thread_isolation() {
        let r0 = policy_revision();
        assert_eq!(thread_policy_depth(), 0);
        let f = ZwaanInternalPolicyV1 {
            cpu_tp_poll: 33,
            ..ZwaanInternalPolicyV1::default()
        };
        assert_eq!(push_thread_policy(&f), 0);
        let r1 = policy_revision();
        assert_ne!(r1, r0);
        assert_eq!(thread_policy_depth(), 1);
        let worker_depth = std::thread::spawn(thread_policy_depth).join().unwrap();
        assert_eq!(worker_depth, 0);
        let r2 = invalidate_policy_cache();
        assert!(r2 > r1);
        assert_eq!(pop_thread_policy(), 0);
        assert_ne!(policy_revision(), r2);
        assert_eq!(thread_policy_depth(), 0);
    }
}
