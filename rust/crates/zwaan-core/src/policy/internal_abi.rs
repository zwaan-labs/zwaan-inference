//! Internal versioned policy struct matching `engine/include_internal/zwaan_internal_policy_abi.h`.
//!
//! Symbols live strictly in `libzwaan_native_core`, never in the public C99 ABI v1.

use std::ffi::c_char;

pub const ZWAAN_INTERNAL_POLICY_ABI_VERSION: u32 = 1;
pub const ZWAAN_POLICY_SOURCE_ENV_TRANSITIONAL: u32 = 0;
pub const ZWAAN_POLICY_SOURCE_RUST_CANONICAL: u32 = 1;

pub const ZWAAN_POLICY_TRISTATE_UNSET: u8 = 0;
pub const ZWAAN_POLICY_TRISTATE_OFF: u8 = 1;
pub const ZWAAN_POLICY_TRISTATE_ON: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanInternalPolicyV1 {
    pub struct_size: u32,
    pub abi_version: u32,
    pub policy_source: u32,
    pub _pad0: u32,

    pub ple_cache_bytes: u64,
    pub glm_rust_max_slab_bytes: u64,
    pub glm_rust_init_ec_slots: u32,
    pub glm_rust_max_kv_blocks: u32,
    pub cpu_tp_poll: i32,
    pub routing_ring_cap: u32,
    pub glm_kv_reserve_min_chunks: u32,
    pub glm_borrow_quantum: u32,

    pub glm_has_rust_budget_plan: u8,
    pub rust_admission_evaluated: u8,
    pub rust_p3_plan_kind: i8,
    pub rust_op_offload_decided: u8,
    pub rust_d11_action: u8,
    pub disable_metal: u8,
    pub draft_ngl_zero: u8,
    pub glm_elastic: u8,
    pub hybrid_split_disable: u8,
    pub kv_rot_disable: u8,
    pub mixed_kv_dtype_mode: u8,
    pub native_gpu_argmax_disable: u8,
    pub parity_trace_layers: u8,
    pub phase_timers: u8,
    pub pin_p_cores_mode: u8,
    pub ple_o_direct: u8,
    pub quiet_logs: u8,
    pub recr_d2d_backup_disable: u8,
    pub repack_trace: u8,
    pub routing_trace: u8,
    pub split_timers: u8,
    pub _pad1: [u8; 3],

    pub backend_dir: [c_char; 512],
    pub device_backend: [c_char; 64],
    pub device_pci_bus_id: [c_char; 64],
    pub expert_cache_mode: [c_char; 32],
    pub expert_cache_slots_raw: [c_char; 32],
    pub cpu_repack_raw: [c_char; 32],
    pub ple_cont: [c_char; 16],
    pub ple_storage: [c_char; 16],
    pub sched_op_offload: [c_char; 16],
}

impl Default for ZwaanInternalPolicyV1 {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            abi_version: ZWAAN_INTERNAL_POLICY_ABI_VERSION,
            policy_source: ZWAAN_POLICY_SOURCE_ENV_TRANSITIONAL,
            _pad0: 0,
            ple_cache_bytes: 0,
            glm_rust_max_slab_bytes: 0,
            glm_rust_init_ec_slots: 0,
            glm_rust_max_kv_blocks: 0,
            cpu_tp_poll: -1,
            routing_ring_cap: 0,
            glm_kv_reserve_min_chunks: 0,
            glm_borrow_quantum: 0,
            glm_has_rust_budget_plan: 0,
            rust_admission_evaluated: 0,
            rust_p3_plan_kind: 0,
            rust_op_offload_decided: 0,
            rust_d11_action: 0,
            disable_metal: 0,
            draft_ngl_zero: 0,
            glm_elastic: 0,
            hybrid_split_disable: 0,
            kv_rot_disable: 0,
            mixed_kv_dtype_mode: 0,
            native_gpu_argmax_disable: 0,
            parity_trace_layers: 0,
            phase_timers: 0,
            pin_p_cores_mode: 0,
            ple_o_direct: 0,
            quiet_logs: 0,
            recr_d2d_backup_disable: 0,
            repack_trace: 0,
            routing_trace: 0,
            split_timers: 0,
            _pad1: [0; 3],
            backend_dir: [0; 512],
            device_backend: [0; 64],
            device_pci_bus_id: [0; 64],
            expert_cache_mode: [0; 32],
            expert_cache_slots_raw: [0; 32],
            cpu_repack_raw: [0; 32],
            ple_cont: [0; 16],
            ple_storage: [0; 16],
            sched_op_offload: [0; 16],
        }
    }
}

pub fn write_c_buf<const N: usize>(dst: &mut [c_char; N], value: &str) {
    dst.fill(0);
    if value.is_empty() || N == 0 {
        return;
    }
    let bytes = value.as_bytes();
    let n = bytes.len().min(N - 1);
    for (slot, &b) in dst[..n].iter_mut().zip(&bytes[..n]) {
        *slot = b as c_char;
    }
    dst[n] = 0;
}

pub fn read_c_buf<const N: usize>(src: &[c_char; N]) -> String {
    let bytes: Vec<u8> = src
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

// Compile-time ABI layout verification matching C++ static_asserts.
const _: () = assert!(std::mem::size_of::<ZwaanInternalPolicyV1>() == 864);
const _: () = assert!(std::mem::offset_of!(ZwaanInternalPolicyV1, ple_cache_bytes) == 16);
const _: () = assert!(std::mem::offset_of!(ZwaanInternalPolicyV1, cpu_tp_poll) == 40);
const _: () = assert!(std::mem::offset_of!(ZwaanInternalPolicyV1, glm_has_rust_budget_plan) == 56);
const _: () = assert!(std::mem::offset_of!(ZwaanInternalPolicyV1, backend_dir) == 80);
const _: () = assert!(std::mem::offset_of!(ZwaanInternalPolicyV1, device_backend) == 592);
const _: () = assert!(std::mem::offset_of!(ZwaanInternalPolicyV1, sched_op_offload) == 848);
