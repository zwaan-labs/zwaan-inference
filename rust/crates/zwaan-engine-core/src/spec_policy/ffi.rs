//! Panic-guarded `extern "C"` entrypoints for `zwaan-engine-core::spec_policy`.
//! Strictly internal to `libzwaan_native_core` (`zwaan_ec_spec_*`).

use std::ffi::c_char;
use std::ptr;
use std::slice;

use crate::ffi_guard;
use crate::gguf::GgufKvStore;
use crate::policy::ffi::ZwaanHostMemC;
use crate::policy::host_mem::HostMemorySnapshot;

use super::controller::{
    check_draft_budget_admission, AdaptiveSpecConfig, AdaptiveSpecController, StepCostTelemetry,
};
use super::dflash2::{dflash2_dp_path_walk, inspect_dflash2_header, DFlash2Info, DFlash2TensorRef};
use super::ngram::{ngram_draft_tokens, validate_ngram_params};
use super::SpecStatus;

fn write_err(buf: *mut c_char, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    // SAFETY: Caller supplies writable buffer of length `cap > 0`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n) = 0;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AdaptiveSpecConfigC {
    pub mode: u32,
    pub forced_method: u32,
    pub disabled_mask: u32,
    pub max_draft_tokens: i32,
    pub hysteresis_pct: i32,
    pub regression_pct: i32,
    pub compose_gain_pct: i32,
    pub window_tokens: u32,
    pub window_confirm: u32,
    pub explore_interval: u32,
    pub fallback_cooldown: u32,
    pub warmup_steps: u32,
    pub ema_alpha: f64,
    pub allow_composition: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AdaptiveDecisionC {
    pub method: u8,
    pub compose_ngram_first: u8,
    pub k: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StepCostTelemetryC {
    pub draft_us: u64,
    pub verify_us: u64,
    pub rollback_us: u64,
    pub xfer_us: u64,
    pub sched_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DFlash2TensorRefC {
    pub name: *const u8,
    pub name_len: usize,
    pub ne: [i64; 4],
    pub nbytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DFlash2InfoC {
    pub n_embd: i32,
    pub n_vocab: i32,
    pub n_draft_vocab: i32,
    pub n_layers: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub n_ff: i32,
    pub block_size: i32,
    pub conv_kernel_size: i32,
    pub conv_group_size: i32,
    pub selector_rank: i32,
    pub selector_top_k: i32,
    pub mask_token_id: i32,
    pub causal: u8,
    pub softcap_post: u8,
    pub has_own_tok_embd: u8,
    pub has_own_output: u8,
    pub has_d2t: u8,
    pub sliding_window: i32,
    pub rope_sections: [i32; 4],
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub embd_scale: f32,
    pub attn_scale: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub hidden_act: i32,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
}

pub struct DFlash2InspectHandle {
    info: DFlash2Info,
}

/// # Safety
/// `host` must be valid; `err_buf` may be null or writable up to `err_cap`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_check_draft_budget_admission(
    device_affinity: u8,
    estimated_weight_bytes: u64,
    estimated_kv_bytes: u64,
    estimated_scratch_bytes: u64,
    max_extra_vram_bytes: u64,
    max_extra_ram_bytes: u64,
    host: *const ZwaanHostMemC,
    free_vram_bytes: u64,
    total_vram_bytes: u64,
    err_buf: *mut c_char,
    err_cap: usize,
) -> u8 {
    ffi_guard(0, || {
        let snap = host
            .as_ref()
            .map(HostMemorySnapshot::from)
            .unwrap_or_default();
        let (ok, reason) = check_draft_budget_admission(
            device_affinity,
            estimated_weight_bytes,
            estimated_kv_bytes,
            estimated_scratch_bytes,
            max_extra_vram_bytes,
            max_extra_ram_bytes,
            &snap,
            free_vram_bytes,
            total_vram_bytes,
        );
        if !ok {
            write_err(err_buf, err_cap, reason);
        }
        u8::from(ok)
    })
}

/// # Safety
/// `cfg` must be null or a valid pointer to `AdaptiveSpecConfigC`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_new(
    cfg: *const AdaptiveSpecConfigC,
) -> *mut AdaptiveSpecController {
    ffi_guard(ptr::null_mut(), || {
        let rust_cfg = match cfg.as_ref() {
            Some(c) => AdaptiveSpecConfig {
                mode: c.mode,
                forced_method: c.forced_method,
                disabled_mask: c.disabled_mask,
                max_draft_tokens: c.max_draft_tokens,
                hysteresis_pct: c.hysteresis_pct,
                regression_pct: c.regression_pct,
                compose_gain_pct: c.compose_gain_pct,
                window_tokens: c.window_tokens,
                window_confirm: c.window_confirm,
                explore_interval: c.explore_interval,
                fallback_cooldown: c.fallback_cooldown,
                warmup_steps: c.warmup_steps,
                ema_alpha: c.ema_alpha,
                allow_composition: c.allow_composition != 0,
            },
            None => AdaptiveSpecConfig::default(),
        };
        Box::into_raw(Box::new(AdaptiveSpecController::new(rust_cfg)))
    })
}

/// # Safety
/// `c` must be null or returned once by `zwaan_ec_spec_ctrl_new`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_free(c: *mut AdaptiveSpecController) {
    ffi_guard((), || {
        if !c.is_null() {
            drop(Box::from_raw(c));
        }
    });
}

/// # Safety
/// `c` must be live; `methods` must be valid for `len` bytes if `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_set_admitted(
    c: *mut AdaptiveSpecController,
    methods: *const u8,
    len: usize,
) {
    ffi_guard((), || {
        let Some(ctrl) = c.as_mut() else { return };
        let s = if methods.is_null() || len == 0 {
            &[]
        } else {
            slice::from_raw_parts(methods, len)
        };
        ctrl.set_admitted_methods(s);
    });
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_set_enabled(
    c: *mut AdaptiveSpecController,
    id: u8,
    enabled: u8,
) {
    ffi_guard((), || {
        if let Some(ctrl) = c.as_mut() {
            ctrl.set_method_enabled(id, enabled != 0);
        }
    });
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_disable_on_error(
    c: *mut AdaptiveSpecController,
    id: u8,
) {
    ffi_guard((), || {
        if let Some(ctrl) = c.as_mut() {
            ctrl.disable_method_on_error(id);
        }
    });
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_is_allowed(
    c: *const AdaptiveSpecController,
    m: u8,
) -> u8 {
    ffi_guard(0, || {
        u8::from(c.as_ref().is_some_and(|ctrl| ctrl.is_allowed(m)))
    })
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_choose(
    c: *mut AdaptiveSpecController,
    remaining_tokens: i32,
    max_k_cap: i32,
) -> AdaptiveDecisionC {
    ffi_guard(AdaptiveDecisionC::default(), || {
        let Some(ctrl) = c.as_mut() else {
            return AdaptiveDecisionC::default();
        };
        let d = ctrl.choose(remaining_tokens, max_k_cap);
        AdaptiveDecisionC {
            method: d.method,
            compose_ngram_first: u8::from(d.compose_ngram_first),
            k: d.k,
        }
    })
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_on_native_step(
    c: *mut AdaptiveSpecController,
    emitted_tokens: u64,
    wall_us: u64,
) {
    ffi_guard((), || {
        if let Some(ctrl) = c.as_mut() {
            ctrl.on_native_step(emitted_tokens, wall_us);
        }
    });
}

/// # Safety
/// `c` and `cost` must be valid pointers (or null).
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_on_spec_step(
    c: *mut AdaptiveSpecController,
    method: u8,
    k: i32,
    accepted_tokens: u64,
    proposed_tokens: u64,
    cost: *const StepCostTelemetryC,
    from_composition: u8,
) {
    ffi_guard((), || {
        let (Some(ctrl), Some(tc)) = (c.as_mut(), cost.as_ref()) else {
            return;
        };
        ctrl.on_spec_step(
            method,
            k,
            accepted_tokens,
            proposed_tokens,
            StepCostTelemetry {
                draft_us: tc.draft_us,
                verify_us: tc.verify_us,
                rollback_us: tc.rollback_us,
                xfer_us: tc.xfer_us,
                sched_us: tc.sched_us,
            },
            from_composition != 0,
        );
    });
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_bucket_ema(
    c: *const AdaptiveSpecController,
    method: u8,
    k: i32,
) -> f64 {
    ffi_guard(0.0, || {
        c.as_ref()
            .map_or(0.0, |ctrl| ctrl.bucket_ema_tok_s(method, k))
    })
}

/// # Safety
/// `c` must be null or a live pointer.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_reset_runtime(c: *mut AdaptiveSpecController) {
    ffi_guard((), || {
        if let Some(ctrl) = c.as_mut() {
            ctrl.reset_runtime();
        }
    });
}

/// # Safety
/// `c` must be null or a live pointer; output pointers may be null or writable.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ctrl_stats(
    c: *const AdaptiveSpecController,
    out_native_tps: *mut f64,
    out_switches: *mut u64,
    out_fallbacks: *mut u64,
    out_cooldown: *mut u8,
    out_comp_active: *mut u8,
    out_active_method: *mut u8,
    out_active_k: *mut i32,
) {
    ffi_guard((), || {
        let Some(ctrl) = c.as_ref() else { return };
        if !out_native_tps.is_null() {
            *out_native_tps = ctrl.native_baseline_tok_s();
        }
        if !out_switches.is_null() {
            *out_switches = ctrl.method_switches();
        }
        if !out_fallbacks.is_null() {
            *out_fallbacks = ctrl.fallback_events();
        }
        if !out_cooldown.is_null() {
            *out_cooldown = u8::from(ctrl.in_fallback_cooldown());
        }
        if !out_comp_active.is_null() {
            *out_comp_active = u8::from(ctrl.composition_active());
        }
        if !out_active_method.is_null() {
            *out_active_method = ctrl.active_method();
        }
        if !out_active_k.is_null() {
            *out_active_k = ctrl.active_k();
        }
    });
}

/// # Safety
/// `err_buf` may be null or writable up to `err_cap`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_validate_ngram_params(
    n_gram_min: i32,
    n_gram_max: i32,
    max_draft_tokens: i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> u8 {
    ffi_guard(0, || {
        match validate_ngram_params(n_gram_min, n_gram_max, max_draft_tokens) {
            Ok(()) => 1,
            Err(msg) => {
                write_err(err_buf, err_cap, msg);
                0
            }
        }
    })
}

/// # Safety
/// `history` and `out_draft` must be valid for their lengths when non-null and non-empty.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_ngram_draft_tokens(
    history: *const i32,
    history_len: usize,
    enabled: u8,
    n_gram_min: i32,
    n_gram_max: i32,
    max_draft_tokens: i32,
    max_lookup_window: usize,
    out_draft: *mut i32,
    out_draft_cap: usize,
) -> usize {
    ffi_guard(0, || {
        if history.is_null() || out_draft.is_null() || out_draft_cap == 0 {
            return 0;
        }
        let h = if history_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(history, history_len)
        };
        let o = slice::from_raw_parts_mut(out_draft, out_draft_cap);
        ngram_draft_tokens(
            h,
            enabled != 0,
            n_gram_min,
            n_gram_max,
            max_draft_tokens,
            max_lookup_window,
            o,
        )
    })
}

/// # Safety
/// `cand_ids_f32`, `pair_scores`, and `out_path` must be valid for their required lengths.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_dflash2_dp_path_walk(
    block_size: i32,
    top_k: i32,
    cand_ids_f32: *const f32,
    pair_scores: *const f32,
    out_path: *mut i32,
    out_cap: usize,
) -> usize {
    ffi_guard(0, || {
        if block_size <= 1 || top_k <= 0 || cand_ids_f32.is_null() || pair_scores.is_null() {
            return 0;
        }
        let bsz = block_size as usize;
        let tk = top_k as usize;
        let Some(cand_len) = bsz.checked_mul(tk) else {
            return 0;
        };
        let Some(pair_len) = cand_len.checked_mul(tk) else {
            return 0;
        };
        let cand = slice::from_raw_parts(cand_ids_f32, cand_len);
        let pairs = slice::from_raw_parts(pair_scores, pair_len);
        let path = dflash2_dp_path_walk(block_size, top_k, cand, pairs);
        if !out_path.is_null() && out_cap > 0 {
            let n = path.len().min(out_cap);
            ptr::copy_nonoverlapping(path.as_ptr(), out_path, n);
            return n;
        }
        path.len()
    })
}

/// # Safety
/// `kv_store` must point to a valid `GgufKvStore`; `tensors` must be valid for `n_tensors`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_inspect_dflash2_header(
    kv_store: *const std::ffi::c_void,
    tensors: *const DFlash2TensorRefC,
    n_tensors: usize,
    out_info: *mut DFlash2InfoC,
    out_handle: *mut *mut DFlash2InspectHandle,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(SpecStatus::InternalError as i32, || {
        if !out_handle.is_null() {
            *out_handle = ptr::null_mut();
        }
        let Some(kv) = kv_store.cast::<GgufKvStore>().as_ref() else {
            write_err(err_buf, err_cap, "null GGUF KV store");
            return SpecStatus::InvalidArgument as i32;
        };
        let raw_refs = if tensors.is_null() || n_tensors == 0 {
            &[]
        } else {
            slice::from_raw_parts(tensors, n_tensors)
        };
        let mut trefs = Vec::with_capacity(raw_refs.len());
        for r in raw_refs {
            let name = if r.name.is_null() || r.name_len == 0 {
                &[]
            } else {
                slice::from_raw_parts(r.name, r.name_len)
            };
            trefs.push(DFlash2TensorRef {
                name,
                ne: r.ne,
                nbytes: r.nbytes,
            });
        }
        match inspect_dflash2_header(kv, &trefs) {
            Ok(info) => {
                if !out_info.is_null() {
                    *out_info = DFlash2InfoC {
                        n_embd: info.n_embd,
                        n_vocab: info.n_vocab,
                        n_draft_vocab: info.n_draft_vocab,
                        n_layers: info.n_layers,
                        n_head: info.n_head,
                        n_head_kv: info.n_head_kv,
                        head_dim: info.head_dim,
                        n_ff: info.n_ff,
                        block_size: info.block_size,
                        conv_kernel_size: info.conv_kernel_size,
                        conv_group_size: info.conv_group_size,
                        selector_rank: info.selector_rank,
                        selector_top_k: info.selector_top_k,
                        mask_token_id: info.mask_token_id,
                        causal: u8::from(info.causal),
                        softcap_post: u8::from(info.softcap_post),
                        has_own_tok_embd: u8::from(info.has_own_tok_embd),
                        has_own_output: u8::from(info.has_own_output),
                        has_d2t: u8::from(info.has_d2t),
                        sliding_window: info.sliding_window,
                        rope_sections: info.rope_sections,
                        rms_eps: info.rms_eps,
                        rope_freq_base: info.rope_freq_base,
                        embd_scale: info.embd_scale,
                        attn_scale: info.attn_scale,
                        logit_scale: info.logit_scale,
                        logit_softcap: info.logit_softcap,
                        hidden_act: info.hidden_act,
                        weight_bytes: info.weight_bytes,
                        kv_bytes: info.kv_bytes,
                        scratch_bytes: info.scratch_bytes,
                    };
                }
                if !out_handle.is_null() {
                    *out_handle = Box::into_raw(Box::new(DFlash2InspectHandle { info }));
                }
                SpecStatus::Ok as i32
            }
            Err((st, msg)) => {
                write_err(err_buf, err_cap, &msg);
                st as i32
            }
        }
    })
}

/// # Safety
/// `h` must be null or a live handle returned by `zwaan_ec_spec_inspect_dflash2_header`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_dflash2_inspect_vectors(
    h: *const DFlash2InspectHandle,
    out_target_layers: *mut *const i32,
    out_target_layers_len: *mut usize,
    out_is_swa_layer: *mut *const u8,
    out_is_swa_len: *mut usize,
) {
    ffi_guard((), || {
        let Some(handle) = h.as_ref() else { return };
        if !out_target_layers.is_null() {
            *out_target_layers = handle.info.target_layers.as_ptr();
        }
        if !out_target_layers_len.is_null() {
            *out_target_layers_len = handle.info.target_layers.len();
        }
        if !out_is_swa_layer.is_null() {
            *out_is_swa_layer = handle.info.is_swa_layer.as_ptr();
        }
        if !out_is_swa_len.is_null() {
            *out_is_swa_len = handle.info.is_swa_layer.len();
        }
    });
}

/// # Safety
/// `h` must be null or returned once by `zwaan_ec_spec_inspect_dflash2_header`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_spec_dflash2_inspect_free(h: *mut DFlash2InspectHandle) {
    ffi_guard((), || {
        if !h.is_null() {
            drop(Box::from_raw(h));
        }
    });
}
