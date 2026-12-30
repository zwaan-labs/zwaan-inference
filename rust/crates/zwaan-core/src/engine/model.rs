//! Safe RAII wrapper for loaded immutable native models (`NativeModel`).

use std::ffi::{c_char, CString};
use std::ptr::{self, NonNull};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use super::context::NativeContext;
use super::ffi::{self, ZwaanEngineSymbols, ZWAAN_ENGINE_ABI_VERSION};
use super::types::{
    ChatMessage, ContextParams, EngineError, EngineStatus, ModelInfo, PagedKvParams,
};
use super::{check_status, cstr_buf, to_cstring, CancelState, EngineResult, ModelInner};
use crate::policy::config_policy::resolve_internal_policy_from_process_env;
use crate::policy::internal_abi::ZwaanInternalPolicyV1;
use std::marker::PhantomData;
use std::mem::size_of;

/// Immutable loaded model handle (`Send + Sync`), shareable across independent contexts.
#[derive(Clone)]
pub struct NativeModel {
    pub(super) inner: Arc<ModelInner>,
}

impl NativeModel {
    fn syms(&self) -> &ZwaanEngineSymbols {
        &self.inner.engine.syms
    }

    pub fn info(&self) -> EngineResult<ModelInfo> {
        let mut raw = ffi::zwaan_model_info_t {
            struct_size: size_of::<ffi::zwaan_model_info_t>() as u32,
            abi_version: ZWAAN_ENGINE_ABI_VERSION,
            vocab_size: 0,
            n_layers: 0,
            n_embd: 0,
            n_ctx_train: 0,
            n_experts: 0,
            n_experts_used: 0,
            bos_token: -1,
            eos_token: -1,
            has_chat_template: false,
            has_recurrent_state: false,
            has_sparse_indexer: false,
            has_per_layer_embd: false,
            model_size_bytes: 0,
            arch_name: [0; 64],
        };
        // SAFETY: `self.inner.raw` is a live model handle and `raw` is an initialized versioned out-struct.
        let st = unsafe { (self.syms().model_get_info)(self.inner.raw.as_ptr(), &mut raw) };
        check_status(self.syms(), st)?;
        Ok(ModelInfo {
            vocab_size: raw.vocab_size,
            n_layers: raw.n_layers,
            n_embd: raw.n_embd,
            n_ctx_train: raw.n_ctx_train,
            n_experts: raw.n_experts,
            n_experts_used: raw.n_experts_used,
            bos_token: raw.bos_token,
            eos_token: raw.eos_token,
            has_chat_template: raw.has_chat_template,
            has_recurrent_state: raw.has_recurrent_state,
            has_sparse_indexer: raw.has_sparse_indexer,
            has_per_layer_embd: raw.has_per_layer_embd,
            model_size_bytes: raw.model_size_bytes,
            arch_name: cstr_buf(&raw.arch_name),
        })
    }

    pub fn create_context(&self, params: &ContextParams) -> EngineResult<NativeContext> {
        let policy = resolve_internal_policy_from_process_env();
        self.create_context_inner(params, None, Some(&policy))
    }

    pub fn create_context_with_policy(
        &self,
        params: &ContextParams,
        policy: &ZwaanInternalPolicyV1,
    ) -> EngineResult<NativeContext> {
        self.create_context_inner(params, None, Some(policy))
    }

    pub fn create_context_paged(
        &self,
        params: &ContextParams,
        paged: &PagedKvParams,
    ) -> EngineResult<NativeContext> {
        let policy = resolve_internal_policy_from_process_env();
        self.create_context_inner(params, Some(paged), Some(&policy))
    }

    pub fn create_context_paged_with_policy(
        &self,
        params: &ContextParams,
        paged: &PagedKvParams,
        policy: &ZwaanInternalPolicyV1,
    ) -> EngineResult<NativeContext> {
        self.create_context_inner(params, Some(paged), Some(policy))
    }

    fn create_context_inner(
        &self,
        params: &ContextParams,
        paged: Option<&PagedKvParams>,
        policy: Option<&ZwaanInternalPolicyV1>,
    ) -> EngineResult<NativeContext> {
        let _policy_guard = match (&self.inner.engine.internal_policy, policy) {
            (Some(bridge), Some(pol)) => {
                Some(bridge.push_scoped(pol).map_err(|e| EngineError::Native {
                    status: EngineStatus::InvalidArgument,
                    message: e,
                })?)
            }
            _ => None,
        };
        let c_pci = match &params.pci_bus_id {
            Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
            _ => None,
        };
        let c_curve = match &params.p3_min_tokens_by_k {
            Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
            _ => None,
        };

        // SAFETY: `context_default_params` takes no pointers and returns a POD default struct by value.
        let mut raw_params = unsafe { (self.syms().context_default_params)() };
        raw_params.n_ctx = params.n_ctx;
        raw_params.n_batch = params.n_batch;
        raw_params.n_ubatch = params.n_ubatch;
        raw_params.n_seq_max = params.n_seq_max;
        raw_params.n_threads = params.n_threads;
        raw_params.n_threads_batch = params.n_threads_batch;
        raw_params.kv_offload = params.kv_offload;
        raw_params.flash_attn = params.flash_attn;
        raw_params.force_ubatch = params.force_ubatch;
        raw_params.p3_log = params.p3_log;
        raw_params.kv_type_k = params.kv_type_k as u32;
        raw_params.kv_type_v = params.kv_type_v as u32;
        raw_params.prefill_mode = params.prefill_mode as u32;
        raw_params.p3_buffers = params.p3_buffers;
        raw_params.p3_min_tokens = params.p3_min_tokens;
        raw_params.p3_chunk_mib = params.p3_chunk_mib;
        raw_params.vram_margin_bytes = params.vram_margin_bytes;
        raw_params.ram_reserve_bytes = params.ram_reserve_bytes;
        raw_params.auto_policy = params.auto_policy;
        raw_params.dynamic_ram = params.dynamic_ram;
        raw_params.rs_gpu_opt = params.rs_gpu_opt;
        raw_params.idx_gpu_opt = params.idx_gpu_opt;
        raw_params.moe_split_opt = params.moe_split_opt;
        raw_params.adaptive_mtp = params.adaptive_mtp;
        raw_params.pci_bus_id = c_pci.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        raw_params.p3_min_tokens_by_k = c_curve.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let mut raw_ctx: *mut ffi::zwaan_context_t = ptr::null_mut();
        let st = if let Some(pkv) = paged {
            let create_paged =
                self.syms()
                    .context_create_paged
                    .ok_or_else(|| EngineError::Native {
                        status: EngineStatus::Unsupported,
                        message: "loaded engine library does not export zwaan_context_create_paged"
                            .to_string(),
                    })?;
            let def_fn =
                self.syms()
                    .paged_kv_default_params
                    .ok_or_else(|| EngineError::Native {
                        status: EngineStatus::Unsupported,
                        message:
                            "loaded engine library does not export zwaan_paged_kv_default_params"
                                .to_string(),
                    })?;
            let c_rev = match &pkv.model_revision {
                Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
                _ => None,
            };
            let c_adp = match &pkv.adapter_id {
                Some(s) if !s.trim().is_empty() => Some(to_cstring(s)?),
                _ => None,
            };
            // SAFETY: `paged_kv_default_params` takes no pointers and returns a POD default struct by value.
            let mut raw_pkv = unsafe { def_fn() };
            if pkv.block_size > 0 {
                raw_pkv.block_size = pkv.block_size;
            }
            raw_pkv.gpu_blocks = pkv.gpu_blocks;
            raw_pkv.host_blocks = pkv.host_blocks;
            raw_pkv.enable_prefix_cache = pkv.enable_prefix_cache;
            raw_pkv.use_pinned_host = pkv.use_pinned_host;
            raw_pkv.enable_checksums = pkv.enable_checksums;
            raw_pkv.max_cached_blocks = pkv.max_cached_blocks;
            raw_pkv.model_revision = c_rev.as_ref().map_or(ptr::null(), |s| s.as_ptr());
            raw_pkv.adapter_id = c_adp.as_ref().map_or(ptr::null(), |s| s.as_ptr());
            // SAFETY: `self.inner.raw`, `raw_params`, `raw_pkv` (and C strings it borrows), and `raw_ctx` remain valid for this synchronous call.
            unsafe { create_paged(self.inner.raw.as_ptr(), &raw_params, &raw_pkv, &mut raw_ctx) }
        } else {
            // SAFETY: `self.inner.raw`, `raw_params` (and C strings it borrows), and `raw_ctx` remain valid for this synchronous call.
            unsafe {
                (self.syms().context_create)(self.inner.raw.as_ptr(), &raw_params, &mut raw_ctx)
            }
        };
        check_status(self.syms(), st)?;
        let raw = NonNull::new(raw_ctx).ok_or_else(|| EngineError::Native {
            status: EngineStatus::InternalError,
            message: "context create returned NULL handle with OK status".to_string(),
        })?;
        let cancel = Arc::new(CancelState {
            cancelled: AtomicBool::new(false),
            handle: Mutex::new(Some(raw)),
            engine: Arc::clone(&self.inner.engine),
        });
        Ok(NativeContext {
            raw,
            model: Arc::clone(&self.inner),
            cancel,
            _not_sync: PhantomData,
        })
    }

    pub fn tokenize(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> EngineResult<Vec<i32>> {
        let mut needed: usize = 0;
        // SAFETY: Null output buffer with cap 0 queries required token count into `needed` while `text` remains valid.
        let st = unsafe {
            (self.syms().tokenize)(
                self.inner.raw.as_ptr(),
                text.as_ptr() as *const c_char,
                text.len(),
                add_special,
                parse_special,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        if EngineStatus::from_raw(st) == EngineStatus::Ok && needed == 0 {
            return Ok(Vec::new());
        }
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall {
            check_status(self.syms(), st)?;
        }
        let mut out = vec![0i32; needed];
        let mut written: usize = 0;
        // SAFETY: `out` is allocated for `out.len()` elements and `text`/`written` remain valid for this synchronous call.
        let st = unsafe {
            (self.syms().tokenize)(
                self.inner.raw.as_ptr(),
                text.as_ptr() as *const c_char,
                text.len(),
                add_special,
                parse_special,
                out.as_mut_ptr(),
                out.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        out.truncate(written);
        Ok(out)
    }

    pub fn token_to_piece_bytes(&self, token: i32, special: bool) -> EngineResult<Vec<u8>> {
        let mut stack_buf = [0u8; 64];
        let mut len: usize = 0;
        // SAFETY: `stack_buf` is writable for `stack_buf.len()` bytes and `len` is a valid stack local.
        let st = unsafe {
            (self.syms().token_to_piece)(
                self.inner.raw.as_ptr(),
                token,
                special,
                stack_buf.as_mut_ptr() as *mut c_char,
                stack_buf.len(),
                &mut len,
            )
        };
        if EngineStatus::from_raw(st) == EngineStatus::Ok {
            return Ok(stack_buf[..len].to_vec());
        }
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall {
            check_status(self.syms(), st)?;
        }
        let mut heap_buf = vec![0u8; len];
        let mut written: usize = 0;
        // SAFETY: `heap_buf` is writable for `heap_buf.len()` bytes and `written` is a valid stack local.
        let st = unsafe {
            (self.syms().token_to_piece)(
                self.inner.raw.as_ptr(),
                token,
                special,
                heap_buf.as_mut_ptr() as *mut c_char,
                heap_buf.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        heap_buf.truncate(written);
        Ok(heap_buf)
    }

    pub fn detokenize(
        &self,
        tokens: &[i32],
        remove_special: bool,
        unparse_special: bool,
    ) -> EngineResult<String> {
        let mut needed: usize = 0;
        // SAFETY: Null output buffer with cap 0 queries required byte count into `needed` while `tokens` remains valid.
        let st = unsafe {
            (self.syms().detokenize)(
                self.inner.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                remove_special,
                unparse_special,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        if EngineStatus::from_raw(st) == EngineStatus::Ok && needed == 0 {
            return Ok(String::new());
        }
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall {
            check_status(self.syms(), st)?;
        }
        let mut buf = vec![0u8; needed];
        let mut written: usize = 0;
        // SAFETY: `buf` is writable for `buf.len()` bytes and `tokens`/`written` remain valid for this synchronous call.
        let st = unsafe {
            (self.syms().detokenize)(
                self.inner.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                remove_special,
                unparse_special,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        buf.truncate(written);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn is_eog(&self, token: i32) -> bool {
        // SAFETY: `self.inner.raw` is a live model handle under `&self`.
        unsafe { (self.syms().token_is_eog)(self.inner.raw.as_ptr(), token) }
    }

    pub fn apply_chat_template(
        &self,
        tmpl_override: Option<&str>,
        messages: &[ChatMessage],
        add_assistant: bool,
    ) -> EngineResult<String> {
        let c_tmpl = match tmpl_override {
            Some(s) if !s.is_empty() => Some(to_cstring(s)?),
            _ => None,
        };
        let c_msgs: Vec<(CString, CString)> = messages
            .iter()
            .map(|m| Ok((to_cstring(&m.role)?, to_cstring(&m.content)?)))
            .collect::<EngineResult<_>>()?;
        let raw_msgs: Vec<ffi::zwaan_chat_message_t> = c_msgs
            .iter()
            .map(|(r, c)| ffi::zwaan_chat_message_t {
                role: r.as_ptr(),
                content: c.as_ptr(),
            })
            .collect();

        let mut needed: usize = 0;
        // SAFETY: `c_tmpl`, `c_msgs`, and `raw_msgs` outlive this synchronous sizing query (null output, cap 0).
        let st = unsafe {
            (self.syms().apply_chat_template)(
                self.inner.raw.as_ptr(),
                c_tmpl.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                raw_msgs.as_ptr(),
                raw_msgs.len(),
                add_assistant,
                ptr::null_mut(),
                0,
                &mut needed,
            )
        };
        if EngineStatus::from_raw(st) != EngineStatus::BufferTooSmall
            && EngineStatus::from_raw(st) != EngineStatus::Ok
        {
            check_status(self.syms(), st)?;
        }
        let mut buf = vec![0u8; needed + 1];
        let mut written: usize = 0;
        // SAFETY: `buf` is writable for `buf.len()` bytes (`needed + 1`) and all borrowed C strings outlive this synchronous call.
        let st = unsafe {
            (self.syms().apply_chat_template)(
                self.inner.raw.as_ptr(),
                c_tmpl.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                raw_msgs.as_ptr(),
                raw_msgs.len(),
                add_assistant,
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut written,
            )
        };
        check_status(self.syms(), st)?;
        buf.truncate(written);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
}
