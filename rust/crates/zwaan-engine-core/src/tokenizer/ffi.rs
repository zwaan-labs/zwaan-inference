//! Strictly internal `extern "C"` FFI entrypoints for `zwaan-engine-core::tokenizer`
//! and `zwaan-engine-core::chat_template`.
//!
//! Zero Rust heap buffers escape across FFI: outputs are emitted synchronously via
//! caller-provided sink callbacks (`EmitBytesFn` / `EmitI32Fn`).

use std::ffi::{c_char, c_void};
use std::ptr;
use std::slice;

use crate::chat_template::{render_chat_template, ChatMessage};
use crate::ffi_guard;
use crate::tokenizer::pretok::{pretokenize_family_cb, resolve_bpe_pre_kind, PreKind};
use crate::tokenizer::{Tokenizer, TokenizerLoadInput};

pub type EmitBytesFn = Option<unsafe extern "C" fn(ctx: *mut c_void, data: *const u8, len: usize)>;
pub type EmitI32Fn = Option<unsafe extern "C" fn(ctx: *mut c_void, data: *const i32, len: usize)>;

#[repr(C)]
pub struct TokLoadInputC {
    pub model: *const u8,
    pub model_len: usize,
    pub pre_hint: *const u8,
    pub pre_hint_len: usize,
    pub chat_template: *const u8,
    pub chat_template_len: usize,
    pub general_name: *const u8,
    pub general_name_len: usize,

    pub tokens: *const *const u8,
    pub token_lens: *const usize,
    pub n_tokens: usize,

    pub merges: *const *const u8,
    pub merge_lens: *const usize,
    pub n_merges: usize,
    pub has_merges: u8,

    pub has_scores: u8,
    pub scores_elem_type: u32,
    pub scores: *const f32,
    pub n_scores: usize,

    pub has_token_types: u8,
    pub token_types_elem_type: u32,
    pub token_types: *const i32,
    pub n_token_types: usize,

    pub has_charsmap: u8,
    pub charsmap_elem_type: u32,
    pub charsmap: *const u8,
    pub charsmap_len: usize,

    // Optional booleans encoded as 0 = unset, 1 = false, 2 = true.
    pub add_space_prefix: u8,
    pub remove_extra_whitespaces: u8,
    pub clean_spaces: u8,
    pub escape_whitespaces: u8,
    pub treat_ws_as_suffix: u8,
    pub add_bos_token: u8,
    pub add_eos_token: u8,
    pub normalizer_nfc: u8,

    pub has_metaspace_prepend: u8,
    pub metaspace_prepend: *const u8,
    pub metaspace_prepend_len: usize,

    pub has_bos: u8,
    pub has_eos: u8,
    pub has_eot: u8,
    pub has_eom: u8,
    pub has_unk: u8,
    pub has_pad: u8,
    pub bos_token_id: i64,
    pub eos_token_id: i64,
    pub eot_token_id: i64,
    pub eom_token_id: i64,
    pub unk_token_id: i64,
    pub pad_token_id: i64,
}

#[repr(C)]
pub struct TokInfoC {
    pub vocab_size: i32,
    pub bos_token: i32,
    pub eos_token: i32,
    pub unk_token: i32,
    pub eot_token: i32,
    pub eom_token: i32,
    pub pad_token: i32,
    pub add_bos_default: u8,
    pub add_eos_default: u8,
    pub has_chat_template: u8,
}

#[repr(C)]
pub struct ResolvedPreC {
    pub pre_kind: u8,
    pub ignore_merges: u8,
    pub add_bos: u8,
    pub clean_spaces: u8,
    pub escape_ws: u8,
    pub raw_utf8: u8,
    pub bos_null: u8,
    pub metaspace_prepend: u8,
}

unsafe fn opt_slice<'a>(p: *const u8, len: usize) -> &'a [u8] {
    if p.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(p, len)
    }
}

unsafe fn read_byte_vec_array(
    ptrs: *const *const u8,
    lens: *const usize,
    n: usize,
) -> Result<Vec<Vec<u8>>, &'static str> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptrs.is_null() || lens.is_null() {
        return Err("null string array pointer with non-zero count");
    }
    let ps = slice::from_raw_parts(ptrs, n);
    let ls = slice::from_raw_parts(lens, n);
    let mut out = Vec::with_capacity(n);
    for (&p, &l) in ps.iter().zip(ls.iter()) {
        out.push(opt_slice(p, l).to_vec());
    }
    Ok(out)
}

#[inline]
fn decode_tristate(v: u8) -> Option<bool> {
    match v {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

fn write_err(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    // SAFETY: Caller supplies writable `err_buf` with capacity `err_cap`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf.cast::<u8>(), n);
        *err_buf.add(n) = 0;
    }
}

unsafe fn collect_messages<'a>(
    roles: *const *const u8,
    role_lens: *const usize,
    contents: *const *const u8,
    content_lens: *const usize,
    n_msgs: usize,
) -> Result<Vec<ChatMessage<'a>>, &'static str> {
    if n_msgs == 0 {
        return Ok(Vec::new());
    }
    if roles.is_null() || role_lens.is_null() || contents.is_null() || content_lens.is_null() {
        return Err("null chat message array pointer");
    }
    let rs = slice::from_raw_parts(roles, n_msgs);
    let rls = slice::from_raw_parts(role_lens, n_msgs);
    let cs = slice::from_raw_parts(contents, n_msgs);
    let cls = slice::from_raw_parts(content_lens, n_msgs);
    let mut out = Vec::with_capacity(n_msgs);
    for i in 0..n_msgs {
        out.push(ChatMessage {
            role: opt_slice(rs[i], rls[i]),
            content: opt_slice(cs[i], cls[i]),
        });
    }
    Ok(out)
}

/// # Safety
/// All non-null pointers in `input` must remain valid for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_create(
    input: *const TokLoadInputC,
    out_handle: *mut *mut Tokenizer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let Some(inp) = input.as_ref() else {
            write_err(err_buf, err_cap, "null tokenizer load input");
            return -1;
        };
        let Some(out_slot) = out_handle.as_mut() else {
            write_err(err_buf, err_cap, "null tokenizer output handle");
            return -1;
        };
        *out_slot = ptr::null_mut();

        let tokens = match read_byte_vec_array(inp.tokens, inp.token_lens, inp.n_tokens) {
            Ok(v) => v,
            Err(e) => {
                write_err(err_buf, err_cap, e);
                return -1;
            }
        };
        let merges = if inp.has_merges != 0 {
            match read_byte_vec_array(inp.merges, inp.merge_lens, inp.n_merges) {
                Ok(v) => Some(v),
                Err(e) => {
                    write_err(err_buf, err_cap, e);
                    return -1;
                }
            }
        } else {
            None
        };
        let scores = if inp.scores.is_null() || inp.n_scores == 0 {
            &[]
        } else {
            slice::from_raw_parts(inp.scores, inp.n_scores)
        };
        let token_types = if inp.token_types.is_null() || inp.n_token_types == 0 {
            &[]
        } else {
            slice::from_raw_parts(inp.token_types, inp.n_token_types)
        };
        let load = TokenizerLoadInput {
            tokenizer_model: opt_slice(inp.model, inp.model_len),
            pre_hint: opt_slice(inp.pre_hint, inp.pre_hint_len),
            chat_template: opt_slice(inp.chat_template, inp.chat_template_len),
            general_name: opt_slice(inp.general_name, inp.general_name_len),
            tokens,
            merges,
            has_scores: inp.has_scores != 0,
            scores_elem_type: inp.scores_elem_type,
            scores,
            has_token_types: inp.has_token_types != 0,
            token_types_elem_type: inp.token_types_elem_type,
            token_types,
            has_charsmap: inp.has_charsmap != 0,
            charsmap_elem_type: inp.charsmap_elem_type,
            precompiled_charsmap: opt_slice(inp.charsmap, inp.charsmap_len),
            add_space_prefix: decode_tristate(inp.add_space_prefix),
            remove_extra_whitespaces: decode_tristate(inp.remove_extra_whitespaces),
            clean_spaces: decode_tristate(inp.clean_spaces),
            escape_whitespaces: decode_tristate(inp.escape_whitespaces),
            treat_ws_as_suffix: decode_tristate(inp.treat_ws_as_suffix),
            add_bos_token: decode_tristate(inp.add_bos_token),
            add_eos_token: decode_tristate(inp.add_eos_token),
            normalizer_nfc: decode_tristate(inp.normalizer_nfc),
            metaspace_prepend_scheme: if inp.has_metaspace_prepend != 0 {
                Some(opt_slice(inp.metaspace_prepend, inp.metaspace_prepend_len))
            } else {
                None
            },
            bos_token_id: (inp.has_bos != 0).then_some(inp.bos_token_id),
            eos_token_id: (inp.has_eos != 0).then_some(inp.eos_token_id),
            eot_token_id: (inp.has_eot != 0).then_some(inp.eot_token_id),
            eom_token_id: (inp.has_eom != 0).then_some(inp.eom_token_id),
            unk_token_id: (inp.has_unk != 0).then_some(inp.unk_token_id),
            pad_token_id: (inp.has_pad != 0).then_some(inp.pad_token_id),
        };
        match Tokenizer::from_input(load) {
            Ok(tok) => {
                *out_slot = Box::into_raw(Box::new(tok));
                0
            }
            Err(msg) => {
                write_err(err_buf, err_cap, &msg);
                -1
            }
        }
    })
}

/// # Safety
/// `handle` must be null or returned by `zwaan_ec_tok_create` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_destroy(handle: *mut Tokenizer) {
    ffi_guard((), || {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    });
}

/// # Safety
/// `handle` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_info(handle: *const Tokenizer, out: *mut TokInfoC) -> i32 {
    ffi_guard(-1, || {
        let (Some(tok), Some(info)) = (handle.as_ref(), out.as_mut()) else {
            return -1;
        };
        *info = TokInfoC {
            vocab_size: tok.vocab_size(),
            bos_token: tok.bos_token(),
            eos_token: tok.eos_token(),
            unk_token: tok.unk_token(),
            eot_token: tok.eot_token(),
            eom_token: tok.eom_token(),
            pad_token: tok.pad_token(),
            add_bos_default: u8::from(tok.add_bos_default()),
            add_eos_default: u8::from(tok.add_eos_default()),
            has_chat_template: u8::from(tok.has_chat_template()),
        };
        0
    })
}

/// # Safety
/// `handle` must be valid; provided callbacks must handle synchronous byte slices.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_get_meta_strings(
    handle: *const Tokenizer,
    emit_model: EmitBytesFn,
    emit_pre: EmitBytesFn,
    emit_tmpl: EmitBytesFn,
    ctx: *mut c_void,
) {
    ffi_guard((), || {
        let Some(tok) = handle.as_ref() else {
            return;
        };
        if let Some(cb) = emit_model {
            let s = tok.tokenizer_model();
            cb(ctx, s.as_ptr(), s.len());
        }
        if let Some(cb) = emit_pre {
            let s = tok.pre_type();
            cb(ctx, s.as_ptr(), s.len());
        }
        if let Some(cb) = emit_tmpl {
            let s = tok.chat_template();
            cb(ctx, s.as_ptr(), s.len());
        }
    });
}

/// # Safety
/// `handle` must be valid; `text` must be valid for `len` bytes when non-null.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_find_token(
    handle: *const Tokenizer,
    text: *const u8,
    len: usize,
) -> i32 {
    ffi_guard(-1, || {
        let Some(tok) = handle.as_ref() else {
            return -1;
        };
        tok.find_token(opt_slice(text, len))
    })
}

/// # Safety
/// `handle` must be null or valid.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_token_flags(handle: *const Tokenizer, token_id: i32) -> u8 {
    ffi_guard(0, || {
        handle.as_ref().map_or(0, |t| t.token_flag_bits(token_id))
    })
}

/// # Safety
/// `handle` must be valid; `text` must be valid for `len` bytes when non-null.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_encode(
    handle: *const Tokenizer,
    text: *const u8,
    len: usize,
    add_special: u8,
    parse_special: u8,
    emit_ids: EmitI32Fn,
    ctx: *mut c_void,
) -> i32 {
    ffi_guard(-1, || {
        let Some(tok) = handle.as_ref() else {
            return -1;
        };
        let ids = tok.encode(opt_slice(text, len), add_special != 0, parse_special != 0);
        if let Some(cb) = emit_ids {
            cb(ctx, ids.as_ptr(), ids.len());
        }
        0
    })
}

/// # Safety
/// `handle` must be valid.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_token_to_piece(
    handle: *const Tokenizer,
    token_id: i32,
    special: u8,
    emit_bytes: EmitBytesFn,
    ctx: *mut c_void,
) -> i32 {
    ffi_guard(-1, || {
        let Some(tok) = handle.as_ref() else {
            return -1;
        };
        let bytes = tok.token_to_piece(token_id, special != 0);
        if let Some(cb) = emit_bytes {
            cb(ctx, bytes.as_ptr(), bytes.len());
        }
        0
    })
}

/// # Safety
/// `handle` must be valid; `tokens` must be valid for `n_tokens` elements when non-null.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_decode(
    handle: *const Tokenizer,
    tokens: *const i32,
    n_tokens: usize,
    remove_special: u8,
    unparse_special: u8,
    emit_bytes: EmitBytesFn,
    ctx: *mut c_void,
) -> i32 {
    ffi_guard(-1, || {
        let Some(tok) = handle.as_ref() else {
            return -1;
        };
        let slice = if tokens.is_null() || n_tokens == 0 {
            &[]
        } else {
            slice::from_raw_parts(tokens, n_tokens)
        };
        let bytes = tok.decode(slice, remove_special != 0, unparse_special != 0);
        if let Some(cb) = emit_bytes {
            cb(ctx, bytes.as_ptr(), bytes.len());
        }
        0
    })
}

/// # Safety
/// Pointer arguments must match their declared lengths.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_tok_apply_chat_template(
    handle: *const Tokenizer,
    roles: *const *const u8,
    role_lens: *const usize,
    contents: *const *const u8,
    content_lens: *const usize,
    n_msgs: usize,
    add_assistant: u8,
    tmpl_override: *const u8,
    tmpl_override_len: usize,
    emit_bytes: EmitBytesFn,
    ctx: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let Some(tok) = handle.as_ref() else {
            write_err(err_buf, err_cap, "null tokenizer handle");
            return -1;
        };
        let msgs = match collect_messages(roles, role_lens, contents, content_lens, n_msgs) {
            Ok(v) => v,
            Err(e) => {
                write_err(err_buf, err_cap, e);
                return -1;
            }
        };
        match tok.apply_chat_template(
            &msgs,
            add_assistant != 0,
            opt_slice(tmpl_override, tmpl_override_len),
        ) {
            Ok(prompt) => {
                if let Some(cb) = emit_bytes {
                    cb(ctx, prompt.as_ptr(), prompt.len());
                }
                0
            }
            Err(msg) => {
                write_err(err_buf, err_cap, &msg);
                -1
            }
        }
    })
}

/// # Safety
/// `name` must be valid for `len` bytes when non-null; `out` must be valid when non-null.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_resolve_bpe_pre(
    name: *const u8,
    len: usize,
    out: *mut ResolvedPreC,
) -> u8 {
    ffi_guard(0, || {
        let Some(dst) = out.as_mut() else {
            return 0;
        };
        let Ok(s) = std::str::from_utf8(opt_slice(name, len)) else {
            return 0;
        };
        let Some(rp) = resolve_bpe_pre_kind(s) else {
            return 0;
        };
        *dst = ResolvedPreC {
            pre_kind: rp.pre as u8,
            ignore_merges: u8::from(rp.ignore_merges),
            add_bos: u8::from(rp.add_bos),
            clean_spaces: u8::from(rp.clean_spaces),
            escape_ws: u8::from(rp.escape_ws),
            raw_utf8: u8::from(rp.raw_utf8),
            bos_null: u8::from(rp.bos_null),
            metaspace_prepend: rp.prepend as u8,
        };
        1
    })
}

/// # Safety
/// `text` must be valid for `len` bytes when non-null; `emit_word` runs synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_pretokenize_family(
    pre_kind: u8,
    text: *const u8,
    len: usize,
    add_space_prefix: u8,
    emit_word: EmitBytesFn,
    ctx: *mut c_void,
) -> i32 {
    ffi_guard(-1, || {
        let Some(pk) = PreKind::from_u8(pre_kind) else {
            return -1;
        };
        if let Some(cb) = emit_word {
            pretokenize_family_cb(pk, opt_slice(text, len), add_space_prefix != 0, |w| {
                cb(ctx, w.as_ptr(), w.len());
            });
        }
        0
    })
}

/// # Safety
/// Pointer arguments must match their declared lengths.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_chat_render(
    model_tmpl: *const u8,
    model_tmpl_len: usize,
    tmpl_override: *const u8,
    tmpl_override_len: usize,
    eos: *const u8,
    eos_len: usize,
    roles: *const *const u8,
    role_lens: *const usize,
    contents: *const *const u8,
    content_lens: *const usize,
    n_msgs: usize,
    add_assistant: u8,
    emit_bytes: EmitBytesFn,
    ctx: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let msgs = match collect_messages(roles, role_lens, contents, content_lens, n_msgs) {
            Ok(v) => v,
            Err(e) => {
                write_err(err_buf, err_cap, e);
                return -1;
            }
        };
        match render_chat_template(
            opt_slice(model_tmpl, model_tmpl_len),
            opt_slice(tmpl_override, tmpl_override_len),
            opt_slice(eos, eos_len),
            &msgs,
            add_assistant != 0,
        ) {
            Ok(prompt) => {
                if let Some(cb) = emit_bytes {
                    cb(ctx, prompt.as_ptr(), prompt.len());
                }
                0
            }
            Err(msg) => {
                write_err(err_buf, err_cap, &msg);
                -1
            }
        }
    })
}
