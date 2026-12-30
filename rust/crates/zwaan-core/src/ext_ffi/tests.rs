use std::marker::PhantomData;
use std::mem::{offset_of, size_of};
use std::path::Path;

use super::*;

fn assert_send<T: Send>() {}

trait FallbackSync {
    const IS_SYNC: bool = false;
}

struct SyncProbe<T: ?Sized>(PhantomData<T>);
impl<T: ?Sized> FallbackSync for SyncProbe<T> {}
impl<T: ?Sized + Sync> SyncProbe<T> {
    #[allow(dead_code)]
    const IS_SYNC: bool = true;
}

#[test]
fn all_ext_handles_are_send_and_not_sync() {
    assert_send::<EncodeContext>();
    assert_send::<EncdecContext>();
    assert_send::<DiffusionContext>();
    assert_send::<MmContext>();
    assert_send::<MediaEmbd>();
    assert_send::<SpecContext>();
    assert_send::<SpecSession<'_>>();

    const _: () = {
        assert!(!SyncProbe::<EncodeContext>::IS_SYNC);
        assert!(!SyncProbe::<EncdecContext>::IS_SYNC);
        assert!(!SyncProbe::<DiffusionContext>::IS_SYNC);
        assert!(!SyncProbe::<MmContext>::IS_SYNC);
        assert!(!SyncProbe::<MediaEmbd>::IS_SYNC);
        assert!(!SyncProbe::<SpecContext>::IS_SYNC);
        assert!(!SyncProbe::<SpecSession<'_>>::IS_SYNC);
    };
}

#[test]
#[cfg(target_pointer_width = "64")]
fn all_ext_pod_layouts_match_c99_headers() {
    // encode
    assert_eq!(size_of::<zwaan_encode_params_t>(), 40);
    assert_eq!(size_of::<zwaan_encode_info_t>(), 56);
    assert_eq!(size_of::<zwaan_encode_input_t>(), 56);
    assert_eq!(size_of::<zwaan_encode_view_t>(), 32);

    // encdec
    assert_eq!(size_of::<zwaan_encdec_params_t>(), 32);
    assert_eq!(offset_of!(zwaan_encdec_params_t, max_memory_bytes), 24);
    assert_eq!(size_of::<zwaan_encdec_info_t>(), 64);
    assert_eq!(offset_of!(zwaan_encdec_info_t, weight_bytes), 40);
    assert_eq!(offset_of!(zwaan_encdec_info_t, self_kv_bytes), 56);
    assert_eq!(size_of::<zwaan_encdec_logits_view_t>(), 32);
    assert_eq!(offset_of!(zwaan_encdec_logits_view_t, data), 8);
    assert_eq!(offset_of!(zwaan_encdec_logits_view_t, reserved), 28);

    // diffusion
    assert_eq!(size_of::<zwaan_diffusion_params_t>(), 32);
    assert_eq!(offset_of!(zwaan_diffusion_params_t, max_memory_bytes), 16);
    assert_eq!(size_of::<zwaan_diffusion_info_t>(), 48);
    assert_eq!(offset_of!(zwaan_diffusion_info_t, weight_bytes), 40);
    assert_eq!(size_of::<zwaan_diffusion_step_params_t>(), 56);
    assert_eq!(offset_of!(zwaan_diffusion_step_params_t, canvas_tokens), 8);
    assert_eq!(offset_of!(zwaan_diffusion_step_params_t, seed), 48);
    assert_eq!(size_of::<zwaan_diffusion_step_result_t>(), 16);

    // mm
    assert_eq!(size_of::<zwaan_mm_params_t>(), 32);
    assert_eq!(offset_of!(zwaan_mm_params_t, max_media_vram_bytes), 16);
    assert_eq!(offset_of!(zwaan_mm_params_t, enable_audio), 28);
    assert_eq!(size_of::<zwaan_mm_info_t>(), 112);
    assert_eq!(offset_of!(zwaan_mm_info_t, has_audio), 64);
    assert_eq!(offset_of!(zwaan_mm_info_t, weight_bytes), 72);
    assert_eq!(offset_of!(zwaan_mm_info_t, arch_name), 80);
    assert_eq!(size_of::<zwaan_media_desc_t>(), 48);
    assert_eq!(offset_of!(zwaan_media_desc_t, data), 32);
    assert_eq!(offset_of!(zwaan_media_desc_t, data_bytes), 40);
    assert_eq!(size_of::<zwaan_media_embd_view_t>(), 80);
    assert_eq!(offset_of!(zwaan_media_embd_view_t, mrope_pos_thw), 40);
    assert_eq!(offset_of!(zwaan_media_embd_view_t, has_cross_kv), 60);
    assert_eq!(offset_of!(zwaan_media_embd_view_t, cross_kv_bytes), 64);
    assert_eq!(offset_of!(zwaan_media_embd_view_t, generation), 72);
    assert_eq!(size_of::<zwaan_mixed_batch_t>(), 104);
    assert_eq!(offset_of!(zwaan_mixed_batch_t, tokens), 8);
    assert_eq!(offset_of!(zwaan_mixed_batch_t, mm_ctx), 80);
    assert_eq!(offset_of!(zwaan_mixed_batch_t, out_logits_len), 96);

    // spec
    assert_eq!(size_of::<zwaan_spec_params_t>(), 32);
    assert_eq!(offset_of!(zwaan_spec_params_t, max_draft_vram_bytes), 24);
    assert_eq!(size_of::<zwaan_spec_info_t>(), 104);
    assert_eq!(offset_of!(zwaan_spec_info_t, norm_before_residual), 48);
    assert_eq!(offset_of!(zwaan_spec_info_t, weight_bytes), 56);
    assert_eq!(offset_of!(zwaan_spec_info_t, arch_name), 72);
    assert_eq!(size_of::<zwaan_spec_draft_request_t>(), 88);
    assert_eq!(offset_of!(zwaan_spec_draft_request_t, tokens), 16);
    assert_eq!(offset_of!(zwaan_spec_draft_request_t, out_h_next_len), 80);
    assert_eq!(size_of::<zwaan_spec_ngram_params_t>(), 32);
    assert_eq!(offset_of!(zwaan_spec_ngram_params_t, enabled), 8);
    assert_eq!(offset_of!(zwaan_spec_ngram_params_t, max_lookup_window), 24);
    assert_eq!(size_of::<zwaan_spec_ngram_stats_t>(), 80);
    assert_eq!(offset_of!(zwaan_spec_ngram_stats_t, acceptance_rate), 64);
    assert_eq!(offset_of!(zwaan_spec_ngram_stats_t, effective_tok_s), 72);
    assert_eq!(size_of::<zwaan_spec_method_caps_t>(), 216);
    assert_eq!(offset_of!(zwaan_spec_method_caps_t, admitted), 12);
    assert_eq!(
        offset_of!(zwaan_spec_method_caps_t, parallel_block_size),
        20
    );
    assert_eq!(
        offset_of!(zwaan_spec_method_caps_t, estimated_weight_bytes),
        64
    );
    assert_eq!(offset_of!(zwaan_spec_method_caps_t, name), 88);
    assert_eq!(offset_of!(zwaan_spec_method_caps_t, reject_reason), 120);
    assert_eq!(size_of::<zwaan_spec_session_params_t>(), 64);
    assert_eq!(
        offset_of!(zwaan_spec_session_params_t, allow_composition),
        28
    );
    assert_eq!(
        offset_of!(zwaan_spec_session_params_t, max_extra_vram_bytes),
        32
    );
    assert_eq!(offset_of!(zwaan_spec_session_params_t, _pad2), 60);
    assert_eq!(size_of::<zwaan_spec_session_stats_t>(), 160);
    assert_eq!(offset_of!(zwaan_spec_session_stats_t, acceptance_rate), 120);
    assert_eq!(offset_of!(zwaan_spec_session_stats_t, pool_allocs), 152);
}

#[test]
fn missing_ext_lib_fails_gracefully() {
    let err = ZwaanExtLibrary::open_from_path(Path::new("/nonexistent/libzwaan_native_ext.so"))
        .err()
        .expect("missing lib must fail cleanly");
    assert!(matches!(err, EngineError::LibraryLoad(_)));
}

#[test]
fn live_ext_lib_resolves_all_57_symbols_and_runs_ngram_draft() {
    let Ok(ext) = ZwaanExtLibrary::open() else {
        if std::env::var_os("ZWAAN_NATIVE_EXT_LIB").is_some() {
            panic!("ZWAAN_NATIVE_EXT_LIB is set but failed to load");
        }
        return;
    };
    assert_eq!(ext.abi_versions(), (1, 1, 1, 1, 1));

    let ep = ext.encode_default_params();
    assert_eq!(ep.struct_size as usize, size_of::<zwaan_encode_params_t>());
    assert_eq!(ep.abi_version, ZWAAN_EXT_ABI_VERSION);

    let edp = ext.encdec_default_params();
    assert_eq!(edp.struct_size as usize, size_of::<zwaan_encdec_params_t>());
    assert_eq!(edp.abi_version, ZWAAN_EXT_ABI_VERSION);

    let dp = ext.diffusion_default_params();
    assert_eq!(
        dp.struct_size as usize,
        size_of::<zwaan_diffusion_params_t>()
    );
    assert_eq!(dp.abi_version, ZWAAN_EXT_ABI_VERSION);

    let mp = ext.mm_default_params();
    assert_eq!(mp.struct_size as usize, size_of::<zwaan_mm_params_t>());
    assert_eq!(mp.abi_version, ZWAAN_EXT_ABI_VERSION);

    let sp = ext.spec_default_params();
    assert_eq!(sp.struct_size as usize, size_of::<zwaan_spec_params_t>());
    assert_eq!(sp.abi_version, ZWAAN_EXT_ABI_VERSION);

    let ssp = ext.spec_session_default_params();
    assert_eq!(
        ssp.struct_size as usize,
        size_of::<zwaan_spec_session_params_t>()
    );
    assert_eq!(ssp.abi_version, ZWAAN_SPEC_SESSION_ABI_VERSION);

    let mut np = ext.ngram_default_params();
    assert_eq!(
        np.struct_size as usize,
        size_of::<zwaan_spec_ngram_params_t>()
    );
    assert_eq!(np.abi_version, ZWAAN_EXT_ABI_VERSION);
    np.enabled = true;
    let history = [10, 20, 30, 40, 10, 20];
    let mut draft = [0i32; 4];
    let n = ext
        .ngram_draft(&history, &np, &mut draft)
        .expect("ngram_draft should succeed");
    assert_eq!(n, 4);
    assert_eq!(&draft[..n], &[30, 40, 10, 20]);
}
