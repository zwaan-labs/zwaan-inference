// Zwaan Native Pre-Allocation Memory Budget Estimator (extracted from zwaan_moe_streamer.cpp in Z5.2).
// Zero llama.cpp dependencies (pure libggml metadata + residency mincore probes).

#include "zwaan_moe_streamer.h"
#include "zwaan_ple_storage.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace zwaan::native {

namespace {

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

inline uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    return (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        ? std::numeric_limits<uint64_t>::max()
        : (a * b);
}

inline uint64_t sat_ceil_div_u64(uint64_t val, uint64_t div) {
    if (div == 0) { return 0; }
    const uint64_t q = val / div;
    return (val % div == 0) ? q : sat_add_u64(q, 1u);
}

uint64_t kv_bytes_per_elem(ggml_type t) {
    const uint64_t bs = static_cast<uint64_t>(ggml_blck_size(t));
    const uint64_t ts = static_cast<uint64_t>(ggml_type_size(t));
    return bs > 0 ? ts : 0;
}

} // namespace

NativeMemoryEstimate estimate_native_memory(
        const NativeWeightModel & model,
        int32_t                   n_ctx,
        int32_t                   n_seq_max,
        ggml_type                 kv_type_k,
        ggml_type                 kv_type_v,
        uint64_t                  vram_stage_budget_bytes,
        uint64_t                  host_pin_budget_bytes,
        uint64_t                  checkpoint_budget_bytes,
        bool                      enable_tx_backups,
        uint64_t                  safety_reserve_bytes,
        int32_t                   qsa_row_capacity) {
    NativeMemoryEstimate est{};
    const auto & arch = model.arch();

    // Global tensors
    auto is_device_tensor = [](const ggml_tensor * t) -> bool {
        ggml_backend_buffer_type_t buft = (t && t->buffer) ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
        ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr; // CPU_REPACK lacks is_host
        return dev ? (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) : (t && t->buffer && !ggml_backend_buffer_is_host(t->buffer));
    };
    auto add_global = [&](const ggml_tensor * t, bool is_ple_table) {
        if (!t) { return; }
        const uint64_t nb = ggml_nbytes(t);
        if (is_ple_table && !is_device_tensor(t)) {
            est.ple_table_mmap_bytes = sat_add_u64(est.ple_table_mmap_bytes, nb);
        } else if (is_device_tensor(t)) {
            est.non_expert_gpu_bytes = sat_add_u64(est.non_expert_gpu_bytes, nb);
        } else {
            est.non_expert_cpu_bytes = sat_add_u64(est.non_expert_cpu_bytes, nb);
        }
    };
    add_global(model.tok_embd(), false);
    if (model.output() != model.tok_embd()) { add_global(model.output(), false); }
    add_global(model.output_norm(), false);
    add_global(model.output_b(), false);
    add_global(model.hc_head_norm(), false);
    add_global(model.hc_head_down(), false);
    add_global(model.hc_head_up(), false);
    add_global(model.per_layer_tok_embd(), true);
    add_global(model.per_layer_tok_embd_scale(), false);
    add_global(model.per_layer_model_proj(), false);
    add_global(model.per_layer_proj_norm(), false);

    // Layer tensors: separate routed experts (mmap vs anonymous CPU_REPACK) from trunk tensors.
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model.layers()[static_cast<size_t>(il)];
        auto add_t = [&](const ggml_tensor * t, bool is_expert) {
            if (!t) { return; }
            const uint64_t nb = ggml_nbytes(t);
            const bool on_gpu = is_device_tensor(t);
            if (is_expert) {
                if (on_gpu) {
                    est.resident_experts_gpu = sat_add_u64(est.resident_experts_gpu, nb);
                } else {
                    ggml_backend_buffer_type_t buft = t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
                    const char * bname = buft ? ggml_backend_buft_name(buft) : nullptr;
                    const bool is_rp = bname && std::strcmp(bname, "CPU_REPACK") == 0;
                    const bool is_z40 =
                        (lw.ffn_gate_up_exps == t && (lw.ffn_gate_up_exps_z40 || lw.ffn_gate_up_exps_z4k)) ||
                        (lw.ffn_gate_exps == t && (lw.ffn_gate_exps_z40 || lw.ffn_gate_exps_z4k)) ||
                        (lw.ffn_up_exps == t && (lw.ffn_up_exps_z40 || lw.ffn_up_exps_z4k)) ||
                        (lw.ffn_down_exps == t && (lw.ffn_down_exps_z40 || lw.ffn_down_exps_z4k));
                    est.exp_mmap_logical_bytes = sat_add_u64(est.exp_mmap_logical_bytes, nb);
                    if (is_rp) {
                        est.exp_repack_anon_bytes = sat_add_u64(
                            est.exp_repack_anon_bytes,
                            static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(buft, t)));
                    } else if (is_z40) {
                        est.exp_repack_anon_bytes = sat_add_u64(est.exp_repack_anon_bytes, nb);
                    } else {
                        est.routed_experts_cpu_mmap = sat_add_u64(est.routed_experts_cpu_mmap, nb);
                    }
                    if (model.gguf().is_mapped() && t->name[0] != '\0') {
                        if (const TensorDesc * td = model.gguf().find_tensor(t->name)) {
                            if (const uint8_t * mp = model.gguf().tensor_data(*td)) {
                                uint64_t r = 0, tot = 0;
                                probe_mapped_file_residency(mp, td->nbytes, r, tot);
                                est.exp_mmap_resident_bytes = sat_add_u64(est.exp_mmap_resident_bytes, r);
                            }
                        }
                    }
                }
            } else {
                if (on_gpu) { est.non_expert_gpu_bytes = sat_add_u64(est.non_expert_gpu_bytes, nb); }
                else        { est.non_expert_cpu_bytes = sat_add_u64(est.non_expert_cpu_bytes, nb); }
            }
        };
        add_t(lw.attn_norm, false); add_t(lw.attn_q_norm, false); add_t(lw.attn_k_norm, false);
        add_t(lw.attn_post_norm, false);
        add_t(lw.wq, false); add_t(lw.bq, false); add_t(lw.wk, false); add_t(lw.bk, false);
        add_t(lw.wv, false); add_t(lw.bv, false); add_t(lw.wo, false); add_t(lw.bo, false);
        add_t(lw.ffn_norm, false); add_t(lw.ffn_pre_norm_2, false);
        add_t(lw.ffn_post_norm, false); add_t(lw.ffn_post_norm_1, false); add_t(lw.ffn_post_norm_2, false);
        add_t(lw.ffn_gate, false); add_t(lw.ffn_gate_b, false);
        add_t(lw.ffn_up, false); add_t(lw.ffn_up_b, false);
        add_t(lw.ffn_down, false); add_t(lw.ffn_down_b, false);
        add_t(lw.ffn_gate_inp, false); add_t(lw.ffn_gate_inp_b, false); add_t(lw.ffn_gate_inp_s, false);
        add_t(lw.ffn_gate_exps, true); add_t(lw.ffn_up_exps, true);
        add_t(lw.ffn_down_exps, true); add_t(lw.ffn_gate_up_exps, true);
        add_t(lw.ffn_down_exps_s, true);
        add_t(lw.ffn_gate_shexp, false); add_t(lw.ffn_up_shexp, false);
        add_t(lw.ffn_down_shexp, false); add_t(lw.ffn_gate_inp_shexp, false);
        add_t(lw.wqkv_z, false); add_t(lw.ssm_in, false); add_t(lw.wqkv, false); add_t(lw.wqkv_gate, false);
        add_t(lw.ssm_conv1d, false); add_t(lw.ssm_dt, false); add_t(lw.ssm_a, false);
        add_t(lw.ssm_beta_alpha, false); add_t(lw.ssm_beta, false); add_t(lw.ssm_alpha, false);
        add_t(lw.ssm_norm, false); add_t(lw.ssm_out, false);
        add_t(lw.hc_attn_norm, false); add_t(lw.hc_attn_down_inj, false); add_t(lw.hc_attn_down, false);
        add_t(lw.hc_attn_inject, false); add_t(lw.hc_attn_up, false);
        add_t(lw.hc_ffn_norm, false); add_t(lw.hc_ffn_down_inj, false); add_t(lw.hc_ffn_down, false);
        add_t(lw.hc_ffn_inject, false); add_t(lw.hc_ffn_up, false);
        add_t(lw.indexer_q_proj, false); add_t(lw.indexer_k_proj, false);
        add_t(lw.indexer_q_norm, false); add_t(lw.indexer_k_norm, false);
        add_t(lw.ple_key, false); add_t(lw.ple_value, false); add_t(lw.ple_norm_key, false);
        add_t(lw.ple_norm_query, false); add_t(lw.ple_norm_conv, false); add_t(lw.ple_conv1d, false);
        add_t(lw.layer_out_scale, false);
        add_t(lw.per_layer_inp_gate, false); add_t(lw.per_layer_proj, false); add_t(lw.per_layer_post_norm, false);
    }

    // Heterogeneous KV estimate (respects recurrent & shared layers).
    const uint64_t bk = kv_bytes_per_elem(kv_type_k);
    const uint64_t bv = kv_bytes_per_elem(kv_type_v);
    const uint64_t bsk = static_cast<uint64_t>(std::max<int64_t>(1, ggml_blck_size(kv_type_k)));
    const uint64_t bsv = static_cast<uint64_t>(std::max<int64_t>(1, ggml_blck_size(kv_type_v)));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        if (arch.is_recurrent_at(il) || arch.kv_source_at(il) >= 0) { continue; }
        const uint64_t hkv = static_cast<uint64_t>(std::max<int64_t>(0, arch.head_kv_at(il)));
        const uint64_t dk = sat_mul_u64(static_cast<uint64_t>(std::max<int64_t>(0, arch.head_dim_k_at(il))), hkv);
        const uint64_t dv = sat_mul_u64(static_cast<uint64_t>(std::max<int64_t>(0, arch.head_dim_v_at(il))), hkv);
        const uint64_t k_row = sat_mul_u64(sat_ceil_div_u64(dk, bsk), bk);
        const uint64_t v_row = sat_mul_u64(sat_ceil_div_u64(dv, bsv), bv);
        est.kv_cache_bytes = sat_add_u64(
            est.kv_cache_bytes,
            sat_mul_u64(static_cast<uint64_t>(std::max<int32_t>(0, n_ctx)), sat_add_u64(k_row, v_row)));
    }

    // Recurrent, conv, PLE, and QSA kpool state estimate.
    est.recurrent_state_bytes = sat_mul_u64(arch.recurrent.state_bytes_seq, static_cast<uint64_t>(std::max<int32_t>(0, n_seq_max)));
    if (arch.indexer.enabled && arch.indexer.kpool > 0 && n_ctx > arch.indexer.top_k) {
        const uint64_t qsa_rows = static_cast<uint64_t>(std::max<int32_t>(std::max<int32_t>(0, n_ctx), qsa_row_capacity));
        const uint64_t row_bytes = sat_mul_u64(
            sat_mul_u64(2u, static_cast<uint64_t>(std::max<int64_t>(0, arch.indexer.head_size))),
            sizeof(float));
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            if (il < static_cast<int64_t>(arch.indexer.compress_ratios.size()) &&
                arch.indexer.compress_ratios[static_cast<size_t>(il)] > 0) {
                est.qsa_kpool_bytes = sat_add_u64(est.qsa_kpool_bytes, sat_mul_u64(row_bytes, qsa_rows));
            }
        }
    }

    est.staging_vram_ring_bytes   = vram_stage_budget_bytes;
    est.host_pinned_staging_bytes = host_pin_budget_bytes;
    est.checkpoint_budget_bytes   = checkpoint_budget_bytes;
    est.tx_backup_bytes           = enable_tx_backups ? est.recurrent_state_bytes : 0;
    est.safety_reserve_bytes      = safety_reserve_bytes;
    return est;
}

PleMemoryFootprint compute_ple_memory_footprint(
        const ZwaanHostMemorySnapshot & host_mem,
        uint64_t                        ple_table_bytes,
        uint64_t                        non_ple_ram_bytes,
        uint64_t                        moe_expert_ram_bytes,
        uint64_t                        explicit_cache_budget_bytes) {
    zwaan_policy_host_mem_c_t hm{};
    hm.mem_total_bytes            = host_mem.mem_total_bytes;
    hm.mem_free_bytes             = host_mem.mem_free_bytes;
    hm.mem_available_bytes        = host_mem.mem_available_bytes;
    hm.file_cached_bytes          = host_mem.file_cached_bytes;
    hm.swap_total_bytes           = host_mem.swap_total_bytes;
    hm.swap_free_bytes            = host_mem.swap_free_bytes;
    hm.swap_breakdown_available   = host_mem.swap_breakdown_available ? 1u : 0u;
    hm.zram_swap_total_bytes      = host_mem.zram_swap_total_bytes;
    hm.zram_swap_free_bytes       = host_mem.zram_swap_free_bytes;
    hm.zram_compr_bytes           = host_mem.zram_compr_bytes;
    hm.disk_swap_total_bytes      = host_mem.disk_swap_total_bytes;
    hm.disk_swap_free_bytes       = host_mem.disk_swap_free_bytes;
    hm.proc_vmswap_bytes          = host_mem.proc_vmswap_bytes;
    hm.cgroup_limit_bytes         = host_mem.cgroup_limit_bytes;
    hm.cgroup_current_bytes       = host_mem.cgroup_current_bytes;
    hm.cgroup_inactive_file_bytes = host_mem.cgroup_inactive_file_bytes;
    hm.win_commit_limit_bytes     = host_mem.win_commit_limit_bytes;
    hm.win_commit_avail_bytes     = host_mem.win_commit_avail_bytes;
    hm.darwin_pressure_level      = host_mem.darwin_pressure_level;
    hm.psi_some_avg10             = host_mem.psi_some_avg10;
    hm.psi_full_avg10             = host_mem.psi_full_avg10;
    hm.psi_available              = host_mem.psi_available ? 1u : 0u;

    zwaan_policy_ple_footprint_c_t fp{};
    PleMemoryFootprint out{};
    if (zwaan_internal_compute_ple_memory_footprint(
            &hm, ple_table_bytes, non_ple_ram_bytes, moe_expert_ram_bytes,
            explicit_cache_budget_bytes, &fp) == 0) {
        out.decision.policy = (fp.policy == 0)
            ? PleResidencyPolicy::RamResident
            : PleResidencyPolicy::StorageBackedBoundedCache;
        out.decision.os_reserve_bytes   = fp.os_reserve_bytes;
        out.decision.spare_ram_bytes    = fp.spare_ram_bytes;
        out.decision.cache_budget_bytes = fp.cache_budget_bytes;
        out.decision.reason             = fp.reason ? fp.reason : "unknown";
        out.ple_table_bytes             = fp.ple_table_bytes;
        out.non_ple_ram_bytes           = fp.non_ple_ram_bytes;
        out.moe_expert_ram_bytes        = fp.moe_expert_ram_bytes;
        out.ram_required_resident_bytes = fp.ram_required_resident_bytes;
        out.ram_required_storage_bytes  = fp.ram_required_storage_bytes;
        out.effective_ram_required_bytes = fp.effective_ram_required_bytes;
    }
    return out;
}

} // namespace zwaan::native
