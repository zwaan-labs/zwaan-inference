// Focused unit tests for Z6.3 SWA circular ring-buffer KV cache:
//   - Capacity reduction vs full KV cache (global stays full, SWA capped to pad_up(W + n_ubatch, 256))
//   - Wraparound slot mapping, commit/abort restoration, overwrite/rollback fail-closed guards
//   - Mixed global+SWA kv_source_layer safely disables ring compression
//   - End-to-end read/write parity on CPU compute backend
#include "zwaan_backend_loader.h"
#include "zwaan_kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace zwaan::native;

#define ZWAAN_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

int main() {
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    ZWAAN_CHECK(cpu_be != nullptr);

    // 1. Capacity savings: 3 SWA layers + 1 global layer, n_ctx=2048, W=256, n_ubatch=256 -> swa_cap=512.
    {
        ZwaanBufferPool pool_full, pool_ring;
        KvCacheConfig cfg{};
        cfg.n_layers = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim_k = 64;
        cfg.head_dim_v = 64;
        cfg.n_ctx = 2048;
        cfg.n_seq_max = 1;
        cfg.type_k = GGML_TYPE_F16;
        cfg.type_v = GGML_TYPE_F16;
        cfg.kv_offload = false;
        cfg.flash_attn = true;
        cfg.sliding_window = 256;
        cfg.n_ubatch = 256;
        cfg.is_swa_layer = {1, 1, 1, 0};

        cfg.enable_swa_ring = false;
        NativeKvCache kv_full;
        std::string err;
        ZWAAN_CHECK(kv_full.allocate(pool_full, nullptr, cfg, &err));
        ZWAAN_CHECK(!kv_full.is_swa_ring_active());
        ZWAAN_CHECK(kv_full.swa_kv_capacity() == 2048);

        cfg.enable_swa_ring = true;
        NativeKvCache kv_ring;
        ZWAAN_CHECK(kv_ring.allocate(pool_ring, nullptr, cfg, &err));
        ZWAAN_CHECK(kv_ring.is_swa_ring_active());
        ZWAAN_CHECK(kv_ring.kv_size_padded() == 2048);
        ZWAAN_CHECK(kv_ring.swa_kv_capacity() == 512);
        ZWAAN_CHECK(kv_ring.layer_is_swa_ring(0) && kv_ring.layer_kv_capacity(0) == 512);
        ZWAAN_CHECK(kv_ring.layer_is_swa_ring(2) && kv_ring.layer_kv_capacity(2) == 512);
        ZWAAN_CHECK(!kv_ring.layer_is_swa_ring(3) && kv_ring.layer_kv_capacity(3) == 2048);
        ZWAAN_CHECK(kv_ring.layer_active_kv_padded(0, 1024) == 512);
        ZWAAN_CHECK(kv_ring.layer_active_kv_padded(3, 1024) == 1024);
        ZWAAN_CHECK(kv_ring.total_bytes() * 2 < kv_full.total_bytes());
        // Exact expected ratio: (3*512 + 2048) / (4*2048) = 3584 / 8192 = 43.75%.
        std::printf("  [swa-ring:alloc] full=%lluB ring=%lluB (%.1f%%)\n",
                    static_cast<unsigned long long>(kv_full.total_bytes()),
                    static_cast<unsigned long long>(kv_ring.total_bytes()),
                    100.0 * static_cast<double>(kv_ring.total_bytes()) / static_cast<double>(kv_full.total_bytes()));

        // Verify copy_layer_k_to_host bounds-checks SWA ring slab capacity.
        std::vector<uint8_t> tmp;
        ZWAAN_CHECK(kv_ring.copy_layer_k_to_host(0, 512, tmp));
        ZWAAN_CHECK(!kv_ring.copy_layer_k_to_host(0, 513, tmp));
        ZWAAN_CHECK(kv_ring.copy_layer_k_to_host(3, 2048, tmp));

        // 2. Wraparound + abort rollback + overwrite/rollback safety guards.
        for (int32_t base = 0; base < 1024; base += 256) {
            std::vector<int32_t> pos(256);
            for (int32_t i = 0; i < 256; ++i) { pos[static_cast<size_t>(i)] = base + i; }
            BatchKvPlan plan{};
            ZWAAN_CHECK(kv_ring.prepare_batch_write(nullptr, pos.data(), pos.size(), plan));
            kv_ring.commit_batch_write(plan);
        }
        // Positions 512..1023 occupy ring slots 0..511.
        for (int32_t p = 512; p < 1024; ++p) {
            ZWAAN_CHECK(kv_ring.swa_cell_pos(kv_ring.swa_kv_slot(p)) == p);
        }
        // Abort at pos=1024 must restore slot 0 back to pos=512.
        {
            const int32_t p1024 = 1024;
            BatchKvPlan aborted{};
            ZWAAN_CHECK(kv_ring.prepare_batch_write(nullptr, &p1024, 1, aborted));
            ZWAAN_CHECK(kv_ring.swa_cell_pos(0) == 1024);
            kv_ring.abort_batch_write(aborted);
            ZWAAN_CHECK(kv_ring.swa_cell_pos(0) == 512);
        }
        // Overwrite within retained tail (prev_max=1023, retained_back = 512-256+1 = 257 -> pos>=767 OK, pos<=766 REJECTED).
        {
            const int32_t ok_pos = 767;
            BatchKvPlan p_ok{};
            ZWAAN_CHECK(kv_ring.prepare_batch_write(nullptr, &ok_pos, 1, p_ok));
            kv_ring.abort_batch_write(p_ok);

            const int32_t bad_pos = 766;
            BatchKvPlan p_bad{};
            ZWAAN_CHECK(!kv_ring.prepare_batch_write(nullptr, &bad_pos, 1, p_bad));
            ZWAAN_CHECK(p_bad.error.find("evicted") != std::string::npos);
        }
        // Same-batch ring collision (pos=512 and pos=1024 both map to slot 0) must fail closed.
        {
            const int32_t col_pos[2] = {512, 1024};
            BatchKvPlan p_col{};
            ZWAAN_CHECK(!kv_ring.prepare_batch_write(nullptr, col_pos, 2, p_col));
        }
        // Rollback past evicted window must fail closed (NonContiguousHole).
        ZWAAN_CHECK(kv_ring.rollback_seq_range(0, 766, -1) == KvRollbackStatus::NonContiguousHole);
        ZWAAN_CHECK(!kv_ring.truncate(766));
        // Rollback inside retained window clears rolled-back slots to -1 and keeps retained window intact.
        ZWAAN_CHECK(kv_ring.rollback_seq_range(0, 1000, -1) == KvRollbackStatus::Ok);
        for (int32_t p = 1000; p < 1024; ++p) {
            ZWAAN_CHECK(kv_ring.swa_cell_pos(p % 512) == -1);
        }
        for (int32_t p = 744; p < 1000; ++p) {
            ZWAAN_CHECK(kv_ring.swa_cell_pos(p % 512) == p);
        }
        std::puts("  [swa-ring:guards] wraparound, abort-restore, overwrite & rollback guards OK");
    }

    // 3. Mixed global+SWA kv_source_layer safely disables ring compression.
    {
        ZwaanBufferPool pool;
        KvCacheConfig cfg{};
        cfg.n_layers = 2;
        cfg.n_head_kv = 2;
        cfg.head_dim_k = 64;
        cfg.head_dim_v = 64;
        cfg.n_ctx = 2048;
        cfg.n_seq_max = 1;
        cfg.type_k = GGML_TYPE_F16;
        cfg.type_v = GGML_TYPE_F16;
        cfg.kv_offload = false;
        cfg.flash_attn = true;
        cfg.sliding_window = 256;
        cfg.n_ubatch = 256;
        cfg.is_swa_layer = {1, 0};
        cfg.kv_source_layer = {-1, 0};
        NativeKvCache kv_mix;
        std::string err;
        ZWAAN_CHECK(kv_mix.allocate(pool, nullptr, cfg, &err));
        ZWAAN_CHECK(!kv_mix.is_swa_ring_active());
        ZWAAN_CHECK(kv_mix.layer_kv_capacity(0) == 2048);
        std::puts("  [swa-ring:mixed-share] safely disabled OK");
    }

    // 4. End-to-end GGML read-view + FlashAttn parity: ring buffer vs full linear KV after wraparound!
    {
        constexpr int64_t hd = 64, hkv = 2, n_ctx = 1024, W = 256, n_ub = 256;
        ZwaanBufferPool pool_f, pool_r;
        KvCacheConfig cfg{};
        cfg.n_layers = 1; cfg.n_head_kv = hkv; cfg.head_dim_k = hd; cfg.head_dim_v = hd;
        cfg.n_ctx = static_cast<int32_t>(n_ctx); cfg.n_seq_max = 1;
        cfg.type_k = GGML_TYPE_F16; cfg.type_v = GGML_TYPE_F16;
        cfg.kv_offload = false; cfg.flash_attn = true;
        cfg.sliding_window = W; cfg.n_ubatch = static_cast<int32_t>(n_ub);
        cfg.is_swa_layer = {1};

        NativeKvCache kv_f, kv_r;
        cfg.enable_swa_ring = false; ZWAAN_CHECK(kv_f.allocate(pool_f, nullptr, cfg));
        cfg.enable_swa_ring = true;  ZWAAN_CHECK(kv_r.allocate(pool_r, nullptr, cfg));
        ZWAAN_CHECK(kv_r.swa_kv_capacity() == 512);

        // Populate 800 positions [0..799] identically into both caches (ring wraps at 512!).
        const int32_t n_tok = 800;
        const size_t row_elems = static_cast<size_t>(hd * hkv);
        std::vector<ggml_fp16_t> k_all(static_cast<size_t>(n_tok) * row_elems);
        std::vector<ggml_fp16_t> v_all(static_cast<size_t>(n_tok) * row_elems);
        for (int32_t p = 0; p < n_tok; ++p) {
            for (size_t j = 0; j < row_elems; ++j) {
                const float kv_val = std::sin(static_cast<float>(p * 7 + j) * 0.03f);
                const float vv_val = std::cos(static_cast<float>(p * 5 + j) * 0.04f);
                k_all[static_cast<size_t>(p) * row_elems + j] = ggml_fp32_to_fp16(kv_val);
                v_all[static_cast<size_t>(p) * row_elems + j] = ggml_fp32_to_fp16(vv_val);
            }
            BatchKvPlan pf{}, pr{};
            ZWAAN_CHECK(kv_f.prepare_batch_write(nullptr, &p, 1, pf));
            ZWAAN_CHECK(kv_r.prepare_batch_write(nullptr, &p, 1, pr));
            const size_t rb = row_elems * sizeof(ggml_fp16_t);
            ggml_backend_tensor_set(kv_f.k_layer(0), k_all.data() + static_cast<size_t>(p) * row_elems, static_cast<size_t>(p) * rb, rb);
            ggml_backend_tensor_set(kv_f.v_layer(0), v_all.data() + static_cast<size_t>(p) * row_elems, static_cast<size_t>(p) * rb, rb);
            const int32_t rs = kv_r.swa_kv_slot(p);
            ggml_backend_tensor_set(kv_r.k_layer(0), k_all.data() + static_cast<size_t>(p) * row_elems, static_cast<size_t>(rs) * rb, rb);
            ggml_backend_tensor_set(kv_r.v_layer(0), v_all.data() + static_cast<size_t>(p) * row_elems, static_cast<size_t>(rs) * rb, rb);
            kv_f.commit_batch_write(pf);
            kv_r.commit_batch_write(pr);
        }

        auto run_attn = [&](const NativeKvCache & kv, int32_t n_kv, bool use_ring, std::vector<float> & out) {
            const size_t mem = ggml_tensor_overhead() * 32 + ggml_graph_overhead() + (8ULL << 20);
            ggml_context * ctx = ggml_init({mem, nullptr, false});
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, 1, hkv, 1);
            float * qd = static_cast<float *>(q->data);
            for (int64_t i = 0; i < hd * hkv; ++i) { qd[i] = std::sin(static_cast<float>(i) * 0.11f); }
            ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
            ggml_fp16_t * md = static_cast<ggml_fp16_t *>(mask->data);
            const int32_t p_i = n_tok - 1;
            const int32_t p_min = p_i - static_cast<int32_t>(W) + 1;
            for (int32_t c = 0; c < n_kv; ++c) {
                const int32_t cp = use_ring ? kv.swa_cell_pos(c) : c;
                md[c] = (cp >= 0 && cp >= p_min && cp <= p_i) ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);
            }
            ggml_tensor * kp = ggml_permute(ctx, kv.build_k_read_view(ctx, 0, n_kv), 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(ctx, kv.build_v_read_view(ctx, 0, n_kv), 0, 2, 1, 3);
            ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, kp, vp, mask, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<int32_t>(std::min<int64_t>(W, n_kv)));
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, fa);
            ggml_backend_graph_compute(cpu_be, gf);
            out.resize(static_cast<size_t>(hd * hkv));
            std::memcpy(out.data(), fa->data, out.size() * sizeof(float));
            ggml_free(ctx);
        };

        std::vector<float> out_f, out_r;
        run_attn(kv_f, 1024, false, out_f);
        run_attn(kv_r, 512,  true,  out_r);
        double max_abs = 0.0;
        for (size_t i = 0; i < out_f.size(); ++i) {
            ZWAAN_CHECK(std::isfinite(out_r[i]));
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(out_f[i]) - static_cast<double>(out_r[i])));
        }
        std::printf("  [swa-ring:parity] pos=799 max_abs=%.3e\n", max_abs);
        ZWAAN_CHECK(max_abs < 1e-4);
    }

    ggml_backend_free(cpu_be);
    std::puts("ALL SWA RING KV TESTS PASSED");
    return 0;
}
