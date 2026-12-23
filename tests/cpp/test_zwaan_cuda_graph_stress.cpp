// Z5.2 Phase B: Stress test for CUDA Graph 256-slot LRU shape-keyed arena lifetime (#34).
// Tests >64 unique shapes within cache lifetime, optional --max-shapes for >256 boundary check,
// alternating prefill/decode, reset/recreation, multiple simultaneous contexts, concurrent execution, and long decode.

#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace zwaan::native;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <small_model.gguf> [--cpu] [--max-shapes N]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    bool force_cpu = false;
    int max_shapes = 260;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu") {
            force_cpu = true;
        } else if (arg == "--max-shapes" && i + 1 < argc) {
            max_shapes = std::max(1, std::atoi(argv[++i]));
        }
    }

    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = nullptr;
    if (!force_cpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_dev = d;
                break;
            }
        }
    }

    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = true;
    wcfg.gpu_device = gpu_dev;
    wcfg.n_gpu_layers = gpu_dev ? 99 : 0;
    wcfg.offload_routed_experts = true;

    std::unique_ptr<NativeWeightModel> model;
    MaterializeResult lr = NativeWeightModel::load(model_path, wcfg, model);
    require(lr.ok, "model load failed: " + lr.error);

    auto make_cfg = [&]() {
        Qwen2ContextConfig c{};
        c.n_ctx = std::max(512, max_shapes + 64);
        c.n_ubatch = std::max(128, max_shapes);
        c.n_seq_max = 1;
        c.n_threads = 2;
        c.n_threads_batch = 4;
        c.kv_type_k = GGML_TYPE_F16;
        c.kv_type_v = GGML_TYPE_F16;
        c.kv_offload = (gpu_dev != nullptr);
        c.paged_kv = true;
        c.paged_block_size = 16;
        return c;
    };

    // 1. Default 260 unique shapes (exceeds 256-slot arena to assert deterministic wraparound telemetry);
    //    configurable via --max-shapes for fast sanitizer runs.
    {
        std::unique_ptr<Qwen2Runner> r;
        ExecResult cr = Qwen2Runner::create(*model, make_cfg(), r);
        require(cr.ok() && r != nullptr, "runner create 1 failed: " + cr.error);
        std::vector<int32_t> buf(static_cast<size_t>(std::max(80, max_shapes + 8)), 101);
        for (int round = 0; round < 2; ++round) {
            for (int n_tok = 1; n_tok <= max_shapes; ++n_tok) {
                for (int rep = 0; rep < 2; ++rep) {
                    require(r->reset().ok(), "reset failed");
                    ExecResult er = r->eval_tokens(buf.data(), static_cast<size_t>(n_tok), 0, true);
                    require(er.ok(), "eval failed: " + er.error);
                    int32_t tok = -1;
                    require(r->sample_greedy(-1, tok).ok() && tok >= 0, "sample failed");
                }
            }
        }
        const RunnerStats st = r->stats();
        if (max_shapes > 256) {
            require(st.graph_bucket_wraparounds >= static_cast<uint64_t>(max_shapes - 256),
                    "expected graph_bucket_wraparounds >= max_shapes - 256");
        } else {
            require(st.graph_bucket_wraparounds == 0,
                    "unexpected graph_bucket_wraparounds within 256 unique shapes");
        }
        std::cout << "PASS [stress_" << max_shapes << "_shapes] builds=" << st.graph_builds
                  << " allocs=" << st.graph_allocs
                  << " reuses=" << st.graph_reuses
                  << " wraparounds=" << st.graph_bucket_wraparounds << "\n";
    }

    // 2. Alternating prefill/decode shapes + context reset + destroy/recreate (3 cycles) + 128-step decode
    std::vector<int32_t> ref_gen;
    for (int cyc = 0; cyc < 3; ++cyc) {
        std::unique_ptr<Qwen2Runner> r;
        ExecResult cr = Qwen2Runner::create(*model, make_cfg(), r);
        require(cr.ok() && r != nullptr, "runner create 2 failed: " + cr.error);
        for (int p : {16, 32, 8}) {
            require(r->reset().ok(), "reset alt failed");
            std::vector<int32_t> prompt(static_cast<size_t>(p), 42);
            require(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), "prefill alt failed");
            int32_t tok = 0;
            require(r->sample_greedy(-1, tok).ok(), "sample alt0 failed");
            for (int s = 0; s < 4; ++s) {
                require(r->eval_tokens(&tok, 1, p + s, true).ok(), "decode alt failed");
                require(r->sample_greedy(-1, tok).ok(), "sample alt failed");
            }
        }
        require(r->reset().ok(), "reset 128 failed");
        std::vector<int32_t> seed = {10, 20, 30, 40, 50, 60, 70, 80};
        require(r->eval_tokens(seed.data(), seed.size(), 0, true).ok(), "prefill 128 failed");
        int32_t tok = 0;
        require(r->sample_greedy(-1, tok).ok(), "sample 128 init failed");
        std::vector<int32_t> gen{tok};
        const uint64_t reuses0 = r->stats().graph_reuses;
        for (int g = 1; g < 128; ++g) {
            require(r->eval_tokens(&tok, 1, static_cast<int32_t>(seed.size()) + g - 1, true).ok(), "decode 128 failed");
            require(r->sample_greedy(-1, tok).ok(), "sample 128 failed");
            gen.push_back(tok);
        }
        require(r->stats().graph_reuses > reuses0 + 100, "decode graph was not reused");
        if (cyc == 0) {
            ref_gen = gen;
        } else {
            require(gen == ref_gen, "non-deterministic decode across reset/recreate");
        }
        std::cout << "PASS [stress_alt_reset_decode cyc=" << cyc
                  << "] reuses_delta=" << (r->stats().graph_reuses - reuses0) << "\n";
    }

    // 3. Two independent simultaneous contexts sharing one NativeWeightModel + concurrent execution
    {
        std::unique_ptr<Qwen2Runner> r0, r1;
        require(Qwen2Runner::create(*model, make_cfg(), r0).ok() && r0 != nullptr, "create r0 failed");
        require(Qwen2Runner::create(*model, make_cfg(), r1).ok() && r1 != nullptr, "create r1 failed");
        std::atomic<bool> failed{false};
        auto worker = [&](Qwen2Runner * r, int32_t base_tok) {
            std::vector<int32_t> prompt = {base_tok, base_tok + 1, base_tok + 2, base_tok + 3};
            for (int iter = 0; iter < 8; ++iter) {
                if (!r->reset().ok() || !r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok()) {
                    failed.store(true);
                    return;
                }
                int32_t tok = 0;
                if (!r->sample_greedy(-1, tok).ok()) { failed.store(true); return; }
                for (int s = 0; s < 16; ++s) {
                    if (!r->eval_tokens(&tok, 1, 4 + s, true).ok() || !r->sample_greedy(-1, tok).ok()) {
                        failed.store(true);
                        return;
                    }
                }
            }
        };
        std::thread t0(worker, r0.get(), 11);
        std::thread t1(worker, r1.get(), 23);
        t0.join();
        t1.join();
        require(!failed.load(), "concurrent two-context execution failed");
        std::cout << "PASS [stress_concurrent_two_contexts]\n";
    }

    // 4. Non-empty KV growth without reset: alternating chunk sizes on one growing sequence.
    {
        std::vector<int32_t> ref_tokens;
        const std::vector<int32_t> chunks = {16, 1, 2, 3, 5, 1, 7, 1, 1};
        for (int run = 0; run < 2; ++run) {
            std::unique_ptr<Qwen2Runner> r;
            require(Qwen2Runner::create(*model, make_cfg(), r).ok() && r != nullptr, "create kv growth failed");
            std::vector<int32_t> seq_out;
            int32_t pos = 0;
            for (int32_t ch : chunks) {
                std::vector<int32_t> toks(static_cast<size_t>(ch), 37 + (pos % 17));
                require(r->eval_tokens(toks.data(), toks.size(), pos, true).ok(), "kv growth eval failed");
                pos += ch;
                require(r->kv_pos_max(0) == pos - 1, "unexpected kv_pos_max during non-empty growth");
                int32_t tok = -1;
                require(r->sample_greedy(-1, tok).ok() && tok >= 0, "kv growth sample failed");
                seq_out.push_back(tok);
            }
            if (run == 0) {
                ref_tokens = seq_out;
            } else {
                require(seq_out == ref_tokens, "non-deterministic tokens during non-empty KV growth");
            }
        }
        std::cout << "PASS [stress_non_empty_kv_growth] final_pos=" << (16 + 1 + 2 + 3 + 5 + 1 + 7 + 1 + 1) << "\n";
    }

    std::cout << "ALL test_zwaan_cuda_graph_stress PASSED (gpu=" << (gpu_dev ? 1 : 0) << ")\n";
    return 0;
}
