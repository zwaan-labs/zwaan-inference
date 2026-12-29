// Parallel selective CPU_REPACK loader implementation (Z6.4).
// Zero llama.cpp dependencies.

#include "zwaan_repack_loader.h"
#include "zwaan_cpu_isa.h"
#include "zwaan_platform.h"
#include "zwaan_residency.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace zwaan::native {

namespace {

int32_t default_repack_workers(int32_t requested) {
    if (requested > 0) { return requested; }
    const auto topo = platform::cpu_core_topology();
    if (!topo.p_core_ids.empty()) {
        return static_cast<int32_t>(topo.p_core_ids.size());
    }
    return std::max<int32_t>(1, topo.physical_cores);
}

ggml_backend_buffer_type_t find_cpu_repack_buft() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
    auto get_extra = cpu_reg
        ? reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts"))
        : nullptr;
    if (!get_extra) { return nullptr; }
    for (ggml_backend_buffer_type_t * it = get_extra(cpu_dev); it && *it; ++it) {
        const char * bname = ggml_backend_buft_name(*it);
        if (bname && std::strcmp(bname, "CPU_REPACK") == 0) {
            return *it;
        }
    }
    return nullptr;
}

bool is_repack_candidate(const PendingCpuTensor & pt) {
    if (!pt.tensor || !pt.desc || pt.tensor->ne[2] <= 1 || (pt.tensor->ne[1] % 8) != 0) {
        return false;
    }
    if (pt.desc->name.find("_exps.weight") == std::string::npos) {
        return false;
    }
    // Strictly Q4_0 / Q4_K only — keep Q2_K rejected (Z5 measured regression).
    const ggml_type tt = pt.tensor->type;
    if (tt == GGML_TYPE_Q4_0) { return (pt.tensor->ne[0] % 32) == 0; }
    if (tt == GGML_TYPE_Q4_K) { return (pt.tensor->ne[0] % 256) == 0; }
    return false;
}

bool is_native_q40_candidate(const PendingCpuTensor & pt) {
    if (!pt.tensor || !pt.desc || pt.tensor->ne[2] <= 1 || (pt.tensor->ne[1] % 8) != 0) {
        return false;
    }
    if (pt.desc->name.find("_exps.weight") == std::string::npos) {
        return false;
    }
    return pt.tensor->type == GGML_TYPE_Q4_0 && (pt.tensor->ne[0] % 32) == 0;
}

bool is_native_q4k_candidate(const PendingCpuTensor & pt) {
    if (!pt.tensor || !pt.desc || pt.tensor->ne[2] <= 1 || (pt.tensor->ne[1] % 8) != 0) {
        return false;
    }
    if (pt.desc->name.find("_exps.weight") == std::string::npos) {
        return false;
    }
    return pt.tensor->type == GGML_TYPE_Q4_K && (pt.tensor->ne[0] % 256) == 0;
}

enum class RepackEnvMode : uint8_t {
    Off    = 0,
    Ggml   = 1,
    Native = 2,
};

RepackEnvMode parse_repack_env() {
    const char * v = std::getenv("ZWAAN_CPU_REPACK");
    if (!v || !*v || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) {
        return RepackEnvMode::Off;
    }
    if (std::strcmp(v, "native") == 0 || std::strcmp(v, "zwaan") == 0 || std::strcmp(v, "2") == 0) {
        return RepackEnvMode::Native;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "ggml") == 0) {
        return RepackEnvMode::Ggml;
    }
    return RepackEnvMode::Off;
}

struct ShardIntervalIndex {
    struct Span { uint64_t beg; uint64_t end; };
    std::vector<std::vector<Span>> by_shard;

    void build(const std::vector<PendingCpuTensor> & std_cpu_list) {
        uint32_t max_shard = 0;
        for (const auto & other : std_cpu_list) {
            if (other.desc && other.desc->nbytes > 0) {
                max_shard = std::max(max_shard, other.desc->shard_index);
            }
        }
        by_shard.clear();
        if (std_cpu_list.empty()) { return; }
        by_shard.resize(static_cast<size_t>(max_shard) + 1u);
        for (const auto & other : std_cpu_list) {
            if (!other.desc || other.desc->nbytes == 0) { continue; }
            const TensorDesc & otd = *other.desc;
            if (otd.file_offset > UINT64_MAX - otd.nbytes) { continue; }
            by_shard[otd.shard_index].push_back(Span{otd.file_offset, otd.file_offset + otd.nbytes});
        }
        for (auto & spans : by_shard) {
            if (spans.size() <= 1) { continue; }
            std::sort(spans.begin(), spans.end(), [](const Span & a, const Span & b) {
                return (a.beg != b.beg) ? (a.beg < b.beg) : (a.end < b.end);
            });
            size_t out = 0;
            for (const auto & s : spans) {
                if (out > 0 && s.beg <= spans[out - 1].end) {
                    spans[out - 1].end = std::max(spans[out - 1].end, s.end);
                } else {
                    spans[out++] = s;
                }
            }
            spans.resize(out);
        }
    }

    bool overlaps_non_repacked(const TensorDesc & td, size_t ps) const {
        if (ps == 0 || (ps & (ps - 1)) != 0 || td.nbytes == 0) { return true; }
        if (td.file_offset > UINT64_MAX - td.nbytes || td.file_offset > UINT64_MAX - (ps - 1)) {
            return true;
        }
        const uint64_t ibeg = (td.file_offset + ps - 1) & ~(static_cast<uint64_t>(ps) - 1);
        const uint64_t iend = (td.file_offset + td.nbytes) & ~(static_cast<uint64_t>(ps) - 1);
        if (iend <= ibeg) { return true; }
        if (td.shard_index >= by_shard.size()) { return false; }
        const auto & spans = by_shard[td.shard_index];
        auto it = std::upper_bound(spans.begin(), spans.end(), ibeg, [](uint64_t val, const Span & s) {
            return val < s.end;
        });
        if (it == spans.end()) { return false; }
        return it->beg < iend;
    }
};

struct TensorRepackOutcome {
    bool              ok = false;
    ReclaimRangeStats reclaim{};
};

TensorRepackOutcome repack_one_tensor(
        const NativeGgufModel &      gguf,
        const PendingCpuTensor &     pt,
        bool                         reclaim_sources,
        size_t                       ps,
        uint64_t                     evict_reserve_bytes,
        const ShardIntervalIndex &   non_repacked_idx,
        std::vector<uint8_t> &       tmp_read) {
    TensorRepackOutcome out{};
    const uint8_t * src = gguf.tensor_data(*pt.desc);
    if (src) {
        ggml_backend_tensor_set(pt.tensor, src, 0, pt.desc->nbytes);
        if (reclaim_sources && gguf.is_mapped() &&
            !non_repacked_idx.overlaps_non_repacked(*pt.desc, ps)) {
            // Always drop process PTEs via MADV_DONTNEED; re-check live pressure per tensor
            // before firing global OS page-cache eviction (POSIX_FADV_DONTNEED).
            const ZwaanHostMemorySnapshot live_h = zwaan_probe_host_memory();
            const bool evict_now = should_evict_repack_os_cache_during_repack(live_h, evict_reserve_bytes);
            out.reclaim = reclaim_mapped_file_range_detailed(
                src, pt.desc->nbytes,
                gguf.shard_fd(pt.desc->shard_index),
                pt.desc->file_offset, evict_now);
        }
        out.ok = true;
        return out;
    }
    tmp_read.resize(pt.desc->nbytes);
    if (!gguf.read_tensor_bytes(*pt.desc, tmp_read.data(), tmp_read.size())) {
        out.ok = false;
        return out;
    }
    ggml_backend_tensor_set(pt.tensor, tmp_read.data(), 0, pt.desc->nbytes);
    out.ok = true;
    return out;
}

} // namespace

RepackHeadroomPlan plan_cpu_repack_headroom(
        const ZwaanHostMemorySnapshot & hsnap,
        uint64_t                        total_repack_bytes,
        uint64_t                        max_source_bytes,
        int32_t                         requested_workers,
        size_t                          n_candidates,
        bool                            repack_overflow) {
    RepackHeadroomPlan plan{};
    if (n_candidates == 0) {
        plan.skip_reason = RepackSkipReason::NoCandidates;
        return plan;
    }
    if (repack_overflow) {
        plan.skip_reason = RepackSkipReason::SizeOverflow;
        return plan;
    }
    if (hsnap.pressure_level() != ZWAAN_PRESSURE_NORMAL) {
        plan.skip_reason = RepackSkipReason::MemoryPressure;
        return plan;
    }
    const uint64_t eff_avail = static_cast<uint64_t>(hsnap.effective_available_bytes());
    if (eff_avail == 0) {
        plan.skip_reason = RepackSkipReason::AvailUnknown;
        return plan;
    }

    // Dynamic OS + model-scaled headroom (replaces hardcoded 4 GiB constant):
    // OS floor scales with total/cgroup RAM (6%, clamped 256 MiB..2 GiB); model margin adds
    // 6.25% of repacked weight footprint so KV/compute scratch never triggers post-load OOM.
    const uint64_t os_floor = static_cast<uint64_t>(hsnap.dynamic_os_reserve_bytes(0));
    plan.reserve_bytes = std::max<uint64_t>(os_floor, total_repack_bytes / 16u);

    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    if (max_source_bytes > umax - total_repack_bytes ||
        plan.reserve_bytes > umax - (total_repack_bytes + max_source_bytes)) {
        plan.min_free_bytes = umax;
        plan.skip_reason = RepackSkipReason::SizeOverflow;
        return plan;
    }
    const uint64_t min_free_1t = total_repack_bytes + max_source_bytes + plan.reserve_bytes;
    plan.min_free_bytes = min_free_1t;
    if (eff_avail < min_free_1t) {
        plan.skip_reason = RepackSkipReason::InsufficientAvail;
        return plan;
    }

    // Clamp parallel workers so concurrent source mmap/pread staging never blows headroom.
    int32_t max_w = std::max<int32_t>(1, requested_workers);
    if (static_cast<size_t>(max_w) > n_candidates) {
        max_w = static_cast<int32_t>(n_candidates);
    }
    const uint64_t slack_for_src = eff_avail - total_repack_bytes - plan.reserve_bytes;
    if (max_source_bytes > 0) {
        const uint64_t fit_w = slack_for_src / max_source_bytes;
        plan.workers = static_cast<int32_t>(std::max<uint64_t>(1, std::min<uint64_t>(fit_w, static_cast<uint64_t>(max_w))));
    } else {
        plan.workers = max_w;
    }
    plan.allowed = true;
    plan.skip_reason = RepackSkipReason::None;
    return plan;
}

void materialize_cpu_repack_tensors(
        const NativeGgufModel &                                              gguf,
        ModelWeightStore &                                                   weight_store,
        const WeightMaterializeOptions &                                     options,
        const std::vector<PendingCpuTensor> &                                cpu_list,
        std::unordered_set<std::string> &                                    anon_host_names,
        WeightMaterializeStats &                                             stats,
        std::vector<PendingCpuTensor> &                                      out_remaining_cpu,
        std::vector<std::unique_ptr<NativeQ40Binding>> *                     out_native_q40_store,
        std::unordered_map<const ggml_tensor *, q40::CustomQ40MatMulCtx *> * out_native_q40_map,
        std::vector<std::unique_ptr<NativeQ4KBinding>> *                     out_native_q4k_store,
        std::unordered_map<const ggml_tensor *, q4k::CustomQ4KMatMulCtx *> * out_native_q4k_map) {
    out_remaining_cpu = cpu_list;

    const RepackEnvMode mode = parse_repack_env();
    const char * raw_rp_env = std::getenv("ZWAAN_CPU_REPACK");
    const char * req_rp_str = (raw_rp_env && raw_rp_env[0] != '\0') ? raw_rp_env : "off";
    const auto trace_rp = []() {
        const char * e1 = std::getenv("ZWAAN_SPLIT_TIMERS");
        const char * e2 = std::getenv("ZWAAN_REPACK_TRACE");
        return (e1 && std::strcmp(e1, "1") == 0) || (e2 && std::strcmp(e2, "1") == 0);
    };
    struct RepackTraceGuard {
        const WeightMaterializeStats & st;
        const char * req;
        bool emit;
        ~RepackTraceGuard() {
            if (!emit) { return; }
            std::fprintf(stderr,
                "{\"type\":\"repack_runtime\",\"requested_mode\":\"%s\",\"active\":%d,"
                "\"q4k_tensors\":%u,\"q40_tensors\":%u,\"anon_bytes\":%llu,"
                "\"skipped_reason\":\"%s\",\"isa\":\"%s\"}\n",
                req, (st.repack_anon_bytes > 0 ? 1 : 0),
                st.repack_native_q4k_tensors, st.repack_native_q40_tensors,
                static_cast<unsigned long long>(st.repack_anon_bytes),
                repack_skip_reason_name(st.repack_skipped_reason),
                q4k::q4k_simd_backend_name(q4k::select_q4k_simd_backend()));
        }
    } rp_trace_guard{stats, req_rp_str, trace_rp()};
    if (mode == RepackEnvMode::Off) {
        stats.repack_skipped_reason = RepackSkipReason::NotRequested;
        return;
    }
    if (options.offload_routed_experts && options.gpu_device != nullptr) {
        stats.repack_skipped_reason = RepackSkipReason::ExpertsOffloadedGpu;
        return;
    }
    if (mode == RepackEnvMode::Native) {
        if (!out_native_q40_store || !out_native_q40_map) {
            stats.repack_skipped_reason = RepackSkipReason::BuftUnavailable;
            return;
        }
        std::vector<PendingCpuTensor> repack_list;
        std::vector<PendingCpuTensor> std_cpu_list;
        uint64_t total_repack_bytes = 0;
        uint64_t max_source_bytes = 0;
        bool repack_overflow = false;
        const bool can_q4k = (out_native_q4k_store != nullptr && out_native_q4k_map != nullptr);
        for (const auto & pt : cpu_list) {
            if (is_native_q40_candidate(pt) || (can_q4k && is_native_q4k_candidate(pt))) {
                const uint64_t rsz = (pt.tensor->type == GGML_TYPE_Q4_K)
                    ? static_cast<uint64_t>(q4k::q4k_packed_bytes(pt.tensor->ne[0], pt.tensor->ne[1], pt.tensor->ne[2]))
                    : pt.desc->nbytes;
                if (rsz == 0 || rsz > std::numeric_limits<uint64_t>::max() - total_repack_bytes) {
                    repack_overflow = true;
                    break;
                }
                repack_list.push_back(pt);
                total_repack_bytes += rsz;
                max_source_bytes = std::max<uint64_t>(max_source_bytes, pt.desc->nbytes);
            } else {
                std_cpu_list.push_back(pt);
            }
        }
        const ZwaanHostMemorySnapshot hsnap = zwaan_probe_host_memory();
        const RepackHeadroomPlan plan = plan_cpu_repack_headroom(
            hsnap, total_repack_bytes, max_source_bytes,
            default_repack_workers(options.repack_threads),
            repack_list.size(), repack_overflow);
        if (!plan.allowed) {
            stats.repack_skipped_reason = plan.skip_reason;
            return;
        }

        const size_t ps_rp = platform::page_size();
        const q40::Q40SimdBackend simd = q40::select_q40_simd_backend();
        ShardIntervalIndex non_repacked_idx;
        non_repacked_idx.build(std_cpu_list);
        std::vector<std::unique_ptr<NativeQ40Binding>> bindings40(repack_list.size());
        std::vector<std::unique_ptr<NativeQ4KBinding>> bindings4k(repack_list.size());
        std::vector<BufferHandle> handles(repack_list.size());
        std::vector<TensorRepackOutcome> outcomes(repack_list.size());
        std::vector<ggml_tensor *> touched;
        touched.reserve(repack_list.size());

        auto pack_one = [&](size_t i, std::vector<uint8_t> & tmp_read) -> TensorRepackOutcome {
            TensorRepackOutcome out{};
            const PendingCpuTensor & pt = repack_list[i];
            const uint8_t * src = gguf.tensor_data(*pt.desc);
            const uint8_t * raw_ptr = src;
            if (!raw_ptr) {
                tmp_read.resize(pt.desc->nbytes);
                if (!gguf.read_tensor_bytes(*pt.desc, tmp_read.data(), tmp_read.size())) {
                    return out;
                }
                raw_ptr = tmp_read.data();
            }
            if (pt.tensor->type == GGML_TYPE_Q4_K) {
                auto b = std::make_unique<NativeQ4KBinding>();
                const size_t expected_bytes = q4k::q4k_packed_bytes(pt.tensor->ne[0], pt.tensor->ne[1], pt.tensor->ne[2]);
                if (!b->tensor.pack_from_raw(raw_ptr, pt.tensor->ne[0], pt.tensor->ne[1], pt.tensor->ne[2]) ||
                    expected_bytes == 0 || b->tensor.nbytes() != expected_bytes) {
                    return out;
                }
                b->op_ctx = q4k::CustomQ4KMatMulCtx{&b->tensor, simd};
                bindings4k[i] = std::move(b);
            } else {
                auto b = std::make_unique<NativeQ40Binding>();
                if (!b->tensor.pack_from_raw(raw_ptr, pt.tensor->ne[0], pt.tensor->ne[1], pt.tensor->ne[2]) ||
                    b->tensor.nbytes() != pt.desc->nbytes) {
                    return out;
                }
                b->op_ctx = q40::CustomQ40MatMulCtx{&b->tensor, simd, nullptr, 0};
                bindings40[i] = std::move(b);
            }
            if (src && options.reclaim_repacked_sources && gguf.is_mapped() &&
                !non_repacked_idx.overlaps_non_repacked(*pt.desc, ps_rp)) {
                const ZwaanHostMemorySnapshot live_h = zwaan_probe_host_memory();
                const bool evict_now = should_evict_repack_os_cache_during_repack(live_h, plan.reserve_bytes);
                out.reclaim = reclaim_mapped_file_range_detailed(
                    src, pt.desc->nbytes,
                    gguf.shard_fd(pt.desc->shard_index),
                    pt.desc->file_offset, evict_now);
            }
            out.ok = true;
            return out;
        };

        // Pack tensor #0 serially first, then bind all host wrappers serially, matching GGML rollback semantics.
        std::vector<uint8_t> tmp0;
        outcomes[0] = pack_one(0, tmp0);
        bool ok_nat = outcomes[0].ok;
        if (ok_nat) {
            std::atomic<bool> par_ok{true};
            const size_t n_rest = repack_list.size() - 1;
            const size_t n_threads = std::min<size_t>(static_cast<size_t>(std::max<int32_t>(1, plan.workers)), n_rest);
            if (n_threads <= 1) {
                std::vector<uint8_t> tmp;
                for (size_t i = 1; i < repack_list.size(); ++i) {
                    outcomes[i] = pack_one(i, tmp);
                    if (!outcomes[i].ok) { par_ok.store(false, std::memory_order_relaxed); break; }
                }
            } else {
                std::atomic<size_t> next_idx{1};
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (size_t w = 0; w < n_threads; ++w) {
                    workers.emplace_back([&]() {
                        std::vector<uint8_t> tmp;
                        for (;;) {
                            if (!par_ok.load(std::memory_order_relaxed)) { return; }
                            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (i >= repack_list.size()) { return; }
                            outcomes[i] = pack_one(i, tmp);
                            if (!outcomes[i].ok) { par_ok.store(false, std::memory_order_relaxed); return; }
                        }
                    });
                }
                for (auto & t : workers) { t.join(); }
            }
            ok_nat = par_ok.load(std::memory_order_relaxed);
        }

        if (ok_nat) {
            for (size_t i = 0; i < repack_list.size(); ++i) {
                const PendingCpuTensor & pt = repack_list[i];
                void * data_ptr = nullptr;
                size_t data_bytes = 0;
                if (bindings4k[i]) {
                    data_ptr   = bindings4k[i]->tensor.tiles.data();
                    data_bytes = bindings4k[i]->tensor.nbytes();
                } else {
                    data_ptr   = bindings40[i]->tensor.tiles.data();
                    data_bytes = bindings40[i]->tensor.nbytes();
                }
                ggml_backend_buffer_t wbuf = ggml_backend_cpu_buffer_from_ptr(data_ptr, data_bytes);
                if (!wbuf) { ok_nat = false; break; }
                BufferHandle h = weight_store.register_host_weight_wrapper(
                    data_ptr, data_bytes, pt.desc->name, wbuf);
                if (!h.valid()) { ok_nat = false; break; }
                handles[i] = h;
                if (ggml_backend_tensor_alloc(h.buffer, pt.tensor, data_ptr) != GGML_STATUS_SUCCESS) {
                    ok_nat = false;
                    break;
                }
                touched.push_back(pt.tensor);
            }
        }

        uint64_t madv_repack_bytes = 0, fadv_evicted_bytes = 0;
        uint32_t fadv_evicted_tensors = 0, fadv_skipped_tensors = 0;
        for (size_t i = 0; i < outcomes.size(); ++i) {
            if (!outcomes[i].ok) { continue; }
            madv_repack_bytes += outcomes[i].reclaim.madv_requested_bytes;
            fadv_evicted_bytes += outcomes[i].reclaim.fadv_evicted_bytes;
            if (options.reclaim_repacked_sources && gguf.is_mapped() &&
                !non_repacked_idx.overlaps_non_repacked(*repack_list[i].desc, ps_rp)) {
                if (outcomes[i].reclaim.fadv_evicted) { fadv_evicted_tensors++; }
                else { fadv_skipped_tensors++; }
            }
        }
        stats.repack_madv_requested_bytes = madv_repack_bytes;
        stats.repack_fadv_evicted_bytes = fadv_evicted_bytes;
        stats.repack_fadv_evicted_tensors = fadv_evicted_tensors;
        stats.repack_fadv_skipped_tensors = fadv_skipped_tensors;

        if (ok_nat) {
            for (size_t i = 0; i < repack_list.size(); ++i) {
                const PendingCpuTensor & pt = repack_list[i];
                uint64_t rsz = 0;
                if (bindings4k[i]) {
                    rsz = static_cast<uint64_t>(bindings4k[i]->tensor.nbytes());
                    (*out_native_q4k_map)[pt.tensor] = &bindings4k[i]->op_ctx;
                    out_native_q4k_store->push_back(std::move(bindings4k[i]));
                    stats.repack_native_q4k_tensors++;
                } else {
                    rsz = static_cast<uint64_t>(bindings40[i]->tensor.nbytes());
                    (*out_native_q40_map)[pt.tensor] = &bindings40[i]->op_ctx;
                    out_native_q40_store->push_back(std::move(bindings40[i]));
                    stats.repack_native_q40_tensors++;
                }
                anon_host_names.insert(pt.desc->name);
                stats.cpu_copied_tensors++;
                stats.cpu_copied_bytes += rsz;
                stats.repack_anon_bytes += rsz;
            }
            stats.repack_skipped_reason = RepackSkipReason::None;
            stats.repack_source_reclaimed_bytes = madv_repack_bytes;
            stats.host_reclaimed_bytes += madv_repack_bytes;
            out_remaining_cpu = std::move(std_cpu_list);
            return;
        }
        for (ggml_tensor * t : touched) {
            t->buffer = nullptr;
            t->data   = nullptr;
        }
        for (const BufferHandle & h : handles) {
            if (h.valid()) { weight_store.release(h); }
        }
        stats.repack_skipped_reason = RepackSkipReason::MidLoopRollback;
        stats.host_reclaimed_bytes += madv_repack_bytes;
        out_remaining_cpu = cpu_list;
        return;
    }
    if (!probe_cpu_isa_verified().supports_cpu_repack()) {
        stats.repack_skipped_reason = RepackSkipReason::BuftUnavailable;
        return;
    }

    ggml_backend_buffer_type_t repack_buft = find_cpu_repack_buft();
    if (!repack_buft) {
        stats.repack_skipped_reason = RepackSkipReason::BuftUnavailable;
        return;
    }

    std::vector<PendingCpuTensor> repack_list;
    std::vector<PendingCpuTensor> std_cpu_list;
    uint64_t total_repack_bytes = 0;
    uint64_t max_source_bytes = 0;
    bool repack_overflow = false;
    for (const auto & pt : cpu_list) {
        if (is_repack_candidate(pt)) {
            const uint64_t rsz = static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(repack_buft, pt.tensor));
            if (rsz > std::numeric_limits<uint64_t>::max() - total_repack_bytes) {
                repack_overflow = true;
                break;
            }
            repack_list.push_back(pt);
            total_repack_bytes += rsz;
            max_source_bytes = std::max<uint64_t>(max_source_bytes, pt.desc->nbytes);
        } else {
            std_cpu_list.push_back(pt);
        }
    }

    const ZwaanHostMemorySnapshot hsnap = zwaan_probe_host_memory();
    const RepackHeadroomPlan plan = plan_cpu_repack_headroom(
        hsnap, total_repack_bytes, max_source_bytes,
        default_repack_workers(options.repack_threads),
        repack_list.size(), repack_overflow);
    if (!plan.allowed) {
        stats.repack_skipped_reason = plan.skip_reason;
        return;
    }

    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(repack_buft), 32);
    std::vector<std::pair<PendingCpuTensor, size_t>> placements;
    placements.reserve(repack_list.size());
    size_t total_rp = 0;
    bool layout_ok = true;
    for (const auto & pt : repack_list) {
        const size_t sz = ggml_backend_buft_get_alloc_size(repack_buft, pt.tensor);
        const size_t r = total_rp % align;
        const size_t pad = (r == 0) ? 0 : (align - r);
        if (total_rp > std::numeric_limits<size_t>::max() - pad ||
            sz > std::numeric_limits<size_t>::max() - (total_rp + pad)) {
            layout_ok = false;
            break;
        }
        const size_t off = total_rp + pad;
        const size_t end = off + sz;
        const size_t r2 = end % align;
        const size_t pad2 = (r2 == 0) ? 0 : (align - r2);
        if (end > std::numeric_limits<size_t>::max() - pad2) {
            layout_ok = false;
            break;
        }
        placements.emplace_back(pt, off);
        total_rp = end + pad2;
    }

    std::string alloc_err;
    BufferHandle h{};
    if (layout_ok && total_rp > 0) {
        h = weight_store.allocate_weight_buffer(
            BufferClass::ModelWeightHost, repack_buft, total_rp, &alloc_err);
    }
    if (!h.valid()) {
        stats.repack_skipped_reason = (layout_ok && total_rp > 0)
            ? RepackSkipReason::AllocFailed
            : RepackSkipReason::LayoutFailed;
        return;
    }

    uint8_t * rp_base = static_cast<uint8_t *>(h.base);
    const size_t ps_rp = platform::page_size();
    ShardIntervalIndex non_repacked_idx;
    non_repacked_idx.build(std_cpu_list);
    std::vector<ggml_tensor *> touched;
    touched.reserve(placements.size());
    std::vector<TensorRepackOutcome> outcomes(placements.size());
    bool alloc_ok = true;

    // Bind, repack, and reclaim tensor #0 serially first so mid-loop alloc failures on
    // tensor #1+ preserve exact partial-reclaim rollback semantics (zero wasted parallel work).
    if (ggml_backend_tensor_alloc(h.buffer, placements[0].first.tensor, rp_base + placements[0].second) != GGML_STATUS_SUCCESS) {
        alloc_ok = false;
    } else {
        touched.push_back(placements[0].first.tensor);
        std::vector<uint8_t> tmp0;
        outcomes[0] = repack_one_tensor(
            gguf, placements[0].first, options.reclaim_repacked_sources,
            ps_rp, plan.reserve_bytes, non_repacked_idx, tmp0);
    }

    if (alloc_ok) {
        for (size_t i = 1; i < placements.size(); ++i) {
            if (ggml_backend_tensor_alloc(h.buffer, placements[i].first.tensor, rp_base + placements[i].second) != GGML_STATUS_SUCCESS) {
                alloc_ok = false;
                break;
            }
            touched.push_back(placements[i].first.tensor);
        }
    }

    std::atomic<bool> ok_rp{alloc_ok && outcomes[0].ok};
    if (ok_rp.load(std::memory_order_relaxed) && placements.size() > 1) {
        const size_t n_rest = placements.size() - 1;
        const size_t n_threads = std::min<size_t>(static_cast<size_t>(std::max<int32_t>(1, plan.workers)), n_rest);
        if (n_threads <= 1) {
            std::vector<uint8_t> tmp;
            for (size_t i = 1; i < placements.size(); ++i) {
                outcomes[i] = repack_one_tensor(
                    gguf, placements[i].first, options.reclaim_repacked_sources,
                    ps_rp, plan.reserve_bytes, non_repacked_idx, tmp);
                if (!outcomes[i].ok) {
                    ok_rp.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        } else {
            std::atomic<size_t> next_idx{1};
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t w = 0; w < n_threads; ++w) {
                workers.emplace_back([&]() {
                    std::vector<uint8_t> tmp;
                    for (;;) {
                        if (!ok_rp.load(std::memory_order_relaxed)) { return; }
                        const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= placements.size()) { return; }
                        outcomes[i] = repack_one_tensor(
                            gguf, placements[i].first, options.reclaim_repacked_sources,
                            ps_rp, plan.reserve_bytes, non_repacked_idx, tmp);
                        if (!outcomes[i].ok) {
                            ok_rp.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            }
            for (auto & t : workers) { t.join(); }
        }
    }

    uint64_t madv_repack_bytes = 0;
    uint64_t fadv_evicted_bytes = 0;
    uint32_t fadv_evicted_tensors = 0;
    uint32_t fadv_skipped_tensors = 0;
    for (size_t i = 0; i < outcomes.size(); ++i) {
        if (!outcomes[i].ok) { continue; }
        const ReclaimRangeStats & rs = outcomes[i].reclaim;
        madv_repack_bytes += rs.madv_requested_bytes;
        fadv_evicted_bytes += rs.fadv_evicted_bytes;
        if (options.reclaim_repacked_sources && gguf.is_mapped() &&
            !non_repacked_idx.overlaps_non_repacked(*placements[i].first.desc, ps_rp)) {
            if (rs.fadv_evicted) { fadv_evicted_tensors++; }
            else { fadv_skipped_tensors++; }
        }
    }
    stats.repack_madv_requested_bytes = madv_repack_bytes;
    stats.repack_fadv_evicted_bytes = fadv_evicted_bytes;
    stats.repack_fadv_evicted_tensors = fadv_evicted_tensors;
    stats.repack_fadv_skipped_tensors = fadv_skipped_tensors;

    if (ok_rp.load(std::memory_order_relaxed)) {
        for (const auto & [pt, _] : placements) {
            anon_host_names.insert(pt.desc->name);
            const uint64_t rsz = static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(repack_buft, pt.tensor));
            stats.cpu_copied_tensors++;
            stats.cpu_copied_bytes += rsz;
            stats.repack_anon_bytes += rsz;
        }
        stats.repack_skipped_reason = RepackSkipReason::None;
        stats.repack_source_reclaimed_bytes = madv_repack_bytes;
        stats.host_reclaimed_bytes += madv_repack_bytes;
        out_remaining_cpu = std::move(std_cpu_list);
        return;
    }

    // Roll back only the CPU_REPACK buffer and fall back cleanly to zero-copy mmap.
    // Clean source pages reclaimed above remain reloadable on demand from the GGUF file
    // (including for ExpertCache::read_raw_slice).
    for (ggml_tensor * t : touched) {
        t->buffer = nullptr;
        t->data   = nullptr;
    }
    weight_store.release(h);
    stats.repack_skipped_reason = RepackSkipReason::MidLoopRollback;
    stats.host_reclaimed_bytes += madv_repack_bytes;
    out_remaining_cpu = cpu_list;
}

} // namespace zwaan::native
