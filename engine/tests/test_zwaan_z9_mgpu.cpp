// Zwaan Z9.3 Multi-GPU Topology, Transfer Staging, Transactional Allocator & Teardown Verification Suite.
// Real GGML host test runs on single-GPU/CPU; multi-GPU paths execute deterministically through seams.

#include "zwaan_backend_loader.h"
#include "zwaan_mgpu_exec.h"
#include "zwaan_mgpu_topology.h"
#include "zwaan_mgpu_transfer.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

ZwaanBackendCandidate make_cand(
        size_t orig_idx, ZwaanBackendKind kind, const char * pci,
        bool is_uma, bool async, bool events, bool pinned,
        size_t free_mem, size_t total_mem, const char * name = nullptr) {
    ZwaanBackendCandidate c{};
    c.orig_index = orig_idx;
    c.caps.kind = kind;
    c.caps.name = name ? name : zwaan_backend_kind_name(kind);
    c.caps.pci_bus_id = pci ? pci : "";
    c.caps.is_gpu = (kind != ZWAAN_BACKEND_CPU);
    c.caps.is_uma = is_uma;
    c.caps.supports_async = async;
    c.caps.supports_events = events;
    c.caps.supports_pinned_host = pinned;
    c.caps.has_async_p3_dma = (kind == ZWAAN_BACKEND_CUDA && !is_uma && async && events);
    c.caps.has_custom_s1_kernels = c.caps.has_async_p3_dma;
    c.caps.free_mem = free_mem;
    c.caps.total_mem = total_mem;
    return c;
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<uint8_t>((seed * 37u + i * 17u + (i >> 4)) & 0xFFu);
    }
    return v;
}

MgpuDeviceInfo make_gpu_info(uint32_t id, bool events = true, bool pinned = true, bool uma = false, const char * name = nullptr) {
    MgpuDeviceInfo d{};
    d.device_id = id;
    d.caps.is_gpu = true;
    if (name) { d.caps.name = name; }
    d.is_uma = uma;
    d.supports_events = events;
    d.supports_pinned_host = pinned;
    return d;
}

MgpuTensorView make_mock_view(uint32_t id, uintptr_t stream_tag, void * data, size_t nbytes) {
    return MgpuTensorView{id, reinterpret_cast<ggml_backend_t>(stream_tag), nullptr, nullptr, data, 0, nbytes};
}

struct MockEvent {
    uint64_t id = 0;
    uint32_t device_id = 0;
    bool pending = false;
    bool freed = false;
};

struct MockTransferState {
    uint64_t next_ev_id = 1;
    int32_t fail_pinned_after = -1; // >= 0 fails alloc_host_pinned once pinned_allocs reaches value
    int32_t fail_d2h_at_call = -1;
    int32_t fail_h2d_at_call = -1;
    bool fail_p2p = false;
    int32_t cancel_on_h2d_call = -1;
    std::atomic<bool> * cancel_flag = nullptr;

    int32_t pinned_allocs = 0;
    int32_t pinned_live = 0;
    int32_t pageable_allocs = 0;
    int32_t pageable_live = 0;
    int32_t events_live = 0;
    int32_t d2h_calls = 0;
    int32_t h2d_calls = 0;
    int32_t p2p_calls = 0;
    bool freed_buf_with_pending_ev = false;
    bool freed_pending_ev = false;

    std::vector<MockEvent *> all_events;
    std::vector<std::string> trace;

    ~MockTransferState() {
        for (MockEvent * ev : all_events) { delete ev; }
    }

    bool any_pending_event() const {
        for (const MockEvent * ev : all_events) {
            if (!ev->freed && ev->pending) { return true; }
        }
        return false;
    }

    static bool alloc_pinned(void * ctx, ggml_backend_dev_t, uint32_t, size_t size_bytes, MgpuHostBuffer * out) {
        auto * st = static_cast<MockTransferState *>(ctx);
        if (st->fail_pinned_after >= 0 && st->pinned_allocs >= st->fail_pinned_after) {
            return false;
        }
        void * p = std::malloc(size_bytes);
        if (!p) { return false; }
        st->pinned_allocs += 1;
        st->pinned_live += 1;
        out->ptr = p;
        out->size_bytes = size_bytes;
        out->is_pinned = true;
        out->backing = p;
        return true;
    }

    static void free_pinned(void * ctx, MgpuHostBuffer * buf) {
        auto * st = static_cast<MockTransferState *>(ctx);
        if (st->any_pending_event()) { st->freed_buf_with_pending_ev = true; }
        if (buf && buf->ptr) {
            std::free(buf->ptr);
            st->pinned_live -= 1;
            *buf = {};
        }
    }

    static bool alloc_pageable(void * ctx, size_t size_bytes, size_t, MgpuHostBuffer * out) {
        auto * st = static_cast<MockTransferState *>(ctx);
        void * p = std::malloc(size_bytes);
        if (!p) { return false; }
        st->pageable_allocs += 1;
        st->pageable_live += 1;
        out->ptr = p;
        out->size_bytes = size_bytes;
        out->is_pinned = false;
        out->backing = nullptr;
        return true;
    }

    static void free_pageable(void * ctx, MgpuHostBuffer * buf) {
        auto * st = static_cast<MockTransferState *>(ctx);
        if (st->any_pending_event()) { st->freed_buf_with_pending_ev = true; }
        if (buf && buf->ptr) {
            std::free(buf->ptr);
            st->pageable_live -= 1;
            *buf = {};
        }
    }

    static MgpuEventHandle event_new(void * ctx, ggml_backend_dev_t, uint32_t device_id) {
        auto * st = static_cast<MockTransferState *>(ctx);
        auto * ev = new MockEvent{st->next_ev_id++, device_id, false, false};
        st->all_events.push_back(ev);
        st->events_live += 1;
        return ev;
    }

    static void event_free(void * ctx, MgpuEventHandle handle) {
        auto * st = static_cast<MockTransferState *>(ctx);
        auto * ev = static_cast<MockEvent *>(handle);
        if (!ev) { return; }
        if (ev->pending) { st->freed_pending_ev = true; }
        if (!ev->freed) {
            ev->freed = true;
            st->events_live -= 1;
        }
    }

    static bool event_record(void * ctx, MgpuEventHandle handle, ggml_backend_t, uint32_t device_id) {
        auto * st = static_cast<MockTransferState *>(ctx);
        auto * ev = static_cast<MockEvent *>(handle);
        if (!ev) { return false; }
        ev->pending = true;
        st->trace.push_back("record:dev" + std::to_string(device_id));
        return true;
    }

    static bool event_wait(void * ctx, ggml_backend_t, uint32_t device_id, MgpuEventHandle handle) {
        auto * st = static_cast<MockTransferState *>(ctx);
        auto * ev = static_cast<MockEvent *>(handle);
        if (!ev) { return false; }
        st->trace.push_back("wait:dev" + std::to_string(device_id) + ":ev" + std::to_string(ev->id));
        return true;
    }

    static bool event_sync(void * ctx, MgpuEventHandle handle) {
        auto * st = static_cast<MockTransferState *>(ctx);
        auto * ev = static_cast<MockEvent *>(handle);
        if (!ev) { return false; }
        ev->pending = false;
        st->trace.push_back("sync:ev" + std::to_string(ev->id));
        return true;
    }

    static bool copy_p2p(void * ctx, const MgpuTensorView & src, const MgpuTensorView & dst, size_t rel, size_t nbytes) {
        auto * st = static_cast<MockTransferState *>(ctx);
        st->p2p_calls += 1;
        st->trace.push_back("p2p:" + std::to_string(src.device_id) + "->" + std::to_string(dst.device_id));
        if (st->fail_p2p) { return false; }
        if (!src.mock_data || !dst.mock_data) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst.mock_data) + dst.offset + rel,
                    static_cast<const uint8_t *>(src.mock_data) + src.offset + rel, nbytes);
        return true;
    }

    static bool copy_d2h(void * ctx, const MgpuTensorView & src, size_t rel, void * host_dst, size_t nbytes, bool) {
        auto * st = static_cast<MockTransferState *>(ctx);
        const int32_t idx = st->d2h_calls++;
        st->trace.push_back("d2h:dev" + std::to_string(src.device_id) + ":off" + std::to_string(rel));
        if (st->fail_d2h_at_call >= 0 && idx == st->fail_d2h_at_call) { return false; }
        std::memcpy(host_dst, static_cast<const uint8_t *>(src.mock_data) + src.offset + rel, nbytes);
        return true;
    }

    static bool copy_h2d(void * ctx, const void * host_src, const MgpuTensorView & dst, size_t rel, size_t nbytes, bool) {
        auto * st = static_cast<MockTransferState *>(ctx);
        const int32_t idx = st->h2d_calls++;
        st->trace.push_back("h2d:dev" + std::to_string(dst.device_id) + ":off" + std::to_string(rel));
        if (st->fail_h2d_at_call >= 0 && idx == st->fail_h2d_at_call) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst.mock_data) + dst.offset + rel, host_src, nbytes);
        if (st->cancel_on_h2d_call >= 0 && idx == st->cancel_on_h2d_call && st->cancel_flag) {
            st->cancel_flag->store(true, std::memory_order_release);
        }
        return true;
    }

    static bool sync_be(void * ctx, ggml_backend_t, uint32_t device_id) {
        auto * st = static_cast<MockTransferState *>(ctx);
        st->trace.push_back("sync_be:dev" + std::to_string(device_id));
        return true;
    }

    MgpuTransferOps make_ops() {
        MgpuTransferOps o{};
        o.ctx = this;
        o.alloc_host_pinned = alloc_pinned;
        o.free_host_pinned = free_pinned;
        o.alloc_host_pageable = alloc_pageable;
        o.free_host_pageable = free_pageable;
        o.event_new = event_new;
        o.event_free = event_free;
        o.event_record = event_record;
        o.event_wait = event_wait;
        o.event_sync = event_sync;
        o.copy_p2p_async = copy_p2p;
        o.copy_d2h_async = copy_d2h;
        o.copy_h2d_async = copy_h2d;
        o.sync_backend = sync_be;
        return o;
    }
};

struct MockAllocState {
    int32_t fail_device_id = -1;
    uint64_t next_token = 1;
    int32_t live_count = 0;
    int32_t free_count = 0;

    static bool alloc_fn(
            void * ctx, uint32_t device_id, ggml_backend_buffer_type_t, uint64_t size_bytes,
            BufferClass, ggml_backend_buffer_t * out_buf, void ** out_token, uint64_t * out_actual) {
        auto * st = static_cast<MockAllocState *>(ctx);
        if (st->fail_device_id >= 0 && static_cast<uint32_t>(st->fail_device_id) == device_id) {
            return false;
        }
        *out_buf = nullptr;
        *out_token = reinterpret_cast<void *>(static_cast<uintptr_t>(st->next_token++));
        *out_actual = size_bytes;
        st->live_count += 1;
        return true;
    }

    static void free_fn(void * ctx, uint32_t, ggml_backend_buffer_t, void *, uint64_t) {
        auto * st = static_cast<MockAllocState *>(ctx);
        st->live_count -= 1;
        st->free_count += 1;
    }

    MgpuAllocOps make_ops() {
        return MgpuAllocOps{this, alloc_fn, free_fn};
    }
};

struct MockBundleState {
    int32_t fail_gpu_id = -1;
    uintptr_t next_be = 0x1000;
    int32_t live_backends = 0;
    int32_t sched_live = 0;
    int32_t sched_freed = 0;
    std::vector<ggml_backend_t> sched_order;
    std::vector<std::string> steps;
    MgpuBackendBundle * bundle_ptr = nullptr;
    bool cancelled_at_drain = false;

    static ggml_backend_t init_be(void * ctx, ggml_backend_dev_t, uint32_t dev_id, bool is_cpu) {
        auto * st = static_cast<MockBundleState *>(ctx);
        if (!is_cpu && st->fail_gpu_id >= 0 && static_cast<uint32_t>(st->fail_gpu_id) == dev_id) {
            return nullptr;
        }
        auto be = reinterpret_cast<ggml_backend_t>(st->next_be);
        st->next_be += 0x10;
        st->live_backends += 1;
        return be;
    }
    static void free_be(void * ctx, ggml_backend_t, uint32_t, bool) {
        static_cast<MockBundleState *>(ctx)->live_backends -= 1;
    }
    static ggml_backend_sched_t sched_new(void * ctx, ggml_backend_t * bes, int n, size_t) {
        auto * st = static_cast<MockBundleState *>(ctx);
        st->sched_order.assign(bes, bes + n);
        st->sched_live += 1;
        return reinterpret_cast<ggml_backend_sched_t>(static_cast<uintptr_t>(0xBEEF));
    }
    static void sched_free(void * ctx, ggml_backend_sched_t) {
        auto * st = static_cast<MockBundleState *>(ctx);
        st->sched_live -= 1;
        st->sched_freed += 1;
    }
    static void drain_fn(void * ctx) {
        auto * st = static_cast<MockBundleState *>(ctx);
        st->cancelled_at_drain = st->bundle_ptr && st->bundle_ptr->is_cancelled();
    }
    static void step_fn(void * ctx, const char * step) {
        static_cast<MockBundleState *>(ctx)->steps.emplace_back(step);
    }

    MgpuBundleOps make_ops() {
        MgpuBundleOps o{};
        o.ctx = this;
        o.init_backend = init_be;
        o.free_backend = free_be;
        o.sched_new = sched_new;
        o.sched_free = sched_free;
        o.drain_events = drain_fn;
        o.on_teardown_step = step_fn;
        return o;
    }
};

void test_real_ggml_host() {
    ensure_ggml_backends_loaded();
    const uint64_t reserve = 64ull << 20;
    const auto devices = enumerate_mgpu_devices(reserve);

    // Ensure canonical PCI bus IDs are unique across returned devices.
    std::unordered_set<std::string> seen_pci;
    for (const auto & d : devices) {
        if (!d.pci_bus_id.empty()) {
            CHECK(seen_pci.insert(d.pci_bus_id).second);
        }
        CHECK(d.local_reserve_bytes == reserve);
    }
    // Single-GPU (or CPU-only) host must take the single-GPU fast path.
    CHECK(is_single_gpu_fast_path(devices));

    // Real staging ring fallback / allocation test + CPU buffer allocator test.
    MgpuDeviceInfo host_dev{};
    host_dev.device_id = 0;
    host_dev.free_mem = 16ull << 20;
    host_dev.total_mem = 16ull << 20;
    MgpuDeviceInfo ring_dev = devices.empty() ? host_dev : devices[0];

    MgpuTransferOps real_ops = make_ggml_mgpu_transfer_ops();
    MgpuStagingRing ring;
    MgpuError rerr = ring.init(ring_dev, real_ops, 2, 4096, nullptr);
    CHECK(rerr.ok());
    CHECK(ring.initialized());
    CHECK(ring.slot_count() == 2);
    CHECK(ring.slot_bytes() == 4096);
    CHECK(ring.slot(0).buf.ptr != nullptr);
    CHECK(ring.slot(1).buf.ptr != nullptr);
    ring.destroy(nullptr);
    CHECK(!ring.initialized());
    CHECK(ring.pending_event_count() == 0);

    // Real GGML allocator test on CPU (and GPU if available).
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    CHECK(cpu_buft != nullptr);
    MgpuMultiDeviceAllocator cpu_alloc({host_dev}, make_ggml_mgpu_alloc_ops());
    MgpuDeviceAllocation h{};
    MgpuError aerr = cpu_alloc.allocate({0, BufferClass::TempExecHost, cpu_buft, 1024, "cpu_tmp"}, &h);
    CHECK(aerr.ok());
    CHECK(h.valid());
    MgpuDeviceMemAccounting acct{};
    CHECK(cpu_alloc.accounting(0, &acct));
    CHECK(acct.live_bytes >= 1024);
    CHECK(cpu_alloc.release(h).ok());
    CHECK(cpu_alloc.accounting(0, &acct));
    CHECK(acct.live_bytes == 0);

    if (!devices.empty()) {
        MgpuBackendBundle bundle;
        MgpuError berr = bundle.init(devices, /*include_cpu=*/true);
        CHECK(berr.ok());
        CHECK(bundle.single_gpu_passthrough());
        CHECK(bundle.gpu_count() == 1);
        CHECK(bundle.total_backend_count() == 2);
        CHECK(bundle.scheduler() != nullptr);
        CHECK(bundle.cpu_backend() != nullptr);
        CHECK(bundle.backend_for_device(devices[0].device_id) == bundle.ordered_backends()[0]);
        CHECK(bundle.cpu_backend() == bundle.ordered_backends()[1]);
        bundle.teardown();
        CHECK(bundle.scheduler() == nullptr);
        CHECK(bundle.total_backend_count() == 0);

        // Real GPU buffer alloc/release check (if usable budget permits).
        if (devices[0].usable_bytes() >= 4096 && devices[0].dev != nullptr) {
            ggml_backend_buffer_type_t gbuft = ggml_backend_dev_buffer_type(devices[0].dev);
            MgpuMultiDeviceAllocator galloc(devices, make_ggml_mgpu_alloc_ops());
            MgpuDeviceAllocation gh{};
            CHECK(galloc.allocate({devices[0].device_id, BufferClass::TempExecGpu, gbuft, 1024, "gpu_tmp"}, &gh).ok());
            CHECK(gh.valid());
            CHECK(galloc.release(gh).ok());
            MgpuDeviceMemAccounting gacct{};
            CHECK(galloc.accounting(devices[0].device_id, &gacct));
            CHECK(gacct.live_bytes == 0);
        }
    }
}

void test_topology_dedup_2_and_4_gpu() {
    // 2-GPU with duplicate CUDA + Vulkan views (different PCI string formatting).
    const std::vector<ZwaanBackendCandidate> c2 = {
        make_cand(0, ZWAAN_BACKEND_VULKAN, "01:00.0", false, true, false, false, 3000, 4000),
        make_cand(1, ZWAAN_BACKEND_CUDA, "00000000:01:00.0", false, true, true, true, 3000, 4000),
        make_cand(2, ZWAAN_BACKEND_CPU, "", false, false, false, false, 16000, 32000),
        make_cand(3, ZWAAN_BACKEND_CUDA, "0000:02:00.0", false, true, true, true, 6000, 8000),
        make_cand(4, ZWAAN_BACKEND_VULKAN, "02:00.0", false, true, false, false, 6000, 8000),
    };
    const auto d2 = build_mgpu_devices_from_candidates(c2, {}, 512);
    CHECK(d2.size() == 2);
    CHECK(!is_single_gpu_fast_path(d2));
    CHECK(d2[0].caps.kind == ZWAAN_BACKEND_CUDA && d2[0].pci_bus_id == "0000:02:00.0");
    CHECK(d2[1].caps.kind == ZWAAN_BACKEND_CUDA && d2[1].pci_bus_id == "0000:01:00.0");
    CHECK(d2[0].usable_bytes() == 5488);
    CHECK(d2[1].usable_bytes() == 2488);

    // 4-GPU with duplicates and reserve > free_mem saturation.
    const std::vector<ZwaanBackendCandidate> c4 = {
        make_cand(0, ZWAAN_BACKEND_CUDA, "0000:04:00.0", false, true, true, true, 200, 4000),
        make_cand(1, ZWAAN_BACKEND_VULKAN, "04:00.0", false, false, false, false, 200, 4000),
        make_cand(2, ZWAAN_BACKEND_CUDA, "0000:01:00.0", false, true, true, true, 8000, 8000),
        make_cand(3, ZWAAN_BACKEND_CUDA, "0000:02:00.0", false, true, true, true, 4000, 8000),
        make_cand(4, ZWAAN_BACKEND_VULKAN, "0000:05:00.0", true, true, false, true, 16000, 16000),
    };
    const auto d4 = build_mgpu_devices_from_candidates(c4, {}, 1000);
    CHECK(d4.size() == 4);
    CHECK(!is_single_gpu_fast_path(d4));
    CHECK(d4[0].pci_bus_id == "0000:01:00.0" && d4[0].device_id == 0);
    CHECK(d4[1].pci_bus_id == "0000:02:00.0" && d4[1].device_id == 1);
    CHECK(d4[2].pci_bus_id == "0000:04:00.0" && d4[2].usable_bytes() == 0);
    CHECK(d4[3].is_uma && !d4[3].supports_pinned_host && d4[3].device_id == 3);
}

bool probe_always_false(const MgpuDeviceInfo &, const MgpuDeviceInfo &, void * ctx) {
    if (ctx) { *static_cast<int *>(ctx) += 1; }
    return false;
}

bool probe_only_0_to_1(const MgpuDeviceInfo & src, const MgpuDeviceInfo & dst, void * ctx) {
    if (ctx) { *static_cast<int *>(ctx) += 1; }
    return src.device_id == 0 && dst.device_id == 1;
}

void test_p2p_never_inferred_from_name() {
    MgpuDeviceInfo h0{};
    h0.device_id = 0; h0.caps.is_gpu = true; h0.caps.name = "NVLink H100"; h0.supports_pinned_host = true;
    MgpuDeviceInfo h1{};
    h1.device_id = 1; h1.caps.is_gpu = true; h1.caps.name = "NVLink H100"; h1.supports_pinned_host = true;
    MgpuDeviceInfo uma{};
    uma.device_id = 2; uma.caps.is_gpu = true; uma.is_uma = true; uma.supports_pinned_host = false;

    int probe_calls = 0;
    const auto m_null = build_peer_matrix({h0, h1, uma}, nullptr, nullptr);
    CHECK(m_null.capability(0, 1) == MgpuPeerCapability::HostPinnedStaged);
    CHECK(m_null.capability(0, 0) == MgpuPeerCapability::Unavailable);
    CHECK(m_null.capability(0, 2) == MgpuPeerCapability::HostPageableStaged);
    CHECK(m_null.capability(0, 99) == MgpuPeerCapability::Unavailable);

    const auto m_false = build_peer_matrix({h0, h1}, probe_always_false, &probe_calls);
    CHECK(probe_calls == 2); // diagonal never probed
    CHECK(m_false.capability(0, 1) == MgpuPeerCapability::HostPinnedStaged);
    CHECK(m_false.capability(1, 0) == MgpuPeerCapability::HostPinnedStaged);

    probe_calls = 0;
    const auto m_dir = build_peer_matrix({h0, h1}, probe_only_0_to_1, &probe_calls);
    CHECK(m_dir.has_direct_p2p(0, 1));
    CHECK(!m_dir.has_direct_p2p(1, 0));
    CHECK(m_dir.capability(1, 0) == MgpuPeerCapability::HostPinnedStaged);
}

void test_direct_p2p_async_event_ordering() {
    const auto d0 = make_gpu_info(0), d1 = make_gpu_info(1);
    const auto matrix = build_peer_matrix({d0, d1}, probe_only_0_to_1, nullptr);
    MockTransferState st;
    MgpuTransferEngine engine(st.make_ops());
    const auto src_buf = make_pattern(512, 11);
    std::vector<uint8_t> dst_buf(512, 0);
    auto src = make_mock_view(0, 0x1, const_cast<uint8_t *>(src_buf.data()), 512);
    auto dst = make_mock_view(1, 0x2, dst_buf.data(), 512);
    MgpuTransferMode mode = MgpuTransferMode::PageableHostSyncFallback;
    CHECK(engine.transfer(d0, d1, src, dst, matrix, {}, &mode).ok());
    CHECK(mode == MgpuTransferMode::DirectP2pAsync && src_buf == dst_buf);
    CHECK(engine.telemetry().p2p_bytes == 512 && engine.pending_p2p_event_count() == 2);
    // Exact chain: src_compute_done (record dev0 -> wait dev1) -> copy -> dst_compute_wait (record dev1 -> wait dev1).
    CHECK(st.trace.size() == 5);
    if (st.trace.size() == 5) {
        CHECK(st.trace[0] == "record:dev0" && st.trace[1] == "wait:dev1:ev1");
        CHECK(st.trace[2] == "p2p:0->1");
        CHECK(st.trace[3] == "record:dev1" && st.trace[4] == "wait:dev1:ev2");
    }
    engine.drain();
    CHECK(engine.pending_p2p_event_count() == 0 && st.events_live == 0 && !st.freed_pending_ev);
}

void test_pinned_double_buffered_overlap() {
    const auto d0 = make_gpu_info(0), d1 = make_gpu_info(1);
    const auto matrix = build_peer_matrix({d0, d1}, probe_always_false, nullptr);
    MockTransferState st;
    MgpuTransferEngine engine(st.make_ops());
    const auto src_buf = make_pattern(1100, 29); // 5 chunks of 256 (tail 76)
    std::vector<uint8_t> dst_buf(1100, 0);
    MgpuTransferOptions opts{}; opts.chunk_bytes = 256; opts.staging_slots = 2;
    MgpuTransferMode mode = MgpuTransferMode::DirectP2pAsync;
    CHECK(engine.transfer(d0, d1, make_mock_view(0, 0x1, const_cast<uint8_t *>(src_buf.data()), 1100),
                          make_mock_view(1, 0x2, dst_buf.data(), 1100), matrix, opts, &mode).ok());
    CHECK(mode == MgpuTransferMode::PinnedHostDoubleBuffered && src_buf == dst_buf);
    CHECK(engine.telemetry().overlapped_chunks == 4 && engine.telemetry().pinned_staged_bytes == 1100);
    CHECK(st.pinned_live == 0 && st.pageable_live == 0 && st.events_live == 0);
    CHECK(!st.freed_buf_with_pending_ev && !st.freed_pending_ev);
}

void test_pinned_alloc_failure_pageable_fallback() {
    const auto d0 = make_gpu_info(0), d1 = make_gpu_info(1);
    const auto matrix = build_peer_matrix({d0, d1}, probe_always_false, nullptr);
    // Fail on slot 1: partial pinned allocation must free slot 0 cleanly before pageable fallback.
    MockTransferState st;
    st.fail_pinned_after = 1;
    MgpuTransferEngine engine(st.make_ops());
    const auto src_buf = make_pattern(1024, 53);
    std::vector<uint8_t> dst_buf(1024, 0);
    MgpuTransferOptions opts{}; opts.chunk_bytes = 256;
    MgpuTransferMode mode = MgpuTransferMode::DirectP2pAsync;
    CHECK(engine.transfer(d0, d1, make_mock_view(0, 0x1, const_cast<uint8_t *>(src_buf.data()), 1024),
                          make_mock_view(1, 0x2, dst_buf.data(), 1024), matrix, opts, &mode).ok());
    CHECK(mode == MgpuTransferMode::PageableHostSyncFallback && src_buf == dst_buf);
    CHECK(engine.telemetry().sync_fallbacks >= 1 && engine.telemetry().pageable_staged_bytes == 1024);
    CHECK(st.pinned_live == 0 && st.pageable_live == 0 && st.events_live == 0);
}

void test_mid_transfer_cancellation_and_failures() {
    const auto d1 = make_gpu_info(1), d2 = make_gpu_info(2);
    const auto matrix = build_peer_matrix({d1, d2}, probe_always_false, nullptr);
    const auto src_buf = make_pattern(1024, 71);
    std::vector<uint8_t> dst_buf(1024, 0);
    const auto src = make_mock_view(1, 0x1, const_cast<uint8_t *>(src_buf.data()), 1024);
    const auto dst = make_mock_view(2, 0x2, dst_buf.data(), 1024);

    // Mid-transfer cancel after chunk 1 H2D while events remain pending.
    {
        std::atomic<bool> cancel{false};
        MockTransferState st;
        st.cancel_on_h2d_call = 1;
        st.cancel_flag = &cancel;
        MgpuTransferEngine engine(st.make_ops());
        MgpuTransferOptions opts{}; opts.chunk_bytes = 256; opts.cancel_flag = &cancel;
        MgpuError err = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(err.status == MgpuStatus::Cancelled);
        CHECK(engine.telemetry().cancelled_transfers == 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0);
        CHECK(!st.freed_buf_with_pending_ev && !st.freed_pending_ev);
    }

    // Pre-start cancel performs zero allocations.
    {
        std::atomic<bool> cancel{true};
        MockTransferState st;
        MgpuTransferEngine engine(st.make_ops());
        MgpuTransferOptions opts{}; opts.chunk_bytes = 256; opts.cancel_flag = &cancel;
        CHECK(engine.transfer(d1, d2, src, dst, matrix, opts).status == MgpuStatus::Cancelled);
        CHECK(st.pinned_allocs == 0 && st.pageable_allocs == 0);
    }

    // Exact device-aware D2H and H2D failure propagation.
    {
        MockTransferState st;
        st.fail_d2h_at_call = 2;
        MgpuTransferEngine engine(st.make_ops());
        MgpuTransferOptions opts{}; opts.chunk_bytes = 256;
        MgpuError err = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(err.status == MgpuStatus::TransferFailed);
        CHECK(err.device_id == 1 && err.peer_device_id == 2);
        CHECK(st.pinned_live == 0 && st.events_live == 0 && !st.freed_buf_with_pending_ev);
    }
    {
        MockTransferState st;
        st.fail_h2d_at_call = 1;
        MgpuTransferEngine engine(st.make_ops());
        MgpuTransferOptions opts{}; opts.chunk_bytes = 256;
        MgpuError err = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(err.status == MgpuStatus::TransferFailed);
        CHECK(err.device_id == 2 && err.peer_device_id == 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0 && !st.freed_buf_with_pending_ev);
    }
    // P2P failure, peer unavailable, and invalid args.
    {
        MgpuDeviceInfo p0{}; p0.device_id = 0; p0.caps.is_gpu = true; p0.supports_events = true;
        MgpuDeviceInfo p1{}; p1.device_id = 1; p1.caps.is_gpu = true; p1.supports_events = true;
        const auto pmat = build_peer_matrix({p0, p1}, probe_only_0_to_1, nullptr);
        MockTransferState st;
        st.fail_p2p = true;
        MgpuTransferEngine engine(st.make_ops());
        MgpuTensorView ps{0, reinterpret_cast<ggml_backend_t>(0x1), nullptr, nullptr, const_cast<uint8_t *>(src_buf.data()), 0, 256};
        MgpuTensorView pd{1, reinterpret_cast<ggml_backend_t>(0x2), nullptr, nullptr, dst_buf.data(), 0, 256};
        MgpuError err = engine.transfer(p0, p1, ps, pd, pmat);
        CHECK(err.status == MgpuStatus::TransferFailed && err.device_id == 0 && err.peer_device_id == 1);
        engine.drain();
        CHECK(st.events_live == 0);
        CHECK(engine.transfer(d1, p0, src, pd, matrix).status == MgpuStatus::InvalidArgument);
        CHECK(engine.transfer(p0, p1, ps, pd, matrix).status == MgpuStatus::PeerUnavailable);
        CHECK(engine.transfer(d1, d1, src, src, matrix).status == MgpuStatus::InvalidArgument);
    }
}

void test_allocator_budget_rollback_and_generations() {
    std::vector<MgpuDeviceInfo> devs(4);
    for (uint32_t i = 0; i < 4; ++i) {
        devs[i].device_id = i;
        devs[i].total_mem = 2048;
        devs[i].free_mem = (i == 3) ? 768 : 1280;
        devs[i].local_reserve_bytes = 256; // usable: [1024, 1024, 1024, 512]
    }
    MockAllocState st;
    MgpuMultiDeviceAllocator alloc(devs, st.make_ops());

    // Strict per-device VRAM budget: 1536 fits in combined VRAM but NOT on GPU 0.
    MgpuDeviceAllocation big{};
    MgpuError oom = alloc.allocate({0, BufferClass::ModelWeightGpu, nullptr, 1536, "too_big"}, &big);
    CHECK(oom.status == MgpuStatus::OutOfMemory && oom.device_id == 0);
    CHECK(st.live_count == 0);

    // Transactional 4-GPU batch rollback on budget OOM at device 3.
    std::vector<MgpuDeviceAllocation> batch_out;
    const std::vector<MgpuAllocSpec> specs = {
        {0, BufferClass::ModelWeightGpu, nullptr, 512, "g0"},
        {1, BufferClass::ModelWeightGpu, nullptr, 512, "g1"},
        {2, BufferClass::ModelWeightGpu, nullptr, 512, "g2"},
        {3, BufferClass::ModelWeightGpu, nullptr, 768, "g3_oom"},
    };
    MgpuError berr = alloc.allocate_batch(specs, batch_out);
    CHECK(berr.status == MgpuStatus::OutOfMemory && berr.device_id == 3);
    CHECK(batch_out.empty());
    CHECK(alloc.total_rollbacks() == 1);
    CHECK(st.live_count == 0);
    for (uint32_t i = 0; i < 4; ++i) {
        MgpuDeviceMemAccounting a{};
        CHECK(alloc.accounting(i, &a));
        CHECK(a.live_bytes == 0 && a.live_allocations == 0);
    }

    // Rollback on backend alloc failure even when within usable budget.
    st.fail_device_id = 3;
    const std::vector<MgpuAllocSpec> specs2 = {
        {0, BufferClass::TempExecGpu, nullptr, 256, "g0"},
        {1, BufferClass::TempExecGpu, nullptr, 256, "g1"},
        {2, BufferClass::TempExecGpu, nullptr, 256, "g2"},
        {3, BufferClass::TempExecGpu, nullptr, 256, "g3_backend_fail"},
    };
    CHECK(alloc.allocate_batch(specs2, batch_out).status == MgpuStatus::OutOfMemory);
    CHECK(alloc.total_rollbacks() == 2 && st.live_count == 0);
    st.fail_device_id = -1;

    // Stale generation, wrong device, and double-free rejection.
    MgpuDeviceAllocation h{};
    CHECK(alloc.allocate({0, BufferClass::TempExecGpu, nullptr, 256, "gen"}, &h).ok());
    MgpuDeviceAllocation stale = h;
    stale.generation = h.generation + 1;
    CHECK(alloc.release(stale).status == MgpuStatus::InvalidArgument);
    CHECK(alloc.total_rejected_stale_handles() == 1);
    MgpuDeviceAllocation wrong_dev = h;
    wrong_dev.device_id = 1;
    CHECK(alloc.release(wrong_dev).status == MgpuStatus::InvalidArgument);
    CHECK(alloc.total_rejected_stale_handles() == 2);
    CHECK(alloc.live_allocation_count() == 1);

    CHECK(alloc.release(h).ok());
    CHECK(alloc.live_allocation_count() == 0);
    CHECK(alloc.release(h).status == MgpuStatus::InvalidArgument);
    CHECK(alloc.total_rejected_double_frees() == 1);
    CHECK(st.live_count == 0);
}

void test_safe_unload_teardown_ordering() {
    std::vector<MgpuDeviceInfo> gpus(3);
    for (uint32_t i = 0; i < 3; ++i) { gpus[i].device_id = i; }

    MockBundleState st;
    MgpuBackendBundle bundle;
    st.bundle_ptr = &bundle;
    CHECK(bundle.init(gpus, /*include_cpu=*/true, GGML_DEFAULT_GRAPH_SIZE, st.make_ops()).ok());
    CHECK(!bundle.single_gpu_passthrough());
    CHECK(bundle.gpu_count() == 3 && bundle.total_backend_count() == 4);
    CHECK(st.sched_order.size() == 4);
    CHECK(st.sched_order[0] == bundle.backend_for_device(0));
    CHECK(st.sched_order[1] == bundle.backend_for_device(1));
    CHECK(st.sched_order[2] == bundle.backend_for_device(2));
    CHECK(st.sched_order[3] == bundle.cpu_backend());

    bundle.teardown();
    const std::vector<std::string> expected = {
        "cancel", "drain_events", "free_compute_buffers",
        "free_weight_buffers", "free_sched", "free_backends",
    };
    CHECK(st.steps == expected);
    CHECK(st.cancelled_at_drain);
    CHECK(st.live_backends == 0 && st.sched_live == 0 && st.sched_freed == 1);

    // Idempotent second teardown emits nothing and stays clean.
    const size_t n_steps = st.steps.size();
    bundle.teardown();
    CHECK(st.steps.size() == n_steps);

    // Partial init failure frees already initialized backends cleanly.
    MockBundleState st_fail;
    st_fail.fail_gpu_id = 2;
    MgpuBackendBundle b_fail;
    MgpuError err = b_fail.init(gpus, true, GGML_DEFAULT_GRAPH_SIZE, st_fail.make_ops());
    CHECK(err.status == MgpuStatus::DeviceUnavailable && err.device_id == 2);
    CHECK(st_fail.live_backends == 0 && st_fail.sched_live == 0);
}

bool mock_sync_be_fail(void *, ggml_backend_t, uint32_t) { return false; }
bool mock_event_sync_fail(void *, MgpuEventHandle) { return false; }
bool mock_sync_be_complete_dev(void * ctx, ggml_backend_t, uint32_t dev_id) {
    auto * st = static_cast<MockTransferState *>(ctx);
    st->trace.push_back("sync_be:dev" + std::to_string(dev_id));
    for (MockEvent * ev : st->all_events) {
        if (!ev->freed && ev->device_id == dev_id) { ev->pending = false; }
    }
    return true;
}

void test_sync_error_propagation_paths() {
    const auto d1 = make_gpu_info(1), d2 = make_gpu_info(2);
    const auto matrix = build_peer_matrix({d1, d2}, probe_always_false, nullptr);
    const auto src_buf = make_pattern(512, 91);
    std::vector<uint8_t> dst_buf(512, 0);
    const auto src = make_mock_view(1, 0x1, const_cast<uint8_t *>(src_buf.data()), 512);
    const auto dst = make_mock_view(2, 0x2, dst_buf.data(), 512);
    MgpuTransferOptions opts{}; opts.chunk_bytes = 256;

    // 1. record_or_sync fallback: sync_backend returning false must yield SyncError.
    {
        MockTransferState st;
        auto ops = st.make_ops();
        ops.event_record = nullptr;
        ops.sync_backend = mock_sync_be_fail;
        MgpuTransferEngine engine(ops);
        MgpuError e = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(e.status == MgpuStatus::SyncError && e.device_id == 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0);
    }
    // 2. event_wait null + event_sync failing must yield SyncError.
    {
        MockTransferState st;
        auto ops = st.make_ops();
        ops.event_wait = nullptr;
        ops.event_sync = mock_event_sync_fail;
        MgpuTransferEngine engine(ops);
        MgpuError e = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(e.status == MgpuStatus::SyncError && e.device_id == 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0);
    }
    // 3. event_wait & event_sync null: sync_backend failing yields SyncError; succeeding completes cleanly.
    {
        MockTransferState st;
        auto ops = st.make_ops();
        ops.event_wait = nullptr;
        ops.event_sync = nullptr;
        ops.sync_backend = mock_sync_be_fail;
        MgpuTransferEngine engine(ops);
        MgpuError e = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(e.status == MgpuStatus::SyncError && e.device_id == 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0);
    }
    {
        std::fill(dst_buf.begin(), dst_buf.end(), 0);
        const auto d2_no_ev = make_gpu_info(2, /*events=*/false, /*pinned=*/true);
        const auto mat_no_ev = build_peer_matrix({d1, d2_no_ev}, probe_always_false, nullptr);
        MockTransferState st;
        auto ops = st.make_ops();
        ops.event_wait = nullptr;
        ops.event_sync = nullptr;
        ops.sync_backend = mock_sync_be_complete_dev;
        MgpuTransferEngine engine(ops);
        CHECK(engine.transfer(d1, d2_no_ev, src, dst, mat_no_ev, opts).ok());
        CHECK(src_buf == dst_buf && engine.telemetry().sync_fallbacks >= 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0 && !st.freed_pending_ev);
    }
    // 4. event_wait, event_sync, and sync_backend all null must fail closed (no data race).
    {
        MockTransferState st;
        auto ops = st.make_ops();
        ops.event_wait = nullptr;
        ops.event_sync = nullptr;
        ops.sync_backend = nullptr;
        MgpuTransferEngine engine(ops);
        MgpuError e = engine.transfer(d1, d2, src, dst, matrix, opts);
        CHECK(e.status == MgpuStatus::SyncError && e.device_id == 1);
        CHECK(st.pinned_live == 0 && st.events_live == 0);
    }
}

} // namespace

int main() {
    test_real_ggml_host();
    test_topology_dedup_2_and_4_gpu();
    test_p2p_never_inferred_from_name();
    test_direct_p2p_async_event_ordering();
    test_pinned_double_buffered_overlap();
    test_pinned_alloc_failure_pageable_fallback();
    test_mid_transfer_cancellation_and_failures();
    test_allocator_budget_rollback_and_generations();
    test_safe_unload_teardown_ordering();
    test_sync_error_propagation_paths();

    std::printf("[z9_mgpu] passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
