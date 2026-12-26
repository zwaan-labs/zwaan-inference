#pragma once
// Zwaan Native Multi-GPU Topology Discovery & Directional Peer Matrix (Z9.3).
//
// Reuses zwaan_dedup_physical_gpus() and zwaan_backend_classify_dev() from zwaan_backend.h so
// multi-backend views (e.g. CUDA0 + Vulkan0) of the same physical PCI GPU are never double-counted.
// Never infers P2P/NVLink capability from device names; direct P2P requires an explicit probe.

#include "ggml-backend.h"
#include "zwaan_backend.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

struct MgpuDeviceInfo {
    uint32_t           device_id            = 0;
    ggml_backend_dev_t dev                  = nullptr;
    ZwaanBackendCaps   caps;
    std::string        pci_bus_id;
    uint64_t           free_mem             = 0;
    uint64_t           total_mem            = 0;
    uint64_t           local_reserve_bytes  = 0;
    bool               is_uma               = false;
    bool               supports_pinned_host = false;
    bool               supports_events      = false;
    bool               supports_async       = false;

    uint64_t usable_bytes() const {
        return free_mem > local_reserve_bytes ? free_mem - local_reserve_bytes : 0;
    }
};

enum class MgpuPeerCapability : uint8_t {
    DirectP2pVerified  = 0,
    HostPinnedStaged   = 1,
    HostPageableStaged = 2,
    Unavailable        = 3,
};

const char * mgpu_peer_capability_name(MgpuPeerCapability cap);

// Explicit peer probe seam. Never infer direct P2P or NVLink from device names.
using MgpuPeerProbeFn = bool (*)(const MgpuDeviceInfo & src, const MgpuDeviceInfo & dst, void * ctx);

// Directional [n * n] peer capability matrix indexed by device_id (supports dense or sparse IDs).
class MgpuPeerMatrix {
public:
    MgpuPeerMatrix() = default;

    size_t device_count() const { return device_ids_.size(); }
    const std::vector<uint32_t> & device_ids() const { return device_ids_; }
    const std::vector<MgpuPeerCapability> & raw_matrix() const { return matrix_; }

    bool contains_device(uint32_t device_id) const;
    MgpuPeerCapability capability(uint32_t src_id, uint32_t dst_id) const;
    bool has_direct_p2p(uint32_t src_id, uint32_t dst_id) const;

private:
    friend MgpuPeerMatrix build_peer_matrix(
        const std::vector<MgpuDeviceInfo> & devices,
        MgpuPeerProbeFn                     probe_fn,
        void *                              ctx);

    std::vector<uint32_t>                   device_ids_;
    std::unordered_map<uint32_t, size_t>    id_to_index_;
    std::vector<MgpuPeerCapability>         matrix_;
};

// Build directional peer capability matrix across devices.
// Diagonal entries (src == dst) are marked Unavailable without invoking probe_fn.
// Off-diagonal entries are DirectP2pVerified ONLY when both endpoints are GPUs and probe_fn returns true.
MgpuPeerMatrix build_peer_matrix(
    const std::vector<MgpuDeviceInfo> & devices,
    MgpuPeerProbeFn                     probe_fn = nullptr,
    void *                              ctx      = nullptr);

// Pure candidate-to-device builder (deduplicates via zwaan_dedup_physical_gpus and sorts
// deterministically by capability rank, free_mem, total_mem, normalized PCI bus ID, orig_index).
std::vector<MgpuDeviceInfo> build_mgpu_devices_from_candidates(
    const std::vector<ZwaanBackendCandidate> & candidates,
    const std::vector<ggml_backend_dev_t> &    devs_by_orig_index,
    uint64_t                                   default_reserve_bytes);

// Enumerate unique physical GPUs across registered GGML backends in deterministic capability order.
std::vector<MgpuDeviceInfo> enumerate_mgpu_devices(uint64_t default_reserve_bytes = 0);

// Returns true when zero or one physical GPU is present (bypass multi-GPU staging overhead).
bool is_single_gpu_fast_path(const std::vector<MgpuDeviceInfo> & devices);

} // namespace zwaan::native
