// Zwaan Native Multi-GPU Topology Discovery & Directional Peer Matrix implementation (Z9.3).

#include "zwaan_mgpu_topology.h"

#include <algorithm>

namespace zwaan::native {

const char * mgpu_peer_capability_name(MgpuPeerCapability cap) {
    switch (cap) {
        case MgpuPeerCapability::DirectP2pVerified:  return "direct_p2p_verified";
        case MgpuPeerCapability::HostPinnedStaged:   return "host_pinned_staged";
        case MgpuPeerCapability::HostPageableStaged: return "host_pageable_staged";
        case MgpuPeerCapability::Unavailable:        return "unavailable";
        default:                                     return "unknown";
    }
}

bool MgpuPeerMatrix::contains_device(uint32_t device_id) const {
    return id_to_index_.find(device_id) != id_to_index_.end();
}

MgpuPeerCapability MgpuPeerMatrix::capability(uint32_t src_id, uint32_t dst_id) const {
    const auto sit = id_to_index_.find(src_id);
    const auto dit = id_to_index_.find(dst_id);
    if (sit == id_to_index_.end() || dit == id_to_index_.end()) {
        return MgpuPeerCapability::Unavailable;
    }
    const size_t n = device_ids_.size();
    return matrix_[sit->second * n + dit->second];
}

bool MgpuPeerMatrix::has_direct_p2p(uint32_t src_id, uint32_t dst_id) const {
    return capability(src_id, dst_id) == MgpuPeerCapability::DirectP2pVerified;
}

MgpuPeerMatrix build_peer_matrix(
        const std::vector<MgpuDeviceInfo> & devices,
        MgpuPeerProbeFn                     probe_fn,
        void *                              ctx) {
    MgpuPeerMatrix out;
    const size_t n = devices.size();
    out.device_ids_.reserve(n);
    out.id_to_index_.reserve(n);
    out.matrix_.assign(n * n, MgpuPeerCapability::Unavailable);

    for (size_t i = 0; i < n; ++i) {
        out.device_ids_.push_back(devices[i].device_id);
        // First registration wins if a caller accidentally supplies duplicate device IDs.
        out.id_to_index_.emplace(devices[i].device_id, i);
    }

    for (size_t i = 0; i < n; ++i) {
        const MgpuDeviceInfo & src = devices[i];
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                out.matrix_[i * n + j] = MgpuPeerCapability::Unavailable;
                continue;
            }
            const MgpuDeviceInfo & dst = devices[j];
            if (src.caps.is_gpu && dst.caps.is_gpu && probe_fn && probe_fn(src, dst, ctx)) {
                out.matrix_[i * n + j] = MgpuPeerCapability::DirectP2pVerified;
            } else if (src.caps.is_gpu && dst.caps.is_gpu &&
                       !src.is_uma && !dst.is_uma &&
                       src.supports_pinned_host && dst.supports_pinned_host) {
                out.matrix_[i * n + j] = MgpuPeerCapability::HostPinnedStaged;
            } else {
                out.matrix_[i * n + j] = MgpuPeerCapability::HostPageableStaged;
            }
        }
    }

    return out;
}

std::vector<MgpuDeviceInfo> build_mgpu_devices_from_candidates(
        const std::vector<ZwaanBackendCandidate> & candidates,
        const std::vector<ggml_backend_dev_t> &    devs_by_orig_index,
        uint64_t                                   default_reserve_bytes) {
    // Normalize PCI bus IDs before deduplicating so raw inputs like "00000000:01:00.0"
    // and "01:00.0" collapse to the same physical GPU.
    std::vector<ZwaanBackendCandidate> normalized = candidates;
    for (auto & c : normalized) {
        if (!c.caps.pci_bus_id.empty()) {
            c.caps.pci_bus_id = zwaan_normalize_pci_bus_id(c.caps.pci_bus_id.c_str());
        }
    }

    std::vector<ZwaanBackendCandidate> unique = zwaan_dedup_physical_gpus(normalized);
    std::sort(unique.begin(), unique.end(),
        [](const ZwaanBackendCandidate & a, const ZwaanBackendCandidate & b) {
            const int ra = zwaan_backend_capability_rank(a.caps);
            const int rb = zwaan_backend_capability_rank(b.caps);
            if (ra != rb) { return ra > rb; }
            if (a.caps.free_mem != b.caps.free_mem) { return a.caps.free_mem > b.caps.free_mem; }
            if (a.caps.total_mem != b.caps.total_mem) { return a.caps.total_mem > b.caps.total_mem; }
            if (a.caps.pci_bus_id != b.caps.pci_bus_id) {
                if (a.caps.pci_bus_id.empty()) { return false; }
                if (b.caps.pci_bus_id.empty()) { return true; }
                return a.caps.pci_bus_id < b.caps.pci_bus_id;
            }
            return a.orig_index < b.orig_index;
        });

    std::vector<MgpuDeviceInfo> devices;
    devices.reserve(unique.size());
    for (size_t i = 0; i < unique.size(); ++i) {
        const ZwaanBackendCandidate & c = unique[i];
        MgpuDeviceInfo info{};
        info.device_id            = static_cast<uint32_t>(i);
        info.dev                  = (c.orig_index < devs_by_orig_index.size())
                                        ? devs_by_orig_index[c.orig_index]
                                        : nullptr;
        info.caps                 = c.caps;
        info.pci_bus_id           = c.caps.pci_bus_id;
        info.free_mem             = static_cast<uint64_t>(c.caps.free_mem);
        info.total_mem            = static_cast<uint64_t>(c.caps.total_mem);
        info.local_reserve_bytes  = default_reserve_bytes;
        info.is_uma               = c.caps.is_uma;
        info.supports_pinned_host = c.caps.supports_pinned_host && !c.caps.is_uma;
        info.supports_events      = c.caps.supports_events;
        info.supports_async       = c.caps.supports_async;
        devices.push_back(std::move(info));
    }

    return devices;
}

std::vector<MgpuDeviceInfo> enumerate_mgpu_devices(uint64_t default_reserve_bytes) {
    const size_t n = ggml_backend_dev_count();
    std::vector<ZwaanBackendCandidate> candidates;
    std::vector<ggml_backend_dev_t> devs(n, nullptr);
    candidates.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        devs[i] = dev;
        if (!dev || !zwaan_backend_is_gpu_dev(dev)) { continue; }
        candidates.push_back({i, zwaan_backend_classify_dev(dev)});
    }

    return build_mgpu_devices_from_candidates(candidates, devs, default_reserve_bytes);
}

bool is_single_gpu_fast_path(const std::vector<MgpuDeviceInfo> & devices) {
    return devices.size() <= 1;
}

} // namespace zwaan::native
