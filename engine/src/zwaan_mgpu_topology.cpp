// Zwaan Native Multi-GPU Directional Peer Matrix implementation (Z9.3).

#include "zwaan_mgpu_topology.h"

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

} // namespace zwaan::native
