// Zwaan PLE / Engram Multi-Shard Storage Table & Registry (Z6.5 / Z10F C1b).
//
// Cache/residency/Tier-1 RAM-head live in zwaan_ple_cache.cpp.
// Joint VRAM+RAM budget planner is canonical in Rust zwaan-core::policy::engram_budget.
// Zero llama.cpp dependencies and zero ggml.h exposure.

#include "zwaan_ple_storage.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace zwaan::native {

namespace {

inline uint64_t now_us_ple() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

bool read_gguf_i32_kv_opt(const NativeGgufModel & m, const std::string & key, int32_t & out) {
    if (auto v = m.kv_i64(key)) { out = static_cast<int32_t>(*v); return true; }
    if (auto v = m.kv_u64(key)) { out = static_cast<int32_t>(*v); return true; }
    return false;
}

bool check_ext_kv_match(const NativeGgufModel & m, const std::string & arch, const char * suffix,
                        int32_t expected, std::string * err_out) {
    if (expected <= 0 || arch.empty()) { return true; }
    int32_t got = 0;
    if (read_gguf_i32_kv_opt(m, arch + suffix, got) && got != expected) {
        if (err_out) {
            *err_out = "external Engram GGUF metadata mismatch for " + arch + suffix;
        }
        return false;
    }
    return true;
}

} // namespace

bool validate_engram_shard_spans(
        const std::vector<EngramShardSpan> & spans,
        const std::vector<PleShardSpec> &    shards,
        uint64_t                             total_bytes,
        std::string *                        err_out) {
    if (spans.empty() || shards.empty() || total_bytes == 0) {
        if (err_out) { *err_out = "Engram shard spans/shards/total_bytes must be non-empty"; }
        return false;
    }
    uint64_t cursor = 0;
    for (const auto & sp : spans) {
        if (sp.shard_index >= shards.size()) {
            if (err_out) { *err_out = "Engram span shard_index out of range"; }
            return false;
        }
        if (sp.logical_begin != cursor || sp.logical_end <= sp.logical_begin) {
            if (err_out) { *err_out = "Engram spans must be sorted, contiguous, non-empty starting at 0"; }
            return false;
        }
        const uint64_t len = sp.logical_end - sp.logical_begin;
        uint64_t file_end = 0;
        const uint64_t fsz = shards[sp.shard_index].file_size;
        if (!checked_add_u64(sp.file_offset, len, file_end) || file_end > fsz ||
            (sp.file_size > 0 && file_end > sp.file_size)) {
            if (err_out) { *err_out = "Engram span overflows or exceeds shard file size"; }
            return false;
        }
        cursor = sp.logical_end;
    }
    if (cursor != total_bytes) {
        if (err_out) { *err_out = "Engram spans do not cover exact logical table byte size"; }
        return false;
    }
    return true;
}

bool map_logical_range_to_requests(
        const std::vector<EngramShardSpan> & spans,
        uint64_t                             logical_offset,
        uint64_t                             length,
        uint8_t *                            dst,
        std::vector<PleReadRequest> &        out_reqs,
        std::string *                        err_out) {
    if (length == 0) { return true; }
    uint64_t req_end = 0;
    if (!dst || !checked_add_u64(logical_offset, length, req_end)) {
        if (err_out) { *err_out = "Engram logical range null dst or uint64_t overflow"; }
        return false;
    }
    auto it = std::lower_bound(
        spans.begin(), spans.end(), logical_offset,
        [](const EngramShardSpan & s, uint64_t off) { return s.logical_end <= off; });
    uint64_t cur = logical_offset;
    while (cur < req_end && it != spans.end()) {
        if (it->logical_begin > cur) {
            if (err_out) { *err_out = "Engram shard span gap encountered"; }
            return false;
        }
        const uint64_t ov_end = std::min(req_end, it->logical_end);
        const uint64_t chunk = ov_end - cur;
        uint64_t foff = 0;
        if (!checked_add_u64(it->file_offset, cur - it->logical_begin, foff)) {
            if (err_out) { *err_out = "Engram shard file offset overflow"; }
            return false;
        }
        out_reqs.push_back(PleReadRequest{
            it->shard_index, foff, chunk, dst + static_cast<size_t>(cur - logical_offset)});
        cur = ov_end;
        ++it;
    }
    if (cur != req_end) {
        if (err_out) { *err_out = "Engram logical range exceeds table spans"; }
        return false;
    }
    return true;
}

PleStorageTable::~PleStorageTable() {
    close();
}

void PleStorageTable::stop_prefetch_thread() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (!pf_thread_started_) { return; }
        pf_stop_ = true;
        cancel_flag_.store(true, std::memory_order_release);
        pf_cv_.notify_all();
        to_join = std::move(pf_thread_);
        pf_thread_started_ = false;
        pf_active_ = false;
        pf_submitted_ = false;
        pf_done_ = false;
    }
    if (to_join.joinable()) {
        to_join.join();
    }
}

void PleStorageTable::start_prefetch_thread_locked() {
    if (pf_thread_started_) { return; }
    pf_stop_ = false;
    pf_thread_started_ = true;
    pf_thread_ = std::thread([this] { prefetch_loop(); });
}

void PleStorageTable::prefetch_loop() {
    for (;;) {
        std::vector<uint64_t> rows;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_cv_.wait(lk, [&] { return pf_stop_ || pf_submitted_; });
            if (pf_stop_) { return; }
            pf_submitted_ = false;
            rows = pf_rows_;
        }
        std::vector<uint8_t> out;
        std::string err;
        bool ok = false;
        uint64_t need = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(rows.size()), row_bytes_, need) ||
            need > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            err = "PLE prefetch output size overflow";
        } else {
            try {
                out.resize(static_cast<size_t>(need));
                ok = gather_batch(rows.data(), rows.size(), out.data(), out.size(), false, &err);
            } catch (const std::bad_alloc &) {
                out.clear();
                err = "PLE prefetch buffer allocation failed";
            }
        }
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_buf_ = std::move(out);
            pf_ok_ = ok;
            pf_err_ = std::move(err);
            pf_done_ = true;
            pf_done_cv_.notify_all();
        }
    }
}

void PleStorageTable::close() {
    stop_prefetch_thread();
    io_.close();
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        free_ram_head_locked();
        arena_.clear(); arena_.shrink_to_fit();
        slot_to_row_.clear(); slot_to_row_.shrink_to_fit();
        ref_bits_.clear(); ref_bits_.shrink_to_fit();
        hash_table_.clear(); hash_table_.shrink_to_fit();
        cap_rows_ = used_rows_ = clock_hand_ = hash_mask_ = 0;
    }
    owned_ext_gguf_.reset();
    spans_.clear();
    mmap_ptr_ = nullptr;
    base_cache_budget_ = 0;
    open_ = false;
    cancel_flag_.store(false, std::memory_order_release);
}

void PleStorageTable::reset_stats() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    hits_ = hits_vram_ = hits_ram_head_ = hits_ssd_cache_ = 0;
    misses_ = unique_misses_ = batch_calls_ = 0;
    disk_read_bytes_ = aligned_disk_bytes_ = logical_miss_bytes_ = evictions_ = 0;
    io_errors_ = io_wait_us_ = ticket_wait_stall_us_ = cancelled_tickets_ = 0;
    total_prefill_batch_us_ = prefill_batches_ = 0;
}

void PleStorageTable::record_cancelled_ticket() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    ++cancelled_tickets_;
}

void PleStorageTable::record_ticket_wait_stall(uint64_t us) {
    std::lock_guard<std::mutex> lk(cache_mu_);
    ticket_wait_stall_us_ += us;
}

PleStorageStats PleStorageTable::stats() const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    PleStorageStats s{};
    s.hits = hits_;
    s.hits_vram = hits_vram_;
    s.hits_ram_head = hits_ram_head_;
    s.hits_ssd_cache = hits_ssd_cache_;
    s.misses = misses_;
    s.unique_misses = unique_misses_;
    s.batch_calls = batch_calls_;
    s.disk_read_bytes = disk_read_bytes_;
    s.aligned_disk_bytes = aligned_disk_bytes_;
    s.logical_miss_bytes = logical_miss_bytes_;
    s.evictions = evictions_;
    s.io_errors = io_errors_;
    s.io_wait_us = io_wait_us_;
    s.ticket_wait_stall_us = ticket_wait_stall_us_;
    s.cancelled_tickets = cancelled_tickets_;
    s.total_prefill_batch_us = total_prefill_batch_us_;
    s.prefill_batches = prefill_batches_;
    s.cache_capacity_rows = cap_rows_;
    s.cache_used_rows = used_rows_;
    s.cache_arena_bytes = static_cast<uint64_t>(arena_.size());
    s.cache_index_bytes = static_cast<uint64_t>(
        hash_table_.size() * sizeof(uint32_t) +
        slot_to_row_.size() * sizeof(uint64_t) +
        ref_bits_.size() * sizeof(uint8_t));
    s.ram_head_rows = ram_head_rows_;
    s.ram_head_bytes = static_cast<uint64_t>(ram_head_buf_.size());
    s.policy = decision_.policy;
    s.io_backend = (mmap_ptr_ != nullptr) ? PleIoBackendKind::MmapDirect : io_.backend_kind();
    return s;
}

bool PleStorageTable::open(
        const NativeGgufModel &         model,
        const TensorDesc &              desc,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg,
        std::string *                   err_out) {
    if (desc.shard_index >= model.shards().size()) {
        if (err_out) { *err_out = "PLE tensor shard_index out of range"; }
        return false;
    }
    if (desc.n_dims < 2 || desc.ne[0] <= 0 || desc.ne[1] <= 0) {
        if (err_out) { *err_out = "PLE tensor requires >= 2 positive dimensions"; }
        return false;
    }
    const uint64_t n_rows = static_cast<uint64_t>(desc.ne[1]);
    if (desc.nbytes == 0 || (desc.nbytes % n_rows) != 0) {
        if (err_out) { *err_out = "PLE tensor byte size not divisible by n_rows"; }
        return false;
    }
    const uint64_t row_bytes = desc.nbytes / n_rows;
    if (desc.quant.block_size > 0 && desc.quant.type_size > 0) {
        const uint64_t bs = static_cast<uint64_t>(desc.quant.block_size);
        const uint64_t row_dim = static_cast<uint64_t>(desc.ne[0]);
        if ((row_dim % bs) != 0) {
            if (err_out) { *err_out = "PLE tensor ne[0] not divisible by quant block_size"; }
            return false;
        }
        uint64_t expected_row = 0;
        if (!checked_mul_u64(row_dim / bs, static_cast<uint64_t>(desc.quant.type_size), expected_row) ||
            expected_row != row_bytes) {
            if (err_out) { *err_out = "PLE row byte mismatch against quant layout"; }
            return false;
        }
    }
    const ShardInfo & si = model.shards()[desc.shard_index];
    PleShardSpec spec{};
    spec.path = si.path;
    spec.file_size = si.file_size;
    spec.tensor_file_offset = desc.file_offset;
    spec.tensor_nbytes = desc.nbytes;
    spec.borrowed_fd = model.shard_fd(desc.shard_index);
    spec.mapped_ptr = cfg.allow_mmap_ram_resident ? model.tensor_data(desc) : nullptr;
    shard_index_ = desc.shard_index;
    return open_raw(spec, desc.file_offset, desc.nbytes, n_rows, row_bytes, host_mem, cfg, err_out);
}

bool PleStorageTable::open_raw(
        const PleShardSpec &            shard,
        uint64_t                        tensor_file_offset,
        uint64_t                        tensor_nbytes,
        uint64_t                        n_rows,
        uint64_t                        row_bytes,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg,
        std::string *                   err_out) {
    PleShardSpec s = shard;
    s.tensor_file_offset = tensor_file_offset;
    s.tensor_nbytes = tensor_nbytes;
    std::vector<PleShardSpec> shards{s};
    std::vector<EngramShardSpan> spans{
        EngramShardSpan{0u, tensor_nbytes, 0u, tensor_file_offset, shard.file_size}};
    return open_raw_spans(shards, spans, n_rows, row_bytes, host_mem, cfg, err_out);
}

bool PleStorageTable::open_raw_spans(
        const std::vector<PleShardSpec> &    shards,
        const std::vector<EngramShardSpan> & spans,
        uint64_t                             n_rows,
        uint64_t                             row_bytes,
        const ZwaanHostMemorySnapshot &      host_mem,
        const PleTableConfig &               cfg,
        std::string *                        err_out) {
    close();
    uint64_t tensor_nbytes = 0;
    if (n_rows == 0 || row_bytes == 0 || !checked_mul_u64(n_rows, row_bytes, tensor_nbytes)) {
        if (err_out) { *err_out = "PLE open_raw_spans invalid or overflowing n_rows*row_bytes"; }
        return false;
    }
    if (!validate_engram_shard_spans(spans, shards, tensor_nbytes, err_out)) {
        return false;
    }

    PleResidencyDecision dec = select_ple_residency_policy(
        host_mem, tensor_nbytes, cfg.non_ple_host_bytes, cfg.moe_expert_host_bytes, cfg.cache_budget_bytes);
    const bool use_mmap_direct = (dec.policy == PleResidencyPolicy::RamResident &&
                                  cfg.allow_mmap_ram_resident &&
                                  spans.size() == 1u &&
                                  shards[0].mapped_ptr != nullptr);
    if (!use_mmap_direct) {
        if (dec.policy == PleResidencyPolicy::RamResident) {
            dec.policy = PleResidencyPolicy::StorageBackedBoundedCache;
            dec.cache_budget_bytes = std::min<uint64_t>(tensor_nbytes, 512ULL << 20);
            dec.reason = "ram_resident_no_mmap_bounded_pread";
        }
        if (!io_.open(shards, cfg.io_backend, cfg.use_o_direct, cfg.drop_page_cache, cfg.io_workers, err_out)) {
            return false;
        }
    }

    tensor_file_offset_ = spans[0].file_offset;
    tensor_nbytes_ = tensor_nbytes;
    n_rows_ = n_rows;
    row_bytes_ = row_bytes;
    max_batch_rows_ = cfg.max_batch_rows > 0 ? cfg.max_batch_rows : (1u << 20);
    base_cache_budget_ = dec.cache_budget_bytes;
    spans_ = spans;
    decision_ = dec;
    mmap_ptr_ = use_mmap_direct ? shards[0].mapped_ptr : nullptr;

    if (!use_mmap_direct) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (cfg.head_pin_bytes > 0) {
            std::string herr;
            if (!init_ram_head_locked(std::min(cfg.head_pin_bytes, tensor_nbytes), cfg.virtual_lock_head, &herr)) {
                // Degrade gracefully to SSD-tail if Tier 1 pin fails on bad_alloc.
                if (herr.find("bad_alloc") == std::string::npos) {
                    io_.close();
                    spans_.clear();
                    if (err_out) { *err_out = herr; }
                    return false;
                }
            }
        }
        if (!init_cache_locked(dec.cache_budget_bytes, err_out)) {
            free_ram_head_locked();
            io_.close();
            spans_.clear();
            return false;
        }
    }

    reset_stats();
    open_ = true;
    return true;
}

bool PleStorageTable::open_external_gguf(
        const std::string &             path,
        const EngramTableSpec &         expected,
        const ZwaanHostMemorySnapshot & host_mem,
        const PleTableConfig &          cfg,
        std::string *                   err_out) {
    close();
    if (path.empty()) {
        if (err_out) { *err_out = "external Engram GGUF path is empty"; }
        return false;
    }
    LoaderOptions lopt{};
    lopt.map_tensors = false;
    std::unique_ptr<NativeGgufModel> ext;
    const auto lr = NativeGgufModel::open(path, lopt, ext);
    if (!lr.ok() || !ext) {
        if (err_out) { *err_out = "failed opening external Engram GGUF: " + lr.message; }
        return false;
    }
    const TensorDesc * td = nullptr;
    if (!expected.tensor_name.empty()) {
        td = ext->find_tensor(expected.tensor_name);
    } else {
        for (const char * nm : {"per_layer_token_embd.weight", "engram_embd.weight", "gemma3n.per_layer_token_embd.weight"}) {
            if ((td = ext->find_tensor(nm)) != nullptr) { break; }
        }
    }
    if (!td || td->n_dims < 2 || td->ne[1] <= 0 || (td->nbytes % static_cast<uint64_t>(td->ne[1])) != 0) {
        if (err_out) { *err_out = "external Engram GGUF missing valid 2D embedding table tensor"; }
        return false;
    }
    const uint64_t got_rows = static_cast<uint64_t>(td->ne[1]);
    const uint64_t got_rb   = td->nbytes / got_rows;
    if ((expected.n_rows > 0 && got_rows != expected.n_rows) ||
        (expected.row_bytes > 0 && got_rb != expected.row_bytes) ||
        (expected.quant_type_id >= 0 && static_cast<int32_t>(td->quant.type_id) != expected.quant_type_id)) {
        if (err_out) { *err_out = "external Engram GGUF tensor shape/quant mismatch"; }
        return false;
    }
    std::string arch;
    if (auto akv = ext->kv_string("general.architecture")) {
        arch = *akv;
    }
    if (!check_ext_kv_match(*ext, arch, ".ple.ngram_size", expected.ngram_size, err_out) ||
        !check_ext_kv_match(*ext, arch, ".ple.n_heads", expected.n_heads, err_out) ||
        !check_ext_kv_match(*ext, arch, ".ple.head_dim", expected.head_dim, err_out)) {
        return false;
    }
    if (!open(*ext, *td, host_mem, cfg, err_out)) {
        return false;
    }
    owned_ext_gguf_ = std::move(ext);
    return true;
}

bool PleStorageTable::gather_batch(
        const uint64_t *          row_ids,
        size_t                    count,
        uint8_t *                 out_buf,
        size_t                    out_bytes,
        bool                      is_prefill,
        std::string *             err_out,
        const std::atomic<bool> * cancel_override) {
    if (!open_) {
        if (err_out) { *err_out = "PLE storage table is not open"; }
        return false;
    }
    if (count == 0) { return true; }
    if (!row_ids || !out_buf) {
        if (err_out) { *err_out = "PLE gather_batch received null pointer"; }
        return false;
    }
    if (count > max_batch_rows_) {
        if (err_out) { *err_out = "PLE batch row count exceeds max_batch_rows guard"; }
        return false;
    }
    uint64_t need_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(count), row_bytes_, need_bytes) ||
        need_bytes > static_cast<uint64_t>(out_bytes)) {
        if (err_out) { *err_out = "PLE output buffer too small or size overflow"; }
        return false;
    }
    const uint64_t t_start = now_us_ple();
    const size_t rb = static_cast<size_t>(row_bytes_);
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] >= n_rows_) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            ++io_errors_;
            if (err_out) { *err_out = "PLE row_id out of bounds"; }
            return false;
        }
    }
    if (mmap_ptr_ != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(out_buf + i * rb, mmap_ptr_ + static_cast<size_t>(row_ids[i]) * rb, rb);
        }
        std::lock_guard<std::mutex> lk(cache_mu_);
        hits_ += static_cast<uint64_t>(count);
        hits_ram_head_ += static_cast<uint64_t>(count);
        ++batch_calls_;
        if (is_prefill) { ++prefill_batches_; total_prefill_batch_us_ += (now_us_ple() - t_start); }
        return true;
    }

    struct UniqueMiss { uint64_t row_id = 0; size_t first_pos = 0; };
    struct DupCopy { size_t src_pos = 0; size_t dst_pos = 0; };
    std::vector<UniqueMiss> unique_misses;
    std::vector<DupCopy> dup_copies;
    std::unordered_map<uint64_t, size_t> miss_first_pos;
    miss_first_pos.reserve(count);
    uint64_t hit_head = 0, hit_ssd = 0, miss_count = 0;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (size_t i = 0; i < count; ++i) {
            const uint64_t rid = row_ids[i];
            if (rid < ram_head_rows_) {
                std::memcpy(out_buf + i * rb, ram_head_buf_.data() + static_cast<size_t>(rid) * rb, rb);
                ++hit_head;
                continue;
            }
            const uint32_t slot = cache_find_locked(rid);
            if (slot != kEmptyHashSlot) {
                ref_bits_[slot] = 1;
                std::memcpy(out_buf + i * rb, arena_.data() + static_cast<size_t>(slot) * rb, rb);
                ++hit_ssd;
            } else {
                ++miss_count;
                auto [it, inserted] = miss_first_pos.emplace(rid, i);
                if (inserted) { unique_misses.push_back(UniqueMiss{rid, i}); }
                else { dup_copies.push_back(DupCopy{it->second, i}); }
            }
        }
        hits_ += (hit_head + hit_ssd);
        hits_ram_head_ += hit_head;
        hits_ssd_cache_ += hit_ssd;
        misses_ += miss_count;
        ++batch_calls_;
    }

    if (!unique_misses.empty()) {
        std::vector<PleReadRequest> reqs;
        reqs.reserve(unique_misses.size());
        for (const auto & um : unique_misses) {
            uint64_t row_off = 0;
            std::string merr;
            if (!checked_mul_u64(um.row_id, row_bytes_, row_off) ||
                !map_logical_range_to_requests(spans_, row_off, row_bytes_,
                                               out_buf + um.first_pos * rb, reqs, &merr)) {
                std::lock_guard<std::mutex> lk(cache_mu_);
                ++io_errors_;
                if (err_out) { *err_out = merr.empty() ? "PLE row byte offset overflow" : merr; }
                return false;
            }
        }
        const std::atomic<bool> * cf = cancel_override ? cancel_override : &cancel_flag_;
        const PleReadBatchResult rres = io_.read_batch(reqs, cf);
        if (!rres.ok) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            if (!rres.cancelled) { io_errors_ += std::max<uint64_t>(1, rres.io_errors); }
            io_wait_us_ += rres.io_wait_us;
            if (err_out) { *err_out = rres.error; }
            return false;
        }
        for (const auto & dc : dup_copies) {
            std::memcpy(out_buf + dc.dst_pos * rb, out_buf + dc.src_pos * rb, rb);
        }
        std::lock_guard<std::mutex> lk(cache_mu_);
        unique_misses_ += static_cast<uint64_t>(unique_misses.size());
        logical_miss_bytes_ += static_cast<uint64_t>(unique_misses.size()) * row_bytes_;
        disk_read_bytes_ += rres.disk_read_bytes;
        aligned_disk_bytes_ += rres.disk_read_bytes;
        io_wait_us_ += rres.io_wait_us;
        if (cap_rows_ > 0) {
            const size_t start = unique_misses.size() > cap_rows_
                ? (unique_misses.size() - static_cast<size_t>(cap_rows_)) : 0u;
            for (size_t i = start; i < unique_misses.size(); ++i) {
                cache_insert_immediate_locked(unique_misses[i].row_id,
                                              out_buf + unique_misses[i].first_pos * rb);
            }
        }
    }
    if (is_prefill) {
        const uint64_t dt = now_us_ple() - t_start;
        std::lock_guard<std::mutex> lk(cache_mu_);
        ++prefill_batches_;
        total_prefill_batch_us_ += dt;
    }
    return true;
}

bool PleStorageTable::gather_batch_i32(
        const int32_t * row_ids, size_t count, uint8_t * out_buf, size_t out_bytes,
        bool is_prefill, std::string * err_out) {
    if (count == 0) { return true; }
    if (!row_ids) { if (err_out) { *err_out = "PLE gather_batch_i32 received null row_ids"; } return false; }
    if (count > max_batch_rows_) { if (err_out) { *err_out = "PLE batch row count exceeds max_batch_rows guard"; } return false; }
    std::vector<uint64_t> u64(count);
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] < 0) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            ++io_errors_;
            if (err_out) { *err_out = "PLE gather_batch_i32 rejected negative row_id"; }
            return false;
        }
        u64[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return gather_batch(u64.data(), count, out_buf, out_bytes, is_prefill, err_out);
}

bool PleStorageTable::prefetch_async(const uint64_t * row_ids, size_t count, std::string * err_out) {
    if (!open_) { if (err_out) { *err_out = "PLE storage table is not open"; } return false; }
    if (count == 0) {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_active_) { if (err_out) { *err_out = "PLE prefetch already in flight"; } return false; }
        pf_active_ = pf_done_ = pf_ok_ = true; pf_err_.clear(); pf_buf_.clear();
        return true;
    }
    if (!row_ids) { if (err_out) { *err_out = "PLE prefetch_async received null row_ids"; } return false; }
    if (count > max_batch_rows_) { if (err_out) { *err_out = "PLE prefetch count exceeds max_batch_rows guard"; } return false; }
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_active_) { if (err_out) { *err_out = "PLE prefetch already in flight"; } return false; }
        start_prefetch_thread_locked();
        pf_rows_.assign(row_ids, row_ids + count);
        pf_active_ = true; pf_done_ = pf_ok_ = false; pf_err_.clear(); pf_submitted_ = true;
    }
    pf_cv_.notify_one();
    return true;
}

bool PleStorageTable::prefetch_async_i32(const int32_t * row_ids, size_t count, std::string * err_out) {
    if (count == 0) { return prefetch_async(nullptr, 0, err_out); }
    if (!row_ids) { if (err_out) { *err_out = "PLE prefetch_async_i32 received null row_ids"; } return false; }
    if (count > max_batch_rows_) { if (err_out) { *err_out = "PLE prefetch count exceeds max_batch_rows guard"; } return false; }
    std::vector<uint64_t> u64(count);
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] < 0) { if (err_out) { *err_out = "PLE prefetch_async_i32 rejected negative row_id"; } return false; }
        u64[i] = static_cast<uint64_t>(row_ids[i]);
    }
    return prefetch_async(u64.data(), count, err_out);
}

bool PleStorageTable::wait_and_gather(uint8_t * out_buf, size_t out_bytes, std::string * err_out) {
    std::vector<uint8_t> buf;
    bool ok = false;
    std::string err;
    {
        std::unique_lock<std::mutex> lk(pf_mu_);
        if (!pf_active_) { if (err_out) { *err_out = "PLE wait_and_gather called without active prefetch"; } return false; }
        pf_done_cv_.wait(lk, [&] { return pf_done_ || pf_stop_; });
        ok = pf_ok_; err = std::move(pf_err_); buf = std::move(pf_buf_);
        pf_active_ = pf_done_ = pf_ok_ = false;
    }
    if (!ok) { if (err_out) { *err_out = err.empty() ? "PLE prefetch failed" : err; } return false; }
    if (!buf.empty()) {
        if (!out_buf || out_bytes < buf.size()) {
            if (err_out) { *err_out = "PLE wait_and_gather destination buffer too small"; }
            return false;
        }
        std::memcpy(out_buf, buf.data(), buf.size());
    }
    return true;
}

bool PleStorageTable::has_pending_prefetch() const {
    std::lock_guard<std::mutex> lk(pf_mu_);
    return pf_active_;
}

bool EngramTableManager::register_embedded(
        uint32_t table_id, const NativeGgufModel & model, const TensorDesc & desc,
        const ZwaanHostMemorySnapshot & host_mem, const PleTableConfig & cfg, std::string * err_out) {
    auto t = std::make_unique<PleStorageTable>();
    if (!t->open(model, desc, host_mem, cfg, err_out)) { return false; }
    tables_[table_id] = std::move(t);
    return true;
}

bool EngramTableManager::register_external_gguf(
        uint32_t table_id, const std::string & path, const EngramTableSpec & expected,
        const ZwaanHostMemorySnapshot & host_mem, const PleTableConfig & cfg, std::string * err_out) {
    auto t = std::make_unique<PleStorageTable>();
    if (!t->open_external_gguf(path, expected, host_mem, cfg, err_out)) { return false; }
    tables_[table_id] = std::move(t);
    return true;
}

bool EngramTableManager::register_raw_spans(
        uint32_t table_id, const std::vector<PleShardSpec> & shards,
        const std::vector<EngramShardSpan> & spans, uint64_t n_rows, uint64_t row_bytes,
        const ZwaanHostMemorySnapshot & host_mem, const PleTableConfig & cfg, std::string * err_out) {
    auto t = std::make_unique<PleStorageTable>();
    if (!t->open_raw_spans(shards, spans, n_rows, row_bytes, host_mem, cfg, err_out)) { return false; }
    tables_[table_id] = std::move(t);
    return true;
}

PleStorageTable * EngramTableManager::table(uint32_t table_id) {
    auto it = tables_.find(table_id);
    return (it == tables_.end()) ? nullptr : it->second.get();
}

const PleStorageTable * EngramTableManager::table(uint32_t table_id) const {
    auto it = tables_.find(table_id);
    return (it == tables_.end()) ? nullptr : it->second.get();
}

ZwaanPressureLevel EngramTableManager::update_pressure(const ZwaanHostMemorySnapshot & snap, uint64_t now_ms) {
    const ZwaanPressureLevel lvl = hyst_.update(snap, now_ms);
    if (lvl != ZWAAN_PRESSURE_NORMAL) {
        for (auto & [id, tbl] : tables_) {
            (void) id;
            if (tbl) { tbl->apply_pressure(lvl); }
        }
    }
    return lvl;
}

void EngramTableManager::close_all() {
    for (auto & [id, tbl] : tables_) {
        (void) id;
        if (tbl) { tbl->close(); }
    }
    tables_.clear();
}

} // namespace zwaan::native
