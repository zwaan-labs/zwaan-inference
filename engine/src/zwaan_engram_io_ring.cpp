// Zwaan Bounded Async Engram / PLE Prefetch Ticket Ring (Z10F Section 4 C1b).
//
// Zero llama.cpp dependencies, zero ggml.h exposure, zero mandatory liburing dependency.
// Lock discipline: mu_ is NEVER held across gather_batch() disk I/O or caller buffer copies.

#include "zwaan_engram_io_ring.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <new>

namespace zwaan::native {

namespace {

inline uint64_t now_us_ring() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline bool checked_mul_u64_r(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

} // namespace

EngramIoRing::~EngramIoRing() {
    close();
}

bool EngramIoRing::init(const EngramIoRingConfig & cfg, std::string * err_out) {
    close();
    if (cfg.row_bytes == 0 || cfg.max_rows_per_ticket == 0) {
        if (err_out) { *err_out = "EngramIoRing requires positive row_bytes and max_rows_per_ticket"; }
        return false;
    }
    const uint32_t d = (cfg.depth == 0u) ? kDefaultDepth : std::min<uint32_t>(cfg.depth, kMaxDepth);
    uint64_t slot_b = 0, total_b = 0;
    if (!checked_mul_u64_r(cfg.max_rows_per_ticket, cfg.row_bytes, slot_b) ||
        !checked_mul_u64_r(static_cast<uint64_t>(d), slot_b, total_b) ||
        slot_b > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        if (err_out) { *err_out = "EngramIoRing slab size overflow"; }
        return false;
    }
    try {
        slots_.reserve(d);
        for (uint32_t i = 0; i < d; ++i) {
            auto s = std::make_unique<Slot>();
            s->slab.assign(static_cast<size_t>(slot_b), 0u);
            s->rows.reserve(static_cast<size_t>(std::min<uint64_t>(cfg.max_rows_per_ticket, 4096u)));
            slots_.push_back(std::move(s));
        }
    } catch (const std::bad_alloc &) {
        slots_.clear();
        if (err_out) { *err_out = "EngramIoRing slab bad_alloc"; }
        return false;
    }
    depth_ = d;
    max_rows_per_ticket_ = cfg.max_rows_per_ticket;
    row_bytes_ = cfg.row_bytes;
    slab_slot_bytes_ = slot_b;
    total_slab_bytes_ = total_b;
    stop_ = false;
    queued_count_ = 0;
    in_flight_count_ = 0;
    submitted_ = completed_ = cancelled_ = errors_ = ring_full_rejects_ = ticket_wait_stall_us_ = 0;
    const uint32_t nw = std::clamp<uint32_t>(cfg.workers == 0u ? 1u : cfg.workers, 1u, 4u);
    workers_.reserve(nw);
    for (uint32_t i = 0; i < nw; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
    open_ = true;
    return true;
}

void EngramIoRing::drain_all() {
    std::unique_lock<std::mutex> lk(mu_);
    for (auto & sp : slots_) {
        if (!sp) { continue; }
        if (sp->state == EngramTicketState::Queued || sp->state == EngramTicketState::InFlight) {
            sp->cancel_req.store(true, std::memory_order_release);
            if (sp->state == EngramTicketState::InFlight) {
                sp->state = EngramTicketState::Cancelled;
            }
        }
    }
    while (!ready_q_.empty()) {
        const uint32_t idx = ready_q_.front();
        ready_q_.pop_front();
        Slot & s = *slots_[idx];
        if (s.state == EngramTicketState::Queued) {
            if (queued_count_ > 0) { --queued_count_; }
            ++cancelled_;
            if (s.table) { s.table->record_cancelled_ticket(); }
            release_slot_locked(s);
        }
    }
    cv_work_.notify_all();
    cv_done_.wait(lk, [&] { return in_flight_count_ == 0u; });
    for (auto & sp : slots_) {
        if (sp && (sp->state == EngramTicketState::Ready || sp->state == EngramTicketState::Drained)) {
            release_slot_locked(*sp);
        }
    }
}

void EngramIoRing::close() {
    if (!open_ && workers_.empty() && slots_.empty()) { return; }
    drain_all();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto & t : workers_) {
        if (t.joinable()) { t.join(); }
    }
    workers_.clear();
    // Slabs freed strictly AFTER every InFlight ticket reached Drained and workers joined.
    {
        std::lock_guard<std::mutex> lk(mu_);
        slots_.clear();
        ready_q_.clear();
        depth_ = 0;
        total_slab_bytes_ = 0;
        open_ = false;
    }
}

int32_t EngramIoRing::find_slot_locked(uint64_t ticket_id) const {
    if (ticket_id == 0) { return -1; }
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i] && slots_[i]->state != EngramTicketState::Free && slots_[i]->ticket_id == ticket_id) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void EngramIoRing::release_slot_locked(Slot & s) {
    s.state = EngramTicketState::Free;
    s.ticket_id = 0;
    s.table = nullptr;
    s.layer_hint = -1;
    s.priority = 0;
    s.cancel_req.store(false, std::memory_order_relaxed);
    s.ok = false;
    s.err.clear();
    s.result_bytes = 0;
    s.rows.clear();
}

uint64_t EngramIoRing::submit_prefetch(
        PleStorageTable * tbl,
        const uint64_t *  row_ids,
        size_t            count,
        int32_t           layer_hint,
        uint8_t           priority,
        std::string *     err_out) {
    if (!tbl || !tbl->is_open()) {
        if (err_out) { *err_out = "EngramIoRing closed or table not open"; }
        return 0;
    }
    if (count > max_rows_per_ticket_) {
        if (err_out) { *err_out = "EngramIoRing ticket exceeds max_rows_per_ticket"; }
        return 0;
    }
    if (tbl->row_bytes() != row_bytes_) {
        if (err_out) { *err_out = "EngramIoRing table row_bytes mismatch vs slab"; }
        return 0;
    }
    if (count > 0 && !row_ids) {
        if (err_out) { *err_out = "EngramIoRing submit_prefetch null row_ids"; }
        return 0;
    }
    uint64_t tid = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            if (err_out) { *err_out = "EngramIoRing closed or table not open"; }
            return 0;
        }
        int32_t free_idx = -1;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i]->state == EngramTicketState::Free) {
                free_idx = static_cast<int32_t>(i);
                break;
            }
        }
        if (free_idx < 0) {
            ++ring_full_rejects_;
            if (err_out) { *err_out = "EngramIoRing full"; }
            return 0;
        }
        Slot & s = *slots_[static_cast<size_t>(free_idx)];
        tid = next_ticket_id_++;
        if (next_ticket_id_ == 0) { next_ticket_id_ = 1; }
        s.ticket_id = tid;
        s.table = tbl;
        s.layer_hint = layer_hint;
        s.priority = priority;
        s.cancel_req.store(false, std::memory_order_release);
        s.ok = false;
        s.err.clear();
        s.result_bytes = count * static_cast<size_t>(row_bytes_);
        s.rows.assign(row_ids, row_ids + count);
        s.state = EngramTicketState::Queued;
        // Higher priority inserted closer to front; FIFO tie-break.
        auto pos = ready_q_.end();
        for (auto it = ready_q_.begin(); it != ready_q_.end(); ++it) {
            if (priority > slots_[*it]->priority) { pos = it; break; }
        }
        ready_q_.insert(pos, static_cast<uint32_t>(free_idx));
        ++queued_count_;
        ++submitted_;
    }
    cv_work_.notify_one();
    return tid;
}

void EngramIoRing::worker_loop() {
    for (;;) {
        uint32_t idx = 0;
        PleStorageTable * tbl = nullptr;
        uint8_t * slab_ptr = nullptr;
        size_t res_bytes = 0;
        std::vector<uint64_t> rows;
        std::atomic<bool> * cf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || !ready_q_.empty(); });
            if (stop_ && ready_q_.empty()) { return; }
            idx = ready_q_.front();
            ready_q_.pop_front();
            Slot & s = *slots_[idx];
            if (queued_count_ > 0) { --queued_count_; }
            if (s.state != EngramTicketState::Queued) { continue; }
            if (s.cancel_req.load(std::memory_order_acquire)) {
                ++cancelled_;
                if (s.table) { s.table->record_cancelled_ticket(); }
                s.state = EngramTicketState::Drained;
                cv_done_.notify_all();
                continue;
            }
            s.state = EngramTicketState::InFlight;
            ++in_flight_count_;
            tbl = s.table;
            slab_ptr = s.slab.data();
            res_bytes = s.result_bytes;
            rows = s.rows;
            cf = &s.cancel_req;
        }

        // Disk I/O strictly unlocked.
        std::string err;
        bool ok = false;
        if (!cf->load(std::memory_order_acquire) && tbl) {
            ok = tbl->gather_batch(rows.data(), rows.size(), slab_ptr, res_bytes, false, &err, cf);
        } else {
            err = "cancelled";
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot & s = *slots_[idx];
            if (in_flight_count_ > 0) { --in_flight_count_; }
            if (s.state == EngramTicketState::Cancelled || s.cancel_req.load(std::memory_order_acquire)) {
                ++cancelled_;
                if (tbl) { tbl->record_cancelled_ticket(); }
                s.ok = false;
                s.err = "cancelled";
                s.state = EngramTicketState::Drained;
            } else {
                s.ok = ok;
                s.err = std::move(err);
                if (ok) { ++completed_; } else { ++errors_; }
                s.state = EngramTicketState::Ready;
            }
            cv_done_.notify_all();
        }
    }
}

bool EngramIoRing::wait_ticket(
        uint64_t      ticket_id,
        uint8_t *     out_buf,
        size_t        out_bytes,
        bool *        cancelled_out,
        std::string * err_out) {
    if (cancelled_out) { *cancelled_out = false; }
    const uint64_t t0 = now_us_ring();
    bool ok = false;
    bool is_cancelled = false;
    std::string err;
    {
        std::unique_lock<std::mutex> lk(mu_);
        int32_t idx = find_slot_locked(ticket_id);
        if (idx < 0) {
            if (err_out) { *err_out = "EngramIoRing unknown or already retired ticket"; }
            return false;
        }
        cv_done_.wait(lk, [&] {
            const int32_t cur = find_slot_locked(ticket_id);
            if (cur < 0) { return true; }
            const auto st = slots_[static_cast<size_t>(cur)]->state;
            return st == EngramTicketState::Ready || st == EngramTicketState::Drained;
        });
        idx = find_slot_locked(ticket_id);
        if (idx < 0) {
            if (err_out) { *err_out = "EngramIoRing ticket retired during wait"; }
            return false;
        }
        Slot & s = *slots_[static_cast<size_t>(idx)];
        PleStorageTable * tbl = s.table;
        if (s.state == EngramTicketState::Drained) {
            is_cancelled = true;
            err = "cancelled";
        } else {
            ok = s.ok;
            err = std::move(s.err);
            if (ok && s.result_bytes > 0) {
                if (!out_buf || out_bytes < s.result_bytes) {
                    ok = false;
                    err = "EngramIoRing wait_ticket output buffer too small";
                } else {
                    std::memcpy(out_buf, s.slab.data(), s.result_bytes);
                }
            }
        }
        const uint64_t dt = now_us_ring() - t0;
        if (tbl) { tbl->record_ticket_wait_stall(dt); }
        release_slot_locked(s);
        ticket_wait_stall_us_ += dt;
    }
    if (is_cancelled) {
        if (cancelled_out) { *cancelled_out = true; }
        if (err_out) { *err_out = err; }
        return false;
    }
    if (!ok) {
        if (err_out) { *err_out = err.empty() ? "EngramIoRing ticket failed" : err; }
        return false;
    }
    return true;
}

bool EngramIoRing::cancel_ticket(uint64_t ticket_id) {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t idx = find_slot_locked(ticket_id);
    if (idx < 0) { return false; }
    Slot & s = *slots_[static_cast<size_t>(idx)];
    s.cancel_req.store(true, std::memory_order_release);
    if (s.state == EngramTicketState::Queued) {
        for (auto it = ready_q_.begin(); it != ready_q_.end(); ++it) {
            if (*it == static_cast<uint32_t>(idx)) { ready_q_.erase(it); break; }
        }
        if (queued_count_ > 0) { --queued_count_; }
        ++cancelled_;
        if (s.table) { s.table->record_cancelled_ticket(); }
        s.state = EngramTicketState::Drained;
        cv_done_.notify_all();
    } else if (s.state == EngramTicketState::InFlight) {
        s.state = EngramTicketState::Cancelled;
    }
    return true;
}

EngramTicketState EngramIoRing::ticket_state(uint64_t ticket_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t idx = find_slot_locked(ticket_id);
    return (idx < 0) ? EngramTicketState::Free : slots_[static_cast<size_t>(idx)]->state;
}

EngramIoRingStats EngramIoRing::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    EngramIoRingStats st{};
    st.submitted = submitted_;
    st.completed = completed_;
    st.cancelled = cancelled_;
    st.errors = errors_;
    st.ring_full_rejects = ring_full_rejects_;
    st.ticket_wait_stall_us = ticket_wait_stall_us_;
    st.queued = queued_count_;
    st.in_flight = in_flight_count_;
    st.depth = depth_;
    st.slab_bytes = total_slab_bytes_;
    return st;
}

} // namespace zwaan::native
