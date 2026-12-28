#pragma once
// Zwaan Bounded Async Engram / PLE Prefetch Ticket Ring (Z10F Section 4 C1b).
//
// Zero llama.cpp dependencies, zero ggml.h exposure, zero mandatory liburing dependency.
// Explicit ticket state machine:
//   Free -> Queued -> InFlight -> Ready -> Free
//   Queued   --cancel--> Drained -> Free
//   InFlight --cancel--> Cancelled -> (I/O finishes) -> Drained -> Free
//
// Lock discipline: ring mutex is NEVER held across disk I/O or destination buffer copies.
// close() cancels unstarted reads and strictly waits for every InFlight ticket to reach
// Drained before freeing pre-allocated slab memory (zero use-after-free).

#include "zwaan_ple_storage.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zwaan::native {

enum class EngramTicketState : uint8_t {
    Free      = 0,
    Queued    = 1,
    InFlight  = 2,
    Ready     = 3,
    Cancelled = 4,
    Drained   = 5,
};

struct EngramIoRingConfig {
    uint32_t depth               = 4u;    // default 4, hard cap 32
    uint32_t workers             = 1u;    // async coordinator threads (1..4)
    uint64_t max_rows_per_ticket = 256u;  // slab width in rows
    uint64_t row_bytes           = 0u;    // bytes per row for pre-allocated slab slots
};

struct EngramIoRingStats {
    uint64_t submitted            = 0;
    uint64_t completed            = 0;
    uint64_t cancelled            = 0;
    uint64_t errors               = 0;
    uint64_t ring_full_rejects    = 0;
    uint64_t ticket_wait_stall_us = 0;
    uint32_t queued               = 0;
    uint32_t in_flight            = 0;
    uint32_t depth                = 0;
    uint64_t slab_bytes           = 0;
};

class EngramIoRing {
public:
    static constexpr uint32_t kDefaultDepth = 4u;
    static constexpr uint32_t kMaxDepth     = 32u;

    EngramIoRing() = default;
    ~EngramIoRing();

    EngramIoRing(const EngramIoRing &) = delete;
    EngramIoRing & operator=(const EngramIoRing &) = delete;

    bool init(const EngramIoRingConfig & cfg, std::string * err_out = nullptr);
    void drain_all();
    void close();

    bool is_open() const { return open_; }
    uint32_t depth() const { return depth_; }

    // Submits non-blocking prefetch request. Returns monotonic ticket_id > 0, or 0 on ring-full/invalid.
    uint64_t submit_prefetch(
        PleStorageTable * tbl,
        const uint64_t *  row_ids,
        size_t            count,
        int32_t           layer_hint = -1,
        uint8_t           priority   = 0,
        std::string *     err_out    = nullptr);

    // Waits for ticket completion (or cancellation) and copies raw rows into out_buf.
    // Retires ticket cleanly back to Free before returning.
    bool wait_ticket(
        uint64_t      ticket_id,
        uint8_t *     out_buf,
        size_t        out_bytes,
        bool *        cancelled_out = nullptr,
        std::string * err_out       = nullptr);

    // Requests cancellation of a queued or in-flight ticket (never frees slab until Drained).
    bool cancel_ticket(uint64_t ticket_id);

    EngramTicketState ticket_state(uint64_t ticket_id) const;
    EngramIoRingStats stats() const;

private:
    struct Slot {
        EngramTicketState     state       = EngramTicketState::Free;
        uint64_t              ticket_id   = 0;
        PleStorageTable *     table       = nullptr;
        int32_t               layer_hint  = -1;
        uint8_t               priority    = 0;
        std::atomic<bool>     cancel_req{false};
        bool                  ok          = false;
        std::string           err;
        size_t                result_bytes = 0;
        std::vector<uint64_t> rows;
        std::vector<uint8_t>  slab; // pre-allocated to max_rows_per_ticket * row_bytes
    };

    void worker_loop();
    int32_t find_slot_locked(uint64_t ticket_id) const;
    void release_slot_locked(Slot & s);

    bool     open_                = false;
    uint32_t depth_               = 0;
    uint64_t max_rows_per_ticket_ = 0;
    uint64_t row_bytes_           = 0;
    uint64_t slab_slot_bytes_     = 0;
    uint64_t total_slab_bytes_    = 0;

    mutable std::mutex                mu_;
    std::condition_variable           cv_work_;
    std::condition_variable           cv_done_;
    bool                              stop_ = false;
    uint64_t                          next_ticket_id_ = 1;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::deque<uint32_t>              ready_q_; // slot indices prioritized by priority then FIFO
    std::vector<std::thread>          workers_;

    uint64_t submitted_            = 0;
    uint64_t completed_            = 0;
    uint64_t cancelled_            = 0;
    uint64_t errors_               = 0;
    uint64_t ring_full_rejects_    = 0;
    uint64_t ticket_wait_stall_us_ = 0;
    uint32_t queued_count_         = 0;
    uint32_t in_flight_count_      = 0;
};

} // namespace zwaan::native
