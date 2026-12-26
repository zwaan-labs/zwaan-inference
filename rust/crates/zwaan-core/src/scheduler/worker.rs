//! Dedicated OS worker thread owning `Scheduler<E>` and `!Sync` `NativeContext`.
//!
//! Callers interact exclusively through cloneable `SchedulerHandle` (`Send + Sync`):
//! - Zero global scheduler lock held across HTTP/SSE network I/O.
//! - Zero busy-spin CPU usage when idle (`Condvar` wakeup on submit/cancel/shutdown).
//! - Graceful shutdown drains or cancels remaining work and joins the worker thread cleanly.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::backend::BatchEngine;
use super::core::Scheduler;
use super::policy::SafetyFloorHeadroom;
use super::types::{
    AdmissionError, EventSink, RequestId, RequestSpec, SchedulerConfig, SchedulerSnapshot,
    SubmitError,
};

struct SubmitTicket {
    spec: RequestSpec,
    sink: Box<dyn EventSink>,
    reply: std::sync::mpsc::SyncSender<Result<RequestId, SubmitError>>,
}

struct SharedControl {
    inbox: VecDeque<SubmitTicket>,
    cancels: Vec<RequestId>,
    cancel_all: bool,
    shutdown: bool,
    snapshot: SchedulerSnapshot,
}

#[derive(Clone)]
pub struct SchedulerHandle {
    ctrl: Arc<(Mutex<SharedControl>, Condvar)>,
    shutting_down: Arc<AtomicBool>,
    max_inbox: usize,
}

impl SchedulerHandle {
    pub fn submit(
        &self,
        spec: RequestSpec,
        sink: Box<dyn EventSink>,
    ) -> Result<RequestId, SubmitError> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(SubmitError::Shutdown);
        }
        let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
        {
            let (lock, cv) = &*self.ctrl;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            if g.shutdown {
                return Err(SubmitError::Shutdown);
            }
            if g.inbox.len() >= self.max_inbox {
                return Err(SubmitError::Admission(AdmissionError::QueueFull {
                    capacity: self.max_inbox,
                }));
            }
            g.inbox.push_back(SubmitTicket {
                spec,
                sink,
                reply: rtx,
            });
            cv.notify_one();
        }
        rrx.recv().map_err(|_| SubmitError::Shutdown)?
    }

    pub fn cancel(&self, req_id: RequestId) {
        let (lock, cv) = &*self.ctrl;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.cancels.push(req_id);
        cv.notify_one();
    }

    pub fn cancel_all(&self) {
        let (lock, cv) = &*self.ctrl;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.cancel_all = true;
        cv.notify_one();
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        let (lock, _) = &*self.ctrl;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .clone()
    }

    /// Gracefully stop accepting new requests and let in-flight work drain to completion (Z10B-29).
    pub fn request_drain(&self) {
        self.shutting_down.store(true, Ordering::Release);
        let (lock, cv) = &*self.ctrl;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.shutdown = true;
        cv.notify_all();
    }

    pub fn request_shutdown(&self) {
        self.shutting_down.store(true, Ordering::Release);
        let (lock, cv) = &*self.ctrl;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.shutdown = true;
        g.cancel_all = true;
        cv.notify_all();
    }
}

pub struct SchedulerWorker {
    handle: SchedulerHandle,
    join: Option<JoinHandle<()>>,
}

impl SchedulerWorker {
    pub fn handle(&self) -> SchedulerHandle {
        self.handle.clone()
    }

    /// Drain in-flight requests cleanly before joining the worker thread (Z10B-29).
    pub fn drain(mut self) {
        self.handle.request_drain();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }

    pub fn shutdown(mut self) {
        self.handle.request_shutdown();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for SchedulerWorker {
    fn drop(&mut self) {
        self.handle.request_shutdown();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub fn start_scheduler_worker<E: BatchEngine + 'static>(
    engine: E,
    cfg: SchedulerConfig,
) -> Result<SchedulerWorker, String> {
    start_scheduler_worker_with_headroom(engine, cfg, None)
}

pub fn start_scheduler_worker_with_headroom<E: BatchEngine + 'static>(
    engine: E,
    cfg: SchedulerConfig,
    safety_floor_headroom: Option<Arc<SafetyFloorHeadroom>>,
) -> Result<SchedulerWorker, String> {
    let max_inbox = cfg.max_queue_depth.saturating_mul(2).max(4);
    let mut sched = Scheduler::new(engine, cfg)?;
    if let Some(headroom) = safety_floor_headroom {
        sched.set_safety_floor_headroom(headroom);
    }
    let initial_snap = sched.snapshot();
    let ctrl = Arc::new((
        Mutex::new(SharedControl {
            inbox: VecDeque::new(),
            cancels: Vec::new(),
            cancel_all: false,
            shutdown: false,
            snapshot: initial_snap,
        }),
        Condvar::new(),
    ));
    let shutting_down = Arc::new(AtomicBool::new(false));
    let shutting_down_bg = Arc::clone(&shutting_down);
    let ctrl_bg = Arc::clone(&ctrl);

    struct WorkerExitGuard {
        ctrl: Arc<(Mutex<SharedControl>, Condvar)>,
        shutting_down: Arc<AtomicBool>,
    }

    impl Drop for WorkerExitGuard {
        fn drop(&mut self) {
            // Ensure callers never deadlock in submit() if the worker thread panics or exits unexpectedly.
            self.shutting_down.store(true, Ordering::Release);
            let (lock, cv) = &*self.ctrl;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.shutdown = true;
            g.cancel_all = true;
            for t in g.inbox.drain(..) {
                let _ = t.reply.send(Err(SubmitError::Shutdown));
            }
            cv.notify_all();
        }
    }

    let join = thread::Builder::new()
        .name("zwaan-sched".to_string())
        .spawn(move || {
            let _exit_guard = WorkerExitGuard {
                ctrl: Arc::clone(&ctrl_bg),
                shutting_down: shutting_down_bg,
            };
            loop {
                let (tickets, cancels, cancel_all, shutdown) = {
                    let (lock, cv) = &*ctrl_bg;
                    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if !sched.has_pending_work()
                        && g.inbox.is_empty()
                        && g.cancels.is_empty()
                        && !g.cancel_all
                        && !g.shutdown
                    {
                        let (g2, _) = cv
                            .wait_timeout(g, Duration::from_millis(50))
                            .unwrap_or_else(|e| e.into_inner());
                        g = g2;
                    }
                    let tickets: Vec<SubmitTicket> = g.inbox.drain(..).collect();
                    let cancels: Vec<RequestId> = std::mem::take(&mut g.cancels);
                    let cancel_all = std::mem::take(&mut g.cancel_all);
                    let shutdown = g.shutdown;
                    (tickets, cancels, cancel_all, shutdown)
                };

                for t in tickets {
                    if shutdown {
                        let _ = t.reply.send(Err(SubmitError::Shutdown));
                        continue;
                    }
                    let res = sched.submit(t.spec, t.sink).map_err(SubmitError::Admission);
                    let _ = t.reply.send(res);
                }

                if cancel_all {
                    sched.cancel_all();
                } else {
                    for rid in cancels {
                        sched.cancel(rid);
                    }
                }

                let did_work = sched.step();

                {
                    let (lock, _) = &*ctrl_bg;
                    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                    g.snapshot = sched.snapshot();
                }

                if shutdown && !sched.has_pending_work() {
                    break;
                }
                if !did_work && sched.has_pending_work() {
                    // Brief backoff when all active requests are paused by slow consumers.
                    let (lock, cv) = &*ctrl_bg;
                    let g = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if g.inbox.is_empty() && g.cancels.is_empty() && !g.cancel_all {
                        let _ = cv.wait_timeout(g, Duration::from_millis(2));
                    }
                }
            }
        })
        .map_err(|e| format!("failed to spawn zwaan-sched thread: {e}"))?;

    Ok(SchedulerWorker {
        handle: SchedulerHandle {
            ctrl,
            shutting_down,
            max_inbox,
        },
        join: Some(join),
    })
}
