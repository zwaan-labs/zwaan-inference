# Zwaan Inference Engine — End-to-End Architecture Atlas (Z10-A.1)

> **Snapshot**: `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` | **Product**: `0.1.0-beta.5` (`include/zwaan_engine.h:80`) | **C ABI**: `v1` (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `include/zwaan_engine.h:78`) | **GGML Pin**: `1579b02545274244eb159d204218d8dfab37baf0` (zero `libllama`, zero `libgomp` in production builds; CUDA/local Z6–Z7 unpatched, whereas CPU CI/release workflows and `scripts/build_backend.sh:162` apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`).
>
> **Companion Module Atlases**:
> - Control plane, serving, planner, scheduler, prefix cache, telemetry: [01a-atlas-control-plane-and-serving.md](file:///home/zwannfrederick/Masa%C3%BCst%C3%BC/Sektor/Coding/mamba%20fix/scratch/wt-zwaan-z10a-research/docs/research/z10a/01a-atlas-control-plane-and-serving.md)
> - Native C++ runtime, C ABI internals, loaders, KV/MoE/PLE, backends: [01b-atlas-native-engine-and-backends.md](file:///home/zwannfrederick/Masa%C3%BCst%C3%BC/Sektor/Coding/mamba%20fix/scratch/wt-zwaan-z10a-research/docs/research/z10a/01b-atlas-native-engine-and-backends.md)
>
> **Audit Scope**: Static source-code atlas only; no production code modified, no HW lock acquired, no commits. Claims marked `[UNVERIFIED]` require runtime execution or external hardware gates. Active cross-swarm impacts from `scratch/global-coordination/handoffs/{z77-to-z8,z77-to-z9,z77-to-z10a}-issues.json` and `ownership.json` carry `[RE-AUDIT AFTER Z7.7/Z8/Z9]` markers.

---

## 1. Master 27-Subsystem Index

| # | Subsystem | Primary Source Files (`wt-zwaan-z10a-research`) | Layer | Atlas Doc | Active Re-Audit Marker |
|---|---|---|---|---|---|
| 1 | CLI / Python / HTTP entry points | `zwaan/{__init__,native,_native_abi,client,_cli}.py`, `rust/crates/zwaan-cli/src/*`, `rust/crates/zwaand/src/*` | Python / Rust | `01a` | `[RE-AUDIT AFTER Z7.7: lock.rs, api_models.rs, inprocess_plan.rs, serving_ext.rs]` `[RE-AUDIT AFTER Z9: #45]` |
| 2 | Rust control plane | `rust/crates/zwaan-core/src/{lib,config,gguf,gguf_reader,model_registry,calibration,capabilities,p3_profiles,lora,npz}.rs`, `engine/*`, `command/*` | Rust | `01a` | `[RE-AUDIT AFTER Z7.7: config.rs, command/mod.rs, golden_fixtures.rs]` |
| 3 | Hardware discovery | `rust/crates/zwaan-core/src/hw_discovery/{mod,gpu,bandwidth,affinity,isa,macos_cpu,windows_cpu,providers}.rs` | Rust | `01a` | `[RE-AUDIT AFTER Z7.7: #69 desktop_session]` `[Z10-A: #29 Rust has DDR sweep only; C++ zwaan_adaptive_exec.h:206-242 has pinned H2D-only probe]` |
| 4 | Model loader | `engine/src/{zwaan_weight_loader,zwaan_repack_loader,zwaan_gguf_loader}.cpp` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: zwaan_gguf_loader.cpp 966L split watchlist]` |
| 5 | GGUF metadata handling | `engine/src/{zwaan_gguf_kv,zwaan_gguf_digest}.cpp`, `engine/src/zwaan_gguf_internal.h` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: #51/#55 metadata extensions]` |
| 6 | Architecture dispatch | `engine/src/{zwaan_arch_desc,zwaan_arch_hybrid_desc,zwaan_arch_ops}.cpp` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: #26/#51/#52/#53/#55]` |
| 7 | Tokenizer | `engine/src/zwaan_tokenizer.cpp`, `engine/src/zwaan_unicode_tables.h` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: #54 multi-family tokenizers & templates]` |
| 8 | Planner & memory admission | `rust/crates/zwaan-core/src/planner/*`, `vram_planner.rs`, `engine/src/zwaan_memory_estimate.cpp`, `engine/include_internal/zwaan_admission.h` | Rust / C++ | `01a` + `01b` | `[RE-AUDIT AFTER Z7.7: planner/{mod,native_plan}.rs, #96]` `[RE-AUDIT AFTER Z8: #28]` |
| 9 | Memory allocator | `engine/src/{zwaan_buffer_pool,zwaan_paged_kv_alloc}.cpp` | Native C++ | `01b` | `[RE-AUDIT AFTER Z9: #30 block-table eval]` |
| 10 | Tensor placement | `engine/src/zwaan_residency.cpp`, `rust/crates/zwaan-core/src/planner/native_plan.rs`, `engine/src/zwaan_moe_split_*.cpp` | Rust / C++ | `01a` + `01b` | `[RE-AUDIT AFTER Z7.7: native_plan.rs]` `[RE-AUDIT AFTER Z8: #28/#96]` |
| 11 | Native runtime | `engine/src/{zwaan_qwen2_create,zwaan_qwen2_eval,zwaan_qwen2_eval_split,zwaan_qwen2_lifecycle_seq,zwaan_qwen2_runner,zwaan_sampling}.cpp` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: zwaan_qwen2_lifecycle_seq.cpp 992L watchlist]` |
| 12 | C ABI boundaries | `include/zwaan_engine.h`, `engine/src/zwaan_native_abi_{lifecycle,exec}.cpp`, `engine/src/zwaan_native_abi_internal.h`, `llama_ref_*`, `argus_abi_compat.cpp` | C ABI / C++ | `01` + `01b` | `[RE-AUDIT AFTER Z8: #28/#96 G3 dense guard]` `[RE-AUDIT AFTER Z9: ABI gates #1/#2/#3]` |
| 13 | GGML backend | `engine/cmake/ggml_substrate/{CMakeLists.txt,platform/macos.cmake}`, `engine/include_internal/{zwaan_backend,zwaan_backend_loader,zwaan_platform}.h` | CMake / C++ | `01b` | `[RE-AUDIT AFTER Z7.7: #69 CUDA 13.x DLL guidance]` |
| 14 | CUDA execution | `engine/src/{zwaan_qwen2_create,zwaan_qwen2_eval,zwaan_moe_split_*}.cpp`, `zwaan_backend_loader.h`, GGML CUDA plugin | C++ / GGML | `01b` | `[Z10-A: #34 graph buckets, #35 FA FP16 acc, #36 MMQ initcheck]` |
| 15 | CPU kernels & ISA | `engine/src/zwaan_cpu_isa.cpp`, `engine/include_internal/zwaan_cpu_isa.h`, GGML CPU plugin | C++ / GGML | `01b` | `[Z10-A: #33 PGO/LTO/VNNI, #69 L6 MSVC expf]` |
| 16 | Thread pool | `engine/include_internal/zwaan_cpu_threadpool.h`, `engine/src/zwaan_qwen2_eval.cpp` | Native C++ | `01b` | `[Z10-A: #33 Z6.7 SMT/poll/affinity follow-ups]` |
| 17 | Graph construction | `engine/src/{zwaan_qwen2_graph,zwaan_qwen2_layer_major,zwaan_moe_split_graphs,zwaan_moe_split_hybrid_graphs,zwaan_moe_split_prefill}.cpp` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: #52 prune_shared, #53 ops, #55 looped/HC]` |
| 18 | Attention | `engine/src/{zwaan_qwen2_runner,zwaan_hybrid_ops,zwaan_qsa_ops}.cpp`, `engine/include_internal/zwaan_kv_policy.h` | Native C++ | `01b` | `[RE-AUDIT AFTER Z7.7: Z77-FAOFF-01]` `[RE-AUDIT AFTER Z8: #51 MLA, #53 sinks]` |
| 19 | KV cache & recurrent state | `engine/src/zwaan_kv_cache.cpp`, `zwaan_paged_kv_{alloc,caps,compact,migrate,seq,share}.cpp`, `zwaan_recurrent_{state,checkpoint}.cpp`, `zwaan_state_compat.h` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: #27/#51/#52]` `[RE-AUDIT AFTER Z9: #30/#31]` |
| 20 | MoE routing & streaming | `engine/src/zwaan_moe_split_*.cpp`, `zwaan_moe_streamer.cpp`, `engine/include_internal/{zwaan_moe_streaming,zwaan_routing_trace}.h` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: #28 G4 MoE ABI wiring, #53 routing]` |
| 21 | Expert cache & PLE storage | `engine/src/{zwaan_expert_cache,zwaan_expert_cache_lfu,zwaan_ple_storage,zwaan_ple_io,zwaan_ple_io_platform}.cpp` | Native C++ | `01b` | `[RE-AUDIT AFTER Z8: BRANCH-PLE-01 f2b3614]` `[Z10-A: BENNY-9.3]` |
| 22 | Scheduler | `rust/crates/zwaan-core/src/scheduler/{mod,admission,backend,hardware,policy,preemption,types,worker}.rs`, `core/*` | Rust | `01a` | `[RE-AUDIT AFTER Z9: #45 multi-req parity]` |
| 23 | Prefix cache | `rust/crates/zwaan-core/src/scheduler/prefix_cache/{mod,trie,types}.rs` | Rust | `01a` | `[RE-AUDIT AFTER Z9: #30/#45 ABI gate #2 isolation_domain]` |
| 24 | Closed-loop controller | `rust/crates/zwaan-core/src/adaptive_control/{mod,controller}.rs`, `safety_floor.rs`, `engine/src/zwaan_residency.cpp` | Rust / C++ | `01a` + `01b` | `[Z10-A: controller interaction audit]` |
| 25 | Telemetry | `rust/crates/zwaan-core/src/telemetry/{mod,gpu,linux,macos,windows}.rs`, `zwaand/src/metrics.rs` | Rust | `01a` | `[RE-AUDIT AFTER Z7.7: #69 telemetry parity]` |
| 26 | Error handling | `zwaan_engine.h`, `zwaan_native_abi_*.cpp`, `rust/crates/zwaan-core/src/{error,engine/types}.rs`, `zwaand/src/{api,auth,body_limit}.rs` | All | `01a` + `01b` | `[RE-AUDIT AFTER Z7.7: READY_UNEXPECTED admission]` |
| 27 | Shutdown & cleanup | `zwaand/src/{main,lock,api,supervisor}.rs`, `engine/mod.rs`, `zwaan_qwen2_runner.cpp`, `zwaan_native_abi_lifecycle.cpp` | All | `01a` + `01b` | `[RE-AUDIT AFTER Z7.7: lock.rs Flock Drop race]` |

---

## 2. Shared Library Topology & Build Boundaries

From `engine/CMakeLists.txt:13-310`:
- **Production default** (`ZWAAN_BUILD_REFERENCE=OFF`, `ZWAAN_BUILD_LEGACY_ARGUS_LIBS=OFF`):
  - `libzwaan_native_core.so` (`engine/CMakeLists.txt:71-78,186-189`): GGUF loader/KV/digest, buffer pool, CPU ISA, residency. Links `ggml-base`.
  - `libzwaan_native_runtime.so` (`engine/CMakeLists.txt:87-125,191-194`): arch descriptors/ops, hybrid/QSA ops, memory estimate, PLE storage/I/O, MoE streamer/expert cache/split executors, repack & weight loaders, KV/recurrent/paged KV, Qwen2 runner/graph/eval/layer-major/create/lifecycle, sampling, tokenizer. Links `zwaan_native_core`, `ggml`, `ggml-base`, `dl`.
  - `libzwaan_native_engine.so` (`engine/CMakeLists.txt:134-137,196-202`): `-fvisibility=hidden`, exports the 47 canonical `ZWAAN_API` symbols (`zwaan_native_abi_lifecycle.cpp`, `zwaan_native_abi_exec.cpp`). Links `zwaan_native_runtime`, `zwaan_native_core`, `ggml`, `ggml-base`, `dl`.
- **GGML substrate** (`engine/cmake/ggml_substrate/CMakeLists.txt:1-28`): standalone wrapper with `GGML_BACKEND_DL=ON` emitting `libggml-cpu.*`, `libggml-cuda.*`, etc. into a single dir with `$ORIGIN:$ORIGIN/../../zwaan/_lib` RPATH (`:19-21`). Dynamic plugin discovery runs once via `ensure_ggml_backends_loaded()` (`zwaan_backend_loader.h:294-396`).
- **Deprecated / Transition targets** (excluded from production wheels; `[RE-AUDIT AFTER Z8: #43 G5 retirement]`):
  - `ZWAAN_BUILD_REFERENCE=ON` (`engine/CMakeLists.txt:257-292`): `libzwaan_engine.so` wrapping `llama_ref_{lifecycle,exec}.cpp` + `libllama` + `argus_cache/csrc/` (24 files).
  - `ZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON` (`engine/CMakeLists.txt:206-253,294-309`): adds `argus_abi_compat.cpp` (35 `ARGUS_API` shims) and `libargus_{native_core,native_runtime,native_engine,engine}.so`.

---

## 3. End-to-End Architecture Diagrams

### 3.1 Component / Dependency Graph

```mermaid
flowchart TB
    subgraph Clients["External Clients & Entry Points"]
        CLI["zwaan-cli (Rust binary)"]
        PY["Python SDK (zwaan/native.py, client.py, _cli.py)"]
        HTTP["OpenAI / Zwaan HTTP Clients"]
    end

    subgraph Daemon["zwaand (Rust Axum Daemon)"]
        API["api.rs (Routes, Auth, Body Limit, X-Request-Id)"]
        LOCK["lock.rs (InstanceLock flock / share_mode=0)"]
        INP["inprocess.rs & inprocess_plan.rs"]
        SUP["supervisor.rs (Legacy Subprocess Path)"]
        MET["metrics.rs (/metrics, /api/metrics)"]
    end

    subgraph Core["zwaan-core (Rust Control Plane)"]
        HW["hw_discovery/* (CPU, GPU/NVML, DDR Sweep)"]
        PLAN["planner/* & vram_planner.rs"]
        SCHED["scheduler/* (Worker Thread, Admission, Policy)"]
        PFX["scheduler/prefix_cache/* (Radix Trie)"]
        CTRL["adaptive_control/* & safety_floor.rs"]
        TEL["telemetry/* (Linux/macOS/Windows/GPU)"]
        FFI["engine/{mod,ffi,types}.rs (libloading RAII)"]
    end

    subgraph ABI["Frozen C ABI v1 (include/zwaan_engine.h — 47 zwaan_* symbols)"]
        NABI["libzwaan_native_engine (zwaan_native_abi_{lifecycle,exec}.cpp)"]
        REF["Optional: libzwaan_engine (llama_ref_* — 41/47, G5 #43)"]
        COMPAT["Optional: argus_abi_compat.cpp (35 ARGUS_API, G5 #43)"]
    end

    subgraph Runtime["libzwaan_native_runtime & libzwaan_native_core"]
        LOAD["GGUF/Weight/Repack Loaders & Digest"]
        ARCH["arch_desc / hybrid_desc / arch_ops / tokenizer"]
        MEM["buffer_pool / memory_estimate / residency"]
        RUN["Qwen2Runner (create, eval, eval_split, layer_major, lifecycle_seq)"]
        KV["KV (Contiguous + Paged + RecurrentStateStore)"]
        MOE["MoE (Streamer, ExpertCache LRU/LFU, Split Exec)"]
        PLE["PLE Storage & Sorted pread I/O"]
        TP["CpuThreadpool & cpu_isa (SIGILL/SEH)"]
    end

    subgraph Sub["GGML Substrate (Pin 1579b02; CPU CI/build pr33386, CUDA unpatched)"]
        GB["libggml / libggml-base"]
        GCPU["libggml-cpu (GGML_BACKEND_DL plugin)"]
        GGPU["libggml-cuda / metal / vulkan / rocm plugin"]
    end

    HTTP --> API
    CLI --> Core
    CLI --> HTTP
    PY -->|"ctypes (39/47 syms)"| NABI
    PY --> HTTP

    API --> LOCK
    API --> INP
    API --> SUP
    API --> MET
    INP --> PLAN
    INP --> SCHED
    INP --> FFI
    SCHED --> PFX
    SCHED --> CTRL
    SCHED --> FFI
    PLAN --> HW
    CTRL --> TEL
    CTRL --> SCHED
    MET --> TEL

    FFI -->|"dlopen / LoadLibrary (47/47 syms)"| NABI
    FFI -.->|"opt-in Reference only"| REF
    COMPAT -.->|"forwards 35 syms"| NABI

    NABI --> RUN
    NABI --> LOAD
    NABI --> ARCH
    RUN --> MEM
    RUN --> KV
    RUN --> MOE
    RUN --> PLE
    RUN --> TP
    LOAD --> GB
    RUN --> GB
    TP --> GCPU
    RUN --> GGPU
    MOE --> GGPU
    KV --> GGPU
    MOE --> GCPU
```

### 3.2 End-to-End Request & Inference Data-Flow Sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as "Client (HTTP / CLI)"
    participant D as "zwaand api.rs"
    participant I as "inprocess.rs / inprocess_plan.rs"
    participant P as "planner (plan_native_placement)"
    participant S as "SchedulerHandle & Worker Thread"
    participant X as "prefix_cache (Radix Trie)"
    participant F as "zwaan-core engine/ffi.rs"
    participant A as "C ABI (zwaan_native_abi_*)"
    participant R as "Qwen2Runner (eval_ubatch)"
    participant G as "GGML sched + CUDA/CPU"

    C->>D: "POST /v1/chat/completions (X-Request-Id, Bearer auth)"
    D->>D: "auth + body_limit + draining check + semaphore permit"
    D->>I: "Dispatch request (cancel_flag, timeout)"
    Note over I,P: "On model load / switch (api.rs -> inprocess.rs:522-582)"
    I->>P: "plan_native_placement(cfg, gpu, free_ram, model_path)"
    P-->>I: "NativePlan (n_gpu_layers, kv_type, paged caps, reserve)"
    I->>F: "zwaan_model_load + zwaan_context_create(_paged)"
    F->>A: "dlopen libzwaan_native_engine -> C ABI v1"
    A-->>F: "Opaque handles (engine, model, ctx)"

    Note over I,S: "Per-request inference path"
    I->>F: "zwaan_tokenize (spawn_blocking, inprocess.rs:774)"
    I->>S: "handle.submit(RequestSpec, EventSink) (inprocess.rs:792)"
    S->>X: "Prefix lookup (12-field key, isolation_domain=None default)"
    X-->>S: "Hit / split / miss (Z9 gate #2 blocks HTTP cross-req KV reuse)"
    S->>F: "zwaan_eval_prefill / zwaan_eval_decode / zwaan_eval_batch"
    F->>A: "Exception firewall + POD struct_size/abi_version check"
    A->>R: "Qwen2Runner::eval_seq_tokens / eval_ubatch"
    R->>R: "Prepare KV/Recurrent tx plan + cancel check + threadpool pause guard"
    R->>G: "Build or reuse graph + async H2D from PinnedHostBuf + compute_async"
    G-->>R: "Async D2H (8B argmax+sum OR full logits) + sched_synchronize"
    R->>R: "Commit KV/Recurrent/QSA plan, release exec_pins, bump generation"
    A-->>F: "ZWAAN_STATUS_OK (or rolled-back error / CONTEXT_INVALID)"
    F->>A: "zwaan_sample_next(_ex) / borrowed LogitsView"
    S-->>D: "EventSink token piece stream (mpsc)"
    D-->>C: "SSE chunks / JSON completion + X-Request-Id"
```

### 3.3 Memory Ownership & Buffer Lifetime Diagram

```mermaid
flowchart LR
    subgraph RustHandles["Rust Ownership Chain (engine/mod.rs:34-708)"]
        CTX["NativeContext (Send, !Sync) + LogitsView&lt;'ctx&gt; borrow"]
        CTOK["CancelToken (Arc&lt;CancelState&gt;, mutex-cleared raw ptr)"]
        MOD["NativeModel (Arc&lt;ModelInner&gt;, Send+Sync)"]
        ENG["NativeEngine (Arc&lt;EngineInner&gt;, Send+Sync)"]
        LIB["ZwaanEngineSymbols._lib (Library dropped last)"]
        CTX -->|"Arc clone"| MOD
        CTX -->|"drop clears handle first"| CTOK
        MOD -->|"Arc clone"| ENG
        ENG -->|"field order: raw freed before _lib"| LIB
    end

    subgraph HostMem["Host Memory Tiers (Native C++)"]
        MMAP["GGUF File Mapping (mmap zero-copy, lazy page fault)"]
        PREAD["Non-mmap Packed CPU Weight Buf (pread_exact)"]
        REPACK["CPU_REPACK Anon Buffer (ZWAAN_CPU_REPACK, default OFF)"]
        PLEBUF["PleStorageTable Bounded Row Cache (sorted pread / O_DIRECT)"]
        PINNED["21x PinnedHostBuf (CUDA_Host; unpinned on CPU/UMA)"]
        META["graph_meta_buf_ (256 x 64B bucket headroom, create.cpp:675)"]
    end

    subgraph DevMem["CUDA / GPU VRAM Tiers (Owned by Model or Context)"]
        WDEV["Immutable Model Weights (NativeWeightModel)"]
        KVC["Contiguous NativeKvCache OR PagedKvCache Slabs (ZwaanBufferPool)"]
        REC["RecurrentStateStore (O(1) SSM/conv/QSA kpool)"]
        WS["ggml_backend_sched Compute Workspace (reserved create.cpp:701)"]
        EC["ExpertCache Arena + Stage Buf (LRU/LFU, dynamic VRAM reserve)"]
        SIO["Split-Exec io_buf_ / pin_buf_ (+ cpu_io_buf_ on host)"]
        STRM["NativeMoEStreamer Staging Ring (P3, C++ internal only)"]
    end

    subgraph Lifetime["Borrow & Destruction Rules"]
        L1["Model owns MMAP / PREAD / REPACK / WDEV (immutable after load)"]
        L2["Context owns PINNED / META / PLEBUF / KVC / REC / WS / EC / SIO / STRM"]
        L3["Borrowed logits pointer valid ONLY until next eval/rollback/reset/free"]
        L4["NativeContext::drop clears CancelState -> zwaan_context_free -> ~Qwen2Runner"]
    end

    MOD -.-> L1
    CTX -.-> L2
    CTX -.-> L3
    CTOK -.-> L4
```

### 3.4 Synchronization & Conditional Execution Path Flowchart

```mermaid
flowchart TD
    subgraph SyncMap["Cross-Layer Synchronization Primitives"]
        direction LR
        SZ1["zwaand: InstanceLock (flock / share_mode=0) — RE-AUDIT Z7.7"]
        SZ2["zwaand: RwLock(config/telemetry/cache/loaded), Semaphore(queue), Mutex(slot/switch), AtomicBool(draining)"]
        SZ3["Scheduler: SchedulerHandle (Mutex&lt;SharedControl&gt;, Condvar) — zero lock across HTTP I/O"]
        SZ4["Pressure: SafetyFloorHeadroom even/odd seqlock (writer_lock Mutex + Release/Acquire fence)"]
        SZ5["FFI/ABI: CancelState::handle Mutex + atomic cancel_flag_; g_init_mu; s_mod_mu"]
        SZ6["Runner: SingleThreadOwner; cb_mu_ + cb_inflight_ teardown barrier; ScopedThreadpoolPause"]
        SZ7["Async Pools: ExpertCache promo_mu_/CV + per-slot use/ready events; PleStorageTable cache_mu_/pf_mu_/CV"]
        SZ8["State Pools: ZwaanBufferPool::mu_; PagedKvCache::mu_; RecurrentStateStore::mu_; gguf_loader::mu"]
    end

    ENTRY["Qwen2Runner::eval_ubatch (zwaan_qwen2_eval.cpp:86)"]
    ENTRY --> OWN{"SingleThreadOwner &amp;&amp; !invalidated_?"}
    OWN -->|"No"| ERR1["ContextInvalid / InternalError"]
    OWN -->|"Yes"| KVMODE{"cfg_.paged_kv?"}

    KVMODE -->|"true"| PKV["pkv_.prepare_batch_write (exec_pins)"]
    KVMODE -->|"false"| CKV["kv_.prepare_batch_write"]
    PKV --> HYB{"is_hybrid_?"}
    CKV --> HYB

    HYB -->|"Yes"| REC["Optional tier migrate + recr_.prepare_batch_write"]
    HYB -->|"No"| CAN
    REC --> CAN{"check_aborted()?"}
    CAN -->|"Yes"| ABT["abort_active_plan() -> Cancelled"]
    CAN -->|"No"| TP["ScopedThreadpoolPause (persistent pool; poll=5 or 0 at n>=logical)"]

    TP --> OO{"op_offload_mode == Auto &amp;&amp; cpu_exp_bytes_ > 0 &amp;&amp; !qsa_active_?"}
    OO -->|"Yes"| OOSW["estimate_op_offload -> maybe recreate_sched()"]
    OO -->|"No"| VGUARD
    OOSW --> VGUARD["VRAM reserve guard (prefill or every 16 decode steps)"]

    VGUARD --> LM{"moe_streamer_ enabled &amp;&amp; !need_eval_cb &amp;&amp; (LayerMajor || (Mixed &amp;&amp; n>1))?"}
    LM -->|"Yes"| LMEVAL["eval_ubatch_layer_major (P3 double-buf DMA)"]
    LM -->|"No"| SPLIT{"n_tokens == 1 vs > 1?"}

    SPLIT -->|"n == 1"| SDEC["try_eval_split_decode (hybrid or non-hybrid ExpertCache)"]
    SPLIT -->|"n > 1"| SPRE["try_eval_split_prefill"]
    SDEC -->|"Handled"| DONE
    SPRE -->|"Handled"| DONE
    SDEC -->|"Declined"| GRAPH
    SPRE -->|"Declined"| GRAPH

    GRAPH{"reusing_cached (n==1, out==1, !need_eval_cb, QSA match)?"}
    GRAPH -->|"Yes"| EXEC["Reuse cached_decode_ graph"]
    GRAPH -->|"No"| BUILD["build_graph (FA vs Standard; QSA; SWA; IMRoPE) + sched_alloc_graph"]
    BUILD -->|"alloc fail &amp; Auto oo"| FALL["Fallback recreate_sched(false) &amp; retry"]
    BUILD -->|"OK"| EXEC
    FALL -->|"OK"| EXEC

    EXEC --> IO["set_input_pinned (async H2D) -> ggml_backend_sched_graph_compute_async"]
    IO --> ARG{"use_gpu_argmax (out==1 &amp;&amp; !need_eval_cb)?"}
    ARG -->|"Yes"| D2H8["Async D2H 8B (argmax i32 + sum f32); logits stay on GPU"]
    ARG -->|"No"| D2HF["Async D2H full logits into pinned_logits_"]
    D2H8 --> SYNC["Single ggml_backend_sched_synchronize(sched_)"]
    D2HF --> SYNC

    SYNC --> RES{"aborted || st != SUCCESS?"}
    RES -->|"Yes &amp; overwrite"| INV["invalidated_=true (release_pins_only) -> ContextInvalid"]
    RES -->|"Yes &amp; !overwrite"| RBK["abort_active_plan() -> rollback KV/recurrent"]
    RES -->|"No"| DONE["Commit KV/recurrent/QSA, release exec_pins, logits_generation_++"]
```

**Attention Selection Branch (at `Qwen2Runner::create`, `zwaan_qwen2_runner.cpp:254-343`)**: probes `ggml_backend_supports_op(attn_be, ggml_flash_attn_ext)` across every unique `kv_source_layer == -1` layer (disables FA if any effective KV layer is `F32`, `:269,274`); `zwaan_resolve_attention_policy` enforces fail-closed rejection if `FlashAttn` is explicitly requested but unsupported (e.g. Metal 2 / wide head), or if `Standard` is requested with quantized V cache (`:313-333`); `Auto` falls back to `Standard` with stderr diagnostic (`:334-340`).

---

## 4. Complete 47-Symbol C ABI v1 Master Matrix

Column legend: **Hdr** = `include/zwaan_engine.h` line; **Native** = `zwaan_native_abi_lifecycle.cpp` (`lc`) / `zwaan_native_abi_exec.cpp` (`ex`); **Ref** = `llama_ref_lifecycle.cpp` (`lc`) / `llama_ref_exec.cpp` (`ex`); **Argus** = `argus_abi_compat.cpp` (`ARGUS_API` line); **Rust FFI** = `rust/crates/zwaan-core/src/engine/ffi.rs` (`req` via `sym!`, `opt` via `opt_sym!`); **Py** = `zwaan/native.py` (`ctypes` binding line).

Totals verified at `6c909ff7`: **Header = 47**, **Native = 47/47**, **Ref = 41/47**, **Argus compat = 35/47**, **Rust FFI = 47/47 (35 req + 12 opt)**, **Python ctypes = 39/47**.

| # | Symbol | Hdr | Native | Ref | Argus | Rust FFI | Py | Notes / Gaps |
|---:|---|---:|---|---|---|---|---:|---|
| 1 | `zwaan_engine_default_params` | 384 | `lc:75` | `lc:147` | `33` | `req:588` | 281 | POD init (`struct_size`, `abi_version=1`) |
| 2 | `zwaan_model_default_params` | 385 | `lc:84` | `lc:156` | `40` | `req:592` | 282 | `n_gpu_layers=99`, `n_cpu_moe=-1` |
| 3 | `zwaan_context_default_params` | 386 | `lc:95` | `lc:172` | `47` | `req:596` | 283 | `n_ctx=2048`, `n_threads=4`, `flash_attn=true`, `f16` KV |
| 4 | `zwaan_paged_kv_default_params` | 387 | `lc:470` | — | — | `opt:653` | 330 | `block_size=16`, `enable_prefix_cache=true` |
| 5 | `zwaan_sampling_default_params` | 388 | `lc:114` | `lc:205` | `54` | `req:600` | 284 | Greedy default (`temp=0.0f`) |
| 6 | `zwaan_sampling_ex_default_params` | 389 | `lc:128` | `lc:219` | — | `opt:643` | 286 | Wraps `base` + freq/pres/stop |
| 7 | `zwaan_engine_abi_version` | 393 | `lc:141` | `lc:234` | `61` | `req:577` | 276 | Returns `1u` |
| 8 | `zwaan_status_name` | 394 | `lc:145` | `lc:238` | `65` | `req:604` | 277 | Argus omits `ZWAAN_STATUS_` prefix |
| 9 | `zwaan_last_error_message` | 395 | `lc:162` | `lc:255` | `82` | `req:605` | 279 | TLS UTF-8 string (`g_last_error`) |
| 10 | `zwaan_clear_last_error` | 396 | `lc:166` | `lc:259` | `86` | `req:606` | — | Not bound in Python |
| 11 | `zwaan_engine_create` | 400 | `lc:170` | `lc:265` | `90` | `req:607` | 288 | Sets 4/9 cap flags (`lc:194-197`); global `quiet_ggml_log_cb` |
| 12 | `zwaan_engine_free` | 404 | `lc:223` | `lc:303` | `98` | `req:608` | 290 | Decrements `g_engine_refcount`; does NOT unload backends |
| 13 | `zwaan_engine_get_capabilities` | 406 | `lc:232` | `lc:324` | `102` | `req:610` | 291 | Reports `"zwaan_native"` + primary backend |
| 14 | `zwaan_engine_discover_devices` | 410 | `lc:255` | `lc:357` | `110` | `req:614` | 293 | Dedupes physical GPUs + enumerates CPU |
| 15 | `zwaan_model_load` | 418 | `lc:327` | `lc:432` | `122` | `req:617` | 296 | `[RE-AUDIT AFTER Z8: #28/#96]` rejects `n_cpu_moe>=0` / overrides (`lc:343-345`) |
| 16 | `zwaan_model_free` | 424 | `lc:428` | `lc:551` | `134` | `req:618` | 298 | Safe no-op on NULL |
| 17 | `zwaan_model_get_info` | 426 | `lc:433` | `lc:575` | `138` | `req:619` | 299 | Populates `n_experts`, recurrent/indexer/PLE flags (`lc:448-458`) |
| 18 | `zwaan_context_create` | 432 | `lc:557` | `lc:621` | `146` | `req:620` | 302 | `[RE-AUDIT AFTER Z8: #28]` rejects P3 & `adaptive_mtp` (`lc:500-507`) |
| 19 | `zwaan_context_free` | 437 | `lc:594` | `lc:700` | `156` | `req:621` | 304 | Runs `~Qwen2Runner()` teardown barrier |
| 20 | `zwaan_context_is_invalid` | 439 | `lc:599` | `lc:736` | `160` | `req:622` | — | Not bound in Python; returns `true` for NULL |
| 21 | `zwaan_context_reset` | 441 | `lc:604` | `lc:740` | `164` | `req:623` | 305 | Clears context KV/recurrent state |
| 22 | `zwaan_context_cancel` | 444 | `lc:620` | `lc:764` | `169` | `req:624` | — | Lock-free atomic; not bound in Python |
| 23 | `zwaan_context_reset_cancel` | 445 | `lc:625` | `lc:770` | `173` | `req:626` | — | Lock-free atomic; not bound in Python |
| 24 | `zwaan_context_set_abort_callback` | 448 | `lc:630` | `lc:776` | `177` | `req:630` | — | Blocks until `cb_inflight_ == 0`; not bound in Python |
| 25 | `zwaan_kv_rollback` | 454 | `ex:16` | `lc:797` | `187` | `req:633` | 313 | `seq_id == -1` rolls back all active seqs |
| 26 | `zwaan_kv_seq_pos_max` | 460 | `ex:48` | `lc:829` | `199` | `req:634` | 315 | Fails if `seq_id` inactive |
| 27 | `zwaan_seq_create` | 466 | `ex:71` | `ex:403` | — | `opt:645` | 318 | Ref returns `UNSUPPORTED` |
| 28 | `zwaan_seq_destroy` | 471 | `ex:96` | `ex:412` | — | `opt:646` | 321 | Ref returns `UNSUPPORTED` |
| 29 | `zwaan_seq_reset` | 475 | `ex:114` | `ex:417` | — | `opt:647` | 324 | Ref returns `UNSUPPORTED` |
| 30 | `zwaan_seq_set_seed` | 479 | `ex:132` | `ex:422` | — | `opt:648` | 327 | Ref returns `UNSUPPORTED` |
| 31 | `zwaan_eval_prefill` | 486 | `ex:151` | `ex:43` | `209` | `req:635` | 307 | Delegates to `eval_seq_tokens` |
| 32 | `zwaan_eval_decode` | 494 | `ex:173` | `ex:98` | `225` | `req:636` | 309 | Delegates to `eval_seq_tokens(..., 1, ...)` |
| 33 | `zwaan_eval_batch` | 501 | `ex:194` | `ex:145` | `239` | `req:637` | 311 | Validates `zwaan_batch_view_t` POD |
| 34 | `zwaan_context_get_logits_view` | 506 | `ex:219` | `ex:206` | `247` | `req:639` | — | Borrowed host ptr; not bound in Python |
| 35 | `zwaan_sample_next` | 512 | `ex:294` | `ex:240` | `257` | `req:642` | 339 | Calls `run_sample_next` |
| 36 | `zwaan_sample_next_ex` | 520 | `ex:322` | `ex:376` | — | `opt:644` | 342 | Freq/pres penalties + `stop_tokens` / `out_stopped` |
| 37 | `zwaan_context_get_telemetry` | 528 | `ex:364` | `ex:427` | `273` | `req:650` | — | `kv_mirror_cells=0`, `p3_*` zero/false hardcoded (`ex:382-384`) |
| 38 | `zwaan_context_create_paged` | 533 | `lc:573` | — | — | `opt:654` | 331 | Enables `cfg.paged_kv=true` & `g3_abi_boundary=true` |
| 39 | `zwaan_seq_fork_prefix` | 541 | `ex:402` | — | — | `opt:655` | 333 | Intra-context COW fork only; no HTTP cross-req seal |
| 40 | `zwaan_kv_get_paged_stats` | 548 | `ex:429` | — | — | `opt:656` | 335 | Returns `UNSUPPORTED` if non-paged ctx |
| 41 | `zwaan_kv_migrate_seq` | 554 | `ex:477` | — | — | `opt:657` | 337 | `[RE-AUDIT AFTER Z9: ABI gate #1]` hardcodes `async_transfer=false` (`ex:488`) |
| 42 | `zwaan_context_get_exec_stats` | 583 | `ex:500` | — | — | `opt:658` | — | Read-only graph/sync/workspace/FA stats; not bound in Python |
| 43 | `zwaan_tokenize` | 589 | `ex:538` | `ex:473` | `281` | `req:659` | 345 | Two-call size probe (`BUFFER_TOO_SMALL`) |
| 44 | `zwaan_token_to_piece` | 599 | `ex:570` | `ex:506` | `301` | `req:660` | 347 | Note typo in `ffi.rs:660` legacy arg `"zwaan_token_to_piece"` |
| 45 | `zwaan_detokenize` | 607 | `ex:597` | `ex:536` | `317` | `req:661` | 349 | Two-call size probe (`BUFFER_TOO_SMALL`) |
| 46 | `zwaan_token_is_eog` | 617 | `ex:626` | `ex:569` | `337` | `req:662` | 351 | Returns `false` on NULL handle |
| 47 | `zwaan_apply_chat_template` | 621 | `ex:631` | `ex:580` | `345` | `req:664` | 353 | Returns `UNSUPPORTED` on unsupported Jinja override |

**Key C ABI Findings (verified on `6c909ff7`)**:
- **Frozen capability gap**: `zwaan_engine_create` (`lc:194-197`) sets only `ZWAAN_CAP_FLASH_ATTN | ZWAAN_CAP_TOKENIZER | ZWAAN_CAP_CHAT_TEMPLATE | ZWAAN_CAP_MID_PREFILL_ABORT`; the other 5 declared bits (`P3_LAYER_MAJOR`, `P3_ASYNC_DMA`, `KV_HOST_MIRROR`, `ADAPTIVE_MTP`, `VOC_GATE` in `zwaan_engine.h:155-162`) remain unset in native.
- **No dynamic backend unload**: `zwaan_engine_free` (`lc:223-230`) decrements `g_engine_refcount`, never unloads GGML plugins (intentionally pinned process-wide in `zwaan_backend_loader.h:156-163,294-296`), and never restores global `quiet_ggml_log_cb` (`lc:182-184`).
- **Rust legacy fallback typo**: `rust/crates/zwaan-core/src/engine/ffi.rs:660` passes `b"zwaan_token_to_piece\0"` as the legacy `argus_*` fallback name (harmless for native loads where `allow_legacy == false`, `ffi.rs:541`).
- **String-matched status mapping**: `zwaan_model_load` (`lc:389-399`) classifies `NativeWeightModel::load` errors via substring checks (`"unsupported"`, `"outside G3"`, `"admission rejected"`, `"allocation failed"`).
- **ABI approval gates (frozen — do NOT alter `include/zwaan_engine.h` without explicit user approval)**:
  1. `[ABI-APPROVAL-NEEDED #1]` Async request-level DMA migration (`zwaan_native_abi_exec.cpp:488`).
  2. `[ABI-APPROVAL-NEEDED #2]` `isolation_domain` / `seal_seq_prefix` / `attach_cached_prefix` (currently C++-internal in `zwaan_paged_kv_share.cpp:294-466`).
  3. `[ABI-APPROVAL-NEEDED #3]` Persistent disk KV/hybrid save/load (`zwaan_state_compat.h`, blocked on #26/#27 + Z8).

---

## 5. Cross-Cutting Invariants (Memory, Sync, Error, Shutdown)

| Concern | Contract / Verified Mechanism | Primary Evidence | Known Gaps / Risks |
|---|---|---|---|
| **Status / Error firewall** | Every C ABI entry clears TLS `g_last_error`, wraps C++ in `try/catch (const std::exception&)` + `catch (...)`, returns `zwaan_status_t` (0..10). `ExecStatus::ContextOverflow` collapses to `ZWAAN_STATUS_INVALID_ARGUMENT` (`zwaan_native_abi_internal.h:85`). | `zwaan_engine.h:94-106`, `zwaan_native_abi_internal.h:78-91` | Substring error mapping in `zwaan_model_load` (`lc:389-399`). |
| **Context invalidation** | Overwrite abort/failure skips rollback, releases `exec_pins`, sets `invalidated_=true` (`eval.cpp:744-750`); subsequent calls return `ZWAAN_STATUS_CONTEXT_INVALID` until destroyed. | `zwaan_qwen2_eval.cpp:99-101,744-750` | Hybrid `skip_tx_backups` delegates rollback to caller `eval_batch` (`eval.cpp:182-189`). |
| **Single-thread context** | Rust marks `NativeContext: Send + !Sync` (`PhantomData<Cell<()>>`, `engine/mod.rs:692-697`). C++ enforces runtime `SingleThreadOwner` CAS guard on runner, `ExpertCache`, `MoESplit*`. | `engine/mod.rs:690-697`, `zwaan_expert_cache.h:78-126` | Non-recursive; concurrent bug returns `InternalError` rather than UB. |
| **Borrowed logits safety** | Rust `LogitsView<'ctx>` borrows `&'ctx NativeContext`; C++ increments `logits_generation_` on eval/rollback/reset/abort. | `zwaan_engine.h:24-29`, `engine/mod.rs:7-8`, `eval.cpp:741,869` | C/Python callers must manually honor invalidation contract. |
| **Shutdown teardown order** | `zwaand`: `ctrl_c`/SIGTERM -> `begin_shutdown_drain` (`draining=true`, wait `drain_timeout`, cancel remaining) -> `shutdown_tx.send(true)` -> stop inprocess worker & supervisor (`main.rs:233-267`). `NativeContext::drop`: clear `CancelState::handle` mutex -> `zwaan_context_free`. `~Qwen2Runner`: clear abort cb (wait `cb_inflight_==0`) -> free temp/cached graphs & `sched_` -> release 21 `PinnedHostBuf`s -> `flush_promotions` -> destroy hybrid/split/expert_cache/PLE/streamer/recr/pkv/kv/pool -> `cpu_tp_.detach_backends()` -> free GPU/CPU backends -> `cpu_tp_.destroy()`. | `main.rs:233-267`, `engine/mod.rs:699-708`, `zwaan_qwen2_runner.cpp:20-71` | `InstanceLock` Drop race on Unix `[RE-AUDIT AFTER Z7.7]`; GGML plugins & `quiet_ggml_log_cb` stay alive for process lifetime. |
| **GGML / CUDA / CPU isolation** | Zero `llama.h` / `ggml.h` in public ABI (`zwaan_engine.h`). `CpuThreadpool` resolves `ggml_threadpool_*` via `ggml_backend_reg_get_proc_address` (`zwaan_cpu_threadpool.h:105-120`) so `libggml-cpu` is never linked directly. | `zwaan_engine.h:4-8`, `zwaan_cpu_threadpool.h:1-20` | `ggml_backend_reg_count()` / `zwaan_engine_free` keeps plugins loaded; Windows `cpumask` limited to CPUs 0..63 (`zwaan_cpu_threadpool.h:66-69`). |

---

## 6. Cross-Swarm Re-Audit Tracker (`[RE-AUDIT AFTER Z7.7/Z8/Z9]`)

Read-only snapshot from `scratch/global-coordination/ownership.json` (updated `2026-12-26T15:22:08Z`) and `handoffs/z77-to-{z8,z9,z10a}-issues.json` (`base_sha: 6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b`).

| Wave | Active Scope / Issue | Impacted Atlas Modules & Files | Status / Gate |
|---|---|---|---|
| **Z7.7** (`z77-fix` active claim) | Wave 1 root-cause fixes: `InstanceLock` flock Drop race; `READY_UNEXPECTED` admission (`ram_reserve=99999`/`vram_reserve_mib=999999.0`); `serving_ext.rs` nits | `zwaand/src/{lock,api_models,inprocess_plan}.rs`, `zwaan-core/src/{config,command/mod,planner/mod,planner/native_plan}.rs`, `zwaan-core/tests/golden_fixtures.rs`, `zwaan-cli/src/bench_report/serving_ext.rs` | In-flight in `wt-zwaan-z77-fix`; `[RE-AUDIT AFTER Z7.7]` |
| **Z7.7 / Z10-A** | `#69` Windows audit (`desktop_session` always false on Windows; CUDA 13.x DLL guidance missing; L6 MSVC `/arch:AVX2` scalar CRT `expf`); `Z77-FAOFF-01` non-FA masked-hole drift (`max_abs=0.4457`) | `hw_discovery/mod.rs:640-642`, `zwaan_backend_loader.h:73-95`, `zwaan/native.py`, `tools/packaging/build_windows_zip.py`, `zwaan_qwen2_eval.cpp` mask path | `[RE-AUDIT AFTER Z7.7]` + `[Z10-A]` |
| **Z8** | `#26`, `#27`, `#28`, `#32`, `#37`, `#43` (G5 retirement), `#51` (MLA), `#52` (`prune_shared`), `#53` (MXFP4/sinks/SwiGLU-OAI/RoPE), `#54` (tokenizers/templates), `#55` (looped/HC), `#59-#61`, `#96` (MoE ABI) | `zwaan_arch_*`, `zwaan_tokenizer.cpp`, `zwaan_gguf_*`, `zwaan_paged_kv_share.cpp`, `zwaan_native_abi_lifecycle.cpp:343-344,501`, `integrations/llama.cpp/*`, `argus_cache/csrc/*` | `[RE-AUDIT AFTER Z8]`; `#28` HW-gated (`>=48 GB RAM` Qwen4 `pp=2080`); `BRANCH-PLE-01` (`f2b3614`) unmerged opt-in |
| **Z9** | `#30` (block-table paged attn, async DMA, tenant-safe HTTP prefix cache), `#31` (persistent KV/hybrid manifest), `#44` (multi-GPU/spec decode/structured outputs), `#45` (serving readiness) | `zwaan_native_abi_exec.cpp:488`, `zwaan_paged_kv_share.cpp:294-466`, `zwaan_state_compat.h`, `zwaan-core/src/scheduler/prefix_cache/*`, `zwaand/src/api.rs` | `[RE-AUDIT AFTER Z9]`; blocked on `[ABI-APPROVAL-NEEDED #1/#2/#3]` + multi-GPU/large-GPU HW gates |
| **Z10-A** | `#29` (no active PCIe H2D/D2H probe), `#33` (PGO/LTO, Z6.7 pool/affinity follow-ups), `#34` (CUDA Graph buckets / warmup), `#35` (FA `VKQ_C` FP16 accum), `#36` (MMQ initcheck), `#38` (`Z,R,Z,R,Z,R` harness), `#39` (2K-64K reuse bench), `#72` (FerrousLLM), `BENNY-9.3` | `hw_discovery/bandwidth.rs`, `zwaan_cpu_threadpool.h`, `zwaan_cpu_isa.cpp`, `zwaan_qwen2_create.cpp:675`, `zwaan_expert_cache*.cpp`, GGML CUDA research branches | Research-only in Z10-A; zero new GGML patches (see `pr33386` CPU CI note below) |

**Verified Cross-Layer Discrepancies (handoff prose vs `6c909ff7` code)**:
- **Auth compare (`zwaand/src/auth.rs:21-30`)**: performs raw byte-slice `black_box` equality over `0..a.len().max(b.len())` with NO SHA-256 hash (contrary to `z77-to-z9-issues.json:103` prose).
- **GGML patch state**: `engine/patches/ggml-cpu-q40-repack-pr33386.patch` IS applied in `.github/workflows/{ci,macos-ci,publish-pypi,release-macos,release-windows,windows-ci}.yml` and `scripts/build_backend.sh:162` (not unpatched across CPU CI/release).
- **H2D probe & graph buckets**: `engine/include_internal/zwaan_adaptive_exec.h:206-242` already runs a 16 MiB pinned H2D-only probe in C++ (missing D2H / Rust bridge); `engine/src/zwaan_qwen2_create.cpp:672-675` already reserves `256 x 64 B` LRU bucket headroom in `graph_meta_buf_` (`#34`).
- **HTTP prefix cache reachability**: `zwaand/src/inprocess.rs:786-788` leaves `isolation_domain = None`, so the Z7.4a Radix prefix cache is unreachable via HTTP until `[ABI-APPROVAL-NEEDED #2]` (Z9).

**Hard-Ceiling (`<1000L`) Watchlist**:
- **Over / at 1000L (Rust)**: `rust/crates/zwaan-core/src/engine/mod.rs` (`1200L` — exceeds ceiling) and `rust/crates/zwaan-cli/src/main.rs` (`1000L` — at ceiling).
- **Near 1000L (`>=950L` Rust, matching `03:27-30`)**: `rust/crates/zwaan-core/src/config.rs` (`975L`), `rust/crates/zwaan-cli/src/bench.rs` (`955L`), `rust/crates/zwaan-core/src/planner/candidates_tests.rs` (`954L`) — split before adding new paths.
- **Near 1000L (C++ verified via `wc -l`)**: `engine/src/zwaan_qwen2_lifecycle_seq.cpp` (`992L`), `engine/src/zwaan_gguf_loader.cpp` (`966L`), `engine/src/zwaan_arch_desc.cpp` (`929L`), `engine/src/zwaan_moe_split_hybrid.cpp` (`900L`) — split before adding new paths.
- **Frozen Paths (`ownership.json:4-18`)**: `include/zwaan_engine.h`, `pyproject.toml`, `rust/Cargo.{toml,lock}`, `CHANGELOG.md`, `docs/releases`, release workflows, Z6/Z7 final reports & sprint summaries.
