//! CLI argument definitions for the `zwaan` binary.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "zwaan",
    version = zwaan_core::VERSION,
    about = "Zwaan Inference CLI (hardware-adaptive local LLM inference engine)"
)]
pub struct Cli {
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,
    #[arg(long, global = true)]
    pub runtime_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub cmd: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Start Zwaan Inference daemon (`zwaand` daemon).
    Start {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        backend_port: Option<u16>,
        /// Context tokens (number) or memory-budgeted auto selection.
        #[arg(long, value_parser = zwaan_core::config::parse_num_ctx)]
        num_ctx: Option<u32>,
        #[arg(long)]
        kv_cache_type: Option<String>,
        #[arg(long)]
        vram_profile: Option<String>,
        #[arg(long)]
        vram_reserve_mib: Option<f64>,
        #[arg(long)]
        p3_buffers: Option<String>,
        #[arg(long)]
        load_mode: Option<String>,
        /// Lazy tensor loading policy for PLE/N-gram tables (`auto`, `on`, `off`).
        #[arg(long)]
        lazy_mode: Option<String>,
        #[arg(long)]
        no_host: Option<bool>,
        #[arg(long)]
        ubatch_size: Option<u32>,
        #[arg(long)]
        voc_dir: Option<String>,
        #[arg(long)]
        cuda_graph_ext: Option<bool>,
        /// Enable opt-in closed-loop Adaptive MTP draft controller (`ARGUS_ADAPTIVE_MTP=1`).
        #[arg(long, default_value_t = false)]
        adaptive_mtp: bool,
        #[arg(long)]
        decode_profile: Option<u8>,
        #[arg(long)]
        p3_unrepack_threads: Option<u32>,
        #[arg(long)]
        p3_coalesce: Option<bool>,
        #[arg(long)]
        dynamic_k_policy: Option<String>,
        /// Target device mode (`auto`, `gpu`, `cpu`, `cuda`, `rocm`, or `vulkan`).
        #[arg(long)]
        device: Option<String>,
        /// Explicit llama.cpp device selector (`--device`, e.g. `CUDA0`, `ROCm0`, `Vulkan0`).
        #[arg(long)]
        gpu_device: Option<String>,
        /// Explicit GPU layer count (`-ngl`; 0 = CPU-only, 999 = full GPU).
        #[arg(long)]
        ngl: Option<i32>,
        /// Disable multimodal vision projector (`mmproj`) loading for this run.
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        /// Auto-tuning profile (`safe`, `fast`, `comprehensive`).
        #[arg(long)]
        tuning_mode: Option<String>,
        /// Quality preservation boundary (`exact`, `balanced_kv`, `fast_k`).
        #[arg(long)]
        quality_mode: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_remote: bool,
        #[arg(long)]
        api_token: Option<String>,
        #[arg(long)]
        poll_secs: Option<u64>,
        #[arg(long, default_value_t = false)]
        wait: bool,
        #[arg(long, default_value_t = 180)]
        wait_timeout: u64,
        #[arg(long, default_value_t = false)]
        foreground: bool,
        /// Execution engine transport (`inprocess` = direct C ABI [default], `subprocess` = explicit legacy llama-server).
        #[arg(long)]
        engine: Option<String>,
        /// Inference engine implementation (`native` = zero-libllama libzwaan_native_engine [default], `reference` = explicit legacy adapter).
        #[arg(long, env = "ZWAAN_ENGINE_BACKEND")]
        engine_backend: Option<String>,
    },
    /// Stop running Zwaan daemon and backend cleanly.
    Stop,
    /// Restart Zwaan daemon and backend.
    Restart,
    /// Show live daemon, backend, and hardware status.
    Status {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Simulate P1 VRAM/RAM budget and llama-server launch plan without starting GPU processes.
    Plan {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        vram_profile: Option<String>,
        #[arg(long)]
        vram_reserve_mib: Option<f64>,
        #[arg(long)]
        p3_buffers: Option<u8>,
        #[arg(long)]
        free_vram_mib: Option<f64>,
        #[arg(long)]
        free_ram_mib: Option<f64>,
        /// Context tokens (number) or memory-budgeted auto selection.
        #[arg(long, value_parser = zwaan_core::config::parse_num_ctx)]
        num_ctx: Option<u32>,
        #[arg(long)]
        kv_cache_type: Option<String>,
        #[arg(long)]
        load_mode: Option<String>,
        /// Lazy tensor loading policy (`auto`, `on`, `off`).
        #[arg(long)]
        lazy_mode: Option<String>,
        #[arg(long)]
        no_host: Option<bool>,
        /// Target device mode (`auto`, `gpu`, `cpu`, `cuda`, `rocm`, or `vulkan`).
        #[arg(long)]
        device: Option<String>,
        /// Explicit llama.cpp device selector (`--device`, e.g. `CUDA0`, `ROCm0`, `Vulkan0`).
        #[arg(long)]
        gpu_device: Option<String>,
        /// Simulate opt-in Adaptive MTP placement (`draft-mtp` + `ARGUS_ADAPTIVE_MTP=1`).
        #[arg(long, default_value_t = false)]
        adaptive_mtp: bool,
        /// Explicit GPU layer count (`-ngl`).
        #[arg(long)]
        ngl: Option<i32>,
        /// Disable multimodal vision projector (`mmproj`).
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        /// Auto-tuning mode (`safe`, `fast`, `comprehensive`).
        #[arg(long)]
        tuning_mode: Option<String>,
        /// Quality boundary (`exact`, `balanced_kv`, `fast_k`).
        #[arg(long)]
        quality_mode: Option<String>,
        /// Run Z5 explainable adaptive planner instead of legacy launch simulation.
        #[arg(long, default_value_t = false)]
        adaptive: bool,
        /// Measure multi-threaded L3-exceeding DDR read bandwidth curve for adaptive planning.
        #[arg(long, default_value_t = false)]
        probe_ddr: bool,
        /// Measured pinned PCIe H2D bandwidth (GB/s) for adaptive cost calibration.
        #[arg(long)]
        pcie_h2d_gbs: Option<f64>,
        /// Optional decode throughput target (tokens/s) evaluated against per-token budget.
        #[arg(long)]
        target_decode_tok_s: Option<f64>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Measure host DDR/PCIe characteristics and calibrate optimal quality-preserving settings for a model.
    Tune {
        #[arg(long)]
        model: Option<PathBuf>,
        /// Calibration depth (`safe`, `fast`, `comprehensive`).
        #[arg(long, default_value = "fast")]
        mode: String,
        /// Quality boundary (`exact`, `balanced_kv`, `fast_k`).
        #[arg(long, default_value = "exact")]
        quality_mode: String,
        /// Context tokens (number) or memory-budgeted auto selection.
        #[arg(long, value_parser = zwaan_core::config::parse_num_ctx)]
        num_ctx: Option<u32>,
        #[arg(long)]
        kv_cache_type: Option<String>,
        #[arg(long)]
        vram_profile: Option<String>,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        #[arg(long)]
        store_path: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Fetch or reset live Level-1/Level-2 decode profiler, expert stats, and GPU/RAM telemetry.
    Profile {
        #[arg(long)]
        url: Option<String>,
        #[arg(long, env = "ZWAAN_API_TOKEN")]
        api_token: Option<String>,
        #[arg(long, default_value_t = false)]
        reset: bool,
        #[arg(long, default_value_t = false)]
        reset_expert_stats: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run reproducible native Rust decode/prefill/TTFT/P3 benchmarks with median, p95, IQR, VRAM/RAM, and profiler capture.
    Bench {
        #[arg(long)]
        url: Option<String>,
        #[arg(long, env = "ZWAAN_API_TOKEN")]
        api_token: Option<String>,
        #[arg(long)]
        model: Option<PathBuf>,
        /// Benchmark workload mode (`auto`, `chat`, or `embeddings`).
        #[arg(long, default_value = "auto")]
        mode: String,
        /// Run one-command hardware benchmark and generate an anonymized shareable JSON/Markdown report for GitHub Discussions (local-only, never uploads).
        #[arg(long, default_value_t = false)]
        share: bool,
        /// With `--share`, collect hardware topology and DDR bandwidth only without starting or querying an inference server.
        #[arg(long, default_value_t = false)]
        hardware_only: bool,
        /// With `--share`, print a ready-to-paste GitHub Discussions Markdown summary with collapsible JSON.
        #[arg(long, default_value_t = false)]
        markdown: bool,
        /// Optional context tokens (number or `auto`) when `--share` launches a standalone server for `--model`.
        #[arg(long, value_parser = zwaan_core::config::parse_num_ctx)]
        num_ctx: Option<u32>,
        /// Optional KV cache type (`f16`, `q8_0`, `q4_0`, or `auto`) when `--share` launches a standalone server for `--model`.
        #[arg(long)]
        kv_cache_type: Option<String>,
        /// Run deterministic greedy parity check (`temp=0, seed=42` repeatability).
        #[arg(long, default_value_t = false)]
        check_parity: bool,
        /// Comma-separated `moe_top_k` values to benchmark on MoE models (default: `8,4,2`; in `--share` mode defaults to the model's native `expert_used`).
        #[arg(long)]
        ks: Option<String>,
        #[arg(long, default_value_t = 5)]
        repeats: usize,
        #[arg(long, default_value_t = 1)]
        warmups: usize,
        #[arg(long, default_value_t = 128)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        gen_tokens: u32,
        #[arg(long, default_value_t = false)]
        thinking: bool,
        #[arg(long, default_value_t = false)]
        cache_prompt: bool,
        /// Optional comma-separated prompt token lengths for a P3 crossover sweep (e.g. `256,512,1024,2048`).
        #[arg(long)]
        p3_sweep: Option<String>,
        #[arg(long, default_value_t = false)]
        save_p3_profile: bool,
        #[arg(long, default_value = "repack")]
        load_mode: String,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Analyze split Train->Eval binary ARGETRC v1 expert traces and simulate VRAM cache residency + Markov prefetch.
    Replay {
        #[arg(long)]
        train: PathBuf,
        #[arg(long)]
        eval: PathBuf,
        #[arg(long)]
        train_meta: Option<PathBuf>,
        #[arg(long)]
        eval_meta: Option<PathBuf>,
        #[arg(long)]
        expert_mib: f64,
        #[arg(long)]
        profile_json: PathBuf,
        #[arg(long, default_value = "256,512,768,1536,4096")]
        budgets: String,
        #[arg(long, default_value_t = 240.0)]
        compute_overhead_mib: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Interactive or one-shot terminal chat over `zwaand`.
    Chat {
        prompt: Vec<String>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 0.6)]
        temp: f64,
        #[arg(long, default_value = "auto")]
        routing: String,
        #[arg(short = 'k', long, default_value_t = 0)]
        moe_top_k: u32,
        #[arg(long)]
        lora: Option<i64>,
        #[arg(long, default_value_t = false)]
        think: bool,
        #[arg(long, default_value_t = 2048)]
        max_tokens: u32,
        #[arg(long)]
        url: Option<String>,
        #[arg(long, env = "ZWAAN_API_TOKEN")]
        api_token: Option<String>,
        /// Execution engine transport (`inprocess` = direct C ABI [default], `subprocess` = talk to zwaand/legacy).
        #[arg(long)]
        engine: Option<String>,
        /// Inference engine implementation (`native` = zero-libllama libzwaan_native_engine [default], `reference` = explicit legacy adapter).
        #[arg(long, env = "ZWAAN_ENGINE_BACKEND")]
        engine_backend: Option<String>,
        /// Direct GGUF model path when using `zwaan chat --engine inprocess`.
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// List discovered local GGUF models.
    #[command(visible_alias = "ls")]
    List {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show running Zwaan processes and loaded model.
    Ps {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect GGUF layout/tensors or NPZ archive metadata safely.
    Inspect {
        path: PathBuf,
        #[arg(long, default_value_t = false)]
        shapes: bool,
        #[arg(long)]
        base_model: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show daemon and backend logs.
    Logs {
        #[arg(long, default_value = "all")]
        service: String,
        #[arg(short = 'n', long, default_value_t = 60)]
        lines: usize,
    },
    /// Diagnose hardware, SIMD, GPU/D3cold, backend binary, model, and config health.
    Doctor {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        allow_wake: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print Zwaan CLI and protocol version.
    Version {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}
