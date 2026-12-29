#![deny(clippy::undocumented_unsafe_blocks)]

mod bench;
mod bench_client;
mod bench_report;
mod chat;
mod cli;
mod dispatch;
mod doctor;
mod inspect_plan;
mod lifecycle;
mod process;
mod profile;
mod replay;
mod replay_trace;
mod tuner;

pub(crate) use process::{stop_pid_file, tail_file};

use clap::Parser;
use cli::{Cli, Commands};
use zwaan_core::config::{default_config_path, runtime_dir};

fn run_async<F, Fut>(make_fut: F) -> i32
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = i32>,
{
    std::thread::Builder::new()
        .name("zwaan-main".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("build tokio runtime");
            rt.block_on(make_fut())
        })
        .expect("spawn zwaan runtime thread")
        .join()
        .unwrap_or(1)
}

fn main() {
    let cli = Cli::parse();
    let rt_dir = cli.runtime_dir.unwrap_or_else(runtime_dir);
    let cfg_path = cli.config.unwrap_or_else(|| {
        if rt_dir != runtime_dir() {
            rt_dir.join("config.json")
        } else {
            default_config_path()
        }
    });
    let repo_root = dispatch::detect_repo_root();

    let code = match cli.cmd {
        Commands::Version { json } => dispatch::cmd_version(json),
        Commands::List { json } => dispatch::cmd_list(&cfg_path, repo_root.as_deref(), json),
        Commands::Inspect {
            path,
            shapes,
            base_model,
            json,
        } => inspect_plan::run_inspect(&path, shapes, base_model.as_deref(), json),
        Commands::Plan {
            model,
            vram_profile,
            vram_reserve_mib,
            p3_buffers,
            free_vram_mib,
            free_ram_mib,
            num_ctx,
            kv_cache_type,
            load_mode,
            lazy_mode,
            no_host,
            device,
            gpu_device,
            adaptive_mtp,
            ngl,
            no_vision,
            tuning_mode,
            quality_mode,
            adaptive,
            probe_ddr,
            pcie_h2d_gbs,
            target_decode_tok_s,
            json: as_json,
        } => inspect_plan::run_plan(
            &cfg_path,
            repo_root.as_deref(),
            inspect_plan::PlanArgs {
                model,
                vram_profile,
                vram_reserve_mib,
                p3_buffers,
                free_vram_mib,
                free_ram_mib,
                num_ctx,
                kv_cache_type,
                load_mode,
                lazy_mode,
                no_host,
                device,
                gpu_device,
                adaptive_mtp,
                ngl,
                no_vision,
                tuning_mode,
                quality_mode,
                adaptive,
                probe_ddr,
                pcie_h2d_gbs,
                target_decode_tok_s,
                as_json,
            },
        ),
        Commands::Tune {
            model,
            mode,
            quality_mode,
            num_ctx,
            kv_cache_type,
            vram_profile,
            device,
            no_vision,
            store_path,
            out,
            json: as_json,
        } => run_async(move || {
            tuner::run_tune(tuner::TuneOptions {
                cfg_path,
                repo_root,
                model,
                mode,
                quality_mode,
                num_ctx,
                kv_cache_type,
                vram_profile,
                device,
                no_vision,
                store_path,
                out_path: out,
                as_json,
            })
        }),
        Commands::Profile {
            url,
            api_token,
            reset,
            reset_expert_stats,
            json,
        } => run_async(move || async move {
            dispatch::cmd_profile(&cfg_path, url, api_token, reset, reset_expert_stats, json).await
        }),
        Commands::Bench {
            url,
            api_token,
            model,
            mode,
            share,
            hardware_only,
            markdown,
            num_ctx,
            kv_cache_type,
            check_parity,
            ks,
            repeats,
            warmups,
            prompt_tokens,
            gen_tokens,
            thinking,
            cache_prompt,
            p3_sweep,
            save_p3_profile,
            load_mode,
            out,
            json: as_json,
        } => run_async(move || {
            dispatch::cmd_bench(dispatch::BenchCmdArgs {
                cfg_path,
                repo_root,
                url,
                api_token,
                model,
                mode,
                share,
                hardware_only,
                markdown,
                num_ctx,
                kv_cache_type,
                check_parity,
                ks,
                repeats,
                warmups,
                prompt_tokens,
                gen_tokens,
                thinking,
                cache_prompt,
                p3_sweep,
                save_p3_profile,
                load_mode,
                out,
                as_json,
            })
        }),
        Commands::Replay {
            train,
            eval,
            train_meta,
            eval_meta,
            expert_mib,
            profile_json,
            budgets,
            compute_overhead_mib,
            out,
        } => dispatch::cmd_replay(
            train,
            eval,
            train_meta,
            eval_meta,
            expert_mib,
            profile_json,
            budgets,
            compute_overhead_mib,
            out,
        ),
        Commands::Doctor {
            model,
            allow_wake,
            json,
        } => dispatch::cmd_doctor(
            &cfg_path,
            model.as_deref(),
            repo_root.as_deref(),
            allow_wake,
            json,
        ),
        Commands::Ps { json } => {
            run_async(move || async move { dispatch::cmd_ps(&rt_dir, &cfg_path, json).await })
        }
        Commands::Status { json } => {
            run_async(move || async move { dispatch::cmd_status(&rt_dir, &cfg_path, json).await })
        }
        Commands::Logs { service, lines } => dispatch::cmd_logs(&rt_dir, &service, lines),
        Commands::Chat {
            prompt,
            system,
            temp,
            routing,
            moe_top_k,
            lora,
            think,
            max_tokens,
            url,
            api_token,
            engine,
            engine_backend,
            model,
        } => run_async(move || {
            dispatch::cmd_chat(dispatch::ChatCmdArgs {
                cfg_path,
                prompt,
                system,
                temp,
                routing,
                moe_top_k,
                lora,
                think,
                max_tokens,
                url,
                api_token,
                engine,
                engine_backend,
                model,
            })
        }),
        Commands::Stop => dispatch::cmd_stop(&rt_dir),
        Commands::Restart => dispatch::cmd_restart(&rt_dir, &cfg_path),
        Commands::Start {
            model,
            host,
            port,
            backend_port,
            num_ctx,
            kv_cache_type,
            vram_profile,
            vram_reserve_mib,
            p3_buffers,
            load_mode,
            lazy_mode,
            no_host,
            ubatch_size,
            voc_dir,
            cuda_graph_ext,
            adaptive_mtp,
            decode_profile,
            p3_unrepack_threads,
            p3_coalesce,
            dynamic_k_policy,
            device,
            gpu_device,
            ngl,
            no_vision,
            tuning_mode,
            quality_mode,
            allow_remote,
            api_token,
            poll_secs,
            wait,
            wait_timeout,
            foreground,
            engine,
            engine_backend,
        } => run_async(move || {
            dispatch::cmd_start(dispatch::StartCmdArgs {
                rt_dir,
                cfg_path,
                model,
                host,
                port,
                backend_port,
                num_ctx,
                kv_cache_type,
                vram_profile,
                vram_reserve_mib,
                p3_buffers,
                load_mode,
                lazy_mode,
                no_host,
                ubatch_size,
                voc_dir,
                cuda_graph_ext,
                adaptive_mtp,
                decode_profile,
                p3_unrepack_threads,
                p3_coalesce,
                dynamic_k_policy,
                device,
                gpu_device,
                ngl,
                no_vision,
                tuning_mode,
                quality_mode,
                allow_remote,
                api_token,
                poll_secs,
                wait,
                wait_timeout,
                foreground,
                engine,
                engine_backend,
            })
        }),
    };

    std::process::exit(code);
}
