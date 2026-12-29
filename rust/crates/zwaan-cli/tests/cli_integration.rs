//! CLI integration tests for `zwaan` (Z10B-20).

use std::process::Command;

fn zwaan_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_zwaan"))
}

#[test]
fn version_flag_and_json_output() {
    let text = zwaan_bin()
        .arg("version")
        .output()
        .expect("run zwaan version");
    assert!(
        text.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text.stderr)
    );
    let stdout = String::from_utf8_lossy(&text.stdout);
    assert!(stdout.contains("zwaan "));
    assert!(stdout.contains("protocol v1"));

    let js = zwaan_bin()
        .args(["version", "--json"])
        .output()
        .expect("run zwaan version --json");
    assert!(js.status.success());
    let val: serde_json::Value = serde_json::from_slice(&js.stdout).expect("valid JSON");
    assert_eq!(val["name"], "zwaan");
    assert_eq!(val["protocol_version"], 1);
    assert!(val["version"].as_str().is_some_and(|v| !v.is_empty()));
}

#[test]
fn help_and_invalid_subcommand_exit_codes() {
    for sub in ["plan", "bench", "doctor", "start"] {
        let out = zwaan_bin()
            .args([sub, "--help"])
            .output()
            .expect("run --help");
        assert!(out.status.success(), "{sub} --help failed");
    }

    let bad = zwaan_bin()
        .arg("nonexistent-subcommand-xyz")
        .output()
        .expect("run invalid subcommand");
    assert_eq!(bad.status.code(), Some(2));
}

#[test]
fn start_rejects_invalid_vram_profile_without_creating_config() {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let cfg = tmp.path().join("config.json");
    let out = zwaan_bin()
        .args([
            "--runtime-dir",
            tmp.path().to_str().unwrap(),
            "--config",
            cfg.to_str().unwrap(),
            "start",
            "--vram-profile",
            "bogus_profile",
        ])
        .output()
        .expect("run zwaan start");
    assert!(!out.status.success());
    assert!(!cfg.exists(), "invalid config must not be written");
}
