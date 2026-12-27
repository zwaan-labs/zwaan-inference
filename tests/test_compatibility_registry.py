"""Validation tests for the canonical compatibility registry & docs generator."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO / "docs/architecture/compatibility-registry.json"
SCHEMA_PATH = REPO / "docs/architecture/compatibility-registry.schema.json"
GEN_PATH = REPO / "tools/validation/generate_compat_docs.py"
DISC_PATH = REPO / "tools/validation/compatibility_discovery.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_schema_and_honesty_invariants():
    gen = _load_module("generate_compat_docs", GEN_PATH)
    reg = gen.load_json(REGISTRY_PATH)
    sch = gen.load_json(SCHEMA_PATH)

    errs = gen.validate_registry(reg, sch)
    assert errs == [], f"registry validation errors: {errs}"

    # Ensure unique architecture IDs and exact 44 pinned ggml_type entries
    ids = [a["id"] for a in reg["architectures"]]
    assert len(ids) == len(set(ids))
    assert len(reg["ggml_types"]) == 44
    assert [g["id"] for g in reg["ggml_types"]] == list(range(44))

    # Every required target family & Meta extra is tracked
    all_keys = set()
    for a in reg["architectures"]:
        all_keys.add(a["id"])
        if a["gguf_arch"]:
            all_keys.add(a["gguf_arch"])
        for al in a["family_aliases"]:
            all_keys.add(al.lower())
    for required in (
        "llama", "llama4", "mllama", "chameleon", "mobilellm",
        "qwen2", "qwen3", "qwen35", "qwen35moe", "qwen3next", "qwen4exp",
        "gemma", "gemma2", "gemma3", "gemma3n", "gemma4-dense", "gemma4-moe",
        "mistral3", "deepseek", "deepseek2", "deepseek32",
        "phi2", "phi3", "phimoe", "gpt2", "gptneox", "gpt-oss",
        "olmo", "olmo2", "olmoe", "granite", "granitemoe", "granitehybrid",
        "chatglm", "glm4", "glm4moe", "glm-dsa", "command-r", "cohere2",
        "minimax-01", "minimax-m1", "minimax-m2", "kimi-linear",
        "nemotron", "nemotron_h", "smollm3", "lfm2", "lfm2moe",
        "falcon", "falcon-h1", "hunyuan-dense", "hunyuan-moe",
        "baichuan", "internlm2", "mamba", "mamba2", "rwkv6", "rwkv7", "jamba",
        "dbrx", "grok", "arctic", "bailingmoe", "bailingmoe2",
        "starcoder", "starcoder2", "codeshell", "refact", "mellum",
        "stablelm", "mpt", "bloom", "exaone", "exaone4", "xverse", "orion",
        "plamo", "plamo2", "jais", "openelm", "bitnet", "t5",
        "bert", "modern-bert", "nomic-bert", "jina-bert-v2", "gritlm",
        "llava", "qwen2vl", "pixtral", "minicpmv", "internvl", "moondream",
        "seed_oss", "apertus", "step35",
    ):
        assert required in all_keys, f"missing required architecture entry: {required}"


def test_registry_rejects_fake_status_and_dishonest_promotion():
    gen = _load_module("generate_compat_docs", GEN_PATH)
    reg = gen.load_json(REGISTRY_PATH)
    sch = gen.load_json(SCHEMA_PATH)

    bad_status = copy.deepcopy(reg)
    bad_status["architectures"][0]["status"] = "PROBABLY_WORKS"
    assert any("invalid status" in e for e in gen.validate_registry(bad_status, sch))

    bad_real = copy.deepcopy(reg)
    unsup = next(a for a in bad_real["architectures"] if a["status"] == "UNSUPPORTED")
    unsup["status"] = "VERIFIED_REAL_MODEL"
    errs = gen.validate_registry(bad_real, sch)
    assert any("tested_checkpoints" in e for e in errs)
    assert any("VERIFIED_REAL_MODEL backend" in e for e in errs)

    bad_syn = copy.deepcopy(reg)
    syn = next(a for a in bad_syn["architectures"] if a["status"] == "VERIFIED_SYNTHETIC")
    syn["backends"]["cpu_x86_64"] = "VERIFIED_REAL_MODEL"
    assert any("cannot claim VERIFIED_REAL_MODEL" in e for e in gen.validate_registry(bad_syn, sch))

    bad_dup = copy.deepcopy(reg)
    bad_dup["architectures"].append(copy.deepcopy(bad_dup["architectures"][0]))
    assert any("duplicate architecture id" in e for e in gen.validate_registry(bad_dup, sch))

    bad_prim = copy.deepcopy(reg)
    bad_prim["architectures"][0]["primitives"].append("nonexistent_primitive")
    assert any("unknown primitive ref" in e for e in gen.validate_registry(bad_prim, sch))


def test_generator_determinism_and_check_drift_detection(tmp_path: Path):
    gen = _load_module("generate_compat_docs", GEN_PATH)
    reg = gen.load_json(REGISTRY_PATH)

    md_full_1 = gen.render_markdown(reg, mode="full")
    md_full_2 = gen.render_markdown(reg, mode="full")
    assert md_full_1 == md_full_2

    out_md = tmp_path / "matrix.md"
    out_md.write_text(md_full_1, encoding="utf-8")

    ok_res = subprocess.run(
        [sys.executable, str(GEN_PATH), "--mode", "full", "--out-markdown", str(out_md), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert ok_res.returncode == 0, ok_res.stderr

    out_md.write_text(md_full_1 + "\nmanual drift\n", encoding="utf-8")
    drift_res = subprocess.run(
        [sys.executable, str(GEN_PATH), "--mode", "full", "--out-markdown", str(out_md), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert drift_res.returncode == 1

    # README marker injection & --check
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n{gen.MARKER_START}\nold\n{gen.MARKER_END}\nTail\n", encoding="utf-8")
    upd = subprocess.run(
        [sys.executable, str(GEN_PATH), "--mode", "readme", "--target", str(readme)],
        capture_output=True, text=True, check=False,
    )
    assert upd.returncode == 0, upd.stderr
    chk = subprocess.run(
        [sys.executable, str(GEN_PATH), "--mode", "readme", "--target", str(readme), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert chk.returncode == 0, chk.stderr


def test_discovery_reads_canonical_registry_offline():
    disc = _load_module("compatibility_discovery", DISC_PATH)
    rep = disc.build_report(
        REPO,
        offline=True,
        upstream_models=["llama4.cpp", "qwen2.cpp", "zz_brandnew_arch.cpp"],
        upstream_ggml_types=["GGML_TYPE_Q4_0", "GGML_TYPE_FUTURE99"],
    )
    assert rep["registry_checked"] == "docs/architecture/compatibility-registry.json"
    assert any(r["name"] == "zz_brandnew_arch.cpp" for r in rep["new_model_candidates"])
    assert not any(r["name"] == "llama4.cpp" for r in rep["new_model_candidates"])
    assert any(r["name"] == "GGML_TYPE_FUTURE99" for r in rep["new_quant_candidates"])
    assert not any(r["name"] == "GGML_TYPE_Q4_0" for r in rep["new_quant_candidates"])


def test_discovery_reports_corrupt_registry_and_shared_gguf_status(tmp_path: Path):
    disc = _load_module("compatibility_discovery", DISC_PATH)

    # Corrupt JSON must surface in errors and clear registry_checked (never silently swallow).
    bad_root = tmp_path / "repo"
    bad_reg = bad_root / "docs/architecture/compatibility-registry.json"
    bad_reg.parent.mkdir(parents=True)
    bad_reg.write_text("{not valid json", encoding="utf-8")
    rep_bad = disc.build_report(bad_root, offline=True, upstream_models=["qwen2.cpp"], upstream_ggml_types=[])
    assert rep_bad["registry_checked"] is None
    assert any("registry_load_failed:" in e for e in rep_bad["errors"])

    # Shared gguf_arch status aggregation must be deterministic and order-independent.
    arch_map, _, errs = disc.extract_canonical_registry(REGISTRY_PATH)
    assert errs == []
    assert arch_map["gemma4"] == "VERIFIED_REAL_MODEL|PARTIAL"
    assert arch_map["llama"] == "VERIFIED_REAL_MODEL|VERIFIED_SYNTHETIC|UNSUPPORTED"
    assert arch_map["mobilellm"] == "UNSUPPORTED"
    assert arch_map["gemma4-dense"] == "VERIFIED_REAL_MODEL"
    assert arch_map["gemma4-moe"] == "PARTIAL"


def test_discovery_reports_safetensors_tokenizer_and_backend_coverage(tmp_path: Path):
    disc = _load_module("compatibility_discovery", DISC_PATH)
    rep = disc.build_report(REPO, offline=True, upstream_models=["qwen2.cpp"], upstream_ggml_types=[])
    cov = rep["registry_coverage"]
    assert cov["total_architectures"] > 0
    assert cov["safetensors"]["covered"] <= cov["total_architectures"]
    assert cov["backends"]["missing_keys_by_arch"] == {}
    assert set(cov["backends"]["expected_keys"]) == {
        "cpu_x86_64", "cuda_sm75", "cuda_sm86", "metal", "rocm", "vulkan"
    }
    assert cov["tokenizer"]["with_pre"] + cov["tokenizer"]["missing_pre_count"] == cov["total_architectures"]
    md = disc.render_markdown(rep)
    assert "Registry Coverage Audit" in md

    syn_reg = tmp_path / "reg.json"
    syn_reg.write_text(
        json.dumps(
            {
                "architectures": [
                    {
                        "id": "arch_a",
                        "safetensors_model_types": ["shared_mt"],
                        "tokenizer": {"gguf_model": "gpt2", "pre": "qwen2", "status": "VERIFIED_REAL_MODEL"},
                        "backends": {k: "UNSUPPORTED" for k in disc.CANONICAL_BACKENDS},
                    },
                    {
                        "id": "arch_b",
                        "safetensors_model_types": ["shared_mt"],
                        "tokenizer": {"gguf_model": "llama", "pre": "", "status": "IMPLEMENTED_UNVERIFIED"},
                        "backends": {"cpu_x86_64": "UNSUPPORTED"},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    syn = disc.audit_registry_coverage(syn_reg)
    assert syn["safetensors"]["duplicate_model_types"] == {"shared_mt": ["arch_a", "arch_b"]}
    assert syn["tokenizer"]["with_pre"] == 1
    assert syn["tokenizer"]["missing_pre_count"] == 1
    assert syn["backends"]["missing_keys_by_arch"] == {
        "arch_b": ["cuda_sm75", "cuda_sm86", "metal", "rocm", "vulkan"]
    }


def test_registry_files_respect_line_ceiling():
    for p in (
        REGISTRY_PATH,
        SCHEMA_PATH,
        GEN_PATH,
        DISC_PATH,
        REPO / "docs/architecture/z10f-architecture-expansion-plan.md",
        Path(__file__),
    ):
        lines = len(p.read_text(encoding="utf-8").splitlines())
        assert lines < 1000, f"{p} has {lines} lines (must be <1000)"
