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
HARNESS_PATH = REPO / "tools/validation/z8_model_matrix_harness.py"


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
    non_real = next(a for a in bad_real["architectures"] if a["status"] == "VERIFIED_SYNTHETIC")
    non_real["status"] = "VERIFIED_REAL_MODEL"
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
    assert arch_map["llama"] == "VERIFIED_REAL_MODEL|VERIFIED_SYNTHETIC"
    assert arch_map["mobilellm"] == "VERIFIED_REAL_MODEL"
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


def test_matrix_harness_registry_diff_clean_drift_and_errors(tmp_path: Path):
    harness = _load_module("z8_model_matrix_harness", HARNESS_PATH)
    reg = harness.load_canonical_registry(REGISTRY_PATH)

    # Real committed Z8 matrix must match canonical registry cleanly (zero missing/drifted/promoted).
    real_matrix_path = REPO / "docs/measurements/z8-validation-report/matrix.json"
    real_doc = json.loads(real_matrix_path.read_text(encoding="utf-8"))
    real_diff, real_md = harness.diff_against_registry(real_doc, reg)
    assert real_diff["has_findings"] is False, real_diff
    assert real_diff["matched"]
    assert "Canonical Registry Diff" in real_md

    ok_cli = subprocess.run(
        [sys.executable, str(HARNESS_PATH), "--diff-registry", str(real_matrix_path), "--registry", str(REGISTRY_PATH)],
        capture_output=True, text=True, check=False,
    )
    assert ok_cli.returncode == 0, ok_cli.stderr

    # Synthetic drift, promotion, missing arch, kv_drift skip, and NOT_RUN separation (deterministic).
    mixed_doc = {
        "host": {"gpu": {"name": "Tesla T4"}},
        "entries": [
            {"id": "qwen2_t4", "category": "real_model", "arch": "qwen2", "backend": "cuda_ngl_99", "label": "VERIFIED_REAL_MODEL"},
            {"id": "phi3_cpu_promo", "category": "real_model", "arch": "phi3", "backend": "cpu_ngl_0", "label": "VERIFIED_REAL_MODEL"},
            {"id": "qwen3_cpu_reg", "category": "real_model", "arch": "qwen3", "backend": "cpu_ngl_0", "label": "PARTIAL"},
            {"id": "plamo2_cpu_synth", "category": "real_model", "arch": "plamo2", "backend": "cpu_ngl_0", "label": "PARTIAL"},
            {"id": "future_arch_run", "category": "real_model", "arch": "zz_future_arch", "backend": "cpu_ngl_0", "label": "VERIFIED_SYNTHETIC"},
            {"id": "kv_q4_skip", "category": "kv_drift", "arch": "qwen2", "backend": "cuda_ngl_99", "label": "EXPERIMENTAL"},
            {"id": "notrun_metal", "category": "not_run_gate", "arch": None, "backend": "unavailable", "label": "NOT_RUN"},
        ],
    }
    diff_out = tmp_path / "diff.json"
    mixed_path = tmp_path / "mixed.json"
    mixed_path.write_text(json.dumps(mixed_doc), encoding="utf-8")
    drift_cli = subprocess.run(
        [sys.executable, str(HARNESS_PATH), "--diff-registry", str(mixed_path), "--registry", str(REGISTRY_PATH), "--diff-out", str(diff_out)],
        capture_output=True, text=True, check=False,
    )
    assert drift_cli.returncode == 1
    dj = json.loads(diff_out.read_text(encoding="utf-8"))
    assert dj["has_findings"] is True
    assert [r["id"] for r in dj["matched"]] == ["plamo2_cpu_synth", "qwen2_t4"]
    assert dj["matched"][1]["backend_checked"] == "cuda_sm75"
    assert [r["id"] for r in dj["promoted"]] == ["phi3_cpu_promo"]
    assert [r["id"] for r in dj["drifted"]] == ["qwen3_cpu_reg"]
    assert [r["id"] for r in dj["missing_in_registry"]] == ["future_arch_run"]
    assert dj["skipped_kv_drift"] == ["kv_q4_skip"]
    assert dj["not_run"] == ["notrun_metal"]

    # --diff OLD NEW --registry REG embeds deterministic registry_diff into output JSON & Markdown.
    pair_out = tmp_path / "pair.json"
    pair_cli = subprocess.run(
        [sys.executable, str(HARNESS_PATH), "--diff", str(real_matrix_path), str(mixed_path), "--registry", str(REGISTRY_PATH), "--diff-out", str(pair_out)],
        capture_output=True, text=True, check=False,
    )
    assert pair_cli.returncode == 0, pair_cli.stderr
    assert json.loads(pair_out.read_text(encoding="utf-8"))["registry_diff"]["has_findings"] is True
    assert "Canonical Registry Diff" in pair_cli.stdout

    # Missing, corrupt, and schema-invalid registry must fail loudly (exit 2, never silent catch).
    corrupt_reg = tmp_path / "corrupt.json"
    corrupt_reg.write_text("{broken json", encoding="utf-8")
    bad_schema_reg = tmp_path / "bad_schema.json"
    bad_schema_reg.write_text(json.dumps({"architectures": [{"id": "x", "status": "FAKE_STATUS"}]}), encoding="utf-8")
    for bad_path in (tmp_path / "missing.json", corrupt_reg, bad_schema_reg):
        res = subprocess.run(
            [sys.executable, str(HARNESS_PATH), "--diff-registry", str(real_matrix_path), "--registry", str(bad_path)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 2
        assert "error:" in res.stderr


def test_unsupported_partial_grouping_matches_registry():
    grouping_path = REPO / "docs/architecture/z10f-unsupported-partial-grouping.md"
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    expected = {
        a["id"]: a["status"]
        for a in reg["architectures"]
        if a["status"] in ("PARTIAL", "UNSUPPORTED")
    }
    assert sum(1 for s in expected.values() if s == "PARTIAL") == 2
    assert sum(1 for s in expected.values() if s == "UNSUPPORTED") == 0
    assert len(expected) == 2

    lines = grouping_path.read_text(encoding="utf-8").splitlines()
    start = lines.index("## Canonical 2-Architecture Mapping (`2 PARTIAL` + `0 UNSUPPORTED`)")
    rows: list[tuple[str, str, str, str, str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("| `"):
            cols = [c.strip().strip("`") for c in line.strip("|").split("|")]
            assert len(cols) == 6, f"unexpected column count in row: {line}"
            rows.append((cols[0], cols[1], cols[2], cols[3], cols[4]))

    ids = [r[0] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate architecture ID in grouping doc"
    actual = {r[0]: r[1] for r in rows}
    assert actual == expected, (
        f"missing={sorted(set(expected) - set(actual))}, "
        f"extra={sorted(set(actual) - set(expected))}, "
        f"status_mismatch={[(k, actual[k], expected[k]) for k in expected if k in actual and actual[k] != expected[k]]}"
    )

    # Confirm Dimension 1/2/3 tally tables sum exactly to (10 PARTIAL, 51 UNSUPPORTED, 61 total).
    from collections import Counter
    for dim_idx, hdr_prefix in (
        (2, "## Dimension 1"),
        (3, "## Dimension 2"),
        (4, "## Dimension 3"),
    ):
        derived = Counter((r[dim_idx], r[1]) for r in rows)
        sec_start = next(i for i, l in enumerate(lines) if l.startswith(hdr_prefix))
        table_counts: Counter[tuple[str, str]] = Counter()
        seen_groups: set[str] = set()
        for line in lines[sec_start + 1 :]:
            if line.startswith("## "):
                break
            if line.startswith("| `"):
                cols = [c.strip().strip("`") for c in line.strip("|").split("|")]
                grp, p_n, u_n, t_n = cols[0], int(cols[2]), int(cols[3]), int(cols[4])
                assert p_n + u_n == t_n, f"bad row sum in {hdr_prefix}: {line}"
                assert grp not in seen_groups
                seen_groups.add(grp)
                if p_n:
                    table_counts[(grp, "PARTIAL")] = p_n
                if u_n:
                    table_counts[(grp, "UNSUPPORTED")] = u_n
        assert table_counts == derived, f"{hdr_prefix} tally mismatch: {table_counts} != {derived}"


def test_registry_files_respect_line_ceiling():
    for p in (
        REGISTRY_PATH,
        SCHEMA_PATH,
        GEN_PATH,
        DISC_PATH,
        HARNESS_PATH,
        REPO / "docs/architecture/z10f-architecture-expansion-plan.md",
        REPO / "docs/architecture/z10f-unsupported-partial-grouping.md",
        Path(__file__),
    ):
        lines = len(p.read_text(encoding="utf-8").splitlines())
        assert lines < 1000, f"{p} has {lines} lines (must be <1000)"
