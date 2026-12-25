# Measurements

Every file here is machine-generated. Do not hand-edit.

Each JSON file records the git commit and full environment that produced it. A
number that appears in `README.md` or `docs/architecture.md` must be traceable
to a file in this directory. If it is not, it is not a measurement.

## Regenerating

```bash
.venv/bin/python benchmarks/bench_argus.py --voc-dir /path/to/voc --lora-dir /path/to/loras --out docs/measurements/v200-<date>/gemma4_kat_v200_ab.json
.venv/bin/python benchmarks/profile_decode.py --lora-dir /path/to/loras --out docs/measurements/v201-<date>/decode_profile_v201.json
```

- [Z6 Final Report (`z6-final-report/REPORT.md`)](z6-final-report/REPORT.md) — Consolidated Z6.1–Z6.7 benchmarks, memory safety floor telemetry, Issue `#96` live validation, sanitized provenance JSONLs, honest disclosures, and Z7 GO/NO-GO (`origin/main @ 7b25ce65`).

## Claim classes

Keep these separate. Reporting one as another is the failure mode this
directory exists to prevent.

| class | what it measures | what it does **not** say |
|---|---|---|
| `reconstruction` | fidelity of a codec's compress/decompress round-trip | anything about model output quality |
| `runtime` | wall-clock latency, throughput, memory | anything about accuracy |
| `downstream` | end-to-end model behavior (perplexity, retrieval) | — |

## Reading `git_dirty`

A snapshot with `"git_dirty": true` was taken on a modified working tree and
**cannot be reproduced from its commit alone**. Such snapshots are acceptable
during development but must not back a published claim; regenerate on a clean
tree before release.
