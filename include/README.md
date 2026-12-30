# `include/` — Public C99 ABI Headers

## Responsibility

Defines Zwaan Inference's stable public C99 ABI boundary. Headers expose opaque handles and versioned POD structs with zero third-party (`llama_`, `ggml_`) or legacy (`argus_`) type leakage.

## Header Inventory

| Header | Library | Exported Symbols | Status |
| --- | --- | ---: | --- |
| `zwaan_engine.h` | `libzwaan_native_engine` | **`47` `ZWAAN_API`** | Frozen C99 ABI `v1` (`SOVERSION 1`) |
| `zwaan_encode.h` | `libzwaan_native_ext` | **`8` `ZWAAN_EXT_API`** | Optional additive extension |
| `zwaan_encdec.h` | `libzwaan_native_ext` | **`10` `ZWAAN_EXT_API`** | Optional additive extension |
| `zwaan_mm.h` | `libzwaan_native_ext` | **`11` `ZWAAN_EXT_API`** | Optional additive extension |
| `zwaan_spec.h` | `libzwaan_native_ext` | **`20` `ZWAAN_EXT_API`** | Optional additive extension |
| `zwaan_diffusion.h` | `libzwaan_native_ext` | **`8` `ZWAAN_EXT_API`** | Optional additive extension |
| `argus_engine.h` | Legacy compat only | — | Excluded from native-only source distributions (`MANIFEST.in`) |

Total optional extension surface: **`57` `ZWAAN_EXT_API` symbols**. Product SemVer changes independently from `SOVERSION 1`.

## Relationships

- Implemented by [`../engine/`](../engine/README.md) (`zwaan_native_abi_*.cpp`, `zwaan_ext_abi_*.cpp`).
- Consumed by [`../rust/`](../rust/README.md) (`zwaan-core/src/engine/`, `ext_ffi.rs`), [`../zwaan/`](../zwaan/README.md) (`_native_abi.py`, `_ext_ffi.py`), and external C/C++ integrators.

## Verification

```bash
grep -nE 'llama_|ggml_|argus_' include/zwaan_engine.h && exit 1 || echo "OK: zero leakage"
cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o /tmp/test_zwaan_c99_abi
/tmp/test_zwaan_c99_abi
```

## Documentation Links

- [API Reference Hub](../docs/api/README.md)
- [Core C99 ABI Reference](../docs/api/c-abi.md)
- [Canonical Architecture Guide](../docs/architecture/README.md)
