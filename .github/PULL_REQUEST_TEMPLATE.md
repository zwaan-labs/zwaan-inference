## Summary

<!-- Briefly describe what changed and why. For large changesets, include a short architecture overview, affected components, behavior changes, and key algorithmic trade-offs. -->

## Linked Issue / RFC

<!-- e.g. Fixes #123 or Related to #45 -->

## Scope & Compatibility

- [ ] Does not leak `llama_*` or `ggml_*` types into `include/zwaan_engine.h`
- [ ] Preserves native independence (`libzwaan_native_*` links zero `libllama`)
- [ ] Public ABI / CLI / env var compatibility checked (or breaking change explicitly documented)
- [ ] No historical benchmark artifacts (`docs/measurements/**`) altered unintentionally

## Verification & Correctness

<!-- Paste exact commands run and actual results (Rust tests, pytest, C99 ABI check, differential verifier). Explicitly note any untested platforms/scenarios as NOT TESTED. -->

- [ ] Tests pass locally
- [ ] Numerical / correctness checks verified (if touching execution, KV cache, tokenizer, or loader)

## Benchmark Impact (if applicable)

<!-- State model, quantization, context, KV dtype, backend, hardware, and baseline revision; separate cold vs. warm runs and disclose outliers. Leave N/A for non-performance PRs. -->

## AI Assistance Disclosure

AI-assisted contributions are welcome (see [`AI_POLICY.md`](../AI_POLICY.md)). Select all that apply for transparency (model names, prompts, and percentages are not required):

- [ ] No AI assistance
- [ ] AI-assisted research or review
- [ ] AI-assisted implementation
- [ ] Substantially AI-generated implementation

## Contributor Responsibility Checklist

- [ ] I reviewed and understand the submitted changes.
- [ ] I can explain the implementation and its trade-offs.
- [ ] I remain responsible for all submitted code.
- [ ] I disclosed relevant AI assistance.
- [ ] I reported the tests I actually performed.
- [ ] I documented known limitations and untested scenarios.
- [ ] I checked licensing and attribution where applicable.
