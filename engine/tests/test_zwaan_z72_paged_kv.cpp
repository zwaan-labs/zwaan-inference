// Zwaan Z7.2a + #205 Verification Suite:
//   1. zwaan_admission.h #205: cgroup exhausted 0 vs unknown effective_free_bytes_opt()
//   2. FIPS 180-4 SHA-256 + deterministic equal-size GGUF model_sha256 & tokenizer_sha256
//   3. G4 Paged KV architecture capability matrix & fail-closed dispatch
//   4. Per-layer KV dtype & per-layer rotation in PagedKvCache (CPU + GPU)
//   5. SWA sliding-window page reclamation + numerical parity vs contiguous SWA ring KV
//   6. Fragmentation / slab-span accounting & safe unpinned idle compaction
//   7. Optional C ABI zwaan_model_info_t check when libzwaan_native_engine.so + model path given

#include "zwaan_admission.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_checked_math.h"
#include "zwaan_gguf_digest.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_kv_cache.h"
#include "zwaan_paged_kv.h"
#include "zwaan_paged_kv_caps.h"
#include "zwaan_repack_loader.h"
#include "zwaan_state_compat.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct BufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu)); }
    void i32(int32_t v)  { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu)); }
    void str(const std::string & s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        str(k); u32(8u /* GGUF_TYPE_STRING */); str(v);
    }
    void kv_u32(const std::string & k, uint32_t v) {
        str(k); u32(4u /* GGUF_TYPE_UINT32 */); u32(v);
    }
    void kv_str_arr(const std::string & k, const std::vector<std::string> & vals) {
        str(k); u32(9u /* GGUF_TYPE_ARRAY */); u32(8u /* GGUF_TYPE_STRING */); u64(vals.size());
        for (const auto & v : vals) { str(v); }
    }
    void pad_to(size_t align) {
        while (align > 1 && (buf.size() % align) != 0) { buf.push_back(0u); }
    }
    void write_file(const fs::path & p) const {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        CHECK(f.good());
        f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        CHECK(f.good());
    }
};

void write_synth_gguf(const fs::path & p, const std::string & tok_a, uint8_t weight_seed) {
    BufWriter w;
    w.u32(0x46554747u); // "GGUF"
    w.u32(3u);          // version 3
    w.u64(1u);          // n_tensors
    w.u64(4u);          // n_kv
    w.kv_str("general.architecture", "qwen2");
    w.kv_u32("general.alignment", 32u);
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str_arr("tokenizer.ggml.tokens", {tok_a, "beta", "gama"});
    // Tensor descriptor: 1D F32[16] = 64 bytes
    w.str("blk.0.attn_norm.weight");
    w.u32(1u);
    w.u64(16u);
    w.u32(static_cast<uint32_t>(GGML_TYPE_F32));
    w.u64(0u);
    w.pad_to(32u);
    for (uint32_t i = 0; i < 16u; ++i) {
        const float v = static_cast<float>(weight_seed + i);
        const auto * b = reinterpret_cast<const uint8_t *>(&v);
        w.buf.insert(w.buf.end(), b, b + sizeof(float));
    }
    w.write_file(p);
}

std::vector<uint8_t> make_pattern(size_t bytes, uint8_t seed) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        v[i] = static_cast<uint8_t>((seed * 131u + i * 17u + (i >> 3)) & 0xFFu);
    }
    return v;
}

void append_tokens(PagedKvCache & kv, int32_t seq_id, const std::vector<int32_t> & toks, KvTier tier) {
    std::vector<int32_t> sids(toks.size(), seq_id);
    std::vector<int32_t> pos(toks.size());
    const int32_t base = kv.seq_n_used(seq_id);
    for (size_t i = 0; i < toks.size(); ++i) { pos[i] = base + static_cast<int32_t>(i); }
    PagedBatchPlan plan;
    CHECK(kv.prepare_batch_write(toks.data(), sids.data(), pos.data(), toks.size(), tier, plan) == PagedKvStatus::Ok);
    kv.commit_batch_write(plan);
    kv.release_exec_pins(plan);
}

void test_admission_issue_205() {
    constexpr uint64_t GiB = 1ULL << 30;
    ZwaanHostMemorySnapshot unknown{};
    unknown.mem_total_bytes = 32 * GiB;
    unknown.mem_available_bytes = 20 * GiB;
    unknown.mem_free_bytes = 0;
    unknown.cgroup_limit_bytes = 0;
    CHECK(!unknown.has_effective_free_bytes());
    CHECK(!unknown.effective_free_bytes_opt().has_value());
    CHECK(unknown.effective_free_bytes() == 0);
    CHECK(!should_evict_repack_os_cache_during_repack(unknown, 2 * GiB));

    // Exhausted cgroup with mem_free_bytes=0 and reclaimable inactive_file must return Some(0) and evict!
    ZwaanHostMemorySnapshot cg_exhausted{};
    cg_exhausted.mem_total_bytes = 32 * GiB;
    cg_exhausted.mem_available_bytes = 20 * GiB;
    cg_exhausted.mem_free_bytes = 0;
    cg_exhausted.cgroup_limit_bytes = 8 * GiB;
    cg_exhausted.cgroup_current_bytes = 8 * GiB;
    cg_exhausted.cgroup_inactive_file_bytes = 4 * GiB;
    CHECK(cg_exhausted.has_effective_free_bytes());
    CHECK(cg_exhausted.effective_free_bytes_opt().has_value());
    CHECK(*cg_exhausted.effective_free_bytes_opt() == 0u);
    CHECK(should_evict_repack_os_cache_during_repack(cg_exhausted, 2 * GiB));

    // Non-zero host mem_free with exhausted cgroup still clamps to Some(0).
    ZwaanHostMemorySnapshot cg_clamp = cg_exhausted;
    cg_clamp.mem_free_bytes = 6 * GiB;
    CHECK(cg_clamp.effective_free_bytes_opt().has_value());
    CHECK(*cg_clamp.effective_free_bytes_opt() == 0u);
    CHECK(should_evict_repack_os_cache_during_repack(cg_clamp, 2 * GiB));

    // Normal host mem_free with no cgroup returns Some(mem_free).
    ZwaanHostMemorySnapshot host_ok{};
    host_ok.mem_total_bytes = 32 * GiB;
    host_ok.mem_available_bytes = 20 * GiB;
    host_ok.mem_free_bytes = 4 * GiB;
    CHECK(host_ok.has_effective_free_bytes());
    CHECK(*host_ok.effective_free_bytes_opt() == 4 * GiB);
    CHECK(!should_evict_repack_os_cache_during_repack(host_ok, 2 * GiB));
}

void test_sha256_and_equal_size_ggufs() {
    {
        Sha256 h0;
        CHECK(h0.finalize_hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        Sha256 h1;
        h1.update("abc", 3);
        CHECK(h1.finalize_hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        // 56-byte boundary test (FIPS 180-4 multi-block padding check).
        const std::string s56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        Sha256 h56;
        h56.update(s56.data(), s56.size());
        CHECK(h56.finalize_hex() == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }

    const fs::path dir = fs::temp_directory_path() / "zwaan_z72_gguf_digest_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    const fs::path p_base    = dir / "base.gguf";
    const fs::path p_weights = dir / "diff_weights.gguf";
    const fs::path p_tok     = dir / "diff_tok.gguf";
    write_synth_gguf(p_base,    "alfa", 1u);
    write_synth_gguf(p_weights, "alfa", 2u);
    write_synth_gguf(p_tok,     "axfa", 1u);

    CHECK(fs::file_size(p_base) == fs::file_size(p_weights));
    CHECK(fs::file_size(p_base) == fs::file_size(p_tok));

    LoaderOptions opt{};
    opt.map_tensors = true;
    std::unique_ptr<NativeGgufModel> m_base, m_base2, m_w, m_t;
    CHECK(NativeGgufModel::open(p_base.string(), opt, m_base).ok());
    CHECK(NativeGgufModel::open(p_base.string(), opt, m_base2).ok());
    CHECK(NativeGgufModel::open(p_weights.string(), opt, m_w).ok());
    CHECK(NativeGgufModel::open(p_tok.string(), opt, m_t).ok());
    CHECK(m_base->total_tensor_bytes() == m_w->total_tensor_bytes());
    CHECK(m_base->total_tensor_bytes() == m_t->total_tensor_bytes());

    GgufIdentityDigests db{}, db2{}, dw{}, dt{};
    CHECK(compute_gguf_identity_digests(*m_base, db).ok());
    CHECK(compute_gguf_identity_digests(*m_base2, db2).ok());
    CHECK(compute_gguf_identity_digests(*m_w, dw).ok());
    CHECK(compute_gguf_identity_digests(*m_t, dt).ok());
    const std::string & mb = db.verified_model_sha256, & tb = db.tokenizer_sha256;
    const std::string & mb2 = db2.verified_model_sha256, & tb2 = db2.tokenizer_sha256;
    const std::string & mw = dw.verified_model_sha256, & tw = dw.tokenizer_sha256;
    const std::string & mt = dt.verified_model_sha256, & tt = dt.tokenizer_sha256;

    CHECK(db.kind == ModelIdentityKind::VerifiedFullSha256 && db.sampled_fingerprint.empty());
    CHECK(!db.shard_replaced_on_disk && !db.instance_scoped_id.empty());
    CHECK(mb.size() == 64 && tb.size() == 64);
    CHECK(mb.rfind("gguf_bytes:", 0) != 0);
    CHECK(mb == mb2 && tb == tb2);       // deterministic across opens
    CHECK(mb != mw && tb == tw);         // weight change alters model_sha256 only
    CHECK(mb != mt && tb != tt);         // tokenizer mutation alters BOTH digests

    // Repeated calls must return cached digests without touching the file descriptor or mmap.
    {
        GgufIdentityDigests dc{}, dm{};
        m_base->unmap();
        CHECK(!m_base->is_mapped());
        CHECK(compute_gguf_identity_digests(*m_base, dc).ok());
        CHECK(dc.verified_model_sha256 == mb && dc.tokenizer_sha256 == tb);
        CHECK(dc.instance_scoped_id == db.instance_scoped_id);
        NativeGgufModel moved(std::move(*m_base));
        CHECK(compute_gguf_identity_digests(moved, dm).ok());
        CHECK(dm.verified_model_sha256 == mb && dm.tokenizer_sha256 == tb);
        CHECK(dm.instance_scoped_id == db.instance_scoped_id);
    }

    auto write_sized_gguf = [](const fs::path & p, uint64_t tensor_bytes, uint64_t mut_off, uint8_t mut_val, bool fill_dense) -> uint64_t {
        BufWriter w;
        w.u32(0x46554747u); w.u32(3u); w.u64(1u); w.u64(4u);
        w.kv_str("general.architecture", "qwen2");
        w.kv_u32("general.alignment", 32u);
        w.kv_str("tokenizer.ggml.model", "gpt2");
        w.kv_str_arr("tokenizer.ggml.tokens", {"alfa", "beta"});
        w.str("blk.0.attn_norm.weight"); w.u32(1u); w.u64(tensor_bytes / sizeof(float));
        w.u32(static_cast<uint32_t>(GGML_TYPE_F32)); w.u64(0u); w.pad_to(32u);
        const uint64_t data_off = w.buf.size();
        w.write_file(p);
        if (fill_dense) {
            std::ofstream f(p, std::ios::binary | std::ios::app);
            CHECK(f.good());
            std::vector<uint8_t> chunk(64ULL << 10, 0x3Cu);
            for (uint64_t rem = tensor_bytes; rem > 0;) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
                f.write(reinterpret_cast<const char *>(chunk.data()), static_cast<std::streamsize>(n));
                rem -= n;
            }
            CHECK(f.good());
        } else {
            fs::resize_file(p, data_off + tensor_bytes);
        }
        if (mut_off < tensor_bytes) {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            CHECK(f.good());
            f.seekp(static_cast<std::streamoff>(data_off + mut_off));
            const char b = static_cast<char>(mut_val);
            f.write(&b, 1);
            CHECK(f.good());
        }
        return data_off;
    };

    // Difference strictly outside sampled 4x4 KiB windows (parameterized threshold for speed).
    {
        constexpr uint64_t kBytes = 256ULL << 10;
        constexpr uint64_t kSmallThreshold = 16ULL << 10;
        constexpr uint64_t kOutsideOff = 8ULL << 10; // strictly between window 0 [0,4K) and window 1 [84K,88K)
        const fs::path p_oa = dir / "outside_a.gguf", p_ob = dir / "outside_b.gguf";
        (void) write_sized_gguf(p_oa, kBytes, kOutsideOff, 0x11u, true);
        (void) write_sized_gguf(p_ob, kBytes, kOutsideOff, 0x22u, true);
        std::unique_ptr<NativeGgufModel> m_oa, m_ob;
        CHECK(NativeGgufModel::open(p_oa.string(), opt, m_oa).ok());
        CHECK(NativeGgufModel::open(p_ob.string(), opt, m_ob).ok());
        GgufIdentityDigests da{}, db_s{}, daf{}, dbf{};
        CHECK(compute_gguf_identity_digests(*m_oa, da, kSmallThreshold).ok());
        CHECK(compute_gguf_identity_digests(*m_ob, db_s, kSmallThreshold).ok());
        CHECK(da.kind == ModelIdentityKind::SampledFingerprint && db_s.kind == ModelIdentityKind::SampledFingerprint);
        CHECK(da.verified_model_sha256.empty() && db_s.verified_model_sha256.empty());
        CHECK(da.sampled_fingerprint.rfind("sampled-fp-v1:", 0) == 0);
        CHECK(da.sampled_fingerprint == db_s.sampled_fingerprint); // diff lies strictly outside sampled windows
        CHECK(da.instance_scoped_id.rfind("instance-scoped:", 0) == 0);
        CHECK(da.instance_scoped_id != db_s.instance_scoped_id);
        // Cross-instance PrefixIdentity and unverified StateCompatDescriptor MUST be rejected.
        PrefixIdentity pa{}, pb{};
        pa.model_sha256 = da.instance_scoped_id; pa.tokenizer_sha256 = da.tokenizer_sha256; pa.token_ids = {1, 2};
        pb.model_sha256 = db_s.instance_scoped_id; pb.tokenizer_sha256 = db_s.tokenizer_sha256; pb.token_ids = {1, 2};
        CHECK(!(pa == pb));
        StateCompatDescriptor sua{}, sub{};
        sua.model_identity_verified = false; sua.model_sampled_fingerprint = da.sampled_fingerprint;
        sub = sua;
        CHECK(!evaluate_state_compatibility(sua, sub, StateTransitionKind::ReuseInPlace).compatible());
        // Explicit full SHA-256 distinguishes the two files cleanly and upgrades cache.
        CHECK(compute_gguf_full_sha256(*m_oa, daf).ok() && compute_gguf_full_sha256(*m_ob, dbf).ok());
        CHECK(daf.kind == ModelIdentityKind::VerifiedFullSha256 && dbf.kind == ModelIdentityKind::VerifiedFullSha256);
        CHECK(daf.verified_model_sha256.size() == 64 && daf.verified_model_sha256 != dbf.verified_model_sha256);
    }

    // Cache invalidation on in-place mutation and atomic temp+rename shard replacement.
    {
        const fs::path p_mut = dir / "mutate.gguf";
        const uint64_t data_off = write_sized_gguf(p_mut, 32ULL << 10, 0u, 0x01u, true);
        std::unique_ptr<NativeGgufModel> m_mut;
        CHECK(NativeGgufModel::open(p_mut.string(), opt, m_mut).ok());
        GgufIdentityDigests d0{}, d1{}, d2{};
        CHECK(compute_gguf_identity_digests(*m_mut, d0).ok());
        CHECK(d0.kind == ModelIdentityKind::VerifiedFullSha256 && !d0.shard_replaced_on_disk);
        // In-place mutation (same inode, bumped mtime) invalidates cache and rotates instance_scoped_id.
        {
            std::fstream f(p_mut, std::ios::in | std::ios::out | std::ios::binary);
            CHECK(f.good());
            f.seekp(static_cast<std::streamoff>(data_off));
            const char b = 0x7Fu;
            f.write(&b, 1);
            CHECK(f.good());
        }
        fs::last_write_time(p_mut, fs::last_write_time(p_mut) + std::chrono::seconds(2));
        CHECK(compute_gguf_identity_digests(*m_mut, d1).ok());
        CHECK(d1.kind == ModelIdentityKind::VerifiedFullSha256 && !d1.shard_replaced_on_disk);
        CHECK(d1.verified_model_sha256 != d0.verified_model_sha256);
        CHECK(d1.instance_scoped_id != d0.instance_scoped_id);
        // Atomic temp+rename changes inode while open fd persists -> shard_replaced_on_disk=true.
        const fs::path p_tmp = dir / "mutate.gguf.tmp";
        (void) write_sized_gguf(p_tmp, 32ULL << 10, 0u, 0x55u, true);
        fs::rename(p_tmp, p_mut);
        CHECK(compute_gguf_identity_digests(*m_mut, d2).ok());
        CHECK(d2.shard_replaced_on_disk && d2.verified_model_sha256.empty());
        CHECK(d2.kind == ModelIdentityKind::SampledFingerprint);
        CHECK(d2.instance_scoped_id != d1.instance_scoped_id);
    }

#if defined(__linux__)
    // Linux RssFile guard: full-hashing a 16 MiB mmap-backed tensor via read_*_slice_no_rss must NOT fault pages into RssFile.
    {
        auto read_rss_file_kib = []() -> int64_t {
            std::ifstream st("/proc/self/status");
            std::string line;
            while (std::getline(st, line)) {
                if (line.rfind("RssFile:", 0) == 0) { return std::strtoll(line.c_str() + 8, nullptr, 10); }
            }
            return -1;
        };
        const fs::path p_rss = dir / "rss_check_16m.gguf";
        const uint64_t data_off = write_sized_gguf(p_rss, 16ULL << 20, 0u, 0x5Au, true);
        std::unique_ptr<NativeGgufModel> m_rss;
        CHECK(NativeGgufModel::open(p_rss.string(), opt, m_rss).ok());
        CHECK(m_rss->is_mapped() && m_rss->shard_fd(0) >= 0);
        uint8_t byte0 = 0;
        CHECK(m_rss->read_shard_slice_no_rss(0u, data_off, 1u, &byte0).ok() && byte0 == 0x5Au);
        const int64_t rss_before = read_rss_file_kib();
        GgufIdentityDigests dr{};
        CHECK(compute_gguf_identity_digests(*m_rss, dr).ok());
        const int64_t rss_after = read_rss_file_kib();
        CHECK(rss_before >= 0 && rss_after >= 0);
        const int64_t rss_delta_kib = rss_after - rss_before;
        std::printf("  [digest-no-rss] tensor=16MiB rss_file_delta=%lld KiB\n", static_cast<long long>(rss_delta_kib));
        CHECK(rss_delta_kib <= 256);
    }
#endif

    // PrefixIdentity & StateCompatDescriptor must distinguish tokenizer_sha256.
    PrefixIdentity id1{}, id2{};
    id1.model_sha256 = mb; id1.tokenizer_sha256 = tb; id1.token_ids = {1, 2, 3};
    id2 = id1;
    CHECK(id1 == id2);
    id2.tokenizer_sha256 = tt;
    CHECK(!(id1 == id2));

    StateCompatDescriptor cd1{}, cd2{};
    cd1.model_sha256 = mb; cd1.tokenizer_sha256 = tb;
    cd2 = cd1; cd2.tokenizer_sha256 = tt;
    CHECK(!evaluate_state_compatibility(cd1, cd2, StateTransitionKind::ReuseInPlace).compatible());

    // PagedKvCache attach_cached_prefix must NOT hit across differing tokenizer_sha256.
    ZwaanBufferPool pool;
    PagedKvCache kv_tok;
    PagedKvConfig pcfg{};
    pcfg.n_layers = 1; pcfg.n_head_kv = 1; pcfg.head_dim_k = 64; pcfg.head_dim_v = 64;
    pcfg.n_ctx = 64; pcfg.n_seq_max = 2; pcfg.block_size = 4; pcfg.host_blocks = 8;
    pcfg.kv_offload = false; pcfg.enable_kv_rotation = false; pcfg.enable_prefix_cache = true;
    pcfg.model_sha256 = mb; pcfg.tokenizer_sha256 = tb; pcfg.arch_kind = "qwen2";
    CHECK(kv_tok.allocate(pool, nullptr, nullptr, nullptr, pcfg) == PagedKvStatus::Ok);
    std::string err;
    CHECK(kv_tok.set_seq_isolation_domain(0, "tenant-a", &err) == PagedKvStatus::Ok);
    append_tokens(kv_tok, 0, {10, 11, 12, 13}, KvTier::Host);
    CHECK(kv_tok.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
    int32_t s1 = -1, reused = 0;
    CHECK(kv_tok.create_seq(-1, s1, &err) == PagedKvStatus::Ok);
    CHECK(kv_tok.set_seq_isolation_domain(s1, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(kv_tok.attach_cached_prefix(s1, {10, 11, 12, 13}, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 4);

    // Same model_sha256, different tokenizer_sha256 must miss cleanly.
    PagedKvCache kv_tok2;
    ZwaanBufferPool pool2;
    pcfg.tokenizer_sha256 = tt;
    CHECK(kv_tok2.allocate(pool2, nullptr, nullptr, nullptr, pcfg) == PagedKvStatus::Ok);
    CHECK(kv_tok2.set_seq_isolation_domain(0, "tenant-a", &err) == PagedKvStatus::Ok);
    append_tokens(kv_tok2, 0, {10, 11, 12, 13}, KvTier::Host);
    CHECK(kv_tok2.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
    CHECK(kv_tok2.create_seq(-1, s1, &err) == PagedKvStatus::Ok);
    CHECK(kv_tok2.set_seq_isolation_domain(s1, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(kv_tok2.attach_cached_prefix(s1, {10, 11, 12, 13}, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 4);

    fs::remove_all(dir, ec);
}

void test_capability_matrix() {
    // Dense
    {
        ModelArchDesc a{};
        a.kind = ArchKind::Qwen2Dense; a.arch_name = "qwen2";
        a.n_layers = 4; a.n_head_kv = 2; a.head_dim_k = 64; a.head_dim_v = 64;
        PagedKvCapRequest r{};
        r.arch = &a; r.type_k = GGML_TYPE_Q8_0; r.type_v = GGML_TYPE_Q8_0;
        r.flash_attn = true; r.block_size = 16; r.g3_abi_boundary = true;
        auto d = evaluate_paged_kv_capabilities(r);
        CHECK(d.allowed && d.family == PagedKvArchFamily::DenseFullAttn && !d.swa_reclaim_supported);

        // Quant alignment vs logical page size separation
        r.flash_attn = false;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed); // quantized V requires FA
        r.flash_attn = true; r.type_k = GGML_TYPE_F32; r.type_v = GGML_TYPE_F32;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed); // F32 forbids FA
        r.type_k = GGML_TYPE_Q8_0; r.type_v = GGML_TYPE_Q8_0; r.block_size = 0;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed); // bad token page size
        r.block_size = 1025;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed);
        r.block_size = 16; a.head_dim_k = 48;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed); // 48 % 32 != 0
    }
    // MoE: allowed internally, fail-closed at G3 ABI boundary (fallback only when non-explicit)
    {
        ModelArchDesc a{};
        a.kind = ArchKind::Olmoe; a.arch_name = "olmoe";
        a.n_layers = 4; a.n_head_kv = 4; a.head_dim_k = 64; a.head_dim_v = 64;
        a.moe.enabled = true; a.moe.n_expert = 64; a.moe.n_expert_used = 8;
        PagedKvCapRequest r{};
        r.arch = &a; r.block_size = 16; r.g3_abi_boundary = false;
        auto d_int = evaluate_paged_kv_capabilities(r);
        CHECK(d_int.allowed && d_int.family == PagedKvArchFamily::Moe);

        r.g3_abi_boundary = true; r.explicit_paged_request = true;
        auto d_exp = evaluate_paged_kv_capabilities(r);
        CHECK(!d_exp.allowed && !d_exp.fallback_to_contiguous);

        r.explicit_paged_request = false;
        auto d_auto = evaluate_paged_kv_capabilities(r);
        CHECK(!d_auto.allowed && d_auto.fallback_to_contiguous);
    }
    // SWA/Hetero (Gemma4-like mixed hd=256 SWA + hd=512 global)
    {
        ModelArchDesc a{};
        a.kind = ArchKind::Gemma4Dense; a.arch_name = "gemma4";
        a.n_layers = 4; a.n_head_kv = 2; a.head_dim_k = 256; a.head_dim_v = 256;
        a.head_dim_k_per_layer = {256, 256, 256, 512};
        a.head_dim_v_per_layer = {256, 256, 256, 512};
        a.is_swa_layer = {1, 1, 1, 0};
        a.any_swa_layer = true; a.has_hetero_kv = true; a.sliding_window = 64;
        PagedKvCapRequest r{};
        r.arch = &a; r.type_k = GGML_TYPE_Q8_0; r.type_v = GGML_TYPE_Q8_0;
        r.flash_attn = true; r.kv_offload = true; r.has_gpu = true; r.enable_mixed_kv_dtype = true;
        auto d = evaluate_paged_kv_capabilities(r);
        CHECK(d.allowed && d.family == PagedKvArchFamily::SwaHetero);
        CHECK(d.promoted_mixed_layers == 1u);
        CHECK(d.eff_type_k[0] == GGML_TYPE_Q8_0 && d.eff_type_k[3] == GGML_TYPE_F16);
        CHECK(!d.all_kv_owners_swa && !d.swa_reclaim_supported); // global layer present

        // Pure-SWA enables whole-block reclamation
        a.is_swa_layer = {1, 1, 1, 1};
        auto d_pure = evaluate_paged_kv_capabilities(r);
        CHECK(d_pure.allowed && d_pure.all_kv_owners_swa && d_pure.swa_reclaim_supported);
    }
    // Hybrid/Recurrent
    {
        ModelArchDesc a{};
        a.kind = ArchKind::Qwen35Dense; a.arch_name = "qwen35";
        a.n_layers = 4; a.n_head_kv = 2; a.head_dim_k = 64; a.head_dim_v = 64;
        a.kv_source_layer = {-2, -2, -2, -1};
        PagedKvCapRequest r{};
        r.arch = &a; r.n_seq_max = 2; r.enable_recurrent_tx_backups = true;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed); // inactive recurrent schema
        a.recurrent.kind = RecurrentStateKind::DeltaNet;
        a.recurrent.recurrent_layers = 3;
        auto d_ok = evaluate_paged_kv_capabilities(r);
        CHECK(d_ok.allowed && d_ok.family == PagedKvArchFamily::HybridRecurrent && d_ok.requires_joint_recurrent_tx);
        r.enable_recurrent_tx_backups = false;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed); // multi-seq requires tx backups
    }
    // Unsupported arch
    {
        ModelArchDesc a{};
        a.kind = ArchKind::Unsupported; a.arch_name = "unknown_arch"; a.n_layers = 2;
        PagedKvCapRequest r{}; r.arch = &a;
        CHECK(!evaluate_paged_kv_capabilities(r).allowed);
    }
}

void test_per_layer_mixed_dtype(ggml_backend_dev_t gpu_dev, ggml_backend_t gpu_be, ggml_backend_t cpu_be) {
    ZwaanBufferPool pool_mix, pool_f16;
    PagedKvCache kv_mix, kv_f16;
    PagedKvConfig c{};
    c.n_layers = 4;
    c.n_head_kv = 2;
    c.head_dim_k = 256;
    c.head_dim_v = 256;
    c.head_dim_k_per_layer = {256, 256, 256, 512};
    c.head_dim_v_per_layer = {256, 256, 256, 512};
    c.type_k = GGML_TYPE_Q8_0;
    c.type_v = GGML_TYPE_Q8_0;
    c.type_k_per_layer = {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    c.type_v_per_layer = {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    c.n_ctx = 128;
    c.n_seq_max = 4;
    c.block_size = 16;
    c.gpu_blocks = gpu_dev ? 4u : 0u;
    c.host_blocks = 8u;
    c.kv_offload = (gpu_dev != nullptr);
    c.flash_attn = true;
    c.enable_kv_rotation = true;
    c.enable_checksums = true;
    c.model_sha256 = "mixtest";
    std::string err;
    CHECK(kv_mix.allocate(pool_mix, gpu_dev, gpu_be, cpu_be, c, &err) == PagedKvStatus::Ok);
    CHECK(kv_mix.type_k_at(0) == GGML_TYPE_Q8_0 && kv_mix.type_k_at(3) == GGML_TYPE_F16);
    CHECK(kv_mix.k_layer(0, KvTier::Host)->type == GGML_TYPE_Q8_0);
    CHECK(kv_mix.k_layer(3, KvTier::Host)->type == GGML_TYPE_F16);
    CHECK(kv_mix.k_rot_at(0) != nullptr && kv_mix.k_rot_at(3) == nullptr);
    CHECK(kv_mix.v_rot_at(0) != nullptr && kv_mix.v_rot_at(3) == nullptr);
    CHECK(kv_mix.k_row_bytes_at(0) < kv_mix.k_row_bytes_at(3));

    // Compare total block bytes against uniform F16.
    PagedKvConfig cf = c;
    cf.type_k = GGML_TYPE_F16; cf.type_v = GGML_TYPE_F16;
    cf.type_k_per_layer = {GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16};
    cf.type_v_per_layer = {GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16};
    CHECK(kv_f16.allocate(pool_f16, gpu_dev, gpu_be, cpu_be, cf, &err) == PagedKvStatus::Ok);
    CHECK(kv_mix.block_bytes_all_layers() < kv_f16.block_bytes_all_layers());

    // Reject shared alias dtype mismatch.
    PagedKvConfig c_bad = c;
    c_bad.kv_source_layer = {-1, -1, -1, 0};
    c_bad.head_dim_k_per_layer = {256, 256, 256, 256};
    c_bad.head_dim_v_per_layer = {256, 256, 256, 256};
    PagedKvCache kv_bad;
    ZwaanBufferPool pool_bad;
    CHECK(kv_bad.allocate(pool_bad, gpu_dev, gpu_be, cpu_be, c_bad, &err) != PagedKvStatus::Ok);

    // Write per-layer data, seal, fork, COW, migrate GPU<->Host if GPU present.
    const KvTier exec_t = gpu_dev ? KvTier::Gpu : KvTier::Host;
    std::vector<int32_t> toks(20);
    for (int i = 0; i < 20; ++i) { toks[static_cast<size_t>(i)] = 100 + i; }
    append_tokens(kv_mix, 0, toks, exec_t);
    auto h0 = kv_mix.seq_block_handles(0);
    for (int32_t il = 0; il < 4; ++il) {
        CHECK(kv_mix.write_block_k_from_host(h0[0], il, make_pattern(kv_mix.k_row_bytes_at(il) * 16u, static_cast<uint8_t>(11 + il))));
        CHECK(kv_mix.write_block_v_from_host(h0[0], il, make_pattern(kv_mix.v_row_bytes_at(il) * 16u, static_cast<uint8_t>(33 + il))));
    }
    CHECK(kv_mix.seal_seq_prefix(0, 16, &err) == PagedKvStatus::Ok);
    if (gpu_dev) {
        CHECK(kv_mix.migrate_seq(0, KvTier::Host, false, &err) == PagedKvStatus::Ok);
        CHECK(kv_mix.migrate_seq(0, KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
    }
    std::vector<uint8_t> out;
    for (int32_t il = 0; il < 4; ++il) {
        auto exp_k = make_pattern(kv_mix.k_row_bytes_at(il) * 16u, static_cast<uint8_t>(11 + il));
        CHECK(kv_mix.copy_block_k_to_host(h0[0], il, out) && out == exp_k);
    }
    CHECK(kv_mix.check_invariants(&err));
}

void test_swa_reclaim_and_parity(ggml_backend_t cpu_be) {
    // 1. Strict window reclamation boundary + fail-closed rollback/fork/seal/overwrite + pinning.
    {
        ZwaanBufferPool pool;
        PagedKvCache kv;
        PagedKvConfig c{};
        c.n_layers = 2; c.n_head_kv = 2; c.head_dim_k = 64; c.head_dim_v = 64;
        c.n_ctx = 512; c.n_seq_max = 4; c.block_size = 16; c.host_blocks = 20;
        c.type_k = GGML_TYPE_F16; c.type_v = GGML_TYPE_F16;
        c.kv_offload = false; c.flash_attn = true; c.enable_kv_rotation = false;
        c.sliding_window = 64; c.is_swa_layer = {1, 1}; c.enable_swa_reclaim = true;
        std::string err;
        CHECK(kv.allocate(pool, nullptr, nullptr, cpu_be, c, &err) == PagedKvStatus::Ok);
        CHECK(kv.swa_reclaim_active());

        std::vector<int32_t> toks(256);
        for (int i = 0; i < 256; ++i) { toks[static_cast<size_t>(i)] = i + 1; }
        append_tokens(kv, 0, toks, KvTier::Host);
        // Pin block 0 first -> reclaim must halt at pinned block!
        auto h_init = kv.seq_block_handles(0);
        CHECK(kv.pin_block(h_init[0], &err) == PagedKvStatus::Ok);
        CHECK(kv.reclaim_swa_blocks(0) == 0u);
        CHECK(kv.unpin_block(h_init[0], &err) == PagedKvStatus::Ok);

        // max_pos = 255, W = 64 => cutoff = 191. Blocks [0..10] satisfy (lb+1)*16 <= 191 (176 <= 191); block 11 ends at 192 > 191.
        const uint32_t rec = kv.reclaim_swa_blocks(0);
        CHECK(rec == 11u);
        CHECK(kv.seq_swa_evicted_blocks(0) == 11u);
        CHECK(kv.stats().swa_blocks_reclaimed == 11u);
        CHECK(kv.stats().host_blocks_used == 5u);
        CHECK(kv.check_invariants(&err));

        KvTier tier{}; int64_t pslot = -1;
        CHECK(kv.resolve_position(0, 0, tier, pslot) == PagedKvStatus::InvalidArgument);
        CHECK(kv.resolve_position(0, 175, tier, pslot) == PagedKvStatus::InvalidArgument);
        CHECK(kv.resolve_position(0, 176, tier, pslot) == PagedKvStatus::Ok && pslot >= 0);
        CHECK(kv.resolve_position(0, 255, tier, pslot) == PagedKvStatus::Ok && pslot >= 0);

        // Fail-closed rollback, overwrite, seal, fork across evicted window.
        CHECK(kv.rollback_seq_range(0, 100, -1, &err) == PagedKvStatus::InvalidArgument);
        CHECK(kv.seal_seq_prefix(0, 200, &err) == PagedKvStatus::InvalidArgument);
        int32_t s1 = -1, reused = 0;
        CHECK(kv.create_seq(-1, s1, &err) == PagedKvStatus::Ok);
        CHECK(kv.fork_seq_prefix(0, s1, 200, reused, &err) == PagedKvStatus::InvalidArgument);
        {
            const int32_t tok = 999, sid = 0, pos = 100;
            PagedBatchPlan bad;
            CHECK(kv.prepare_batch_write(&tok, &sid, &pos, 1, KvTier::Host, bad) == PagedKvStatus::InvalidArgument);
        }
        CHECK(kv.check_invariants(&err));
    }

    // 2. Numerical parity: PagedKvCache (with SWA reclamation) vs contiguous NativeKvCache SWA ring.
    {
        constexpr int64_t n_head = 2, n_head_kv = 2, hd = 64, win = 64;
        constexpr int32_t n_ctx = 512, n_tokens = 192, bs = 16;
        ZwaanBufferPool p_ring, p_pg;
        NativeKvCache kv_ring;
        PagedKvCache kv_pg;

        KvCacheConfig rc{};
        rc.n_layers = 1; rc.n_head_kv = n_head_kv; rc.head_dim_k = hd; rc.head_dim_v = hd;
        rc.n_ctx = n_ctx; rc.n_seq_max = 1; rc.type_k = GGML_TYPE_F16; rc.type_v = GGML_TYPE_F16;
        rc.kv_offload = false; rc.flash_attn = true; rc.enable_kv_rotation = false;
        rc.sliding_window = win; rc.n_ubatch = 64; rc.is_swa_layer = {1}; rc.enable_swa_ring = true;
        std::string err;
        CHECK(kv_ring.allocate(p_ring, nullptr, rc, &err));

        PagedKvConfig pc{};
        pc.n_layers = 1; pc.n_head_kv = n_head_kv; pc.head_dim_k = hd; pc.head_dim_v = hd;
        pc.n_ctx = n_ctx; pc.n_seq_max = 1; pc.block_size = bs; pc.host_blocks = 20;
        pc.type_k = GGML_TYPE_F16; pc.type_v = GGML_TYPE_F16;
        pc.kv_offload = false; pc.flash_attn = true; pc.enable_kv_rotation = false;
        pc.sliding_window = win; pc.is_swa_layer = {1}; pc.enable_swa_reclaim = true;
        CHECK(kv_pg.allocate(p_pg, nullptr, nullptr, cpu_be, pc, &err) == PagedKvStatus::Ok);

        // Deterministic synthetic K/V rows (F16) and Q vector (F32) for query position p_q = n_tokens - 1.
        std::vector<ggml_fp16_t> k_all(static_cast<size_t>(n_tokens * n_head_kv * hd));
        std::vector<ggml_fp16_t> v_all(static_cast<size_t>(n_tokens * n_head_kv * hd));
        for (size_t i = 0; i < k_all.size(); ++i) {
            k_all[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i) * 0.031f) * 0.5f);
            v_all[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i) * 0.023f) * 0.5f);
        }
        std::vector<float> q_vec(static_cast<size_t>(n_head * hd));
        for (size_t i = 0; i < q_vec.size(); ++i) {
            q_vec[i] = std::sin(static_cast<float>(i) * 0.071f);
        }
        const size_t row_bytes = static_cast<size_t>(n_head_kv * hd) * sizeof(ggml_fp16_t);
        const int32_t ring_cap = kv_ring.swa_kv_capacity();
        CHECK(kv_ring.is_swa_ring_active());
        CHECK(ring_cap < n_ctx);

        for (int32_t base = 0; base < n_tokens; base += 64) {
            std::vector<int32_t> toks(64, 1), sids(64, 0), pos(64);
            for (int i = 0; i < 64; ++i) { pos[static_cast<size_t>(i)] = base + i; }
            BatchKvPlan rplan{};
            CHECK(kv_ring.prepare_batch_write(nullptr, pos.data(), pos.size(), rplan));
            PagedBatchPlan pplan{};
            CHECK(kv_pg.prepare_batch_write(toks.data(), sids.data(), pos.data(), pos.size(), KvTier::Host, pplan) == PagedKvStatus::Ok);
            for (int i = 0; i < 64; ++i) {
                const int32_t p = base + i;
                const int32_t rslot = kv_ring.swa_kv_slot(p);
                uint8_t * rk = static_cast<uint8_t *>(kv_ring.k_layer(0)->data) + static_cast<size_t>(rslot) * row_bytes;
                uint8_t * rv = static_cast<uint8_t *>(kv_ring.v_layer(0)->data) + static_cast<size_t>(rslot) * row_bytes;
                std::memcpy(rk, k_all.data() + static_cast<size_t>(p * n_head_kv * hd), row_bytes);
                std::memcpy(rv, v_all.data() + static_cast<size_t>(p * n_head_kv * hd), row_bytes);

                const int64_t pslot = pplan.kv_idxs[static_cast<size_t>(i)];
                uint8_t * pk = static_cast<uint8_t *>(kv_pg.k_layer(0, KvTier::Host)->data) + static_cast<size_t>(pslot) * row_bytes;
                uint8_t * pv = static_cast<uint8_t *>(kv_pg.v_layer(0, KvTier::Host)->data) + static_cast<size_t>(pslot) * row_bytes;
                std::memcpy(pk, k_all.data() + static_cast<size_t>(p * n_head_kv * hd), row_bytes);
                std::memcpy(pv, v_all.data() + static_cast<size_t>(p * n_head_kv * hd), row_bytes);
            }
            kv_ring.commit_batch_write(rplan);
            kv_pg.commit_batch_write(pplan);
            kv_pg.release_exec_pins(pplan);
        }
        CHECK(kv_pg.reclaim_swa_blocks(0) > 0u);
        CHECK(kv_pg.check_invariants(&err));

        const int32_t p_q = n_tokens - 1;
        const int32_t p_min = p_q - static_cast<int32_t>(win) + 1;
        auto run_fa = [&](bool paged) -> std::vector<float> {
            const int32_t n_kv = paged ? kv_pg.tier_slot_capacity(KvTier::Host) : ring_cap;
            std::vector<uint8_t> meta(128 * 1024);
            ggml_init_params gp{meta.size(), meta.data(), true};
            ggml_context * ctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * qt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, 1, n_head, 1);
            ggml_tensor * mt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
            ggml_tensor * kv_k = paged ? kv_pg.build_k_read_view(ctx, 0, KvTier::Host, n_kv)
                                       : kv_ring.build_k_read_view(ctx, 0, n_kv);
            ggml_tensor * kv_v = paged ? kv_pg.build_v_read_view(ctx, 0, KvTier::Host, n_kv)
                                       : kv_ring.build_v_read_view(ctx, 0, n_kv);
            ggml_tensor * kp = ggml_permute(ctx, kv_k, 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(ctx, kv_v, 0, 2, 1, 3);
            ggml_tensor * fa = ggml_flash_attn_ext(ctx, qt, kp, vp, mt, 1.0f / std::sqrt(static_cast<float>(hd)), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<int32_t>(std::min<int64_t>(win, n_kv)));
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            ggml_build_forward_expand(gf, fa);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_be);
            CHECK(buf != nullptr);
            std::memcpy(qt->data, q_vec.data(), q_vec.size() * sizeof(float));
            auto * mp = static_cast<ggml_fp16_t *>(mt->data);
            const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
            const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
            std::fill_n(mp, static_cast<size_t>(n_kv), ninf);
            if (paged) {
                std::vector<uint32_t> slots;
                CHECK(kv_pg.seq_block_slots(0, slots));
                for (int32_t cp = p_min; cp <= p_q; ++cp) {
                    const uint32_t sl = slots[static_cast<size_t>(cp) / bs];
                    CHECK(sl != UINT32_MAX);
                    mp[static_cast<size_t>(sl * bs + (static_cast<uint32_t>(cp) % bs))] = zero;
                }
            } else {
                for (int32_t c = 0; c < n_kv; ++c) {
                    const int32_t cp = kv_ring.swa_cell_pos(c);
                    if (cp >= p_min && cp <= p_q) { mp[c] = zero; }
                }
            }
            CHECK(ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> out(static_cast<size_t>(n_head * hd));
            std::memcpy(out.data(), fa->data, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        const auto out_ring = run_fa(false);
        const auto out_pg = run_fa(true);
        float max_d = 0.0f;
        for (size_t i = 0; i < out_ring.size(); ++i) {
            CHECK(std::isfinite(out_ring[i]) && std::isfinite(out_pg[i]));
            max_d = std::max(max_d, std::fabs(out_ring[i] - out_pg[i]));
        }
        std::printf("  [swa-reclaim-parity] max_abs_diff=%.3e\n", static_cast<double>(max_d));
        CHECK(max_d < 1e-4f);
    }
}

void test_fragmentation_and_compaction() {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    PagedKvConfig c{};
    c.n_layers = 2; c.n_head_kv = 2; c.head_dim_k = 64; c.head_dim_v = 64;
    c.n_ctx = 128; c.n_seq_max = 8; c.block_size = 16; c.host_blocks = 8;
    c.type_k = GGML_TYPE_F16; c.type_v = GGML_TYPE_F16;
    c.kv_offload = false; c.enable_kv_rotation = false; c.enable_checksums = true;
    c.model_sha256 = "compact-test";
    std::string err;
    CHECK(kv.allocate(pool, nullptr, nullptr, nullptr, c, &err) == PagedKvStatus::Ok);

    // Allocate 6 sequences (slots 0..5), write unique patterns, seal seq 5 prefix, then destroy seq 0..3 -> huge holes!
    std::vector<int32_t> sids(6, 0);
    for (int i = 1; i < 6; ++i) {
        CHECK(kv.create_seq(i, sids[static_cast<size_t>(i)], &err) == PagedKvStatus::Ok);
    }
    for (int i = 0; i < 6; ++i) {
        CHECK(kv.set_seq_isolation_domain(i, "dom", &err) == PagedKvStatus::Ok);
        std::vector<int32_t> toks(16, 10 + i);
        append_tokens(kv, i, toks, KvTier::Host);
        auto hs = kv.seq_block_handles(i);
        CHECK(kv.write_block_k_from_host(hs[0], 0, make_pattern(kv.k_row_bytes() * 16u, static_cast<uint8_t>(20 + i))));
        CHECK(kv.write_block_v_from_host(hs[0], 0, make_pattern(kv.v_row_bytes() * 16u, static_cast<uint8_t>(40 + i))));
    }
    CHECK(kv.seal_seq_prefix(5, 16, &err) == PagedKvStatus::Ok);
    const auto h4 = kv.seq_block_handles(4)[0];
    const auto h5 = kv.seq_block_handles(5)[0];
    for (int i = 0; i < 4; ++i) {
        CHECK(kv.destroy_seq(i, &err) == PagedKvStatus::Ok);
    }
    const auto st_before = kv.stats();
    CHECK(st_before.host_blocks_used == 2u);
    CHECK(st_before.span_slots == 6u * 16u);
    CHECK(st_before.live_slots == 2u * 16u);
    CHECK(st_before.span_waste_ratio > 0.60);

    // Pin tail block h5 -> only h4 compacts.
    CHECK(kv.pin_block(h5, &err) == PagedKvStatus::Ok);
    uint32_t moved = 0;
    CHECK(kv.compact_tier(KvTier::Host, 100u, &moved, &err) == PagedKvStatus::Ok);
    CHECK(moved == 1u);
    CHECK(kv.unpin_block(h5, &err) == PagedKvStatus::Ok);

    // Now compact h5 too -> span shrinks tightly to 2 * 16 = 32 slots, zero waste!
    CHECK(kv.compact_tier(KvTier::Host, 100u, &moved, &err) == PagedKvStatus::Ok);
    CHECK(moved == 1u);
    const auto st_after = kv.stats();
    CHECK(st_after.span_slots == 2u * 16u);
    CHECK(st_after.live_slots == 2u * 16u);
    CHECK(st_after.span_waste_ratio == 0.0);
    CHECK(st_after.compacted_blocks == 2u);
    CHECK(st_after.compacted_bytes > 0u);

    // Verify BlockHandles, data bytes, checksums, and prefix cache hit remain intact!
    std::vector<uint8_t> out;
    CHECK(kv.copy_block_k_to_host(h4, 0, out) && out == make_pattern(kv.k_row_bytes() * 16u, 24u));
    CHECK(kv.copy_block_k_to_host(h5, 0, out) && out == make_pattern(kv.k_row_bytes() * 16u, 25u));
    CHECK(kv.verify_block_integrity(h4, &err) == PagedKvStatus::Ok);
    CHECK(kv.verify_block_integrity(h5, &err) == PagedKvStatus::Ok);
    int32_t s6 = -1, reused = 0;
    CHECK(kv.create_seq(-1, s6, &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s6, "dom", &err) == PagedKvStatus::Ok);
    CHECK(kv.attach_cached_prefix(s6, std::vector<int32_t>(16, 15), reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 16);
    CHECK(kv.check_invariants(&err));
}

void test_nested_private_fork_rejects_compat_digest_mismatch() {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    PagedKvConfig c{};
    c.n_layers = 2; c.n_head_kv = 2; c.head_dim_k = 64; c.head_dim_v = 64;
    c.n_ctx = 64; c.n_seq_max = 4; c.block_size = 16; c.host_blocks = 8;
    c.type_k = GGML_TYPE_F16; c.type_v = GGML_TYPE_F16;
    c.kv_offload = false; c.enable_kv_rotation = false; c.enable_checksums = false;
    c.compat_digest = 0x123456789ABCDEF0ULL;
    c.model_sha256 = "nested-priv-compat-test";
    std::string err;
    CHECK(kv.allocate(pool, nullptr, nullptr, nullptr, c, &err) == PagedKvStatus::Ok);

    // Private seq 0 (empty isolation_domain) -> fork to private seq 1 (seals with __private_seq_0_g1).
    append_tokens(kv, 0, std::vector<int32_t>(16, 42), KvTier::Host);
    int32_t s1 = -1, s2 = -1, s3 = -1, reused = 0;
    CHECK(kv.create_seq(-1, s1, &err) == PagedKvStatus::Ok);
    CHECK(kv.fork_seq_prefix(0, s1, 16, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 16);

    // Matching compat_digest allows nested private fork (s1 -> s2) preserving original private seal.
    CHECK(kv.create_seq(-1, s2, &err) == PagedKvStatus::Ok);
    CHECK(kv.fork_seq_prefix(s1, s2, 16, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 16);

    // Differing compat_digest MUST fail closed even on nested private forks.
    CHECK(kv.create_seq(-1, s3, &err) == PagedKvStatus::Ok);
    PagedKvFaultConfig fc{};
    fc.force_compat_digest_mismatch = true;
    kv.set_fault_config(fc);
    reused = -1;
    CHECK(kv.fork_seq_prefix(s1, s3, 16, reused, &err) == PagedKvStatus::InvalidArgument);
    CHECK(reused == 0);
    fc.force_compat_digest_mismatch = false;
    kv.set_fault_config(fc);
    CHECK(kv.check_invariants(&err));
}

#include "test_zwaan_z72_paged_kv_b1.inl"
#include "test_zwaan_z72_paged_kv_b2.inl"

} // namespace

int main() {
    if (const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN"); ggml_dir && ggml_dir[0]) {
        ggml_backend_load_all_from_path(ggml_dir);
    }
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu_be = nullptr;
    ggml_backend_t cpu_be = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto dt = ggml_backend_dev_type(d);
        if (!gpu_dev && (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            gpu_dev = d;
            gpu_be = ggml_backend_dev_init(d, nullptr);
        } else if (!cpu_be && dt == GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu_be = ggml_backend_dev_init(d, nullptr);
        }
    }

    test_admission_issue_205();
    test_sha256_and_equal_size_ggufs();
    test_capability_matrix();
    test_per_layer_mixed_dtype(gpu_dev, gpu_be, cpu_be);
    if (cpu_be) {
        test_swa_reclaim_and_parity(cpu_be);
    } else {
        std::fprintf(stderr, "[WARN] CPU backend unavailable; skipping SWA FA parity\n");
    }
    test_fragmentation_and_compaction();
    test_nested_private_fork_rejects_compat_digest_mismatch();
    test_b1_pressure_hysteresis_and_checked_math();
    test_b2_chained_prefix_attach_and_aba();

    if (gpu_be) { ggml_backend_free(gpu_be); }
    if (cpu_be) { ggml_backend_free(cpu_be); }

    std::printf("test_zwaan_z72_paged_kv: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
