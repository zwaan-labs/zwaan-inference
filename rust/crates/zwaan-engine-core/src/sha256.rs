//! Pure-Rust FIPS 180-4 SHA-256 shared across `zwaan-engine-core` and C++ callers
//! inside `libzwaan_native_core`. Zero external dependencies.

use std::ffi::{c_char, c_void};
use std::ptr;
use std::slice;

use crate::ffi_guard;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    total_bytes: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            total_bytes: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn transform(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let b = i * 4;
            *slot = u32::from_be_bytes([block[b], block[b + 1], block[b + 2], block[b + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub fn update(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        let mut off = 0usize;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            off += take;
            if self.buf_len == 64 {
                let blk = self.buf;
                self.transform(&blk);
                self.buf_len = 0;
            }
        }
        while off + 64 <= data.len() {
            let blk: [u8; 64] = data[off..off + 64].try_into().unwrap();
            self.transform(&blk);
            off += 64;
        }
        if off < data.len() {
            let rem = data.len() - off;
            self.buf[..rem].copy_from_slice(&data[off..]);
            self.buf_len = rem;
        }
    }

    pub fn update_le32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    pub fn update_le64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    pub fn update_str_lp(&mut self, s: &[u8]) {
        self.update_le64(s.len() as u64);
        if !s.is_empty() {
            self.update(s);
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        let zeros = [0u8; 64];
        if self.buf_len > 56 {
            self.update(&zeros[..64 - self.buf_len]);
        }
        if self.buf_len < 56 {
            self.update(&zeros[..56 - self.buf_len]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, &word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> [u8; 64] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let d = self.finalize();
        let mut out = [0u8; 64];
        for i in 0..32 {
            out[i * 2] = HEX[(d[i] >> 4) as usize];
            out[i * 2 + 1] = HEX[(d[i] & 0x0f) as usize];
        }
        out
    }
}

#[no_mangle]
pub extern "C" fn zwaan_ec_sha256_new() -> *mut Sha256 {
    ffi_guard(ptr::null_mut(), || Box::into_raw(Box::new(Sha256::new())))
}

/// # Safety
/// `ctx` must be null or a live pointer returned by `zwaan_ec_sha256_new`.
/// If `len > 0`, `data` must be readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_sha256_update(ctx: *mut Sha256, data: *const c_void, len: usize) {
    ffi_guard((), || {
        if ctx.is_null() || data.is_null() || len == 0 {
            return;
        }
        let s = slice::from_raw_parts(data.cast::<u8>(), len);
        (*ctx).update(s);
    });
}

/// Writes 32 raw digest bytes into `out_digest` (if non-null) without consuming `ctx`.
///
/// # Safety
/// `ctx` must be null or valid; `out_digest` must be writable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_sha256_finalize_bytes(ctx: *const Sha256, out_digest: *mut u8) {
    ffi_guard((), || {
        if ctx.is_null() || out_digest.is_null() {
            return;
        }
        let d = (*ctx).clone().finalize();
        ptr::copy_nonoverlapping(d.as_ptr(), out_digest, 32);
    });
}

/// Writes 64 lowercase hex chars + NUL terminator into `out_hex` (capacity >= 65).
///
/// # Safety
/// `ctx` must be null or valid; `out_hex` must be writable for at least `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_sha256_finalize_hex(
    ctx: *const Sha256,
    out_hex: *mut c_char,
    cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        if ctx.is_null() || out_hex.is_null() || cap < 65 {
            return -1;
        }
        let hex = (*ctx).clone().finalize_hex();
        ptr::copy_nonoverlapping(hex.as_ptr(), out_hex.cast::<u8>(), 64);
        *out_hex.add(64) = 0;
        0
    })
}

/// # Safety
/// `ctx` must be null or a live pointer returned by `zwaan_ec_sha256_new`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_sha256_free(ctx: *mut Sha256) {
    ffi_guard((), || {
        if !ctx.is_null() {
            drop(Box::from_raw(ctx));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_str(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        String::from_utf8(h.finalize_hex().to_vec()).unwrap()
    }

    #[test]
    fn matches_fips_180_4_vectors() {
        assert_eq!(
            hex_str(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_str(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_str(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Exact 56-byte and 64-byte padding boundaries.
        assert_eq!(
            hex_str(&[b'a'; 56]),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        );
        assert_eq!(
            hex_str(&[b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
    }
}
