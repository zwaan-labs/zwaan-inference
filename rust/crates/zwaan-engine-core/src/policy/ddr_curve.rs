//! Process-wide canonical DDR read bandwidth curve cache (O3).
//!
//! Lets Rust hardware discovery (`zwaan-core::hw_discovery::probe_ddr_bandwidth`)
//! and native C++ (`Qwen2Runner::create`, `probe_adaptive_hardware`) share one
//! validated DRAM bandwidth curve without repeating the 64-256 MiB thread sweep.
//! All `extern "C"` entrypoints are strictly internal to `libzwaan_native_core`
//! (never exported from the frozen public C99 ABI).

use std::sync::{OnceLock, RwLock};

use crate::ffi_guard;

pub const ZWAAN_DDR_CURVE_ABI_VERSION: u32 = 1;
pub const ZWAAN_DDR_CURVE_MAX_POINTS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZwaanPolicyDdrPointC {
    pub threads: i32,
    pub bw_gbs: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZwaanPolicyDdrCurveC {
    pub struct_size: u32,
    pub abi_version: u32,
    pub phys_cores: i32,
    pub logical_cores: i32,
    pub l3_bytes: u64,
    pub working_set_bytes: u64,
    pub peak_bw_gbs: f64,
    pub optimal_threads: i32,
    pub n_points: u32,
    pub points: [ZwaanPolicyDdrPointC; ZWAAN_DDR_CURVE_MAX_POINTS],
}

const _: () = assert!(std::mem::size_of::<ZwaanPolicyDdrPointC>() == 16);
const _: () = assert!(std::mem::size_of::<ZwaanPolicyDdrCurveC>() == 560);

impl Default for ZwaanPolicyDdrCurveC {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            abi_version: ZWAAN_DDR_CURVE_ABI_VERSION,
            phys_cores: 0,
            logical_cores: 0,
            l3_bytes: 0,
            working_set_bytes: 0,
            peak_bw_gbs: 0.0,
            optimal_threads: 0,
            n_points: 0,
            points: [ZwaanPolicyDdrPointC::default(); ZWAAN_DDR_CURVE_MAX_POINTS],
        }
    }
}

fn cache() -> &'static RwLock<Option<ZwaanPolicyDdrCurveC>> {
    static CACHE: OnceLock<RwLock<Option<ZwaanPolicyDdrCurveC>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

fn validate_curve(curve: &ZwaanPolicyDdrCurveC) -> bool {
    let expected_size = std::mem::size_of::<ZwaanPolicyDdrCurveC>() as u32;
    if curve.struct_size != expected_size || curve.abi_version != ZWAAN_DDR_CURVE_ABI_VERSION {
        return false;
    }
    if curve.phys_cores <= 0 || curve.logical_cores < curve.phys_cores {
        return false;
    }
    let n = curve.n_points as usize;
    if n == 0 || n > ZWAAN_DDR_CURVE_MAX_POINTS {
        return false;
    }
    if !curve.peak_bw_gbs.is_finite() || curve.peak_bw_gbs <= 0.0 {
        return false;
    }
    for pt in &curve.points[..n] {
        if pt.threads <= 0 || !pt.bw_gbs.is_finite() || pt.bw_gbs <= 0.0 {
            return false;
        }
    }
    true
}

/// Validate and store the canonical process-wide DDR bandwidth curve.
pub fn store_ddr_curve(curve: ZwaanPolicyDdrCurveC) -> bool {
    if !validate_curve(&curve) {
        return false;
    }
    let mut guard = cache().write().unwrap_or_else(|e| e.into_inner());
    *guard = Some(curve);
    true
}

/// Load the cached canonical DDR bandwidth curve, if present.
pub fn load_ddr_curve() -> Option<ZwaanPolicyDdrCurveC> {
    let guard = cache().read().unwrap_or_else(|e| e.into_inner());
    *guard
}

/// Clear the cached canonical DDR bandwidth curve.
pub fn clear_ddr_curve() {
    let mut guard = cache().write().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

/// Validate and publish a DDR curve across the internal C ABI (`0` OK, `-1` invalid).
///
/// # Safety
///
/// If non-null, `curve` must point to a valid, properly aligned, readable
/// [`ZwaanPolicyDdrCurveC`] value for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_ddr_curve_store(curve: *const ZwaanPolicyDdrCurveC) -> i32 {
    ffi_guard(-1, || {
        if curve.is_null() {
            return -1;
        }
        let val = unsafe { *curve };
        if store_ddr_curve(val) {
            0
        } else {
            -1
        }
    })
}

/// Load the cached DDR curve (`1` hit, `0` miss, `-1` invalid arguments).
///
/// # Safety
///
/// If non-null, `out` must point to a valid, properly aligned, writable
/// [`ZwaanPolicyDdrCurveC`] value with initialized `struct_size` and
/// `abi_version` header fields for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_ddr_curve_load(out: *mut ZwaanPolicyDdrCurveC) -> i32 {
    ffi_guard(-1, || {
        if out.is_null() {
            return -1;
        }
        let expected_size = std::mem::size_of::<ZwaanPolicyDdrCurveC>() as u32;
        let hdr_size = unsafe { (*out).struct_size };
        let hdr_ver = unsafe { (*out).abi_version };
        if hdr_size != expected_size || hdr_ver != ZWAAN_DDR_CURVE_ABI_VERSION {
            return -1;
        }
        match load_ddr_curve() {
            Some(c) => {
                unsafe {
                    *out = c;
                }
                1
            }
            None => 0,
        }
    })
}

/// Clear the cached DDR curve across the internal C ABI.
#[no_mangle]
pub extern "C" fn zwaan_ec_ddr_curve_clear() {
    ffi_guard((), clear_ddr_curve);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::thread;

    // Serialize global cache mutations across unit tests in this crate.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn sample_curve() -> ZwaanPolicyDdrCurveC {
        let mut c = ZwaanPolicyDdrCurveC {
            phys_cores: 4,
            logical_cores: 8,
            l3_bytes: 8 * 1024 * 1024,
            working_set_bytes: 128 * 1024 * 1024,
            peak_bw_gbs: 38.5,
            optimal_threads: 4,
            n_points: 3,
            ..Default::default()
        };
        c.points[0] = ZwaanPolicyDdrPointC {
            threads: 1,
            bw_gbs: 19.5,
        };
        c.points[1] = ZwaanPolicyDdrPointC {
            threads: 4,
            bw_gbs: 37.8,
        };
        c.points[2] = ZwaanPolicyDdrPointC {
            threads: 8,
            bw_gbs: 38.5,
        };
        c
    }

    #[test]
    fn store_load_clear_roundtrip() {
        let _lk = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_ddr_curve();
        let mut out = ZwaanPolicyDdrCurveC::default();
        assert_eq!(unsafe { zwaan_ec_ddr_curve_load(&mut out) }, 0);

        let c = sample_curve();
        assert_eq!(unsafe { zwaan_ec_ddr_curve_store(&c) }, 0);
        assert_eq!(unsafe { zwaan_ec_ddr_curve_load(&mut out) }, 1);
        assert_eq!(out, c);

        zwaan_ec_ddr_curve_clear();
        assert_eq!(unsafe { zwaan_ec_ddr_curve_load(&mut out) }, 0);
    }

    #[test]
    fn validation_rejects_bad_headers_and_values() {
        let _lk = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_ddr_curve();
        assert_eq!(unsafe { zwaan_ec_ddr_curve_store(std::ptr::null()) }, -1);
        assert_eq!(unsafe { zwaan_ec_ddr_curve_load(std::ptr::null_mut()) }, -1);

        let mut bad_hdr = ZwaanPolicyDdrCurveC {
            struct_size: 4,
            ..Default::default()
        };
        assert_eq!(unsafe { zwaan_ec_ddr_curve_load(&mut bad_hdr) }, -1);

        let mut bad = sample_curve();
        bad.abi_version = 99;
        assert!(!store_ddr_curve(bad));

        bad = sample_curve();
        bad.n_points = 0;
        assert!(!store_ddr_curve(bad));

        bad = sample_curve();
        bad.n_points = (ZWAAN_DDR_CURVE_MAX_POINTS + 1) as u32;
        assert!(!store_ddr_curve(bad));

        bad = sample_curve();
        bad.logical_cores = 2;
        assert!(!store_ddr_curve(bad));

        bad = sample_curve();
        bad.peak_bw_gbs = f64::NAN;
        assert!(!store_ddr_curve(bad));

        bad = sample_curve();
        bad.points[1].bw_gbs = -1.0;
        assert!(!store_ddr_curve(bad));

        bad = sample_curve();
        bad.points[0].threads = 0;
        assert!(!store_ddr_curve(bad));
    }

    #[test]
    fn concurrent_store_and_load_is_safe() {
        let _lk = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_ddr_curve();
        let mut handles = Vec::new();
        for tid in 0..4 {
            handles.push(thread::spawn(move || {
                for i in 0..25 {
                    let mut c = sample_curve();
                    c.peak_bw_gbs = 20.0 + (tid * 10 + i) as f64;
                    assert!(store_ddr_curve(c));
                    let loaded = load_ddr_curve();
                    assert!(loaded.is_some());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        clear_ddr_curve();
    }
}
