//! Extended CPU ISA capability detection with strict OSXSAVE + XCR0 gating.
//!
//! Note: True SIGILL/SEH execution-verified instruction probes live in the native
//! C++ runtime (`engine/src/zwaan_cpu_isa.cpp`) before `CPU_REPACK` is enabled,
//! avoiding `siglongjmp` UB across Rust stack frames. This module preserves
//! backwards compatibility with [`super::CpuIsaCapabilities`] while exposing
//! AVX-512BW/VL/VBMI and AVX-VNNI flags needed for `GGML_CPU_ALL_VARIANTS` selection.

use serde::{Deserialize, Serialize};

use super::CpuIsaCapabilities;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CpuIsaDetailed {
    pub base: CpuIsaCapabilities,
    pub fma: bool,
    pub f16c: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512vbmi: bool,
    pub avx_vnni: bool,
    /// True only when fault-guarded instruction execution verified the advertised bits.
    pub exec_verified: bool,
}

impl CpuIsaDetailed {
    /// Best `GGML_CPU_ALL_VARIANTS` x86_64 backend variant tag matching this host.
    pub fn recommended_ggml_cpu_variant(&self) -> &'static str {
        if self.base.avx512f
            && self.avx512bw
            && self.avx512vl
            && self.base.avx512vnni
            && self.avx512vbmi
        {
            "icelake"
        } else if self.base.avx512f && self.base.avx512vnni {
            "cascadelake"
        } else if self.base.avx512f && self.avx512vbmi {
            "cannonlake"
        } else if self.base.avx512f {
            "skylakex"
        } else if self.avx_vnni && self.base.avx2 {
            "alderlake"
        } else if self.base.avx2 && self.fma && self.f16c {
            "haswell"
        } else {
            "x64"
        }
    }
}

/// Intel SDM Vol. 1 §13.3: SSE(1)|AVX(2) = 0x06.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(crate) fn xcr0_supports_avx_state(xcr0: u64) -> bool {
    (xcr0 & 0x06) == 0x06
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(crate) struct X86CpuidSnapshot {
    pub max_leaf: u32,
    pub leaf1_ecx: u32,
    pub xcr0: u64,
    pub leaf7_0_eax: u32,
    pub leaf7_0_ebx: u32,
    pub leaf7_0_ecx: u32,
    pub leaf7_1_eax: u32,
}

/// Pure decoder for CPUID leaves (unit-testable on any architecture).
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
pub(crate) fn decode_x86_extended_isa(
    cpuid: &X86CpuidSnapshot,
    base: CpuIsaCapabilities,
) -> CpuIsaDetailed {
    let osxsave = cpuid.max_leaf >= 1 && (cpuid.leaf1_ecx & (1 << 27)) != 0;
    let os_avx = osxsave && xcr0_supports_avx_state(cpuid.xcr0);
    let os_avx512 = osxsave && super::xcr0_supports_avx512_state(cpuid.xcr0);

    let fma = os_avx && (cpuid.leaf1_ecx & (1 << 12)) != 0;
    let f16c = os_avx && (cpuid.leaf1_ecx & (1 << 29)) != 0;
    let has_7_0 = cpuid.max_leaf >= 7;
    let avx512bw = os_avx512 && has_7_0 && base.avx512f && (cpuid.leaf7_0_ebx & (1 << 30)) != 0;
    let avx512vl = os_avx512 && has_7_0 && base.avx512f && (cpuid.leaf7_0_ebx & (1 << 31)) != 0;
    let avx512vbmi = avx512bw && (cpuid.leaf7_0_ecx & (1 << 1)) != 0;
    let avx_vnni = os_avx
        && has_7_0
        && cpuid.leaf7_0_eax >= 1
        && base.avx2
        && (cpuid.leaf7_1_eax & (1 << 4)) != 0;

    CpuIsaDetailed {
        base,
        fma,
        f16c,
        avx512bw,
        avx512vl,
        avx512vbmi,
        avx_vnni,
        exec_verified: false,
    }
}

pub fn detect_cpu_isa_detailed() -> CpuIsaDetailed {
    let base = super::detect_cpu_isa();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::{__cpuid_count, _xgetbv};
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{__cpuid_count, _xgetbv};

        // SAFETY: CPUID leaf (0, 0) is universally supported on x86/x86_64.
        #[allow(unused_unsafe)]
        let max_leaf = unsafe { __cpuid_count(0, 0) }.eax;
        #[allow(unused_unsafe)]
        let leaf1_ecx = if max_leaf >= 1 {
            // SAFETY: Guarded by `max_leaf >= 1`.
            unsafe { __cpuid_count(1, 0) }.ecx
        } else {
            0
        };
        let osxsave = max_leaf >= 1 && (leaf1_ecx & (1 << 27)) != 0;
        let xcr0 = if osxsave {
            // SAFETY: `_xgetbv(0)` is only called when CPUID leaf 1 ECX.OSXSAVE is set.
            unsafe { _xgetbv(0) }
        } else {
            0
        };
        let (l7_0_eax, l7_0_ebx, l7_0_ecx) = if max_leaf >= 7 {
            // SAFETY: Guarded by `max_leaf >= 7`.
            #[allow(unused_unsafe)]
            let r = unsafe { __cpuid_count(7, 0) };
            (r.eax, r.ebx, r.ecx)
        } else {
            (0, 0, 0)
        };
        let l7_1_eax = if max_leaf >= 7 && l7_0_eax >= 1 {
            // SAFETY: Guarded by `max_leaf >= 7 && l7_0_eax >= 1`.
            #[allow(unused_unsafe)]
            unsafe { __cpuid_count(7, 1) }.eax
        } else {
            0
        };
        let snap = X86CpuidSnapshot {
            max_leaf,
            leaf1_ecx,
            xcr0,
            leaf7_0_eax: l7_0_eax,
            leaf7_0_ebx: l7_0_ebx,
            leaf7_0_ecx: l7_0_ecx,
            leaf7_1_eax: l7_1_eax,
        };
        decode_x86_extended_isa(&snap, base)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        CpuIsaDetailed {
            base,
            ..CpuIsaDetailed::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_icelake_and_rejects_missing_xcr0() {
        let base = CpuIsaCapabilities {
            avx2: true,
            avx512f: true,
            avx512vnni: true,
            ..CpuIsaCapabilities::default()
        };
        let snap = X86CpuidSnapshot {
            max_leaf: 7,
            leaf1_ecx: (1 << 27) | (1 << 12) | (1 << 29),
            xcr0: 0xE6,
            leaf7_0_eax: 1,
            leaf7_0_ebx: (1 << 30) | (1 << 31),
            leaf7_0_ecx: 1 << 1,
            leaf7_1_eax: 1 << 4,
        };
        let d = decode_x86_extended_isa(&snap, base);
        assert!(d.fma && d.f16c && d.avx512bw && d.avx512vl && d.avx512vbmi && d.avx_vnni);
        assert!(!d.exec_verified);
        assert_eq!(d.recommended_ggml_cpu_variant(), "icelake");

        // Missing ZMM bits in XCR0 must mask out all AVX-512 extended flags.
        let masked_snap = X86CpuidSnapshot { xcr0: 0x06, ..snap };
        let masked = decode_x86_extended_isa(
            &masked_snap,
            CpuIsaCapabilities {
                avx2: true,
                ..CpuIsaCapabilities::default()
            },
        );
        assert!(!masked.avx512bw && !masked.avx512vl && !masked.avx512vbmi);
        assert!(masked.avx_vnni && masked.fma && masked.f16c);
        assert_eq!(masked.recommended_ggml_cpu_variant(), "alderlake");
    }
}
