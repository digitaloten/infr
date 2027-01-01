//! When a Q4_K `Linear` takes the 8x8x32 int8 cooperative-matrix prefill GEMM.

use infr_core::DType;

/// Whether a prefill `Linear` takes `Recorder::matmul_i8cm_q4k_cm8` (`gemm_i8cm_kq.cm8`, Intel
/// DG2/Alchemist XMX): a Q4_K weight in the tile's shape on a backend whose layout probe armed the
/// kernel (`ready`, `VulkanBackend::i8cm_kq_cm8_ready`). `coopmat_route` is false where
/// `gemm_route_caps` took cooperative matrices away from this Linear (`gemm.quant_coopmat` off).
/// With two-code activations (`gemm.mmq_lo@q4_k`) it takes the kernel's two-code twin. A grid of
/// fewer than `gemm_i8cm_kq.cm8_min_grid` 64x64 tiles keeps the dp4a tile, which is faster there,
/// and a weight past the u32 addressing cap the route it has with the parameter off.
///
/// The kernel reads the weight by address, so a streamed one takes it too. Shared by `quant_linear`,
/// its scratch plan and the activation-layout prediction, which have to agree.
pub(in crate::adapter) fn i8cm_q4k_cm8_ok(
    ready: bool,
    vk: &infr_core::config::VulkanCfg,
    tuning: &crate::tuning::Tuning,
    coopmat_route: bool,
    dt: DType,
    (m, in_f, out_f, w_off): (usize, usize, usize, usize),
) -> bool {
    ready
        && dt == DType::Q4K
        && m > 1
        && coopmat_route
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && out_f.is_multiple_of(64)
        && m.div_ceil(64) * (out_f / 64) >= tuning.i8cm_kq_cm8_min_grid
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk)
}
