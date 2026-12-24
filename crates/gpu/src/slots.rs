//! A streamed mixture's decode step, run by the GPU where the disk put it.
//!
//! [`crate::ffn::Hosted`] leaves the routed experts to the CPU, which reads
//! them through [`kvad::experts::Resident`]. Memory is one pool on Apple
//! silicon, so nothing says the CPU has to be the one that multiplies: here
//! the cache's slabs are Metal buffers ([`lender`]), the reads land in them,
//! and two kernels run a token's experts from there. No copy, and no format
//! of candle's: the kernels read the CPU engine's own arrays, a matrix's f32
//! scales and then its codes.
//!
//! One token only. Every expert of a layer is bound at once, so gate, up and
//! `silu(gate) · up` are one kernel for all of them, and down and the weighted
//! sum another.
//!
//! # When a slab may be refilled
//!
//! The kernels are only encoded here, and the cache may refill a slab as soon
//! as the next layer asks for experts. That is safe because a layer asks only
//! after reading its input back, which waits for everything the input was made
//! from, this layer's experts among them. Within a layer the cache must hold
//! all of the token's experts at once, which [`run`] checks.
//!
//! # Measured
//!
//! `examples/expert_slots`: Qwen3-30B-A3B's layers with random weights, four
//! of them, on an M5 Pro. Medians, µs a layer, two or three interleaved
//! rounds that agreed within 2%:
//!
//! ```text
//!                          CPU's experts   these   all on the device
//! q8, 99.5% hits                1170         824          848
//! q4, 99.5% hits                1072         690          698
//! q8, 91.2% hits                1645        1213
//! q8, 71.9% hits                2549        2030
//! ```
//!
//! So a hit costs what an expert held on the device does. What is left of a
//! layer is mostly not the experts, and a mixture held whole on the device
//! pays it too: every layer waits for the device to be told what to route.
//!
//! The real Qwen3-30B-A3B gains more, 35-39% at q8 and 54% at q4, at the same
//! peak footprint and predicting text as well: `examples/expert_slots_text`,
//! numbers in `docs/gpu.md`. Qwen3-Next and Qwen4 mixtures have not been timed.
//!
//! shortcut: a layer's missing experts are read before any of it runs; when
//! misses are what a token waits for, run the hits while they are read.

use candle_core::{Device, Tensor};
use kvad::model::ffn::Moe;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// The experts one dispatch can bind.
pub(crate) const MOST: usize = 16;

/// On unless `KVAD_GPU_EXPERT_SLOTS=0`, which leaves the experts to the CPU.
pub(crate) fn wanted() -> bool {
    std::env::var("KVAD_GPU_EXPERT_SLOTS").as_deref() != Ok("0")
}

/// Metal buffers for the expert cache to read into. `None` off Metal.
pub(crate) fn lender(device: &Device) -> Option<kvad::qcache::Lender> {
    #[cfg(target_os = "macos")]
    return metal::lender(device);
    #[cfg(not(target_os = "macos"))]
    return { let _ = device; None };
}

/// The weighted sum of `picks`' experts for the one row of `h`, or `None`
/// when they are not all in slabs the GPU can read: the caller has the CPU.
pub(crate) fn run(moe: &Moe, picks: &[(usize, f32)], h: &Tensor) -> Res<Option<Tensor>> {
    let fits = !picks.is_empty()
        && picks.len() <= MOST
        && moe.resident.as_ref().is_some_and(|r| r.capacity() >= picks.len())
        && h.dim(0)? == 1
        && h.dtype() == candle_core::DType::F32
        && h.is_contiguous();
    if !fits {
        return Ok(None);
    }
    #[cfg(target_os = "macos")]
    return metal::run(moe, picks, h);
    #[cfg(not(target_os = "macos"))]
    return { let _ = moe; Ok(None) };
}

#[cfg(target_os = "macos")]
mod metal {
    use super::{Moe, Res, MOST};
    use crate::fused::metal::{build, output};
    use candle_core::backend::BackendStorage;
    use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, MetalStorage, Shape, Tensor};
    use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder};
    use kvad::model::ffn::Ffn;
    use kvad::qcache::{Backing, Lender};
    use kvad::quant::Parts;
    use objc2_metal::{MTLResourceOptions, MTLSize};

    const SOURCE: &str = r#"
    #include <metal_stdlib>
    using namespace metal;

    constant uint MOST = 16;

    struct Params {
        // Experts, a hidden row's width, and an expert's.
        uint n, e, width;
    };

    // Where each expert's matrices begin in its slab, in bytes.
    struct Expert {
        uint gate_scales, gate_qs, up_scales, up_qs, down_scales, down_qs;
        float weight;
    };

    // Eight weights of a row, from block `b`, the `i`th eight of its 32.
    struct q8 {
        static float dot8(device const uchar *qs, uint b, uint i, float4 x0, float4 x1) {
            device const packed_char4 *q = (device const packed_char4 *)(qs + b * 32 + i * 8);
            return dot(float4(char4(q[0])), x0) + dot(float4(char4(q[1])), x1);
        }
    };
    // Low nibbles are the block's first half, high ones its second, less 8.
    struct q4 {
        static float dot8(device const uchar *qs, uint b, uint i, float4 x0, float4 x1) {
            device const packed_uchar4 *q = (device const packed_uchar4 *)(qs + b * 16 + (i & 1) * 8);
            const uchar shift = i < 2 ? 0 : 4;
            const uchar4 a = (uchar4(q[0]) >> shift) & 15, c = (uchar4(q[1]) >> shift) & 15;
            return dot(float4(a) - 8.0f, x0) + dot(float4(c) - 8.0f, x1);
        }
    };

    #define SLABS \
        device const uchar *s0 [[buffer(0)]], device const uchar *s1 [[buffer(1)]], \
        device const uchar *s2 [[buffer(2)]], device const uchar *s3 [[buffer(3)]], \
        device const uchar *s4 [[buffer(4)]], device const uchar *s5 [[buffer(5)]], \
        device const uchar *s6 [[buffer(6)]], device const uchar *s7 [[buffer(7)]], \
        device const uchar *s8 [[buffer(8)]], device const uchar *s9 [[buffer(9)]], \
        device const uchar *s10 [[buffer(10)]], device const uchar *s11 [[buffer(11)]], \
        device const uchar *s12 [[buffer(12)]], device const uchar *s13 [[buffer(13)]], \
        device const uchar *s14 [[buffer(14)]], device const uchar *s15 [[buffer(15)]]
    #define SLAB_ARRAY device const uchar *slabs[MOST] = { s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 }

    // Four rows of one matrix times `x`, by one SIMD group.
    template<typename Q>
    inline float4 rows4(device const uchar *slab, uint scales, uint codes, uint bytes_a_block,
                        uint first, uint cols, device const float *x, uint lane) {
        const uint blocks = cols / 32;
        device const float *s = (device const float *)(slab + scales) + first * blocks;
        device const uchar *q = slab + codes + first * blocks * bytes_a_block;
        float4 sum = 0;
        for (uint c = lane; c < cols / 8; c += 32) {
            const uint b = c / 4, i = c % 4;
            device const packed_float4 *at = (device const packed_float4 *)(x + c * 8);
            const float4 x0 = at[0], x1 = at[1];
            for (uint r = 0; r < 4; r++) {
                sum[r] += s[r * blocks + b] * Q::dot8(q + r * blocks * bytes_a_block, b, i, x0, x1);
            }
        }
        return simd_sum(sum);
    }

    // `silu(gate · x) * (up · x)` for every expert, a row of `hidden` each.
    // A threadgroup is one SIMD group: four rows of one expert.
    template<typename Q, uint BYTES>
    kernel void gate_up(
        SLABS,
        device const float *x [[buffer(16)]],
        device float *hidden [[buffer(17)]],
        constant Expert *experts [[buffer(18)]],
        constant Params &p [[buffer(19)]],
        uint2 at [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]])
    {
        SLAB_ARRAY;
        constant Expert &ex = experts[at.y];
        const uint first = at.x * 4;
        const float4 g = rows4<Q>(slabs[at.y], ex.gate_scales, ex.gate_qs, BYTES, first, p.e, x, lane);
        const float4 u = rows4<Q>(slabs[at.y], ex.up_scales, ex.up_qs, BYTES, first, p.e, x, lane);
        if (lane < 4) hidden[at.y * p.width + first + lane] = g[lane] / (1.0f + exp(-g[lane])) * u[lane];
    }

    // `sum of weight * (down · hidden)` over the experts, four rows of it.
    template<typename Q, uint BYTES>
    kernel void down(
        SLABS,
        device const float *hidden [[buffer(16)]],
        device float *out [[buffer(17)]],
        constant Expert *experts [[buffer(18)]],
        constant Params &p [[buffer(19)]],
        uint at [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]])
    {
        SLAB_ARRAY;
        float4 sum = 0;
        for (uint n = 0; n < p.n; n++) {
            constant Expert &ex = experts[n];
            sum += ex.weight * rows4<Q>(slabs[n], ex.down_scales, ex.down_qs, BYTES, at * 4, p.width, hidden + n * p.width, lane);
        }
        if (lane < 4) out[at * 4 + lane] = sum[lane];
    }

    #define KERNELS(name, Q, BYTES) \
        template [[host_name("gate_up_" name)]] kernel void gate_up<Q, BYTES>( \
            SLABS, device const float *, device float *, constant Expert *, constant Params &, uint2, uint); \
        template [[host_name("down_" name)]] kernel void down<Q, BYTES>( \
            SLABS, device const float *, device float *, constant Expert *, constant Params &, uint, uint);
    KERNELS("q8", q8, 32)
    KERNELS("q4", q4, 16)
    "#;

    /// A cache slab's memory, which the GPU reads too.
    struct Shared(Buffer);

    // SAFETY: a shared buffer's contents stay where they are for its life,
    // page-aligned, its whole length readable and writable, and Metal hands
    // new ones out zeroed. The GPU only reads it, and only `run` gives it to
    // the GPU: the module docs say why the slab is not refilled meanwhile.
    unsafe impl Backing for Shared {
        fn span(&self) -> (*mut u8, usize) {
            (self.0.contents(), self.0.length())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    pub(super) fn lender(device: &Device) -> Option<Lender> {
        let Device::Metal(md) = device else { return None };
        build(device, "expert slots", SOURCE, None)?;
        let md = md.metal_device().clone();
        // Untracked, as candle's own are: nothing on the GPU writes these. Not
        // in candle's residency set, which would keep the whole cache wired;
        // putting them there was no faster.
        let options = MTLResourceOptions(MTLResourceOptions::StorageModeShared.0 | MTLResourceOptions::HazardTrackingModeUntracked.0);
        Some(std::sync::Arc::new(move |bytes| {
            let buffer = md.new_buffer(bytes, options).ok()?;
            Some(Box::new(Shared(buffer)) as Box<dyn Backing>)
        }))
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Expert {
        /// Gate's scales and codes, up's, down's.
        at: [u32; 6],
        weight: f32,
    }

    #[repr(C)]
    struct Params {
        n: u32,
        e: u32,
        width: u32,
    }

    struct Token {
        slabs: Vec<Buffer>,
        experts: [Expert; MOST],
        kind: &'static str,
        width: usize,
        e: usize,
    }

    /// An expert's buffer, its arrays' places in it, and its codes' kind;
    /// `None` when it is not in a slab of ours.
    fn place(ffn: &Ffn) -> Option<(Buffer, [u32; 6], &'static str)> {
        let kind = |w: &kvad::quant::Weight| match w.parts() {
            Parts::Q8 { .. } => Some("q8"),
            Parts::Q4 { .. } => Some("q4"),
            _ => None,
        };
        let weights = ffn.weights();
        let first = kind(weights[0])?;
        let (mut at, mut buffer) = ([0; 6], None);
        for (w, at) in weights.into_iter().zip(at.chunks_exact_mut(2)) {
            let (slab, scales, qs) = w.in_slab()?;
            if kind(w)? != first || w.rows() % 4 != 0 || scales % 4 != 0 {
                return None;
            }
            (at[0], at[1]) = (scales.try_into().ok()?, qs.try_into().ok()?);
            buffer = Some(slab.backing()?.as_any().downcast_ref::<Shared>()?.0.clone());
        }
        Some((buffer?, at, first))
    }

    pub(super) fn run(moe: &Moe, picks: &[(usize, f32)], h: &Tensor) -> Res<Option<Tensor>> {
        let (chosen, e): (Vec<usize>, usize) = (picks.iter().map(|p| p.0).collect(), h.dim(1)?);
        let mut token = Token { slabs: Vec::with_capacity(MOST), experts: Default::default(), kind: "", width: 0, e };
        let mut fits = true;
        moe.with_experts(&chosen, |_, ffn| {
            let [gate, _, down] = ffn.weights();
            let (n, shape) = (token.slabs.len(), (gate.rows(), gate.cols(), down.rows()));
            match place(ffn) {
                Some((buffer, at, kind)) if shape.1 == e && shape.2 == e && (n == 0 || (token.kind, token.width) == (kind, shape.0)) => {
                    (token.kind, token.width) = (kind, shape.0);
                    token.experts[n] = Expert { at, weight: picks[n].1 };
                    token.slabs.push(buffer);
                }
                _ => fits = false,
            }
        });
        if !fits || token.slabs.len() != picks.len() {
            return Ok(None);
        }
        Ok(Some(h.apply_op1_no_bwd(&token)?))
    }

    impl CustomOp1 for Token {
        fn name(&self) -> &'static str {
            "expert_slots"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
            candle_core::bail!("expert slots are for Metal")
        }

        fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> candle_core::Result<(MetalStorage, Shape)> {
            let (n, e, width, dev) = (self.slabs.len(), self.e, self.width, x.device());
            let kernels = build(&Device::Metal(dev.clone()), "expert slots", SOURCE, None)
                .ok_or_else(|| candle_core::Error::Msg("no expert slot kernels".into()))?;
            let (gate_up, down) = (kernels.pipe(&format!("gate_up_{}", self.kind))?, kernels.pipe(&format!("down_{}", self.kind))?);
            let (hidden, out) = (output(dev, n * width * 4)?, output(dev, e * 4)?);
            let params = Params { n: n as u32, e: e as u32, width: width as u32 };
            let one = MTLSize { width: 32, height: 1, depth: 1 };

            let guard = dev.command_encoder()?;
            let enc: &ComputeCommandEncoder = guard.as_ref();
            // Every slab index is bound, the unused ones to the first.
            for i in 0..MOST {
                enc.set_input_buffer(i, Some(self.slabs.get(i).unwrap_or(&self.slabs[0])), 0);
            }
            enc.set_bytes(18, &self.experts);
            enc.set_bytes(19, &params);
            enc.set_label("expert_slots_gate_up");
            enc.set_compute_pipeline_state(&gate_up);
            enc.set_input_buffer(16, Some(x.buffer()), l.start_offset() * 4);
            enc.set_output_buffer(17, Some(&hidden), 0);
            enc.dispatch_thread_groups(MTLSize { width: width / 4, height: n, depth: 1 }, one);
            enc.set_label("expert_slots_down");
            enc.set_compute_pipeline_state(&down);
            enc.set_input_buffer(16, Some(&hidden), 0);
            enc.set_output_buffer(17, Some(&out), 0);
            enc.dispatch_thread_groups(MTLSize { width: e / 4, height: 1, depth: 1 }, one);
            Ok((MetalStorage::new(out, dev.clone(), e, DType::F32), Shape::from((1, e))))
        }
    }
}
