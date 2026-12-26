//! The `attnvec_dyn_*` kernels, which only a replayed decode tape launches: recorded at one
//! position, replayed at another, against the CPU reference at the second.

use super::*;
use infr_core::budget::kv_fmt_bytes;

const HEADS: usize = 8;
const KV_HEADS: usize = 2;
const CACHE_ROWS: usize = 200;
/// The position the tape is recorded at, and the one it is replayed at.
const RECORDED: usize = 5;
const LIVE: usize = 150;

/// The cache bytes `values` (`[CACHE_ROWS, KV_HEADS, hd]`) become when the CPU reference writes
/// them.
fn written_cache(dtype: DType, values: &[f32], hd: usize) -> Vec<u8> {
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![CACHE_ROWS, KV_HEADS, hd], DType::F32));
    let cache = g.input(TensorDesc::new(vec![CACHE_ROWS, KV_HEADS, hd], dtype));
    g.push(Op::WriteKv {
        src,
        cache,
        rows: CACHE_ROWS as u32,
        row_stride: (KV_HEADS * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let bytes = kv_fmt_bytes(dtype, values.len());
    let bound = vec![(src, f32_bytes(values)), (cache, vec![0u8; bytes])];
    run_readback(&CpuBackend::new(), &g, &bound, cache, bytes)
}

/// The bound tensors of [`decode_graph`].
struct Decode {
    rope_x: TensorId,
    rope_weight: TensorId,
    positions: TensorId,
    q: TensorId,
    k_cache: TensorId,
    v_cache: TensorId,
    dst: TensorId,
}

/// One decode step at `pos`: attention over the first `pos + 1` cache rows, and the
/// `QkNormRope` a tape needs to find the positions buffer.
fn decode_graph(dtype: DType, hd: usize, pos: usize) -> (Graph, Decode) {
    let mut g = Graph::new();
    let rope_x = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
    let rope_weight = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let roped = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::QkNormRope {
        x: rope_x,
        weight: rope_weight,
        positions,
        dst: roped,
        rows: 1,
        n_head: 1,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let q = g.input(TensorDesc::new(vec![1, HEADS, hd], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![CACHE_ROWS, KV_HEADS, hd], dtype));
    let v_cache = g.input(TensorDesc::new(vec![CACHE_ROWS, KV_HEADS, hd], dtype));
    let dst = g.output(TensorDesc::new(vec![1, HEADS, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows: 1,
        kv_len: pos as u32 + 1,
        n_head: HEADS as u32,
        n_kv: KV_HEADS as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let ids = Decode {
        rope_x,
        rope_weight,
        positions,
        q,
        k_cache,
        v_cache,
        dst,
    };
    (g, ids)
}

/// Record a tape at [`RECORDED`], replay it at [`LIVE`] and compare both with the CPU.
///
/// The key at the live row is a multiple of the query, so it takes almost all of the softmax
/// weight, and the row after it holds the same key with the opposite value. A kernel that stops
/// one row early, reads one row too many or keeps the recorded position is then off by about the
/// value's size, where over random rows one key more or less stays inside the tolerance.
/// A key count one too long with the right position changes nothing: the kernels mask by position
/// and use the count only to keep their reads inside the cache.
fn a_replayed_step_matches_the_cpu(test: &str, kernel: &'static str, dtype: DType, hd: usize) {
    let be = MetalBackend::new().expect("metal backend");
    // 32 simdgroups of 32 threads: what the executor asks for at head widths 64 and 128.
    if let Err(why) = be.kernel_fits(kernel, 1024) {
        infr_testkit::not_exercised(test, &why);
        return;
    }

    let seed = 700 + hd as u64;
    let direction = rand_f32(hd, seed);
    let query: Vec<f32> = direction.iter().copied().cycle().take(HEADS * hd).collect();
    let mut k = rand_f32(CACHE_ROWS * KV_HEADS * hd, seed + 1);
    let mut v = rand_f32(CACHE_ROWS * KV_HEADS * hd, seed + 2);
    let signs = rand_f32(hd, seed + 3);
    for (row, size) in [(LIVE, 4.0f32), (LIVE + 1, -4.0)] {
        for i in 0..KV_HEADS * hd {
            k[row * KV_HEADS * hd + i] = 4.0 * direction[i % hd];
            v[row * KV_HEADS * hd + i] = size * signs[i % hd].signum();
        }
    }
    let inputs = [
        f32_bytes(&rand_f32(hd, seed + 4)),
        f32_bytes(&vec![1.0; hd]),
        f32_bytes(&query),
        written_cache(dtype, &k, hd),
        written_cache(dtype, &v, hd),
    ];
    let bound = |t: &Decode, pos: usize| {
        vec![
            (t.positions, i32_bytes(&[pos as i32])),
            (t.rope_x, inputs[0].clone()),
            (t.rope_weight, inputs[1].clone()),
            (t.q, inputs[2].clone()),
            (t.k_cache, inputs[3].clone()),
            (t.v_cache, inputs[4].clone()),
        ]
    };
    let on_the_cpu = |pos: usize| {
        let (g, t) = decode_graph(dtype, hd, pos);
        run(&CpuBackend::new(), &g, &bound(&t, pos), t.dst, HEADS * hd)
    };

    let (g, t) = decode_graph(dtype, hd, RECORDED);
    let mut buffers: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in bound(&t, RECORDED) {
        let buffer = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(buffer.as_ref(), &bytes).unwrap();
        buffers.push((id, buffer));
    }
    let out = be.alloc(HEADS * hd * 4, BufferUsage::Activations).unwrap();
    let mut binds = Bindings::new();
    for (id, buffer) in &buffers {
        binds.bind(*id, buffer.as_ref());
    }
    binds.bind(t.dst, out.as_ref());
    let plan = be.compile(&g).unwrap();
    let step = || {
        be.observe_dispatches(true);
        be.execute(plan.as_ref(), &binds).unwrap();
        be.sync().unwrap();
        let mut bytes = vec![0u8; HEADS * hd * 4];
        be.download(out.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    };

    let recorded = step();
    be.assert_kernel_dispatched(kernel);
    assert_close(&on_the_cpu(RECORDED), &recorded, 6e-3, "recorded step");

    be.upload(buffers[0].1.as_ref(), &i32_bytes(&[LIVE as i32]))
        .unwrap();
    let replayed = step();
    be.assert_kernel_replayed(kernel);
    be.observe_dispatches(false);
    assert_close(&on_the_cpu(LIVE), &replayed, 6e-3, "replayed step");
}

macro_rules! replayed_kernels {
    ($($test:ident: $kernel:literal, $dtype:expr, $hd:literal;)*) => {$(
        #[test]
        #[ignore = "requires a Metal GPU"]
        fn $test() {
            a_replayed_step_matches_the_cpu(stringify!($test), $kernel, $dtype, $hd);
        }
    )*};
}

replayed_kernels! {
    attnvec_dyn_f16kv_hd64_replays_at_the_live_position: "attnvec_dyn_f16kv_hd64", DType::F16, 64;
    attnvec_dyn_f16kv_hd128_replays_at_the_live_position: "attnvec_dyn_f16kv_hd128", DType::F16, 128;
    attnvec_dyn_q8kv_hd64_replays_at_the_live_position: "attnvec_dyn_q8kv_hd64", DType::Q8_0, 64;
    attnvec_dyn_q8kv_hd128_replays_at_the_live_position: "attnvec_dyn_q8kv_hd128", DType::Q8_0, 128;
    attnvec_dyn_q4_0kv_hd64_replays_at_the_live_position: "attnvec_dyn_q4_0kv_hd64", DType::Q4_0, 64;
    attnvec_dyn_q4_0kv_hd128_replays_at_the_live_position: "attnvec_dyn_q4_0kv_hd128", DType::Q4_0, 128;
    attnvec_dyn_iq4nlkv_hd64_replays_at_the_live_position: "attnvec_dyn_iq4nlkv_hd64", DType::Iq4Nl, 64;
    attnvec_dyn_iq4nlkv_hd128_replays_at_the_live_position: "attnvec_dyn_iq4nlkv_hd128", DType::Iq4Nl, 128;
}
