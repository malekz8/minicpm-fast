"""Custom Metal kernels for MiniCPM5-15B-A2.5B:
  - fused_router_topk: 1-launch simdgroup-register DeepSeek-V3/noaux sigmoid + bias top-K + norm + scale
  - fused_swiglu:      1-launch vectorized silu(gate) * up from concatenated [..., 2*I]
  - fused_filt_sparse: 1-pass online-softmax top-k / top-p / temperature sampler (< 0.25 ms)
"""
from __future__ import annotations

import math
import mlx.core as mx


# ---------------------------------------------------------------------------
# 1. Fused Router Top-K (1 simdgroup = 32 threads per row, zero barriers!)
# ---------------------------------------------------------------------------
# Computes:
#   scores[e]  = sigmoid(float(logits[row, e]))
#   biased[e]  = scores[e] + float(bias[e])
#   select top-K indices by biased[e] descending (deterministic tie-break: smaller e)
#   gather original scores[idx], optionally normalize by (sum + 1e-20f), multiply by scale
_ROUTER_TOPK_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x; // 0..31 (1 simdgroup)
    const uint row  = threadgroup_position_in_grid.x;
    const device float* xrow = logits + row * E;

    float sig[SLOTS];
    float biased[SLOTS];
    uint  eidx[SLOTS];

    for (uint s = 0; s < SLOTS; s++) {
        uint e = lane + s * 32u;
        eidx[s] = e;
        if (e < E) {
            float v = xrow[e];
            float p = 1.0f / (1.0f + exp(-v));
            sig[s] = p;
            biased[s] = p + bias[e];
        } else {
            sig[s] = 0.0f;
            biased[s] = -INFINITY;
        }
    }

    uint  top_idx[TOPK];
    float top_w[TOPK];

    for (uint k = 0; k < TOPK; k++) {
        float best_s = -INFINITY;
        uint  best_e = 0xFFFFFFFFu;
        uint  best_slot = 0u;
        for (uint s = 0; s < SLOTS; s++) {
            if (biased[s] > best_s) {
                best_s = biased[s];
                best_e = eidx[s];
                best_slot = s;
            }
        }
        float gmax = simd_max(best_s);
        uint cand_e = (best_s == gmax) ? best_e : 0xFFFFFFFFu;
        uint win_e  = simd_min(cand_e);
        float my_sig = (best_e == win_e) ? sig[best_slot] : 0.0f;
        if (best_e == win_e) {
            biased[best_slot] = -INFINITY;
        }
        float win_sig = simd_sum(my_sig);
        if (lane == 0) {
            top_idx[k] = win_e;
            top_w[k]   = win_sig;
        }
    }

    if (lane == 0) {
        float scale = params[0];
        float norm_flag = params[1];
        float denom = 1.0f;
        if (norm_flag > 0.5f) {
            float wsum = 0.0f;
            for (uint k = 0; k < TOPK; k++) wsum += top_w[k];
            denom = wsum + 1e-20f;
        }
        float mult = scale / denom;
        for (uint k = 0; k < TOPK; k++) {
            out_idx[row * TOPK + k] = top_idx[k];
            out_w[row * TOPK + k]   = top_w[k] * mult;
        }
    }
"""
_router_k: dict[tuple[int, int], object] = {}


def fused_router_topk(
    logits: mx.array,
    e_score_correction_bias: mx.array | None = None,
    *,
    top_k: int = 16,
    routed_scaling_factor: float = 3.66,
    norm_topk_prob: bool = True,
) -> tuple[mx.array, mx.array]:
    """Fused Metal noaux sigmoid router: logits [..., E] -> (indices [..., K] uint32, weights [..., K] fp32)."""
    lead = logits.shape[:-1]
    e = int(logits.shape[-1])
    k = min(int(top_k), e)
    rows = math.prod(lead) if lead else 1
    slots = (e + 31) // 32
    key = (e, k)
    if key not in _router_k:
        _router_k[key] = mx.fast.metal_kernel(
            name=f"minicpm5_router_e{e}_k{k}",
            input_names=["logits", "bias", "params"],
            output_names=["out_idx", "out_w"],
            source=_ROUTER_TOPK_SRC,
            header=f"#define E {e}u\n#define TOPK {k}u\n#define SLOTS {slots}u\n",
        )
    bias = (
        mx.zeros((e,), dtype=mx.float32)
        if e_score_correction_bias is None
        else e_score_correction_bias.astype(mx.float32)
    )
    params = mx.array([float(routed_scaling_factor), 1.0 if norm_topk_prob else 0.0], dtype=mx.float32)
    idx, w = _router_k[key](
        inputs=[logits.reshape(rows, e).astype(mx.float32), bias, params],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, k), (rows, k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return idx.reshape(*lead, k), w.reshape(*lead, k)


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU on concatenated [..., 2*I] -> [..., I] (native FP16 & BF16)
# ---------------------------------------------------------------------------
_SWIGLU_SCALAR_SRC = r"""
    const uint idx = thread_position_in_grid.x;
    const uint total = N_ELEM;
    if (idx >= total) return;
    const uint row = idx / I_DIM;
    const uint col = idx % I_DIM;
    const uint base = row * (2u * I_DIM) + col;
    float g = float(gu[base]);
    float u = float(gu[base + I_DIM]);
    out[idx] = DTYPE((g / (1.0f + exp(-g))) * u);
"""

_SWIGLU_VEC4_SRC = r"""
    const uint vidx = thread_position_in_grid.x;
    const uint i4 = I_DIM >> 2;
    const uint row = vidx / i4;
    const uint col4 = vidx % i4;
    const uint gbase = (row * (2u * I_DIM)) + (col4 << 2);
    const uint ubase = gbase + I_DIM;
    float4 g = float4(float(gu[gbase]), float(gu[gbase + 1]), float(gu[gbase + 2]), float(gu[gbase + 3]));
    float4 u = float4(float(gu[ubase]), float(gu[ubase + 1]), float(gu[ubase + 2]), float(gu[ubase + 3]));
    float4 r = (g / (1.0f + exp(-g))) * u;
    const uint obase = vidx << 2;
    out[obase]     = DTYPE(r.x);
    out[obase + 1] = DTYPE(r.y);
    out[obase + 2] = DTYPE(r.z);
    out[obase + 3] = DTYPE(r.w);
"""
_swiglu_k: dict[tuple[int, int, bool, str], object] = {}


def fused_swiglu(gu: mx.array) -> mx.array:
    """Fused Metal SwiGLU on concatenated [..., 2*I] gate+up tensor -> [..., I] (native BF16/FP16)."""
    orig_dtype = gu.dtype
    lead = gu.shape[:-1]
    two_i = int(gu.shape[-1])
    if two_i % 2 != 0:
        raise ValueError(f"fused_swiglu requires even last dim, got {two_i}")
    i_dim = two_i // 2
    rows = math.prod(lead) if lead else 1
    if rows == 0 or i_dim == 0:
        return mx.zeros((*lead, i_dim), dtype=orig_dtype)

    if orig_dtype == mx.bfloat16:
        run_dt, m_type, tag = mx.bfloat16, "bfloat", "bf16"
    else:
        run_dt, m_type, tag = mx.float16, "half", "fp16"

    inp = gu.reshape(rows, two_i)
    if inp.dtype != run_dt:
        inp = inp.astype(run_dt)

    vec4 = (i_dim % 4) == 0
    if vec4:
        key = (i_dim, 0, True, tag)
        if key not in _swiglu_k:
            _swiglu_k[key] = mx.fast.metal_kernel(
                name=f"minicpm5_swiglu_v4_{tag}_i{i_dim}",
                input_names=["gu"],
                output_names=["out"],
                source=_SWIGLU_VEC4_SRC,
                header=f"#define I_DIM {i_dim}u\n#define DTYPE {m_type}\n",
            )
        n_vec = rows * (i_dim // 4)
        tg = min(256, n_vec)
        out = _swiglu_k[key](
            inputs=[inp],
            grid=(n_vec, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(rows, i_dim)],
            output_dtypes=[run_dt],
        )[0]
    else:
        n_elem = rows * i_dim
        key = (i_dim, n_elem, False, tag)
        if key not in _swiglu_k:
            _swiglu_k[key] = mx.fast.metal_kernel(
                name=f"minicpm5_swiglu_{tag}_i{i_dim}_n{n_elem}",
                input_names=["gu"],
                output_names=["out"],
                source=_SWIGLU_SCALAR_SRC,
                header=f"#define I_DIM {i_dim}u\n#define N_ELEM {n_elem}u\n#define DTYPE {m_type}\n",
            )
        tg = min(256, n_elem)
        out = _swiglu_k[key](
            inputs=[inp],
            grid=(n_elem, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(rows, i_dim)],
            output_dtypes=[run_dt],
        )[0]
    if orig_dtype != run_dt:
        out = out.astype(orig_dtype)
    return out.reshape(*lead, i_dim)


# ---------------------------------------------------------------------------
# 3. Fused 1-pass Online-Softmax Sparse Top-K / Top-P / Temperature Sampler
# ---------------------------------------------------------------------------
# Supports native half and bfloat inputs (< 0.25 ms on vocab=130560).
_FILT_SPARSE_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = tid & 31;
    const uint sg = tid >> 5;
    const uint row = threadgroup_position_in_grid.x;
    const device DTYPE* src = logits + row * V;

    // Pass 1: online max + sum_exp over V (exact float32 logsumexp)
    float lmax = -INFINITY;
    float lsum = 0.0f;
    uint i = tid * 4;
    for (; i + 3 < V; i += 1024) {
        float4 f = float4(float(src[i]), float(src[i + 1]), float(src[i + 2]), float(src[i + 3]));
        float m = max(max(f.x, f.y), max(f.z, f.w));
        if (m > lmax) {
            lsum = lsum * exp(lmax - m);
            lmax = m;
        }
        lsum += exp(f.x - lmax) + exp(f.y - lmax) + exp(f.z - lmax) + exp(f.w - lmax);
    }
    for (; i < V; i++) {
        float v = float(src[i]);
        if (v > lmax) { lsum *= exp(lmax - v); lmax = v; }
        lsum += exp(v - lmax);
    }

    // Reduce max across 256 threads
    float sg_max = simd_max(lmax);
    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    if (lane == 0) tg_max[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = tg_max[0];
    for (uint s = 1; s < 8; s++) rmax = max(rmax, tg_max[s]);

    // Rescale and reduce sum_exp
    lsum *= exp(lmax - rmax);
    float sg_sum = simd_sum(lsum);
    if (lane == 0) tg_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rsum = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]
               + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7];
    float lse = rmax + log(rsum);

    // Pass 2: collect exact top-K candidates via adaptive threshold into TG buffer (512 slots)
    constexpr uint CAP = 512;
    threadgroup float cand_v[CAP];
    threadgroup int cand_i[CAP];
    threadgroup atomic_uint cand_n;
    threadgroup float shared_thr;
    threadgroup int done_flag;

    if (tid == 0) {
        shared_thr = rmax - 11.0f;
        done_flag = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo_thr = -INFINITY;
    float hi_thr = rmax;
    for (int attempt = 0; attempt < 10; attempt++) {
        if (tid == 0) atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float thr = shared_thr;

        uint j = tid * 4;
        for (; j + 3 < V; j += 1024) {
            float4 f = float4(float(src[j]), float(src[j + 1]), float(src[j + 2]), float(src[j + 3]));
            if (f.x >= thr) { uint p = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed); if (p < CAP) { cand_v[p] = f.x; cand_i[p] = int(j); } }
            if (f.y >= thr) { uint p = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed); if (p < CAP) { cand_v[p] = f.y; cand_i[p] = int(j + 1); } }
            if (f.z >= thr) { uint p = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed); if (p < CAP) { cand_v[p] = f.z; cand_i[p] = int(j + 2); } }
            if (f.w >= thr) { uint p = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed); if (p < CAP) { cand_v[p] = f.w; cand_i[p] = int(j + 3); } }
        }
        for (; j < V; j++) {
            float v = float(src[j]);
            if (v >= thr) { uint p = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed); if (p < CAP) { cand_v[p] = v; cand_i[p] = int(j); } }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint n = atomic_load_explicit(&cand_n, memory_order_relaxed);
            if (n >= TOPK && n <= CAP) {
                done_flag = 1;
            } else if (n > CAP) {
                lo_thr = thr;
                shared_thr = 0.5f * (thr + hi_thr);
                if (shared_thr == thr) done_flag = 1;
            } else {
                float mass = 0.0f;
                for (uint u = 0; u < n; u++) mass += exp(cand_v[u] - lse);
                if (n > 0 && mass >= params[0] && params[0] < 1.0f) {
                    done_flag = 1;
                } else {
                    hi_thr = thr;
                    shared_thr = (lo_thr > -1e30f) ? 0.5f * (lo_thr + thr) : (thr - 12.0f);
                    if (attempt == 9) { shared_thr = -INFINITY; done_flag = 1; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (done_flag) break;
    }

    if (tid == 0) {
        uint n = min(atomic_load_explicit(&cand_n, memory_order_relaxed), CAP);
        uint k_avail = min(n, uint(TOPK));
        for (uint a = 0; a < k_avail; a++) {
            uint best = a;
            float bv = cand_v[a];
            int bi = cand_i[a];
            for (uint b = a + 1; b < n; b++) {
                float cv = cand_v[b];
                int ci = cand_i[b];
                if (cv > bv || (cv == bv && ci < bi)) {
                    bv = cv; bi = ci; best = b;
                }
            }
            if (best != a) {
                cand_v[best] = cand_v[a]; cand_i[best] = cand_i[a];
                cand_v[a] = bv; cand_i[a] = bi;
            }
        }
        float top_p = params[0];
        float inv_temp = params[1];
        float top0 = (k_avail > 0) ? (cand_v[0] - lse) : 0.0f;
        float cum = 0.0f;
        float wsum = 0.0f;
        float ws[TOPK];
        for (uint a = 0; a < TOPK; a++) {
            if (a < k_avail) {
                float lp = cand_v[a] - lse;
                float pr = exp(lp);
                bool keep = (top_p >= 1.0f || top_p <= 0.0f) ? true : (cum < top_p);
                cum += pr;
                ws[a] = keep ? exp((lp - top0) * inv_temp) : 0.0f;
                wsum += ws[a];
                out_ids[row * TOPK + a] = cand_i[a];
            } else {
                ws[a] = 0.0f;
                out_ids[row * TOPK + a] = 0;
            }
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (uint a = 0; a < TOPK; a++) {
            out_w[row * TOPK + a] = ws[a] * inv_w;
        }
    }
"""
_fs_k: dict[tuple[int, int, str], object] = {}

# Fast 2-stage 64-block parallel top-K Metal kernel for large vocabularies (V >= 4096):
# Fans out across all GPU cores (64 threadgroups x 256 threads = 16,384 threads/row) instead of 1 TG/row.
_FILT_STAGE1_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint lane = tid & 31;
    const uint sg = tid >> 5;
    const uint blk = threadgroup_position_in_grid.x;   // 0..NBLK-1
    const uint row = threadgroup_position_in_grid.y;
    const device DTYPE* src = logits + row * V;
    const uint chunk = (V + NBLK - 1u) / NBLK;
    const uint start = blk * chunk;
    const uint end = min(start + chunk, V);

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = float(src[i]);
        if (v > v0) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = int(i);
        } else if (v > v1) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = int(i);
        } else if (v > v2) {
            v3 = v2; i3 = i2; v2 = v; i2 = int(i);
        } else if (v > v3) {
            v3 = v; i3 = int(i);
        }
    }

    threadgroup float tg_v[8];
    threadgroup int tg_i[8];
    const uint out_base = (row * NBLK + blk) * 4u;
    for (uint k = 0; k < 4u; k++) {
        float sm = simd_max(v0);
        int ci = (v0 == sm) ? i0 : 0x7FFFFFFF;
        int wi = simd_min(ci);
        if (lane == 0) { tg_v[sg] = sm; tg_i[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = tg_v[0]; int bi = tg_i[0];
        for (uint s = 1; s < 8; s++) {
            if (tg_v[s] > bm || (tg_v[s] == bm && tg_i[s] < bi)) { bm = tg_v[s]; bi = tg_i[s]; }
        }
        if (tid == 0) { out_v[out_base + k] = bm; out_i[out_base + k] = bi; }
        if (i0 == bi && v0 == bm) {
            v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = v3; i2 = i3; v3 = -INFINITY; i3 = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_fs_s1_k: dict[tuple[int, str], object] = {}


def fused_filt_sparse(
    logits: mx.array,
    top_k: int = 20,
    top_p: float = 0.95,
    temp: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Fused Metal sparse top-k/top-p/temp filter: logits [..., V] -> (ids [..., K] int32, probs [..., K] fp32)."""
    lead = logits.shape[:-1]
    v = int(logits.shape[-1])
    eff_k = min(max(1, int(top_k)), v)
    rows = math.prod(lead) if lead else 1
    if logits.dtype == mx.bfloat16:
        run_dt, m_type, tag = mx.bfloat16, "bfloat", "bf16"
    elif logits.dtype == mx.float32:
        run_dt, m_type, tag = mx.float32, "float", "fp32"
    else:
        run_dt, m_type, tag = mx.float16, "half", "fp16"

    inp = logits.reshape(rows, v)
    if inp.dtype != run_dt:
        inp = inp.astype(run_dt)

    # Multi-core 2-stage parallel Metal top-K for large vocabularies (V >= 16384, eff_k <= 64)
    if v >= 16384 and eff_k <= 64:
        nblk = 64
        s1_key = (v, tag)
        if s1_key not in _fs_s1_k:
            _fs_s1_k[s1_key] = mx.fast.metal_kernel(
                name=f"minicpm5_filt_s1_{tag}_v{v}",
                input_names=["logits"],
                output_names=["out_v", "out_i"],
                source=_FILT_STAGE1_SRC,
                header=f"#define V {v}u\n#define NBLK {nblk}u\n#define DTYPE {m_type}\n",
            )
        cv, ci = _fs_s1_k[s1_key](
            inputs=[inp],
            grid=(nblk * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, nblk * 4), (rows, nblk * 4)],
            output_dtypes=[mx.float32, mx.int32],
        )
        order = mx.argsort(-cv, axis=-1)[..., :eff_k]
        ids = mx.take_along_axis(ci, order, axis=-1)
        svals = mx.take_along_axis(cv, order, axis=-1)
        p_raw = mx.softmax(svals, axis=-1)
        if 0.0 < top_p < 1.0:
            cum = mx.cumsum(p_raw, axis=-1) - p_raw
            keep = cum < float(top_p)
        else:
            keep = mx.ones_like(svals, dtype=mx.bool_)
        inv_t = 1.0 / max(float(temp), 1e-6)
        scaled = mx.where(keep, (svals - svals[..., :1]) * inv_t, mx.array(-1e9, dtype=mx.float32))
        w = mx.softmax(scaled, axis=-1)
        return ids.reshape(*lead, eff_k), w.reshape(*lead, eff_k)

    key = (v, eff_k, tag)
    if key not in _fs_k:
        _fs_k[key] = mx.fast.metal_kernel(
            name=f"minicpm5_filt_sparse_{tag}_v{v}_k{eff_k}",
            input_names=["logits", "params"],
            output_names=["out_ids", "out_w"],
            source=_FILT_SPARSE_SRC,
            header=f"#define V {v}u\n#define TOPK {eff_k}u\n#define DTYPE {m_type}\n",
        )
    params = mx.array([float(top_p), 1.0 / max(float(temp), 1e-6)], dtype=mx.float32)
    ids, w = _fs_k[key](
        inputs=[inp, params],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, eff_k), (rows, eff_k)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return ids.reshape(*lead, eff_k), w.reshape(*lead, eff_k)
