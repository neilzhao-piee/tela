#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>

namespace h3::attn::spark {
namespace {

constexpr int warps = tile / 16, threads = warps * 32;
constexpr int out_tiles = head_dim / 8;
constexpr int pv_chunks = tile / 32;
constexpr int tile_bytes = tile * head_dim;
constexpr int fp8_flush_tiles = 4;

struct ExactParams {
  const std::int8_t* q;
  const float* q_scale;
  const std::int8_t* k;
  const float2* k_scale;
  const std::int8_t* v_t;
  const float* v_scale;
  const std::uint16_t* keys;
  const std::int32_t* key_count;
  const std::int8_t* summary_k;
  const float2* summary_scale;
  const std::int8_t* summary_v;
  const std::uint32_t* unrouted;
  const std::int32_t* query_permutation;
  const std::int32_t* order;
  __nv_bfloat16* out;
  int video_tokens, queries, rows, heads, tiles, padded, sink_first;
  float pv_tau;
};

namespace ptx = h3::attn::ptx;

__global__ void __launch_bounds__(256) convert_v_to_e4m3(std::int8_t* __restrict__ data, std::size_t n_uint4) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  uint4* ptr = reinterpret_cast<uint4*>(data);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_uint4; i += stride) {
    uint4 v = ptr[i];
    v.x = s8x4_to_e4m3x4(v.x);
    v.y = s8x4_to_e4m3x4(v.y);
    v.z = s8x4_to_e4m3x4(v.z);
    v.w = s8x4_to_e4m3x4(v.w);
    ptr[i] = v;
  }
}

__device__ __forceinline__ uint32_t k_ld_addr(uint32_t sk_base, int lane, int nt, int j) {
  return sk_base + ptx::swizzle_xor8(lane & 7, 4 * j + (lane >> 3), k_row) + uint32_t(nt * 8 * k_row);
}

__device__ __forceinline__ uint32_t v_ld_addr(uint32_t sv_base, int lane, int nt) {
  return sv_base + ptx::swizzle64(lane & 7, lane >> 3) + uint32_t(nt * 8 * tile);
}

__device__ __forceinline__ void tile_qk_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                               const float2* pairs, const float (&q_scale)[2], int lane,
                                               float (&p)[k_score_tiles][4], float (&bmax)[2]) {
  const int qd = lane & 3;
  const uint32_t k0 = sk_base + ptx::swizzle_xor8(lane & 7, lane >> 3, k_row);
  const uint32_t k1 = sk_base + ptx::swizzle_xor8(lane & 7, 4 + (lane >> 3), k_row);
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s_acc[4] = {0, 0, 0, 0};
    {
      uint32_t b[4];
      ptx::ldsm4(b, k0 + uint32_t(nt * 8 * k_row));
      ptx::mma_s8_sat(s_acc, qa[0], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[1], b[2], b[3]);
    }
    {
      uint32_t b[4];
      ptx::ldsm4(b, k1 + uint32_t(nt * 8 * k_row));
      ptx::mma_s8_sat(s_acc, qa[2], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[3], b[2], b[3]);
    }
    const float4 kb4 = *reinterpret_cast<const float4*>(pairs + nt * 8 + qd * 2);
    p[nt][0] = fmaf(__int2float_rn(s_acc[0]), q_scale[0] * kb4.x, kb4.y);
    p[nt][1] = fmaf(__int2float_rn(s_acc[1]), q_scale[0] * kb4.z, kb4.w);
    p[nt][2] = fmaf(__int2float_rn(s_acc[2]), q_scale[1] * kb4.x, kb4.y);
    p[nt][3] = fmaf(__int2float_rn(s_acc[3]), q_scale[1] * kb4.z, kb4.w);
  }
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    bmax[0] = fmaxf(bmax[0], p[nt][0]);
    bmax[0] = fmaxf(bmax[0], p[nt][1]);
    bmax[1] = fmaxf(bmax[1], p[nt][2]);
    bmax[1] = fmaxf(bmax[1], p[nt][3]);
  }
}

__device__ __forceinline__ void tile_qk_summary_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                                       const float2* pairs, const float (&q_scale)[2], int lane,
                                                       int base, int tiles, std::uint32_t bits0, std::uint32_t bits1,
                                                       float (&p)[k_score_tiles][4], float (&bmax)[2], bool (&has)[2]) {
  const int qd = lane & 3;
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s_acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t b[4];
      ptx::ldsm4(b, k_ld_addr(sk_base, lane, nt, j));
      ptx::mma_s8_sat(s_acc, qa[2 * j], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[2 * j + 1], b[2], b[3]);
    }
    const int c0 = nt * 8 + qd * 2;
    const float4 kb4 = *reinterpret_cast<const float4*>(pairs + c0);
    const int local0 = key_of(c0), local1 = key_of(c0 + 1);
    const bool is_live0 = (base + local0) < tiles && ((local0 < 32 ? bits0 : bits1) & (1u << (local0 & 31)));
    const bool is_live1 = (base + local1) < tiles && ((local1 < 32 ? bits0 : bits1) & (1u << (local1 & 31)));
    const float k0s = is_live0 ? kb4.x : 0.f, m0 = is_live0 ? kb4.y : k_neg;
    const float k1s = is_live1 ? kb4.z : 0.f, m1 = is_live1 ? kb4.w : k_neg;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = e >> 1;
      const float s = (e & 1) ? fmaf(__int2float_rn(s_acc[e]), q_scale[row] * k1s, m1)
                              : fmaf(__int2float_rn(s_acc[e]), q_scale[row] * k0s, m0);
      p[nt][e] = s;
      if (s > k_masked) {
        has[row] = true;
        bmax[row] = fmaxf(bmax[row], s);
      }
    }
  }
}

template <bool is_guarded, bool double_buf, bool use_fp8>
__device__ __forceinline__ void tile_softmax_pv(float (&p)[k_score_tiles][4], float (&bmax)[2], bool (&has)[2],
                                                uint32_t sv_base, int lane, float pv_tau, float (&m_r)[2],
                                                float (&l_r)[2], float (&c_r)[2], float (&o_acc)[out_tiles][4],
                                                uint32_t (&o16)[out_tiles][2], int& acc_n) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (is_guarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }

  const bool need0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  if constexpr (use_fp8) {
    const bool up0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0]);
    const bool up1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1]);
    if (__any_sync(0xffffffffu, up0 || up1)) {
      if (acc_n > 0) {
        ptx::flush_f16(o16, o_acc);
        acc_n = 0;
      }
      const float a0 = up0 ? exp2f(m_r[0] - bmax[0]) : 1.f;
      const float a1 = up1 ? exp2f(m_r[1] - bmax[1]) : 1.f;
      m_r[0] = up0 ? bmax[0] : m_r[0];
      m_r[1] = up1 ? bmax[1] : m_r[1];
      l_r[0] *= a0;
      l_r[1] *= a1;
#pragma unroll
      for (int nt = 0; nt < out_tiles; ++nt) {
        o_acc[nt][0] *= a0, o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1, o_acc[nt][3] *= a1;
      }
    }

    const float off0 = (is_guarded && !has[0]) ? 3.0e38f : m_r[0] - 8.0f;
    const float off1 = (is_guarded && !has[1]) ? 3.0e38f : m_r[1] - 8.0f;
    float sum0 = 0.f, sum1 = 0.f;
    uint32_t pa[pv_chunks][4];
#pragma unroll
    for (int kk = 0; kk < pv_chunks; ++kk) {
      const int b0 = 4 * kk, b1 = b0 + 1, b2 = b0 + 2, b3 = b0 + 3;
      const float e00 = exp2f(p[b0][0] - off0), e01 = exp2f(p[b0][1] - off0);
      const float e10 = exp2f(p[b1][0] - off0), e11 = exp2f(p[b1][1] - off0);
      const float e20 = exp2f(p[b2][0] - off0), e21 = exp2f(p[b2][1] - off0);
      const float e30 = exp2f(p[b3][0] - off0), e31 = exp2f(p[b3][1] - off0);
      sum0 += (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
      pa[kk][0] = ptx::pack_e4m3(e00, e01, e10, e11);
      pa[kk][2] = ptx::pack_e4m3(e20, e21, e30, e31);
      const float f02 = exp2f(p[b0][2] - off1), f03 = exp2f(p[b0][3] - off1);
      const float f12 = exp2f(p[b1][2] - off1), f13 = exp2f(p[b1][3] - off1);
      const float f22 = exp2f(p[b2][2] - off1), f23 = exp2f(p[b2][3] - off1);
      const float f32 = exp2f(p[b3][2] - off1), f33 = exp2f(p[b3][3] - off1);
      sum1 += (f02 + f03) + (f12 + f13) + (f22 + f23) + (f32 + f33);
      pa[kk][1] = ptx::pack_e4m3(f02, f03, f12, f13);
      pa[kk][3] = ptx::pack_e4m3(f22, f23, f32, f33);
    }
    l_r[0] += sum0;
    l_r[1] += sum1;

    const uint32_t v0 = sv_base + ptx::swizzle64(lane & 7, lane >> 3);
    uint32_t b[2][4];
    ptx::ldsm4(b[0], v0);
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      if (nt + 1 < out_tiles) ptx::ldsm4(b[(nt + 1) & 1], v0 + uint32_t((nt + 1) * 8 * tile));
      ptx::mma_e4m3_f16(o16[nt], pa[0], b[nt & 1][0], b[nt & 1][1]);
      ptx::mma_e4m3_f16(o16[nt], pa[1], b[nt & 1][2], b[nt & 1][3]);
    }
    if (++acc_n == fp8_flush_tiles) {
      ptx::flush_f16(o16, o_acc);
      acc_n = 0;
    }
    return;
  }

  if constexpr (is_guarded) {
    if (!has[0]) bmax[0] = c_r[0];
    if (!has[1]) bmax[1] = c_r[1];
  }
  const float alpha0 = exp2f(c_r[0] - bmax[0]);
  const float alpha1 = exp2f(c_r[1] - bmax[1]);
  c_r[0] = bmax[0], c_r[1] = bmax[1];
  m_r[0] = fmaxf(m_r[0], bmax[0]);
  m_r[1] = fmaxf(m_r[1], bmax[1]);
  const float off0 = is_guarded && !has[0] ? 3.0e38f : bmax[0] - 7.99435344f;
  const float off1 = is_guarded && !has[1] ? 3.0e38f : bmax[1] - 7.99435344f;
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    p[nt][0] = exp2f(p[nt][0] - off0);
    p[nt][1] = exp2f(p[nt][1] - off0);
    p[nt][2] = exp2f(p[nt][2] - off1);
    p[nt][3] = exp2f(p[nt][3] - off1);
  }
  uint32_t pa[pv_chunks][4];
  uint32_t li[2] = {0, 0};
#pragma unroll
  for (int kk = 0; kk < pv_chunks; ++kk) {
    const int b0 = 4 * kk, b1 = b0 + 1, b2 = b0 + 2, b3 = b0 + 3;
    pa[kk][0] = ptx::pack_u8(p[b0][0], p[b0][1], p[b1][0], p[b1][1]);
    pa[kk][1] = ptx::pack_u8(p[b0][2], p[b0][3], p[b1][2], p[b1][3]);
    pa[kk][2] = ptx::pack_u8(p[b2][0], p[b2][1], p[b3][0], p[b3][1]);
    pa[kk][3] = ptx::pack_u8(p[b2][2], p[b2][3], p[b3][2], p[b3][3]);
    li[0] = __dp4a(pa[kk][0], 0x01010101u, li[0]);
    li[0] = __dp4a(pa[kk][2], 0x01010101u, li[0]);
    li[1] = __dp4a(pa[kk][1], 0x01010101u, li[1]);
    li[1] = __dp4a(pa[kk][3], 0x01010101u, li[1]);
  }
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    li[0] += __shfl_xor_sync(0xffffffffu, li[0], off);
    li[1] += __shfl_xor_sync(0xffffffffu, li[1], off);
  }
  l_r[0] = l_r[0] * alpha0 + __int2float_rn(std::int32_t(li[0]));
  l_r[1] = l_r[1] * alpha1 + __int2float_rn(std::int32_t(li[1]));

  if constexpr (double_buf) {
    uint32_t b[2][4];
    ptx::ldsm4(b[0], v_ld_addr(sv_base, lane, 0));
    std::int32_t d[2][4];
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      if (nt + 1 < out_tiles) ptx::ldsm4(b[(nt + 1) & 1], v_ld_addr(sv_base, lane, nt + 1));
      std::int32_t (&cur)[4] = d[nt & 1];
      cur[0] = 0, cur[1] = 0, cur[2] = 0, cur[3] = 0;
      ptx::mma_u8s8_sat(cur, pa[0], b[nt & 1][0], b[nt & 1][1]);
      ptx::mma_u8s8_sat(cur, pa[1], b[nt & 1][2], b[nt & 1][3]);
      if (nt > 0) {
        const std::int32_t (&prev)[4] = d[(nt - 1) & 1];
        o_acc[nt - 1][0] = fmaf(o_acc[nt - 1][0], alpha0, __int2float_rn(prev[0]));
        o_acc[nt - 1][1] = fmaf(o_acc[nt - 1][1], alpha0, __int2float_rn(prev[1]));
        o_acc[nt - 1][2] = fmaf(o_acc[nt - 1][2], alpha1, __int2float_rn(prev[2]));
        o_acc[nt - 1][3] = fmaf(o_acc[nt - 1][3], alpha1, __int2float_rn(prev[3]));
      }
    }
    const std::int32_t (&last)[4] = d[(out_tiles - 1) & 1];
    o_acc[out_tiles - 1][0] = fmaf(o_acc[out_tiles - 1][0], alpha0, __int2float_rn(last[0]));
    o_acc[out_tiles - 1][1] = fmaf(o_acc[out_tiles - 1][1], alpha0, __int2float_rn(last[1]));
    o_acc[out_tiles - 1][2] = fmaf(o_acc[out_tiles - 1][2], alpha1, __int2float_rn(last[2]));
    o_acc[out_tiles - 1][3] = fmaf(o_acc[out_tiles - 1][3], alpha1, __int2float_rn(last[3]));
  } else {
    const uint32_t v0 = sv_base + ptx::swizzle64(lane & 7, lane >> 3);
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      uint32_t b[4];
      ptx::ldsm4(b, v0 + uint32_t(nt * 8 * tile));
      std::int32_t d[4] = {0, 0, 0, 0};
      ptx::mma_u8s8_sat(d, pa[0], b[0], b[1]);
      ptx::mma_u8s8_sat(d, pa[1], b[2], b[3]);
      o_acc[nt][0] = fmaf(o_acc[nt][0], alpha0, __int2float_rn(d[0]));
      o_acc[nt][1] = fmaf(o_acc[nt][1], alpha0, __int2float_rn(d[1]));
      o_acc[nt][2] = fmaf(o_acc[nt][2], alpha1, __int2float_rn(d[2]));
      o_acc[nt][3] = fmaf(o_acc[nt][3], alpha1, __int2float_rn(d[3]));
    }
  }
}

__device__ __forceinline__ void load_q_frags(const ExactParams& pm, int h, int q_row0, int lane,
                                             uint32_t (&qa)[k_chunks][4], float (&qsc)[2]) {
  const int qd = lane & 3;
  const int r0 = min(q_row0, pm.rows - 1), r1 = min(q_row0 + 8, pm.rows - 1);
  const std::int8_t* p0 = pm.q + (std::size_t(h) * pm.rows + r0) * head_dim + qd * 4;
  const std::int8_t* p1 = pm.q + (std::size_t(h) * pm.rows + r1) * head_dim + qd * 4;
#pragma unroll
  for (int kc = 0; kc < k_chunks; ++kc) {
    qa[kc][0] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32);
    qa[kc][2] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32 + 16);
    qa[kc][1] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32);
    qa[kc][3] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32 + 16);
  }
  qsc[0] = pm.q_scale[std::size_t(h) * pm.rows + r0] * k_scale_log2;
  qsc[1] = pm.q_scale[std::size_t(h) * pm.rows + r1] * k_scale_log2;
}

template <bool use_fp8>
__device__ __forceinline__ void store_epilogue(const ExactParams& pm, int h, int q_row0, int lane,
                                               float (&l_r)[2], const float (&o_acc)[out_tiles][4]) {
  if constexpr (use_fp8) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
      l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
    }
  }
  const int qd = lane & 3;
  constexpr float v_rescale = use_fp8 ? (127.0f / k_fp8_v_max) : 1.0f;
  const float inv0 = v_rescale / fmaxf(l_r[0], 1e-30f), inv1 = v_rescale / fmaxf(l_r[1], 1e-30f);
  const int r0_e = q_row0 < pm.rows ? map_row(q_row0, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  const int r1_e =
      q_row0 + 8 < pm.rows ? map_row(q_row0 + 8, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  __nv_bfloat16* orow0 = r0_e < pm.queries ? pm.out + (std::size_t(r0_e) * pm.heads + h) * head_dim : nullptr;
  __nv_bfloat16* orow1 = r1_e < pm.queries ? pm.out + (std::size_t(r1_e) * pm.heads + h) * head_dim : nullptr;
  const float* vs_h = pm.v_scale + h * head_dim;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    const float2 vs = *reinterpret_cast<const float2*>(vs_h + c);
    if (orow0)
      *reinterpret_cast<__nv_bfloat162*>(orow0 + c) =
          __floats2bfloat162_rn(o_acc[nt][0] * inv0 * vs.x, o_acc[nt][1] * inv0 * vs.y);
    if (orow1)
      *reinterpret_cast<__nv_bfloat162*>(orow1 + c) =
          __floats2bfloat162_rn(o_acc[nt][2] * inv1 * vs.x, o_acc[nt][3] * inv1 * vs.y);
  }
}

template <bool use_fp8>
__device__ __forceinline__ void zero_accum(float (&o_acc)[out_tiles][4], uint32_t (&o16)[out_tiles][2]) {
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    o_acc[nt][0] = 0.f, o_acc[nt][1] = 0.f, o_acc[nt][2] = 0.f, o_acc[nt][3] = 0.f;
    if constexpr (use_fp8) o16[nt][0] = 0u, o16[nt][1] = 0u;
  }
}

template <bool use_fp8, int d_warps>
__global__ void __launch_bounds__(d_warps * 32, 1) exact_dense_kernel(const ExactParams pm) {
  constexpr int d_threads = d_warps * 32;
  const int lane = int(threadIdx.x) & 31;
  if (pm.queries < pm.rows) {
    const int tid = int(threadIdx.x), h = int(blockIdx.y);
    const int block_row0 = pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16);
    bool any_active = false;
    for (int t = tid; t < d_warps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t base = ptx::to_smem(smem);
  constexpr int stage_kv = 2 * tile_bytes;
  constexpr int ss_off = 2 * stage_kv;

  if (int(threadIdx.x) < d_warps * 16) {
    const int r = min(pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16) + int(threadIdx.x), pm.rows - 1);
    reinterpret_cast<float*>(smem + ss_off + 1024)[int(threadIdx.x)] = pm.q_scale[std::size_t(blockIdx.y) * pm.rows + r] * k_scale_log2;
  }
  uint32_t qa[k_chunks][4];
  {
    float dummy_qsc[2];
    const int q_row0 = pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16) + (int(threadIdx.x) >> 5) * 16 + (lane >> 2);
    load_q_frags(pm, int(blockIdx.y), q_row0, lane, qa, dummy_qsc);
  }

  float o_acc[out_tiles][4];
  uint32_t o16[out_tiles][2];
  int acc_n = 0;
  zero_accum<use_fp8>(o_acc, o16);
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};

  auto stage_tile = [&](int kb, int buf) {
    const std::size_t b = std::size_t(blockIdx.y) * pm.tiles + kb;
    const uint32_t sbase = base + (buf << 14);
    const std::int8_t* k_src = pm.k + b * tile_bytes;
    const std::int8_t* v_src = pm.v_t + b * tile_bytes;
#pragma unroll 1
    for (int idx = int(threadIdx.x); idx < 512; idx += d_threads) {
      const int kr = idx >> 3, kc = idx & 7;
      ptx::cp_async16(sbase + ptx::swizzle_xor8(kr, kc, k_row), k_src + idx * 16);
      const int vr = idx >> 2, vc = idx & 3;
      ptx::cp_async16(sbase + tile_bytes + ptx::swizzle64(vr, vc), v_src + idx * 16);
    }
    if (int(threadIdx.x) < 32)
      ptx::cp_async16(base + ss_off + (buf << 9) + int(threadIdx.x) * 16, pm.k_scale + b * tile + int(threadIdx.x) * 2);
  };

  if (pm.tiles > 0) stage_tile(pm.tiles - 1, 0);
  commit_copies();
#pragma unroll 1
  for (int step = 0; step < pm.tiles; ++step) {
    const int cur = step & 1;
    wait_copies<0>();
    __syncthreads();
    const int next_kb = pm.tiles - 2 - step;
    if (next_kb >= 0) stage_tile(next_kb, cur ^ 1);
    commit_copies();

    const float2* ss = reinterpret_cast<const float2*>(smem + ss_off + (cur << 9));
    float p[k_score_tiles][4];
    float bmax[2] = {use_fp8 ? k_neg : (m_r[0] - 20.f), use_fp8 ? k_neg : (m_r[1] - 20.f)};
    bool has[2] = {true, true};
    const float* qsc_p = reinterpret_cast<const float*>(smem + ss_off + 1024) + (int(threadIdx.x) >> 5) * 16 + (lane >> 2);
    const float qsc_cur[2] = {qsc_p[0], qsc_p[8]};
    const uint32_t sbase = base + (cur << 14);
    tile_qk_scores(sbase, qa, ss, qsc_cur, lane, p, bmax);
    tile_softmax_pv<false, false, use_fp8>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc, o16, acc_n);
  }
  wait_copies<0>();

  const int q_row0 = pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16) + (int(threadIdx.x) >> 5) * 16 + (lane >> 2);
  if constexpr (use_fp8) { if (acc_n > 0) ptx::flush_f16(o16, o_acc); }
  store_epilogue<use_fp8>(pm, int(blockIdx.y), q_row0, lane, l_r, o_acc);
}

// 4-warp CTA x 2 CTAs/SM = 8 warps/SM (255 regs/thread, 0 spills on sm_86/sm_89) with 4-tile FP16->FP32 accum flush.
template <bool use_fp8, int min_blocks>
__global__ void __launch_bounds__(threads, min_blocks) exact_sparse_kernel(const ExactParams pm) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int q_block = int(blockIdx.x), h = blockIdx.y;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += threads) {
      const int r = q_block * tile + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  constexpr int stages = 2;
  __shared__ __align__(128) unsigned char smem[stages * (2 * tile_bytes + tile * 8)];
  const uint32_t base = ptx::to_smem(smem);
  constexpr int stage_bytes = 2 * tile_bytes + tile * 8;

  const int q_row0 = q_block * tile + (tid >> 5) * 16 + (lane >> 2);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, q_row0, lane, qa, qsc);

  float o_acc[out_tiles][4];
  uint32_t o16[out_tiles][2];
  int acc_n = 0;
  zero_accum<use_fp8>(o_acc, o16);
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};

  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
  auto copy_tile = [&](const std::int8_t* k_src, const std::int8_t* v_src, const float2* pair_src, int buf) {
    const uint32_t sbase = base + buf * stage_bytes;
    const std::int8_t* ks = k_src + tid * 16;
    const std::int8_t* vs = v_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ptx::cp_async16(sbase + k_off + i * 2048, ks + i * 2048);
      ptx::cp_async16(sbase + v_off + i * 2048, vs + i * 2048);
    }
    if (tid < 32) ptx::cp_async16(sbase + 2 * tile_bytes + tid * 16, pair_src + tid * 2);
  };

  const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
  const int n_blocks = pm.key_count[tile_of_head];
  const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;
  const std::size_t h_tiles = std::size_t(h) * pm.tiles;

  if (n_blocks > 0) {
    const std::size_t b0 = h_tiles + my_keys[0];
    copy_tile(pm.k + b0 * tile_bytes, pm.v_t + b0 * tile_bytes, pm.k_scale + b0 * tile, 0);
  }
  commit_copies();
#pragma unroll 1
  for (int kb = 0; kb < n_blocks; ++kb) {
    const int cur = kb & 1;
    wait_copies<0>();
    __syncthreads();
    if (kb + 1 < n_blocks) {
      const std::size_t b_next = h_tiles + my_keys[kb + 1];
      copy_tile(pm.k + b_next * tile_bytes, pm.v_t + b_next * tile_bytes, pm.k_scale + b_next * tile, cur ^ 1);
    }
    commit_copies();

    const uint32_t sbase = base + cur * stage_bytes;
    const float2* ss = reinterpret_cast<const float2*>(smem + cur * stage_bytes + 2 * tile_bytes);
    float p[k_score_tiles][4];
    float bmax[2] = {use_fp8 ? k_neg : (m_r[0] - 20.f), use_fp8 ? k_neg : (m_r[1] - 20.f)};
    bool has[2] = {true, true};
    tile_qk_scores(sbase, qa, ss, qsc, lane, p, bmax);
    tile_softmax_pv<false, true, use_fp8>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc, o16, acc_n);
  }

  wait_copies<0>();
  __syncthreads();
  const int words = (pm.tiles + 31) >> 5;
  const std::uint32_t* my_bits = pm.unrouted + tile_of_head * words;
  const int groups = (pm.tiles + tile - 1) / tile;
  const std::size_t h_groups = std::size_t(h) * (pm.padded / tile);
  int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
  if (group < groups) {
    const std::size_t g_off = std::size_t(h) * pm.padded + group * tile;
    copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + group) * tile_bytes,
              pm.summary_scale + g_off, 0);
  }
  commit_copies();
  int cur = 0;
#pragma unroll 1
  while (group < groups) {
    wait_copies<0>();
    __syncthreads();
    const int n_group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
    if (n_group < groups) {
      const std::size_t g_off = std::size_t(h) * pm.padded + n_group * tile;
      copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + n_group) * tile_bytes,
                pm.summary_scale + g_off, cur ^ 1);
    }
    commit_copies();

    const int sum_base = group * tile, word = group * 2;
    const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
    const std::uint32_t bits1 =
        __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);
    const uint32_t sbase = base + cur * stage_bytes;
    const float2* ss = reinterpret_cast<const float2*>(smem + cur * stage_bytes + 2 * tile_bytes);
    float p[k_score_tiles][4];
    float bmax[2] = {use_fp8 ? k_neg : (m_r[0] - 20.f), use_fp8 ? k_neg : (m_r[1] - 20.f)};
    bool has[2] = {false, false};
    tile_qk_summary_scores(sbase, qa, ss, qsc, lane, sum_base, pm.tiles, bits0, bits1, p, bmax, has);
    tile_softmax_pv<true, true, use_fp8>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc, o16,
                                         acc_n);
    group = n_group;
    cur ^= 1;
  }
  wait_copies<0>();

  if constexpr (use_fp8) { if (acc_n > 0) ptx::flush_f16(o16, o_acc); }
  store_epilogue<use_fp8>(pm, h, q_row0, lane, l_r, o_acc);
}

template <bool use_fp8>
void dispatch(const Dims& dims, const Buffers& b, const ExactParams& pm, bool v_already_fp8, cudaStream_t stream) {
  if constexpr (use_fp8) {
    if (!v_already_fp8) {
      const std::size_t v_u4 = std::size_t(dims.heads) * dims.tiles * tile_bytes / 16;
      const std::size_t sv_u4 = std::size_t(dims.heads) * (dims.padded / tile) * tile_bytes / 16;
      const int grid_v = int(std::min<std::size_t>((v_u4 + 255) / 256, 65535));
      const int grid_sv = int(std::min<std::size_t>((sv_u4 + 255) / 256, 65535));
      if (v_u4 > 0) {
        convert_v_to_e4m3<<<grid_v, 256, 0, stream>>>(b.v_t, v_u4);
        CUDA_CHECK(cudaGetLastError());
      }
      if (sv_u4 > 0) {
        convert_v_to_e4m3<<<grid_sv, 256, 0, stream>>>(b.summary_v, sv_u4);
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }
  const int dense_rows = dims.rows - dims.sink_first * tile;
  if (dense_rows > 0) {
    constexpr int d_warps = 8;
    constexpr int dense_smem = 2 * (2 * tile_bytes + tile * 8) + d_warps * 16 * int(sizeof(float));
    exact_dense_kernel<use_fp8, d_warps><<<dim3(div_up(dense_rows, d_warps * 16), dims.heads), d_warps * 32, dense_smem, stream>>>(pm);
    CUDA_CHECK(cudaGetLastError());
  }
  if (dims.sink_first > 0) {
    if (ptx::device_cc() >= 80)
      exact_sparse_kernel<use_fp8, 2><<<dim3(dims.sink_first, dims.heads), threads, 0, stream>>>(pm);
    else
      exact_sparse_kernel<use_fp8, 1><<<dim3(dims.sink_first, dims.heads), threads, 0, stream>>>(pm);
    CUDA_CHECK(cudaGetLastError());
  }
}

}

#if !defined(H3_HAVE_SM120_ARCH)
void run_spark_fp4_120a(const Source&, const Dims&, const std::int32_t*, const std::int32_t*, const std::int32_t*,
                        const Buffers&, __nv_bfloat16*, Fp4PvMode, cudaStream_t) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
void run_exact_fp4_from_int8_120a(const Dims&, const std::int32_t*, const std::int32_t*, const Buffers&, __nv_bfloat16*,
                                  Fp4PvMode, cudaStream_t, bool) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
#endif

void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& b,
               __nv_bfloat16* out, Path path, cudaStream_t stream, bool v_already_fp8) {
  if (path == Path::mma_fp4) {
    run_exact_fp4_from_int8_120a(dims, query_permutation, order, b, out, k_default_fp4_pv_mode, stream, v_already_fp8);
    return;
  }
  const bool use_fp8 = (path == Path::mma_fp8) && ptx::device_has_fp8();
  const ExactParams pm{b.q, b.q_scale, b.k, b.k_scale, b.v_t, b.v_scale, b.keys, b.key_count,
                       b.summary_k, b.summary_scale, b.summary_v, b.unrouted, query_permutation, order,
                       out, dims.video_tokens, dims.queries, dims.rows, dims.heads, dims.tiles, dims.padded, dims.sink_first,
                       k_pv_tau};
  if (use_fp8) {
    dispatch<true>(dims, b, pm, v_already_fp8, stream);
  } else {
    dispatch<false>(dims, b, pm, false, stream);
  }
}

}
