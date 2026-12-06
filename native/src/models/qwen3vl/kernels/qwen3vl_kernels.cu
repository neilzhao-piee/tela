#include "models/qwen3vl/kernels/qwen3vl_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"

#include <stdexcept>

namespace h3::text_encoder {
namespace {

constexpr int k_block_threads = 256;
constexpr int k_vision_half_dim = k_vision_head_dim / 2;

template <Scatter Op>
__global__ void scatter_rows(float* h, const __nv_bfloat16* features, const std::int32_t* rows) {
  const int i = blockIdx.x;
  const int row = rows[i];
  if (row < 0) return;
  auto* dst = reinterpret_cast<float2*>(h + std::size_t(row) * hidden);
  const auto* src = reinterpret_cast<const __nv_bfloat162*>(features + std::size_t(i) * hidden);
  for (int c = threadIdx.x; c < hidden / 2; c += blockDim.x) {
    const float2 b = __bfloat1622float2(src[c]);
    if constexpr (Op == Scatter::copy) {
      dst[c] = b;
    } else {
      const float2 a = dst[c];
      dst[c] = make_float2(a.x + b.x, a.y + b.y);
    }
  }
}

// 10 warps = 20 half-warps = hidden/256; single pass over FP32 h, 21.8 KB SMEM, 0 spills.
__global__ void __launch_bounds__(320, 4)
rms_norm_quantize_int8_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, float eps,
                              std::int8_t* __restrict__ codes, float* __restrict__ scale) {
  static_assert(hidden == 20 * 256);
  constexpr int k_warps = 10, k_hw = k_warps * 2;
  __shared__ float warp_red[k_warps];
  __shared__ float scratch[k_hw * linear::k_convrot_group16_smem_stride];

  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
  const int col = hw * 256 + 16 * t;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  const float* row_in = x + std::size_t(row) * hidden + col;
  float v[16];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 raw = l2::ld_stream<l2::Evict::first>(row_in + i * 4, pf);
    const float4 f = *reinterpret_cast<const float4*>(&raw);
    v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    ss = fmaf(f.x, f.x, ss);
    ss = fmaf(f.y, f.y, ss);
    ss = fmaf(f.z, f.z, ss);
    ss = fmaf(f.w, f.w, ss);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (lane == 0) warp_red[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int w = 0; w < k_warps; ++w) tot += warp_red[w];
  const float inv = rsqrtf(tot * (1.0f / float(hidden)) + eps);

  const uint4 w0 = l2::ld_cached<l2::Evict::last>(weight + col, pl);
  const uint4 w1 = l2::ld_cached<l2::Evict::last>(weight + col + 8, pl);
  const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
  const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = __bfloat1622float2(wp0[i]);
    const float2 f1 = __bfloat1622float2(wp1[i]);
    const float2 n0 = __bfloat1622float2(__floats2bfloat162_rn(v[2 * i] * inv * f0.x, v[2 * i + 1] * inv * f0.y));
    const float2 n1 = __bfloat1622float2(__floats2bfloat162_rn(v[8 + 2 * i] * inv * f1.x, v[8 + 2 * i + 1] * inv * f1.y));
    v[2 * i] = n0.x; v[2 * i + 1] = n0.y;
    v[8 + 2 * i] = n1.x; v[8 + 2 * i + 1] = n1.y;
  }

  linear::rotate_group16(v, scratch + hw * linear::k_convrot_group16_smem_stride, t, half_mask);

  float peak = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
  if (lane == 0) warp_red[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < k_warps; ++w) peak = fmaxf(peak, warp_red[w]);
  const float top = fmaxf(peak, 1e-30f), inv_s = 127.0f / top;
  if (tid == 0) scale[row] = top / 127.0f;

  std::int8_t out[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) out[j] = static_cast<std::int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(v[j] * inv_s))));
  l2::st16<l2::Evict::first>(codes + std::size_t(row) * hidden + col, *reinterpret_cast<const uint4*>(out), pf);
}

// 10 warps = 320 threads = hidden/16; single pass over FP32 h, 40 B SMEM, 0 spills.
__global__ void __launch_bounds__(320, 4)
rms_norm_f32_to_bf16_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, float eps,
                            __nv_bfloat16* __restrict__ out) {
  static_assert(hidden == 320 * 16);
  constexpr int k_warps = 10;
  __shared__ float warp_red[k_warps];

  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int col = tid * 16;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  const float* row_in = x + std::size_t(row) * hidden + col;
  float v[16];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 raw = l2::ld_stream<l2::Evict::first>(row_in + i * 4, pf);
    const float4 f = *reinterpret_cast<const float4*>(&raw);
    v[4 * i + 0] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    ss = fmaf(f.x, f.x, ss);
    ss = fmaf(f.y, f.y, ss);
    ss = fmaf(f.z, f.z, ss);
    ss = fmaf(f.w, f.w, ss);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (lane == 0) warp_red[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int w = 0; w < k_warps; ++w) tot += warp_red[w];
  const float inv = rsqrtf(tot * (1.0f / float(hidden)) + eps);

  const uint4 w0 = l2::ld_cached<l2::Evict::last>(weight + col, pl);
  const uint4 w1 = l2::ld_cached<l2::Evict::last>(weight + col + 8, pl);
  const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
  const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
  uint4 o0, o1;
  auto* op0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  auto* op1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = __bfloat1622float2(wp0[i]);
    const float2 f1 = __bfloat1622float2(wp1[i]);
    op0[i] = __floats2bfloat162_rn(v[2 * i] * inv * f0.x, v[2 * i + 1] * inv * f0.y);
    op1[i] = __floats2bfloat162_rn(v[8 + 2 * i] * inv * f1.x, v[8 + 2 * i + 1] * inv * f1.y);
  }
  __nv_bfloat16* row_out = out + std::size_t(row) * hidden + col;
  l2::st16<l2::Evict::first>(row_out, o0, pf);
  l2::st16<l2::Evict::first>(row_out + 8, o1, pf);
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_block_threads)
dequantize_coded_nvfp4_kernel(const std::uint8_t* __restrict__ codes, const std::uint32_t* __restrict__ packed_sfs,
                              const float* __restrict__ row_s2, float* __restrict__ out, int cols, int s_stride) {
  const int row = int(blockIdx.x);
  const int blocks_per_row = cols / linear::nvfp4::k_block_elems;
  const float s2 = row_s2[row];
  const std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  float* row_out = out + std::size_t(row) * cols;
  for (int b = int(threadIdx.x); b < blocks_per_row; b += k_block_threads) {
    const std::uint32_t sf_word = packed_sfs[std::size_t(b >> 2) * s_stride + row];
    const float eff = linear::nvfp4::decode_ue4m3(static_cast<std::uint8_t>((sf_word >> (8 * (b & 3))) & 0xFFu)) * s2;
    const uint2 raw = *reinterpret_cast<const uint2*>(row_codes + std::size_t(b) * 8);
    float v[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto b0 = static_cast<std::uint8_t>((raw.x >> (8 * j)) & 0xFFu);
      const auto b1 = static_cast<std::uint8_t>((raw.y >> (8 * j)) & 0xFFu);
      v[2 * j] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_lo(b0)) * eff;
      v[2 * j + 1] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_hi(b0)) * eff;
      v[8 + 2 * j] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_lo(b1)) * eff;
      v[8 + 2 * j + 1] = linear::nvfp4::decode_e2m1(linear::nvfp4::unpack_e2m1_hi(b1)) * eff;
    }
    if constexpr (kHadamard16) linear::nvfp4::hadamard16(v);
    auto* dst4 = reinterpret_cast<float4*>(row_out + std::size_t(b) * linear::nvfp4::k_block_elems);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst4[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
  }
}

template <bool kHadamard16>
__global__ void __launch_bounds__(k_block_threads)
dequantize_coded_mxfp8_kernel(const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ packed_sfs,
                              float* __restrict__ out, int cols, int s_stride) {
  const int row = int(blockIdx.x);
  const int blocks32 = cols / linear::nvfp4::k_mxfp8_block;
  const std::uint8_t* row_codes = codes + std::size_t(row) * cols;
  float* row_out = out + std::size_t(row) * cols;
  for (int b = int(threadIdx.x); b < blocks32; b += k_block_threads) {
    const std::uint16_t sf_pair = packed_sfs[std::size_t(b >> 1) * s_stride + row];
    const std::uint8_t sf = static_cast<std::uint8_t>((b & 1) ? (sf_pair >> 8) : (sf_pair & 0xFFu));
    const float eff = linear::nvfp4::decode_ue8m0(sf);
    const std::uint8_t* src = row_codes + std::size_t(b) * linear::nvfp4::k_mxfp8_block;
    float* dst = row_out + std::size_t(b) * linear::nvfp4::k_mxfp8_block;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4 raw = *reinterpret_cast<const uint4*>(src + half * 16);
      const auto* bytes = reinterpret_cast<const std::uint8_t*>(&raw);
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) v[j] = linear::nvfp4::decode_e4m3(bytes[j]) * eff;
      if constexpr (kHadamard16) linear::nvfp4::hadamard16(v);
      auto* dst4 = reinterpret_cast<float4*>(dst + half * 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) dst4[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    }
  }
}

__global__ void __launch_bounds__(k_block_threads)
dual_swiglu_f32_to_bf16_kernel(const float* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, int rows,
                               int half_cols) {
  const int vecs_per_row = half_cols / 4;
  const std::size_t total = std::size_t(rows) * vecs_per_row;
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= total) return;
  const int r = static_cast<int>(i / vecs_per_row);
  const int v = static_cast<int>(i % vecs_per_row);
  const float* row_base = gate_up + std::size_t(r) * (2 * half_cols);
  const float4 g = reinterpret_cast<const float4*>(row_base)[v];
  const float4 u = reinterpret_cast<const float4*>(row_base + half_cols)[v];
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(linear::swiglu(g.x, u.x), linear::swiglu(g.y, u.y));
  op[1] = __floats2bfloat162_rn(linear::swiglu(g.z, u.z), linear::swiglu(g.w, u.w));
  reinterpret_cast<uint2*>(out + std::size_t(r) * half_cols)[v] = packed;
}

__global__ void add_residual_bf16_kernel(float* h, const __nv_bfloat16* delta, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* hp = reinterpret_cast<float4*>(h);
  const auto* dp = reinterpret_cast<const uint2*>(delta);
  float4 a = hp[i];
  const uint2 du = dp[i];
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&du);
  const float2 d0 = __bfloat1622float2(b[0]), d1 = __bfloat1622float2(b[1]);
  a.x += d0.x;
  a.y += d0.y;
  a.z += d1.x;
  a.w += d1.y;
  hp[i] = a;
}

__global__ void to_bf16_kernel(const float* h, __nv_bfloat16* out, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  const float4 a = reinterpret_cast<const float4*>(h)[i];
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(a.x, a.y);
  op[1] = __floats2bfloat162_rn(a.z, a.w);
  reinterpret_cast<uint2*>(out)[i] = packed;
}

__global__ void __launch_bounds__(k_block_threads)
unpack_w4g32_kernel(const std::uint32_t* __restrict__ codes, const std::uint16_t* __restrict__ params,
                    std::size_t chunks, uint2* __restrict__ out) {
  const std::size_t tid = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (tid >= chunks) return;
  const std::uint32_t packed = codes[tid];
  const std::uint16_t prm = params[tid >> 2];
  const float lo = float(static_cast<std::int8_t>(prm & 0xFFu));
  const float step = float(prm >> 8) * (1.0f / 15.0f);

  auto deq = [&](int shift) -> std::uint32_t {
    const float q = float((packed >> shift) & 0xFu);
    int v = __float2int_rn(fmaf(q, step, lo));
    v = max(-127, min(127, v));
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
  };
  const std::uint32_t w0 = deq(0) | (deq(4) << 8) | (deq(8) << 16) | (deq(12) << 24);
  const std::uint32_t w1 = deq(16) | (deq(20) << 8) | (deq(24) << 16) | (deq(28) << 24);
  out[tid] = make_uint2(w0, w1);
}

__global__ void __launch_bounds__(head_dim)
reduce_prompt_attn_kernel(const __nv_bfloat16* __restrict__ clip_qkv, const __nv_bfloat16* __restrict__ prefix_k,
                          int cached_rows, int prompt_begin, int q_stride, int q_samples,
                          float* __restrict__ out_attn) {
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  const int q_row = prompt_begin + q_idx * q_stride;
  const int kv_h = h / (q_heads / kv_heads);
  const int max_k = cached_rows + q_row;

  const float scale = rsqrtf(float(head_dim));
  const float qv = __bfloat162float(clip_qkv[std::size_t(q_row) * qkv_rows + h * head_dim + d]) * scale;
  const __nv_bfloat16* pk_head = prefix_k + std::size_t(kv_h) * cached_rows * head_dim;
  const __nv_bfloat16* ck_base = clip_qkv + (q_heads + kv_h) * head_dim;

  __shared__ float warp_sum[4];
  auto dot_key = [&](int k) -> float {
    const float kv = (k < cached_rows)
                         ? __bfloat162float(pk_head[std::size_t(k) * head_dim + d])
                         : __bfloat162float(ck_base[std::size_t(k - cached_rows) * qkv_rows + d]);
    float s = qv * kv;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if ((d & 31) == 0) warp_sum[d >> 5] = s;
    __syncthreads();
    float tot = 0.0f;
    if (d < 4) tot = warp_sum[d];
    if (d < 32) {
      tot += __shfl_xor_sync(0xffffffffu, tot, 2);
      tot += __shfl_xor_sync(0xffffffffu, tot, 1);
      if (d == 0) warp_sum[0] = tot;
    }
    __syncthreads();
    return warp_sum[0];
  };

  float m = -1e30f, l = 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    const float m_new = fmaxf(m, s);
    l = l * expf(m - m_new) + expf(s - m_new);
    m = m_new;
  }
  const float inv_norm = (l > 0.0f) ? (1.0f / (l * float(q_samples * q_heads))) : 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    if (d == 0) atomicAdd(&out_attn[k], expf(s - m) * inv_norm);
  }
}

__device__ int find_span(const std::int32_t* segs, int span_count, int r) {
  int lo = 0, hi = span_count - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (segs[mid] <= r) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

__device__ void patch_yx(int local_r, int grid_w, int& py, int& px) {
  const int mw_blocks = grid_w >> 1;
  const int b = local_r >> 2;
  const int bh = b / mw_blocks;
  const int bw = b % mw_blocks;
  py = (bh << 1) + ((local_r >> 1) & 1);
  px = (bw << 1) + (local_r & 1);
}

__device__ float sample_rgb(const std::uint8_t* rgb, int sh, int sw, int dh, int dw, int y, int x, int c) {
  if (sh == dh && sw == dw) return float(rgb[(std::size_t(y) * sw + x) * 3 + c]) * (1.0f / 255.0f);
  float sy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
  float sx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
  sy = fminf(fmaxf(sy, 0.0f), float(sh - 1));
  sx = fminf(fmaxf(sx, 0.0f), float(sw - 1));
  const int y0 = int(floorf(sy)), y1 = min(y0 + 1, sh - 1);
  const int x0 = int(floorf(sx)), x1 = min(x0 + 1, sw - 1);
  const float wy = sy - float(y0), wx = sx - float(x0);
  const float v00 = float(rgb[(std::size_t(y0) * sw + x0) * 3 + c]);
  const float v01 = float(rgb[(std::size_t(y0) * sw + x1) * 3 + c]);
  const float v10 = float(rgb[(std::size_t(y1) * sw + x0) * 3 + c]);
  const float v11 = float(rgb[(std::size_t(y1) * sw + x1) * 3 + c]);
  const float top = v00 + (v01 - v00) * wx;
  const float bot = v10 + (v11 - v10) * wx;
  return (top + (bot - top) * wy) * (1.0f / 255.0f);
}

__global__ void patchify_span_kernel(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1,
                                     int grid_h, int grid_w, float* out) {
  const int r = blockIdx.x;
  int py = 0, px = 0;
  patch_yx(r, grid_w, py, px);
  const int y0 = py * patch;
  const int x0 = px * patch;
  const int dh = grid_h * patch;
  const int dw = grid_w * patch;
  float* row = out + std::size_t(r) * patch_cols;

  for (int k = threadIdx.x; k < patch_cols; k += k_block_threads) {
    const int c = k >> 9;
    const int t = (k >> 8) & 1;
    const int dy = (k >> 4) & 15;
    const int dx = k & 15;
    const float v = (t == 0) ? sample_rgb(rgb0, h0, w0, dh, dw, y0 + dy, x0 + dx, c)
                             : sample_rgb(rgb1, h1, w1, dh, dw, y0 + dy, x0 + dx, c);
    row[k] = (v - 0.5f) * 2.0f;
  }
}

__global__ void build_rope_kernel(const std::int32_t* segs, const int2* grids, int span_count, float2* rope) {
  const int r = blockIdx.x;
  const int j = threadIdx.x;
  if (j >= k_vision_half_dim) return;
  const int s = find_span(segs, span_count, r);
  int py = 0, px = 0;
  patch_yx(r - segs[s], grids[s].y, py, px);
  const int k = (j < k_vision_half_dim / 2) ? j : (j - k_vision_half_dim / 2);
  const double inv = 1.0 / pow(double(k_vision_rope_theta), double(2 * k) / double(k_vision_half_dim));
  const double angle = double(j < k_vision_half_dim / 2 ? py : px) * inv;
  rope[std::size_t(r) * k_vision_half_dim + j] = make_float2(float(cos(angle)), float(sin(angle)));
}

__global__ void add_pos_embed_kernel(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs,
                                     const int2* grids, int span_count, float* x) {
  const int r = blockIdx.x;
  const int s = find_span(segs, span_count, r);
  const int grid_h = grids[s].x, grid_w = grids[s].y;
  int py = 0, px = 0;
  patch_yx(r - segs[s], grid_w, py, px);

  const double fy = (py == grid_h - 1) ? double(k_pos_grid - 1) : double(py) * double(k_pos_grid - 1) / double(grid_h - 1);
  const double fx = (px == grid_w - 1) ? double(k_pos_grid - 1) : double(px) * double(k_pos_grid - 1) / double(grid_w - 1);
  const int h0 = min(int(floor(fy)), k_pos_grid - 1), h1 = min(h0 + 1, k_pos_grid - 1);
  const int w0 = min(int(floor(fx)), k_pos_grid - 1), w1 = min(w0 + 1, k_pos_grid - 1);
  const double dh = fy - double(h0), dw = fx - double(w0);
  const float wt00 = float((1.0 - dh) * (1.0 - dw));
  const float wt01 = float((1.0 - dh) * dw);
  const float wt10 = float(dh * (1.0 - dw));
  const float wt11 = float(dh * dw);

  const auto* p00 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h0 * k_pos_grid + w0) * vision_hidden);
  const auto* p01 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h0 * k_pos_grid + w1) * vision_hidden);
  const auto* p10 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h1 * k_pos_grid + w0) * vision_hidden);
  const auto* p11 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h1 * k_pos_grid + w1) * vision_hidden);
  const auto* src = reinterpret_cast<const float2*>(patch_out + std::size_t(r) * vision_hidden);
  auto* dst = reinterpret_cast<float2*>(x + std::size_t(r) * vision_hidden);

  for (int c = threadIdx.x; c < vision_hidden / 2; c += k_block_threads) {
    const float2 a = src[c];
    const float2 c00 = __bfloat1622float2(p00[c]);
    const float2 c01 = __bfloat1622float2(p01[c]);
    const float2 c10 = __bfloat1622float2(p10[c]);
    const float2 c11 = __bfloat1622float2(p11[c]);
    const float px0 = wt00 * c00.x + wt01 * c01.x + wt10 * c10.x + wt11 * c11.x;
    const float px1 = wt00 * c00.y + wt01 * c01.y + wt10 * c10.y + wt11 * c11.y;
    dst[c] = make_float2(a.x + px0, a.y + px1);
  }
}

__global__ void add_residual_f32_kernel(float* x, const float* y, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* xp = reinterpret_cast<float4*>(x);
  const auto* yp = reinterpret_cast<const float4*>(y);
  const float4 a = xp[i], b = yp[i];
  xp[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void widen_kernel(const __nv_bfloat16* src, float* dst, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block_threads + threadIdx.x;
  if (i >= vecs) return;
  const uint2 u = reinterpret_cast<const uint2*>(src)[i];
  const auto* p = reinterpret_cast<const __nv_bfloat162*>(&u);
  const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
  reinterpret_cast<float4*>(dst)[i] = make_float4(a.x, a.y, b.x, b.y);
}

}

void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream) {
  if (count == 0) return;
  if (op == Scatter::copy) scatter_rows<Scatter::copy><<<count, k_block_threads, 0, stream>>>(h, features, rows);
  else scatter_rows<Scatter::add><<<count, k_block_threads, 0, stream>>>(h, features, rows);
  CUDA_CHECK(cudaGetLastError());
}

linear::Coded rms_norm_quantize_int8(const float* h, const __nv_bfloat16* weight, int rows, float eps, void* memory,
                                     cudaStream_t stream) {
  const linear::int8::CodedBuf out = linear::int8::coded_at(memory, rows, hidden);
  if (rows > 0) {
    rms_norm_quantize_int8_kernel<<<rows, 320, 0, stream>>>(h, weight, eps, out.codes, out.scale);
    CUDA_CHECK(cudaGetLastError());
  }
  return out.view();
}

void rms_norm_f32_to_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                          cudaStream_t stream) {
  if (rows <= 0) return;
  if (!h || !weight || !out) throw std::invalid_argument("rms_norm_f32_to_bf16: null pointer");
  rms_norm_f32_to_bf16_kernel<<<rows, 320, 0, stream>>>(h, weight, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void dequantize_nvfp4_coded_f32(const linear::Coded& x, linear::Path path, float* out, cudaStream_t stream) {
  if (x.rows <= 0) return;
  if (!x.codes || !x.block_scale || !out || (path == linear::Path::base && !x.scale))
    throw std::invalid_argument("dequantize_nvfp4_coded_f32: null pointer");
  const bool h16 = (x.hadamard == linear::nvfp4::k_block_elems);
  if (path == linear::Path::w4a8) {
    const int s_stride = x.scale_stride > 0 ? x.scale_stride : linear::nvfp4::mxfp8_scale_stride(x.rows);
    const auto* codes = static_cast<const std::uint8_t*>(x.codes);
    const auto* sfs = reinterpret_cast<const std::uint16_t*>(x.block_scale);
    if (h16) dequantize_coded_mxfp8_kernel<true><<<x.rows, k_block_threads, 0, stream>>>(codes, sfs, out, x.cols, s_stride);
    else dequantize_coded_mxfp8_kernel<false><<<x.rows, k_block_threads, 0, stream>>>(codes, sfs, out, x.cols, s_stride);
  } else {
    const int s_stride = x.scale_stride > 0 ? x.scale_stride : linear::nvfp4::scale_row_stride(x.rows);
    const auto* codes = static_cast<const std::uint8_t*>(x.codes);
    const auto* sfs = reinterpret_cast<const std::uint32_t*>(x.block_scale);
    if (h16) dequantize_coded_nvfp4_kernel<true><<<x.rows, k_block_threads, 0, stream>>>(codes, sfs, x.scale, out, x.cols, s_stride);
    else dequantize_coded_nvfp4_kernel<false><<<x.rows, k_block_threads, 0, stream>>>(codes, sfs, x.scale, out, x.cols, s_stride);
  }
  CUDA_CHECK(cudaGetLastError());
}

void dual_swiglu_f32_to_bf16(const float* gate_up, __nv_bfloat16* out, int rows, int half_cols, cudaStream_t stream) {
  if (rows <= 0 || half_cols <= 0) return;
  if (!gate_up || !out || (half_cols % 4) != 0)
    throw std::invalid_argument("dual_swiglu_f32_to_bf16: invalid pointer or half_cols");
  const std::size_t vecs = std::size_t(rows) * (half_cols / 4);
  dual_swiglu_f32_to_bf16_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(
      gate_up, out, rows, half_cols);
  CUDA_CHECK(cudaGetLastError());
}

}

void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  add_residual_bf16_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(h, delta, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  to_bf16_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(h, out, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream) {
  const std::size_t chunks = std::size_t(rows) * cols / 8;
  if (chunks == 0) return;
  unpack_w4g32_kernel<<<blocks_for(chunks, k_block_threads), k_block_threads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(codes), params, chunks, reinterpret_cast<uint2*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream) {
  const int prompt_len = clip_rows - prompt_begin;
  if (prompt_len <= 0 || !out_attn) return;
  const int q_stride = div_up(prompt_len, 64);
  const int q_samples = (prompt_len + q_stride - 1) / q_stride;
  dim3 grid(q_samples, q_heads);
  reduce_prompt_attn_kernel<<<grid, head_dim, 0, stream>>>(clip_qkv, prefix_k, cached_rows, prompt_begin,
                                                           q_stride, q_samples, out_attn);
  CUDA_CHECK(cudaGetLastError());
}

namespace vision_ops {

void patchify_span(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1, int grid_h,
                   int grid_w, float* out, cudaStream_t stream) {
  const int patches = grid_h * grid_w;
  if (patches == 0) return;
  patchify_span_kernel<<<patches, k_block_threads, 0, stream>>>(rgb0, h0, w0, rgb1, h1, w1, grid_h, grid_w, out);
  CUDA_CHECK(cudaGetLastError());
}

void build_rope(const std::int32_t* segs, const int2* grids, int span_count, int patches, float2* rope,
                cudaStream_t stream) {
  if (patches == 0) return;
  build_rope_kernel<<<patches, 64, 0, stream>>>(segs, grids, span_count, rope);
  CUDA_CHECK(cudaGetLastError());
}

void add_pos_embed(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs,
                   const int2* grids, int span_count, int patches, float* x, cudaStream_t stream) {
  if (patches == 0) return;
  add_pos_embed_kernel<<<patches, k_block_threads, 0, stream>>>(patch_out, pos_table, segs, grids, span_count, x);
  CUDA_CHECK(cudaGetLastError());
}

void add_residual(float* x, const float* y, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  add_residual_f32_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(x, y, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void widen_bf16(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  widen_kernel<<<blocks_for(vecs, k_block_threads), k_block_threads, 0, stream>>>(src, dst, vecs);
  CUDA_CHECK(cudaGetLastError());
}

}

}
