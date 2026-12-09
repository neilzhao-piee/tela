#include "kernels/attn/spark/reblock.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace h3::attn {
namespace {

using Key = unsigned long long;

constexpr int leaf = tile;
constexpr int landmarks = 32;
constexpr int fanout = spark_fanout;
constexpr int directions = fanout - 1;
constexpr int max_node_rows = 4096;
constexpr int max_node_rows_unsupervised = 8192;
constexpr int route_smem_max_tokens = 60000;  // sm_75 port: 64 KB opt-in smem budget
constexpr int big_level_threads = 1024, small_level_threads = 256, tiny_level_threads = 128;
constexpr int root_threads = 1024;
constexpr int record_warps = 8;
constexpr Key group_shift = 56;
constexpr unsigned char finished = 0x80, set_aside = 0xff;

__host__ __device__ inline int children_of(int leaves) {
  int count = 1;
  while (count * 2 <= (leaves < fanout ? leaves : fanout)) count *= 2;
  return count;
}

__host__ __device__ inline void child_of(int leaves, int index, int& begin, int& size) {
  begin = 0;
  size = leaves;
  for (int bit = children_of(leaves) >> 1; bit; bit >>= 1) {
    const int left = (size + 1) / 2;
    if (index & bit) begin += left, size -= left;
    else size = left;
  }
}

struct Level {
  int max_leaves = 0, max_children = 0;
};

void walk(int leaves, int level, std::vector<Level>& levels) {
  if (leaves < 2) return;
  if (level == int(levels.size())) levels.emplace_back();
  levels[level].max_leaves = std::max(levels[level].max_leaves, leaves);
  levels[level].max_children = std::max(levels[level].max_children, children_of(leaves));
  for (int c = 0; c < children_of(leaves); ++c) {
    int begin, size;
    child_of(leaves, c, begin, size);
    walk(size, level + 1, levels);
  }
}

std::int64_t hilbert_distance(std::array<std::int64_t, 3> v, int bits) {
  for (std::int64_t q = std::int64_t(1) << (bits - 1); q > 1; q >>= 1) {
    const std::int64_t mask = q - 1;
    for (int axis = 0; axis < 3; ++axis) {
      if (v[axis] & q) {
        v[0] ^= mask;
      } else {
        const std::int64_t exchange = (v[0] ^ v[axis]) & mask;
        v[0] ^= exchange;
        v[axis] ^= exchange;
      }
    }
  }
  v[1] ^= v[0];
  v[2] ^= v[1];
  std::int64_t exchange = 0;
  for (std::int64_t q = std::int64_t(1) << (bits - 1); q > 1; q >>= 1)
    if (v[2] & q) exchange ^= q - 1;
  for (auto& x : v) x ^= exchange;
  std::int64_t distance = 0;
  for (int bit = bits - 1; bit >= 0; --bit)
    for (int axis = 0; axis < 3; ++axis) distance = (distance << 1) | ((v[axis] >> bit) & 1);
  return distance;
}

__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ void unpack8(uint4 u, float (&x)[8]) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) x[2 * i] = __uint_as_float(w[i] << 16), x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}

struct Quant {
  int id_bits, levels;
};

__device__ __forceinline__ Key make_key(float score, int id, Quant q, bool is_approx) {
  if (is_approx) {
    const int steps = min(max(int((score + 2.f) * (float(q.levels) * 0.25f)), 0), q.levels);
    return (Key(unsigned(steps)) << q.id_bits) | unsigned(id);
  }
  const unsigned bits = __float_as_uint(score);
  return (Key((bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u) << q.id_bits) | unsigned(id);
}

__device__ __forceinline__ float key_score(Key key, Quant q, bool is_approx) {
  const unsigned high = unsigned((key & ((Key(1) << group_shift) - 1)) >> q.id_bits);
  if (is_approx) return float(high) * (4.f / float(q.levels)) - 2.f;
  return __uint_as_float((high & 0x80000000u) ? high ^ 0x80000000u : ~high);
}

__device__ __forceinline__ void note_margin(float* margin, std::size_t index, Key key, Key cut, Quant q, bool is_approx) {
  if (margin) margin[index] = fminf(margin[index], fabsf(key_score(key, q, is_approx) - key_score(cut, q, is_approx)));
}

__device__ __forceinline__ Key shfl_xor_key(Key v, int mask) {
  const unsigned lo = __shfl_xor_sync(0xffffffffu, unsigned(v), mask);
  const unsigned hi = __shfl_xor_sync(0xffffffffu, unsigned(v >> 32), mask);
  return (Key(hi) << 32) | lo;
}

__device__ __forceinline__ void fill_child_cum(int leaves, int children, int* cum) {
  if (threadIdx.x != 0) return;
  cum[0] = 0;
  for (int c = 0; c < children; ++c) {
    int offset, child_size;
    child_of(leaves, c, offset, child_size);
    cum[c + 1] = cum[c] + child_size * leaf;
  }
}

__device__ void deal_to_children(int n, int children, const int* cum, const unsigned char* tag, const int* ids,
                                 int* tally, int* child_base, std::int32_t* dst) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = int(blockDim.x >> 5);
  if (threadIdx.x < children) child_base[threadIdx.x] = 0;
  __syncthreads();
  for (int first = 0; first < n; first += blockDim.x) {
    const int i = first + threadIdx.x;
    const int t = i < n ? tag[i] : set_aside;
    const int label = t == set_aside ? -1 : (t & ~finished);
    int rank = 0;
    for (int c = 0; c < children; ++c) {
      const unsigned mask = __ballot_sync(0xffffffffu, label == c);
      if (label == c) rank = __popc(mask & ((1u << lane) - 1));
      if (lane == 0) tally[warp * fanout + c] = __popc(mask);
    }
    __syncthreads();
    if (threadIdx.x < children) {
      int run = child_base[threadIdx.x];
      for (int w = 0; w < warps; ++w) {
        const int cnt = tally[w * fanout + threadIdx.x];
        tally[w * fanout + threadIdx.x] = run;
        run += cnt;
      }
      child_base[threadIdx.x] = run;
    }
    __syncthreads();
    if (label >= 0) dst[cum[label] + tally[warp * fanout + label] + rank] = ids ? ids[i] : i;
    __syncthreads();
  }
}

__device__ void sort_keys(Key* keys, int size) {
  const int lane = threadIdx.x & 31;
  auto warp_merge = [&](Key& v, int i, int k, int j_start) {
    const bool dir = (i & k) == 0;
#pragma unroll
    for (int j = j_start; j; j >>= 1) {
      const Key o = shfl_xor_key(v, j);
      const bool want_max = ((lane & j) != 0) ? dir : !dir;
      v = want_max ? (v > o ? v : o) : (v < o ? v : o);
    }
  };
  __syncthreads();
  for (int base = (threadIdx.x & ~31); base < size; base += blockDim.x) {
    const int i = base + lane;
    Key v = keys[i];
#pragma unroll
    for (int k = 2; k <= 32 && k <= size; k <<= 1) warp_merge(v, i, k, k >> 1);
    keys[i] = v;
  }
  __syncthreads();
  for (int k = 64; k <= size; k <<= 1) {
    for (int j = k >> 1; j >= 32; j >>= 1) {
      for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const int other = i ^ j;
        if (other > i) {
          const Key a = keys[i], b = keys[other];
          if ((a > b) == ((i & k) == 0)) keys[i] = b, keys[other] = a;
        }
      }
      __syncthreads();
    }
    for (int base = (threadIdx.x & ~31); base < size; base += blockDim.x) {
      const int i = base + lane;
      Key v = keys[i];
      warp_merge(v, i, k, 16);
      keys[i] = v;
    }
    __syncthreads();
  }
}

constexpr int tile_stride = head_dim + 8;

template <class Row, class Store>
__device__ void score_tile(const Row& row, __half* tile, const __half* wanted, const Store& store) {
  const int lane = threadIdx.x & 31, chunk = lane & 15;
  uint4 loaded[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const __nv_bfloat16* source = row(2 * it + (lane >> 4));
    loaded[it] = source ? *reinterpret_cast<const uint4*>(source + 8 * chunk) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = 2 * it + (lane >> 4);
    float x[8];
    unpack8(loaded[it], x);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(x[j], x[j], sum);
#pragma unroll
    for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float norm = fmaxf(sqrtf(sum), 1e-12f);
    uint4 packed;
    unsigned* words = reinterpret_cast<unsigned*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __half2 pair = __floats2half2_rn(div_full(x[2 * j], norm), div_full(x[2 * j + 1], norm));
      words[j] = *reinterpret_cast<const unsigned*>(&pair);
    }
    *reinterpret_cast<uint4*>(&tile[i * tile_stride + 8 * chunk]) = packed;
  }
  __syncwarp();
  float low[4] = {}, high[4] = {};
  for (int k = 0; k < head_dim / 16; ++k) {
    std::uint32_t a[4], b[4];
    ptx::ldsm4(a, ptx::to_smem(&tile[((lane & 7) + ((lane >> 3) & 1) * 8) * tile_stride + k * 16 + (lane >> 4) * 8]));
    ptx::ldsm4(b, ptx::to_smem(&wanted[(((lane >> 4) & 1) * 8 + (lane & 7)) * tile_stride + k * 16 + ((lane >> 3) & 1) * 8]));
    ptx::mma_f16(low, a, b[0], b[1]);
    ptx::mma_f16(high, a, b[2], b[3]);
  }

  const int g = lane >> 2, t = lane & 3;
  __syncwarp();
  float* st = reinterpret_cast<float*>(tile);
  constexpr int st_stride = 17;  // bank-conflict-free stride for 16 rows
  st[(2 * t) * st_stride + g] = low[0], st[(2 * t + 1) * st_stride + g] = low[1];
  st[(2 * t) * st_stride + g + 8] = low[2], st[(2 * t + 1) * st_stride + g + 8] = low[3];
  st[(8 + 2 * t) * st_stride + g] = high[0], st[(9 + 2 * t) * st_stride + g] = high[1];
  st[(8 + 2 * t) * st_stride + g + 8] = high[2], st[(9 + 2 * t) * st_stride + g + 8] = high[3];
  __syncwarp();
  const int r16 = lane & 15, d_half = lane >> 4;
#pragma unroll
  for (int d0 = 0; d0 < 16; d0 += 2) {
    const int dir = d0 + d_half;
    store(r16, dir, st[dir * st_stride + r16]);
  }
  __syncwarp();
}

struct Proxy {
  __nv_bfloat16 centre[landmarks][head_dim];
  __align__(16) float unit[landmarks][head_dim + 4];
  float distance[landmarks - 1][landmarks + 1];
  int weight[directions][landmarks];
};
__device__ __forceinline__ float4 centre_of(const Proxy& p, int j, int lane) {
  const uint2 v = *reinterpret_cast<const uint2*>(&p.centre[j][4 * lane]);
  return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
struct __align__(16) WarpScratch {
  float direction[head_dim];
  int rank[landmarks];
};

__device__ __forceinline__ float4 unit_of(float4 v) {
  const float norm = fmaxf(sqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w)), 1e-12f);
  return make_float4(div_full(v.x, norm), div_full(v.y, norm), div_full(v.z, norm), div_full(v.w, norm));
}
__device__ __forceinline__ float4 direction_of(float4 left, float4 right) {
  const float4 l = unit_of(left), r = unit_of(right);
  return make_float4(r.x - l.x, r.y - l.y, r.z - l.z, r.w - l.w);
}

template <bool half_out>
__device__ void split_record(Proxy& p, WarpScratch& w, int record, int lc, int rc, void* directions_out) {
  const int lane = threadIdx.x & 31;
  const int weight = p.weight[record][lane];
  const unsigned valid = __ballot_sync(0xffffffffu, weight > 0);
  float best = -INFINITY;
  int pair = INT_MAX;
  if (weight > 0)
    for (int other = lane + 1; other < landmarks; ++other)
      if ((valid >> other) & 1 && p.distance[lane][other] > best) best = p.distance[lane][other], pair = lane * landmarks + other;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float other_best = __shfl_xor_sync(0xffffffffu, best, o);
    const int other_pair = __shfl_xor_sync(0xffffffffu, pair, o);
    if (other_best > best || (other_best == best && other_pair < pair)) best = other_best, pair = other_pair;
  }
  int first = pair / landmarks, second = pair % landmarks;
  if (__popc(valid) < 2) first = second = valid ? __ffs(valid) - 1 : 0;
  float4 left = centre_of(p, first, lane), right = centre_of(p, second, lane);
  int left_weight = 0, right_weight = weight;
  for (int round = 0; round < 2; ++round) {
    *reinterpret_cast<float4*>(&w.direction[4 * lane]) = direction_of(left, right);
    __syncwarp();
    float delta = 0.f;
    const float4* u_row = reinterpret_cast<const float4*>(p.unit[lane]);
    const float4* d_row = reinterpret_cast<const float4*>(w.direction);
#pragma unroll 4
    for (int c = 0; c < head_dim / 4; ++c) {
      const float4 u = u_row[c], d = d_row[c];
      delta = fmaf(u.w, d.w, fmaf(u.z, d.z, fmaf(u.y, d.y, fmaf(u.x, d.x, delta))));
    }
    int rank = 0, before = 0;
    for (int i = 0; i < landmarks; ++i) {
      const float other = __shfl_sync(0xffffffffu, delta, i);
      const int other_weight = __shfl_sync(0xffffffffu, weight, i);
      if (other < delta || (other == delta && i < lane)) ++rank, before += other_weight;
    }
    left_weight = min(max(lc - before, 0), weight);
    right_weight = weight - left_weight;
    w.rank[rank] = lane;
    __syncwarp();
    float4 left_sum = make_float4(0.f, 0.f, 0.f, 0.f), right_sum = left_sum;
    for (int r = 0; r < landmarks; ++r) {
      const int j = w.rank[r];
      const float lw = float(__shfl_sync(0xffffffffu, left_weight, j)), rw = float(__shfl_sync(0xffffffffu, right_weight, j));
      const float4 c = centre_of(p, j, lane);
      left_sum.x += c.x * lw, left_sum.y += c.y * lw, left_sum.z += c.z * lw, left_sum.w += c.w * lw;
      right_sum.x += c.x * rw, right_sum.y += c.y * rw, right_sum.z += c.z * rw, right_sum.w += c.w * rw;
    }
    const float l = float(lc), r = float(rc);
    left = make_float4(div_full(left_sum.x, l), div_full(left_sum.y, l), div_full(left_sum.z, l), div_full(left_sum.w, l));
    right = make_float4(div_full(right_sum.x, r), div_full(right_sum.y, r), div_full(right_sum.z, r), div_full(right_sum.w, r));
    __syncwarp();
  }
  const float4 dir = direction_of(left, right);
  if constexpr (half_out) {
    const __half2 lo = __floats2half2_rn(dir.x, dir.y), hi = __floats2half2_rn(dir.z, dir.w);
    *reinterpret_cast<uint2*>(static_cast<__half*>(directions_out) + record * tile_stride + 4 * lane) =
        make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
  } else {
    *reinterpret_cast<float4*>(static_cast<float*>(directions_out) + record * head_dim + 4 * lane) = dir;
  }
  if (2 * record + 2 < directions) {
    p.weight[2 * record + 1][lane] = left_weight;
    p.weight[2 * record + 2][lane] = right_weight;
  }
}

template <bool half_out = false>
__device__ void build_directions(Proxy& p, WarpScratch* scratch, const int* cum, int children, void* directions_out,
                                 int max_rec_warps = record_warps) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  for (int j = warp; j < landmarks; j += warps) {
    const float4 v = centre_of(p, j, lane);

    const float partial = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)), __fmul_rn(v.z, v.z)), __fmul_rn(v.w, v.w));
    const float norm = fmaxf(sqrtf(warp_sum(partial)), 1e-12f);
    p.unit[j][4 * lane] = __fdiv_rn(v.x, norm), p.unit[j][4 * lane + 1] = __fdiv_rn(v.y, norm);
    p.unit[j][4 * lane + 2] = __fdiv_rn(v.z, norm), p.unit[j][4 * lane + 3] = __fdiv_rn(v.w, norm);
  }
  __syncthreads();

  constexpr int num_pairs = landmarks * (landmarks - 1) / 2;
  for (int idx = threadIdx.x; idx < num_pairs; idx += blockDim.x) {

    int a = idx / (landmarks - 1);
    int b = idx % (landmarks - 1) + 1;
    if (a >= b) {
      a = landmarks - 1 - a;
      b = landmarks - b;
    }
    const float4* ua = reinterpret_cast<const float4*>(p.unit[a]);
    const float4* ub = reinterpret_cast<const float4*>(p.unit[b]);
    float dot = 0.f;
#pragma unroll 4
    for (int c = 0; c < head_dim / 4; ++c) {
      const float4 x = ua[c], y = ub[c];
      dot = fmaf(x.w, y.w, fmaf(x.z, y.z, fmaf(x.y, y.y, fmaf(x.x, y.x, dot))));
    }
    p.distance[a][b] = 1.f - dot;
  }
  __syncthreads();
  const int rec_w = min(warps, max_rec_warps);
  for (int depth = 0; (1 << depth) < children; ++depth) {
    const int nodes = 1 << depth, size = children >> depth;
    if (warp < rec_w) {
      for (int k = warp; k < nodes; k += rec_w) {
        const int start = k * size, mid = start + size / 2;
        split_record<half_out>(p, scratch[warp], nodes - 1 + k, cum[mid] - cum[start], cum[start + size] - cum[mid], directions_out);
      }
    }
    __syncthreads();
  }
}

constexpr int gram_threads = 1024;
constexpr std::size_t factor_smem_floats =
    32 * std::size_t(head_dim) + std::size_t(head_dim) * (head_dim + 1) / 2;

__device__ __forceinline__ int factor_tri(int r, int c) { return (r * (r + 1)) / 2 + c; }

template <bool from_samples>
__global__ void __launch_bounds__(gram_threads) factor_kernel(const Source src, const __nv_bfloat16* q_samples, const Domain domain, __nv_bfloat16* factor) {
  extern __shared__ __align__(16) float smem[];
  // sm_75 port: triangular Gram (head_dim*(head_dim+1)/2) + batch, fits 64 KB opt-in smem.
  float* batch = smem;
  float* m = smem + 32 * head_dim;
  __shared__ float ridge, diagonal;
  const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int count = domain.video_tokens / leaf;
  const int i = threadIdx.x >> 3, group = threadIdx.x & 7;
#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int col = quarter * 32 + group * 4 + e;
      if (col <= i) m[factor_tri(i, col)] = 0.f;
    }
  for (int first = 0; first < count; first += 32) {
    if (first + warp < count) {
      float x[4];
      if constexpr (from_samples) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(q_samples + (std::size_t(first + warp) * domain.heads + h) * head_dim + 4 * lane), x);
      } else {
        load_head_row(src.q, src.q_norm, src, domain.rows[domain.samples[first + warp]], h, lane, x);
      }
      for (int k = 0; k < 4; ++k) batch[warp * head_dim + 4 * lane + k] = round_bf16(x[k]);
    }
    __syncthreads();
    const int n_rows = min(32, count - first);
    for (int quarter = 0; quarter < 4; ++quarter) {
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
      for (int r = 0; r < n_rows; ++r) {
        const float xi = batch[r * head_dim + i];
        const float4 xj = *reinterpret_cast<const float4*>(&batch[r * head_dim + quarter * 32 + group * 4]);
        p0 = fmaf(xi, xj.x, p0);
        p1 = fmaf(xi, xj.y, p1);
        p2 = fmaf(xi, xj.z, p2);
        p3 = fmaf(xi, xj.w, p3);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int col = quarter * 32 + group * 4 + e;
        const float p = e == 0 ? p0 : e == 1 ? p1 : e == 2 ? p2 : p3;
        if (col <= i) m[factor_tri(i, col)] += p;
      }
    }
    __syncthreads();
  }
  const float inv_count = 1.f / float(count);
#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int col = quarter * 32 + group * 4 + e;
      if (col <= i) m[factor_tri(i, col)] *= inv_count;
    }
  }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float trace = 0.f;
    for (int k = 0; k < head_dim; ++k) trace += m[factor_tri(k, k)];
    ridge = fmaxf(1e-3f * (trace / float(head_dim)), 1e-6f);
  }
  __syncthreads();
  if (threadIdx.x < head_dim) m[factor_tri(threadIdx.x, threadIdx.x)] += ridge;
  const int row = threadIdx.x;
  for (int j = 0; j < head_dim; ++j) {
    float s = 0.f;
    if (row >= j && row < head_dim) {
      float dot = 0.f;
      for (int k = 0; k < j; ++k) dot = fmaf(m[factor_tri(row, k)], m[factor_tri(j, k)], dot);
      s = m[factor_tri(row, j)] - dot;
      if (row == j) diagonal = sqrtf(fmaxf(s, 1e-12f));
    }
    __syncthreads();
    if (row > j && row < head_dim) m[factor_tri(row, j)] = __fdiv_rn(s, diagonal);
    if (row == j) m[factor_tri(j, j)] = diagonal;
    __syncthreads();
  }
  if (row < head_dim)
    for (int j = 0; j < head_dim; j += 2) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(j <= row ? m[factor_tri(row, j)] : 0.f,
                                                        j + 1 <= row ? m[factor_tri(row, j + 1)] : 0.f);
      *reinterpret_cast<__nv_bfloat162*>(&factor[(std::size_t(h) * head_dim + row) * head_dim + j]) = pair;
    }
}

constexpr int project_warps = 7, project_threads = project_warps * 32;
constexpr int project_rows = project_warps * 16, project_pad = 8;
constexpr int project_tri_blocks = (head_dim / 16) * (head_dim / 16 + 1) / 2;
constexpr int project_chunks = 4;

template <bool from_int8>
__global__ void __launch_bounds__(project_threads, 2)
    project_kernel(const Source src, const std::int8_t* k_int8, const float* k_scale,
                   const Domain domain, const __nv_bfloat16* factor, __nv_bfloat16* kp, float* norms, int h0) {
  extern __shared__ __align__(16) unsigned char raw[];
  using TriBlock = __nv_bfloat16[16 * 16];
  using Row = __nv_bfloat16[head_dim + project_pad];
  TriBlock* l_tri = reinterpret_cast<TriBlock*>(raw);
  Row* a = reinterpret_cast<Row*>(l_tri + project_tri_blocks);
  const int h = h0 + blockIdx.x, tile_blk = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = domain.video_tokens;
  const uint4* source = reinterpret_cast<const uint4*>(factor + std::size_t(h) * head_dim * head_dim);
  for (int index = threadIdx.x; index < head_dim * head_dim / 8; index += project_threads) {
    const int row = index >> 4, col8 = index & 15;
    const int ks = row >> 4, pair = col8 >> 1;
    if (pair <= ks) {
      const int blk = (ks * (ks + 1)) / 2 + pair;
      *reinterpret_cast<uint4*>(&l_tri[blk][(row & 15) * 16 + (col8 & 1) * 8]) = source[index];
    }
  }
  __syncthreads();
  const int g = lane >> 2, t = lane & 3;
  for (int chunk = 0; chunk < project_chunks; ++chunk) {
    const int base_row = (tile_blk * project_chunks + chunk) * project_rows;
    if (base_row >= n) break;
    const int first = base_row + warp * 16;
    for (int r = 0; r < 16; ++r) {
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (first + r < n) {
        const int e = domain.rows[first + r];
        if constexpr (from_int8) {
          const uint32_t w = *reinterpret_cast<const uint32_t*>(k_int8 + (std::size_t(e) * domain.heads + h) * head_dim + 4 * lane);
          const float sc = k_scale[std::size_t(e) * domain.heads + h];
          x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc;
          x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc;
          x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc;
          x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc;
        } else {
          load_head_row(src.k, src.k_norm, src, e, h, lane, x);
        }
      }
      const __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]), hi = __floats2bfloat162_rn(x[2], x[3]);
      *reinterpret_cast<uint2*>(&a[warp * 16 + r][4 * lane]) =
          make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
    }
    __syncwarp();
    float c[16][4] = {};
    for (int ks = 0; ks < head_dim / 16; ++ks) {
      std::uint32_t af[4];
      ptx::ldsm4(af, ptx::to_smem(&a[warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][ks * 16 + (lane >> 4) * 8]));
      const int blk_base = (ks * (ks + 1)) / 2;
#pragma unroll
      for (int pair = 0; pair <= ks; ++pair) {
        std::uint32_t bf[4];
        ptx::ldsm4_t(bf, ptx::to_smem(&l_tri[blk_base + pair][((lane & 7) + ((lane >> 3) & 1) * 8) * 16 + (lane >> 4) * 8]));
        ptx::mma_bf16(c[2 * pair], af, bf[0], bf[1]);
        ptx::mma_bf16(c[2 * pair + 1], af, bf[2], bf[3]);
      }
    }
    __syncwarp();
    float top = 0.f, bottom = 0.f;
#pragma unroll
    for (int tile = 0; tile < 16; ++tile) {
      const __nv_bfloat162 up = __floats2bfloat162_rn(c[tile][0], c[tile][1]),
                           down = __floats2bfloat162_rn(c[tile][2], c[tile][3]);
      *reinterpret_cast<__nv_bfloat162*>(&a[warp * 16 + g][tile * 8 + 2 * t]) = up;
      *reinterpret_cast<__nv_bfloat162*>(&a[warp * 16 + g + 8][tile * 8 + 2 * t]) = down;
      top += __low2float(up) * __low2float(up) + __high2float(up) * __high2float(up);
      bottom += __low2float(down) * __low2float(down) + __high2float(down) * __high2float(down);
    }
    top += __shfl_xor_sync(0xffffffffu, top, 1), bottom += __shfl_xor_sync(0xffffffffu, bottom, 1);
    top += __shfl_xor_sync(0xffffffffu, top, 2), bottom += __shfl_xor_sync(0xffffffffu, bottom, 2);
    if (t == 0) {
      if (first + g < n) norms[std::size_t(h) * n + first + g] = top;
      if (first + g + 8 < n) norms[std::size_t(h) * n + first + g + 8] = bottom;
    }
    __syncwarp();
    for (int r = 0; r < 16; ++r)
      if (first + r < n)
        *reinterpret_cast<uint2*>(&kp[(std::size_t(h) * n + first + r) * head_dim + 4 * lane]) =
            *reinterpret_cast<const uint2*>(&a[warp * 16 + r][4 * lane]);
    __syncwarp();
  }
}

__device__ __forceinline__ int block_ballot_prefix(bool pred, int* warp_counts, int& chunk_total) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = int(blockDim.x >> 5);
  const unsigned mask = __ballot_sync(0xffffffffu, pred);
  if (lane == 0) warp_counts[warp] = __popc(mask);
  __syncthreads();
  int before = 0, total = 0;
  for (int w = 0; w < warps; ++w) {
    if (w < warp) before += warp_counts[w];
    total += warp_counts[w];
  }
  chunk_total = total;
  return before + __popc(mask & ((1u << lane) - 1));
}

__global__ void __launch_bounds__(root_threads) root_kernel(const __nv_bfloat16* kp, const float* norms, int tokens, int leaves,
                                                            std::int32_t* aside, float* directions_out, int h0) {
  extern __shared__ __align__(16) unsigned char raw[];
  Proxy& p = *reinterpret_cast<Proxy*>(raw);
  WarpScratch* scratch = reinterpret_cast<WarpScratch*>(raw + sizeof(Proxy));
  int* cum = reinterpret_cast<int*>(scratch + record_warps);
  __shared__ int histogram[256], list[64], remaining, tie_counts[32];
  __shared__ unsigned prefix;
  const int h = h0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rest = tokens - leaves * leaf, active = tokens - rest;
  const float* mine = norms + std::size_t(h) * tokens;
  if (rest) {
    if (threadIdx.x == 0) prefix = 0, remaining = rest;
    for (int pass = 3; pass >= 0; --pass) {
      for (int d = threadIdx.x; d < 256; d += blockDim.x) histogram[d] = 0;
      __syncthreads();
      for (int r = threadIdx.x; r < tokens; r += blockDim.x) {
        const unsigned bits = __float_as_uint(mine[r]);
        if (pass == 3 || (bits >> (8 * (pass + 1))) == prefix) atomicAdd(&histogram[(bits >> (8 * pass)) & 255], 1);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int digit = 255, seen = 0;
        while (seen + histogram[digit] < remaining) seen += histogram[digit--];
        remaining -= seen;
        prefix = (prefix << 8) | unsigned(digit);
      }
      __syncthreads();
    }
    int taken = 0, ties_seen = 0;
    for (int base = 0; base < tokens; base += blockDim.x) {
      const int r = base + threadIdx.x;
      const unsigned bits = r < tokens ? __float_as_uint(mine[r]) : 0u;
      const bool is_tie = r < tokens && bits == prefix, is_above = r < tokens && bits > prefix;
      int chunk_ties = 0, chunk_selected = 0;
      const int tie_rank = ties_seen + block_ballot_prefix(is_tie, tie_counts, chunk_ties) + 1;
      const bool selected = is_above || (is_tie && tie_rank <= remaining);
      __syncthreads();
      const int sel_rank = block_ballot_prefix(selected, tie_counts, chunk_selected);
      if (selected) list[taken + sel_rank] = r;
      taken += chunk_selected;
      ties_seen += chunk_ties;
      __syncthreads();
    }
    if (threadIdx.x < rest) aside[h * 64 + threadIdx.x] = list[threadIdx.x];
    __syncthreads();
  }

  if (warp < landmarks) {
    const int start = warp * active / landmarks, length = (warp + 1) * active / landmarks - start;
    int row = start + length / 2;
    for (int e = 0; e < rest; ++e)
      if (list[e] <= row) ++row;
      else break;
    const uint2 raw_row = *reinterpret_cast<const uint2*>(&kp[(std::size_t(h) * tokens + row) * head_dim + 4 * lane]);
    *reinterpret_cast<uint2*>(&p.centre[warp][4 * lane]) = raw_row;
    if (lane == 0) p.weight[0][warp] = length;
  }
  const int children = children_of(leaves);
  fill_child_cum(leaves, children, cum);
  __syncthreads();
  build_directions(p, scratch, cum, children, directions_out + std::size_t(h) * directions * head_dim);
}

constexpr int tile_warps = 8;

__global__ void __launch_bounds__(tile_warps * 32) root_score_kernel(const __nv_bfloat16* kp, const float* directions_in, int tokens,
                                                                      float* scores, int h0) {
  extern __shared__ __align__(16) unsigned char raw[];
  __half* wanted = reinterpret_cast<__half*>(raw);
  __half* tiles = wanted + 16 * tile_stride;
  const int h = h0 + blockIdx.y, warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < 16 * head_dim; i += blockDim.x)
    wanted[(i / head_dim) * tile_stride + i % head_dim] = __float2half_rn(i / head_dim < directions ? directions_in[std::size_t(h) * directions * head_dim + i] : 0.f);
  __syncthreads();
  const int first = (blockIdx.x * tile_warps + warp) * 16;
  const __nv_bfloat16* base = kp + std::size_t(h) * tokens * head_dim;
  score_tile([&](int i) { return first + i < tokens ? base + std::size_t(first + i) * head_dim : nullptr; }, tiles + warp * 16 * tile_stride, wanted,
             [&](int i, int t, float score) {
               if (t < directions && first + i < tokens) scores[(std::size_t(h) * directions + t) * tokens + first + i] = score;
             });
}

__device__ __forceinline__ int child_at(const int* cum, int position) {
  int child = 0;
  while (cum[child + 1] <= position) ++child;
  return child;
}

__global__ void __launch_bounds__(root_threads) route_kernel(const float* scores, const std::int32_t* aside, const std::int32_t* teacher,
                                                             unsigned char* tags_global, int tokens, int leaves, Quant quant,
                                                             std::int32_t* perm, float* margin, int h0) {
  extern __shared__ unsigned char bytes[];
  const int h = h0 + blockIdx.x;
  unsigned char* tags = tags_global ? (tags_global + std::size_t(h) * tokens) : bytes;
  unsigned char* forced = teacher ? (bytes + (tokens + 15) / 16 * 16) : nullptr;
  __shared__ union {
    int histogram[8][256];
    int tally[32 * fanout];
  } counts;
  auto& histogram = counts.histogram;
  __shared__ int need[8], base[fanout], cum[fanout + 1];
  __shared__ unsigned cutoff[8];
  const int children = children_of(leaves), rest = tokens - leaves * leaf, bits = __ffs(children) - 1;
  fill_child_cum(leaves, children, cum);
  for (int r = threadIdx.x; r < tokens; r += blockDim.x) tags[r] = 0;
  __syncthreads();
  if (threadIdx.x < rest) tags[aside[h * 64 + threadIdx.x]] = set_aside;
  if (teacher)
    for (int p = threadIdx.x; p < tokens - rest; p += blockDim.x) forced[teacher[std::size_t(h) * tokens + p]] = child_at(cum, p);
  __syncthreads();
  const float* mine = scores + std::size_t(h) * directions * tokens;
  for (int depth = 0; depth < bits; ++depth) {
    const int nodes = 1 << depth, size = children >> depth;
    if (threadIdx.x < nodes) {
      const int start = threadIdx.x * size;
      need[threadIdx.x] = cum[start + size / 2] - cum[start];
      cutoff[threadIdx.x] = 0;
    }
    if (teacher)
      for (int r = threadIdx.x; r < tokens; r += blockDim.x)
        if (tags[r] != set_aside) tags[r] = (nodes - 1) + (forced[r] >> (bits - depth));
    __syncthreads();
    for (int pass = 3; pass >= 0; --pass) {
      for (int i = threadIdx.x; i < nodes * 256; i += blockDim.x) histogram[i / 256][i % 256] = 0;
      __syncthreads();
      for (int r = threadIdx.x; r < tokens; r += blockDim.x) {
        const int t = tags[r];
        if (t == set_aside) continue;
        const unsigned key = unsigned(make_key(mine[std::size_t(t) * tokens + r], r, quant, true));
        const int node = t - (nodes - 1);
        if (pass == 3 || (key >> (8 * (pass + 1))) == cutoff[node]) atomicAdd(&histogram[node][(key >> (8 * pass)) & 255], 1);
      }
      __syncthreads();
      if (threadIdx.x < nodes) {
        int digit = 0, seen = 0;
        while (seen + histogram[threadIdx.x][digit] < need[threadIdx.x]) seen += histogram[threadIdx.x][digit++];
        need[threadIdx.x] -= seen;
        cutoff[threadIdx.x] = (cutoff[threadIdx.x] << 8) | unsigned(digit);
      }
      __syncthreads();
    }
    for (int r = threadIdx.x; r < tokens; r += blockDim.x) {
      const int t = tags[r];
      if (t == set_aside) continue;
      const int node = t - (nodes - 1), start = node * size, mid = start + size / 2;
      const Key key = make_key(mine[std::size_t(t) * tokens + r], r, quant, true);
      const bool is_left = key <= Key(cutoff[node]);
      if (!teacher || is_left != (((forced[r] >> (bits - depth - 1)) & 1) == 0))
        note_margin(margin, (std::size_t(h) * tokens + r) * 2, key, Key(cutoff[node]), quant, true);
      tags[r] = size == 2 ? (finished | (is_left ? start : mid)) : (2 * t + (is_left ? 1 : 2));
    }
    __syncthreads();
  }
  deal_to_children(tokens, children, cum, tags, nullptr, counts.tally, base, perm + std::size_t(h) * tokens);
  if (threadIdx.x < rest) perm[std::size_t(h) * tokens + (tokens - rest) + threadIdx.x] = aside[h * 64 + threadIdx.x];
}

struct LevelLayout {
  std::size_t scratch, wanted, dirs, cum, ids, tag, forced, total;
  int rec_warps;
  bool direct_wanted;
};
__host__ __device__ constexpr LevelLayout level_layout(int rows, int max_children, bool has_teacher) {
  std::size_t padded = 1;
  while (padded < std::size_t(rows)) padded *= 2;
  const bool direct_wanted = (max_children > 2);
  const int score_warps = max_children == 2 ? 4 : tile_warps;

  const int rec_warps = max_children == 2 ? 1 : 4;
  LevelLayout l{};
  l.rec_warps = rec_warps;
  l.direct_wanted = direct_wanted;
  l.scratch = sizeof(Proxy);
  std::size_t region = l.scratch + rec_warps * sizeof(WarpScratch);
  const std::size_t score_bytes =
      std::size_t(direct_wanted ? score_warps : (score_warps + 1)) * 16 * tile_stride * sizeof(__half);
  region = region > score_bytes ? region : score_bytes;
  if (has_teacher || rows <= 512)
    region = region > padded * sizeof(Key) ? region : padded * sizeof(Key);
  std::size_t at = (region + 15) & ~std::size_t(15);
  if (direct_wanted) {
    l.wanted = at;
    l.dirs = at;
    at += 16 * tile_stride * sizeof(__half);
  } else {
    l.wanted = 0;
    l.dirs = at;
    at += (max_children - 1) * head_dim * sizeof(float);
  }
  const bool omit_ids = !has_teacher && rows > 4096;
  l.cum = at;
  l.ids = l.cum + std::size_t(max_children + 1) * sizeof(int);
  l.tag = l.ids + (omit_ids ? 0 : std::size_t(rows) * sizeof(int));
  l.forced = l.tag + rows;
  l.total = l.forced + (has_teacher ? rows : 0);
  return l;
}

static_assert(spark_max_node_rows % leaf == 0, "a node holds whole leaves");
static_assert(level_layout(spark_max_node_rows, fanout, false).total <= spark_smem_ceiling,
              "spark_max_node_rows overflows the per-block shared-memory opt-in ceiling");
static_assert(level_layout(max_node_rows, fanout, true).total <= spark_smem_ceiling,
              "max_node_rows overflows the per-block shared-memory opt-in ceiling");

template <int Threads>
__global__ void __launch_bounds__(Threads, Threads == tiny_level_threads ? 3 : 1) level_kernel(const __nv_bfloat16* kp, std::int32_t* perm, const std::int32_t* teacher,
                                                        float* scores, float* margin, int tokens, int leaves, int level,
                                                        int max_rows, int max_children, Quant quant, int h0) {
  const int h = h0 + blockIdx.y;
  int size = leaves, begin = 0;
  for (int k = 0; k < level; ++k) {
    const int digit = (blockIdx.x >> (4 * (level - 1 - k))) & 15;
    if (digit >= children_of(size)) return;
    int offset, child_size;
    child_of(size, digit, offset, child_size);
    begin += offset, size = child_size;
  }
  if (size < 2) return;
  const int n = size * leaf, children = children_of(size), active = tokens - tokens % leaf, bits = __ffs(children) - 1;
  int padded = 1;
  while (padded < n) padded *= 2;
  const bool is_approx = n > 1024;
  const bool omit_ids = !teacher && max_rows > 4096;
  extern __shared__ __align__(16) unsigned char raw[];
  const int threads = blockDim.x;
  const LevelLayout layout = level_layout(max_rows, max_children, teacher != nullptr);
  Proxy& p = *reinterpret_cast<Proxy*>(raw);
  Key* keys = reinterpret_cast<Key*>(raw);
  __half* wanted = reinterpret_cast<__half*>(raw + layout.wanted);
  __half* tiles = layout.direct_wanted ? reinterpret_cast<__half*>(raw) : (wanted + 16 * tile_stride);
  WarpScratch* scratch = reinterpret_cast<WarpScratch*>(raw + layout.scratch);
  float* dirs = reinterpret_cast<float*>(raw + layout.dirs);
  int* cum = reinterpret_cast<int*>(raw + layout.cum);
  int* ids = reinterpret_cast<int*>(raw + layout.ids);
  unsigned char* tag = raw + layout.tag;
  unsigned char* forced = teacher ? (raw + layout.forced) : nullptr;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = threads / 32;
  std::int32_t* node_rows = perm + std::size_t(h) * tokens + std::size_t(begin) * leaf;
  const std::int32_t* node_source = teacher ? teacher + std::size_t(h) * tokens + std::size_t(begin) * leaf : node_rows;
  const std::int32_t* ids_ro = omit_ids ? node_source : ids;
  if (omit_ids) {
    for (int i = threadIdx.x; i < n; i += threads) tag[i] = 0;
  } else {
    for (int i = threadIdx.x; i < n; i += threads) ids[i] = node_source[i], tag[i] = 0;
  }
  fill_child_cum(size, children, cum);
  __syncthreads();
  if (teacher) {
    for (int i = threadIdx.x; i < padded; i += threads) keys[i] = i < n ? (Key(ids[i]) << 8) | Key(child_at(cum, i)) : ~Key(0);
    sort_keys(keys, padded);
    for (int i = threadIdx.x; i < n; i += threads) ids[i] = int(keys[i] >> 8), forced[i] = (unsigned char)(keys[i] & 255);
    __syncthreads();
  }
  for (int j = warp; j < landmarks; j += warps) {
    const int start = j * n / landmarks, length = (j + 1) * n / landmarks - start;
    const uint2 v = *reinterpret_cast<const uint2*>(&kp[(std::size_t(h) * tokens + ids_ro[start + length / 2]) * head_dim + 4 * lane]);
    *reinterpret_cast<uint2*>(&p.centre[j][4 * lane]) = v;
    if (lane == 0) p.weight[0][j] = length;
  }
  __syncthreads();
  if (layout.direct_wanted) {
    for (int i = threadIdx.x; i < 16 * head_dim; i += threads)
      if (i / head_dim >= children - 1) wanted[(i / head_dim) * tile_stride + i % head_dim] = __float2half_rn(0.f);
    __syncthreads();
    build_directions<true>(p, scratch, cum, children, wanted, layout.rec_warps);
  } else {
    build_directions<false>(p, scratch, cum, children, dirs, layout.rec_warps);
    for (int i = threadIdx.x; i < 16 * head_dim; i += threads)
      wanted[(i / head_dim) * tile_stride + i % head_dim] = __float2half_rn(i / head_dim < children - 1 ? dirs[i] : 0.f);
    __syncthreads();
  }

  const bool local_scores = (!layout.direct_wanted && children == 2 && n <= 256);
  float* node_scores = local_scores ? reinterpret_cast<float*>(raw + 28672)
                                    : (scores + std::size_t(h) * directions * active + std::size_t(begin) * leaf * directions);
  const int scorers = min(warps, max_children == 2 ? 4 : tile_warps);
  for (int tile = warp; warp < scorers && tile * 16 < n; tile += scorers) {
    const int first = tile * 16;
    const __nv_bfloat16* base = kp + std::size_t(h) * tokens * head_dim;
    score_tile([&](int i) { return first + i < n ? base + std::size_t(ids_ro[first + i]) * head_dim : nullptr; }, tiles + warp * 16 * tile_stride, wanted,
               [&](int i, int t, float score) {
                 if (t < children - 1 && first + i < n) node_scores[std::size_t(t) * n + first + i] = score;
               });
  }
  __syncthreads();

  if (is_approx) {
    int* histogram = reinterpret_cast<int*>(raw);
    int* need = histogram + 8 * 256;
    unsigned* cutoff = reinterpret_cast<unsigned*>(need + 8);
    for (int depth = 0; depth < bits; ++depth) {
      const int nodes = 1 << depth, node_size = children >> depth;
      if (teacher)
        for (int i = threadIdx.x; i < n; i += threads) tag[i] = (nodes - 1) + (forced[i] >> (bits - depth));
      if (threadIdx.x < nodes) {
        const int start = threadIdx.x * node_size;
        need[threadIdx.x] = cum[start + node_size / 2] - cum[start];
        cutoff[threadIdx.x] = 0u;
      }
      __syncthreads();
      for (int pass = 3; pass >= 0; --pass) {
        for (int d = threadIdx.x; d < nodes * 256; d += threads) histogram[d] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += threads) {
          const int t = tag[i], node = t - (nodes - 1);
          const unsigned key = unsigned(make_key(node_scores[std::size_t(t) * n + i], ids_ro[i], quant, true));
          if (pass == 3 || (key >> (8 * (pass + 1))) == cutoff[node])
            atomicAdd(&histogram[node * 256 + ((key >> (8 * pass)) & 255)], 1);
        }
        __syncthreads();
        if (threadIdx.x < nodes) {
          int digit = 0, seen = 0;
          const int want = need[threadIdx.x];
          while (seen + histogram[threadIdx.x * 256 + digit] < want) seen += histogram[threadIdx.x * 256 + digit++];
          need[threadIdx.x] = want - seen;
          cutoff[threadIdx.x] = (cutoff[threadIdx.x] << 8) | unsigned(digit);
        }
        __syncthreads();
      }
      for (int i = threadIdx.x; i < n; i += threads) {
        const int t = tag[i], node = t - (nodes - 1), start = node * node_size, mid = start + node_size / 2;
        const Key cut = Key(cutoff[node]);
        const Key key = make_key(node_scores[std::size_t(t) * n + i], ids_ro[i], quant, true);
        const bool is_left = key <= cut;
        if (!teacher || is_left != (((forced[i] >> (bits - depth - 1)) & 1) == 0))
          note_margin(margin, (std::size_t(h) * tokens + ids_ro[i]) * 2 + 1, key, cut, quant, true);
        tag[i] = node_size == 2 ? (finished | (is_left ? start : mid)) : (2 * t + (is_left ? 1 : 2));
      }
      __syncthreads();
    }
  } else {
    for (int depth = 0; depth < bits; ++depth) {
      const int nodes = 1 << depth, node_size = children >> depth;
      if (teacher)
        for (int i = threadIdx.x; i < n; i += threads) tag[i] = (nodes - 1) + (forced[i] >> (bits - depth));
      __syncthreads();
      for (int i = threadIdx.x; i < padded; i += threads) {
        Key key = ~Key(0);
        if (i < n) {
          const int t = tag[i];
          key = (Key(t - (nodes - 1)) << group_shift) | make_key(node_scores[std::size_t(t) * n + i], ids[i], quant, false);
        }
        keys[i] = key;
      }
      sort_keys(keys, padded);
      for (int i = threadIdx.x; i < n; i += threads) {
        const int t = tag[i], node = t - (nodes - 1), start = node * node_size, mid = start + node_size / 2;
        const Key cut = keys[cum[mid] - 1];
        const Key key = (Key(node) << group_shift) | make_key(node_scores[std::size_t(t) * n + i], ids[i], quant, false);
        const bool is_left = key <= cut;
        if (!teacher || is_left != (((forced[i] >> (bits - depth - 1)) & 1) == 0))
          note_margin(margin, (std::size_t(h) * tokens + ids[i]) * 2 + 1, key, cut, quant, false);
        tag[i] = node_size == 2 ? (finished | (is_left ? start : mid)) : (2 * t + (is_left ? 1 : 2));
      }
      __syncthreads();
    }
  }
  int* deal_ids = ids;
  if (omit_ids) {
    deal_ids = reinterpret_cast<int*>(raw + 4096);
    for (int i = threadIdx.x; i < n; i += threads) deal_ids[i] = node_source[i];
    __syncthreads();
  }
  int* tally = reinterpret_cast<int*>(raw);
  deal_to_children(n, children, cum, tag, deal_ids, tally, tally + 32 * fanout, node_rows);
}

struct Carve {
  std::size_t factor, kp, norms, aside, directions, scores, tags, total;
};

Carve carve(int tokens, int heads) {
  Carve c{};
  std::size_t at = 0;
  const auto take = [&](std::size_t bytes) {
    const std::size_t offset = at;
    at += round_up(bytes, 256);
    return offset;
  };
  const std::size_t h = heads, n = tokens;
  c.factor = take(h * head_dim * head_dim * 2);
  c.kp = take(h * n * head_dim * 2);
  c.norms = take(h * n * 4);
  c.aside = take(h * 64 * 4);
  c.directions = take(h * directions * head_dim * 4);
  c.scores = take(h * directions * n * 4);
  c.tags = tokens > route_smem_max_tokens ? take(h * n) : 0;
  c.total = at;
  return c;
}

Quant quant_of(int tokens) {
  int id_bits = 1;
  while ((std::int64_t(1) << id_bits) < tokens) ++id_bits;
  if (id_bits > 30) throw std::runtime_error("reblock: " + std::to_string(tokens) + " video rows leave no score bits in the key");
  return {id_bits, int((std::int64_t(1) << (32 - id_bits)) - 1)};
}

void check_call(const Source& src, const Domain& domain) {
  if (domain.video_tokens < 17 * leaf) throw std::runtime_error("reblock: " + std::to_string(domain.video_tokens) + " video rows are fewer than the 17 blocks its root split needs");
  if (domain.heads < 1 || !domain.rows || !domain.samples) throw std::runtime_error("reblock: the domain has no heads or no row tables");
  if (src.input == Input::centred) throw std::runtime_error("reblock: the planner reads q and k as Spark does, not k with its mean removed");
}

void launch_level(const __nv_bfloat16* kp, std::int32_t* perm, const std::int32_t* teacher, float* scores, float* margin, int tokens,
                  int leaves, int level, const Level& shape, int h0, int g_heads, Quant quant, cudaStream_t stream) {
  const int rows = shape.max_leaves * leaf;
  const int limit = teacher ? max_node_rows : spark_max_node_rows;
  if (rows > limit) throw std::runtime_error("reblock: a node of " + std::to_string(rows) + " rows at level " + std::to_string(level) + " is over the " + std::to_string(limit) + " the planner sorts");
  const std::size_t bytes = level_layout(rows, shape.max_children, teacher != nullptr).total;
  const dim3 grid(1u << (4 * level), g_heads);
  if (rows > 512 && teacher) {
    ptx::configure_smem<level_kernel<big_level_threads>>(int(bytes));
    level_kernel<big_level_threads><<<grid, big_level_threads, bytes, stream>>>(kp, perm, teacher, scores, margin, tokens, leaves, level, rows, shape.max_children, quant, h0);
  } else if (rows <= 256 && shape.max_children == 2 && !teacher) {
    ptx::configure_smem<level_kernel<tiny_level_threads>>(int(bytes));
    level_kernel<tiny_level_threads><<<grid, tiny_level_threads, bytes, stream>>>(kp, perm, teacher, scores, margin, tokens, leaves, level, rows, shape.max_children, quant, h0);
  } else {
    ptx::configure_smem<level_kernel<small_level_threads>>(int(bytes));
    level_kernel<small_level_threads><<<grid, small_level_threads, bytes, stream>>>(kp, perm, teacher, scores, margin, tokens, leaves, level, rows, shape.max_children, quant, h0);
  }
  CUDA_CHECK(cudaGetLastError());
}

}

std::vector<std::int32_t> hilbert_samples(std::array<int, 3> grid) {
  const std::int64_t n = std::int64_t(grid[0]) * grid[1] * grid[2];
  const int count = int(n / leaf);
  int bits = 1;
  while ((std::int64_t(1) << bits) < *std::max_element(grid.begin(), grid.end())) ++bits;
  std::vector<std::int64_t> distance(n);
  for (std::int64_t i = 0; i < n; ++i)
    distance[i] = hilbert_distance({i / (std::int64_t(grid[1]) * grid[2]), (i / grid[2]) % grid[1], i % grid[2]}, bits);
  std::vector<std::int32_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) { return distance[a] < distance[b]; });
  std::vector<std::int32_t> samples(count);
  for (int c = 0; c < count; ++c)
    samples[c] = order[std::min<std::int64_t>(std::int64_t(std::floor((double(c) + 0.5) * double(n) / double(count))), n - 1)];
  return samples;
}

std::size_t reblock_bytes(int video_tokens, int heads) { return carve(video_tokens, heads).total; }

void fit_factor(const Source& src, const Domain& domain, __nv_bfloat16* factor, cudaStream_t stream) {
  check_call(src, domain);
  const std::size_t bytes = factor_smem_floats * sizeof(float);
  ptx::configure_smem<factor_kernel<false>>(int(bytes));
  factor_kernel<false><<<domain.heads, gram_threads, bytes, stream>>>(src, nullptr, domain, factor);
  CUDA_CHECK(cudaGetLastError());
}

template <bool chunked>
void run_reblock(const Source& src, const __nv_bfloat16* q_samples, const std::int8_t* k_int8, const float* k_scale,
                 const Domain& domain, const __nv_bfloat16* factor, void* scratch, std::int32_t* query_permutation,
                 std::int32_t* key_permutation, float* margin, const std::int32_t* teacher, cudaStream_t stream) {
  if constexpr (chunked) {
    if (domain.video_tokens < 17 * leaf) throw std::runtime_error("reblock_chunked: too few video rows");
  } else {
    check_call(src, domain);
  }
  const int tokens = domain.video_tokens, heads = domain.heads, leaves = tokens / leaf;
  const Carve c = carve(tokens, heads);
  unsigned char* base = static_cast<unsigned char*>(scratch);
  if (!factor) {
    __nv_bfloat16* dst_factor = reinterpret_cast<__nv_bfloat16*>(base + c.factor);
    if constexpr (chunked) {
      const std::size_t bytes = factor_smem_floats * sizeof(float);
      ptx::configure_smem<factor_kernel<true>>(int(bytes));
      factor_kernel<true><<<heads, gram_threads, bytes, stream>>>(Source{}, q_samples, domain, dst_factor);
      CUDA_CHECK(cudaGetLastError());
    } else {
      fit_factor(src, domain, dst_factor, stream);
    }
    factor = dst_factor;
  }
  __nv_bfloat16* kp = reinterpret_cast<__nv_bfloat16*>(base + c.kp);
  float* norms = reinterpret_cast<float*>(base + c.norms);
  std::int32_t* aside = reinterpret_cast<std::int32_t*>(base + c.aside);
  float* dirs = reinterpret_cast<float*>(base + c.directions);
  float* scores = reinterpret_cast<float*>(base + c.scores);
  const Quant quant = quant_of(tokens);

  const std::size_t project_bytes =
      project_tri_blocks * 16 * 16 * sizeof(__nv_bfloat16) + project_rows * (head_dim + project_pad) * sizeof(__nv_bfloat16);
  ptx::configure_smem<project_kernel<chunked>>(int(project_bytes));

  const std::size_t root_bytes = sizeof(Proxy) + record_warps * sizeof(WarpScratch) + 32 * sizeof(int);
  ptx::configure_smem<root_kernel>(int(root_bytes));

  const std::size_t score_bytes = (tile_warps + 1) * 16 * tile_stride * sizeof(__half);
  const bool route_global_tags = !teacher && tokens > route_smem_max_tokens;
  const std::size_t route_bytes = route_global_tags ? 0 : (teacher ? 2 : 1) * round_up(tokens, 16);
  unsigned char* route_tags = route_global_tags ? (base + c.tags) : nullptr;
  if (route_bytes > 0) ptx::configure_smem<route_kernel>(int(route_bytes));

  std::vector<Level> levels;
  walk(leaves, 0, levels);

  project_kernel<chunked><<<dim3(heads, div_up(tokens, project_rows * project_chunks)), project_threads, project_bytes, stream>>>(
      src, k_int8, k_scale, domain, factor, kp, norms, 0);
  CUDA_CHECK(cudaGetLastError());

  root_kernel<<<heads, root_threads, root_bytes, stream>>>(kp, norms, tokens, leaves, aside, dirs, 0);
  CUDA_CHECK(cudaGetLastError());

  root_score_kernel<<<dim3(div_up(tokens, 16 * tile_warps), heads), tile_warps * 32, score_bytes, stream>>>(
      kp, dirs, tokens, scores, 0);
  CUDA_CHECK(cudaGetLastError());

  route_kernel<<<heads, root_threads, route_bytes, stream>>>(
      scores, aside, teacher, route_tags, tokens, leaves, quant, key_permutation, margin, 0);
  CUDA_CHECK(cudaGetLastError());

  for (int level = 1; level < int(levels.size()); ++level)
    launch_level(kp, key_permutation, teacher, scores, margin, tokens, leaves, level, levels[level], 0, heads, quant, stream);
  if (query_permutation != key_permutation)
    CUDA_CHECK(cudaMemcpyAsync(query_permutation, key_permutation, std::size_t(heads) * tokens * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
}

void reblock_probed(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch, std::int32_t* query_permutation,
                    std::int32_t* key_permutation, float* margin, const std::int32_t* teacher, cudaStream_t stream) {
  run_reblock<false>(src, nullptr, nullptr, nullptr, domain, factor, scratch, query_permutation, key_permutation,
                     margin, teacher, stream);
}

void reblock(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch, std::int32_t* query_permutation,
             std::int32_t* key_permutation, cudaStream_t stream) {
  reblock_probed(src, domain, factor, scratch, query_permutation, key_permutation, nullptr, nullptr, stream);
}

void reblock_chunked(const __nv_bfloat16* q_samples, const std::int8_t* k_int8, const float* k_scale,
                     const Domain& domain, void* scratch, std::int32_t* key_permutation, cudaStream_t stream) {
  run_reblock<true>(Source{}, q_samples, k_int8, k_scale, domain, nullptr, scratch, key_permutation, key_permutation,
                    nullptr, nullptr, stream);
}

}
