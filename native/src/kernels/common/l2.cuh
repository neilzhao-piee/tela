#pragma once

#include <cuda_runtime.h>

#include <cstdint>

// Requires CUDA 13.4+ ptxas (13.1 left cache_hint operands uninitialized on some fills).
#ifndef TELA_L2_HINTS
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define TELA_L2_HINTS 1
#else
#define TELA_L2_HINTS 0
#endif
#endif

namespace h3::l2 {

enum class Evict : std::uint8_t {
  first,
  last,
};

template <Evict E>
inline constexpr bool k_hinted = (TELA_L2_HINTS != 0);

template <Evict E>
__device__ __forceinline__ std::uint64_t policy() {
  unsigned long long pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (k_hinted<E>) {
    if constexpr (E == Evict::first) {
      asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else if constexpr (E == Evict::last) {
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    }
  }
#endif
  return static_cast<std::uint64_t>(pol);
}

template <Evict E>
__device__ __forceinline__ uint4 ld_stream(const void* ptr, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(p));
  } else {
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
  }
  return r;
#else
  (void)pol;
  return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_cached(const void* ptr, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(p));
  } else {
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
  }
  return r;
#else
  (void)pol;
  return __ldg(static_cast<const uint4*>(ptr));
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_cached_rw(const void* ptr, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(p)
                 : "memory");
  } else {
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
  }
  return r;
#else
  (void)pol;
  return *static_cast<const uint4*>(ptr);
#endif
}

template <Evict E>
__device__ __forceinline__ uint4 ld_rw(const void* ptr, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(p)
                 : "memory");
  } else {
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
  }
  return r;
#else
  (void)pol;
  return *static_cast<const uint4*>(ptr);
#endif
}

template <Evict E>
__device__ __forceinline__ void st16(void* ptr, uint4 v, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p)
                 : "memory");
  } else {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
  }
#else
  (void)pol;
  *static_cast<uint4*>(ptr) = v;
#endif
}

template <Evict E>
__device__ __forceinline__ void st8(void* ptr, uint2 v, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(p)
                 : "memory");
  } else {
    asm volatile("st.global.v2.b32 [%0], {%1,%2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y)
                 : "memory");
  }
#else
  (void)pol;
  *static_cast<uint2*>(ptr) = v;
#endif
}

__device__ __forceinline__ void cp_async16(std::uint32_t dst, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem));
#else
  const uint4 v = *static_cast<const uint4*>(gmem);
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

template <Evict E>
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, std::uint64_t pol) {
  const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const auto p = static_cast<unsigned long long>(pol);
  if constexpr (k_hinted<E>) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(gmem), "l"(p)
                 : "memory");
  } else {
    cp_async16(dst, gmem);
  }
#else
  (void)pol;
  *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}

}
