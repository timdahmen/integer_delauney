// Temp storage for CUB's two-call protocol, owned by the Delaunay object and
// sized once at construction. Each call site holds its own CubTemp; none is
// allocated while a frame runs.
#pragma once

#include "cuda_check.cuh"
#include "delaunay.cuh"   // CubTemp

#include <cstddef>
#include <cstdint>

// op(void* temp, size_t& bytes, int64_t n) issues one CUB call. Called with
// temp == nullptr it only reports the bytes needed for n items.
template <class Op>
void cub_reserve(CubTemp& t, Op&& op, int64_t max_n)
{
    size_t bytes = 0;
    CUDA_CHECK(op(nullptr, bytes, max_n));
    CUDA_CHECK(cudaMalloc(&t.ptr, bytes ? bytes : 1));
    t.bytes = bytes;
}

template <class Op>
void cub_run(CubTemp& t, Op&& op, int64_t n)
{
    size_t bytes = t.bytes;
    CUDA_CHECK(op(t.ptr, bytes, n));
}

inline void cub_free(CubTemp& t) noexcept
{
    CUDA_CHECK_NOTHROW(cudaFree(t.ptr));
    t.ptr = nullptr;
    t.bytes = 0;
}
