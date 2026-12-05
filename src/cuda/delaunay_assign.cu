// Pixel assignment: which triangle covers each pixel, by rasterising the
// registry. Each live triangle writes its own id onto every pixel of its
// bounding box that the point-in-triangle test accepts; a pixel on a shared edge
// or vertex is accepted by several triangles and keeps the highest id.
//
// The whole canvas is rebuilt on every call. A triangle's pixels are found by
// walking its box, so the cost is the sum of the boxes (a small multiple of the
// canvas), with no per-pixel search and nothing to remember between calls.
#include "delaunay.cuh"
#include "triangle_detect.cuh"   // RawTriangle
#include "geometry_device.cuh"   // point_in_triangle
#include "phase_timer.cuh"
#include "cuda_check.cuh"

#include <cuda_runtime.h>

//: Threads per triangle. A typical triangle's box holds a few dozen pixels; the
//: few large ones (the hull's border) are walked in strides of this size.
static constexpr int RASTER_BLOCK = 64;

__global__
void rasterise_triangles_kernel(
    int32_t* __restrict__           t_grid,
    int W, int H,
    const RawTriangle* __restrict__ triangles,
    const uint8_t* __restrict__     dead,
    const int32_t* __restrict__     seed_xs,
    const int32_t* __restrict__     seed_ys,
    int n_slots)
{
    const int tid = blockIdx.x;
    if (tid >= n_slots || dead[tid]) return;

    const RawTriangle tri = triangles[tid];
    const float ax = (float)seed_xs[tri.orig_a], ay = (float)seed_ys[tri.orig_a];
    const float bx = (float)seed_xs[tri.orig_b], by = (float)seed_ys[tri.orig_b];
    const float cx = (float)seed_xs[tri.orig_c], cy = (float)seed_ys[tri.orig_c];

    const int x0 = max(0,     (int)floorf(fminf(ax, fminf(bx, cx))));
    const int x1 = min(W - 1, (int)ceilf (fmaxf(ax, fmaxf(bx, cx))));
    const int y0 = max(0,     (int)floorf(fminf(ay, fminf(by, cy))));
    const int y1 = min(H - 1, (int)ceilf (fmaxf(ay, fmaxf(by, cy))));
    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    if (bw <= 0 || bh <= 0) return;

    // Integer pixel convention, matching triangulation.cu and the NumPy
    // reference: pixel (x, y) IS the point (x, y), not its centre.
    for (int i = threadIdx.x; i < bw * bh; i += blockDim.x) {
        const int x = x0 + i % bw, y = y0 + i / bw;
        if (point_in_triangle((float)x, (float)y, ax, ay, bx, by, cx, cy))
            atomicMax(&t_grid[y * W + x], tid);
    }
}

void Delaunay::assign_pending_(float* asgn_ms)
{
    const int N = W_det_ * H_det_;

    PhaseTimer<2> timer(asgn_ms != nullptr);
    timer.mark(0);

    CUDA_CHECK(cudaMemset(d_t_grid_, SENTINEL_BYTE, (size_t)N * sizeof(int32_t)));
    const int n_slots = next_tid_host_;
    if (n_slots > 0) {
        rasterise_triangles_kernel<<<n_slots, RASTER_BLOCK>>>(
            d_t_grid_, W_det_, H_det_, static_cast<RawTriangle*>(d_raw_buf_),
            d_dead_, d_sx_, d_sy_, n_slots);
        CUDA_CHECK_LAST_ERROR();
    }

    timer.mark(1);
    if (asgn_ms) *asgn_ms = timer.elapsed_ms(0, 1);
}
