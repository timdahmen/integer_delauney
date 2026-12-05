// Materialising results: the triangle map and (H,W,3) grid finalise() and
// finalise_device() return, get_voronoi_grid(), and the plain getters that
// download the registry on demand (see download_registry_'s doc comment).
#include "delaunay.cuh"
#include "cub_scratch.cuh"
#include "triangle_detect.cuh"  // RawTriangle
#include "cuda_check.cuh"

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

// ---------------------------------------------------------------------------
// Lazy rebuilds of the derived structures
//
// The CSR is read only by the point queries and nearest_prior_distance, and
// the sorted ranks only by the two output builders, so a deferred round pays
// for neither until one is actually needed.
// ---------------------------------------------------------------------------

void Delaunay::ensure_csr_()
{
    if (!csr_dirty_) return;
    rebuild_csr_and_upload_();
    csr_dirty_ = false;
}

void Delaunay::ensure_sorted_rank_() const
{
    if (!sorted_rank_dirty_) return;
    rebuild_sorted_rank_();
    sorted_rank_dirty_ = false;
}

void Delaunay::ensure_host_sorted_rank_() const
{
    ensure_sorted_rank_();
    if (host_rank_valid_) return;
    h_sorted_rank_.resize(N_);
    if (N_ > 0)
        CUDA_CHECK(cudaMemcpy(h_sorted_rank_.data(), d_sorted_rank_,
                   (size_t)N_ * sizeof(int32_t), cudaMemcpyDeviceToHost));
    host_rank_valid_ = true;
}

// ---------------------------------------------------------------------------
// rebuild_sorted_rank_: internal (insertion) id -> batch (sorted x,y) id
//
// A radix sort of the seeds by (x, y), on the device. The packed key is
// x * H_det + y over the padded coordinates, which orders exactly like (x, y)
// because y < H_det; seeds are distinct, so the keys are too and the sort needs
// no tie-break.
// ---------------------------------------------------------------------------

__global__
void build_seed_sort_keys_kernel(const int32_t* __restrict__ sx, const int32_t* __restrict__ sy,
                                 int n, int H_det,
                                 uint64_t* __restrict__ keys, int32_t* __restrict__ idx)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = (uint64_t)sx[i] * (uint64_t)H_det + (uint64_t)sy[i];
    idx[i] = i;
}

//: order[r] is the insertion id of the r-th seed in sorted order. Writes the
//: inverse (rank of each insertion id) and the seeds and their values gathered
//: into sorted order, in image coordinates.
__global__
void scatter_sorted_seeds_kernel(const int32_t* __restrict__ order, int n, int P,
                                 const int32_t* __restrict__ sx, const int32_t* __restrict__ sy,
                                 const float* __restrict__ values,
                                 int32_t* __restrict__ rank,
                                 int32_t* __restrict__ out_x, int32_t* __restrict__ out_y,
                                 float* __restrict__ out_v)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const int id = order[r];
    rank[id] = r;
    out_x[r] = sx[id] - P;
    out_y[r] = sy[id] - P;
    if (values) out_v[r] = values[id];
}

void Delaunay::rebuild_sorted_rank_() const
{
    if (N_ == 0) return;
    build_seed_sort_keys_kernel<<<(N_ + 255) / 256, 256>>>(
        d_sx_, d_sy_, N_, H_det_, d_sort_key_in_, d_sort_idx_in_);
    CUDA_CHECK_LAST_ERROR();

    uint64_t* d_keys_out = static_cast<uint64_t*>(d_sort_alt_);
    cub_run(cub_seed_sort_, [&](void* t, size_t& b, int64_t n) {
        return cub::DeviceRadixSort::SortPairs(
            t, b, d_sort_key_in_, d_keys_out, d_sort_idx_in_, d_sort_idx_out_,
            (int)n, 0, seed_key_bits_);
    }, N_);

    scatter_sorted_seeds_kernel<<<(N_ + 255) / 256, 256>>>(
        d_sort_idx_out_, N_, P_, d_sx_, d_sy_, have_values_ ? d_values_ : nullptr,
        d_sorted_rank_, d_sorted_x_, d_sorted_y_, d_sorted_val_);
    CUDA_CHECK_LAST_ERROR();
}

void Delaunay::reserve_seed_sort_scratch_()
{
    uint64_t* d_keys_out = static_cast<uint64_t*>(d_sort_alt_);
    cub_reserve(cub_seed_sort_, [&](void* t, size_t& b, int64_t n) {
        return cub::DeviceRadixSort::SortPairs(
            t, b, d_sort_key_in_, d_keys_out, d_sort_idx_in_, d_sort_idx_out_,
            (int)n, 0, seed_key_bits_);
    }, max_seeds_);
}

void Delaunay::sorted_seeds_device(const int32_t** d_x, const int32_t** d_y,
                                   const float** d_v) const
{
    ensure_sorted_rank_();
    *d_x = d_sorted_x_;
    *d_y = d_sorted_y_;
    *d_v = d_sorted_val_;
}

int32_t Delaunay::translate_to_sorted_rank_(int32_t internal) const
{
    return (internal >= 0 && internal < (int32_t)h_sorted_rank_.size())
         ? h_sorted_rank_[internal] : internal;
}

// ---------------------------------------------------------------------------
// build_outputs_
// ---------------------------------------------------------------------------

void Delaunay::build_tri_map_(std::vector<TriangleEntry>& tri_map_out) const
{
    ensure_host_sorted_rank_();

    // Every caller of build_tri_map_ (build_outputs_, build_outputs_device_)
    // runs it right after compact_registry_(), so the registry is already
    // dense here -- no dead slots to skip. download_registry_ still returns
    // the dead flags alongside; unused below, since there is nothing to filter.
    std::vector<RawTriangle> tris;
    std::vector<uint8_t> dead;
    download_registry_(tris, dead);
    const int N_tri = (int)tris.size();

    tri_map_out.resize(N_tri);
    for (int tid = 0; tid < N_tri; ++tid) {
        const auto& t = tris[tid];
        // Canonical positions come back in image coordinates. A border triangle
        // lands outside [0,W)x[0,H) once shifted, which is correct and matches
        // the batch path: its circumcentre genuinely lies outside the image.
        tri_map_out[tid] = {t.x - P_, t.y - P_,
                            translate_to_sorted_rank_(t.orig_a),
                            translate_to_sorted_rank_(t.orig_b),
                            translate_to_sorted_rank_(t.orig_c)};
    }
}

void Delaunay::build_outputs_(std::vector<TriangleEntry>& tri_map_out,
                                         std::vector<int32_t>& tgrid_out) const
{
    build_tri_map_(tri_map_out);
    ensure_host_sorted_rank_();
    const int N     = W_ * H_;
    const int N_det = W_det_ * H_det_;

    std::vector<int32_t> h_t(N_det), h_grid(N_det * 2);
    CUDA_CHECK(cudaMemcpy(h_t.data(),    d_t_grid_, N_det     * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grid.data(), d_grid_,   N_det * 2 * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Crop the padded canvas back to the image.
    tgrid_out.resize(N * 3);
    for (int y = 0; y < H_; ++y) {
        const int src_row = (y + P_) * W_det_ + P_;
        const int dst_row = y * W_;
        for (int x = 0; x < W_; ++x) {
            const int s = src_row + x, d = dst_row + x;
            tgrid_out[d*3]   = translate_to_sorted_rank_(h_grid[s*2]);
            tgrid_out[d*3+1] = h_grid[s*2+1];
            tgrid_out[d*3+2] = h_t[s];
        }
    }
}

//: The device counterpart of build_outputs_()'s crop loop: one thread per
//: image pixel, reading the padded d_grid_/d_t_grid_ exactly as the host loop
//: does and writing straight into the three finalise_device() buffers instead
//: of a host vector. Also bakes in the outside-hull substitution
//: (NO_TRIANGLE -> 0) at the pixel that needs it, since the mask is already
//: known there and a host-side consumer would otherwise redo it in NumPy.
__global__
void crop_pixel_arrays_kernel(const int32_t* __restrict__ grid,
                              const int32_t* __restrict__ t_grid,
                              const int32_t* __restrict__ sorted_rank,
                              int sorted_rank_size,
                              int W, int H, int P, int W_det,
                              int32_t* __restrict__ pixel_tids_out,
                              int32_t* __restrict__ pixel_seed_ids_out,
                              uint8_t* __restrict__ outside_mask_out)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const int s = (y + P) * W_det + P + x;
    const int d = y * W + x;

    const int32_t seed_id = grid[s * 2];
    pixel_seed_ids_out[d] = (seed_id >= 0 && seed_id < sorted_rank_size)
                           ? sorted_rank[seed_id] : seed_id;

    const int32_t tid = t_grid[s];
    const bool outside = (tid == NO_TRIANGLE);
    outside_mask_out[d] = outside ? 1 : 0;
    pixel_tids_out[d]   = outside ? 0 : tid;
}

//: One thread per live triangle, translating its vertex ids through
//: sorted_rank exactly as crop_pixel_arrays_kernel does for seed ids --
//: build_tri_map_'s per-triangle loop, on the device. Only called after
//: compact_registry_(), so tid in [0, n_tri) is already dense.
__global__
void build_triangle_verts_kernel(const RawTriangle* __restrict__ registry, int n_tri,
                                 const int32_t* __restrict__ sorted_rank,
                                 int sorted_rank_size,
                                 int32_t* __restrict__ verts_out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tri) return;
    const RawTriangle& r = registry[tid];
    auto translate = [&](int32_t id) -> int32_t {
        return (id >= 0 && id < sorted_rank_size) ? sorted_rank[id] : id;
    };
    verts_out[tid * 3]     = translate(r.orig_a);
    verts_out[tid * 3 + 1] = translate(r.orig_b);
    verts_out[tid * 3 + 2] = translate(r.orig_c);
}

void Delaunay::build_outputs_device_() const
{
    ensure_sorted_rank_();

    dim3 block(16, 16);
    dim3 grid_dim((W_ + 15) / 16, (H_ + 15) / 16);
    crop_pixel_arrays_kernel<<<grid_dim, block>>>(
        d_grid_, d_t_grid_, d_sorted_rank_, N_,
        W_, H_, P_, W_det_,
        d_pixel_tids_, d_pixel_seed_ids_, d_outside_mask_);
    CUDA_CHECK_LAST_ERROR();

    if (n_live_ > 0) {
        build_triangle_verts_kernel<<<(n_live_ + 255) / 256, 256>>>(
            static_cast<RawTriangle*>(d_raw_buf_), n_live_,
            d_sorted_rank_, N_, d_triangle_verts_);
        // No sync here by design -- see the device-handoff plan's "stream
        // discipline" note: both extensions share the implicit default
        // stream, so a later kernel reading these buffers is guaranteed to
        // see this one's output without one. cudaGetLastError still catches
        // a launch-config failure immediately, without forcing a wait for
        // the copy to finish.
        CUDA_CHECK_LAST_ERROR();
    }
}

// ---------------------------------------------------------------------------
// get_voronoi_grid
// ---------------------------------------------------------------------------

void Delaunay::get_voronoi_grid(std::vector<int32_t>& out) const
{
    ensure_host_sorted_rank_();
    const int N     = W_ * H_;
    const int N_det = W_det_ * H_det_;
    out.resize(N * 2);
    std::vector<int32_t> h_grid(N_det * 2);
    CUDA_CHECK(cudaMemcpy(h_grid.data(), d_grid_, N_det * 2 * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Same insertion->sorted id translation as build_outputs_, cropping the
    // padded canvas back to the image.
    for (int y = 0; y < H_; ++y) {
        const int src_row = (y + P_) * W_det_ + P_;
        const int dst_row = y * W_;
        for (int x = 0; x < W_; ++x) {
            const int s = src_row + x, d = dst_row + x;
            out[d*2]   = translate_to_sorted_rank_(h_grid[s*2]);
            out[d*2+1] = h_grid[s*2+1];
        }
    }
}

// ---------------------------------------------------------------------------
// get_triangles: topology without touching the raster
// ---------------------------------------------------------------------------

void Delaunay::get_triangles(std::vector<TriangleEntry>& out) const
{
    // Downloaded on demand: the registry lives on the device (see
    // download_registry_'s doc comment).
    std::vector<RawTriangle> tris;
    std::vector<uint8_t> dead;
    download_registry_(tris, dead);
    const int slots = (int)tris.size();

    out.clear();
    out.reserve(n_live_);
    for (int tid = 0; tid < slots; ++tid) {
        if (dead[tid]) continue;
        const auto& t = tris[tid];
        // Insertion-order ids, deliberately untranslated -- see the header.
        // Canonical position in image coordinates, as build_outputs_ reports it.
        out.push_back({t.x - P_, t.y - P_, t.orig_a, t.orig_b, t.orig_c});
    }
}

void Delaunay::get_seeds(std::vector<int32_t>& out) const
{
    // Downloaded: the registry lives on the device. A cold path -- refinement's
    // read-back and debugging.
    std::vector<int32_t> sx(N_), sy(N_);
    if (N_ > 0) {
        CUDA_CHECK(cudaMemcpy(sx.data(), d_sx_, (size_t)N_ * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sy.data(), d_sy_, (size_t)N_ * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    out.resize((size_t)N_ * 2);
    for (int i = 0; i < N_; ++i) {
        out[(size_t)i * 2]     = sx[i] - P_;
        out[(size_t)i * 2 + 1] = sy[i] - P_;
    }
}

void Delaunay::get_values(std::vector<float>& out) const
{
    out.clear();
    if (!have_values_ || N_ == 0) return;
    out.resize(N_);
    CUDA_CHECK(cudaMemcpy(out.data(), d_values_, (size_t)N_ * sizeof(float),
               cudaMemcpyDeviceToHost));
}

__global__
void read_seeds_kernel(const int32_t* __restrict__ sx, const int32_t* __restrict__ sy,
                       const float* __restrict__ values, int first, int count, int P,
                       int32_t* __restrict__ out_x, int32_t* __restrict__ out_y,
                       float* __restrict__ out_v)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out_x[i] = sx[first + i] - P;
    out_y[i] = sy[first + i] - P;
    if (out_v) out_v[i] = values[first + i];
}

void Delaunay::read_seeds_device(int first, int count, int32_t* d_x, int32_t* d_y,
                                 float* d_v) const
{
    if (first < 0 || count < 0 || first + count > N_)
        throw std::invalid_argument("read_seeds_device: range outside the inserted seeds");
    if (d_v && !have_values_)
        throw std::logic_error("read_seeds_device: the mesh holds no values");
    if (count == 0) return;
    read_seeds_kernel<<<(count + 255) / 256, 256>>>(
        d_sx_, d_sy_, d_values_, first, count, P_, d_x, d_y, d_v);
    CUDA_CHECK_LAST_ERROR();
}
