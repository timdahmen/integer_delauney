// CUDA implementation of Delaunay: construction, buffer lifetime, and the
// insert/finalise orchestration. Everything each stage actually does lives
// beside its own kernels -- delaunay_voronoi.cu (seed write + BFS),
// delaunay_topology.cu (detect/dedup/registry/CSR), delaunay_assign.cu
// (pixel assignment + its masks), delaunay_scalar_field.cu (edge scores and
// midpoint selection) and delaunay_query.cu (locate/in_circumsphere) -- this
// file is the spine that calls them in the right order.
//
// The work splits into topology (cheap, scoped to the changed region) and pixel
// assignment (expensive, and the only stage whose dirty region saturates once a
// batch is large and scattered). They are separate calls so that a caller
// inserting repeatedly pays assignment once rather than per insert:
//
//   insert_deferred(batch)  ->  topology only, changes accumulate
//   finalise()              ->  one assignment pass + outputs
//   insert(batch)            ->  the two together, unchanged behaviour
//
// insert_deferred(batch):
//   1. Write new seeds into d_grid_ at distance 0.
//   2. BFS until convergence; d_changed_ collects every cell that moved, and is
//      OR-ed into d_dirty_accum_, the union awaiting assignment.
//   3. First insert -> full topology (detect over the whole grid).
//      Subsequent inserts -> partial topology:
//        a. Dilate d_changed_ by 2 px -> border mask (re-detect here).
//        b. Flag triangles whose canonical pixel is in border, by sampling the
//           mask on the device at those positions.
//        c. Re-detect in border, merge new triplets, compact the registry.
//        d. Remap d_t_grid_ through old->new; deleted triangles leave
//           NO_TRIANGLE.
//
// finalise():
//   5. Build the reassign mask from d_dirty_accum_: per-pixel radius
//      R = min(sqrt(dist)+SLACK, CAP) via a tile prefilter, plus every pixel
//      left at NO_TRIANGLE by the remap.
//   6. Assign, masked or full according to how much of the image is dirty.
//   7. Materialise tri_map and the (H,W,3) grid.

#include "delaunay.cuh"
#include "cub_scratch.cuh"
#include "triangle_detect.cuh"

#include "cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

// Defined in delaunay_voronoi.cu and delaunay_assign.cu respectively;
// apply_batch_ below is their only caller in this file.
__global__ void write_seeds_kernel(int32_t* grid, int32_t* changed_mask, int W,
                                   const int32_t* xs, const int32_t* ys,
                                   int32_t base_id, int k);
__global__ void or_mask_kernel(const int32_t* __restrict__ src,
                               int32_t* __restrict__ dst, int N);

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

Delaunay::Delaunay(int width, int height, int max_seeds,
                                         int border_padding)
    : W_(width), H_(height), N_(0), max_seeds_(max_seeds), pending_(false),
      n_live_(0), next_tid_host_(0), csr_dirty_(true), sorted_rank_dirty_(true),
      edges_dirty_(true), n_edges_(0), have_values_(false), generation_(0)
{
    if (width <= 0 || height <= 0 || max_seeds <= 0)
        throw std::invalid_argument("dimensions and max_seeds must be positive");

    // Fixed default rather than a density estimate; see the header and
    // BORDER_PADDING_BOUND.md.
    P_ = border_padding >= 0 ? border_padding : DEFAULT_BORDER_PADDING;
    W_det_ = W_ + 2 * P_;
    H_det_ = H_ + 2 * P_;

    const int N = W_det_ * H_det_;
    seed_key_bits_ = 1;
    while ((uint64_t(1) << seed_key_bits_) < uint64_t(N)) ++seed_key_bits_;
    tiles_x_ = (W_det_ + MASK_TILE - 1) / MASK_TILE;
    tiles_y_ = (H_det_ + MASK_TILE - 1) / MASK_TILE;
    // 3x resolution per axis: see d_centroid_index_'s doc comment.
    centroid_index_w_ = 3 * W_det_ - 2;
    centroid_index_h_ = 3 * H_det_ - 2;

    // Every member pointer above defaults to nullptr, so on a mid-construction
    // failure free_device_buffers_() can safely free whichever of these
    // succeeded before the one that threw -- cudaFree(nullptr) is a no-op.
    try {
        CUDA_CHECK(cudaMalloc(&d_grid_,         (size_t)N * 2          * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tmp_,          (size_t)N * 2          * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_changed_,      (size_t)N              * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sx_,           (size_t)max_seeds      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sy_,           (size_t)max_seeds      * sizeof(int32_t)));
        // This buffer serves two purposes and must satisfy both bounds. Detection
        // writes at most two triangles per 2x2 block over (W-1)*(H-1) blocks -- the
        // same exact bound the batch path uses. It then also holds the
        // deduplicated triangle list, under 2n for n seeds by planarity, which
        // only exceeds the detection bound on a canvas smaller than the seed
        // budget.
        CUDA_CHECK(cudaMalloc(&d_raw_buf_, (size_t)max_seeds * 4 * sizeof(RawTriangle)));
        CUDA_CHECK(cudaMalloc(&d_raw_buf_compact_, (size_t)max_seeds * 4 * sizeof(RawTriangle)));
        CUDA_CHECK(cudaMalloc(&d_detect_buf_,
                   max_raw_triangles(W_det_, H_det_) * sizeof(RawTriangle)));
        CUDA_CHECK(cudaMalloc(&d_stale_tids_,   (size_t)max_seeds * 4  * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_centroid_index_,
                   (size_t)centroid_index_w_ * centroid_index_h_ * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_new_rank_,
                   max_raw_triangles(W_det_, H_det_) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_t_grid_,       (size_t)N              * sizeof(int32_t)));
        // Sized on the unpadded image, unlike the buffers above: these are the
        // finalise_device() outputs, addressed in image space by the crop kernel.
        CUDA_CHECK(cudaMalloc(&d_sorted_rank_,     (size_t)max_seeds       * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pixel_tids_,      (size_t)W_ * H_         * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pixel_seed_ids_,  (size_t)W_ * H_         * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_outside_mask_,    (size_t)W_ * H_         * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_triangle_verts_,  (size_t)max_seeds * 4 * 3 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_csr_ptr_,      (size_t)(max_seeds + 1)* sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_csr_idx_,      (size_t)max_seeds * 12 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_csr_pair_seed_,(size_t)max_seeds * 12 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_updated_flag_, 1                      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mask_,         (size_t)N              * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_dirty_accum_,  (size_t)N              * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tile_dirty_,
                   (size_t)tiles_x_ * tiles_y_ * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_count_,        1                      * sizeof(int32_t)));
        // A planar triangulation of n points has under 2n triangles; the detection
        // buffer is sized the same way the CSR is, so match that bound.
        CUDA_CHECK(cudaMalloc(&d_stale_,        (size_t)max_seeds * 4  * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_dead_,         (size_t)max_seeds * 4  * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_values_,       (size_t)max_seeds      * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_score_keys_,   (size_t)max_seeds * 12 * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_tri_count_,    1                      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seed_stage_,   (size_t)max_seeds * 3  * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_remap_,        (size_t)max_seeds * 4  * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_edge_out_,     (size_t)max_seeds * 24 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_scores_,       (size_t)max_seeds * 12 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mid_keys_,     (size_t)max_seeds      * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_mid_count_,    1                      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_prior_dist_,   (size_t)max_seeds      * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sort_alt_,     (size_t)max_seeds * 12 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_query_t_,      (size_t)max_seeds      * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_query_mask_,   (size_t)max_seeds      * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_query_tid_,    (size_t)max_seeds      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_num_sel_,      1                      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_occ_,          (size_t)W_ * H_        * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_error_,        1                      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_x_,     (size_t)max_seeds      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_y_,     (size_t)max_seeds      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_val_,   (size_t)max_seeds      * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sort_key_in_,  (size_t)max_seeds      * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_sort_idx_in_,  (size_t)max_seeds      * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sort_idx_out_, (size_t)max_seeds      * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_occ_, 0,        (size_t)W_ * H_        * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_dead_, 0,       (size_t)max_seeds * 4  * sizeof(uint8_t)));
        // Three edge keys per triangle, over the same triangle bound as d_stale_.
        CUDA_CHECK(cudaMalloc(&d_edge_keys_,    (size_t)max_seeds * 4 * 3 * sizeof(int64_t)));

        CUDA_CHECK(cudaMemset(d_grid_,   SENTINEL_BYTE, (size_t)N * 2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_t_grid_, SENTINEL_BYTE, (size_t)N     * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_changed_,  0, (size_t)N     * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_dirty_accum_, 0, (size_t)N  * sizeof(int32_t)));
        // SENTINEL_BYTE (all bits set) is NO_TRIANGLE (-1) read back as int32_t,
        // same trick d_t_grid_ above relies on.
        CUDA_CHECK(cudaMemset(d_centroid_index_, SENTINEL_BYTE,
                   (size_t)centroid_index_w_ * centroid_index_h_ * sizeof(int32_t)));
        reserve_field_scratch_();
        reserve_topology_scratch_();
        reserve_seed_sort_scratch_();
    } catch (...) {
        free_device_buffers_();
        throw;
    }
}

Delaunay::~Delaunay()
{
    free_device_buffers_();
}

void Delaunay::reset()
{
    const int N = W_det_ * H_det_;

    // d_grid_/d_t_grid_/d_dirty_accum_: same memsets the constructor applies,
    // over the same buffers -- no cudaMalloc, so this is the
    // allocation-free half of construction.
    CUDA_CHECK(cudaMemset(d_grid_,   SENTINEL_BYTE, (size_t)N * 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_t_grid_, SENTINEL_BYTE, (size_t)N     * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_dirty_accum_, 0, (size_t)N  * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_centroid_index_, SENTINEL_BYTE,
               (size_t)centroid_index_w_ * centroid_index_h_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_occ_, 0, (size_t)W_ * H_ * sizeof(int32_t)));

    // d_changed_ and d_dead_ are not cleared here (unlike the constructor):
    // both are unconditionally overwritten before being read by the insert
    // that must follow a reset() before anything reads them.
    N_ = 0;
    pending_ = false;
    n_live_ = 0;
    next_tid_host_ = 0;
    csr_dirty_ = true;
    sorted_rank_dirty_ = true;
    edges_dirty_ = true;
    n_edges_ = 0;
    have_values_ = false;
    ++generation_;

    host_rank_valid_ = false;
    h_sorted_rank_.clear();
}

void Delaunay::free_device_buffers_() noexcept
{
    CUDA_CHECK_NOTHROW(cudaFree(d_grid_));    CUDA_CHECK_NOTHROW(cudaFree(d_tmp_));      CUDA_CHECK_NOTHROW(cudaFree(d_changed_));
    CUDA_CHECK_NOTHROW(cudaFree(d_sx_));      CUDA_CHECK_NOTHROW(cudaFree(d_sy_));        CUDA_CHECK_NOTHROW(cudaFree(d_raw_buf_));
    CUDA_CHECK_NOTHROW(cudaFree(d_raw_buf_compact_));
    CUDA_CHECK_NOTHROW(cudaFree(d_detect_buf_));
    CUDA_CHECK_NOTHROW(cudaFree(d_stale_tids_));
    CUDA_CHECK_NOTHROW(cudaFree(d_centroid_index_)); CUDA_CHECK_NOTHROW(cudaFree(d_new_rank_));
    CUDA_CHECK_NOTHROW(cudaFree(d_t_grid_));  CUDA_CHECK_NOTHROW(cudaFree(d_csr_ptr_));  CUDA_CHECK_NOTHROW(cudaFree(d_csr_idx_));
    CUDA_CHECK_NOTHROW(cudaFree(d_csr_pair_seed_));
    CUDA_CHECK_NOTHROW(cudaFree(d_sorted_rank_));    CUDA_CHECK_NOTHROW(cudaFree(d_pixel_tids_));
    CUDA_CHECK_NOTHROW(cudaFree(d_pixel_seed_ids_)); CUDA_CHECK_NOTHROW(cudaFree(d_outside_mask_));
    CUDA_CHECK_NOTHROW(cudaFree(d_triangle_verts_));
    CUDA_CHECK_NOTHROW(cudaFree(d_edge_keys_));
    CUDA_CHECK_NOTHROW(cudaFree(d_dead_));
    CUDA_CHECK_NOTHROW(cudaFree(d_values_));   CUDA_CHECK_NOTHROW(cudaFree(d_scores_));  CUDA_CHECK_NOTHROW(cudaFree(d_score_keys_));
    CUDA_CHECK_NOTHROW(cudaFree(d_mid_keys_)); CUDA_CHECK_NOTHROW(cudaFree(d_mid_count_));
    CUDA_CHECK_NOTHROW(cudaFree(d_prior_dist_));
    CUDA_CHECK_NOTHROW(cudaFree(d_sort_alt_)); CUDA_CHECK_NOTHROW(cudaFree(d_num_sel_));
    CUDA_CHECK_NOTHROW(cudaFree(d_occ_)); CUDA_CHECK_NOTHROW(cudaFree(d_error_));
    CUDA_CHECK_NOTHROW(cudaFree(d_sorted_x_)); CUDA_CHECK_NOTHROW(cudaFree(d_sorted_y_));
    CUDA_CHECK_NOTHROW(cudaFree(d_sorted_val_)); CUDA_CHECK_NOTHROW(cudaFree(d_sort_key_in_));
    CUDA_CHECK_NOTHROW(cudaFree(d_sort_idx_in_)); CUDA_CHECK_NOTHROW(cudaFree(d_sort_idx_out_));
    CUDA_CHECK_NOTHROW(cudaFree(d_query_t_)); CUDA_CHECK_NOTHROW(cudaFree(d_query_mask_)); CUDA_CHECK_NOTHROW(cudaFree(d_query_tid_));
    for (CubTemp* t : {&cub_edge_sort_, &cub_edge_unique_, &cub_score_sort_, &cub_mid_sort_,
                       &cub_mid_unique_, &cub_stale_select_, &cub_remap_scan_, &cub_csr_sort_,
                       &cub_raw_sort_, &cub_raw_unique_, &cub_new_scan_, &cub_mask_sum_,
                       &cub_seed_sort_})
        cub_free(*t);
    CUDA_CHECK_NOTHROW(cudaFree(d_updated_flag_)); CUDA_CHECK_NOTHROW(cudaFree(d_mask_));
    CUDA_CHECK_NOTHROW(cudaFree(d_dirty_accum_));  CUDA_CHECK_NOTHROW(cudaFree(d_tile_dirty_)); CUDA_CHECK_NOTHROW(cudaFree(d_count_));
    CUDA_CHECK_NOTHROW(cudaFree(d_stale_));
    CUDA_CHECK_NOTHROW(cudaFree(d_tri_count_));  CUDA_CHECK_NOTHROW(cudaFree(d_seed_stage_));
    CUDA_CHECK_NOTHROW(cudaFree(d_remap_));      CUDA_CHECK_NOTHROW(cudaFree(d_edge_out_));

    d_grid_ = d_tmp_ = d_changed_ = d_sx_ = d_sy_ = nullptr;
    d_raw_buf_ = d_raw_buf_compact_ = d_detect_buf_ = d_edge_keys_ = nullptr;
    d_stale_tids_ = d_centroid_index_ = d_new_rank_ = nullptr;
    d_t_grid_ = d_csr_ptr_ = d_csr_idx_ = d_csr_pair_seed_ = nullptr;
    d_sorted_rank_ = d_pixel_tids_ = d_pixel_seed_ids_ = nullptr;
    d_outside_mask_ = nullptr;
    d_triangle_verts_ = nullptr;
    d_dead_ = nullptr;
    d_values_ = nullptr;
    d_scores_ = nullptr;
    d_sort_alt_ = nullptr;
    d_num_sel_ = nullptr;
    d_query_t_ = nullptr; d_query_mask_ = nullptr; d_query_tid_ = nullptr;
    d_score_keys_ = nullptr;
    d_mid_keys_ = nullptr;
    d_mid_count_ = d_updated_flag_ = d_mask_ = nullptr;
    d_dirty_accum_ = d_tile_dirty_ = d_count_ = nullptr;
    d_stale_ = nullptr;
    d_tri_count_ = d_seed_stage_ = d_remap_ = d_edge_out_ = nullptr;
    d_occ_ = d_error_ = d_sorted_x_ = d_sorted_y_ = d_sort_idx_in_ = d_sort_idx_out_ = nullptr;
    d_sorted_val_ = nullptr;
    d_sort_key_in_ = nullptr;
}

// ---------------------------------------------------------------------------
// insert
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Seed validation and registration kernels
//
// A batch is validated on the device against d_occ_, a per-pixel record of
// which pixels hold a seed. Each batch member claims its pixel with a
// compare-and-swap from 0 to -1: failing means the pixel holds a seed already
// (> 0) or another member of this batch claimed it first (-1). A rejected batch
// has its claims released, so the mesh is exactly as it was before the call.
// ---------------------------------------------------------------------------

static constexpr int32_t SEED_ERR_BOUNDS    = 1;
static constexpr int32_t SEED_ERR_EXISTS    = 2;
static constexpr int32_t SEED_ERR_IN_BATCH  = 4;

__global__
void claim_seeds_kernel(const int32_t* __restrict__ xs, const int32_t* __restrict__ ys,
                        int k, int W, int H,
                        int32_t* __restrict__ occ, int32_t* __restrict__ error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int x = xs[i], y = ys[i];
    if (x < 0 || x >= W || y < 0 || y >= H) { atomicOr(error, SEED_ERR_BOUNDS); return; }
    const int32_t old = atomicCAS(&occ[(size_t)y * W + x], 0, -1);
    if (old > 0)       atomicOr(error, SEED_ERR_EXISTS);
    else if (old < 0)  atomicOr(error, SEED_ERR_IN_BATCH);
}

__global__
void release_claims_kernel(const int32_t* __restrict__ xs, const int32_t* __restrict__ ys,
                           int k, int W, int H, int32_t* __restrict__ occ)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int x = xs[i], y = ys[i];
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    atomicCAS(&occ[(size_t)y * W + x], -1, 0);
}

//: Moves a validated batch into the registry: positions shifted onto the padded
//: canvas, the values, and the occupancy record of each seed's insertion id.
__global__
void register_seeds_kernel(const int32_t* __restrict__ xs, const int32_t* __restrict__ ys,
                           const float* __restrict__ values, int k, int base, int P, int W,
                           int32_t* __restrict__ sx, int32_t* __restrict__ sy,
                           float* __restrict__ out_values, int32_t* __restrict__ occ)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const int x = xs[i], y = ys[i];
    sx[base + i] = x + P;
    sy[base + i] = y + P;
    if (values) out_values[base + i] = values[i];
    occ[(size_t)y * W + x] = base + i + 1;
}

void Delaunay::apply_batch_(
    const int32_t* d_xs, const int32_t* d_ys, const float* d_values, int k,
    float* bfs_ms_out, int* iters_out)
{
    if (N_ + k > max_seeds_)
        throw std::invalid_argument("insert would exceed max_seeds capacity");

    // Claim pixels and read the verdict. The read is the one synchronisation
    // this validation costs; it must precede any mutation so a rejected batch
    // leaves the mesh untouched.
    CUDA_CHECK(cudaMemset(d_error_, 0, sizeof(int32_t)));
    claim_seeds_kernel<<<(k + 255) / 256, 256>>>(d_xs, d_ys, k, W_, H_, d_occ_, d_error_);
    CUDA_CHECK_LAST_ERROR();
    int32_t error = 0;
    CUDA_CHECK(cudaMemcpy(&error, d_error_, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (error) {
        release_claims_kernel<<<(k + 255) / 256, 256>>>(d_xs, d_ys, k, W_, H_, d_occ_);
        CUDA_CHECK_LAST_ERROR();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (error & SEED_ERR_BOUNDS)
            throw std::invalid_argument("seed coordinate out of bounds");
        if (error & SEED_ERR_EXISTS)
            throw std::invalid_argument("seed position already exists");
        throw std::invalid_argument("duplicate seed positions within batch");
    }

    // Register seeds. New ids are always the contiguous range starting at
    // the old N_ -- write_seeds_kernel computes them from its own thread
    // index rather than needing them uploaded.
    // Seed positions go onto the padded canvas: every device grid is in padded
    // coordinates, so the seed coordinates the kernels compare against must be
    // too.
    register_seeds_kernel<<<(k + 255) / 256, 256>>>(
        d_xs, d_ys, d_values, k, N_, P_, W_, d_sx_, d_sy_, d_values_, d_occ_);
    CUDA_CHECK_LAST_ERROR();
    N_ += k;
    // Not rebuilt here: the sorted ranks are read only by the output builders,
    // so a deferred round never pays for them.
    sorted_rank_dirty_ = true;
    host_rank_valid_ = false;

    // Reset change accumulator before writing seeds (so seed positions
    // are the first entries in d_changed_ — necessary for partial_topology_
    // to cover detection positions that touch the seed cell directly).
    // d_changed_ is per-insert and scopes detection; d_dirty_accum_ below is
    // the union since the last finalise and scopes assignment.
    CUDA_CHECK(cudaMemset(d_changed_, 0, (size_t)W_det_ * H_det_ * sizeof(int32_t)));

    // Write seeds into grid (also marks seed cells in d_changed_). Reads
    // straight from d_sx_/d_sy_'s tail, just registered above.
    write_seeds_kernel<<<(k+255)/256, 256>>>(
        d_grid_, d_changed_, W_det_, d_sx_ + N_ - k, d_sy_ + N_ - k, N_ - k, k);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());

    // BFS
    run_bfs_(bfs_ms_out, iters_out);

    // Fold this insert's changes into the set awaiting assignment.
    const int N = W_det_ * H_det_;
    or_mask_kernel<<<(N + 255) / 256, 256>>>(d_changed_, d_dirty_accum_, N);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// insert_deferred / finalise / insert
// ---------------------------------------------------------------------------

void Delaunay::insert_deferred(
    const std::vector<int32_t>& new_xs,
    const std::vector<int32_t>& new_ys,
    InsertTimings*          timings,
    const std::vector<float>*   new_values)
{
    if (new_values && new_values->size() != new_xs.size())
        throw std::invalid_argument(
            "values must have one entry per seed in the batch");
    if (new_xs.size() != new_ys.size())
        throw std::invalid_argument("x and y must be the same length");
    const int k = (int)new_xs.size();
    if (k == 0) return;
    if (N_ + k > max_seeds_)
        throw std::invalid_argument("insert would exceed max_seeds capacity");

    // The seed staging buffer holds one batch: x, then y, then the values.
    int32_t* d_x = d_seed_stage_;
    int32_t* d_y = d_seed_stage_ + max_seeds_;
    float*   d_v = reinterpret_cast<float*>(d_seed_stage_ + 2 * (size_t)max_seeds_);
    CUDA_CHECK(cudaMemcpy(d_x, new_xs.data(), (size_t)k * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, new_ys.data(), (size_t)k * sizeof(int32_t), cudaMemcpyHostToDevice));
    const bool with_values = new_values && !new_values->empty();
    if (with_values)
        CUDA_CHECK(cudaMemcpy(d_v, new_values->data(), (size_t)k * sizeof(float),
                   cudaMemcpyHostToDevice));
    insert_deferred_device(d_x, d_y, with_values ? d_v : nullptr, k, timings);
}

void Delaunay::insert_deferred_device(
    const int32_t* d_xs, const int32_t* d_ys, const float* d_values, int k,
    InsertTimings* timings)
{
    if (k <= 0) return;

    const bool is_first = (N_ == 0);

    float bfs_ms = 0.f;
    int bfs_iters = 0;
    apply_batch_(d_xs, d_ys, d_values, k, timings ? &bfs_ms : nullptr,
                 timings ? &bfs_iters : nullptr);
    // Invalidates any finalise_device() view outstanding from before this
    // call: the source grids it read have just changed under it. Bumped after
    // validation, so a rejected batch leaves every view valid.
    ++generation_;
    if (timings) { timings->bfs_ms = bfs_ms; timings->bfs_iters = bfs_iters; }
    if (d_values) have_values_ = true;

    float det_ms = 0.f, dup_ms = 0.f;
    if (is_first)
        full_topology_(timings ? &det_ms : nullptr, timings ? &dup_ms : nullptr);
    else
        partial_topology_(timings ? &det_ms : nullptr, timings ? &dup_ms : nullptr);

    // The triangulation moved, so the cached edge list no longer describes it.
    edges_dirty_ = true;

    if (timings) {
        timings->detect_ms = det_ms;
        timings->dedup_ms  = dup_ms;
        timings->assign_ms = 0.f;
    }
    pending_ = true;
}

void Delaunay::finalise(
    std::vector<TriangleEntry>& tri_map_out,
    std::vector<int32_t>&       tgrid_out,
    InsertTimings*         timings)
{
    // tri_map is indexed by triangle id, so the registry has to be dense before
    // it is built. This is the one place that requires it, which is why inserts
    // are free to leave holes: a refinement pays this once per frame instead of
    // once per round. Runs before assignment so the CSR the assignment reads is
    // rebuilt against the compacted ids.
    compact_registry_();

    if (pending_) {
        float asgn_ms = 0.f;
        assign_pending_(timings ? &asgn_ms : nullptr);
        if (timings) timings->assign_ms = asgn_ms;
        CUDA_CHECK(cudaMemset(d_dirty_accum_, 0, (size_t)W_det_ * H_det_ * sizeof(int32_t)));
        pending_ = false;
        // The grids finalise_device()'s buffers were cropped from just moved.
        ++generation_;
    }
    build_outputs_(tri_map_out, tgrid_out);
}

void Delaunay::finalise_device()
{
    // One generation per call: even a call with nothing pending re-launches
    // the crop kernel and produces a view a caller should treat as new.
    ++generation_;

    compact_registry_();
    if (pending_) {
        assign_pending_(nullptr);
        CUDA_CHECK(cudaMemset(d_dirty_accum_, 0, (size_t)W_det_ * H_det_ * sizeof(int32_t)));
        pending_ = false;
    }
    build_outputs_device_();
}

void Delaunay::insert(
    const std::vector<int32_t>& new_xs,
    const std::vector<int32_t>& new_ys,
    std::vector<TriangleEntry>&  tri_map_out,
    std::vector<int32_t>&        tgrid_out,
    InsertTimings*          timings)
{
    if (timings) *timings = InsertTimings{};
    insert_deferred(new_xs, new_ys, timings);
    finalise(tri_map_out, tgrid_out, timings);
}
