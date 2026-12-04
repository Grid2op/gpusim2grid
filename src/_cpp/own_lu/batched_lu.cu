// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// own_lu/batched_lu.cu -- see batched_lu.cuh. The kernels are
// gpu-security-analysis' engine/kernels/lu.cu, templated on the real type; the
// U steps also count the pivots they clamp, every kernel runs on the active
// prefix (set_active), and refine() is new.
//
// Original batched LU (algorithm, symbolic plan and kernels): Ralf Cortes Do
// Nascimento (RTE), contributed from gpu-security-analysis.

#include "batched_lu.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace own_lu {

namespace {

constexpr int kThreads = 256;

#define OWN_LU_CHECK(call)                                                                    \
    do {                                                                                      \
        cudaError_t e_ = (call);                                                              \
        if (e_ != cudaSuccess)                                                                \
            throw std::runtime_error(std::string("[own_lu] ") + #call + ": " + cudaGetErrorString(e_)); \
    } while (0)

// thread = (item, matrix), matrix fastest, over the first nb matrices (the
// active prefix) of a batch of stride B
#define LU_ITEM_AND_MATRIX                                                  \
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
    if (idx >= (long long)n_items * nb) return;                            \
    const int it = (int)(idx / nb);                                        \
    const int b = (int)(idx - (long long)it * nb);

// Item targets: entry t, or ~t for a fill entry (its sum starts at 0).
#define LU_TARGET(raw) ((raw) < 0 ? ~(raw) : (raw))
#define LU_START(raw, v, t, B, b) ((raw) < 0 ? T(0) : (v)[(size_t)(t) * (B) + (b)])

// Refinement on the matrices whose factorization met a weak pivot only (refine(); GPUSIM2GRID_OWN_LU_IR=all:
// every matrix): the solve kernels take the per-matrix weak counts as a mask and leave a matrix with none
// alone (nullptr: every matrix, the plain solve). `b` is always < nb where it is read.
#define LU_MASKED(b) (mask != nullptr && mask[b] <= 0)

// The pivot s of matrix b of a batch of stride B: clamped to +-tol[b] and counted in clamped[b] (the
// statistic), and counted in the weak block that follows (refine()'s mask) when it is below tol[B + b], the
// cutoff under which it spoils the solution whether or not it is clamped. Both blocks: [-1] the total.
template <class T>
__device__ __forceinline__ T clamp_pivot(T s, const T* tol, int* clamped, int b, int B)
{
    const T a = fabs(s);
    if (a < tol[B + b]) {
        int* weak = clamped + B + 1;
        atomicAdd(weak + b, 1);
        atomicAdd(weak - 1, 1);
        if (a < tol[b]) {
            atomicAdd(clamped + b, 1);
            atomicAdd(clamped - 1, 1);
            return s < T(0) ? -tol[b] : tol[b];
        }
    }
    return s;
}

// U step of a level: row p's entries, the pivot clamped to +-tol[b].
template <class T>
__global__ void lu_left_u(const int* __restrict__ tgt, const int* __restrict__ cptr,
                          const int* __restrict__ cl, const int* __restrict__ cu,
                          const int* __restrict__ dg, const int n_items, const int B, const int nb,
                          const T* __restrict__ tol, int* __restrict__ clamped, T* __restrict__ v)
{
    LU_ITEM_AND_MATRIX
    const int t = LU_TARGET(tgt[it]);
    T s = LU_START(tgt[it], v, t, B, b);
    for (int c = cptr[it]; c < cptr[it + 1]; ++c)
        s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
    if (t == dg[it]) s = clamp_pivot(s, tol, clamped, b, B);
    v[(size_t)t * B + b] = s;
}

// L step of a level: column p's entries, divided by the (clamped) pivot.
template <class T>
__global__ void lu_left_l(const int* __restrict__ tgt, const int* __restrict__ cptr,
                          const int* __restrict__ cl, const int* __restrict__ cu,
                          const int* __restrict__ dg, const int n_items, const int B, const int nb,
                          T* __restrict__ v)
{
    LU_ITEM_AND_MATRIX
    const int t = LU_TARGET(tgt[it]);
    T s = LU_START(tgt[it], v, t, B, b);
    for (int c = cptr[it]; c < cptr[it + 1]; ++c)
        s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
    v[(size_t)t * B + b] = s / v[(size_t)dg[it] * B + b];
}

// Forward (unit L): x[i] -= sum L[i,k] x[k]; backward: x[i] = (x[i] - sum U[i,j] x[j]) / U[i,i].
template <class T>
__global__ void lu_fwd(const int* __restrict__ rows, const int* __restrict__ rp,
                       const int* __restrict__ dp, const int* __restrict__ ci, const int n_items,
                       const int B, const int nb, const T* __restrict__ v, T* __restrict__ x, const int* __restrict__ mask)
{
    LU_ITEM_AND_MATRIX
    if (LU_MASKED(b)) return;
    const int i = rows[it];
    T s = x[(size_t)i * B + b];
    for (int e = rp[i]; e < dp[i]; ++e) s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
    x[(size_t)i * B + b] = s;
}

template <class T>
__global__ void lu_bwd(const int* __restrict__ rows, const int* __restrict__ rp,
                       const int* __restrict__ dp, const int* __restrict__ ci, const int n_items,
                       const int B, const int nb, const T* __restrict__ v, T* __restrict__ x, const int* __restrict__ mask)
{
    LU_ITEM_AND_MATRIX
    if (LU_MASKED(b)) return;
    const int i = rows[it];
    T s = x[(size_t)i * B + b];
    for (int e = dp[i] + 1; e < rp[i + 1]; ++e) s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
    x[(size_t)i * B + b] = s / v[(size_t)dp[i] * B + b];
}

// Layout changes, 32 x 32 tiles (block 32 x 8), matrices b < nb only.
// in:  dst[map[j] * B + b] = src[b * ncols + j]; out: dst[b * ncols + j] = src[map[j] * B + b]
template <class T>
__global__ void lu_tr_in(const T* __restrict__ src, const int* __restrict__ map, const int ncols,
                         const int B, const int nb, T* __restrict__ dst)
{
    __shared__ T t[32][33];
    const int j0 = blockIdx.x * 32, b0 = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int b = b0 + r, j = j0 + threadIdx.x;
        if (b < nb && j < ncols) t[r][threadIdx.x] = src[(size_t)b * ncols + j];
    }
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int j = j0 + r, b = b0 + threadIdx.x;
        if (b < nb && j < ncols) dst[(size_t)map[j] * B + b] = t[threadIdx.x][r];
    }
}

template <class T>
__global__ void lu_tr_out(const T* __restrict__ src, const int* __restrict__ map, const int ncols,
                          const int B, const int nb, T* __restrict__ dst)
{
    __shared__ T t[32][33];
    const int j0 = blockIdx.x * 32, b0 = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int j = j0 + r, b = b0 + threadIdx.x;
        if (b < nb && j < ncols) t[r][threadIdx.x] = src[(size_t)map[j] * B + b];
    }
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int b = b0 + r, j = j0 + threadIdx.x;
        if (b < nb && j < ncols) dst[(size_t)b * ncols + j] = t[threadIdx.x][r];
    }
}

// tol[b] = eps * max_j |values[b * nnz + j]|, tol[B + b] = weak * that max (one block of 256 per matrix)
template <class T>
__global__ void lu_scaled_tol(const T* __restrict__ values, const int nnz, const T eps, const T weak, const int B,
                              T* __restrict__ tol)
{
    __shared__ T red[256];
    const T* row = values + (size_t)blockIdx.x * nnz;
    T m = T(0);
    for (int j = threadIdx.x; j < nnz; j += blockDim.x) m = fmax(m, fabs(row[j]));
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmax(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        tol[blockIdx.x] = eps * red[0];
        tol[B + blockIdx.x] = weak * red[0];
    }
}

// Split variants for the narrow levels near the root: block = 32 consecutive
// matrices (lane) x K warps, one item per blockIdx.x; warp w sums the
// contributions w, w + K, ...; partial sums added in warp order (deterministic).
// red holds the K warps' partial sums only: dynamic shared memory of lu_split_smem<T>(K) bytes. A static
// [32][33] array (8.4 KB whatever K) capped these kernels at 10 blocks per SM, i.e. 42% occupancy with
// K = 2 (Nsight Compute, PtFige N-1 at batch 4096: the split levels at 72-76% of peak DRAM vs ~88% for
// the unsplit ones).
#define LU_SPLIT_THREAD                                         \
    const int lane = threadIdx.x & 31, part = threadIdx.x >> 5; \
    const int K = blockDim.x >> 5;                              \
    const int it = blockIdx.x;                                  \
    const int b = blockIdx.y * 32 + lane;   /* b < nb: active */ \
    extern __shared__ __align__(16) unsigned char lu_split_sm[]; \
    T (*red)[33] = reinterpret_cast<T (*)[33]>(lu_split_sm);

template <class T>
constexpr size_t lu_split_smem(int k) { return static_cast<size_t>(k) * 33 * sizeof(T); }

template <class T>
__device__ __forceinline__ T lu_split_sum(T acc, const int lane, const int part, const int K, T (*red)[33])
{
    red[part][lane] = acc;
    __syncthreads();
    T s = T(0);
    if (part == 0)
        for (int w = 0; w < K; ++w) s += red[w][lane];
    return s;
}

template <class T>
__global__ void lu_left_split(const int* __restrict__ tgt, const int* __restrict__ cptr,
                              const int* __restrict__ cl, const int* __restrict__ cu,
                              const int* __restrict__ dg, const int B, const int nb, const int is_u,
                              const T* __restrict__ tol, int* __restrict__ clamped, T* __restrict__ v)
{
    LU_SPLIT_THREAD
    T acc = T(0);
    if (b < nb)
        for (int c = cptr[it] + part; c < cptr[it + 1]; c += K)
            acc = fma(v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], acc);
    const T sum = lu_split_sum(acc, lane, part, K, red);
    if (part != 0 || b >= nb) return;
    const int t = LU_TARGET(tgt[it]), d = dg[it];
    T s = LU_START(tgt[it], v, t, B, b) - sum;
    if (is_u) {
        if (t == d) s = clamp_pivot(s, tol, clamped, b, B);
        v[(size_t)t * B + b] = s;
    } else {
        v[(size_t)t * B + b] = s / v[(size_t)d * B + b];
    }
}

template <class T>
__global__ void lu_fwd_split(const int* __restrict__ rows, const int* __restrict__ rp,
                             const int* __restrict__ dp, const int* __restrict__ ci, const int B,
                             const int nb, const T* __restrict__ v, T* __restrict__ x, const int* __restrict__ mask)
{
    LU_SPLIT_THREAD
    const int i = rows[it];
    T acc = T(0);
    if (b < nb && !LU_MASKED(b))
        for (int e = rp[i] + part; e < dp[i]; e += K) acc = fma(v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], acc);
    const T sum = lu_split_sum(acc, lane, part, K, red);
    if (part != 0 || b >= nb || LU_MASKED(b)) return;
    x[(size_t)i * B + b] -= sum;
}

template <class T>
__global__ void lu_bwd_split(const int* __restrict__ rows, const int* __restrict__ rp,
                             const int* __restrict__ dp, const int* __restrict__ ci, const int B,
                             const int nb, const T* __restrict__ v, T* __restrict__ x, const int* __restrict__ mask)
{
    LU_SPLIT_THREAD
    const int i = rows[it];
    T acc = T(0);
    if (b < nb && !LU_MASKED(b))
        for (int e = dp[i] + 1 + part; e < rp[i + 1]; e += K)
            acc = fma(v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], acc);
    const T sum = lu_split_sum(acc, lane, part, K, red);
    if (part != 0 || b >= nb || LU_MASKED(b)) return;
    x[(size_t)i * B + b] = (x[(size_t)i * B + b] - sum) / v[(size_t)dp[i] * B + b];
}

constexpr int kRunThreads = 1024;   // lu_solve_run's block: 32 matrices (lanes) x 32 warps

// A run of narrow levels of a triangular solve in one kernel: block = 32 consecutive matrices (lane) x
// 32 warps, the levels in order with a block barrier between them (a matrix depends on its own rows
// only). In a level of k parts, warps item * k ... item * k + k - 1 take item `item`; every value is
// computed as lu_fwd / lu_bwd (k = 1) or lu_fwd_split / lu_bwd_split (k > 1) do: the same bits.
template <class T, bool kForward>
__global__ void __launch_bounds__(kRunThreads) lu_solve_run(const int* __restrict__ rows, const int* __restrict__ run, const int first,
                             const int last, const int n_lv, const int* __restrict__ rp, const int* __restrict__ dp,
                             const int* __restrict__ ci, const int B, const int nb, const T* __restrict__ v,
                             T* __restrict__ x, const int* __restrict__ mask)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = blockIdx.x * 32 + lane;
    __shared__ T red[32][33];
    for (int l = first; l < last; ++l) {
        const int offset = run[l], count = run[n_lv + l], K = run[2 * n_lv + l];
        const int item = warp / K, part = warp - item * K;
        const bool active = item < count && b < nb && !LU_MASKED(b);
        const int i = item < count ? rows[offset + item] : 0;
        if (K == 1) {
            if (active) {
                T s = x[(size_t)i * B + b];
                if (kForward) {
                    for (int e = rp[i]; e < dp[i]; ++e) s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
                    x[(size_t)i * B + b] = s;
                } else {
                    for (int e = dp[i] + 1; e < rp[i + 1]; ++e) s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
                    x[(size_t)i * B + b] = s / v[(size_t)dp[i] * B + b];
                }
            }
        } else {
            T acc = T(0);
            if (active) {
                if (kForward) {
                    for (int e = rp[i] + part; e < dp[i]; e += K) acc = fma(v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], acc);
                } else {
                    for (int e = dp[i] + 1 + part; e < rp[i + 1]; e += K)
                        acc = fma(v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], acc);
                }
            }
            red[warp][lane] = acc;
            __syncthreads();
            if (part == 0 && active) {
                T sum = T(0);
                for (int w = 0; w < K; ++w) sum += red[item * K + w][lane];
                if (kForward) x[(size_t)i * B + b] -= sum;
                else x[(size_t)i * B + b] = (x[(size_t)i * B + b] - sum) / v[(size_t)dp[i] * B + b];
            }
        }
        __syncthreads();   // the level's rows before the next level reads them
    }
}

// r[b, i] = rhs[b, i] - (A_b x_b)[i], slot-major (thread = (matrix, row), row fastest)
template <class T>
__global__ void lu_residual(const T* __restrict__ values, const int* __restrict__ indptr,
                            const int* __restrict__ indices, const int n, const int nnz, const int B,
                            const T* __restrict__ rhs, const T* __restrict__ x, T* __restrict__ r, const int* __restrict__ mask)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * B) return;
    const int b = (int)(idx / n), i = (int)(idx - (long long)b * n);
    if (LU_MASKED(b)) { r[idx] = T(0); return; }
    const T* a = values + (size_t)b * nnz;
    const T* xb = x + (size_t)b * n;
    T s = rhs[idx];
    for (int p = indptr[i]; p < indptr[i + 1]; ++p) s = fma(-a[p], xb[indices[p]], s);
    r[idx] = s;
}

template <class T>
__global__ void lu_axpy(const long long m, const int n, const T* __restrict__ d, T* __restrict__ x,
                        const int* __restrict__ mask)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m && !LU_MASKED(idx / n)) x[idx] += d[idx];
}

inline unsigned blocks_for(long long work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

template <class V>
auto raw(const V& v) { return thrust::raw_pointer_cast(v.data()); }
template <class V>
auto rawm(V& v) { return thrust::raw_pointer_cast(v.data()); }

}  // namespace

bool BatchedLu::fused_solve_supported()
{
    using T = cuda_real_type;
    for (const void* k : {reinterpret_cast<const void*>(&lu_solve_run<T, true>),
                          reinterpret_cast<const void*>(&lu_solve_run<T, false>)}) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, k) != cudaSuccess || a.maxThreadsPerBlock < kRunThreads) {
            cudaGetLastError();   // a failed query leaves no sticky error
            return false;
        }
    }
    return true;
}

void BatchedLu::init(const LuPlan& plan, int batch, cudaStream_t stream, double eps,
                     int split_chain, int split_items)
{
    if (batch <= 0) throw std::invalid_argument("[own_lu::BatchedLu::init] batch must be > 0");
    n_ = plan.n;
    nnz_ = plan.nnz;
    n_ent_ = plan.n_ent;
    B_ = batch;
    nb_ = batch;
    levels_ = plan.levels;
    contributions_ = plan.contributions;
    eps_ = eps;
    stream_ = stream;

    auto up = [](thrust::device_vector<int>& d, const std::vector<int>& h) { d.assign(h.begin(), h.end()); };
    up(d_a_ent_, plan.a_ent);
    up(d_inv_, plan.inv_order);
    up(d_rp_, plan.rp);
    up(d_dp_, plan.dp);
    up(d_ci_, plan.ci);
    up(d_tgt_, plan.f_tgt);
    up(d_cptr_, plan.f_cptr);
    up(d_dg_, plan.f_dg);
    up(d_cl_, plan.cl.empty() ? std::vector<int>{0} : plan.cl);
    up(d_cu_, plan.cu.empty() ? std::vector<int>{0} : plan.cu);
    up(d_fw_rows_, plan.fw_rows);
    up(d_bw_rows_, plan.bw_rows);

    auto k_of = [&](const LevelSlice& s) {
        if (split_chain <= 0 || s.count >= split_items) return 1;
        const int k = (s.max_chain + split_chain - 1) / split_chain;
        if (k <= 1) return 1;
        int p = 1;
        while (p < k) p <<= 1;
        return std::min(p, 32);
    };
    f_launch_.clear(); fw_launch_.clear(); bw_launch_.clear();
    for (const auto& s : plan.factor_steps) f_launch_.push_back({s.offset, s.count, k_of(s), s.is_u});
    for (const auto& s : plan.fw_levels) fw_launch_.push_back({s.offset, s.count, k_of(s), false});
    for (const auto& s : plan.bw_levels) bw_launch_.push_back({s.offset, s.count, k_of(s), false});
    // the triangular solves' steps: runs of at least two consecutive narrow levels fused
    // (GPUSIM2GRID_OWN_LU_FUSE=0: none, every level its own launch)
    // (and none when the fused kernel cannot run at its block size on this device / build)
    refine_all_ = cfg_.refine_all != 0;
    const bool fuse = cfg_.fuse != 0 && fused_solve_supported();
    fuse_on_ = fuse;
    auto plan_steps = [&](const std::vector<Launch>& ls, std::vector<SolveStep>& steps, thrust::device_vector<int>& d_run) {
        steps.clear();
        const int n_lv = static_cast<int>(ls.size());
        std::vector<int> run(3 * static_cast<size_t>(std::max(n_lv, 1)), 0);
        for (int l = 0; l < n_lv; ++l) {
            run[static_cast<size_t>(l)] = ls[static_cast<size_t>(l)].offset;
            run[static_cast<size_t>(n_lv + l)] = ls[static_cast<size_t>(l)].count;
            run[static_cast<size_t>(2 * n_lv + l)] = ls[static_cast<size_t>(l)].k;
        }
        auto narrow = [&](int l) {
            return fuse && static_cast<long long>(ls[static_cast<size_t>(l)].count) * ls[static_cast<size_t>(l)].k <= 32;
        };
        for (int l = 0; l < n_lv;) {
            int e = l;
            while (e < n_lv && narrow(e)) ++e;
            if (e - l >= 2) { steps.push_back(SolveStep{-1, l, e}); l = e; }
            else { steps.push_back(SolveStep{l, 0, 0}); ++l; }
        }
        d_run.assign(run.begin(), run.end());
    };
    plan_steps(fw_launch_, fw_steps_, d_fw_run_);
    plan_steps(bw_launch_, bw_steps_, d_bw_run_);
    // the launches' widths, how many are narrow (diagnostics.hpp: take_diagnostics)
    launch_stats_.clear();
    {
        auto stats = [&](const char* what, const std::vector<Launch>& ls) {
            long long items = 0; int n8 = 0, n32 = 0, n128 = 0, split = 0;
            for (const Launch& L : ls) {
                items += L.count;
                n8 += L.count <= 8; n32 += L.count <= 32; n128 += L.count <= 128; split += L.k > 1;
            }
            // fusable: one pass of a 32-warp block (count * k <= 32); runs of consecutive fusable ones
            int fus = 0, runs = 0; bool in = false;
            for (const Launch& L : ls) {
                const bool f = static_cast<long long>(L.count) * L.k <= 32;
                fus += f; if (f && !in) ++runs; in = f;
            }
            const std::string w(what);
            launch_stats_.emplace_back(w + " launches", static_cast<double>(ls.size()));
            launch_stats_.emplace_back(w + " items", static_cast<double>(items));
            launch_stats_.emplace_back(w + " launches of <= 8 items", n8);
            launch_stats_.emplace_back(w + " launches of <= 32 items", n32);
            launch_stats_.emplace_back(w + " launches of <= 128 items", n128);
            launch_stats_.emplace_back(w + " launches split over warps", split);
            launch_stats_.emplace_back(w + " launches fusable", fus);
            launch_stats_.emplace_back(w + " fusable runs", runs);
        };
        stats("factor", f_launch_); stats("forward", fw_launch_); stats("backward", bw_launch_);
    }

    // entries never computed (symmetrized fill without contributions) stay 0
    d_v_.assign(static_cast<size_t>(n_ent_) * B_, cuda_real_type(0));
    d_xi_.assign(static_cast<size_t>(n_) * B_, cuda_real_type(0));
    d_tol_.assign(2 * static_cast<size_t>(B_), cuda_real_type(0));
    // clamped pivots then weak ones, each: the batch's total ([-1] in the kernels), then one count per matrix
    d_clamped_.assign(2 * (static_cast<size_t>(B_) + 1), 0);
    d_r_.clear();
    d_d_.clear();
    OWN_LU_CHECK(cudaDeviceSynchronize());
}

void BatchedLu::set_active(int nb)
{
    if (nb < 1 || nb > B_)
        throw std::invalid_argument("[own_lu::BatchedLu::set_active] need 1 <= nb <= batch, got "
                                    + std::to_string(nb) + " for batch " + std::to_string(B_));
    nb_ = nb;
}

void BatchedLu::factorize(const cuda_real_type* values)
{
    using T = cuda_real_type;
    const int B = B_, nb = nb_;
    T* v = rawm(d_v_);
    T* tol = rawm(d_tol_);
    int* clamped = rawm(d_clamped_) + 1;   // per matrix; clamped[-1]: the batch's total
    OWN_LU_CHECK(cudaMemsetAsync(clamped - 1, 0, sizeof(int) * (nb + 1), stream_));
    OWN_LU_CHECK(cudaMemsetAsync(clamped + B, 0, sizeof(int) * (nb + 1), stream_));
    lu_scaled_tol<T><<<nb, 256, 0, stream_>>>(values, nnz_, static_cast<T>(eps_),
                                              static_cast<T>(std::max(eps_, weak_pivot_cutoff())), B, tol);
    {
        dim3 grid((nnz_ + 31) / 32, (nb + 31) / 32), block(32, 8);
        lu_tr_in<T><<<grid, block, 0, stream_>>>(values, raw(d_a_ent_), nnz_, B, nb, v);
    }
    const int* tgt = raw(d_tgt_); const int* cptr = raw(d_cptr_); const int* dg = raw(d_dg_);
    const int* cl = raw(d_cl_);   const int* cu = raw(d_cu_);
    for (const Launch& L : f_launch_) {
        if (L.k > 1) {
            dim3 grid(L.count, (nb + 31) / 32);
            lu_left_split<T><<<grid, 32 * L.k, lu_split_smem<T>(L.k), stream_>>>(tgt + L.offset, cptr + L.offset, cl, cu, dg + L.offset,
                                                             B, nb, L.is_u ? 1 : 0, tol, clamped, v);
        } else if (L.is_u) {
            lu_left_u<T><<<blocks_for((long long)L.count * nb), kThreads, 0, stream_>>>(
                tgt + L.offset, cptr + L.offset, cl, cu, dg + L.offset, L.count, B, nb, tol, clamped, v);
        } else {
            lu_left_l<T><<<blocks_for((long long)L.count * nb), kThreads, 0, stream_>>>(
                tgt + L.offset, cptr + L.offset, cl, cu, dg + L.offset, L.count, B, nb, v);
        }
    }
    OWN_LU_CHECK(cudaGetLastError());
}

void BatchedLu::solve(const cuda_real_type* b, cuda_real_type* x) { solve_impl(b, x, nullptr); }

void BatchedLu::solve_impl(const cuda_real_type* b, cuda_real_type* x, const int* mask)
{
    using T = cuda_real_type;
    const int B = B_, nb = nb_;
    const T* v = raw(d_v_);
    T* xi = rawm(d_xi_);
    dim3 tgrid((n_ + 31) / 32, (nb + 31) / 32), tblock(32, 8);
    lu_tr_in<T><<<tgrid, tblock, 0, stream_>>>(b, raw(d_inv_), n_, B, nb, xi);
    const int* rp = raw(d_rp_); const int* dp = raw(d_dp_); const int* ci = raw(d_ci_);
    const int n_fw = static_cast<int>(fw_launch_.size()), n_bw = static_cast<int>(bw_launch_.size());
    for (const SolveStep& st : fw_steps_) {
        if (st.launch < 0) {
            lu_solve_run<T, true><<<(nb + 31) / 32, kRunThreads, 0, stream_>>>(raw(d_fw_rows_), raw(d_fw_run_), st.first, st.last,
                                                                         n_fw, rp, dp, ci, B, nb, v, xi, mask);
            continue;
        }
        const Launch& L = fw_launch_[static_cast<size_t>(st.launch)];
        const int* rows = raw(d_fw_rows_) + L.offset;
        if (L.k > 1)
            lu_fwd_split<T><<<dim3(L.count, (nb + 31) / 32), 32 * L.k, lu_split_smem<T>(L.k), stream_>>>(rows, rp, dp, ci, B, nb, v, xi, mask);
        else
            lu_fwd<T><<<blocks_for((long long)L.count * nb), kThreads, 0, stream_>>>(rows, rp, dp, ci, L.count, B, nb,
                                                                                      v, xi, mask);
    }
    for (const SolveStep& st : bw_steps_) {
        if (st.launch < 0) {
            lu_solve_run<T, false><<<(nb + 31) / 32, kRunThreads, 0, stream_>>>(raw(d_bw_rows_), raw(d_bw_run_), st.first, st.last,
                                                                          n_bw, rp, dp, ci, B, nb, v, xi, mask);
            continue;
        }
        const Launch& L = bw_launch_[static_cast<size_t>(st.launch)];
        const int* rows = raw(d_bw_rows_) + L.offset;
        if (L.k > 1)
            lu_bwd_split<T><<<dim3(L.count, (nb + 31) / 32), 32 * L.k, lu_split_smem<T>(L.k), stream_>>>(rows, rp, dp, ci, B, nb, v, xi, mask);
        else
            lu_bwd<T><<<blocks_for((long long)L.count * nb), kThreads, 0, stream_>>>(rows, rp, dp, ci, L.count, B, nb,
                                                                                      v, xi, mask);
    }
    lu_tr_out<T><<<tgrid, tblock, 0, stream_>>>(xi, raw(d_inv_), n_, B, nb, x);
    OWN_LU_CHECK(cudaGetLastError());
}

bool BatchedLu::fused_run_has_split_level() const
{
    auto any = [](const std::vector<SolveStep>& steps, const std::vector<Launch>& ls) {
        for (const SolveStep& st : steps)
            if (st.launch < 0)
                for (int l = st.first; l < st.last; ++l)
                    if (ls[static_cast<size_t>(l)].k > 1) return true;
        return false;
    };
    return any(fw_steps_, fw_launch_) || any(bw_steps_, bw_launch_);
}

void BatchedLu::refine(const cuda_real_type* values, const int* indptr, const int* indices,
                       const cuda_real_type* b, cuda_real_type* x, int steps)
{
    using T = cuda_real_type;
    if (steps <= 0) return;
    if (static_cast<const void*>(x) == static_cast<const void*>(b))
        throw std::invalid_argument("own_lu::BatchedLu::refine: x aliases b (the residual b - A x needs b "
                                    "intact): solve into another buffer to refine");
    // No weak pivot anywhere in the batch (the usual case): nothing to refine, and not even the masked
    // correction's launch chain (~160 nearly empty kernels a round) -- one 4-byte read of the batch's weak
    // total, after a host sync the round needs soon anyway.
    if (!refine_all_) {
        int total = 0;
        OWN_LU_CHECK(cudaMemcpyAsync(&total, raw(d_clamped_) + B_ + 1, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        OWN_LU_CHECK(cudaStreamSynchronize(stream_));
        if (total == 0) return;   // x is solve()'s
    }
    if (d_r_.size() != static_cast<size_t>(n_) * B_) {   // sized for the whole batch, once
        d_r_.resize(static_cast<size_t>(n_) * B_);
        d_d_.resize(static_cast<size_t>(n_) * B_);
    }
    const long long m = static_cast<long long>(n_) * nb_;   // slot-major: the prefix is contiguous
    // only the matrices whose factorization met a weak pivot (the others' x is left as solve() gave it)
    const int* mask = refine_all_ ? nullptr : raw(d_clamped_) + B_ + 2;
    for (int s = 0; s < steps; ++s) {
        lu_residual<T><<<blocks_for(m), kThreads, 0, stream_>>>(values, indptr, indices, n_, nnz_, nb_, b, x,
                                                                rawm(d_r_), mask);
        solve_impl(rawm(d_r_), rawm(d_d_), mask);
        lu_axpy<T><<<blocks_for(m), kThreads, 0, stream_>>>(m, n_, raw(d_d_), x, mask);
    }
    OWN_LU_CHECK(cudaGetLastError());
}

std::vector<int> BatchedLu::clamped_counts() const
{
    std::vector<int> h(nb_, 0);
    OWN_LU_CHECK(cudaStreamSynchronize(stream_));
    OWN_LU_CHECK(cudaMemcpy(h.data(), raw(d_clamped_) + 1, sizeof(int) * nb_, cudaMemcpyDeviceToHost));
    return h;
}

}  // namespace own_lu
