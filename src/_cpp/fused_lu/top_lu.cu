// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// fused_lu/top_lu.cu -- see top_lu.cuh. The level kernels are own_lu/batched_lu.cu's, copied (prototype);
// top_outside / top_factor / top_fwd / top_bwd are new.

#include "top_lu.cuh"
#include "top_lu_process.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <array>
#include <utility>
#include <list>
#include <map>
#include <mutex>

namespace top_lu {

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
// Programmatic dependent launch (TopLu::launch): a kernel may start before its predecessor in the stream has
// finished; it waits here, before touching anything the predecessor produces or reads (a no-op otherwise)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define TOP_PDL_WAIT() cudaGridDependencySynchronize()
#else
#define TOP_PDL_WAIT() do {} while (0)
#endif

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
__global__ void lu_left_u(const int* __restrict__ tgt, const int* __restrict__ src, const T* __restrict__ ai, const int* __restrict__ cptr,
                          const int* __restrict__ cl, const int* __restrict__ cu,
                          const int* __restrict__ dg, const int n_items, const int B, const int nb,
                          const T* __restrict__ tol, int* __restrict__ clamped, T* __restrict__ v)
{
    TOP_PDL_WAIT();
    LU_ITEM_AND_MATRIX
    const int t = LU_TARGET(tgt[it]);
    T s = (src[it] < 0 ? T(0) : ai[(size_t)src[it] * B + b]);
    {   // two partial sums: twice the loads in flight per thread
        T s2 = T(0);
        int c = cptr[it];
        const int ce = cptr[it + 1];
        for (; c + 1 < ce; c += 2) {
            s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
            s2 = fma(-v[(size_t)cl[c + 1] * B + b], v[(size_t)cu[c + 1] * B + b], s2);
        }
        if (c < ce) s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
        s += s2;
    }
    if (t == dg[it]) s = clamp_pivot(s, tol, clamped, b, B);
    v[(size_t)t * B + b] = s;
}

// L step of a level: column p's entries, divided by the (clamped) pivot.
template <class T>
__global__ void lu_left_l(const int* __restrict__ tgt, const int* __restrict__ src, const T* __restrict__ ai, const int* __restrict__ cptr,
                          const int* __restrict__ cl, const int* __restrict__ cu,
                          const int* __restrict__ dg, const int n_items, const int B, const int nb,
                          T* __restrict__ v)
{
    TOP_PDL_WAIT();
    LU_ITEM_AND_MATRIX
    const int t = LU_TARGET(tgt[it]);
    T s = (src[it] < 0 ? T(0) : ai[(size_t)src[it] * B + b]);
    {   // two partial sums: twice the loads in flight per thread
        T s2 = T(0);
        int c = cptr[it];
        const int ce = cptr[it + 1];
        for (; c + 1 < ce; c += 2) {
            s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
            s2 = fma(-v[(size_t)cl[c + 1] * B + b], v[(size_t)cu[c + 1] * B + b], s2);
        }
        if (c < ce) s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
        s += s2;
    }
    v[(size_t)t * B + b] = s / v[(size_t)dg[it] * B + b];
}

// Forward (unit L): x[i] -= sum L[i,k] x[k]; backward: x[i] = (x[i] - sum U[i,j] x[j]) / U[i,i].
template <class T>
__global__ void lu_fwd(const int* __restrict__ rows, const int* __restrict__ rp,
                       const int* __restrict__ dp, const int* __restrict__ ci, const int n_items,
                       const int B, const int nb, const T* __restrict__ v, T* __restrict__ x, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    LU_ITEM_AND_MATRIX
    if (LU_MASKED(b)) return;
    const int i = rows[it];
    T s = x[(size_t)i * B + b];
    {
        T s2 = T(0);
        int e = rp[i];
        const int ee = dp[i];
        for (; e + 1 < ee; e += 2) {
            s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
            s2 = fma(-v[(size_t)(e + 1) * B + b], x[(size_t)ci[e + 1] * B + b], s2);
        }
        if (e < ee) s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
        s += s2;
    }
    x[(size_t)i * B + b] = s;
}

template <class T>
__global__ void lu_bwd(const int* __restrict__ rows, const int* __restrict__ rp,
                       const int* __restrict__ dp, const int* __restrict__ ci, const int n_items,
                       const int B, const int nb, const T* __restrict__ v, T* __restrict__ x, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    LU_ITEM_AND_MATRIX
    if (LU_MASKED(b)) return;
    const int i = rows[it];
    T s = x[(size_t)i * B + b];
    {
        T s2 = T(0);
        int e = dp[i] + 1;
        const int ee = rp[i + 1];
        for (; e + 1 < ee; e += 2) {
            s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
            s2 = fma(-v[(size_t)(e + 1) * B + b], x[(size_t)ci[e + 1] * B + b], s2);
        }
        if (e < ee) s = fma(-v[(size_t)e * B + b], x[(size_t)ci[e] * B + b], s);
        s += s2;
    }
    x[(size_t)i * B + b] = s / v[(size_t)dp[i] * B + b];
}

// Layout changes, 32 x 32 tiles (block 32 x 8), matrices b < nb only.
// in:  dst[map[j] * B + b] = src[b * ncols + j]; out: dst[b * ncols + j] = src[map[j] * B + b]
template <class T>
__global__ void lu_tr_in(const T* __restrict__ src, const int* __restrict__ map, const int ncols,
                         const int B, const int nb, T* __restrict__ dst)
{
    TOP_PDL_WAIT();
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
    TOP_PDL_WAIT();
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

// tol[b] = eps * max_j |values[b * nnz + j]| (one block of 256 per matrix)
template <class T>
__global__ void lu_scaled_tol(const T* __restrict__ values, const int nnz, const T eps, T* __restrict__ tol)
{
    TOP_PDL_WAIT();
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
    if (threadIdx.x == 0) tol[blockIdx.x] = eps * red[0];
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
__global__ void lu_left_split(const int* __restrict__ tgt, const int* __restrict__ src, const T* __restrict__ ai, const int* __restrict__ cptr,
                              const int* __restrict__ cl, const int* __restrict__ cu,
                              const int* __restrict__ dg, const int B, const int nb, const int is_u,
                              const T* __restrict__ tol, int* __restrict__ clamped, T* __restrict__ v)
{
    TOP_PDL_WAIT();
    LU_SPLIT_THREAD
    T acc = T(0);
    if (b < nb)
        for (int c = cptr[it] + part; c < cptr[it + 1]; c += K)
            acc = fma(v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], acc);
    const T sum = lu_split_sum(acc, lane, part, K, red);
    if (part != 0 || b >= nb) return;
    const int t = LU_TARGET(tgt[it]), d = dg[it];
    T s = (src[it] < 0 ? T(0) : ai[(size_t)src[it] * B + b]) - sum;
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
    TOP_PDL_WAIT();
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
    TOP_PDL_WAIT();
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
    TOP_PDL_WAIT();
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
    TOP_PDL_WAIT();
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
    TOP_PDL_WAIT();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m && !LU_MASKED(idx / n)) x[idx] += d[idx];
}

inline unsigned blocks_for(long long work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

template <class V>
auto raw(const V& v) { return thrust::raw_pointer_cast(v.data()); }
template <class V>
auto rawm(V& v) { return thrust::raw_pointer_cast(v.data()); }

// ---- the trailing block T ----

// T x T items: their contributions through pivots outside T (own_lu's item, no clamp, no division), into the
// matrix-major copy of T x T (tm[b * n_top + q]): a 32 items x 32 matrices tile, computed matrix-fast (coalesced
// reads), written item-fast through shared memory (items sorted by q: coalesced writes)
template <class T>
__global__ void top_outside(const int* __restrict__ oq, const int* __restrict__ src, const T* __restrict__ ai,
                            const int* __restrict__ cptr, const int* __restrict__ cl, const int* __restrict__ cu,
                            const int n_items, const int n_top, const int B, const int nb, const T* __restrict__ v,
                            T* __restrict__ tm)
{
    TOP_PDL_WAIT();
    __shared__ T t[32][33];
    const int j0 = blockIdx.x * 32, b0 = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int it = j0 + r, b = b0 + threadIdx.x;
        if (it < n_items && b < nb) {
            T s = src[it] < 0 ? T(0) : ai[(size_t)src[it] * B + b];
            for (int c = cptr[it]; c < cptr[it + 1]; ++c) s = fma(-v[(size_t)cl[c] * B + b], v[(size_t)cu[c] * B + b], s);
            t[r][threadIdx.x] = s;
        }
    }
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int b = b0 + r, it = j0 + threadIdx.x;
        if (it < n_items && b < nb) tm[(size_t)b * n_top + oq[it]] = t[threadIdx.x][r];
    }
}

// T rows: x_T[i] -= L(i, outside T) x_outside, block = 32 matrices (lanes) x K warps, one row per blockIdx.x
template <class T>
__global__ void top_fo(const int* __restrict__ trows, const int* __restrict__ fo_ptr, const int* __restrict__ fo_ent,
                       const int* __restrict__ fo_col, const int B, const int nb, const T* __restrict__ v, T* __restrict__ xi, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    __shared__ T red[32][33];
    const int lane = threadIdx.x & 31, part = threadIdx.x >> 5, K = blockDim.x >> 5, i = blockIdx.x;
    const int b = blockIdx.y * 32 + lane;
    T acc = T(0);
    if (b < nb && !LU_MASKED(b))
        for (int a = fo_ptr[i] + part; a < fo_ptr[i + 1]; a += K) acc = fma(v[(size_t)fo_ent[a] * B + b], xi[(size_t)fo_col[a] * B + b], acc);
    red[part][lane] = acc;
    __syncthreads();
    if (part == 0 && b < nb && !LU_MASKED(b)) {
        T s = T(0);
        for (int w = 0; w < K; ++w) s += red[w][lane];
        xi[(size_t)trows[i] * B + b] -= s;
    }
}

constexpr int kTopFactorThreads = 512, kTopSolveThreads = 256;

// One block per matrix: T x T in shared memory, sparse (its pattern's entries in tm's order, q), right-looking
// with static pivots clamped as own_lu. Step k: thread 0 clamps the pivot (slot dq[k]) and takes its reciprocal;
// then the updates of the pattern pairs of column k -- target slot pslot[pp_ptr[k] + a r + c] from L slot lslot[a]
// and U slot uslot[c] of its r rows -- and the scaling of column k - 1 (deferred: column k is read unscaled during
// step k). L entries end divided by their pivot, U entries keep it (own_lu's layout).
template <class T>
__global__ void __launch_bounds__(kTopFactorThreads)
top_factor(const int m, const int n_top, const int* __restrict__ dq, const int* __restrict__ rk_ptr,
           const int* __restrict__ lslot, const int* __restrict__ uslot, const int* __restrict__ pp_ptr,
           const int* __restrict__ pslot, const int B, const int nb, const T* __restrict__ tol, int* __restrict__ clamped,
           T* __restrict__ tm)
{
    TOP_PDL_WAIT();
    extern __shared__ __align__(16) unsigned char sm[];
    T* D = reinterpret_cast<T*>(sm);
    T* inv = D + n_top;
    T* pv = inv + m;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    if (b >= nb) return;
    T* tb = tm + (size_t)b * n_top;
    for (int q = tid; q < n_top; q += bd) D[q] = tb[q];
    __syncthreads();
    for (int k = 0; k < m; ++k) {
        if (tid == 0) {
            const T p = clamp_pivot(D[dq[k]], tol, clamped, b, B);
            pv[k] = p;
            inv[k] = T(1) / p;
        }
        __syncthreads();
        const T ik = inv[k];
        if (k > 0) {
            const T ip = inv[k - 1];
            for (int a = rk_ptr[k - 1] + tid; a < rk_ptr[k]; a += bd) D[lslot[a]] *= ip;
        }
        const int r0 = rk_ptr[k], r = rk_ptr[k + 1] - r0, p0 = pp_ptr[k];
        for (int t = tid; t < r * r; t += bd) {
            const int ai = t / r, aj = t - ai * r;
            const int ts = pslot[p0 + t];
            D[ts] = fma(-D[lslot[r0 + ai]] * ik, D[uslot[r0 + aj]], D[ts]);
        }
        __syncthreads();
    }
    for (int a = rk_ptr[m - 1] + tid; a < rk_ptr[m]; a += bd) D[lslot[a]] *= inv[m - 1];
    for (int k = tid; k < m; k += bd) D[dq[k]] = pv[k];
    __syncthreads();
    for (int q = tid; q < n_top; q += bd) tb[q] = D[q];
}

template <class T>
__device__ __forceinline__ T top_warp_sum(T s)
{
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// One block per matrix: T's forward (unit L) on T x T (top_fo took the columns outside T), column-oriented:
// x_T[i] -= L(i, k) x_T[k] for the pattern rows of column k, a barrier per column; L from the matrix-major tm
template <class T>
__global__ void __launch_bounds__(kTopSolveThreads)
top_fwd(const int m, const int n_top, const int* __restrict__ trows, const int* __restrict__ rk_ptr, const int* __restrict__ rk,
        const int* __restrict__ fl_q, const int n_fl, const int B, const int nb, const T* __restrict__ tm, T* __restrict__ xi, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    extern __shared__ __align__(16) unsigned char sm[];
    T* xT = reinterpret_cast<T*>(sm);
    T* Ls = xT + m;
    int* kp = reinterpret_cast<int*>(Ls + n_fl);
    int* kr = kp + m + 1;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    if (b >= nb || LU_MASKED(b)) return;   // the whole block: before any barrier
    const T* tb = tm + (size_t)b * n_top;
    for (int q = tid; q < n_fl; q += bd) {
        Ls[q] = tb[fl_q[q]];
        kr[q] = rk[q];
    }
    for (int i = tid; i <= m; i += bd) kp[i] = rk_ptr[i];
    for (int i = tid; i < m; i += bd) xT[i] = xi[(size_t)trows[i] * B + b];
    __syncthreads();
    for (int k = 0; k < m; ++k) {
        const T xk = xT[k];
        for (int a = kp[k] + tid; a < kp[k + 1]; a += bd) xT[kr[a]] = fma(-Ls[a], xk, xT[kr[a]]);
        __syncthreads();
    }
    for (int i = tid; i < m; i += bd) xi[(size_t)trows[i] * B + b] = xT[i];
}

// One block per matrix: T's backward, column-oriented: x_k = x_T[k] / U(k, k) (reciprocals taken once), then
// x_T[i] -= U(i, k) x_k for the pattern rows i < k of column k, a barrier per column. U(T, outside) is empty.
template <class T>
__global__ void __launch_bounds__(kTopSolveThreads)
top_bwd(const int m, const int n_top, const int* __restrict__ trows, const int* __restrict__ bu_ptr, const int* __restrict__ bu_row,
        const int* __restrict__ bu_q, const int n_bu, const int* __restrict__ dg_q, const int B, const int nb,
        const T* __restrict__ tm, T* __restrict__ xi, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    extern __shared__ __align__(16) unsigned char sm[];
    T* xT = reinterpret_cast<T*>(sm);
    T* xo = xT + m;
    T* dinv = xo + m;
    T* Us = dinv + m;
    int* kp = reinterpret_cast<int*>(Us + n_bu);
    int* kr = kp + m + 1;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    if (b >= nb || LU_MASKED(b)) return;   // the whole block: before any barrier
    const T* tb = tm + (size_t)b * n_top;
    for (int q = tid; q < n_bu; q += bd) {
        Us[q] = tb[bu_q[q]];
        kr[q] = bu_row[q];
    }
    for (int i = tid; i <= m; i += bd) kp[i] = bu_ptr[i];
    for (int i = tid; i < m; i += bd) {
        xT[i] = xi[(size_t)trows[i] * B + b];
        dinv[i] = T(1) / tb[dg_q[i]];
    }
    __syncthreads();
    for (int k = m - 1; k >= 0; --k) {
        const T xk = xT[k] * dinv[k];
        if (tid == 0) xo[k] = xk;
        for (int a = kp[k] + tid; a < kp[k + 1]; a += bd) xT[kr[a]] = fma(-Us[a], xk, xT[kr[a]]);
        __syncthreads();
    }
    for (int i = tid; i < m; i += bd) xi[(size_t)trows[i] * B + b] = xo[i];
}


// The bits of a non-negative real, as an integer of its size: their order is the values'
template <class T> struct RealBits;
template <> struct RealBits<double> {
    using type = unsigned long long;
    __device__ static type of(double x) { return static_cast<type>(__double_as_longlong(x)); }
    __device__ static double back(type u) { return __longlong_as_double(static_cast<long long>(u)); }
};
template <> struct RealBits<float> {
    using type = unsigned int;
    __device__ static type of(float x) { return __float_as_uint(x); }
    __device__ static float back(type u) { return __uint_as_float(u); }
};

// J -> its interleaved copy (A positions, matrix fastest) and max |A_b| (its RealBits), grid-striding over column tiles so that a block adds one atomic per matrix
template <class T>
__global__ void lu_tr_in_vals(const T* __restrict__ src, const int ncols, const int B, const int nb, T* __restrict__ dst,
                              typename RealBits<T>::type* __restrict__ amax)
{
    TOP_PDL_WAIT();
    __shared__ T t[32][33];
    __shared__ T mx[8][32];
    const int b0 = blockIdx.y * 32;
    T m = T(0);
    for (int j0 = blockIdx.x * 32; j0 < ncols; j0 += gridDim.x * 32) {
        for (int r = threadIdx.y; r < 32; r += 8) {
            const int b = b0 + r, j = j0 + threadIdx.x;
            if (b < nb && j < ncols) t[r][threadIdx.x] = src[(size_t)b * ncols + j];
        }
        __syncthreads();
        for (int r = threadIdx.y; r < 32; r += 8) {
            const int j = j0 + r, b = b0 + threadIdx.x;
            if (b < nb && j < ncols) {
                const T x = t[threadIdx.x][r];
                dst[(size_t)j * B + b] = x;
                m = fmax(m, fabs(x));
            }
        }
        __syncthreads();
    }
    mx[threadIdx.y][threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.y == 0 && b0 + threadIdx.x < nb) {
        for (int r = 1; r < 8; ++r) m = fmax(m, mx[r][threadIdx.x]);
        atomicMax(amax + b0 + threadIdx.x, RealBits<T>::of(m));
    }
}

template <class T>
__global__ void lu_tol_from_max(const typename RealBits<T>::type* __restrict__ amax, const T eps, const T weak,
                                const int B, const int nb, T* __restrict__ tol)
{
    TOP_PDL_WAIT();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const T m = RealBits<T>::back(amax[b]);
    tol[b] = eps * m;
    tol[B + b] = weak * m;
}

// b -> two interleaved copies (the right-hand side kept for the refinement, the one the solve overwrites)
template <class T>
__global__ void lu_tr_in2(const T* __restrict__ src, const int* __restrict__ map, const int ncols, const int B, const int nb,
                          T* __restrict__ dst, T* __restrict__ dst2)
{
    TOP_PDL_WAIT();
    __shared__ T t[32][33];
    const int j0 = blockIdx.x * 32, b0 = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int b = b0 + r, j = j0 + threadIdx.x;
        if (b < nb && j < ncols) t[r][threadIdx.x] = src[(size_t)b * ncols + j];
    }
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int j = j0 + r, b = b0 + threadIdx.x;
        if (b < nb && j < ncols) {
            const size_t o = (size_t)map[j] * B + b;
            dst[o] = t[threadIdx.x][r];
            dst2[o] = t[threadIdx.x][r];
        }
    }
}

// out: dst[b * ncols + j] = src[map[j] * B + b] + src2[map[j] * B + b] (the refined solution)
template <class T>
__global__ void lu_tr_out_add(const T* __restrict__ src, const T* __restrict__ src2, const int* __restrict__ map,
                              const int ncols, const int B, const int nb, T* __restrict__ dst, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    __shared__ T t[32][33];
    const int j0 = blockIdx.x * 32, b0 = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int j = j0 + r, b = b0 + threadIdx.x;
        if (b < nb && j < ncols) {
            const size_t o = (size_t)map[j] * B + b;
            t[r][threadIdx.x] = LU_MASKED(b) ? src[o] : src[o] + src2[o];
        }
    }
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += 8) {
        const int b = b0 + r, j = j0 + threadIdx.x;
        if (b < nb && j < ncols) dst[(size_t)b * ncols + j] = t[threadIdx.x][r];
    }
}

// r = b - A x, everything interleaved (permuted rows, matrix fastest): thread = (row, matrix)
template <class T>
__global__ void lu_residual_i(const int* __restrict__ ra_ptr, const int* __restrict__ ra_p, const int* __restrict__ ra_col,
                              const int n, const int B, const int nb, const T* __restrict__ ai, const T* __restrict__ bi,
                              const T* __restrict__ xi, T* __restrict__ ri, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * nb) return;
    const int i = (int)(idx / nb), b = (int)(idx - (long long)i * nb);
    if (LU_MASKED(b)) { ri[(size_t)i * B + b] = T(0); return; }
    T s = bi[(size_t)i * B + b];
    for (int k = ra_ptr[i]; k < ra_ptr[i + 1]; ++k) s = fma(-ai[(size_t)ra_p[k] * B + b], xi[(size_t)ra_col[k] * B + b], s);
    ri[(size_t)i * B + b] = s;
}

template <class T>
__global__ void lu_axpy_i(const int n, const int B, const int nb, const T* __restrict__ d, T* __restrict__ x, const int* __restrict__ mask)
{
    TOP_PDL_WAIT();
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * nb) return;
    const int i = (int)(idx / nb), b = (int)(idx - (long long)i * nb);
    if (LU_MASKED(b)) return;
    x[(size_t)i * B + b] += d[(size_t)i * B + b];
}
// Warps per item when few matrices are active: the GPU is mostly idle, so a level whose items carry a real chain
// of contributions is split over warps (each summing every k-th) whatever its width, the chain cut ~4 x k fold;
// with many matrices the plan's static choice stays (own_lu's).
inline int split_for(int static_k, int count, int mc, int nb)
{
    if (static_cast<long long>(count) * nb > 8192 || mc <= 8) return static_k;
    int k = 1;
    while (k < 32 && 4 * k < mc) k <<= 1;
    return std::max(static_k, k);
}

}  // namespace




// What the compiled kernels do in TOP_PDL_WAIT: 1 they wait, 0 they do not (pdl_probe)
__global__ void pdl_waits_kernel(int* out)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    *out = 1;
#else
    *out = 0;
#endif
}

// Whether the kernels loaded on the current device contain the wait of TOP_PDL_WAIT, i.e. were compiled
// for sm_90 or later: both versions, since a build for an older GPU reaches a newer one as PTX (compiled
// without the wait) translated to the newer binary.
inline bool kernels_wait_for_pdl()
{
    thread_local int known = -1;   // the device the answer is for
    thread_local bool waits = false;
    int device = 0;
    OWN_LU_CHECK(cudaGetDevice(&device));
    if (device != known) {
        cudaFuncAttributes a{};
        OWN_LU_CHECK(cudaFuncGetAttributes(&a, pdl_waits_kernel));
        waits = std::min(a.ptxVersion, a.binaryVersion) >= 90;
        known = device;
    }
    return waits;
}

// Whether a kernel may start before its predecessor has finished: only when it waits for it.
inline bool pdl_allowed()
{
    static const bool on = [] { const char* e = std::getenv("GPUSIM2GRID_TOP_LU_PDL"); return !(e && e[0] == '0'); }();
    return on && kernels_wait_for_pdl();
}

// Every launch of TopLu, with programmatic dependent launch (GPUSIM2GRID_TOP_LU_PDL=0: off): the launch of a
// kernel overlaps its predecessor's drain, the kernel waiting in TOP_PDL_WAIT for its results
template <typename... KArgs, typename... Args>
inline void pdl_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args)
{
    const bool on = pdl_allowed();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = on ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    OWN_LU_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));
}

namespace {
// The symbolic templates (TopLu::init): matched on the plan's content, the parameters, the
// environment variables init_symbolic reads and the device. Never freed at exit (deliberately
// leaked: their device memory would be freed after the CUDA context in a static destructor).
struct TopTemplateKey {
    int n = 0, nnz = 0, n_ent = 0, max_top = 0, split_chain = 0, split_items = 0, device = 0;
    std::vector<int> order, rp, ci, a_ent;
    std::string env;
};
std::string top_env_string()
{
    std::string s;
    for (const char* v : {"GPUSIM2GRID_TOP_LU_M", "GPUSIM2GRID_TOP_LU_M_LARGE", "GPUSIM2GRID_TOP_LU_NB",
                          "GPUSIM2GRID_TOP_LU_FUSE_NB"}) {
        const char* e = std::getenv(v);
        s += e ? e : "-";
        s += '|';
    }
    return s;
}
struct TopTemplateCache {
    std::mutex mu;
    std::list<std::pair<TopTemplateKey, TopLu*>> entries;   // most recent first
};
TopTemplateCache& template_cache()
{
    static TopTemplateCache c;
    return c;
}
}  // namespace

void clear_template_cache()
{
    TopTemplateCache& c = template_cache();
    std::lock_guard<std::mutex> lock(c.mu);
    for (auto& e : c.entries) delete e.second;   // the arrays a live solver shares stay alive with it
    c.entries.clear();
}

void TopLu::init(const own_lu::LuPlan& plan, int batch, cudaStream_t stream, double eps, int max_top,
                 int split_chain, int split_items)
{
    if (batch <= 0) throw std::invalid_argument("[top_lu::TopLu::init] batch must be > 0");
    static const bool cache_on = [] {
        const char* e = std::getenv("GPUSIM2GRID_OWN_LU_PLAN_CACHE");
        return !(e && e[0] == '0');
    }();
    if (!cache_on) {
        init_symbolic(plan, max_top, split_chain, split_items);
    } else {
        TopTemplateKey key;
        key.n = plan.n; key.nnz = plan.nnz; key.n_ent = plan.n_ent;
        key.max_top = max_top; key.split_chain = split_chain; key.split_items = split_items;
        OWN_LU_CHECK(cudaGetDevice(&key.device));
        key.env = top_env_string();
        std::mutex& mu = template_cache().mu;
        auto& cache = template_cache().entries;
        std::lock_guard<std::mutex> lock(mu);
        auto match = [&](const TopTemplateKey& k) {   // the cheap fields first, the vectors only then
            return k.n == key.n && k.nnz == key.nnz && k.n_ent == key.n_ent && k.max_top == key.max_top
                && k.split_chain == key.split_chain && k.split_items == key.split_items && k.device == key.device
                && k.env == key.env && k.order == plan.order && k.rp == plan.rp && k.ci == plan.ci
                && k.a_ent == plan.a_ent;
        };
        auto it = cache.begin();
        while (it != cache.end() && !match(it->first)) ++it;
        if (it != cache.end()) {
            cache.splice(cache.begin(), cache, it);
            copy_symbolic_from(*cache.front().second);
            set_smem_attributes();
        } else {
            init_symbolic(plan, max_top, split_chain, split_items);
            key.order = plan.order; key.rp = plan.rp; key.ci = plan.ci; key.a_ent = plan.a_ent;
            TopLu* t = new TopLu();
            t->copy_symbolic_from(*this);
            cache.emplace_front(std::move(key), t);
            if (cache.size() > 4) { delete cache.back().second; cache.pop_back(); }
        }
    }
    eps_ = eps;
    stream_ = stream;
    refine_all_ = own_lu::own_lu_refine_all();
    alloc_batch(batch);
}

void TopLu::copy_symbolic_from(const TopLu& o)
{
    n_ = o.n_; nnz_ = o.nnz_; n_ent_ = o.n_ent_;
    split_chain_ = o.split_chain_; split_items_ = o.split_items_;
    d_src_ = o.d_src_; d_ra_ptr_ = o.d_ra_ptr_; d_ra_p_ = o.d_ra_p_; d_ra_col_ = o.d_ra_col_;
    d_a_ent_ = o.d_a_ent_; d_inv_ = o.d_inv_; d_rp_ = o.d_rp_; d_dp_ = o.d_dp_; d_ci_ = o.d_ci_;
    d_tgt_ = o.d_tgt_; d_cptr_ = o.d_cptr_; d_dg_ = o.d_dg_; d_cl_ = o.d_cl_; d_cu_ = o.d_cu_;
    f_all_ = o.f_all_; fw_all_ = o.fw_all_; bw_all_ = o.bw_all_;
    for (int c = 0; c < 2; ++c) {
        tops_[c] = o.tops_[c];
        tops_[c].d_tm_.clear();   // batch-sized: alloc_batch
    }
    top_nb_ = o.top_nb_; fuse_nb_ = o.fuse_nb_;
    cur_ = 0;
    fact_gen_ = 0; solve_gen_ = -1;
    interleaved_ok_ = false; out_pending_ = false;
    last_b_ = nullptr; last_values_ = nullptr; last_x_ = nullptr;
}

namespace {
// Whether the fused solve kernels can run at their block size on this device / build, as
// own_lu::BatchedLu::fused_solve_supported checks its own.
bool fused_solve_supported()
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

// Raises a kernel's dynamic shared memory limit, never lowers it: the limit is the kernel's for the whole
// process (per device), and a live solver of a larger grid still launches with its own, larger size.
template <typename... KArgs>
void raise_smem_limit(void (*kernel)(KArgs...), int bytes)
{
    if (bytes <= 0) return;
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, int> limit;   // (device, kernel) -> bytes
    std::lock_guard<std::mutex> lock(mu);
    int device = 0;
    OWN_LU_CHECK(cudaGetDevice(&device));
    int& cur = limit[{device, reinterpret_cast<const void*>(kernel)}];
    if (bytes <= cur) return;
    OWN_LU_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cur = bytes;
}
}  // namespace

void TopLu::set_smem_attributes() const
{
    using T = cuda_real_type;
    const int sf = std::max(tops_[0].sf, tops_[1].sf), sw = std::max(tops_[0].sw, tops_[1].sw),
              sb = std::max(tops_[0].sb, tops_[1].sb);
    raise_smem_limit(top_factor<T>, sf);
    raise_smem_limit(top_fwd<T>, sw);
    raise_smem_limit(top_bwd<T>, sb);
}

void TopLu::alloc_batch(int batch)
{
    using T = cuda_real_type;
    B_ = nb_ = batch;
    // no zeroing: every factor entry is written by the factorization before anything reads it (a fill
    // entry's sum starts from 0 in the kernels, LU_START): 4.6 GB of memset per driver build on PtFige
    d_v_.alloc(static_cast<size_t>(n_ent_) * B_);
    d_ai_.alloc(static_cast<size_t>(nnz_) * B_);  // written by the transpose before any read
    for (Top& t : tops_) t.d_tm_.assign(static_cast<size_t>(std::max(t.n_top_, 1)) * B_, T(0));
    d_bi_.alloc(static_cast<size_t>(n_) * B_);
    d_ri_.alloc(static_cast<size_t>(n_) * B_);
    d_amax_.assign(B_, AmaxBits(0));
    d_xi_.alloc(static_cast<size_t>(n_) * B_);
    d_tol_.assign(2 * static_cast<size_t>(B_), T(0));   // the clamps, then the weak cutoffs
    // clamped pivots then weak ones, each: the batch's total ([-1] in the kernels), then one count per matrix
    d_clamped_.assign(2 * (static_cast<size_t>(B_) + 1), 0);
    d_r_.clear();
    d_d_.clear();
    OWN_LU_CHECK(cudaDeviceSynchronize());
}

void TopLu::init_symbolic(const own_lu::LuPlan& plan, int max_top, int split_chain, int split_items)
{
    using T = cuda_real_type;
    n_ = plan.n;
    nnz_ = plan.nnz;
    n_ent_ = plan.n_ent;
    split_chain_ = split_chain;
    split_items_ = split_items;
    const int n = n_;
    const std::vector<int>&rp = plan.rp, &dp = plan.dp, &ci = plan.ci;

    auto up = [](SharedDev<int>& d, const std::vector<int>& h) {
        if (h.empty()) d.assign(1, 0);
        else d.assign(h.begin(), h.end());
    };
    up(d_a_ent_, plan.a_ent);
    up(d_inv_, plan.inv_order);
    up(d_rp_, rp);
    up(d_dp_, dp);
    up(d_ci_, ci);

    auto k_of = [&](int count, int max_chain) {
        if (split_chain <= 0 || count >= split_items) return 1;
        const int k = (max_chain + split_chain - 1) / split_chain;
        if (k <= 1) return 1;
        int p = 1;
        while (p < k) p <<= 1;
        return std::min(p, 32);
    };
    // a triangular solve's schedule from rows in level order and their slices (offset, count, max_chain)
    auto make_sched = [&](Sched& s, const std::vector<int>& rows, const std::vector<std::array<int, 3>>& slices) {
        s.launches.clear();
        s.steps.clear();
        for (const auto& sl : slices) s.launches.push_back({sl[0], sl[1], k_of(sl[1], sl[2]), false, sl[2]});
        const int n_lv = static_cast<int>(s.launches.size());
        std::vector<int> run(3 * static_cast<size_t>(std::max(n_lv, 1)), 0);
        for (int l = 0; l < n_lv; ++l) {
            run[l] = s.launches[l].offset;
            run[n_lv + l] = s.launches[l].count;
            run[2 * n_lv + l] = s.launches[l].k;
        }
        auto narrow = [&](int l) { return static_cast<long long>(s.launches[l].count) * s.launches[l].k <= 32; };
        for (int l = 0; l < n_lv;) {
            int e = l;
            while (e < n_lv && narrow(e)) ++e;
            if (e - l >= 2) {
                // a fused run's block has 32 warps whatever its levels: give each level all of them (warps per row
                // = 32 / rows, a power of 2, no more than its longest row needs), its chains split that much more
                for (int q = l; q < e; ++q) {
                    const auto& Lq = s.launches[q];
                    int k = 1;
                    while (2 * k * Lq.count <= 32 && 2 * k <= std::max(1, Lq.mc)) k <<= 1;
                    run[2 * n_lv + q] = std::max(Lq.k, k);
                }
                s.steps.push_back(SolveStep{-1, l, e});
                l = e;
            } else {
                s.steps.push_back(SolveStep{l, 0, 0});
                ++l;
            }
        }
        up(s.d_rows, rows);
        up(s.d_run, run);
    };
    auto group = [&](const std::vector<int>& lev, const std::vector<char>& keep, const std::vector<int>& len,
                     std::vector<int>& rows, std::vector<std::array<int, 3>>& slices) {
        rows.clear();
        slices.clear();
        for (int i = 0; i < n; ++i)
            if (keep[i]) rows.push_back(i);
        std::stable_sort(rows.begin(), rows.end(), [&](int a, int b) { return lev[a] < lev[b]; });
        for (size_t a = 0; a < rows.size();) {
            size_t b = a;
            int mc = 0;
            while (b < rows.size() && lev[rows[b]] == lev[rows[a]]) mc = std::max(mc, len[rows[b++]]);
            slices.push_back({static_cast<int>(a), static_cast<int>(b - a), mc});
            a = b;
        }
    };

    // levels (the plan's): factorization / forward, backward
    std::vector<int> level(n, 0), fw_len(n), bw_len(n);
    for (int i = 0; i < n; ++i) {
        int mx = -1;
        for (int e = rp[i]; e < dp[i]; ++e) mx = std::max(mx, level[ci[e]]);
        level[i] = mx + 1;
        fw_len[i] = dp[i] - rp[i];
        bw_len[i] = rp[i + 1] - dp[i] - 1;
    }
    const int H = n ? *std::max_element(level.begin(), level.end()) + 1 : 0;
    std::vector<char> all(n, 1);
    {
        std::vector<int> rows, blev(n, 0);
        std::vector<std::array<int, 3>> sl;
        group(level, all, fw_len, rows, sl);
        make_sched(fw_all_, rows, sl);
        for (int i = n - 1; i >= 0; --i) {
            int mx = -1;
            for (int e = dp[i] + 1; e < rp[i + 1]; ++e) mx = std::max(mx, blev[ci[e]]);
            blev[i] = mx + 1;
        }
        group(blev, all, bw_len, rows, sl);
        make_sched(bw_all_, rows, sl);
    }
    // the factorization's items with explicit sources: the plan's (target entry, its A position or -1 for a
    // fill entry: start 0), then, at the end of the U step of its row's level, a copy item for every U entry of A
    // without one (no contribution: own_lu leaves the transposed A value there; the factors start from the
    // interleaved copy of A here, so the entry must be written)
    std::vector<int> erow(n_ent_);
    for (int i = 0; i < n; ++i)
        for (int e = rp[i]; e < rp[i + 1]; ++e) erow[e] = i;
    struct Step { int offset, count, mc; bool is_u; };
    std::vector<int> it_tgt, it_src, it_cptr{0}, it_cl, it_cu, it_dg;
    it_tgt.reserve(plan.f_tgt.size() + n);
    it_src.reserve(plan.f_tgt.size() + n);
    it_dg.reserve(plan.f_tgt.size() + n);
    it_cptr.reserve(plan.f_tgt.size() + n + 1);
    it_cl.reserve(plan.cl.size());
    it_cu.reserve(plan.cu.size());
    std::vector<Step> steps;
    {
        auto target = [](int raw) { return raw < 0 ? ~raw : raw; };
        std::vector<int> a_of(n_ent_, -1);
        for (int p = 0; p < nnz_; ++p) a_of[plan.a_ent[p]] = p;
        std::vector<char> has_item(n_ent_, 0);
        for (int raw : plan.f_tgt) has_item[target(raw)] = 1;
        std::vector<int> ex_ptr(H + 1, 0), ex;  // per level, the U entries of A without an item (rows ascending)
        for (int r = 0; r < n; ++r)
            for (int e = dp[r] + 1; e < rp[r + 1]; ++e)
                if (!has_item[e] && a_of[e] >= 0) ++ex_ptr[level[r] + 1];
        for (int L = 0; L < H; ++L) ex_ptr[L + 1] += ex_ptr[L];
        ex.resize(ex_ptr[H]);
        {
            std::vector<int> fill(ex_ptr.begin(), ex_ptr.end() - 1);
            for (int r = 0; r < n; ++r)
                for (int e = dp[r] + 1; e < rp[r + 1]; ++e)
                    if (!has_item[e] && a_of[e] >= 0) ex[fill[level[r]]++] = e;
        }
        for (const auto& st : plan.factor_steps) {
            Step ns{static_cast<int>(it_tgt.size()), 0, st.max_chain, st.is_u};
            for (int it = st.offset; it < st.offset + st.count; ++it) {
                const int t = target(plan.f_tgt[it]);
                it_tgt.push_back(t);
                it_src.push_back(a_of[t]);
                it_dg.push_back(plan.f_dg[it]);
                for (int c = plan.f_cptr[it]; c < plan.f_cptr[it + 1]; ++c) {
                    it_cl.push_back(plan.cl[c]);
                    it_cu.push_back(plan.cu[c]);
                }
                it_cptr.push_back(static_cast<int>(it_cl.size()));
            }
            if (st.is_u) {
                const int t0 = target(plan.f_tgt[st.offset]);
                const int lv = level[std::min(erow[t0], ci[t0])];
                for (int x = ex_ptr[lv]; x < ex_ptr[lv + 1]; ++x) {
                    const int e = ex[x];
                    it_tgt.push_back(e);
                    it_src.push_back(a_of[e]);
                    it_dg.push_back(dp[erow[e]]);
                    it_cptr.push_back(static_cast<int>(it_cl.size()));
                }
            }
            ns.count = static_cast<int>(it_tgt.size()) - ns.offset;
            steps.push_back(ns);
        }
    }
    up(d_tgt_, it_tgt);
    up(d_src_, it_src);
    up(d_cptr_, it_cptr);
    up(d_dg_, it_dg);
    up(d_cl_, it_cl);
    up(d_cu_, it_cu);
    f_all_.clear();
    for (const auto& st : steps) f_all_.push_back({st.offset, st.count, k_of(st.count, st.mc), st.is_u, st.mc});
    // the interleaved residual: per permuted row, its A entries (position, permuted column)
    {
        std::vector<int> ra_ptr(n + 1, 0), ra_p(nnz_), ra_col(nnz_);
        for (int p = 0; p < nnz_; ++p) ++ra_ptr[erow[plan.a_ent[p]] + 1];
        for (int i = 0; i < n; ++i) ra_ptr[i + 1] += ra_ptr[i];
        {
            std::vector<int> fill(ra_ptr.begin(), ra_ptr.end() - 1);
            for (int p = 0; p < nnz_; ++p) {  // p ascending within each row: the order the residual sums in
                const int q = fill[erow[plan.a_ent[p]]]++;
                ra_p[q] = p;
                ra_col[q] = ci[plan.a_ent[p]];
            }
        }
        up(d_ra_ptr_, ra_ptr);
        up(d_ra_p_, ra_p);
        up(d_ra_col_, ra_col);
    }

    if (const char* e = std::getenv("GPUSIM2GRID_TOP_LU_M")) max_top = std::atoi(e);
    int cap_large = 104;
    if (const char* e = std::getenv("GPUSIM2GRID_TOP_LU_M_LARGE")) cap_large = std::atoi(e);
    if (const char* e = std::getenv("GPUSIM2GRID_TOP_LU_NB")) top_nb_ = std::atoi(e);
    if (const char* e = std::getenv("GPUSIM2GRID_TOP_LU_FUSE_NB")) fuse_nb_ = std::atoi(e);
    if (fuse_nb_ > 0 && !fused_solve_supported()) fuse_nb_ = 0;   // one launch per level
    auto build_top = [&](Top& t, int cap) {
        // T: the pivots of level >= L0, L0 the lowest level whose T x T (stored sparsely: its pattern's entries) and the
        // T solves' lists fit one block's shared memory
        int optin = 0, dev = 0;
        OWN_LU_CHECK(cudaGetDevice(&dev));
        OWN_LU_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        std::vector<int> lcount(n, 0);  // L entries per column
        for (int i = 0; i < n; ++i)
            for (int e = rp[i]; e < dp[i]; ++e) ++lcount[ci[e]];
        std::vector<std::vector<int>> by_lev(H);
        for (int i = 0; i < n; ++i) by_lev[level[i]].push_back(i);
        t.m_ = 0;
        t.l0_ = H;
        {
            std::vector<char> mark(n, 0);
            long long mm = 0, nl = 0, nnz_t = 0;
            const long long sz = static_cast<long long>(sizeof(T));
            for (int L = H - 1; L >= 0; --L) {
                for (int i : by_lev[L]) mark[i] = 1;
                for (int i : by_lev[L])
                    for (int e = rp[i]; e < rp[i + 1]; ++e)
                        if (mark[ci[e]]) nnz_t += level[ci[e]] > L ? 2 : 1;  // (i, c) and, c above, its mirror (c, i)
                mm += static_cast<long long>(by_lev[L].size());
                for (int i : by_lev[L]) nl += lcount[i];
                const long long sf = (nnz_t + 2 * mm) * sz;                      // top_factor
                const long long sw = (mm + nl) * sz + (mm + 1 + nl) * 4;         // top_fwd
                const long long sb = (3 * mm + nl) * sz + (mm + 1 + nl) * 4;     // top_bwd
                if (std::max(sf, std::max(sw, sb)) > optin || (cap > 0 && mm > cap)) break;
                t.m_ = static_cast<int>(mm);
                t.l0_ = L;
            }
        }
        if (t.m_ < 2) { t.m_ = 0; t.l0_ = H; }
        std::vector<char> in_t(n, 0);
        std::vector<int> trows, tpos(n, -1);
        for (int i = 0; i < n; ++i)
            if (level[i] >= t.l0_) { in_t[i] = 1; tpos[i] = static_cast<int>(trows.size()); trows.push_back(i); }
        for (int i = 0; i < n; ++i) {  // closure: L(:, k in T) and U(k in T, :) stay in T
            for (int e = rp[i]; e < dp[i]; ++e)
                if (in_t[ci[e]] && !in_t[i]) throw std::logic_error("[top_lu] T not closed (L)");
            if (in_t[i])
                for (int e = dp[i] + 1; e < rp[i + 1]; ++e)
                    if (!in_t[ci[e]]) throw std::logic_error("[top_lu] T not closed (U)");
        }
        // factor steps below L0; the T x T items' outside contributions
        t.f_bottom_.clear();
        std::vector<int> oa_tgt, oa_src, oa_cptr{0}, oa_cl, oa_cu;
        for (size_t s = 0; s < steps.size(); ++s) {
            const auto& st = steps[s];
            auto top_item = [&](int it) {
                const int t = it_tgt[it];
                return in_t[std::min(erow[t], ci[t])] != 0;
            };
            const bool top = top_item(st.offset);
            for (int it = st.offset; it < st.offset + st.count; ++it)
                if (top_item(it) != top) throw std::logic_error("[top_lu] a factor step straddles L0");
            if (!top) { t.f_bottom_.push_back(f_all_[s]); continue; }
            for (int it = st.offset; it < st.offset + st.count; ++it) {
                oa_tgt.push_back(it_tgt[it]);
                oa_src.push_back(it_src[it]);
                for (int c = it_cptr[it]; c < it_cptr[it + 1]; ++c)
                    if (!in_t[ci[it_cl[c]]]) {
                        oa_cl.push_back(it_cl[c]);
                        oa_cu.push_back(it_cu[c]);
                    }
                oa_cptr.push_back(static_cast<int>(oa_cl.size()));
            }
        }

        // T x T: entries -> dense slots; column lists of L (rows below) and U (rows above)
        const int m = t.m_;
        std::vector<int> top_ent, dg_ent(m), fo_ptr{0}, fo_ent, fo_col;
        std::vector<std::vector<std::pair<int, int>>> lcol(m), ucol(m);
        for (int a = 0; a < m; ++a) {
            const int r = trows[a];
            dg_ent[a] = dp[r];
            for (int e = rp[r]; e < rp[r + 1]; ++e) {
                const int c = ci[e];
                if (!in_t[c]) {  // L(r, c outside T)
                    fo_ent.push_back(e);
                    fo_col.push_back(c);
                    continue;
                }
                top_ent.push_back(e);
                if (c < r) lcol[tpos[c]].push_back({a, e});
                if (c > r) ucol[tpos[c]].push_back({a, e});
            }
            fo_ptr.push_back(static_cast<int>(fo_ent.size()));
        }
        std::vector<int> rk_ptr{0}, rk, fl_ent, bu_ptr{0}, bu_row, bu_ent;
        for (int k = 0; k < m; ++k) {
            std::sort(lcol[k].begin(), lcol[k].end());
            std::sort(ucol[k].begin(), ucol[k].end());
            for (const auto& [i, e] : lcol[k]) { rk.push_back(i); fl_ent.push_back(e); }
            for (const auto& [i, e] : ucol[k]) { bu_row.push_back(i); bu_ent.push_back(e); }
            rk_ptr.push_back(static_cast<int>(rk.size()));
            bu_ptr.push_back(static_cast<int>(bu_row.size()));
        }
        t.n_top_ = static_cast<int>(top_ent.size());
        t.n_fl_ = static_cast<int>(rk.size());
        t.n_bu_ = static_cast<int>(bu_row.size());
        // positions in the matrix-major tm (q = index in top_ent) of the L / U lists and the diagonals; the T x T items
        // sorted by q (coalesced tile writes)
        {
            std::vector<int> q_of(n_ent_, -1);
            for (int q = 0; q < t.n_top_; ++q) q_of[top_ent[q]] = q;
            std::vector<int> fl_q, bu_q, dg_q(m);
            for (int e : fl_ent) fl_q.push_back(q_of[e]);
            for (int e : bu_ent) bu_q.push_back(q_of[e]);
            for (int a = 0; a < m; ++a) dg_q[a] = q_of[dg_ent[a]];
            up(t.d_fl_q_, fl_q);
            up(t.d_bu_q_, bu_q);
            up(t.d_dg_q_, dg_q);
            // the sparse factorization's slots: per local pivot k, its pattern rows R_k (rk, local, ascending): L slot
            // (i, k), U slot (k, i) (the pattern is symmetric), and the r x r update targets (i_a, i_c)
            std::vector<int> lslot, uslot, pp_ptr{0}, pslot;
            std::vector<int> qmap(static_cast<size_t>(m) * m, -1);  // local (row, column) -> q
            for (int q = 0; q < t.n_top_; ++q)
                qmap[static_cast<size_t>(tpos[erow[top_ent[q]]]) * m + tpos[ci[top_ent[q]]]] = q;
            auto qe = [&](int r, int c) {
                const int q = qmap[static_cast<size_t>(tpos[r]) * m + tpos[c]];
                if (q < 0) throw std::logic_error("[top_lu] T x T pattern not closed");
                return q;
            };
            for (int k = 0; k < m; ++k) {
                const int gk = trows[k];
                for (int a = rk_ptr[k]; a < rk_ptr[k + 1]; ++a) {
                    const int gi = trows[rk[a]];
                    lslot.push_back(qe(gi, gk));
                    uslot.push_back(qe(gk, gi));
                }
                for (int a = rk_ptr[k]; a < rk_ptr[k + 1]; ++a)
                    for (int c = rk_ptr[k]; c < rk_ptr[k + 1]; ++c) pslot.push_back(qe(trows[rk[a]], trows[rk[c]]));
                pp_ptr.push_back(static_cast<int>(pslot.size()));
            }
            up(t.d_lslot_, lslot);
            up(t.d_uslot_, uslot);
            up(t.d_pp_ptr_, pp_ptr);
            up(t.d_pslot_, pslot);
            std::vector<int> ord(oa_tgt.size());
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int x, int y) { return q_of[oa_tgt[x]] < q_of[oa_tgt[y]]; });
            std::vector<int> o_q, o_src, o_cptr{0}, o_cl, o_cu;
            for (int it : ord) {
                if (q_of[oa_tgt[it]] < 0) throw std::logic_error("[top_lu] a T x T item outside the T x T pattern");
                o_q.push_back(q_of[oa_tgt[it]]);
                o_src.push_back(oa_src[it]);
                for (int c = oa_cptr[it]; c < oa_cptr[it + 1]; ++c) { o_cl.push_back(oa_cl[c]); o_cu.push_back(oa_cu[c]); }
                o_cptr.push_back(static_cast<int>(o_cl.size()));
            }
            t.n_oa_ = static_cast<int>(o_q.size());
            up(t.d_oa_tgt_, o_q);
            up(t.d_oa_src_, o_src);
            up(t.d_oa_cptr_, o_cptr);
            up(t.d_oa_cl_, o_cl);
            up(t.d_oa_cu_, o_cu);
        }
        up(t.d_t_rows_, trows);
        up(t.d_top_ent_, top_ent);
        up(t.d_rk_ptr_, rk_ptr);
        up(t.d_rk_, rk);
        up(t.d_fl_ent_, fl_ent);
        up(t.d_fo_ptr_, fo_ptr);
        up(t.d_fo_ent_, fo_ent);
        up(t.d_fo_col_, fo_col);
        up(t.d_bu_ptr_, bu_ptr);
        up(t.d_bu_row_, bu_row);
        up(t.d_bu_ent_, bu_ent);
        up(t.d_dg_ent_, dg_ent);

        // the rows outside T: forward by the plan's levels, backward by their levels among themselves
        {
            std::vector<char> rest(n);
            for (int i = 0; i < n; ++i) rest[i] = !in_t[i];
            std::vector<int> rows, blev(n, 0);
            std::vector<std::array<int, 3>> sl;
            group(level, rest, fw_len, rows, sl);
            make_sched(t.fw_rest_, rows, sl);
            for (int i = n - 1; i >= 0; --i) {
                if (in_t[i]) continue;
                int mx = -1;
                for (int e = dp[i] + 1; e < rp[i + 1]; ++e)
                    if (!in_t[ci[e]]) mx = std::max(mx, blev[ci[e]]);
                blev[i] = mx + 1;
            }
            group(blev, rest, bw_len, rows, sl);
            make_sched(t.bw_rest_, rows, sl);
        }
        if (m > 0) {
            const int sf = static_cast<int>((static_cast<long long>(t.n_top_) + 2 * m) * sizeof(T));
            const int sw = static_cast<int>((m + t.n_fl_) * sizeof(T) + (m + 1 + t.n_fl_) * 4);  // top_fwd
            const int sb = static_cast<int>((3 * m + t.n_bu_) * sizeof(T) + (m + 1 + t.n_bu_) * 4);
            t.sf = sf;
            t.sw = sw;
            t.sb = sb;
        }
    };
    build_top(tops_[0], max_top);
    build_top(tops_[1], max_top > 0 ? std::min(max_top, cap_large) : cap_large);
    set_smem_attributes();
    if (const char* e = std::getenv("GPUSIM2GRID_TOP_LU_STATS"); e != nullptr && *e && *e != '0') {
        auto dump = [](const char* what, const std::vector<Launch>& ls) {
            std::fprintf(stderr, "[top_lu] %s: %zu launches\n", what, ls.size());
            for (size_t l = 0; l < ls.size(); ++l)
                std::fprintf(stderr, "  %3zu count %6d chain %4d k %2d%s\n", l, ls[l].count, ls[l].mc, ls[l].k,
                             static_cast<long long>(ls[l].count) * ls[l].k <= 32 ? " narrow" : "");
        };
        dump("factor below L0", tops_[0].f_bottom_);
        dump("forward outside T", tops_[0].fw_rest_.launches);
        dump("backward outside T", tops_[0].bw_rest_.launches);
    }
}

int TopLu::launches_factor() const
{
    const bool dense = tops_[0].m_ > 0 && !levels_only_;
    return 3 + static_cast<int>(dense ? tops_[0].f_bottom_.size() + 2 : f_all_.size());
}

int TopLu::launches_solve() const
{
    const bool dense = tops_[0].m_ > 0 && !levels_only_;
    return 2 + static_cast<int>(dense ? tops_[0].fw_rest_.steps.size() + tops_[0].bw_rest_.steps.size() + 3
                                      : fw_all_.steps.size() + bw_all_.steps.size());
}

void TopLu::set_active(int nb)
{
    if (nb < 1 || nb > B_) throw std::invalid_argument("[top_lu::TopLu::set_active] need 1 <= nb <= batch");
    nb_ = nb;
}

void TopLu::factorize(const cuda_real_type* values)
{
    using T = cuda_real_type;
    const int B = B_, nb = nb_;
    T* v = rawm(d_v_);
    T* ai = rawm(d_ai_);
    T* tol = rawm(d_tol_);
    int* clamped = rawm(d_clamped_) + 1;   // per matrix; clamped[-1]: the batch's total
    OWN_LU_CHECK(cudaMemsetAsync(clamped - 1, 0, sizeof(int) * (nb + 1), stream_));
    OWN_LU_CHECK(cudaMemsetAsync(clamped + B, 0, sizeof(int) * (nb + 1), stream_));
    OWN_LU_CHECK(cudaMemsetAsync(rawm(d_amax_), 0, sizeof(AmaxBits) * nb, stream_));
    {   // J -> interleaved A + max |A_b|, then the clamps
        const int tiles = (nnz_ + 31) / 32;
        dim3 grid(std::min(tiles, 1024), (nb + 31) / 32), block(32, 8);
        pdl_launch(lu_tr_in_vals<T>, dim3(grid), dim3(block), 0, stream_, values, nnz_, B, nb, ai, rawm(d_amax_));
        pdl_launch(lu_tol_from_max<T>, dim3((nb + 255) / 256), dim3(256), 0, stream_, raw(d_amax_), static_cast<T>(eps_),
                   static_cast<T>(std::max(eps_, own_lu::weak_pivot_cutoff())), B, nb, tol);
    }
    const int* tgt = raw(d_tgt_); const int* src = raw(d_src_); const int* cptr = raw(d_cptr_);
    const int* dg = raw(d_dg_); const int* cl = raw(d_cl_); const int* cu = raw(d_cu_);
    cur_ = (nb > top_nb_ && tops_[1].m_ > 0) ? 1 : 0;  // the solves that follow use the same T
    Top& t = tops_[cur_];
    const bool dense = t.m_ > 0 && !levels_only_;
    for (const Launch& L : dense ? t.f_bottom_ : f_all_) {
        const int k = split_for(L.k, L.count, L.mc, nb);
        if (k > 1) {
            dim3 grid(L.count, (nb + 31) / 32);
            pdl_launch(lu_left_split<T>, dim3(grid), dim3(32 * k), lu_split_smem<T>(k), stream_, tgt + L.offset, src + L.offset, ai, cptr + L.offset, cl, cu,
                                                             dg + L.offset, B, nb, L.is_u ? 1 : 0, tol, clamped, v);
        } else if (L.is_u) {
            pdl_launch(lu_left_u<T>, dim3(blocks_for((long long)L.count * nb)), dim3(kThreads), 0, stream_, 
                tgt + L.offset, src + L.offset, ai, cptr + L.offset, cl, cu, dg + L.offset, L.count, B, nb, tol, clamped, v);
        } else {
            pdl_launch(lu_left_l<T>, dim3(blocks_for((long long)L.count * nb)), dim3(kThreads), 0, stream_, 
                tgt + L.offset, src + L.offset, ai, cptr + L.offset, cl, cu, dg + L.offset, L.count, B, nb, v);
        }
    }
    if (dense) {
        pdl_launch(top_outside<T>, dim3(dim3((t.n_oa_ + 31) / 32, (nb + 31) / 32)), dim3(dim3(32, 8)), 0, stream_, 
            raw(t.d_oa_tgt_), raw(t.d_oa_src_), ai, raw(t.d_oa_cptr_), raw(t.d_oa_cl_), raw(t.d_oa_cu_), t.n_oa_, t.n_top_, B, nb, v, rawm(t.d_tm_));
        const int m = t.m_;
        const size_t sf = (static_cast<size_t>(t.n_top_) + 2 * m) * sizeof(T);
        pdl_launch(top_factor<T>, dim3(nb), dim3(kTopFactorThreads), sf, stream_, m, t.n_top_, raw(t.d_dg_q_), raw(t.d_rk_ptr_), raw(t.d_lslot_),
                                                               raw(t.d_uslot_), raw(t.d_pp_ptr_), raw(t.d_pslot_), B, nb, tol,
                                                               clamped, rawm(t.d_tm_));
    }
    ++fact_gen_;
    last_values_ = values;
    OWN_LU_CHECK(cudaGetLastError());
}

void TopLu::run_solve(const Sched& s, bool forward, cuda_real_type* xi, const int* mask)
{
    using T = cuda_real_type;
    const int B = B_, nb = nb_;
    const T* v = raw(d_v_);
    const int* rp = raw(d_rp_); const int* dp = raw(d_dp_); const int* ci = raw(d_ci_);
    const int n_lv = static_cast<int>(s.launches.size());
    auto level = [&](const Launch& L) {
        const int* rows = raw(s.d_rows) + L.offset;
        const int k = split_for(L.k, L.count, L.mc, nb);
        if (forward) {
            if (k > 1) pdl_launch(lu_fwd_split<T>, dim3(dim3(L.count, (nb + 31) / 32)), dim3(32 * k), lu_split_smem<T>(k), stream_, rows, rp, dp, ci, B, nb, v, xi, mask);
            else pdl_launch(lu_fwd<T>, dim3(blocks_for((long long)L.count * nb)), dim3(kThreads), 0, stream_, rows, rp, dp, ci, L.count, B, nb, v, xi, mask);
        } else {
            if (k > 1) pdl_launch(lu_bwd_split<T>, dim3(dim3(L.count, (nb + 31) / 32)), dim3(32 * k), lu_split_smem<T>(k), stream_, rows, rp, dp, ci, B, nb, v, xi, mask);
            else pdl_launch(lu_bwd<T>, dim3(blocks_for((long long)L.count * nb)), dim3(kThreads), 0, stream_, rows, rp, dp, ci, L.count, B, nb, v, xi, mask);
        }
    };
    // a fused run is one block per 32 matrices: with many active matrices it leaves most of the GPU idle (issue
    // #44: one launch per level is faster there), so it is used only up to fuse_nb_ active matrices
    const bool fuse = nb <= fuse_nb_;
    for (const SolveStep& st : s.steps) {
        if (st.launch < 0) {
            if (!fuse) {
                for (int l = st.first; l < st.last; ++l) level(s.launches[static_cast<size_t>(l)]);
                continue;
            }
            if (forward)
                pdl_launch(lu_solve_run<T, true>, dim3((nb + 31) / 32), dim3(kRunThreads), 0, stream_, raw(s.d_rows), raw(s.d_run), st.first,
                                                                                 st.last, n_lv, rp, dp, ci, B, nb, v, xi, mask);
            else
                pdl_launch(lu_solve_run<T, false>, dim3((nb + 31) / 32), dim3(kRunThreads), 0, stream_, raw(s.d_rows), raw(s.d_run), st.first,
                                                                                  st.last, n_lv, rp, dp, ci, B, nb, v, xi, mask);
            continue;
        }
        level(s.launches[static_cast<size_t>(st.launch)]);
    }
}

void TopLu::solve_core(const Top& t, cuda_real_type* xi, const int* mask)
{
    using T = cuda_real_type;
    const int B = B_, nb = nb_;
    if (t.m_ > 0 && !levels_only_) {
        const int m = t.m_;
        run_solve(t.fw_rest_, true, xi, mask);
        const size_t sw = (m + t.n_fl_) * sizeof(T) + (m + 1 + t.n_fl_) * 4;
        pdl_launch(top_fo<T>, dim3(dim3(m, (nb + 31) / 32)), dim3(32 * 8), 0, stream_, raw(t.d_t_rows_), raw(t.d_fo_ptr_), raw(t.d_fo_ent_), raw(t.d_fo_col_),
                                                                 B, nb, raw(d_v_), xi, mask);
        pdl_launch(top_fwd<T>, dim3(nb), dim3(kTopSolveThreads), sw, stream_, m, t.n_top_, raw(t.d_t_rows_), raw(t.d_rk_ptr_), raw(t.d_rk_), raw(t.d_fl_q_), t.n_fl_,
                                                           B, nb, raw(t.d_tm_), xi, mask);
        const size_t sb = (3 * m + t.n_bu_) * sizeof(T) + (m + 1 + t.n_bu_) * 4;
        pdl_launch(top_bwd<T>, dim3(nb), dim3(kTopSolveThreads), sb, stream_, m, t.n_top_, raw(t.d_t_rows_), raw(t.d_bu_ptr_), raw(t.d_bu_row_), raw(t.d_bu_q_),
                                                           t.n_bu_, raw(t.d_dg_q_), B, nb, raw(t.d_tm_), xi, mask);
        run_solve(t.bw_rest_, false, xi, mask);
    } else {
        run_solve(fw_all_, true, xi, mask);
        run_solve(bw_all_, false, xi, mask);
    }
}

void TopLu::solve(const cuda_real_type* b, cuda_real_type* x) { solve_impl(b, x, nullptr); }

void TopLu::solve_impl(const cuda_real_type* b, cuda_real_type* x, const int* mask)
{
    using T = cuda_real_type;
    const int B = B_, nb = nb_;
    T* xi = rawm(d_xi_);
    dim3 tgrid((n_ + 31) / 32, (nb + 31) / 32), tblock(32, 8);
    pdl_launch(lu_tr_in2<T>, dim3(tgrid), dim3(tblock), 0, stream_, b, raw(d_inv_), n_, B, nb, rawm(d_bi_), xi);
    solve_core(tops_[cur_], xi, mask);
    // x is written back by refine() (once, with the correction: x + d) or by flush(); solve() leaves it pending
    out_pending_ = true;
    // the interleaved b and x stay valid for refine() while nothing was factorized in between and this is the
    // first solve on these factors (another solve could follow on other values: refine then reads them)
    interleaved_ok_ = solve_gen_ != fact_gen_;
    solve_gen_ = fact_gen_;
    last_b_ = b;
    last_x_ = x;
    OWN_LU_CHECK(cudaGetLastError());
}

void TopLu::refine(const cuda_real_type* values, const int* indptr, const int* indices, const cuda_real_type* b,
                   cuda_real_type* x, int steps)
{
    using T = cuda_real_type;
    if (steps <= 0) { flush(); return; }
    if (static_cast<const void*>(x) == static_cast<const void*>(b))
        throw std::invalid_argument("top_lu::TopLu::refine: x aliases b");
    // No weak pivot anywhere in the batch (the usual case): nothing to refine, and not even the masked
    // correction's launch chain (~160 nearly empty kernels a round) -- one 4-byte read of the batch's weak
    // total, after a host sync the round needs soon anyway.
    if (!refine_all_ && batch_weak_total() == 0) { flush(); return; }
    const int B = B_, nb = nb_;
    const long long mm = static_cast<long long>(n_) * nb_;
    // only the matrices whose factorization met a weak pivot (the others' x is left as solve() gave it)
    const int* mask = refine_all_ ? nullptr : raw(d_clamped_) + B_ + 2;
    if (interleaved_ok_ && b == last_b_ && x == last_x_ && values == last_values_) {
        // in the interleaved layout: r = b - A x on the copy of A the factorization transposed, the correction
        // solved in place, x + d written back by the last transpose
        T* xi = rawm(d_xi_);
        T* ri = rawm(d_ri_);
        dim3 tgrid((n_ + 31) / 32, (nb + 31) / 32), tblock(32, 8);
        for (int s = 0; s < steps; ++s) {
            pdl_launch(lu_residual_i<T>, dim3(blocks_for(mm)), dim3(kThreads), 0, stream_, raw(d_ra_ptr_), raw(d_ra_p_), raw(d_ra_col_), n_, B, nb,
                                                                       raw(d_ai_), raw(d_bi_), xi, ri, mask);
            solve_core(tops_[cur_], ri, mask);
            if (s + 1 < steps) pdl_launch(lu_axpy_i<T>, dim3(blocks_for(mm)), dim3(kThreads), 0, stream_, n_, B, nb, ri, xi, mask);
            else pdl_launch(lu_tr_out_add<T>, dim3(tgrid), dim3(tblock), 0, stream_, xi, ri, raw(d_inv_), n_, B, nb, x, mask);
        }
        out_pending_ = false;
        interleaved_ok_ = false;
        OWN_LU_CHECK(cudaGetLastError());
        return;
    }
    flush();  // the slot-major path reads x
    if (d_r_.size() != static_cast<size_t>(n_) * B_) {
        d_r_.resize(static_cast<size_t>(n_) * B_);
        d_d_.resize(static_cast<size_t>(n_) * B_);
    }
    for (int s = 0; s < steps; ++s) {
        pdl_launch(lu_residual<T>, dim3(blocks_for(mm)), dim3(kThreads), 0, stream_, values, indptr, indices, n_, nnz_, nb_, b, x, rawm(d_r_), mask);
        solve_impl(rawm(d_r_), rawm(d_d_), mask);
        flush();
        pdl_launch(lu_axpy<T>, dim3(blocks_for(mm)), dim3(kThreads), 0, stream_, mm, n_, raw(d_d_), x, mask);
    }
    interleaved_ok_ = false;
    OWN_LU_CHECK(cudaGetLastError());
}

void TopLu::flush()
{
    if (!out_pending_) return;
    using T = cuda_real_type;
    dim3 tgrid((n_ + 31) / 32, (nb_ + 31) / 32), tblock(32, 8);
    pdl_launch(lu_tr_out<T>, dim3(tgrid), dim3(tblock), 0, stream_, raw(d_xi_), raw(d_inv_), n_, B_, nb_, last_x_);
    out_pending_ = false;
    OWN_LU_CHECK(cudaGetLastError());
}

std::pair<bool, bool> pdl_probe()
{
    thrust::device_vector<int> out(1, -1);
    pdl_waits_kernel<<<1, 1>>>(rawm(out));
    OWN_LU_CHECK(cudaGetLastError());
    OWN_LU_CHECK(cudaDeviceSynchronize());
    return {pdl_allowed(), out[0] == 1};
}

int TopLu::batch_weak_total() const
{
    int total = 0;
    OWN_LU_CHECK(cudaMemcpyAsync(&total, raw(d_clamped_) + B_ + 1, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    OWN_LU_CHECK(cudaStreamSynchronize(stream_));
    return total;
}

std::vector<int> TopLu::clamped_counts() const
{
    std::vector<int> h(nb_, 0);
    OWN_LU_CHECK(cudaStreamSynchronize(stream_));
    OWN_LU_CHECK(cudaMemcpy(h.data(), raw(d_clamped_) + 1, sizeof(int) * nb_, cudaMemcpyDeviceToHost));
    return h;
}

}  // namespace top_lu
