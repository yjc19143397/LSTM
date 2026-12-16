// 基础算子的 CUDA 实现。教学取向：每个算子独立 kernel，清晰优先于极致性能。
#include "ops.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

#include "common.h"

namespace {

constexpr int TS = 16;        // matmul tile
constexpr int RBLOCK = 256;   // 行归约线程数

// ---------- 随机数 ----------
__device__ inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__host__ inline uint64_t splitmix64_host(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ inline float uniform01(uint64_t& s) {
    return (float)((splitmix64(s) >> 11) * 0x1.0p-53);
}
__device__ inline float gauss01(uint64_t& s) {
    float u1 = fmaxf(uniform01(s), 1e-7f);
    float u2 = uniform01(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

// 行内归约（blockDim 必须是 2 的幂且 <= RBLOCK）
__device__ inline float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}
__device__ inline float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    return sh[0];
}

// ---------- matmul ----------
// 每个线程块算 32x32 的输出块，每线程用寄存器累加 4x4，
// 摊薄共享内存读取次数（每读 8 个值做 16 次 FMA）。
constexpr int MTS = 32;   // tile 边长
constexpr int MTH = 8;    // 线程块边长
constexpr int MTM = 4;    // 每线程输出边长

template <bool TA, bool TB>
__global__ void matmul_kernel(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[MTS][MTS + 1];
    __shared__ float Bs[MTS][MTS + 1];

    const int ty = threadIdx.y, tx = threadIdx.x;
    const int row_base = blockIdx.y * MTS + ty * MTM;
    const int col_base = blockIdx.x * MTS + tx * MTM;

    float acc[MTM][MTM];
    for (int i = 0; i < MTM; ++i)
        for (int j = 0; j < MTM; ++j) acc[i][j] = 0.0f;

    const int nk = (K + MTS - 1) / MTS;
    for (int t = 0; t < nk; ++t) {
        // 装载 A 的 tile：行 = row_base + i，列 = k 方向
        for (int i = 0; i < MTM; ++i) {
            int r = ty * MTM + i;
            int gr = blockIdx.y * MTS + r;
            for (int j = 0; j < MTM; ++j) {
                int c = tx * MTM + j;
                int gc = t * MTS + c;
                As[r][c] = (gr < M && gc < K)
                               ? (TA ? A[(size_t)gc * M + gr] : A[(size_t)gr * K + gc])
                               : 0.0f;
            }
        }
        // 装载 B 的 tile：行 = k 方向，列 = col 方向
        for (int i = 0; i < MTM; ++i) {
            int r = ty * MTM + i;
            int gr = t * MTS + r;
            for (int j = 0; j < MTM; ++j) {
                int c = tx * MTM + j;
                int gc = blockIdx.x * MTS + c;
                Bs[r][c] = (gr < K && gc < N)
                               ? (TB ? B[(size_t)gc * K + gr] : B[(size_t)gr * N + gc])
                               : 0.0f;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < MTS; ++kk) {
            float a[MTM], b[MTM];
            for (int i = 0; i < MTM; ++i) a[i] = As[ty * MTM + i][kk];
            for (int j = 0; j < MTM; ++j) b[j] = Bs[kk][tx * MTM + j];
            for (int i = 0; i < MTM; ++i)
                for (int j = 0; j < MTM; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    for (int i = 0; i < MTM; ++i) {
        int gr = row_base + i;
        if (gr >= M) break;
        for (int j = 0; j < MTM; ++j) {
            int gc = col_base + j;
            if (gc < N) C[(size_t)gr * N + gc] = acc[i][j];
        }
    }
}

__global__ void add_bias_kernel(float* C, const float* b, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) C[idx] += b[idx % N];
}
__global__ void add_kernel(float* dst, const float* src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void add_scaled_kernel(float* dst, const float* src, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += s * src[i];
}
__global__ void scale_kernel(float* dst, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= s;
}

// 列求和累加：out[j] += sum_i x[i, j]
__global__ void sum_rows_kernel(const float* __restrict__ x, float* __restrict__ out,
                                int M, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    float s = 0.0f;
    for (int i = 0; i < M; ++i) s += x[(size_t)i * N + j];
    out[j] += s;
}

// ---------- softmax ----------
__global__ void softmax_kernel(const float* x, float* out, int N) {
    int row = blockIdx.x;
    __shared__ float sh[RBLOCK];
    const float* xr = x + (size_t)row * N;
    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, xr[j]);
    mx = block_max(mx, sh);
    __syncthreads();
    float sm = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) sm += expf(xr[j] - mx);
    sm = block_sum(sm, sh);
    float* orow = out + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) orow[j] = expf(xr[j] - mx) / sm;
}

// ---------- cross entropy ----------
__global__ void ce_kernel(const float* logits, const int* targets, int V,
                          float* loss, float* dlogits, float inv_m) {
    int row = blockIdx.x;
    __shared__ float sh[RBLOCK];
    const float* lr = logits + (size_t)row * V;
    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j < V; j += blockDim.x) mx = fmaxf(mx, lr[j]);
    mx = block_max(mx, sh);
    __syncthreads();
    float sm = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) sm += expf(lr[j] - mx);
    sm = block_sum(sm, sh);
    int tgt = targets[row];
    if (threadIdx.x == 0) atomicAdd(loss, -(lr[tgt] - mx - logf(sm)) * inv_m);
    if (dlogits != nullptr) {
        float* dr = dlogits + (size_t)row * V;
        for (int j = threadIdx.x; j < V; j += blockDim.x) {
            float p = expf(lr[j] - mx) / sm;
            dr[j] = (p - (j == tgt ? 1.0f : 0.0f)) * inv_m;
        }
    }
}

// ---------- LayerNorm ----------
__global__ void ln_forward_kernel(const float* x, const float* gamma, const float* beta,
                                  float* y, float* mean_out, float* rstd_out, int N,
                                  float eps) {
    int row = blockIdx.x;
    __shared__ float sh[RBLOCK];
    const float* xr = x + (size_t)row * N;
    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) s += xr[j];
    s = block_sum(s, sh);
    float mean = s / N;
    __syncthreads();
    float v = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float d = xr[j] - mean;
        v += d * d;
    }
    v = block_sum(v, sh);
    float rstd = rsqrtf(v / N + eps);
    if (threadIdx.x == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    float* yr = y + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x)
        yr[j] = (xr[j] - mean) * rstd * gamma[j] + beta[j];
}

__global__ void ln_backward_kernel(const float* dy, const float* x, const float* gamma,
                                   const float* mean, const float* rstd, float* dx,
                                   float* dgamma, float* dbeta, int N) {
    int row = blockIdx.x;
    __shared__ float sh[RBLOCK];
    const float* xr = x + (size_t)row * N;
    const float* dyr = dy + (size_t)row * N;
    float m = mean[row], r = rstd[row];

    float s1 = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float xhat = (xr[j] - m) * r;
        s1 += dyr[j] * gamma[j];
        atomicAdd(&dgamma[j], dyr[j] * xhat);
        atomicAdd(&dbeta[j], dyr[j]);
    }
    s1 = block_sum(s1, sh);
    __syncthreads();
    float s2 = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float xhat = (xr[j] - m) * r;
        s2 += dyr[j] * gamma[j] * xhat;
    }
    s2 = block_sum(s2, sh);
    float mean1 = s1 / N, mean2 = s2 / N;
    float* dxr = dx + (size_t)row * N;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float xhat = (xr[j] - m) * r;
        float dxhat = dyr[j] * gamma[j];
        dxr[j] = r * (dxhat - mean1 - xhat * mean2);
    }
}

// ---------- GELU（exact erf，与 PyTorch F.gelu 默认一致）----------
__global__ void gelu_forward_kernel(const float* x, float* y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f));
    }
}
__global__ void gelu_backward_kernel(const float* x, const float* dy, float* dx,
                                     size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float cdf = 0.5f * (1.0f + erff(v * 0.70710678f));
        float pdf = 0.39894228f * expf(-0.5f * v * v);
        dx[i] = dy[i] * (cdf + v * pdf);
    }
}

// ---------- Embedding ----------
__global__ void embed_gather_kernel(const float* w, const int* idx, float* out, int dim) {
    int r = blockIdx.x;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        out[(size_t)r * dim + d] = w[(size_t)idx[r] * dim + d];
}
__global__ void embed_scatter_kernel(const float* dout, const int* idx, float* dw, int dim) {
    int r = blockIdx.x;
    const float* src = dout + (size_t)r * dim;
    float* dst = dw + (size_t)idx[r] * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) atomicAdd(&dst[d], src[d]);
}

// ---------- Adam ----------
__global__ void adam_kernel(float* p, const float* g, float* m, float* v, size_t n,
                            float lr, float b1, float b2, float eps, float bc1,
                            float bc2, float wd) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    m[i] = b1 * m[i] + (1.0f - b1) * gi;
    v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
    float mh = m[i] / bc1;
    float vh = v[i] / bc2;
    if (wd != 0.0f) p[i] -= lr * wd * p[i];  // AdamW 解耦权重衰减
    p[i] -= lr * mh / (sqrtf(vh) + eps);
}

__global__ void adamw_kernel(float* p, const float* g, float* m, float* v, size_t n,
                             float lr, float b1, float b2, float eps, float bc1,
                             float bc2, float wd) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    p[i] -= lr * wd * p[i];
    m[i] = b1 * m[i] + (1.0f - b1) * gi;
    v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
    float mh = m[i] / bc1;
    float vh = v[i] / bc2;
    p[i] -= lr * mh / (sqrtf(vh) + eps);
}

// ---------- 梯度范数 ----------
__global__ void norm_kernel(const float* d, size_t n, double* out) {
    __shared__ double sh[RBLOCK];
    double s = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        s += (double)d[i] * (double)d[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

// ---------- dropout ----------
__global__ void dropout_forward_kernel(const float* x, float* y, unsigned char* mask,
                                       size_t n, float p, uint64_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t st = seed ^ (i * 0x9E3779B97F4A7C15ull);
    float u = uniform01(st);
    if (u < p) {
        y[i] = 0.0f;
        mask[i] = 0;
    } else {
        y[i] = x[i] / (1.0f - p);
        mask[i] = 1;
    }
}
__global__ void dropout_backward_kernel(const float* dy, const unsigned char* mask,
                                        float* dx, size_t n, float p) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dx[i] = mask[i] ? dy[i] / (1.0f - p) : 0.0f;
}

// ---------- 初始化 ----------
__global__ void init_normal_kernel(float* d, size_t n, float std, uint64_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t st = seed ^ (i * 0xD1B54A32D192ED03ull);
    d[i] = gauss01(st) * std;
}
__global__ void init_uniform_kernel(float* d, size_t n, float lo, float hi, uint64_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t st = seed ^ (i * 0xD1B54A32D192ED03ull);
    d[i] = lo + (hi - lo) * uniform01(st);
}
__global__ void fill_kernel(float* d, size_t n, float v) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}

inline int blocks_for(size_t n, int threads) { return (int)((n + threads - 1) / threads); }

}  // namespace

void matmul(const float* A, const float* B, float* C, int M, int N, int K, bool ta,
            bool tb) {
    dim3 block(MTH, MTH);
    dim3 grid((N + MTS - 1) / MTS, (M + MTS - 1) / MTS);
    if (!ta && !tb) matmul_kernel<false, false><<<grid, block>>>(A, B, C, M, N, K);
    else if (ta && !tb) matmul_kernel<true, false><<<grid, block>>>(A, B, C, M, N, K);
    else if (!ta && tb) matmul_kernel<false, true><<<grid, block>>>(A, B, C, M, N, K);
    else matmul_kernel<true, true><<<grid, block>>>(A, B, C, M, N, K);
}

void add_bias_inplace(float* C, const float* bias, int M, int N) {
    size_t n = (size_t)M * N;
    add_bias_kernel<<<blocks_for(n, 256), 256>>>(C, bias, M, N);
}
void add_inplace(float* dst, const float* src, size_t n) {
    if (n) add_kernel<<<blocks_for(n, 256), 256>>>(dst, src, n);
}
void add_scaled(float* dst, const float* src, float scale, size_t n) {
    if (n) add_scaled_kernel<<<blocks_for(n, 256), 256>>>(dst, src, scale, n);
}
void scale_inplace(float* dst, float scale, size_t n) {
    if (n) scale_kernel<<<blocks_for(n, 256), 256>>>(dst, scale, n);
}
void sum_rows_add(const float* x, float* out, int M, int N) {
    if (N > 0) sum_rows_kernel<<<blocks_for((size_t)N, 256), 256>>>(x, out, M, N);
}

void softmax_rows(const float* x, float* out, int M, int N) {
    softmax_kernel<<<M, RBLOCK>>>(x, out, N);
}

void cross_entropy_forward(const float* logits, const int* targets, int M, int V,
                           float* loss_out, float* dlogits) {
    ce_kernel<<<M, RBLOCK>>>(logits, targets, V, loss_out, dlogits, 1.0f / (float)M);
}

void layer_norm_forward(const float* x, const float* gamma, const float* beta,
                        float* y, float* mean_out, float* rstd_out, int M, int N,
                        float eps) {
    ln_forward_kernel<<<M, RBLOCK>>>(x, gamma, beta, y, mean_out, rstd_out, N, eps);
}
void layer_norm_backward(const float* dy, const float* x, const float* gamma,
                         const float* mean, const float* rstd, float* dx,
                         float* dgamma, float* dbeta, int M, int N) {
    ln_backward_kernel<<<M, RBLOCK>>>(dy, x, gamma, mean, rstd, dx, dgamma, dbeta, N);
}

void gelu_forward(const float* x, float* y, size_t n) {
    if (n) gelu_forward_kernel<<<blocks_for(n, 256), 256>>>(x, y, n);
}
void gelu_backward(const float* x, const float* dy, float* dx, size_t n) {
    if (n) gelu_backward_kernel<<<blocks_for(n, 256), 256>>>(x, dy, dx, n);
}

void embedding_forward(const float* weight, const int* idx, float* out, int rows, int dim) {
    embed_gather_kernel<<<rows, 128>>>(weight, idx, out, dim);
}
void embedding_backward(const float* dout, const int* idx, float* dweight, int rows,
                        int dim) {
    embed_scatter_kernel<<<rows, 128>>>(dout, idx, dweight, dim);
}

void adam_update(float* param, const float* grad, float* m, float* v, size_t n,
                 float lr, float beta1, float beta2, float eps, int t,
                 float weight_decay, bool decoupled) {
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    int nb = blocks_for(n, 256);
    if (decoupled)
        adamw_kernel<<<nb, 256>>>(param, grad, m, v, n, lr, beta1, beta2, eps, bc1, bc2,
                                  weight_decay);
    else
        adam_kernel<<<nb, 256>>>(param, grad, m, v, n, lr, beta1, beta2, eps, bc1, bc2,
                                 weight_decay);
}

float grad_global_norm(const float* const* grads, const size_t* sizes, int count) {
    // 用双精度标量累加，避免百万级参数下的 float 精度损失。
    double* d_acc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_acc, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_acc, 0, sizeof(double)));
    for (int i = 0; i < count; ++i) {
        if (sizes[i] == 0) continue;
        int nb = (int)std::min<size_t>(blocks_for(sizes[i], 256), 4096);
        norm_kernel<<<nb, 256>>>(grads[i], sizes[i], d_acc);
    }
    double host = 0.0;
    CUDA_CHECK(cudaMemcpy(&host, d_acc, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_acc));
    return (float)sqrt(host);
}

void grad_scale(float* const* grads, const size_t* sizes, int count, float scale) {
    for (int i = 0; i < count; ++i) scale_inplace(grads[i], scale, sizes[i]);
}

void dropout_forward(const float* x, float* y, unsigned char* mask, size_t n, float p,
                     uint64_t seed) {
    if (n) dropout_forward_kernel<<<blocks_for(n, 256), 256>>>(x, y, mask, n, p, seed);
}
void dropout_backward(const float* dy, const unsigned char* mask, float* dx, size_t n,
                      float p) {
    if (n) dropout_backward_kernel<<<blocks_for(n, 256), 256>>>(dy, mask, dx, n, p);
}

void init_normal(float* data, size_t n, float std, uint64_t seed) {
    if (n) init_normal_kernel<<<blocks_for(n, 256), 256>>>(data, n, std, seed);
}
void init_uniform(float* data, size_t n, float lo, float hi, uint64_t seed) {
    if (n) init_uniform_kernel<<<blocks_for(n, 256), 256>>>(data, n, lo, hi, seed);
}
void fill_zero(float* data, size_t n) { fill_value(data, n, 0.0f); }
void fill_value(float* data, size_t n, float v) {
    if (n) fill_kernel<<<blocks_for(n, 256), 256>>>(data, n, v);
}

float host_sum(const float* data, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += data[i];
    return (float)s;
}

// CPU 采样：temperature 缩放 + top-k 截断 + 多项式采样。
int sample_token(const float* logits, int vocab, float temperature, int top_k,
                 uint64_t seed) {
    float t = temperature > 1e-6f ? temperature : 1e-6f;
    std::vector<float> p(vocab);
    for (int i = 0; i < vocab; ++i) p[i] = logits[i] / t;

    if (top_k > 0 && top_k < vocab) {
        std::vector<float> tmp(p);
        std::nth_element(tmp.begin(), tmp.begin() + (vocab - top_k), tmp.end());
        float thresh = tmp[vocab - top_k];
        for (int i = 0; i < vocab; ++i)
            if (p[i] < thresh) p[i] = -FLT_MAX;
    }

    float mx = -FLT_MAX;
    for (float v : p)
        if (v > mx) mx = v;
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (std::isfinite(p[i])) {
            p[i] = std::exp(p[i] - mx);
            sum += p[i];
        } else {
            p[i] = 0.0f;
        }
    }
    if (sum <= 0.0) return 0;

    uint64_t s = seed;
    double u = (double)((splitmix64_host(s) >> 11) * 0x1.0p-53) * sum;
    double acc = 0.0;
    for (int i = 0; i < vocab; ++i) {
        acc += p[i];
        if (acc >= u) return i;
    }
    return vocab - 1;
}
