// GPT 的实现：包含手写因果自注意力（前向 + 反向）与 Pre-LN Transformer 反向传播。
#include "gpt.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.h"
#include "ops.h"

namespace {

// 轻量随机数：仅用于 dropout 掩码，保证可复现。
__device__ inline float rnd01(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 11) * 0x1.0p-53);
}

__global__ void add_pos_emb_kernel(float* __restrict__ x, const float* __restrict__ pos,
                                   int C, int T, int B) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * T * C) return;
    int e = (int)(idx % C);
    int row = (int)(idx / C);      // row = b * T + t
    int t = row % T;
    x[idx] += pos[(size_t)t * C + e];
}

__global__ void pos_emb_backward_kernel(const float* __restrict__ dx,
                                        float* __restrict__ dpos, int C, int T, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int t = idx / C, e = idx % C;
    float acc = 0.0f;
    for (int b = 0; b < B; ++b) acc += dx[(size_t)(b * T + t) * C + e];
    dpos[idx] += acc;
}

// ---------------- 因果自注意力 ----------------
// 布局：qkv 为 (B*T, 3C)，行号 = b*T+t；第 h 个头的维度区间为 [h*d, (h+1)*d)。
__global__ void attn_forward_kernel(const float* __restrict__ qkv,
                                    float* __restrict__ out, float* __restrict__ probs,
                                    unsigned char* __restrict__ mask, int T, int C, int nh,
                                    float scale, float p, uint64_t seed) {
    const int d = C / nh;
    const int bh = blockIdx.x;
    const int i = blockIdx.y;
    const int b = bh / nh;
    const int h = bh % nh;
    const size_t stride = (size_t)3 * C;

    extern __shared__ float sh[];
    float* qs = sh;      // d
    float* s = sh + d;   // T
    __shared__ float red[128];

    const float* q = qkv + (size_t)(b * T + i) * stride + (size_t)h * d;
    for (int e = threadIdx.x; e < d; e += blockDim.x) qs[e] = q[e];
    __syncthreads();

    // 打分（只算 j <= i 的因果部分）
    for (int j = threadIdx.x; j <= i; j += blockDim.x) {
        const float* kj = qkv + (size_t)(b * T + j) * stride + C + (size_t)h * d;
        float acc = 0.0f;
        for (int e = 0; e < d; ++e) acc += qs[e] * kj[e];
        s[j] = acc * scale;
    }
    __syncthreads();

    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) mx = fmaxf(mx, s[j]);
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();

    float sum = 0.0f;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) {
        float e = expf(s[j] - mx);
        s[j] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    sum = red[0];
    __syncthreads();

    // 保存概率（未做 dropout 的版本，反向的 softmax 需要它）
    float* prow = probs + ((size_t)bh * T + i) * T;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        float pv = (j <= i) ? s[j] / sum : 0.0f;
        prow[j] = pv;
        s[j] = pv;
    }
    __syncthreads();

    if (mask != nullptr) {
        unsigned char* mrow = mask + ((size_t)bh * T + i) * T;
        const float keep = 1.0f - p;
        const uint64_t base = seed ^ ((uint64_t)bh * 1000003ull) ^ ((uint64_t)i << 20);
        for (int j = threadIdx.x; j < T; j += blockDim.x) {
            bool kept = (j <= i) && (rnd01(base ^ (uint64_t)j) >= p);
            mrow[j] = kept ? 1 : 0;
            s[j] = kept ? s[j] / keep : 0.0f;
        }
        __syncthreads();
    }

    float* orow = out + (size_t)(b * T + i) * C + (size_t)h * d;
    for (int e = threadIdx.x; e < d; e += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float w = s[j];
            if (w == 0.0f) continue;
            acc += w * qkv[(size_t)(b * T + j) * stride + 2 * size_t(C) + (size_t)h * d + e];
        }
        orow[e] = acc;
    }
}

// d_v[j] = sum_{i>=j} P[i,j] * d_out[i]
__global__ void attn_backward_dv_kernel(const float* __restrict__ probs,
                                        const unsigned char* __restrict__ mask,
                                        const float* __restrict__ dout, int T, int C,
                                        int nh, float inv_keep, float* __restrict__ dqkv) {
    const int d = C / nh;
    const int bh = blockIdx.x;
    const int j = blockIdx.y;
    const int b = bh / nh;
    const int h = bh % nh;
    for (int e = threadIdx.x; e < d; e += blockDim.x) {
        float acc = 0.0f;
        for (int i = j; i < T; ++i) {
            size_t pi = ((size_t)bh * T + i) * T + j;
            if (mask != nullptr && !mask[pi]) continue;
            acc += probs[pi] * dout[(size_t)(b * T + i) * C + (size_t)h * d + e];
        }
        dqkv[(size_t)(b * T + j) * 3 * C + 2 * size_t(C) + (size_t)h * d + e] =
            mask != nullptr ? acc * inv_keep : acc;
    }
}

// dS 与 d_q：dS 会覆盖 probs 中对应行（因此必须在 d_v 之后调用）。
__global__ void attn_backward_ds_dq_kernel(float* __restrict__ probs,
                                           const unsigned char* __restrict__ mask,
                                           const float* __restrict__ dout,
                                           const float* __restrict__ qkv, int T, int C,
                                           int nh, float scale, float inv_keep,
                                           float* __restrict__ dqkv) {
    const int d = C / nh;
    const int bh = blockIdx.x;
    const int i = blockIdx.y;
    const int b = bh / nh;
    const int h = bh % nh;
    const size_t stride = (size_t)3 * C;

    extern __shared__ float sh[];
    float* dp = sh;             // T
    __shared__ float red[128];

    const float* dout_i = dout + (size_t)(b * T + i) * C + (size_t)h * d;
    float* prow = probs + ((size_t)bh * T + i) * T;
    const unsigned char* mrow = mask ? mask + ((size_t)bh * T + i) * T : nullptr;

    // dP[j] = dot(d_out_i, v_j)，并按 dropout 掩码缩放
    for (int j = threadIdx.x; j <= i; j += blockDim.x) {
        const float* vj = qkv + (size_t)(b * T + j) * stride + 2 * size_t(C) + (size_t)h * d;
        float acc = 0.0f;
        for (int e = 0; e < d; ++e) acc += dout_i[e] * vj[e];
        if (mrow != nullptr) acc = mrow[j] ? acc * inv_keep : 0.0f;
        dp[j] = acc;
    }
    __syncthreads();

    // rowsum = sum_j P_j * dP_j
    float rs = 0.0f;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) rs += prow[j] * dp[j];
    red[threadIdx.x] = rs;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    rs = red[0];
    __syncthreads();

    // dS[j] = P_j * (dP_j - rowsum)
    for (int j = threadIdx.x; j <= i; j += blockDim.x) dp[j] = prow[j] * (dp[j] - rs);
    __syncthreads();
    for (int j = threadIdx.x; j < T; j += blockDim.x) prow[j] = (j <= i) ? dp[j] : 0.0f;
    __syncthreads();

    // d_q = scale * sum_j dS_j * k_j
    float* dq = dqkv + (size_t)(b * T + i) * stride + (size_t)h * d;
    for (int e = threadIdx.x; e < d; e += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float w = dp[j];
            if (w == 0.0f) continue;
            acc += w * qkv[(size_t)(b * T + j) * stride + C + (size_t)h * d + e];
        }
        dq[e] = acc * scale;
    }
}

// d_k[j] = scale * sum_{i>=j} dS[i,j] * q_i
__global__ void attn_backward_dk_kernel(const float* __restrict__ ds,
                                        const float* __restrict__ qkv, int T, int C,
                                        int nh, float scale, float* __restrict__ dqkv) {
    const int d = C / nh;
    const int bh = blockIdx.x;
    const int j = blockIdx.y;
    const int b = bh / nh;
    const int h = bh % nh;
    const size_t stride = (size_t)3 * C;
    float* dk = dqkv + (size_t)(b * T + j) * stride + C + (size_t)h * d;
    for (int e = threadIdx.x; e < d; e += blockDim.x) {
        float acc = 0.0f;
        for (int i = j; i < T; ++i) {
            float w = ds[((size_t)bh * T + i) * T + j];
            if (w == 0.0f) continue;
            acc += w * qkv[(size_t)(b * T + i) * stride + (size_t)h * d + e];
        }
        dk[e] = acc * scale;
    }
}

}  // namespace

GPTBlock::GPTBlock(int C)
    : ln1_g(C), ln1_b(C),
      qkv_w((size_t)3 * C * C), qkv_b((size_t)3 * C),
      proj_w((size_t)C * C), proj_b((size_t)C),
      ln2_g(C), ln2_b(C),
      fc_w((size_t)4 * C * C), fc_b((size_t)4 * C),
      fc2_w((size_t)4 * C * C), fc2_b((size_t)C) {}

std::vector<Param*> GPTBlock::params() {
    return {&ln1_g, &ln1_b, &qkv_w, &qkv_b,    &proj_w, &proj_b,
            &ln2_g, &ln2_b, &fc_w,  &fc_b,     &fc2_w,  &fc2_b};
}

size_t GPTConfig::estimate_memory(int batch_size) const {
    const size_t C = (size_t)n_embd;
    const size_t N = (size_t)batch_size * block_size;
    size_t floats = 0;
    // 每层激活：x_in, x1, ln1_out, qkv(3C), attn_out, ln2_out, h1_pre(4C)
    floats += (size_t)n_layer * N * (12 * C);
    // 注意力概率
    floats += (size_t)n_layer * batch_size * n_head * block_size * block_size;
    // 参数 + 梯度 + Adam 一阶/二阶矩
    size_t p = (size_t)vocab_size * C + (size_t)block_size * C + (size_t)n_layer * (12 * C * C + 13 * C);
    floats += 4 * p;
    // 反向临时区
    floats += 10 * N * C + 2 * N * 4 * C;
    return floats * sizeof(float);
}

GPT::GPT(const GPTConfig& cfg, uint64_t seed) : cfg_(cfg) {
    const int C = cfg_.n_embd, V = cfg_.vocab_size;
    tok_emb_ = Param((size_t)V * C);
    pos_emb_ = Param((size_t)cfg_.block_size * C);
    lnf_g_ = Param(C);
    lnf_b_ = Param(C);

    for (int l = 0; l < cfg_.n_layer; ++l)
        blocks_.emplace_back(new GPTBlock(C));

    // 与 Python 版一致：线性层/嵌入用 N(0, 0.02)，bias 置零，LayerNorm 用 1/0。
    init_normal(tok_emb_.data(), tok_emb_.size(), 0.02f, seed + 1);
    init_normal(pos_emb_.data(), pos_emb_.size(), 0.02f, seed + 2);
    fill_value(lnf_g_.data(), lnf_g_.size(), 1.0f);
    fill_zero(lnf_b_.data(), lnf_b_.size());

    for (int l = 0; l < cfg_.n_layer; ++l) {
        GPTBlock& b = *blocks_[l];
        uint64_t s = seed + 100 + (uint64_t)l * 31;
        fill_value(b.ln1_g.data(), b.ln1_g.size(), 1.0f);
        fill_zero(b.ln1_b.data(), b.ln1_b.size());
        fill_value(b.ln2_g.data(), b.ln2_g.size(), 1.0f);
        fill_zero(b.ln2_b.data(), b.ln2_b.size());
        init_normal(b.qkv_w.data(), b.qkv_w.size(), 0.02f, s + 1);
        fill_zero(b.qkv_b.data(), b.qkv_b.size());
        init_normal(b.proj_w.data(), b.proj_w.size(), 0.02f, s + 2);
        fill_zero(b.proj_b.data(), b.proj_b.size());
        init_normal(b.fc_w.data(), b.fc_w.size(), 0.02f, s + 3);
        fill_zero(b.fc_b.data(), b.fc_b.size());
        init_normal(b.fc2_w.data(), b.fc2_w.size(), 0.02f, s + 4);
        fill_zero(b.fc2_b.data(), b.fc2_b.size());
    }
}

std::vector<Param*> GPT::params() {
    std::vector<Param*> out = {&tok_emb_, &pos_emb_};
    for (auto& b : blocks_)
        for (Param* p : b->params()) out.push_back(p);
    out.push_back(&lnf_g_);
    out.push_back(&lnf_b_);
    return out;
}

size_t GPT::num_params() const {
    size_t n = 0;
    for (const Param* p : const_cast<GPT*>(this)->params()) n += p->size();
    return n;
}

void GPT::zero_grad() {
    for (Param* p : params()) p->zero_grad();
}

void GPT::ensure_buffers(int B, int T) {
    if (B <= cap_B_ && T <= cap_T_) {
        cur_B_ = B;
        cur_T_ = T;
        return;
    }
    cap_B_ = std::max(B, cap_B_);
    cap_T_ = std::max(T, cap_T_);
    cur_B_ = B;
    cur_T_ = T;

    const int C = cfg_.n_embd, V = cfg_.vocab_size, nh = cfg_.n_head;
    const int Tmax = cap_T_;
    const size_t N = (size_t)cap_B_ * Tmax;
    const size_t attn_elems = (size_t)cap_B_ * nh * Tmax * Tmax;

    cache_.clear();
    cache_.resize(cfg_.n_layer);
    for (auto& c : cache_) {
        c.x_in.allocate(N * C);
        c.x1.allocate(N * C);
        c.ln1_out.allocate(N * C);
        c.qkv.allocate(N * 3 * C);
        c.probs.allocate(attn_elems);
        c.amask.allocate(attn_elems);
        c.attn_out.allocate(N * C);
        c.h2_mask.allocate(N * C);
        c.ln2_out.allocate(N * C);
        c.h1_pre.allocate(N * 4 * C);
        c.ln1_mean.allocate(N);
        c.ln1_rstd.allocate(N);
        c.ln2_mean.allocate(N);
        c.ln2_rstd.allocate(N);
    }

    x_.allocate(N * C);
    xdrop_.allocate(N * C);
    x_mask_.allocate(N * C);
    xf_.allocate(N * C);
    lnf_mean_.allocate(N);
    lnf_rstd_.allocate(N);
    logits_.allocate(N * V);
    dlogits_.allocate(N * V);
    loss_.allocate(1);

    dx_.allocate(N * C);
    t1_.allocate(N * C);
    t2_.allocate(N * C);
    h1_.allocate(N * 4 * C);
    dh1_.allocate(N * 4 * C);
    dqkv_.allocate(N * 3 * C);
    dw_.allocate(std::max((size_t)V * C, (size_t)4 * C * C));
}

float GPT::forward(const int* d_idx, const int* d_targets, int B, int T, float dropout_p,
                   bool train) {
    if (T > cfg_.block_size) {
        fprintf(stderr, "[错误] 序列长度 %d 超过 block_size %d\n", T, cfg_.block_size);
        std::exit(EXIT_FAILURE);
    }
    ensure_buffers(B, T);
    const int C = cfg_.n_embd, V = cfg_.vocab_size, nh = cfg_.n_head, d = cfg_.head_dim();
    const int N = B * T;
    const float scale = 1.0f / std::sqrt((float)d);
    cur_idx_ = d_idx;
    last_dropout_p_ = dropout_p;

    // 1) 词嵌入 + 位置嵌入 + dropout
    embedding_forward(tok_emb_.data(), d_idx, x_.data(), N, C);
    add_pos_emb_kernel<<<ceil_div(N * C, 256), 256>>>(x_.data(), pos_emb_.data(), C, T, B);
    if (dropout_p > 0.0f) {
        dropout_forward(x_.data(), xdrop_.data(), x_mask_.data(), (size_t)N * C, dropout_p,
                        step_ * 104729 + 7);
    } else {
        CUDA_CHECK(cudaMemcpy(xdrop_.data(), x_.data(), (size_t)N * C * sizeof(float),
                              cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaMemcpy(x_.data(), xdrop_.data(), (size_t)N * C * sizeof(float),
                          cudaMemcpyDeviceToDevice));

    const size_t attn_elems = (size_t)B * nh * T * T;
    const size_t shmem = (size_t)(T + d) * sizeof(float);

    // 2) 逐层前向
    for (int l = 0; l < cfg_.n_layer; ++l) {
        GPTBlock& blk = *blocks_[l];
        LayerCache& c = cache_[l];

        CUDA_CHECK(cudaMemcpy(c.x_in.data(), x_.data(), (size_t)N * C * sizeof(float),
                              cudaMemcpyDeviceToDevice));
        layer_norm_forward(x_.data(), blk.ln1_g.data(), blk.ln1_b.data(), c.ln1_out.data(),
                           c.ln1_mean.data(), c.ln1_rstd.data(), N, C, 1e-5f);
        matmul(c.ln1_out.data(), blk.qkv_w.data(), c.qkv.data(), N, 3 * C, C, false, true);
        add_bias_inplace(c.qkv.data(), blk.qkv_b.data(), N, 3 * C);

        attn_forward_kernel<<<dim3(B * nh, T), 128, shmem>>>(
            c.qkv.data(), c.attn_out.data(), c.probs.data(),
            dropout_p > 0.0f ? c.amask.data() : nullptr, T, C, nh, scale, dropout_p,
            step_ * 7919 + (uint64_t)l);

        matmul(c.attn_out.data(), blk.proj_w.data(), t1_.data(), N, C, C, false, true);
        add_bias_inplace(t1_.data(), blk.proj_b.data(), N, C);
        add_inplace(x_.data(), t1_.data(), (size_t)N * C);
        CUDA_CHECK(cudaMemcpy(c.x1.data(), x_.data(), (size_t)N * C * sizeof(float),
                              cudaMemcpyDeviceToDevice));

        layer_norm_forward(x_.data(), blk.ln2_g.data(), blk.ln2_b.data(), c.ln2_out.data(),
                           c.ln2_mean.data(), c.ln2_rstd.data(), N, C, 1e-5f);
        matmul(c.ln2_out.data(), blk.fc_w.data(), c.h1_pre.data(), N, 4 * C, C, false, true);
        add_bias_inplace(c.h1_pre.data(), blk.fc_b.data(), N, 4 * C);
        gelu_forward(c.h1_pre.data(), h1_.data(), (size_t)N * 4 * C);
        matmul(h1_.data(), blk.fc2_w.data(), t1_.data(), N, C, 4 * C, false, true);
        add_bias_inplace(t1_.data(), blk.fc2_b.data(), N, C);

        if (dropout_p > 0.0f) {
            dropout_forward(t1_.data(), t2_.data(), c.h2_mask.data(), (size_t)N * C,
                            dropout_p, step_ * 31337 + (uint64_t)l + 11);
        } else {
            CUDA_CHECK(cudaMemcpy(t2_.data(), t1_.data(), (size_t)N * C * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }
        add_inplace(x_.data(), t2_.data(), (size_t)N * C);
    }
    static_cast<void>(attn_elems);

    // 3) 输出层
    layer_norm_forward(x_.data(), lnf_g_.data(), lnf_b_.data(), xf_.data(),
                       lnf_mean_.data(), lnf_rstd_.data(), N, C, 1e-5f);
    matmul(xf_.data(), tok_emb_.data(), logits_.data(), N, V, C, false, true);

    if (d_targets == nullptr) return 0.0f;

    loss_.zero();
    cross_entropy_forward(logits_.data(), d_targets, N, V, loss_.data(),
                          train ? dlogits_.data() : nullptr);
    float host_loss = 0.0f;
    loss_.copy_to_host(&host_loss, 1);
    return host_loss;
}

void GPT::backward() {
    const int C = cfg_.n_embd, V = cfg_.vocab_size, nh = cfg_.n_head, d = cfg_.head_dim();
    const int B = cur_B_, T = cur_T_;
    const int N = B * T;
    const float scale = 1.0f / std::sqrt((float)d);
    const float p = last_dropout_p_;
    const size_t shmem = (size_t)(T + d) * sizeof(float);

    // 输出层（与词嵌入共享权重）
    matmul(dlogits_.data(), xf_.data(), dw_.data(), V, C, N, true, false);
    add_scaled(tok_emb_.grad_ptr(), dw_.data(), 1.0f, (size_t)V * C);
    matmul(dlogits_.data(), tok_emb_.data(), dx_.data(), N, C, V, false, false);

    // LN_f 反向（dy 与 dx 共用同一缓冲，kernel 内部先读后写）
    layer_norm_backward(dx_.data(), x_.data(), lnf_g_.data(), lnf_mean_.data(),
                        lnf_rstd_.data(), dx_.data(), lnf_g_.grad_ptr(), lnf_b_.grad_ptr(),
                        N, C);

    for (int l = cfg_.n_layer - 1; l >= 0; --l) {
        GPTBlock& blk = *blocks_[l];
        LayerCache& c = cache_[l];

        // ---- MLP 分支 ----
        if (p > 0.0f) {
            dropout_backward(dx_.data(), c.h2_mask.data(), t1_.data(), (size_t)N * C, p);
        } else {
            CUDA_CHECK(cudaMemcpy(t1_.data(), dx_.data(), (size_t)N * C * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }
        gelu_forward(c.h1_pre.data(), h1_.data(), (size_t)N * 4 * C);  // 重算 gelu 输出
        matmul(t1_.data(), h1_.data(), dw_.data(), C, 4 * C, N, true, false);
        add_scaled(blk.fc2_w.grad_ptr(), dw_.data(), 1.0f, (size_t)C * 4 * C);
        sum_rows_add(t1_.data(), blk.fc2_b.grad_ptr(), N, C);
        matmul(t1_.data(), blk.fc2_w.data(), dh1_.data(), N, 4 * C, C, false, false);
        gelu_backward(c.h1_pre.data(), dh1_.data(), dh1_.data(), (size_t)N * 4 * C);

        matmul(dh1_.data(), c.ln2_out.data(), dw_.data(), 4 * C, C, N, true, false);
        add_scaled(blk.fc_w.grad_ptr(), dw_.data(), 1.0f, (size_t)4 * C * C);
        sum_rows_add(dh1_.data(), blk.fc_b.grad_ptr(), N, 4 * C);
        matmul(dh1_.data(), blk.fc_w.data(), t1_.data(), N, C, 4 * C, false, false);

        layer_norm_backward(t1_.data(), c.x1.data(), blk.ln2_g.data(), c.ln2_mean.data(),
                            c.ln2_rstd.data(), t1_.data(), blk.ln2_g.grad_ptr(),
                            blk.ln2_b.grad_ptr(), N, C);
        add_inplace(dx_.data(), t1_.data(), (size_t)N * C);

        // ---- 注意力分支 ----
        matmul(dx_.data(), c.attn_out.data(), dw_.data(), C, C, N, true, false);
        add_scaled(blk.proj_w.grad_ptr(), dw_.data(), 1.0f, (size_t)C * C);
        sum_rows_add(dx_.data(), blk.proj_b.grad_ptr(), N, C);
        matmul(dx_.data(), blk.proj_w.data(), t1_.data(), N, C, C, false, false);

        const float inv_keep = 1.0f / (1.0f - p);
        const unsigned char* amask = p > 0.0f ? c.amask.data() : nullptr;
        attn_backward_dv_kernel<<<dim3(B * nh, T), 128>>>(
            c.probs.data(), amask, t1_.data(), T, C, nh, inv_keep, dqkv_.data());
        attn_backward_ds_dq_kernel<<<dim3(B * nh, T), 128, shmem>>>(
            c.probs.data(), amask, t1_.data(), c.qkv.data(), T, C, nh, scale, inv_keep,
            dqkv_.data());
        attn_backward_dk_kernel<<<dim3(B * nh, T), 128>>>(
            c.probs.data(), c.qkv.data(), T, C, nh, scale, dqkv_.data());

        matmul(dqkv_.data(), c.ln1_out.data(), dw_.data(), 3 * C, C, N, true, false);
        add_scaled(blk.qkv_w.grad_ptr(), dw_.data(), 1.0f, (size_t)3 * C * C);
        sum_rows_add(dqkv_.data(), blk.qkv_b.grad_ptr(), N, 3 * C);
        matmul(dqkv_.data(), blk.qkv_w.data(), t1_.data(), N, C, 3 * C, false, false);

        layer_norm_backward(t1_.data(), c.x_in.data(), blk.ln1_g.data(), c.ln1_mean.data(),
                            c.ln1_rstd.data(), t1_.data(), blk.ln1_g.grad_ptr(),
                            blk.ln1_b.grad_ptr(), N, C);
        add_inplace(dx_.data(), t1_.data(), (size_t)N * C);
    }

    // 嵌入层反向
    if (p > 0.0f) {
        dropout_backward(dx_.data(), x_mask_.data(), t1_.data(), (size_t)N * C, p);
        pos_emb_backward_kernel<<<ceil_div(T * C, 256), 256>>>(t1_.data(),
                                                               pos_emb_.grad_ptr(), C, T, B);
        embedding_backward(t1_.data(), cur_idx_, tok_emb_.grad_ptr(), N, C);
    } else {
        pos_emb_backward_kernel<<<ceil_div(T * C, 256), 256>>>(dx_.data(),
                                                               pos_emb_.grad_ptr(), C, T, B);
        embedding_backward(dx_.data(), cur_idx_, tok_emb_.grad_ptr(), N, C);
    }
}

std::vector<float> GPT::last_logits(int B, int T) const {
    std::vector<float> out((size_t)B * cfg_.vocab_size);
    CUDA_CHECK(cudaMemcpy2D(out.data(), (size_t)cfg_.vocab_size * sizeof(float),
                            logits_.data() + (size_t)(T - 1) * cfg_.vocab_size,
                            (size_t)T * cfg_.vocab_size * sizeof(float),
                            (size_t)cfg_.vocab_size * sizeof(float), B,
                            cudaMemcpyDeviceToHost));
    return out;
}
