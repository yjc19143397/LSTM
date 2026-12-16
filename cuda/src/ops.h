#pragma once
// 基础 GPU 算子：矩阵乘、softmax、交叉熵、LayerNorm、GELU、Embedding、Adam、梯度裁剪。
// 约定：全部为 float32、行主序一维数组。
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// C[M,N] = op(A)[M,K] * op(B)[K,N]
//   trans_a=true  -> A 实际形状 [K,M]
//   trans_b=true  -> B 实际形状 [N,K]
void matmul(const float* A, const float* B, float* C, int M, int N, int K,
            bool trans_a, bool trans_b);

void add_bias_inplace(float* C, const float* bias, int M, int N);  // C[i,j] += bias[j]
void add_inplace(float* dst, const float* src, size_t n);          // dst += src
void add_scaled(float* dst, const float* src, float scale, size_t n);  // dst += scale*src
void scale_inplace(float* dst, float scale, size_t n);

// out[j] += sum_i x[i, j]：把一批梯度按列求和，得到 bias 的梯度。
void sum_rows_add(const float* x, float* out, int M, int N);

void softmax_rows(const float* x, float* out, int M, int N);

// 交叉熵：logits[M,V]、targets[M]
//   loss_out 写入平均损失（host 端读取前需同步）
//   dlogits 可选，写入对 logits 的梯度 (softmax - onehot) / M
void cross_entropy_forward(const float* logits, const int* targets, int M, int V,
                           float* loss_out, float* dlogits);

void layer_norm_forward(const float* x, const float* gamma, const float* beta,
                        float* y, float* mean_out, float* rstd_out, int M, int N,
                        float eps);
void layer_norm_backward(const float* dy, const float* x, const float* gamma,
                         const float* mean, const float* rstd, float* dx,
                         float* dgamma, float* dbeta, int M, int N);

void gelu_forward(const float* x, float* y, size_t n);
void gelu_backward(const float* x, const float* dy, float* dx, size_t n);

// Embedding：idx[rows] -> out[rows,dim]；反向用原子加累加（索引可重复）。
void embedding_forward(const float* weight, const int* idx, float* out, int rows,
                       int dim);
void embedding_backward(const float* dout, const int* idx, float* dweight, int rows,
                        int dim);

// Adam / AdamW：decoupled=true 时为 AdamW 解耦权重衰减。
void adam_update(float* param, const float* grad, float* m, float* v, size_t n,
                 float lr, float beta1, float beta2, float eps, int t,
                 float weight_decay, bool decoupled);

// 梯度全局范数（L2）。用 double 累加保证精度。
float grad_global_norm(const float* const* grads, const size_t* sizes, int count);
void grad_scale(float* const* grads, const size_t* sizes, int count, float scale);

// 倒置 dropout：训练时掩码为 1/(1-p)，推理时不调用。
void dropout_forward(const float* x, float* y, unsigned char* mask, size_t n,
                     float p, uint64_t seed);
void dropout_backward(const float* dy, const unsigned char* mask, float* dx,
                      size_t n, float p);

// 主机端采样：temperature 缩放 + top-k 截断 + 多项式采样，返回 token id。
int sample_token(const float* logits, int vocab, float temperature, int top_k,
                 uint64_t seed);

// 初始化
void init_normal(float* data, size_t n, float std, uint64_t seed);
void init_uniform(float* data, size_t n, float lo, float hi, uint64_t seed);
void fill_zero(float* data, size_t n);
void fill_value(float* data, size_t n, float value);

// 主机端辅助
float host_sum(const float* data, size_t n);
