// 手写 LSTM 的前向与 BPTT 反向传播。
// 教学取向：把每个时间步拆成若干个标准算子调用，逻辑与 Python 版一一对应。
#include "lstm.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.h"
#include "ops.h"

namespace {

// 单步前向：gates = gx + gh（两者都已含 bias），再算 c/h。
// 线程映射：一个线程负责一个 (batch, 通道)，同时处理 4 个门。
__global__ void lstm_cell_forward_kernel(const float* __restrict__ gx,
                                         const float* __restrict__ gh,
                                         const float* __restrict__ c_prev,
                                         float* __restrict__ c_out,
                                         float* __restrict__ h_out,
                                         float* __restrict__ gates_out, int B, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int b = idx / H;
    int j = idx % H;
    int base = b * 4 * H + j;

    float pi = gx[base] + gh[base];
    float pf = gx[base + H] + gh[base + H];
    float pg = gx[base + 2 * H] + gh[base + 2 * H];
    float po = gx[base + 3 * H] + gh[base + 3 * H];
    gates_out[base] = pi;
    gates_out[base + H] = pf;
    gates_out[base + 2 * H] = pg;
    gates_out[base + 3 * H] = po;

    float i = 1.0f / (1.0f + expf(-pi));
    float f = 1.0f / (1.0f + expf(-pf));
    float g = tanhf(pg);
    float o = 1.0f / (1.0f + expf(-po));

    float c = f * c_prev[idx] + i * g;
    c_out[idx] = c;
    h_out[idx] = o * tanhf(c);
}

// 单步反向：由 dh（含下一时刻回传）与 dc（来自 t+1）算出四个门的梯度。
__global__ void lstm_cell_backward_kernel(const float* __restrict__ gates,
                                          const float* __restrict__ c,
                                          const float* __restrict__ c_prev,
                                          const float* __restrict__ dh,
                                          const float* __restrict__ dc,
                                          float* __restrict__ dgates,
                                          float* __restrict__ dc_prev, int B, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int b = idx / H;
    int j = idx % H;
    int base = b * 4 * H + j;

    float i = 1.0f / (1.0f + expf(-gates[base]));
    float f = 1.0f / (1.0f + expf(-gates[base + H]));
    float g = tanhf(gates[base + 2 * H]);
    float o = 1.0f / (1.0f + expf(-gates[base + 3 * H]));

    float tc = tanhf(c[idx]);
    float dhv = dh[idx];

    float dct = dc[idx] + dhv * o * (1.0f - tc * tc);
    float d_do = dhv * tc;
    float d_di = dct * g;
    float d_df = dct * c_prev[idx];
    float d_dg = dct * i;

    dc_prev[idx] = dct * f;

    dgates[base] = d_di * i * (1.0f - i);
    dgates[base + H] = d_df * f * (1.0f - f);
    dgates[base + 2 * H] = d_dg * (1.0f - g * g);
    dgates[base + 3 * H] = d_do * o * (1.0f - o);
}

}  // namespace

LSTMLayer::LSTMLayer(int in, int hid)
    : W_ih((size_t)4 * hid * in),
      b_ih((size_t)4 * hid),
      W_hh((size_t)4 * hid * hid),
      b_hh((size_t)4 * hid),
      input_size(in),
      hidden(hid) {}

CharLSTM::CharLSTM(int vocab_size, int d_model, int hidden, int num_layers, uint64_t seed)
    : vocab_(vocab_size),
      d_model_(d_model),
      hidden_(hidden),
      num_layers_(num_layers),
      emb_((size_t)vocab_size * d_model),
      head_w_((size_t)vocab_size * hidden),
      head_b_((size_t)vocab_size) {
    // 与 PyTorch 默认初始化对齐：Embedding 用 N(0,1)，Linear 用 U(±1/sqrt(fan_in))。
    init_normal(emb_.data(), emb_.size(), 1.0f, seed + 1);

    for (int l = 0; l < num_layers_; ++l) {
        int in = (l == 0) ? d_model_ : hidden_;
        layers_.emplace_back(new LSTMLayer(in, hidden_));
        LSTMLayer& ly = *layers_.back();
        float bi = 1.0f / std::sqrt((float)in);
        float bh = 1.0f / std::sqrt((float)hidden_);
        uint64_t s = seed + 10 + (uint64_t)l * 7;
        init_uniform(ly.W_ih.data(), ly.W_ih.size(), -bi, bi, s);
        init_uniform(ly.b_ih.data(), ly.b_ih.size(), -bi, bi, s + 1);
        init_uniform(ly.W_hh.data(), ly.W_hh.size(), -bh, bh, s + 2);
        init_uniform(ly.b_hh.data(), ly.b_hh.size(), -bh, bh, s + 3);
    }
    float hb = 1.0f / std::sqrt((float)hidden_);
    init_uniform(head_w_.data(), head_w_.size(), -hb, hb, seed + 100);
    init_uniform(head_b_.data(), head_b_.size(), -hb, hb, seed + 101);
}

std::vector<Param*> CharLSTM::params() {
    std::vector<Param*> out = {&emb_, &head_w_, &head_b_};
    for (auto& ly : layers_)
        for (Param* p : ly->params()) out.push_back(p);
    return out;
}

void CharLSTM::zero_grad() {
    for (Param* p : params()) p->zero_grad();
}

void CharLSTM::ensure_buffers(int T, int B) {
    if (T <= cap_T_ && B <= cap_B_) {
        cur_T_ = T;
        cur_B_ = B;
        return;
    }
    // 只增不减：生成阶段 T 会逐步变长，避免每步都重新分配。
    cap_T_ = std::max(T, cap_T_);
    cap_B_ = std::max(B, cap_B_);
    cur_T_ = T;
    cur_B_ = B;
    const size_t TB = (size_t)cap_T_ * cap_B_;
    const int D = d_model_, H = hidden_;
    const int Hmax = std::max(D, H);

    x_emb_.allocate(TB * D);
    x0_.allocate(TB * D);
    drop_mask_.allocate(TB * D);
    gates_.resize(num_layers_);
    cell_.resize(num_layers_);
    hid_.resize(num_layers_);
    for (int l = 0; l < num_layers_; ++l) {
        gates_[l].allocate(TB * 4 * H);
        cell_[l].allocate(TB * H);
        hid_[l].allocate(TB * H);
    }
    logits_.allocate(TB * vocab_);
    dlogits_.allocate(TB * vocab_);
    loss_.allocate(1);
    d_above_.allocate(TB * Hmax);
    d_below_.allocate(TB * Hmax);

    gx_.allocate((size_t)B * 4 * H);
    gh_.allocate((size_t)B * 4 * H);
    dgates_.allocate((size_t)B * 4 * H);
    dh_next_.allocate((size_t)B * H);
    dc_cur_.allocate((size_t)B * H);
    dc_out_.allocate((size_t)B * H);
    d_zero_.allocate_zero((size_t)B * H);
    tmp_w_.allocate((size_t)4 * H * std::max(H, D));
    tmp_head_.allocate((size_t)vocab_ * H);
}

float CharLSTM::forward(const int* d_idx, const int* d_targets, int T, int B,
                        float dropout_p, bool train) {
    ensure_buffers(T, B);
    const int D = d_model_, H = hidden_, V = vocab_;
    const size_t TB = (size_t)T * B;
    cur_idx_ = d_idx;
    last_dropout_p_ = dropout_p;

    // 1) Embedding + Dropout
    embedding_forward(emb_.data(), d_idx, x_emb_.data(), (int)TB, D);
    if (dropout_p > 0.0f) {
        dropout_forward(x_emb_.data(), x0_.data(), drop_mask_.data(), TB * D, dropout_p,
                        step_ * 7919 + 17);
    } else {
        CUDA_CHECK(cudaMemcpy(x0_.data(), x_emb_.data(), TB * D * sizeof(float),
                              cudaMemcpyDeviceToDevice));
    }

    // 2) 逐层、逐时间步展开
    for (int l = 0; l < num_layers_; ++l) {
        LSTMLayer& ly = *layers_[l];
        const int in = ly.input_size;
        const float* xin = (l == 0) ? x0_.data() : hid_[l - 1].data();
        float* gates = gates_[l].data();
        float* cell = cell_[l].data();
        float* hid = hid_[l].data();
        for (int t = 0; t < T; ++t) {
            const float* x_t = xin + (size_t)t * B * in;
            const float* h_prev =
                (t > 0) ? hid + (size_t)(t - 1) * B * H : d_zero_.data();
            const float* c_prev =
                (t > 0) ? cell + (size_t)(t - 1) * B * H : d_zero_.data();

            matmul(x_t, ly.W_ih.data(), gx_.data(), B, 4 * H, in, false, true);
            add_bias_inplace(gx_.data(), ly.b_ih.data(), B, 4 * H);
            matmul(h_prev, ly.W_hh.data(), gh_.data(), B, 4 * H, H, false, true);
            add_bias_inplace(gh_.data(), ly.b_hh.data(), B, 4 * H);
            lstm_cell_forward_kernel<<<ceil_div(B * H, 256), 256>>>(
                gx_.data(), gh_.data(), c_prev, cell + (size_t)t * B * H,
                hid + (size_t)t * B * H, gates + (size_t)t * B * 4 * H, B, H);
        }
    }

    // 3) 输出层：把 (T,B,H) 视作 (T*B, H) 一次算完
    const float* h_top = hid_[num_layers_ - 1].data();
    matmul(h_top, head_w_.data(), logits_.data(), (int)TB, V, H, false, true);
    add_bias_inplace(logits_.data(), head_b_.data(), (int)TB, V);

    if (d_targets == nullptr) return 0.0f;

    loss_.zero();
    cross_entropy_forward(logits_.data(), d_targets, (int)TB, V, loss_.data(),
                          train ? dlogits_.data() : nullptr);
    float host_loss = 0.0f;
    loss_.copy_to_host(&host_loss, 1);
    return host_loss;
}

void CharLSTM::backward() {
    const int D = d_model_, H = hidden_, V = vocab_;
    const int T = cur_T_, B = cur_B_;
    const size_t TB = (size_t)T * B;

    const float* h_top = hid_[num_layers_ - 1].data();
    float* d_above = d_above_.data();
    float* d_below = d_below_.data();

    // 输出层反向：logits = h_top @ W^T + b
    matmul(dlogits_.data(), h_top, tmp_head_.data(), V, H, (int)TB, true, false);
    add_scaled(head_w_.grad_ptr(), tmp_head_.data(), 1.0f, (size_t)V * H);
    sum_rows_add(dlogits_.data(), head_b_.grad_ptr(), (int)TB, V);
    matmul(dlogits_.data(), head_w_.data(), d_above, (int)TB, H, V, false, false);

    // 逐层 BPTT
    for (int l = num_layers_ - 1; l >= 0; --l) {
        LSTMLayer& ly = *layers_[l];
        const int in = ly.input_size;
        const float* xin = (l == 0) ? x0_.data() : hid_[l - 1].data();
        const float* gates = gates_[l].data();
        const float* cell = cell_[l].data();
        const float* hid = hid_[l].data();

        dh_next_.zero();
        dc_cur_.zero();
        dc_out_.zero();
        float* dc_in = dc_cur_.data();
        float* dc_write = dc_out_.data();
        for (int t = T - 1; t >= 0; --t) {
            const float* x_t = xin + (size_t)t * B * in;
            const float* h_prev =
                (t > 0) ? hid + (size_t)(t - 1) * B * H : d_zero_.data();
            const float* c_prev =
                (t > 0) ? cell + (size_t)(t - 1) * B * H : d_zero_.data();

            // dh = 上层回传 + 下一时刻经 W_hh 回传
            add_inplace(dh_next_.data(), d_above + (size_t)t * B * H, (size_t)B * H);
            lstm_cell_backward_kernel<<<ceil_div(B * H, 256), 256>>>(
                gates + (size_t)t * B * 4 * H, cell + (size_t)t * B * H, c_prev,
                dh_next_.data(), dc_in, dgates_.data(), dc_write, B, H);

            // 参数梯度
            matmul(dgates_.data(), x_t, tmp_w_.data(), 4 * H, in, B, true, false);
            add_scaled(ly.W_ih.grad_ptr(), tmp_w_.data(), 1.0f, (size_t)4 * H * in);
            sum_rows_add(dgates_.data(), ly.b_ih.grad_ptr(), B, 4 * H);
            matmul(dgates_.data(), h_prev, tmp_w_.data(), 4 * H, H, B, true, false);
            add_scaled(ly.W_hh.grad_ptr(), tmp_w_.data(), 1.0f, (size_t)4 * H * H);
            sum_rows_add(dgates_.data(), ly.b_hh.grad_ptr(), B, 4 * H);

            // 输入梯度（= 下层 h 的梯度）与 h_{t-1} 的梯度
            matmul(dgates_.data(), ly.W_ih.data(), d_below + (size_t)t * B * in, B, in,
                   4 * H, false, false);
            matmul(dgates_.data(), ly.W_hh.data(), dh_next_.data(), B, H, 4 * H, false,
                   false);

            // dc_prev 成为下一轮（t-1）的 dc 输入
            std::swap(dc_in, dc_write);
        }

        // 交换：本层的输入梯度成为下一层的“上层梯度”
        std::swap(d_above, d_below);
    }

    // Embedding 反向（d_above 此时指向第 0 层输入的梯度，形状 (T,B,D)）
    if (last_dropout_p_ > 0.0f) {
        dropout_backward(d_above, drop_mask_.data(), x_emb_.data(), TB * D,
                         last_dropout_p_);
        embedding_backward(x_emb_.data(), cur_idx_, emb_.grad_ptr(), (int)TB, D);
    } else {
        embedding_backward(d_above, cur_idx_, emb_.grad_ptr(), (int)TB, D);
    }
}

std::vector<float> CharLSTM::last_logits(int T, int B) const {
    std::vector<float> out((size_t)B * vocab_);
    const float* src = logits_.data() + (size_t)(T - 1) * B * vocab_;
    CUDA_CHECK(cudaMemcpy(out.data(), src, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return out;
}
