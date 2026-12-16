#pragma once
// 手写多层 LSTM 的字符级语言模型（对应 Python 版 CharLSTM(scratch=True)）。
// 结构：Embedding -> Dropout -> N 层 LSTM -> Linear(head)。
// 所有中间状态按时间优先 (T, B, ·) 布局存放，便于逐步做矩阵乘。
#include <cstdint>
#include <memory>
#include <vector>

#include "device_buffer.h"
#include "param.h"

// 单层 LSTM 参数（门顺序 i, f, g, o，与 PyTorch 一致）。
struct LSTMLayer {
    Param W_ih;  // (4H, input)
    Param b_ih;  // (4H)
    Param W_hh;  // (4H, H)
    Param b_hh;  // (4H)
    int input_size = 0;
    int hidden = 0;

    LSTMLayer(int in, int hid);

    std::vector<Param*> params() { return {&W_ih, &b_ih, &W_hh, &b_hh}; }
};

class CharLSTM {
public:
    CharLSTM(int vocab_size, int d_model = 64, int hidden = 192, int num_layers = 2,
             uint64_t seed = 0);

    // 前向。idx / targets 为 (T,B) 布局的设备整型数组；
    // targets 为空时只计算 logits（生成阶段）。train=true 时保留反向缓存。
    // 返回平均交叉熵（targets 为空时返回 0）。
    float forward(const int* d_idx, const int* d_targets, int T, int B, float dropout_p,
                  bool train);

    // 反向传播（BPTT）。必须先用 train=true 调用过 forward。
    void backward();

    // 取最后一个时间步的 logits，拷回主机，形状 (B, vocab)。
    std::vector<float> last_logits(int T, int B) const;

    void zero_grad();
    std::vector<Param*> params();

    int vocab_size() const { return vocab_; }
    int d_model() const { return d_model_; }
    int hidden() const { return hidden_; }
    int num_layers() const { return num_layers_; }

    Param& emb() { return emb_; }
    Param& head_w() { return head_w_; }
    Param& head_b() { return head_b_; }
    LSTMLayer& layer(int i) { return *layers_[i]; }

    // 反向传播时记录 dropout 使用的随机种子步数，保证每次掩码不同。
    void set_step(uint64_t step) { step_ = step; }

private:
    void ensure_buffers(int T, int B);

    int vocab_ = 0;
    int d_model_ = 0;
    int hidden_ = 0;
    int num_layers_ = 0;
    uint64_t step_ = 0;

    Param emb_;      // (V, D)
    Param head_w_;   // (V, H)
    Param head_b_;   // (V)
    std::vector<std::unique_ptr<LSTMLayer>> layers_;

    // 与 (T, B) 相关的缓存，形状变化时重新分配。
    int cur_T_ = 0;
    int cur_B_ = 0;
    int cap_T_ = 0;
    int cap_B_ = 0;
    const int* cur_idx_ = nullptr;   // 最近一次前向使用的 token 索引
    float last_dropout_p_ = 0.0f;    // 最近一次前向使用的 dropout 概率
    DeviceBuffer x_emb_;     // (T,B,D) Embedding 输出
    DeviceBuffer x0_;        // (T,B,D) dropout 之后、喂给第 0 层的输入
    ByteBuffer drop_mask_;   // (T,B,D) dropout 掩码
    std::vector<DeviceBuffer> gates_;  // 每层 (T,B,4H) 门预激活值
    std::vector<DeviceBuffer> cell_;   // 每层 (T,B,H) 细胞状态
    std::vector<DeviceBuffer> hid_;    // 每层 (T,B,H) 隐藏状态
    DeviceBuffer logits_;    // (T*B, V)
    DeviceBuffer dlogits_;   // (T*B, V)
    DeviceBuffer loss_;      // (1)
    DeviceBuffer d_above_;   // (T,B,H) 来自上层的梯度（或 head 回传）
    DeviceBuffer d_below_;   // (T,B,max(D,H)) 传给下层的梯度

    // 单步临时缓冲
    DeviceBuffer gx_;      // (B,4H)
    DeviceBuffer gh_;      // (B,4H)
    DeviceBuffer dgates_;  // (B,4H)
    DeviceBuffer dh_next_; // (B,H)
    DeviceBuffer dc_cur_;  // (B,H)
    DeviceBuffer dc_out_;  // (B,H)
    DeviceBuffer d_zero_;  // (B,H) 全零
    DeviceBuffer tmp_w_;   // 权重梯度临时区
    DeviceBuffer tmp_head_;  // (V,H)
};
