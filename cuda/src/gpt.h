#pragma once
// GPT 风格 decoder-only Transformer（对应 Python 版 GPT）。
// 结构：token+位置嵌入 -> N×Block(Pre-LN: x+=Attn(LN(x)); x+=MLP(LN(x))) -> LN_f -> 与
// token 嵌入共享权重的输出头。
#include <cstdint>
#include <memory>
#include <vector>

#include "device_buffer.h"
#include "param.h"

struct GPTConfig {
    int vocab_size = 16384;
    int block_size = 256;
    int n_layer = 12;
    int n_head = 12;
    int n_embd = 576;

    int head_dim() const { return n_embd / n_head; }
    // 估算训练时激活与优化器状态占用的显存（字节）。
    size_t estimate_memory(int batch_size) const;
};

struct GPTBlock {
    Param ln1_g, ln1_b;             // (C)
    Param qkv_w, qkv_b;             // (3C, C), (3C)
    Param proj_w, proj_b;           // (C, C), (C)
    Param ln2_g, ln2_b;             // (C)
    Param fc_w, fc_b;               // (4C, C), (4C)
    Param fc2_w, fc2_b;             // (C, 4C), (C)

    explicit GPTBlock(int C);
    std::vector<Param*> params();
};

class GPT {
public:
    explicit GPT(const GPTConfig& cfg, uint64_t seed = 0);

    // idx / targets 为 (B,T) 批优先布局的设备整型数组；targets 为空时只算 logits。
    float forward(const int* d_idx, const int* d_targets, int B, int T, float dropout_p,
                  bool train);
    void backward();

    // 最后一个时间步的 logits，(B, vocab) 拷回主机。
    std::vector<float> last_logits(int B, int T) const;

    void zero_grad();
    std::vector<Param*> params();
    size_t num_params() const;

    const GPTConfig& config() const { return cfg_; }
    Param& tok_emb() { return tok_emb_; }
    Param& pos_emb() { return pos_emb_; }
    Param& lnf_g() { return lnf_g_; }
    Param& lnf_b() { return lnf_b_; }
    GPTBlock& block(int i) { return *blocks_[i]; }

    void set_step(uint64_t step) { step_ = step; }

private:
    void ensure_buffers(int B, int T);

    GPTConfig cfg_;
    uint64_t step_ = 0;
    float last_dropout_p_ = 0.0f;
    const int* cur_idx_ = nullptr;

    Param tok_emb_;  // (V, C) 与输出头共享
    Param pos_emb_;  // (T_max, C)
    std::vector<std::unique_ptr<GPTBlock>> blocks_;
    Param lnf_g_, lnf_b_;

    int cur_B_ = 0, cur_T_ = 0, cap_B_ = 0, cap_T_ = 0;

    // 逐层缓存（反向传播需要）
    struct LayerCache {
        DeviceBuffer x_in;      // (N,C) 该 block 的输入
        DeviceBuffer x1;        // (N,C) 注意力残差之后
        DeviceBuffer ln1_out;   // (N,C)
        DeviceBuffer qkv;       // (N,3C)
        DeviceBuffer probs;     // (B*nh*T*T) 注意力概率（反向时被覆盖为 dS）
        ByteBuffer amask;       // (B*nh*T*T) 注意力 dropout 掩码
        DeviceBuffer attn_out;  // (N,C) 多头合并、投影之前
        ByteBuffer h2_mask;     // (N,C) MLP 输出 dropout 掩码
        DeviceBuffer ln2_out;   // (N,C)
        DeviceBuffer h1_pre;    // (N,4C) GELU 之前的隐层
        DeviceBuffer ln1_mean, ln1_rstd, ln2_mean, ln2_rstd;  // (N)
    };
    std::vector<LayerCache> cache_;

    // 全局缓存
    DeviceBuffer x_;       // (N,C) 嵌入后的隐藏状态（也作为流水缓冲）
    DeviceBuffer xdrop_;   // (N,C) 嵌入 dropout 之后
    ByteBuffer x_mask_;    // (N,C)
    DeviceBuffer xf_;      // (N,C) LN_f 输出
    DeviceBuffer lnf_mean_, lnf_rstd_;
    DeviceBuffer logits_;  // (N,V)
    DeviceBuffer dlogits_; // (N,V)
    DeviceBuffer loss_;    // (1)

    // 反向临时区
    DeviceBuffer dx_;      // (N,C) 主梯度
    DeviceBuffer t1_;      // (N,C) 分支梯度
    DeviceBuffer t2_;      // (N,C) 临时
    DeviceBuffer h1_;      // (N,4C) gelu 输出（前向用；反向重算）
    DeviceBuffer dh1_;     // (N,4C)
    DeviceBuffer dqkv_;    // (N,3C)
    DeviceBuffer dw_;      // 权重梯度临时区
};
