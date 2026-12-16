#pragma once
// 统一管理参数更新：Adam（字符级 LSTM）与 AdamW（Transformer），含梯度裁剪与学习率设置。
#include <cstddef>
#include <vector>

#include "device_buffer.h"
#include "param.h"

class Trainer {
public:
    Trainer(float lr, float beta1, float beta2, float eps, float weight_decay,
            bool decoupled);

    void add(Param* p);

    void zero_grad();

    // 按全局 L2 范数裁剪，返回裁剪前的范数。
    float clip_gradients(float max_norm);

    // 执行一步更新；t 从 1 开始（Adam 的偏差修正依赖它）。
    void step(int t);

    void set_lr(float lr) { lr_ = lr; }
    float lr() const { return lr_; }

private:
    void refresh_views();

    std::vector<Param*> params_;
    std::vector<DeviceBuffer> m_;
    std::vector<DeviceBuffer> v_;
    std::vector<const float*> grads_;
    std::vector<size_t> sizes_;

    float lr_ = 1e-3f;
    float beta1_ = 0.9f;
    float beta2_ = 0.999f;
    float eps_ = 1e-8f;
    float weight_decay_ = 0.0f;
    bool decoupled_ = false;
};
