#pragma once
// 可训练参数：一份值 + 一份梯度。所有模型层都用它挂参数，
// 训练器只需要遍历 Param* 列表即可完成裁剪与更新。
#include "device_buffer.h"

struct Param {
    DeviceBuffer value;
    DeviceBuffer grad;
    bool decay = true;  // 是否参与 AdamW 权重衰减（bias/LayerNorm 通常关掉）

    Param() = default;
    explicit Param(size_t n, bool decay_ = true)
        : value(n), grad(n), decay(decay_) {
        grad.zero();
    }

    size_t size() const { return value.count(); }
    float* data() { return value.data(); }
    const float* data() const { return value.data(); }
    float* grad_ptr() { return grad.data(); }
    const float* grad_ptr() const { return grad.data(); }

    void zero_grad() { grad.zero(); }
};
