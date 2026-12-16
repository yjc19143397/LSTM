#include "trainer.h"

#include <algorithm>

#include "ops.h"

Trainer::Trainer(float lr, float beta1, float beta2, float eps, float weight_decay,
                 bool decoupled)
    : lr_(lr),
      beta1_(beta1),
      beta2_(beta2),
      eps_(eps),
      weight_decay_(weight_decay),
      decoupled_(decoupled) {}

void Trainer::add(Param* p) {
    params_.push_back(p);
    // Adam 的一阶 / 二阶矩与参数同形状，初始为 0。
    m_.emplace_back(p->size());
    v_.emplace_back(p->size());
    m_.back().zero();
    v_.back().zero();
    refresh_views();
}

void Trainer::refresh_views() {
    grads_.clear();
    sizes_.clear();
    grads_.reserve(params_.size());
    sizes_.reserve(params_.size());
    for (Param* p : params_) {
        grads_.push_back(p->grad_ptr());
        sizes_.push_back(p->size());
    }
}

void Trainer::zero_grad() {
    for (Param* p : params_) p->zero_grad();
}

float Trainer::clip_gradients(float max_norm) {
    if (params_.empty()) return 0.0f;
    float norm = grad_global_norm(grads_.data(), sizes_.data(), (int)params_.size());
    if (norm > max_norm && norm > 0.0f) {
        float s = max_norm / (norm + 1e-6f);
        grad_scale(const_cast<float**>(grads_.data()), sizes_.data(),
                   (int)params_.size(), s);
    }
    return norm;
}

void Trainer::step(int t) {
    for (size_t i = 0; i < params_.size(); ++i) {
        Param* p = params_[i];
        adam_update(p->data(), p->grad_ptr(), m_[i].data(), v_[i].data(), p->size(), lr_,
                    beta1_, beta2_, eps_, t, p->decay ? weight_decay_ : 0.0f,
                    decoupled_);
    }
}
