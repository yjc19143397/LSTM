// 命令行入口：verify（自检）/ char-lstm（字符级 LSTM）/ transformer（BPE + GPT）。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "bpe.h"
#include "checkpoint.h"
#include "common.h"
#include "corpus.h"
#include "device_buffer.h"
#include "gpt.h"
#include "lstm.h"
#include "ops.h"
#include "trainer.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX  // 避免 windows.h 的 min/max 宏破坏 std::min/std::max
#endif
#include <windows.h>

#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

namespace {

int g_fail = 0;

void expect_close(const char* name, const float* got, const float* ref, size_t n,
                  float tol) {
    float maxdiff = 0.0f;
    for (size_t i = 0; i < n; ++i)
        maxdiff = std::max(maxdiff, std::fabs(got[i] - ref[i]));
    if (maxdiff <= tol) {
        printf("  [PASS] %-30s max_diff=%.3e\n", name, maxdiff);
    } else {
        printf("  [FAIL] %-30s max_diff=%.3e (tol %.1e)\n", name, maxdiff, tol);
        ++g_fail;
    }
}

void check_true(const char* name, bool cond) {
    if (cond) {
        printf("  [PASS] %-30s\n", name);
    } else {
        printf("  [FAIL] %-30s\n", name);
        ++g_fail;
    }
}

// ---------- CPU 参考实现 ----------
void cpu_matmul(const std::vector<float>& A, const std::vector<float>& B,
                std::vector<float>& C, int M, int N, int K, bool ta, bool tb) {
    C.assign((size_t)M * N, 0.0f);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                float a = ta ? A[(size_t)k * M + i] : A[(size_t)i * K + k];
                float b = tb ? B[(size_t)j * K + k] : B[(size_t)k * N + j];
                s += a * b;
            }
            C[(size_t)i * N + j] = s;
        }
}

float cpu_ce_loss(const std::vector<float>& logits, const std::vector<int>& targets,
                  int M, int V) {
    float loss = 0.0f;
    for (int i = 0; i < M; ++i) {
        float mx = -INFINITY;
        for (int j = 0; j < V; ++j) mx = std::max(mx, logits[(size_t)i * V + j]);
        float s = 0.0f;
        for (int j = 0; j < V; ++j) s += std::exp(logits[(size_t)i * V + j] - mx);
        loss += -(logits[(size_t)i * V + targets[i]] - mx - std::log(s));
    }
    return loss / M;
}

// 用 GPU 计算交叉熵损失并取回主机（数值梯度检查用）。
float gpu_ce_loss(const std::vector<float>& logits, const std::vector<int>& targets,
                  int M, int V) {
    DeviceBuffer dLogits(logits.size()), dLoss(1);
    IntBuffer dTargets(M);
    dLogits.copy_from_host(logits.data(), logits.size());
    dTargets.copy_from_host(targets.data(), targets.size());
    dLoss.zero();
    cross_entropy_forward(dLogits.data(), dTargets.data(), M, V, dLoss.data(), nullptr);
    float host = 0.0f;
    dLoss.copy_to_host(&host, 1);
    return host;
}

void selftest_ops() {
    printf("== 算子自检 ==\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1) matmul（含转置组合）
    {
        const int M = 4, K = 3, N = 5;
        std::vector<float> A(M * K), B(K * N), ref, got;
        for (auto& v : A) v = dist(rng);
        for (auto& v : B) v = dist(rng);
        cpu_matmul(A, B, ref, M, N, K, false, false);
        DeviceBuffer dA(A.size()), dB(B.size()), dC((size_t)M * N);
        dA.copy_from_host(A.data(), A.size());
        dB.copy_from_host(B.data(), B.size());
        matmul(dA.data(), dB.data(), dC.data(), M, N, K, false, false);
        cuda_sync_check();
        got.resize((size_t)M * N);
        dC.copy_to_host(got.data(), got.size());
        expect_close("matmul NN", got.data(), ref.data(), got.size(), 1e-4f);

        // A 转置：A 实际 [K,M]
        cpu_matmul(A, B, ref, M, N, K, true, false);
        matmul(dA.data(), dB.data(), dC.data(), M, N, K, true, false);
        cuda_sync_check();
        dC.copy_to_host(got.data(), got.size());
        expect_close("matmul TN", got.data(), ref.data(), got.size(), 1e-4f);
    }

    // 2) softmax
    {
        const int M = 3, N = 7;
        std::vector<float> x(M * N), ref(M * N), got(M * N);
        for (auto& v : x) v = dist(rng) * 2.0f;
        for (int i = 0; i < M; ++i) {
            float mx = -INFINITY;
            for (int j = 0; j < N; ++j) mx = std::max(mx, x[(size_t)i * N + j]);
            float s = 0.0f;
            for (int j = 0; j < N; ++j) s += std::exp(x[(size_t)i * N + j] - mx);
            for (int j = 0; j < N; ++j)
                ref[(size_t)i * N + j] = std::exp(x[(size_t)i * N + j] - mx) / s;
        }
        DeviceBuffer dX(x.size()), dY(x.size());
        dX.copy_from_host(x.data(), x.size());
        softmax_rows(dX.data(), dY.data(), M, N);
        cuda_sync_check();
        dY.copy_to_host(got.data(), got.size());
        expect_close("softmax", got.data(), ref.data(), got.size(), 1e-5f);

        float rowsum = 0.0f;
        for (int j = 0; j < N; ++j) rowsum += got[j];
        check_true("softmax 行和=1", std::fabs(rowsum - 1.0f) < 1e-5f);
    }

    // 3) GELU
    {
        const size_t n = 9;
        std::vector<float> x(n), ref(n), got(n);
        for (auto& v : x) v = dist(rng) * 2.0f;
        for (size_t i = 0; i < n; ++i)
            ref[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678f));
        DeviceBuffer dX(n), dY(n);
        dX.copy_from_host(x.data(), n);
        gelu_forward(dX.data(), dY.data(), n);
        cuda_sync_check();
        dY.copy_to_host(got.data(), n);
        expect_close("gelu forward", got.data(), ref.data(), n, 1e-5f);
    }

    // 4) LayerNorm 前向
    {
        const int M = 3, N = 6;
        std::vector<float> x(M * N), g(N), b(N), ref(M * N), got(M * N);
        for (auto& v : x) v = dist(rng);
        for (auto& v : g) v = 0.5f + dist(rng) * 0.2f;
        for (auto& v : b) v = dist(rng) * 0.1f;
        for (int i = 0; i < M; ++i) {
            float mean = 0.0f;
            for (int j = 0; j < N; ++j) mean += x[(size_t)i * N + j];
            mean /= N;
            float var = 0.0f;
            for (int j = 0; j < N; ++j) {
                float d = x[(size_t)i * N + j] - mean;
                var += d * d;
            }
            var /= N;
            float rstd = 1.0f / std::sqrt(var + 1e-5f);
            for (int j = 0; j < N; ++j)
                ref[(size_t)i * N + j] = (x[(size_t)i * N + j] - mean) * rstd * g[j] + b[j];
        }
        DeviceBuffer dX(x.size()), dG(N), dB(N), dY(x.size()), dMean(M), dRstd(M);
        dX.copy_from_host(x.data(), x.size());
        dG.copy_from_host(g.data(), N);
        dB.copy_from_host(b.data(), N);
        layer_norm_forward(dX.data(), dG.data(), dB.data(), dY.data(), dMean.data(),
                           dRstd.data(), M, N, 1e-5f);
        cuda_sync_check();
        dY.copy_to_host(got.data(), got.size());
        expect_close("layernorm forward", got.data(), ref.data(), got.size(), 1e-5f);
    }

    // 5) 交叉熵损失
    {
        const int M = 3, V = 5;
        std::vector<float> logits(M * V);
        std::vector<int> targets = {1, 3, 0};
        for (auto& v : logits) v = dist(rng) * 2.0f;
        float ref = cpu_ce_loss(logits, targets, M, V);
        float got = gpu_ce_loss(logits, targets, M, V);
        expect_close("cross_entropy loss", &got, &ref, 1, 1e-5f);
    }

    // 6) 交叉熵梯度（数值梯度检查）
    {
        const int M = 2, V = 4;
        std::vector<float> logits(M * V);
        std::vector<int> targets = {2, 0};
        for (auto& v : logits) v = dist(rng) * 1.5f;

        DeviceBuffer dLogits(logits.size()), dLoss(1), dGrad(logits.size());
        IntBuffer dTargets(M);
        dLogits.copy_from_host(logits.data(), logits.size());
        dTargets.copy_from_host(targets.data(), targets.size());
        dLoss.zero();
        cross_entropy_forward(dLogits.data(), dTargets.data(), M, V, dLoss.data(),
                              dGrad.data());
        cuda_sync_check();
        std::vector<float> analytic(logits.size());
        dGrad.copy_to_host(analytic.data(), analytic.size());

        std::vector<float> numeric(logits.size());
        const float eps = 1e-3f;
        for (size_t k = 0; k < logits.size(); ++k) {
            std::vector<float> plus = logits, minus = logits;
            plus[k] += eps;
            minus[k] -= eps;
            numeric[k] = (gpu_ce_loss(plus, targets, M, V) -
                          gpu_ce_loss(minus, targets, M, V)) / (2 * eps);
        }
        expect_close("cross_entropy dlogits", analytic.data(), numeric.data(),
                     analytic.size(), 2e-3f);
    }

    // 7) LayerNorm 梯度（数值梯度检查）
    {
        const int M = 2, N = 4;
        std::vector<float> x(M * N), g(N, 1.0f), b(N, 0.0f), dy(M * N);
        for (auto& v : x) v = dist(rng);
        for (auto& v : dy) v = dist(rng);

        auto ln_value = [&](const std::vector<float>& xv, const std::vector<float>& gv,
                            const std::vector<float>& bv) {
            DeviceBuffer dX(xv.size()), dG(gv.size()), dB(bv.size()), dY(xv.size()),
                dMean(M), dRstd(M);
            dX.copy_from_host(xv.data(), xv.size());
            dG.copy_from_host(gv.data(), gv.size());
            dB.copy_from_host(bv.data(), bv.size());
            layer_norm_forward(dX.data(), dG.data(), dB.data(), dY.data(), dMean.data(),
                               dRstd.data(), M, N, 1e-5f);
            cuda_sync_check();
            std::vector<float> y(xv.size());
            dY.copy_to_host(y.data(), y.size());
            double s = 0.0;
            for (size_t i = 0; i < y.size(); ++i) s += (double)y[i] * dy[i];
            return (float)s;
        };

        DeviceBuffer dX(x.size()), dG(N), dB(N), dY(x.size()), dMean(M), dRstd(M),
            dDY(dy.size()), dDX(x.size()), dDGamma(N), dDBeta(N);
        dX.copy_from_host(x.data(), x.size());
        dG.copy_from_host(g.data(), N);
        dB.copy_from_host(b.data(), N);
        dDY.copy_from_host(dy.data(), dy.size());
        dDGamma.zero();
        dDBeta.zero();
        layer_norm_forward(dX.data(), dG.data(), dB.data(), dY.data(), dMean.data(),
                           dRstd.data(), M, N, 1e-5f);
        layer_norm_backward(dDY.data(), dX.data(), dG.data(), dMean.data(), dRstd.data(),
                            dDX.data(), dDGamma.data(), dDBeta.data(), M, N);
        cuda_sync_check();
        std::vector<float> dx_a(x.size()), dg_a(N), db_a(N);
        dDX.copy_to_host(dx_a.data(), dx_a.size());
        dDGamma.copy_to_host(dg_a.data(), dg_a.size());
        dDBeta.copy_to_host(db_a.data(), db_a.size());

        const float eps = 1e-3f;
        std::vector<float> dx_n(x.size());
        for (size_t k = 0; k < x.size(); ++k) {
            std::vector<float> plus = x, minus = x;
            plus[k] += eps;
            minus[k] -= eps;
            dx_n[k] = (ln_value(plus, g, b) - ln_value(minus, g, b)) / (2 * eps);
        }
        std::vector<float> dg_n(N);
        for (int k = 0; k < N; ++k) {
            std::vector<float> plus = g, minus = g;
            plus[k] += eps;
            minus[k] -= eps;
            dg_n[k] = (ln_value(x, plus, b) - ln_value(x, minus, b)) / (2 * eps);
        }
        std::vector<float> db_n(N);
        for (int k = 0; k < N; ++k) {
            std::vector<float> plus = b, minus = b;
            plus[k] += eps;
            minus[k] -= eps;
            db_n[k] = (ln_value(x, g, plus) - ln_value(x, g, minus)) / (2 * eps);
        }
        expect_close("layernorm dx", dx_a.data(), dx_n.data(), dx_a.size(), 3e-3f);
        expect_close("layernorm dgamma", dg_a.data(), dg_n.data(), dg_a.size(), 3e-3f);
        expect_close("layernorm dbeta", db_a.data(), db_n.data(), db_a.size(), 3e-3f);
    }

    // 8) 采样与词表工具
    {
        std::vector<std::string> chars = utf8_split("床前明月光abc");
        check_true("utf8_split 字符数=8", chars.size() == 8);
        CharCorpus c = CharCorpus::build("abcabc");
        check_true("CharCorpus 词表=3", c.vocab_size() == 3);
        std::vector<int> ids;
        bool ok = c.encode("cab", ids);
        check_true("CharCorpus 编码往返", ok && c.decode(ids) == "cab");

        std::vector<float> logits = {0.1f, 2.0f, -1.0f, 0.5f};
        int tok = sample_token(logits.data(), 4, 0.5f, 1, 12345);
        check_true("top-k=1 采样取最大值", tok == 1);
    }

    printf("== 自检完成：%s ==\n", g_fail == 0 ? "全部通过" : "存在失败项");
}

// ======================= 模型梯度数值检查 =======================

float read_param(const Param& p, size_t idx) {
    float v = 0.0f;
    CUDA_CHECK(cudaMemcpy(&v, p.data() + idx, sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

float read_buffer(const DeviceBuffer& b, size_t idx) {
    float v = 0.0f;
    CUDA_CHECK(cudaMemcpy(&v, b.data() + idx, sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}

void write_param(Param& p, size_t idx, float v) {
    CUDA_CHECK(cudaMemcpy(p.data() + idx, &v, sizeof(float), cudaMemcpyHostToDevice));
}

struct GradCase {
    Param* p;
    size_t idx;
    const char* name;
};

// 用中心差分校验解析梯度：对每个参数的某个元素做 ±eps 扰动，比较数值导数。
void check_grad_numeric(const char* tag, const std::function<float()>& loss_fn,
                        const std::vector<GradCase>& cases, float eps) {
    for (const GradCase& c : cases) {
        float orig = read_param(*c.p, c.idx);
        write_param(*c.p, c.idx, orig + eps);
        float lp = loss_fn();
        write_param(*c.p, c.idx, orig - eps);
        float lm = loss_fn();
        write_param(*c.p, c.idx, orig);
        cuda_sync_check();

        float num = (lp - lm) / (2.0f * eps);
        float ana = read_buffer(c.p->grad, c.idx);
        float diff = std::fabs(num - ana);
        // 容差 = 绝对底数（有限差分的数值噪声）+ 相对项，避免小梯度被宽松放过。
        float tol = 1e-3f + 2e-2f * std::max(std::fabs(num), std::fabs(ana));
        char name[128];
        std::snprintf(name, sizeof(name), "%s %s[%zu]", tag, c.name, c.idx);
        if (diff <= tol) {
            printf("  [PASS] %-30s num=%.5f  ana=%.5f\n", name, num, ana);
        } else {
            printf("  [FAIL] %-30s num=%.5f  ana=%.5f\n", name, num, ana);
            ++g_fail;
        }
    }
}

void check_lstm_grad() {
    const int V = 7, D = 4, H = 5, L = 2, T = 3, B = 2;
    auto model = std::make_unique<CharLSTM>(V, D, H, L, 1234);
    std::vector<int> xh((size_t)T * B), yh((size_t)T * B);
    for (int i = 0; i < T * B; ++i) {
        xh[(size_t)i] = (i * 3 + 1) % V;
        yh[(size_t)i] = (i * 5 + 2) % V;
    }
    IntBuffer dx((size_t)T * B), dy((size_t)T * B);
    dx.copy_from_host(xh.data(), xh.size());
    dy.copy_from_host(yh.data(), yh.size());

    auto loss_fn = [&]() { return model->forward(dx.data(), dy.data(), T, B, 0.0f, false); };
    model->zero_grad();
    model->forward(dx.data(), dy.data(), T, B, 0.0f, true);
    model->backward();
    cuda_sync_check();

    LSTMLayer& l0 = model->layer(0);
    LSTMLayer& l1 = model->layer(1);
    std::vector<GradCase> cases = {
        {&model->emb(), 3, "emb"},        {&model->head_w(), 5, "head_w"},
        {&model->head_b(), 2, "head_b"},  {&l0.W_ih, 7, "l0.W_ih"},
        {&l0.W_hh, 11, "l0.W_hh"},        {&l0.b_ih, 4, "l0.b_ih"},
        {&l0.b_hh, 9, "l0.b_hh"},         {&l1.W_ih, 13, "l1.W_ih"},
        {&l1.W_hh, 17, "l1.W_hh"},        {&l1.b_hh, 6, "l1.b_hh"},
    };
    check_grad_numeric("lstm", loss_fn, cases, 1e-3f);

    // 再验证 dropout 路径：固定 step_ 后掩码可复现，中心差分才可比。
    model->set_step(7);
    auto loss_drop = [&]() { return model->forward(dx.data(), dy.data(), T, B, 0.4f, false); };
    model->zero_grad();
    model->forward(dx.data(), dy.data(), T, B, 0.4f, true);
    model->backward();
    cuda_sync_check();
    check_grad_numeric("lstm+drop", loss_drop, cases, 1e-3f);
}

void check_gpt_grad() {
    GPTConfig cfg;
    cfg.vocab_size = 9;
    cfg.block_size = 4;
    cfg.n_layer = 1;
    cfg.n_head = 2;
    cfg.n_embd = 4;
    const int B = 2, T = 4;
    GPT model(cfg, 999);
    std::vector<int> xh((size_t)B * T), yh((size_t)B * T);
    for (int i = 0; i < B * T; ++i) {
        xh[(size_t)i] = (i * 3 + 1) % cfg.vocab_size;
        yh[(size_t)i] = (i * 5 + 3) % cfg.vocab_size;
    }
    IntBuffer dx((size_t)B * T), dy((size_t)B * T);
    dx.copy_from_host(xh.data(), xh.size());
    dy.copy_from_host(yh.data(), yh.size());

    auto loss_fn = [&]() { return model.forward(dx.data(), dy.data(), B, T, 0.0f, false); };
    model.zero_grad();
    model.forward(dx.data(), dy.data(), B, T, 0.0f, true);
    model.backward();
    cuda_sync_check();

    GPTBlock& b = model.block(0);
    std::vector<GradCase> cases = {
        {&model.tok_emb(), 3, "tok_emb"},   {&model.pos_emb(), 5, "pos_emb"},
        {&model.lnf_g(), 1, "lnf_g"},       {&model.lnf_b(), 2, "lnf_b"},
        {&b.ln1_g, 2, "blk.ln1_g"},         {&b.ln1_b, 3, "blk.ln1_b"},
        {&b.qkv_w, 7, "blk.qkv_w"},         {&b.qkv_b, 1, "blk.qkv_b"},
        {&b.proj_w, 9, "blk.proj_w"},       {&b.ln2_g, 1, "blk.ln2_g"},
        {&b.fc_w, 11, "blk.fc_w"},          {&b.fc2_w, 13, "blk.fc2_w"},
        {&b.fc2_b, 0, "blk.fc2_b"},         {&b.fc2_b, 1, "blk.fc2_b"},
        {&b.fc2_b, 2, "blk.fc2_b"},         {&b.fc2_b, 3, "blk.fc2_b"},
        {&b.fc_b, 1, "blk.fc_b"},           {&b.fc_b, 5, "blk.fc_b"},
        {&b.proj_b, 1, "blk.proj_b"},       {&b.ln2_b, 1, "blk.ln2_b"},
    };
    check_grad_numeric("gpt", loss_fn, cases, 1e-3f);

    // 2 层堆叠 + dropout：验证跨层残差累加与注意力/MLP 掩码的反向。
    GPTConfig cfg2 = cfg;
    cfg2.n_layer = 2;
    GPT model2(cfg2, 555);
    auto loss2 = [&]() { return model2.forward(dx.data(), dy.data(), B, T, 0.0f, false); };
    model2.zero_grad();
    model2.forward(dx.data(), dy.data(), B, T, 0.0f, true);
    model2.backward();
    cuda_sync_check();
    GPTBlock& b0 = model2.block(0);
    GPTBlock& b1 = model2.block(1);
    std::vector<GradCase> cases2 = {
        {&b0.qkv_w, 3, "L0.qkv_w"},   {&b0.fc2_w, 5, "L0.fc2_w"},
        {&b1.qkv_w, 7, "L1.qkv_w"},   {&b1.proj_w, 9, "L1.proj_w"},
        {&b1.fc_w, 11, "L1.fc_w"},    {&b1.fc2_b, 1, "L1.fc2_b"},
        {&b1.ln1_g, 2, "L1.ln1_g"},   {&model2.pos_emb(), 5, "pos_emb"},
    };
    check_grad_numeric("gpt2", loss2, cases2, 1e-3f);

    model2.set_step(5);
    auto loss2d = [&]() { return model2.forward(dx.data(), dy.data(), B, T, 0.3f, false); };
    model2.zero_grad();
    model2.forward(dx.data(), dy.data(), B, T, 0.3f, true);
    model2.backward();
    cuda_sync_check();
    check_grad_numeric("gpt2+drop", loss2d, cases2, 1e-3f);
}

// ======================= 通用工具 =======================

namespace fs = std::filesystem;

// 先从当前目录、再从可执行文件目录向上找项目根（含 src/llm_lab 的目录）。
fs::path project_root() {
    auto find_root = [](fs::path p) {
        for (int i = 0; i < 8; ++i) {
            if (fs::exists(p / "src" / "llm_lab")) return p;
            if (!p.has_parent_path()) break;
            p = p.parent_path();
        }
        return fs::path();
    };

    const fs::path cwd = fs::current_path();
    if (fs::path root = find_root(cwd); !root.empty()) return root;
#ifdef _WIN32
    std::vector<wchar_t> executable(32768);
    const DWORD length =
        GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
    if (length > 0 && length < executable.size()) {
        const fs::path exe_dir = fs::path(executable.data()).parent_path();
        if (fs::path root = find_root(exe_dir); !root.empty()) return root;
    }
#endif
    return cwd;
}

fs::path resolve_project_path(const fs::path& root, const fs::path& path) {
    return path.is_absolute() ? path : root / path;
}

struct Args {
    std::unordered_map<std::string, std::string> kv;
    std::unordered_map<std::string, std::vector<std::string>> multi;

    bool has(const std::string& k) const { return kv.count(k) > 0; }
    std::string get(const std::string& k, const std::string& def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    int get_int(const std::string& k, int def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::atoi(it->second.c_str());
    }
    float get_float(const std::string& k, float def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : (float)std::atof(it->second.c_str());
    }
    const std::vector<std::string>& get_all(const std::string& k) const {
        static const std::vector<std::string> empty;
        auto it = multi.find(k);
        return it == multi.end() ? empty : it->second;
    }
};

Args parse_args(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s.size() < 3 || s[0] != '-' || s[1] != '-') continue;
        std::string key;
        std::string val;
        size_t eq = s.find('=');
        if (eq != std::string::npos) {
            key = s.substr(2, eq - 2);
            val = s.substr(eq + 1);
        } else {
            key = s.substr(2);
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                val = argv[++i];
            } else {
                val = "1";  // 开关型参数
            }
        }
        a.kv[key] = val;
        a.multi[key].push_back(val);
    }
    return a;
}

void sample_batch(const std::vector<int>& data, int block, int batch, bool time_major,
                  std::mt19937& rng, std::vector<int>& x, std::vector<int>& y) {
    const int n = (int)data.size();
    std::uniform_int_distribution<int> dist(0, n - block - 2);
    x.resize((size_t)block * batch);
    y.resize((size_t)block * batch);
    for (int b = 0; b < batch; ++b) {
        int start = dist(rng);
        for (int t = 0; t < block; ++t) {
            size_t pos = time_major ? (size_t)t * batch + b : (size_t)b * block + t;
            x[pos] = data[(size_t)start + t];
            y[pos] = data[(size_t)start + t + 1];
        }
    }
}

std::string first_chars(const std::string& text, size_t count) {
    std::vector<std::string> chars = utf8_split(text);
    std::string out;
    for (size_t i = 0; i < count && i < chars.size(); ++i) out += chars[i];
    return out;
}

// ======================= 字符级 LSTM =======================

constexpr int CHAR_D_MODEL = 64;
constexpr int CHAR_HIDDEN = 192;
constexpr int CHAR_LAYERS = 2;
constexpr int CHAR_BLOCK = 48;
constexpr int CHAR_BATCH = 64;
constexpr float CHAR_LR = 3e-3f;
constexpr float CHAR_DROPOUT = 0.1f;

float train_char_lm(CharLSTM& model, const std::vector<int>& data, int steps, int block,
                    int batch, float lr, int log_every) {
    Trainer opt(lr, 0.9f, 0.999f, 1e-8f, 0.0f, false);
    for (Param* p : model.params()) opt.add(p);

    IntBuffer dx((size_t)block * batch), dy((size_t)block * batch);
    std::mt19937 rng(12345);
    std::vector<int> x, y;
    float avg = 0.0f;
    Timer timer;
    ProgressBar bar(steps);
    for (int step = 1; step <= steps; ++step) {
        sample_batch(data, block, batch, true, rng, x, y);
        dx.copy_from_host(x.data(), x.size());
        dy.copy_from_host(y.data(), y.size());

        model.set_step((uint64_t)step);
        model.zero_grad();
        float loss = model.forward(dx.data(), dy.data(), block, batch, CHAR_DROPOUT, true);
        model.backward();
        opt.clip_gradients(1.0f);
        opt.step(step);

        if (step == 1) {
            avg = loss;
        } else {
            avg = 0.9f * avg + 0.1f * loss;
        }
        if (bar.enabled()) {
            const double per = timer.elapsed_ms() / step;
            char extra[128];
            std::snprintf(extra, sizeof(extra), "loss %.4f  ppl %6.1f  %.1f ms/step  ETA %s",
                          avg, std::exp(avg), per,
                          format_eta(per * (steps - step) * 0.001).c_str());
            bar.update(step, extra);
        } else if (step == 1 || step % log_every == 0) {
            double ms = timer.elapsed_ms();
            printf("step %4d  loss %.4f  ppl %7.1f  %.1f ms/step\n", step, avg,
                   std::exp(avg), ms / step);
            fflush(stdout);
        }
    }
    bar.finish();
    return avg;
}

float eval_char_lm(CharLSTM& model, const std::vector<int>& data, int block, int batch,
                   int iters) {
    IntBuffer dx((size_t)block * batch), dy((size_t)block * batch);
    std::mt19937 rng(777);
    std::vector<int> x, y;
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        sample_batch(data, block, batch, true, rng, x, y);
        dx.copy_from_host(x.data(), x.size());
        dy.copy_from_host(y.data(), y.size());
        total += model.forward(dx.data(), dy.data(), block, batch, 0.0f, false);
    }
    return (float)(total / iters);
}

std::string generate_chars(CharLSTM& model, const CharCorpus& corpus,
                           const std::string& prompt, int max_new, float temperature,
                           int top_k) {
    std::vector<int> ids;
    if (!corpus.encode(prompt, ids) || ids.empty()) {
        fprintf(stderr, "prompt 含有词表外字符，已忽略\n");
        return prompt;
    }
    IntBuffer didx;
    for (int i = 0; i < max_new; ++i) {
        int start = std::max(0, (int)ids.size() - CHAR_BLOCK);
        std::vector<int> win(ids.begin() + start, ids.end());
        int T = (int)win.size();
        if ((size_t)T > didx.count()) didx.allocate((size_t)T);
        didx.copy_from_host(win.data(), win.size());
        model.forward(didx.data(), nullptr, T, 1, 0.0f, false);
        std::vector<float> logits = model.last_logits(T, 1);
        int nxt = sample_token(logits.data(), model.vocab_size(), temperature, top_k,
                               0x9E3779B9ull * (uint64_t)(i + 1) + 7);
        ids.push_back(nxt);
    }
    return corpus.decode(ids);
}

bool save_char_checkpoint(CharLSTM& model, const CharCorpus& corpus,
                          const std::string& corpus_name, const fs::path& path) {
    fs::create_directories(path.parent_path());
    CheckpointWriter w;
    if (!w.open(path.string(), 1)) {
        fprintf(stderr, "%s\n", w.error().c_str());
        return false;
    }
    w.write_i32(model.vocab_size());
    w.write_i32(model.d_model());
    w.write_i32(model.hidden());
    w.write_i32(model.num_layers());
    w.write_i32((int32_t)corpus.itos.size());
    for (const auto& ch : corpus.itos) w.write_text(ch);
    w.write_text(corpus_name);
    w.write_tensor(model.emb().data(), model.emb().size());
    w.write_tensor(model.head_w().data(), model.head_w().size());
    w.write_tensor(model.head_b().data(), model.head_b().size());
    for (int l = 0; l < model.num_layers(); ++l) {
        LSTMLayer& ly = model.layer(l);
        w.write_tensor(ly.W_ih.data(), ly.W_ih.size());
        w.write_tensor(ly.b_ih.data(), ly.b_ih.size());
        w.write_tensor(ly.W_hh.data(), ly.W_hh.size());
        w.write_tensor(ly.b_hh.data(), ly.b_hh.size());
    }
    bool ok = w.close();
    if (!ok) fprintf(stderr, "%s\n", w.error().c_str());
    return ok;
}

std::unique_ptr<CharLSTM> load_char_checkpoint(const fs::path& path,
                                               std::vector<std::string>* itos) {
    CheckpointReader r;
    if (!r.open(path.string())) {
        fprintf(stderr, "%s\n", r.error().c_str());
        return nullptr;
    }
    if (r.model_type() != 1) {
        fprintf(stderr, "权重文件不是 char-lstm 类型\n");
        return nullptr;
    }
    int V = r.read_i32(), D = r.read_i32(), H = r.read_i32(), L = r.read_i32();
    int nchar = r.read_i32();
    if (nchar < 0 || nchar > 100000) {
        fprintf(stderr, "权重文件的词表大小异常\n");
        return nullptr;
    }
    itos->clear();
    for (int i = 0; i < nchar; ++i) itos->push_back(r.read_text());
    r.read_text();  // 语料名
    if (!r.ok()) {
        fprintf(stderr, "%s\n", r.error().c_str());
        return nullptr;
    }

    auto model = std::make_unique<CharLSTM>(V, D, H, L, 0);
    r.read_tensor(model->emb().data(), model->emb().size());
    r.read_tensor(model->head_w().data(), model->head_w().size());
    r.read_tensor(model->head_b().data(), model->head_b().size());
    for (int l = 0; l < L; ++l) {
        LSTMLayer& ly = model->layer(l);
        r.read_tensor(ly.W_ih.data(), ly.W_ih.size());
        r.read_tensor(ly.b_ih.data(), ly.b_ih.size());
        r.read_tensor(ly.W_hh.data(), ly.W_hh.size());
        r.read_tensor(ly.b_hh.data(), ly.b_hh.size());
    }
    if (!r.ok()) {
        fprintf(stderr, "%s\n", r.error().c_str());
        return nullptr;
    }
    r.close();
    return model;
}

size_t count_params(const std::vector<Param*>& ps) {
    size_t n = 0;
    for (const Param* p : ps) n += p->size();
    return n;
}

int cmd_char_lstm(const Args& args) {
    const fs::path root = project_root();
    const fs::path data_dir = root / "data";
    const fs::path ckpt_path = args.has("checkpoint")
                                   ? fs::path(args.get("checkpoint", ""))
                                   : fs::path("artifacts") / "checkpoints" / "char_lstm.cclm";
    const std::string corpus_name = args.get("corpus", "poetry");
    const int steps = args.get_int("steps", 2000);
    const int max_new = args.get_int("max-new-tokens", 100);
    const int top_k = args.get_int("top-k", 40);
    const float temperature = args.get_float("temperature", 0.9f);

    std::string text;
    if (args.has("data")) {
        text = read_text_file(args.get("data", ""));
        if (text.empty()) {
            fprintf(stderr, "无法读取语料 %s\n", args.get("data", "").c_str());
            return 1;
        }
    } else if (corpus_name == "nltk-words") {
        text = load_nltk_words((data_dir / "nltk_words.txt").string());
    } else {
        text = poetry_corpus();
    }
    CharCorpus corpus = CharCorpus::build(text);
    // 语料必须能切出至少一个长度为 CHAR_BLOCK 的窗口，否则窗口起点会被算成负数。
    if ((int)corpus.data.size() <= CHAR_BLOCK + 2) {
        fprintf(stderr, "语料只有 %zu 个字符，不足以切出 block=%d 的训练窗口\n",
                corpus.data.size(), CHAR_BLOCK);
        return 1;
    }

    std::unique_ptr<CharLSTM> model;
    if (args.has("load")) {
        std::vector<std::string> itos;
        model = load_char_checkpoint(resolve_project_path(root, args.get("load", "")), &itos);
        if (!model) return 1;
        if (itos != corpus.itos) {
            fprintf(stderr, "权重文件的字符词表与当前语料不一致，请使用相同 --corpus\n");
            return 1;
        }
        printf("已加载预训练权重 %s\n", args.get("load", "").c_str());
    } else {
        model = std::make_unique<CharLSTM>(corpus.vocab_size(), CHAR_D_MODEL, CHAR_HIDDEN,
                                           CHAR_LAYERS, 2024);
    }

    printf("语料 %zu 字符  词表 %d  参数量 %zu\n", corpus.text.size(), corpus.vocab_size(),
           count_params(model->params()));

    if (steps > 0) {
        printf("----------------------------------------\n开始训练 ...\n");
        float loss = train_char_lm(*model, corpus.data, steps, CHAR_BLOCK, CHAR_BATCH,
                                   CHAR_LR, std::max(1, steps / 10));
        printf("训练结束：loss %.4f  ppl %.1f\n", loss, std::exp(loss));
        float val = eval_char_lm(*model, corpus.data, CHAR_BLOCK, CHAR_BATCH, 10);
        printf("评估（同样本分布）loss %.4f  ppl %.1f\n", val, std::exp(val));
        if (save_char_checkpoint(*model, corpus, corpus_name,
                                 resolve_project_path(root, ckpt_path))) {
            printf("权重已保存 -> %s\n", ckpt_path.u8string().c_str());
        }
    }

    std::vector<std::pair<std::string, float>> prompts;
    const auto& given = args.get_all("prompt");
    if (!given.empty()) {
        for (const auto& p : given) {
            if (!p.empty()) prompts.emplace_back(p, temperature);
        }
    } else {
        std::string base = first_chars(corpus.text, 12);
        if (base.empty()) base = first_chars(corpus.text, 1);
        for (float t : {0.7f, 1.0f, 1.3f}) prompts.emplace_back(base, t);
    }

    printf("----------------------------------------\n生成示例:\n");
    for (const auto& pr : prompts) {
        printf("\n[temperature=%.1f]  prompt: %s\n", pr.second, pr.first.c_str());
        printf("%s\n", generate_chars(*model, corpus, pr.first, max_new, pr.second, top_k)
                           .c_str());
        fflush(stdout);
    }

    if (args.has("interactive")) {
        printf("进入交互模式：输入 prompt 回车续写，空行 / exit 退出\n");
        std::string line;
        while (true) {
            printf(">>> ");
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line.empty() || line == "exit" || line == "quit") break;
            printf("%s\n",
                   generate_chars(*model, corpus, line, max_new, temperature, top_k).c_str());
            fflush(stdout);
        }
    }
    return 0;
}

// ======================= Transformer =======================

std::string generate_gpt(GPT& model, BPETokenizer& tok, const std::string& prompt,
                         int max_new, float temperature, int top_k) {
    std::vector<int> ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(32);
    const int block = model.config().block_size;
    IntBuffer d;
    for (int i = 0; i < max_new; ++i) {
        int T = std::min((int)ids.size(), block);
        std::vector<int> win(ids.end() - T, ids.end());
        if ((size_t)T > d.count()) d.allocate((size_t)T);
        d.copy_from_host(win.data(), win.size());
        model.forward(d.data(), nullptr, 1, T, 0.0f, false);
        std::vector<float> logits = model.last_logits(1, T);
        int nxt = sample_token(logits.data(), model.config().vocab_size, temperature, top_k,
                               0x9E3779B9ull * (uint64_t)(i + 1) + 11);
        ids.push_back(nxt);
    }
    return tok.decode(ids);
}

float estimate_gpt_loss(GPT& model, const std::vector<int>& data, int block, int batch,
                        int iters) {
    IntBuffer dx((size_t)block * batch), dy((size_t)block * batch);
    std::mt19937 rng(321);
    std::vector<int> x, y;
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        sample_batch(data, block, batch, false, rng, x, y);
        dx.copy_from_host(x.data(), x.size());
        dy.copy_from_host(y.data(), y.size());
        total += model.forward(dx.data(), dy.data(), batch, block, 0.0f, false);
    }
    return (float)(total / iters);
}

void train_gpt(GPT& model, const std::vector<int>& train_data, const std::vector<int>& val_data,
               int steps, int block, int batch, float lr, int warmup, int eval_every) {
    Trainer opt(lr, 0.9f, 0.95f, 1e-8f, 0.01f, true);
    for (Param* p : model.params()) opt.add(p);

    IntBuffer dx((size_t)block * batch), dy((size_t)block * batch);
    std::mt19937 rng(12345);
    std::vector<int> x, y;
    Timer timer;
    float last_val = -1.0f;
    ProgressBar bar(steps);
    for (int step = 1; step <= steps; ++step) {
        float cur_lr;
        if (step <= warmup) {
            cur_lr = lr * (float)step / (float)warmup;
        } else {
            float progress = (float)(step - warmup) / (float)std::max(1, steps - warmup);
            cur_lr = 0.1f * lr + 0.9f * lr * 0.5f * (1.0f + std::cos(3.14159265f * progress));
        }
        opt.set_lr(cur_lr);

        sample_batch(train_data, block, batch, false, rng, x, y);
        dx.copy_from_host(x.data(), x.size());
        dy.copy_from_host(y.data(), y.size());

        model.set_step((uint64_t)step);
        model.zero_grad();
        float loss = model.forward(dx.data(), dy.data(), batch, block, 0.1f, true);
        model.backward();
        opt.clip_gradients(1.0f);
        opt.step(step);

        if (bar.enabled()) {
            if (step % eval_every == 0 || step == 1) {
                last_val = estimate_gpt_loss(model, val_data, block, batch, 10);
            }
            const double per = timer.elapsed_ms() / step;
            char extra[160];
            if (last_val >= 0.0f) {
                std::snprintf(extra, sizeof(extra),
                              "loss %.4f  val %.4f  ppl %7.1f  lr %.2e  %.1f ms/step  ETA %s", loss,
                              last_val, std::exp(last_val), cur_lr, per,
                              format_eta(per * (steps - step) * 0.001).c_str());
            } else {
                std::snprintf(extra, sizeof(extra),
                              "loss %.4f  lr %.2e  %.1f ms/step  ETA %s", loss, cur_lr, per,
                              format_eta(per * (steps - step) * 0.001).c_str());
            }
            bar.update(step, extra);
        } else if (step % eval_every == 0 || step == 1) {
            last_val = estimate_gpt_loss(model, val_data, block, batch, 10);
            double ms = timer.elapsed_ms();
            printf("step %5d  train %.4f  val %.4f  ppl %8.1f  lr %.2e  %.1f ms/step\n",
                   step, loss, last_val, std::exp(last_val), cur_lr, ms / step);
            fflush(stdout);
        }
    }
    bar.finish();
}

bool save_gpt_checkpoint(GPT& model, const BPETokenizer& tok, const fs::path& path) {
    fs::create_directories(path.parent_path());
    CheckpointWriter w;
    if (!w.open(path.string(), 2)) {
        fprintf(stderr, "%s\n", w.error().c_str());
        return false;
    }
    const GPTConfig& c = model.config();
    w.write_i32(c.vocab_size);
    w.write_i32(c.block_size);
    w.write_i32(c.n_layer);
    w.write_i32(c.n_head);
    w.write_i32(c.n_embd);
    w.write_i32((int32_t)tok.merges().size());
    for (const auto& m : tok.merges()) {
        w.write_i32(m.first);
        w.write_i32(m.second);
    }
    w.write_tensor(model.tok_emb().data(), model.tok_emb().size());
    w.write_tensor(model.pos_emb().data(), model.pos_emb().size());
    for (int l = 0; l < c.n_layer; ++l) {
        GPTBlock& b = model.block(l);
        for (Param* p : b.params()) w.write_tensor(p->data(), p->size());
    }
    w.write_tensor(model.lnf_g().data(), model.lnf_g().size());
    w.write_tensor(model.lnf_b().data(), model.lnf_b().size());
    bool ok = w.close();
    if (!ok) fprintf(stderr, "%s\n", w.error().c_str());
    return ok;
}

std::unique_ptr<GPT> load_gpt_checkpoint(const fs::path& path, GPTConfig* cfg,
                                         std::vector<std::pair<int, int>>* merges) {
    CheckpointReader r;
    if (!r.open(path.string())) {
        fprintf(stderr, "%s\n", r.error().c_str());
        return nullptr;
    }
    if (r.model_type() != 2) {
        fprintf(stderr, "权重文件不是 transformer 类型\n");
        return nullptr;
    }
    cfg->vocab_size = r.read_i32();
    cfg->block_size = r.read_i32();
    cfg->n_layer = r.read_i32();
    cfg->n_head = r.read_i32();
    cfg->n_embd = r.read_i32();
    if (cfg->vocab_size <= 0 || cfg->block_size <= 0 || cfg->n_layer <= 0 ||
        cfg->n_head <= 0 || cfg->n_embd <= 0 || cfg->n_embd % cfg->n_head != 0) {
        fprintf(stderr, "权重文件中的模型配置非法\n");
        return nullptr;
    }
    int nmerge = r.read_i32();
    if (nmerge < 0 || nmerge > 1000000) {
        fprintf(stderr, "权重文件的 merges 数量异常\n");
        return nullptr;
    }
    merges->clear();
    merges->reserve((size_t)nmerge);
    for (int i = 0; i < nmerge; ++i) {
        int a = r.read_i32();
        int b = r.read_i32();
        merges->emplace_back(a, b);
    }
    if (!r.ok()) {
        fprintf(stderr, "%s\n", r.error().c_str());
        return nullptr;
    }

    auto model = std::make_unique<GPT>(*cfg, 0);
    r.read_tensor(model->tok_emb().data(), model->tok_emb().size());
    r.read_tensor(model->pos_emb().data(), model->pos_emb().size());
    for (int l = 0; l < cfg->n_layer; ++l) {
        GPTBlock& b = model->block(l);
        for (Param* p : b.params()) r.read_tensor(p->data(), p->size());
    }
    r.read_tensor(model->lnf_g().data(), model->lnf_g().size());
    r.read_tensor(model->lnf_b().data(), model->lnf_b().size());
    if (!r.ok()) {
        fprintf(stderr, "%s\n", r.error().c_str());
        return nullptr;
    }
    r.close();
    return model;
}

int cmd_transformer(const Args& args) {
    const fs::path root = project_root();
    const fs::path data_dir = root / "data";
    const fs::path tokenizer_dir = fs::path("artifacts") / "tokenizer";
    const fs::path merges_path = tokenizer_dir / "bpe_merges.json";
    const fs::path bundled_merges_path = fs::path("data") / "bpe_merges.json";
    const fs::path ckpt_path = args.has("checkpoint")
                                   ? fs::path(args.get("checkpoint", ""))
                                   : fs::path("artifacts") / "checkpoints" / "transformer.cclm";
    const int steps = args.get_int("steps", 2000);
    const int max_new = args.get_int("max-new-tokens", 120);
    const int top_k = args.get_int("top-k", 40);
    const float temperature = args.get_float("temperature", 0.9f);
    const int batch = args.get_int("batch-size", 24);
    const std::string corpus_name = args.get("corpus", "shakespeare");

    std::string text;
    if (args.has("data")) {
        text = read_text_file(args.get("data", ""));
    } else if (corpus_name == "nltk-words") {
        text = load_nltk_words((data_dir / "nltk_words.txt").string());
    } else {
        text = load_shakespeare_or_fallback((data_dir / "tinyshakespeare.txt").string());
    }
    if (text.empty()) {
        fprintf(stderr, "语料为空，请检查 --data 或 data/ 目录\n");
        return 1;
    }

    GPTConfig cfg;
    std::unique_ptr<GPT> model;
    BPETokenizer tok;

    if (args.has("load")) {
        std::vector<std::pair<int, int>> merges;
        model = load_gpt_checkpoint(resolve_project_path(root, args.get("load", "")), &cfg,
                                    &merges);
        if (!model) return 1;
        tok = BPETokenizer(merges);
        printf("从权重恢复分词器：词表 %d\n", tok.vocab_size());
    } else {
        const int vocab_size = args.get_int("vocab-size", 16384);
        const bool retrain = args.has("retrain-bpe");
        const fs::path load_merges_path = fs::exists(resolve_project_path(root, merges_path))
                                              ? merges_path
                                              : bundled_merges_path;
        if (!retrain && fs::exists(resolve_project_path(root, load_merges_path))) {
            if (!BPETokenizer::load(resolve_project_path(root, load_merges_path).string(), &tok)) {
                fprintf(stderr, "读取缓存分词器失败：%s\n", load_merges_path.u8string().c_str());
                return 1;
            }
            printf("加载缓存分词器：%s（词表 %d）\n", load_merges_path.u8string().c_str(),
                   tok.vocab_size());
            if (tok.vocab_size() != vocab_size) {
                printf("注意：缓存词表 %d 与 --vocab-size %d 不一致，以缓存为准\n",
                       tok.vocab_size(), vocab_size);
            }
        } else {
            printf("训练 BPE 分词器（词表 %d）...\n", vocab_size);
            std::string bpe_text = text;
            int bpe_chars = args.get_int("bpe-chars", 0);
            if (bpe_chars > 0 && (size_t)bpe_chars < bpe_text.size())
                bpe_text = bpe_text.substr(0, (size_t)bpe_chars);
            if (args.get("bpe-extra", "none") == "nltk-words") {
                bpe_text = load_nltk_words((data_dir / "nltk_words.txt").string()) + "\n" +
                           bpe_text;
                printf("BPE 训练文本已加入 NLTK 英文词表\n");
            }
            tok = BPETokenizer::train(bpe_text, vocab_size, true);
            fs::create_directories(resolve_project_path(root, tokenizer_dir));
            if (tok.save(resolve_project_path(root, merges_path).string()))
                printf("分词器已缓存 -> %s\n", merges_path.u8string().c_str());
        }
        cfg.vocab_size = tok.vocab_size();
        cfg.block_size = args.get_int("block-size", 256);
        cfg.n_layer = args.get_int("n-layer", 12);
        cfg.n_head = args.get_int("n-head", 12);
        cfg.n_embd = args.get_int("n-embd", 576);
        if (cfg.n_embd % cfg.n_head != 0) {
            fprintf(stderr, "n_embd(%d) 必须能被 n_head(%d) 整除\n", cfg.n_embd,
                    cfg.n_head);
            return 1;
        }
        model = std::make_unique<GPT>(cfg, 2024);
    }

    const int block = cfg.block_size;
    printf("语料 %zu 字符\n", text.size());

    std::vector<int> ids = tok.encode(text);
    const size_t n_val = std::max<size_t>((size_t)block + 2, ids.size() / 20);
    if (ids.size() <= n_val + (size_t)block + 2) {
        fprintf(stderr, "语料太短（%zu token），无法切分训练/验证集\n", ids.size());
        return 1;
    }
    std::vector<int> train_data(ids.begin(), ids.end() - (long)n_val);
    std::vector<int> val_data(ids.end() - (long)n_val, ids.end());
    printf("token 数 %zu（压缩比 %.2f 字符/token）  训练 %zu  验证 %zu\n", ids.size(),
           text.size() / (double)ids.size(), train_data.size(), val_data.size());

    if (args.has("load")) printf("已加载预训练权重 %s\n", args.get("load", "").c_str());
    printf("模型参数量 %zu（%d 层, %d 头, d_model=%d）\n", count_params(model->params()),
           cfg.n_layer, cfg.n_head, cfg.n_embd);
    double est = (double)cfg.estimate_memory(batch) / (1024.0 * 1024.0);
    printf("预计显存占用约 %.0f MB（batch=%d, block=%d）\n", est, batch, block);

    if (steps > 0) {
        printf("----------------------------------------\n开始训练 ...\n");
        train_gpt(*model, train_data, val_data, steps, block, batch, 3e-4f, 100,
                  std::max(1, steps / 8));
        if (save_gpt_checkpoint(*model, tok, resolve_project_path(root, ckpt_path))) {
            printf("权重已保存 -> %s\n", ckpt_path.u8string().c_str());
        }
    }

    std::vector<std::pair<std::string, float>> prompts;
    const auto& given = args.get_all("prompt");
    if (!given.empty()) {
        for (const auto& p : given) {
            if (!p.empty()) prompts.emplace_back(p, temperature);
        }
    } else {
        for (const char* p : {"ROMEO:", "What is the", "The king "})
            for (float t : {0.8f, 1.1f}) prompts.emplace_back(p, t);
    }

    printf("----------------------------------------\n生成示例:\n");
    for (const auto& pr : prompts) {
        printf("\n[temp=%.1f] %s\n", pr.second, pr.first.c_str());
        printf("%s\n", generate_gpt(*model, tok, pr.first, max_new, pr.second, top_k).c_str());
        fflush(stdout);
    }

    if (args.has("interactive")) {
        printf("进入交互模式：输入 prompt 回车续写，空行 / exit 退出\n");
        std::string line;
        while (true) {
            printf(">>> ");
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line.empty() || line == "exit" || line == "quit") break;
            printf("%s\n", generate_gpt(*model, tok, line, max_new, temperature, top_k).c_str());
            fflush(stdout);
        }
    }
    return 0;
}

// 不认识 / 本版不支持的选项给出提示，避免拼写错误被静默忽略。
void warn_unknown(const Args& a, const std::vector<std::string>& known, const char* cmd) {
    for (const auto& kv : a.kv) {
        bool ok = false;
        for (const auto& k : known) {
            if (k == kv.first) {
                ok = true;
                break;
            }
        }
        if (!ok)
            fprintf(stderr, "警告：%s 不支持选项 --%s，已忽略（用 --help 查看可用选项）\n",
                    cmd, kv.first.c_str());
    }
}

const std::vector<std::string>& char_lstm_keys() {
    static const std::vector<std::string> k = {
        "steps",    "corpus",      "data",     "prompt",   "max-new-tokens",
        "temperature", "top-k",    "checkpoint", "load",   "interactive",
        "device",   "scratch",     "intel-npu", "help",    "h"};
    return k;
}

const std::vector<std::string>& transformer_keys() {
    static const std::vector<std::string> k = {
        "steps",   "corpus",   "data",     "batch-size", "block-size",
        "n-layer", "n-head",   "n-embd",   "vocab-size", "bpe-chars",
        "retrain-bpe", "bpe-extra", "prompt", "max-new-tokens",
        "temperature", "top-k", "checkpoint", "load",   "interactive",
        "device",  "intel-npu", "help",    "h"};
    return k;
}

}  // namespace

void print_usage() {
    printf(
        "llm-lab CUDA C++ 版\n"
        "\n"
        "用法: llm_cuda <子命令> [选项]\n"
        "      llm_cuda <子命令> --help\n"
        "      llm_cuda --help\n"
        "\n"
        "子命令:\n"
        "  verify        算子自检 + 两个模型的反向传播数值梯度检查\n"
        "  char-lstm     字符级 LSTM 语言模型（训练 + 生成）\n"
        "  transformer   BPE + GPT 语言模型（训练 + 生成）\n"
        "\n"
        "示例:\n"
        "  llm_cuda verify\n"
        "  llm_cuda char-lstm --steps 300\n"
        "  llm_cuda transformer --steps 200 --n-layer 4 --n-head 4 --n-embd 192\n"
        "\n"
        "用 llm_cuda <子命令> --help 查看该子命令的全部选项。\n");
}

void print_verify_help() {
    printf(
        "用法: llm_cuda verify\n"
        "\n"
        "依次运行两组自检，全部通过时退出码为 0：\n"
        "  1. 算子自检：matmul（含转置）、softmax、GELU、LayerNorm（前向 + 数值梯度）、\n"
        "     交叉熵 loss/dlogits、UTF-8 切分、字符词表、top-k 采样；\n"
        "  2. 梯度自检：LSTM 与 GPT 各参数的中心差分对比，覆盖多层堆叠与 dropout 路径。\n");
}

void print_char_lstm_help() {
    printf(
        "用法: llm_cuda char-lstm [选项]\n"
        "\n"
        "字符级 LSTM 语言模型：Embedding(64) -> Dropout(0.1) -> 2 层手写 LSTM(192)\n"
        "-> Linear。默认语料为内置古诗词，默认训练 2000 步后保存权重并生成示例。\n"
        "\n"
        "选项:\n"
        "  --steps N            训练步数（默认 2000；0 表示跳过训练只做生成）\n"
        "  --corpus NAME        内置语料：poetry（默认）、nltk-words\n"
        "  --data PATH          自定义 UTF-8 语料文件（优先于 --corpus）\n"
        "  --prompt TEXT        生成用的 prompt，可重复传入；不给则用内置示例\n"
        "  --max-new-tokens N   每次生成的字符数（默认 100）\n"
        "  --temperature F      采样温度，越大越发散（默认 0.9）\n"
        "  --top-k N            top-k 采样，0 表示不截断（默认 40）\n"
        "  --checkpoint PATH    训练后权重保存路径（默认 artifacts/checkpoints/char_lstm.cclm）\n"
        "  --load PATH          加载已有权重，配合 --steps 0 可只做生成\n"
        "  --interactive        生成后进入交互式续写（空行或 exit/quit 退出）\n"
        "  -h, --help           显示本帮助\n"
        "\n"
        "兼容参数（本版固定使用 CUDA，传入会被忽略）：--device、--scratch、--intel-npu\n"
        "\n"
        "示例:\n"
        "  llm_cuda char-lstm --steps 300\n"
        "  llm_cuda char-lstm --steps 0 --load artifacts/checkpoints/char_lstm.cclm "
        "--prompt \"床前明月光\"\n");
}

void print_transformer_help() {
    printf(
        "用法: llm_cuda transformer [选项]\n"
        "\n"
        "BPE + GPT 语言模型：词/位置嵌入 -> N×Pre-LN Block（因果自注意力 + GELU MLP）\n"
        "-> LN_f -> 与词嵌入共享权重的输出头。默认语料为 TinyShakespeare。\n"
        "\n"
        "选项:\n"
        "  --steps N            训练步数（默认 2000；0 表示跳过训练只做生成）\n"
        "  --corpus NAME        内置语料：shakespeare（默认）、nltk-words\n"
        "  --data PATH          自定义 UTF-8 语料文件（优先于 --corpus）\n"
        "  --batch-size N       批大小（默认 24）\n"
        "  --block-size N       上下文长度（默认 256）\n"
        "  --n-layer N          Transformer 层数（默认 12）\n"
        "  --n-head N           注意力头数（默认 12）\n"
        "  --n-embd N           隐层维度，必须能被 --n-head 整除（默认 576）\n"
        "  --vocab-size N       BPE 词表大小（默认 16384 = 256 基础字节 + 合并数）\n"
        "  --bpe-chars N        训练 BPE 时只用前 N 个字符，0 表示全部（默认 0）\n"
        "  --retrain-bpe        忽略缓存的分词器，重新训练 BPE\n"
        "  --bpe-extra NAME     重建 BPE 时额外加入的语料：none（默认）、nltk-words\n"
        "  --prompt TEXT        生成用的 prompt，可重复传入\n"
        "  --max-new-tokens N   每次生成的 token 数（默认 120）\n"
        "  --temperature F      采样温度（默认 0.9）\n"
        "  --top-k N            top-k 采样，0 表示不截断（默认 40）\n"
        "  --checkpoint PATH    权重保存路径（默认 artifacts/checkpoints/transformer.cclm）\n"
        "  --load PATH          加载已有权重，配合 --steps 0 可只做生成\n"
        "  --interactive        生成后进入交互式续写\n"
        "  -h, --help           显示本帮助\n"
        "\n"
        "兼容参数（本版固定使用 CUDA，传入会被忽略）：--device、--intel-npu\n"
        "\n"
        "示例:\n"
        "  llm_cuda transformer --steps 200 --n-layer 4 --n-head 4 --n-embd 192 "
        "--block-size 128 --batch-size 16\n"
        "  llm_cuda transformer --steps 0 --load artifacts/checkpoints/transformer.cclm "
        "--prompt \"ROMEO:\"\n");
}

namespace {

// 全局或子命令级别是否请求了帮助。
bool wants_help(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-h" || s == "--help" || s == "/?") return true;
    }
    return false;
}

// Windows 下 main 的 argv 是 ANSI(GBK) 编码，中文 prompt 会被按 UTF-8 解析而失效。
// 这里直接取宽字符命令行再转 UTF-8，保证中文参数可用。
std::vector<std::string> args_utf8(int argc, char** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv != nullptr) {
        out.reserve((size_t)wargc);
        for (int i = 0; i < wargc; ++i) {
            int need = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr,
                                           nullptr);
            std::string s;
            if (need > 1) {
                s.resize((size_t)need - 1);
                WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], need, nullptr, nullptr);
            }
            out.push_back(std::move(s));
        }
        LocalFree(wargv);
        return out;
    }
#endif
    out.reserve((size_t)argc);
    for (int i = 0; i < argc; ++i) out.push_back(argv[i]);
    return out;
}

}  // namespace

static int run_program(int argc, char** argv) {
#ifdef _WIN32
    // 源码里的中文都是 UTF-8；控制台默认代码页是 GBK，不改会导致帮助/日志乱码。
    // 输入也切到 UTF-8，这样交互模式下读到的中文 prompt 仍是 UTF-8 字节。
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    // 换成 UTF-8 编码的参数（Windows 下原始 argv 是 ANSI）。
    std::vector<std::string> av = args_utf8(argc, argv);
    std::vector<char*> a8;
    a8.reserve(av.size());
    for (auto& s : av) a8.push_back(s.data());
    if (!a8.empty()) {
        argc = (int)a8.size();
        argv = a8.data();
    }

    if (argc < 2) {
        print_usage();
        return 0;
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help" || cmd == "/?") {
        print_usage();
        return 0;
    }
    const bool help = wants_help(argc, argv);

    if (cmd == "verify") {
        if (help) {
            print_verify_help();
            return 0;
        }
        print_device_info();
        selftest_ops();
        printf("== 模型梯度自检 ==\n");
        check_lstm_grad();
        check_gpt_grad();
        printf("== 自检完成：%s ==\n", g_fail == 0 ? "全部通过" : "存在失败项");
        return g_fail == 0 ? 0 : 1;
    }
    if (cmd == "char-lstm") {
        if (help) {
            print_char_lstm_help();
            return 0;
        }
        print_device_info();
        Args args = parse_args(argc, argv, 2);
        warn_unknown(args, char_lstm_keys(), "char-lstm");
        return cmd_char_lstm(args);
    }
    if (cmd == "transformer") {
        if (help) {
            print_transformer_help();
            return 0;
        }
        print_device_info();
        Args args = parse_args(argc, argv, 2);
        warn_unknown(args, transformer_keys(), "transformer");
        return cmd_transformer(args);
    }

    fprintf(stderr, "未知子命令：%s\n\n", cmd.c_str());
    print_usage();
    return 1;
}

int main(int argc, char** argv) {
    try {
        return run_program(argc, argv);
    } catch (const std::exception& exception) {
        // 管道/GUI 下也应得到可读原因，而不是只留下 0xE06D7363。
        std::fflush(stdout);
        std::fprintf(stderr, "\n未捕获的 C++ 异常：%s\n", exception.what());
        std::fflush(stderr);
        return 1;
    } catch (...) {
        std::fflush(stdout);
        std::fprintf(stderr, "\n未捕获的未知 C++ 异常。\n");
        std::fflush(stderr);
        return 1;
    }
}

