#pragma once
// 公共定义：CUDA 错误检查、主机/设备内存辅助、计时。
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s -> %s\n", __FILE__,       \
                    __LINE__, #call, cudaGetErrorString(err_));               \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

inline void cuda_sync_check() { CUDA_CHECK(cudaDeviceSynchronize()); }

// 打印当前设备的名称与算力，便于确认运行时真正跑在哪张卡上。
inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("设备: %s  sm_%d%d  SM 数: %d  显存: %.1f GB\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
}

// 简单的毫秒计时器，用于训练吞吐统计。
class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}
    double elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }
    void reset() { start_ = std::chrono::steady_clock::now(); }

private:
    std::chrono::steady_clock::time_point start_;
};

// 向上取整的整数除法，用于配置 grid 大小。
inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// ---------------- 训练进度条 ----------------

// 输出是否直连终端。重定向到文件/管道时 \r 会把进度条糊成一片，此时改回逐行日志。
// LLM_PROGRESS=1/0 可强制打开/关闭，用于终端识别不准（如某些 IDE 终端）的情况。
inline bool stdout_is_tty() {
    const char* force = std::getenv("LLM_PROGRESS");
    if (force != nullptr && (force[0] == '0' || force[0] == '1')) return force[0] == '1';
#ifdef _WIN32
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

// 剩余秒数 -> mm:ss 或 h:mm:ss；数值异常时显示 --:--。
inline std::string format_eta(double seconds) {
    if (!(seconds >= 0.0) || seconds > 359999.0) return "--:--";
    int s = (int)(seconds + 0.5);
    char buf[16];
    if (s >= 3600) {
        std::snprintf(buf, sizeof(buf), "%d:%02d:%02d", s / 3600, (s / 60) % 60, s % 60);
    } else {
        std::snprintf(buf, sizeof(buf), "%02d:%02d", s / 60, s % 60);
    }
    return buf;
}

// 单行刷新的进度条：`[====>       ]  42.0% 420/1000  loss 1.2340 ... ETA 00:42`
class ProgressBar {
public:
    explicit ProgressBar(int total, int width = 24)
        : total_(total > 0 ? total : 1), width_(width), enabled_(stdout_is_tty()) {}

    bool enabled() const { return enabled_; }

    // step 为已完成步数（1 基），extra 追加在百分比之后（loss / ETA 等）。
    void update(int step, const std::string& extra) {
        if (!enabled_) return;
        double frac = (double)step / (double)total_;
        if (frac < 0.0) frac = 0.0;
        if (frac > 1.0) frac = 1.0;
        const int filled = (int)(frac * width_ + 0.5);
        std::string bar((size_t)width_, ' ');
        for (int i = 0; i < filled && i < width_; ++i) bar[(size_t)i] = '=';
        if (filled < width_) bar[(size_t)filled] = '>';

        char head[96];
        std::snprintf(head, sizeof(head), "\r  [%s] %5.1f%% %d/%d ", bar.c_str(), frac * 100.0,
                      step, total_);
        std::string line = head;
        line += extra;
        // 上一次的行更长时补空格覆盖残留字符。
        if ((int)line.size() < last_len_) line.append((size_t)(last_len_ - (int)line.size()), ' ');
        last_len_ = (int)line.size();
        std::fputs(line.c_str(), stdout);
        std::fflush(stdout);
    }

    // 结束进度条：换行，避免后续输出接在同一行。
    void finish() {
        if (!enabled_ || last_len_ == 0) return;
        std::fputc('\n', stdout);
        std::fflush(stdout);
        last_len_ = 0;
    }

private:
    int total_;
    int width_;
    int last_len_ = 0;
    bool enabled_ = false;
};
