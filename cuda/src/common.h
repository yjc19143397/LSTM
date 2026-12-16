#pragma once
// 公共定义：CUDA 错误检查、主机/设备内存辅助、计时。
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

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
