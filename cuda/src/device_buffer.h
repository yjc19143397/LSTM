#pragma once
// RAII 设备内存封装：统一管理 cudaMalloc/cudaFree，并提供主机<->设备拷贝。
#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

#include "common.h"

// 一维 float32 张量（行主序），形状信息由使用方自行记录。
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            count_ = other.count_;
            other.data_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    ~DeviceBuffer() { release(); }

    void allocate(size_t count) {
        release();
        if (count == 0) return;
        CUDA_CHECK(cudaMalloc(&data_, count * sizeof(float)));
        count_ = count;
    }

    // 分配并清零；用于累加型梯度缓冲。
    void allocate_zero(size_t count) {
        allocate(count);
        if (count > 0) CUDA_CHECK(cudaMemset(data_, 0, count * sizeof(float)));
    }

    void release() {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
        }
        count_ = 0;
    }

    float* data() { return data_; }
    const float* data() const { return data_; }
    size_t count() const { return count_; }

    void zero() {
        if (count_ > 0) CUDA_CHECK(cudaMemset(data_, 0, count_ * sizeof(float)));
    }

    void copy_from_host(const float* src, size_t n) {
        if (n > 0) CUDA_CHECK(cudaMemcpy(data_, src, n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void copy_to_host(float* dst, size_t n) const {
        if (n > 0) CUDA_CHECK(cudaMemcpy(dst, data_, n * sizeof(float), cudaMemcpyDeviceToHost));
    }

    std::vector<float> to_vector() const {
        std::vector<float> out(count_);
        copy_to_host(out.data(), count_);
        return out;
    }

    void from_vector(const std::vector<float>& src) {
        if (count_ != src.size()) allocate(src.size());
        copy_from_host(src.data(), src.size());
    }

private:
    float* data_ = nullptr;
    size_t count_ = 0;
};

// int32 设备缓冲：用于 Embedding 索引与 token 序列。
class IntBuffer {public:
    IntBuffer() = default;
    explicit IntBuffer(size_t count) { allocate(count); }
    ~IntBuffer() { release(); }

    IntBuffer(const IntBuffer&) = delete;
    IntBuffer& operator=(const IntBuffer&) = delete;

    void allocate(size_t count) {
        release();
        if (count == 0) return;
        CUDA_CHECK(cudaMalloc(&data_, count * sizeof(int)));
        count_ = count;
    }
    void release() {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
        }
        count_ = 0;
    }
    int* data() { return data_; }
    const int* data() const { return data_; }
    size_t count() const { return count_; }
    void copy_from_host(const int* src, size_t n) {
        if (n) CUDA_CHECK(cudaMemcpy(data_, src, n * sizeof(int), cudaMemcpyHostToDevice));
    }
    void copy_to_host(int* dst, size_t n) const {
        if (n) CUDA_CHECK(cudaMemcpy(dst, data_, n * sizeof(int), cudaMemcpyDeviceToHost));
    }
    void fill(int value, size_t n) {
        if (n) CUDA_CHECK(cudaMemset(data_, value, n * sizeof(int)));
    }

private:
    int* data_ = nullptr;
    size_t count_ = 0;
};

// uint8 设备缓冲：用于 dropout 掩码（每元素 1 字节，省显存）。
class ByteBuffer {
public:
    ByteBuffer() = default;
    explicit ByteBuffer(size_t count) { allocate(count); }
    ~ByteBuffer() { release(); }

    ByteBuffer(const ByteBuffer&) = delete;
    ByteBuffer& operator=(const ByteBuffer&) = delete;

    ByteBuffer(ByteBuffer&& other) noexcept : data_(other.data_), count_(other.count_) {
        other.data_ = nullptr;
        other.count_ = 0;
    }
    ByteBuffer& operator=(ByteBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            count_ = other.count_;
            other.data_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        release();
        if (count == 0) return;
        CUDA_CHECK(cudaMalloc(&data_, count));
        count_ = count;
    }
    void release() {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
        }
        count_ = 0;
    }
    unsigned char* data() { return data_; }
    const unsigned char* data() const { return data_; }
    size_t count() const { return count_; }

private:
    unsigned char* data_ = nullptr;
    size_t count_ = 0;
};
