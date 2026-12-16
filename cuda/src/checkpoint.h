#pragma once
// 极简二进制权重格式（自有格式，替代 PyTorch 的 torch.save）：
//   char[4] magic "CLLM" | int32 version | int32 model_type | 若干 int32 头部 | 张量数据
// 张量统一以 float32 小端顺序写入，读取方必须按相同顺序调用 read_tensor。
#include <cstdint>
#include <cstdio>
#include <string>

class CheckpointWriter {
public:
    ~CheckpointWriter() { close(); }

    bool open(const std::string& path, int32_t model_type);
    void write_i32(int32_t v);
    // 从设备内存写出一段 float 张量（分块拷回主机，避免一次申请过大内存）。
    void write_tensor(const float* device_ptr, size_t n);
    // int32 长度 + UTF-8 字节。
    void write_text(const std::string& s);
    void write_raw(const void* data, size_t bytes);
    bool close();
    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

private:
    void fail(const std::string& msg);

    FILE* f_ = nullptr;
    bool ok_ = true;
    std::string err_;
};

class CheckpointReader {
public:
    ~CheckpointReader() { close(); }

    bool open(const std::string& path);
    int32_t model_type() const { return model_type_; }
    int32_t read_i32();
    void read_tensor(float* device_ptr, size_t n);
    std::string read_text();
    void read_raw(void* data, size_t bytes);
    void close();
    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

private:
    void fail(const std::string& msg);

    FILE* f_ = nullptr;
    int32_t model_type_ = 0;
    bool ok_ = true;
    std::string err_;
};
