#include "checkpoint.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "common.h"

namespace {
constexpr char kMagic[4] = {'C', 'L', 'L', 'M'};
constexpr int32_t kVersion = 1;
constexpr size_t kChunk = 1u << 20;  // 每次最多拷 1M 个 float
}  // namespace

void CheckpointWriter::fail(const std::string& msg) {
    if (ok_) {
        ok_ = false;
        err_ = msg;
    }
}

bool CheckpointWriter::open(const std::string& path, int32_t model_type) {
    f_ = fopen(path.c_str(), "wb");
    if (f_ == nullptr) {
        fail("无法写入 " + path);
        return false;
    }
    write_raw(kMagic, 4);
    write_i32(kVersion);
    write_i32(model_type);
    return ok_;
}

void CheckpointWriter::write_i32(int32_t v) {
    if (!ok_) return;
    if (fwrite(&v, sizeof(v), 1, f_) != 1) fail("写入 int32 失败");
}

void CheckpointWriter::write_raw(const void* data, size_t bytes) {
    if (!ok_ || bytes == 0) return;
    if (fwrite(data, 1, bytes, f_) != bytes) fail("写入字节失败");
}

void CheckpointWriter::write_text(const std::string& s) {
    write_i32((int32_t)s.size());
    write_raw(s.data(), s.size());
}

void CheckpointWriter::write_tensor(const float* device_ptr, size_t n) {
    if (!ok_ || n == 0) return;
    std::vector<float> host(kChunk);
    size_t done = 0;
    while (done < n) {
        size_t cnt = std::min(kChunk, n - done);
        CUDA_CHECK(cudaMemcpy(host.data(), device_ptr + done, cnt * sizeof(float),
                              cudaMemcpyDeviceToHost));
        if (fwrite(host.data(), sizeof(float), cnt, f_) != cnt) {
            fail("写入张量失败");
            return;
        }
        done += cnt;
    }
}

bool CheckpointWriter::close() {
    if (f_ != nullptr) {
        if (fclose(f_) != 0) fail("关闭文件失败");
        f_ = nullptr;
    }
    return ok_;
}

void CheckpointReader::fail(const std::string& msg) {
    if (ok_) {
        ok_ = false;
        err_ = msg;
    }
}

bool CheckpointReader::open(const std::string& path) {
    f_ = fopen(path.c_str(), "rb");
    if (f_ == nullptr) {
        fail("未找到权重文件 " + path);
        return false;
    }
    char magic[4] = {0};
    if (fread(magic, 1, 4, f_) != 4 || memcmp(magic, kMagic, 4) != 0) {
        fail("文件不是本程序的权重格式：" + path);
        return false;
    }
    int32_t ver = read_i32();
    if (!ok_ || ver != kVersion) {
        fail("权重文件版本不匹配");
        return false;
    }
    model_type_ = read_i32();
    return ok_;
}

int32_t CheckpointReader::read_i32() {
    int32_t v = 0;
    if (!ok_) return 0;
    if (fread(&v, sizeof(v), 1, f_) != 1) {
        fail("读取 int32 失败（文件可能被截断）");
        return 0;
    }
    return v;
}

void CheckpointReader::read_raw(void* data, size_t bytes) {
    if (!ok_ || bytes == 0) return;
    if (fread(data, 1, bytes, f_) != bytes) fail("读取字节失败（文件可能被截断）");
}

std::string CheckpointReader::read_text() {
    int32_t len = read_i32();
    if (!ok_ || len < 0) {
        if (ok_) fail("非法的文本长度");
        return std::string();
    }
    std::string s((size_t)len, '\0');
    read_raw(&s[0], (size_t)len);
    return s;
}

void CheckpointReader::read_tensor(float* device_ptr, size_t n) {
    if (!ok_ || n == 0) return;
    std::vector<float> host(kChunk);
    size_t done = 0;
    while (done < n) {
        size_t cnt = std::min(kChunk, n - done);
        if (fread(host.data(), sizeof(float), cnt, f_) != cnt) {
            fail("读取张量失败（文件可能被截断）");
            return;
        }
        CUDA_CHECK(cudaMemcpy(device_ptr + done, host.data(), cnt * sizeof(float),
                              cudaMemcpyHostToDevice));
        done += cnt;
    }
}

void CheckpointReader::close() {
    if (f_ != nullptr) {
        fclose(f_);
        f_ = nullptr;
    }
}
