#pragma once
// 从零实现的 byte-level BPE 分词器（对应 Python 版 tokenizer.py）。
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// GPT-2 风格预分词，等价于 Python 版的 PRETOKEN_RE：
//   缩写 / 可选前导空格的字母串 / 数字串 / 单个汉字 / 标点串 / 空白串
std::vector<std::string> pretokenize(const std::string& text);

class BPETokenizer {
public:
    BPETokenizer() = default;
    explicit BPETokenizer(const std::vector<std::pair<int, int>>& merges);

    // 训练：每轮统计相邻 token 对频次，合并频次最大（同频时取字典序最大）的一对。
    static BPETokenizer train(const std::string& text, int vocab_size, bool verbose = true);

    std::vector<int> encode(const std::string& text);
    std::string decode(const std::vector<int>& ids) const;

    int vocab_size() const { return (int)vocab_.size(); }
    const std::vector<std::pair<int, int>>& merges() const { return merges_; }

    // 与 Python 版一致的 JSON 文本格式 {"merges": [[a,b], ...]}
    bool save(const std::string& path) const;
    static bool load(const std::string& path, BPETokenizer* out);

private:
    void rebuild();
    const std::vector<int>& encode_piece(const std::string& piece);

    std::vector<std::pair<int, int>> merges_;
    std::unordered_map<uint64_t, int> ranks_;
    std::vector<std::string> vocab_;  // 每个 token 对应的字节串
    std::unordered_map<std::string, std::vector<int>> cache_;
};
