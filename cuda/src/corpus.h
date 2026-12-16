#pragma once
// UTF-8 文本工具、字符级词表与内置语料。
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// 按 UTF-8 字符边界切分成单字符（码点）序列。
std::vector<std::string> utf8_split(const std::string& s);
// 返回一个字符占用的字节数（依据首字节）。
int utf8_char_len(unsigned char lead);

// 读取 UTF-8 文本文件；失败返回空串。
std::string read_text_file(const std::string& path);

// 字符级语料（等价 Python 版 CharCorpus）。
struct CharCorpus {
    std::string text;
    std::vector<std::string> itos;               // id -> 单字符
    std::unordered_map<std::string, int> stoi;   // 单字符 -> id
    std::vector<int> data;                       // 编码后的整段语料

    static CharCorpus build(const std::string& text);

    int vocab_size() const { return static_cast<int>(itos.size()); }

    // 编码；遇到词表外字符返回 false 并通过 bad_char 指出。
    bool encode(const std::string& s, std::vector<int>& out,
                std::string* bad_char = nullptr) const;
    std::string decode(const std::vector<int>& ids) const;
};

// 内置古诗词语料（公版，约 1300 字符）。
const std::string& poetry_corpus();

// 读取 NLTK 词表（每行一词），返回以换行拼接的文本。
std::string load_nltk_words(const std::string& path);

// 读取 Shakespeare 语料；文件不存在或过小则回落内置小语料。
std::string load_shakespeare_or_fallback(const std::string& path);
