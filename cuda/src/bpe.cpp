#include "bpe.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "corpus.h"
#include "common.h"

namespace {

bool is_ascii_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
bool is_ascii_alnum(char c) { return is_ascii_alpha(c) || is_ascii_digit(c); }
bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
bool is_cjk(unsigned int cp) { return cp >= 0x4E00 && cp <= 0x9FA5; }

// 解码一个 UTF-8 码点，返回占用字节数。
int decode_cp(const std::string& s, size_t i, unsigned int* cp) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    int len = utf8_char_len(c);
    if (len < 2 || i + (size_t)len > s.size()) {
        *cp = 0xFFFD;
        return 1;
    }
    unsigned int v = c & (unsigned int)(0xFF >> (len + 1));
    for (int k = 1; k < len; ++k)
        v = (v << 6) | ((unsigned char)s[i + (size_t)k] & 0x3Fu);
    *cp = v;
    return len;
}

// 判断 i 处的码点是否属于 [^\sA-Za-z0-9\u4e00-\u9fa5]（即“标点/符号”类）。
bool is_punct_at(const std::string& s, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) return !is_ascii_alnum((char)c) && !is_ascii_ws((char)c);
    unsigned int cp = 0;
    decode_cp(s, i, &cp);
    return !is_cjk(cp);
}

}  // namespace

std::vector<std::string> pretokenize(const std::string& text) {
    std::vector<std::string> out;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        // 1) 英文缩写：'(s|t|re|ve|m|ll|d)
        if (text[i] == '\'') {
            static const char* kSuf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            bool matched = false;
            for (const char* suf : kSuf) {
                size_t len = std::strlen(suf);
                if (i + 1 + len <= n && text.compare(i + 1, len, suf) == 0) {
                    out.emplace_back(text.substr(i, 1 + len));
                    i += 1 + len;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }

        // 2) 可选前导空格 + 字母串
        size_t p = (text[i] == ' ') ? i + 1 : i;
        if (p < n && is_ascii_alpha(text[p])) {
            size_t e = p;
            while (e < n && is_ascii_alpha(text[e])) ++e;
            out.emplace_back(text.substr(i, e - i));
            i = e;
            continue;
        }
        // 3) 可选前导空格 + 数字串
        if (p < n && is_ascii_digit(text[p])) {
            size_t e = p;
            while (e < n && is_ascii_digit(text[e])) ++e;
            out.emplace_back(text.substr(i, e - i));
            i = e;
            continue;
        }
        // 4) 单个汉字
        unsigned int cp = 0;
        int len = decode_cp(text, i, &cp);
        if (is_cjk(cp)) {
            out.emplace_back(text.substr(i, (size_t)len));
            i += (size_t)len;
            continue;
        }
        // 5) 可选前导空格 + 标点/符号串
        if (p < n && is_punct_at(text, p)) {
            size_t e = p;
            while (e < n && is_punct_at(text, e)) e += (size_t)decode_cp(text, e, &cp);
            out.emplace_back(text.substr(i, e - i));
            i = e;
            continue;
        }
        // 6) 空白串
        if (is_ascii_ws(text[i])) {
            size_t e = i;
            while (e < n && is_ascii_ws(text[e])) ++e;
            out.emplace_back(text.substr(i, e - i));
            i = e;
            continue;
        }
        // 未匹配：跳过该字符（与 Python findall 行为一致）
        i += (size_t)decode_cp(text, i, &cp);
    }
    return out;
}

BPETokenizer::BPETokenizer(const std::vector<std::pair<int, int>>& merges)
    : merges_(merges) {
    rebuild();
}

void BPETokenizer::rebuild() {
    ranks_.clear();
    vocab_.clear();
    vocab_.reserve(256 + merges_.size());
    for (int i = 0; i < 256; ++i)
        vocab_.emplace_back(1, (char)(unsigned char)i);
    for (size_t i = 0; i < merges_.size(); ++i) {
        int a = merges_[i].first, b = merges_[i].second;
        // 防御性检查：合并对必须指向已存在的 token。
        if (a < 0 || b < 0 || (size_t)a >= vocab_.size() || (size_t)b >= vocab_.size()) {
            merges_.resize(i);
            break;
        }
        ranks_[((uint64_t)(uint32_t)a << 32) | (uint32_t)b] = (int)i;
        vocab_.push_back(vocab_[(size_t)a] + vocab_[(size_t)b]);
    }
    cache_.clear();
}

BPETokenizer BPETokenizer::train(const std::string& text, int vocab_size, bool verbose) {
    std::vector<std::string> pieces = pretokenize(text);
    std::unordered_map<std::string, int> freq;
    freq.reserve(pieces.size() / 2 + 16);
    for (const auto& p : pieces) ++freq[p];

    struct Word {
        std::vector<int> ids;
        int f = 0;
    };
    std::vector<Word> words;
    words.reserve(freq.size());
    for (auto& kv : freq) {
        Word w;
        w.ids.assign(kv.first.begin(), kv.first.end());
        w.f = kv.second;
        words.push_back(std::move(w));
    }
    if (verbose) {
        printf("  BPE 训练：%zu 个片段，%zu 个唯一词，目标词表 %d\n", pieces.size(),
               words.size(), vocab_size);
    }

    BPETokenizer tok;
    const int target = std::max(0, vocab_size - 256);
    auto t0 = std::chrono::steady_clock::now();
    ProgressBar bar(target);

    for (int step = 0; step < target; ++step) {
        std::unordered_map<uint64_t, int> stats;
        stats.reserve(1 << 17);
        for (const auto& w : words) {
            const auto& ids = w.ids;
            for (size_t k = 0; k + 1 < ids.size(); ++k) {
                uint64_t key = ((uint64_t)(uint32_t)ids[k] << 32) | (uint32_t)ids[k + 1];
                stats[key] += w.f;
            }
        }
        if (stats.empty()) break;
        uint64_t best_key = 0;
        int best_freq = -1;
        for (const auto& kv : stats) {
            if (kv.second > best_freq || (kv.second == best_freq && kv.first > best_key)) {
                best_freq = kv.second;
                best_key = kv.first;
            }
        }
        const int a = (int)(best_key >> 32);
        const int b = (int)(best_key & 0xFFFFFFFFu);
        const int new_id = 256 + (int)tok.merges_.size();

        for (auto& w : words) {
            auto& ids = w.ids;
            if (ids.size() < 2) continue;
            std::vector<int> merged;
            merged.reserve(ids.size());
            for (size_t k = 0; k < ids.size();) {
                if (k + 1 < ids.size() && ids[k] == a && ids[k + 1] == b) {
                    merged.push_back(new_id);
                    k += 2;
                } else {
                    merged.push_back(ids[k]);
                    ++k;
                }
            }
            ids.swap(merged);
        }
        tok.merges_.emplace_back(a, b);

        if (verbose) {
            double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (bar.enabled()) {
                char extra[96];
                std::snprintf(extra, sizeof(extra), "已用 %.1fs  ETA %s", sec,
                              format_eta(sec / (step + 1) * (target - step - 1)).c_str());
                bar.update(step + 1, extra);
            } else if ((step + 1) % 512 == 0) {
                printf("  BPE 合并 %d/%d  耗时 %.1fs\n", step + 1, target, sec);
                fflush(stdout);
            }
        }
    }

    bar.finish();
    tok.rebuild();
    if (verbose) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  BPE 完成：%zu 次合并，词表 %d，共 %.1fs\n", tok.merges_.size(),
               tok.vocab_size(), sec);
    }
    return tok;
}

const std::vector<int>& BPETokenizer::encode_piece(const std::string& piece) {
    auto it = cache_.find(piece);
    if (it != cache_.end()) return it->second;

    std::vector<int> ids(piece.begin(), piece.end());
    while (ids.size() >= 2) {
        int best_rank = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            uint64_t key = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
            auto it2 = ranks_.find(key);
            if (it2 != ranks_.end() && (best_rank < 0 || it2->second < best_rank)) {
                best_rank = it2->second;
                best_i = i;
            }
        }
        if (best_rank < 0) break;
        ids[best_i] = 256 + best_rank;
        ids.erase(ids.begin() + (long)best_i + 1);
    }
    auto res = cache_.emplace(piece, std::move(ids));
    return res.first->second;
}

std::vector<int> BPETokenizer::encode(const std::string& text) {
    std::vector<int> out;
    for (const auto& piece : pretokenize(text)) {
        const std::vector<int>& ids = encode_piece(piece);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string BPETokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        if (id >= 0 && (size_t)id < vocab_.size()) out += vocab_[(size_t)id];
    }
    return out;
}

bool BPETokenizer::save(const std::string& path) const {
    FILE* f = fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    fprintf(f, "{\"merges\": [");
    for (size_t i = 0; i < merges_.size(); ++i) {
        if (i) fprintf(f, ", ");
        fprintf(f, "[%d, %d]", merges_[i].first, merges_[i].second);
    }
    fprintf(f, "]}\n");
    fclose(f);
    return true;
}

bool BPETokenizer::load(const std::string& path, BPETokenizer* out) {
    std::string text = read_text_file(path);
    if (text.empty()) return false;
    // 提取所有整数，两两配对（兼容 Python 版 json 格式）。
    std::vector<int> nums;
    bool in_num = false;
    long cur = 0;
    for (char c : text) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (c - '0');
            in_num = true;
        } else if (in_num) {
            nums.push_back((int)cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) nums.push_back((int)cur);
    if (nums.size() % 2 != 0) return false;

    std::vector<std::pair<int, int>> merges;
    merges.reserve(nums.size() / 2);
    for (size_t i = 0; i + 1 < nums.size(); i += 2) {
        int a = nums[i], b = nums[i + 1];
        // 合并对必须引用已经存在的 token，否则重建词表时越界。
        if (a < 0 || b < 0 || (size_t)a >= 256 + merges.size() ||
            (size_t)b >= 256 + merges.size())
            return false;
        merges.emplace_back(a, b);
    }
    *out = BPETokenizer(merges);
    return true;
}
