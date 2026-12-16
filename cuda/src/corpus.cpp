// UTF-8 文本处理与字符级语料构建。
#include "corpus.h"

#include <sys/stat.h>

#include <algorithm>
#include <fstream>
#include <sstream>

int utf8_char_len(unsigned char lead) {
    if (lead < 0x80) return 1;
    if ((lead >> 5) == 0x6) return 2;
    if ((lead >> 4) == 0xE) return 3;
    if ((lead >> 3) == 0x1E) return 4;
    return 1;  // 非法首字节，按单字节推进
}

std::vector<std::string> utf8_split(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        int len = utf8_char_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = 1;
        out.emplace_back(s.substr(i, len));
        i += len;
    }
    return out;
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    // 统一为 \n（与 Python 文本模式一致），避免 Windows CRLF 污染词表。
    std::string norm;
    norm.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r') {
            if (i + 1 < text.size() && text[i + 1] == '\n') continue;
            norm += '\n';
        } else {
            norm += text[i];
        }
    }
    return norm;
}

CharCorpus CharCorpus::build(const std::string& text) {
    CharCorpus c;
    c.text = text;
    std::vector<std::string> chars = utf8_split(text);
    // UTF-8 字节序与 Unicode 码点序一致，直接按 std::string 排序即可。
    std::vector<std::string> uniq = chars;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    c.itos = uniq;
    for (int i = 0; i < static_cast<int>(uniq.size()); ++i) c.stoi[uniq[i]] = i;
    c.data.reserve(chars.size());
    for (const auto& ch : chars) c.data.push_back(c.stoi[ch]);
    return c;
}

bool CharCorpus::encode(const std::string& s, std::vector<int>& out,
                        std::string* bad_char) const {
    out.clear();
    for (const auto& ch : utf8_split(s)) {
        auto it = stoi.find(ch);
        if (it == stoi.end()) {
            if (bad_char) *bad_char = ch;
            return false;
        }
        out.push_back(it->second);
    }
    return true;
}

std::string CharCorpus::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) {
        if (id >= 0 && id < static_cast<int>(itos.size())) out += itos[id];
    }
    return out;
}

const std::string& poetry_corpus() {
    static const std::string corpus = [] {
        static const char* lines[] = {
            "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
            "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
            "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
            "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。",
            "锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。",
            "鹅鹅鹅，曲项向天歌。白毛浮绿水，红掌拨清波。",
            "红豆生南国，春来发几枝。愿君多采撷，此物最相思。",
            "空山不见人，但闻人语响。返景入深林，复照青苔上。",
            "独坐幽篁里，弹琴复长啸。深林人不知，明月来相照。",
            "山中相送罢，日暮掩柴扉。春草明年绿，王孙归不归。",
            "君自故乡来，应知故乡事。来日绮窗前，寒梅著花未。",
            "终南阴岭秀，积雪浮云端。林表明霁色，城中增暮寒。",
            "移舟泊烟渚，日暮客愁新。野旷天低树，江清月近人。",
            "松下问童子，言师采药去。只在此山中，云深不知处。",
            "危楼高百尺，手可摘星辰。不敢高声语，恐惊天上人。",
            "白发三千丈，缘愁似个长。不知明镜里，何处得秋霜。",
            "小时不识月，呼作白玉盘。又疑瑶台镜，飞在青云端。",
            "向晚意不适，驱车登古原。夕阳无限好，只是近黄昏。",
            "解落三秋叶，能开二月花。过江千尺浪，入竹万竿斜。",
            "小娃撑小艇，偷采白莲回。不解藏踪迹，浮萍一道开。",
            "绿蚁新醅酒，红泥小火炉。晚来天欲雪，能饮一杯无。",
            "离离原上草，一岁一枯荣。野火烧不尽，春风吹又生。",
            "人闲桂花落，夜静春山空。月出惊山鸟，时鸣春涧中。",
            "木末芙蓉花，山中发红萼。涧户寂无人，纷纷开且落。",
            "好雨知时节，当春乃发生。随风潜入夜，润物细无声。",
            "日暮苍山远，天寒白屋贫。柴门闻犬吠，风雪夜归人。",
            "苍苍竹林寺，杳杳钟声晚。荷笠带斜阳，青山独归远。",
            "泠泠七弦上，静听松风寒。古调虽自爱，今人多不弹。",
            "怀君属秋夜，散步咏凉天。空山松子落，幽人应未眠。",
            "三日入厨下，洗手作羹汤。未谙姑食性，先遣小姑尝。",
            "寥落古行宫，宫花寂寞红。白头宫女在，闲坐说玄宗。",
            "北斗七星高，哥舒夜带刀。至今窥牧马，不敢过临洮。",
            "慈母手中线，游子身上衣。临行密密缝，意恐迟迟归。",
            "远看山有色，近听水无声。春去花还在，人来鸟不惊。",
            "林暗草惊风，将军夜引弓。平明寻白羽，没在石棱中。",
            "月黑雁飞高，单于夜遁逃。欲将轻骑逐，大雪满弓刀。",
            "岭外音书绝，经冬复历春。近乡情更怯，不敢问来人。",
            "十年磨一剑，霜刃未曾试。今日把示君，谁有不平事。",
            "故国三千里，深宫二十年。一声何满子，双泪落君前。",
            "江上往来人，但爱鲈鱼美。君看一叶舟，出没风波里。",
            "墙角数枝梅，凌寒独自开。遥知不是雪，为有暗香来。",
            "众鸟高飞尽，孤云独去闲。相看两不厌，只有敬亭山。",
            "天下伤心处，劳劳送客亭。春风知别苦，不遣柳条青。",
            "君家何处住，妾住在横塘。停船暂借问，或恐是同乡。",
            "长江悲已滞，万里念将归。况属高风晚，山山黄叶飞。",
            "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。",
            "前不见古人，后不见来者。念天地之悠悠，独怆然而涕下。",
            "行到水穷处，坐看云起时。兴来每独往，胜事空自知。",
            "嫁得瞿塘贾，朝朝误妾期。早知潮有信，嫁与弄潮儿。",
            "打起黄莺儿，莫教枝上啼。啼时惊妾梦，不得到辽西。",
            "洛阳访才子，江岭作流人。闻说梅花早，何如此地春。",
        };
        std::string out;
        const size_t n = sizeof(lines) / sizeof(lines[0]);
        for (size_t i = 0; i < n; ++i) {
            if (i) out += '\n';
            out += lines[i];
        }
        return out;
    }();
    return corpus;
}

std::string load_nltk_words(const std::string& path) {
    std::string raw = read_text_file(path);
    if (raw.empty()) return raw;
    std::istringstream in(raw);
    std::string line, out;
    bool first = true;
    while (std::getline(in, line)) {
        // 去掉行尾可能的空白
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty()) continue;
        if (!first) out += '\n';
        out += line;
        first = false;
    }
    return out;
}

std::string load_shakespeare_or_fallback(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) == 0 && st.st_size > 100000) {
        std::string text = read_text_file(path);
        if (!text.empty()) return text;
    }
    static const char* fallback_lines[] = {
        "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
        "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
        "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
        "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。",
    };
    std::string base;
    for (size_t i = 0; i < 4; ++i) {
        if (i) base += '\n';
        base += fallback_lines[i];
    }
    std::string out;
    for (int i = 0; i < 40; ++i) out += base + "\n";
    return out;
}
