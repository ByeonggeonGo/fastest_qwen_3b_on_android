#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

class Tokenizer {
public:
    static constexpr uint32_t kEndOfText = 151643, kImStart = 151644, kImEnd = 151645;

    explicit Tokenizer(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) throw std::runtime_error(std::string("파일을 열 수 없음: ") + path);
        auto read = [&](void* p, size_t bytes) {
            if (fread(p, 1, bytes, f) != bytes) {
                fclose(f);
                throw std::runtime_error("토크나이저 파일이 잘림");
            }
        };
        auto read_vec = [&](auto& v, size_t n) {
            v.resize(n);
            read(v.data(), n * sizeof(v[0]));
        };
        struct { char magic[4]; uint32_t version, tokens, merges, letters, numbers, bytes; } h;
        read(&h, sizeof(h));
        if (memcmp(h.magic, "G8TK", 4) != 0 || h.version != 1) {
            fclose(f);
            throw std::runtime_error(".tok 파일이 아니거나 버전이 다름");
        }
        read(byte_ids_, sizeof(byte_ids_));
        read_vec(letters_, h.letters);
        read_vec(numbers_, h.numbers);
        read_vec(merges_, h.merges);
        read_vec(offsets_, size_t(h.tokens) + 1);
        read_vec(bytes_, h.bytes);
        fclose(f);
    }

    uint32_t size() const { return uint32_t(offsets_.size() - 1); }

    std::string_view decode(uint32_t id) const {
        if (id >= size()) return {};
        return {bytes_.data() + offsets_[id], offsets_[id + 1] - offsets_[id]};
    }

    void encode(std::string_view text, std::vector<uint32_t>& out) const {
        const std::vector<Char> c = split_chars(text);
        for (size_t i = 0; i + 1 < c.size();) {
            const size_t end = piece_end(c, i);
            bpe(text.substr(c[i].pos, c[end].pos - c[i].pos), out);
            i = end;
        }
    }

private:
    enum Kind : uint8_t { kLetter, kNumber, kNewline, kSpace, kOther };
    struct Char { uint32_t code; uint32_t pos; Kind kind; };
    struct Range { uint32_t first, last; };
    struct Merge { uint32_t left, right, rank, merged; };

    static bool contains(const std::vector<Range>& v, uint32_t c) {
        auto it = std::upper_bound(v.begin(), v.end(), c, [](uint32_t x, const Range& r) { return x < r.first; });
        return it != v.begin() && c <= std::prev(it)->last;
    }

    Kind kind(uint32_t c) const {
        if (c == '\r' || c == '\n') return kNewline;
        if (c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
            (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
            c == 0x205F || c == 0x3000)
            return kSpace;
        if (contains(letters_, c)) return kLetter;
        if (contains(numbers_, c)) return kNumber;
        return kOther;
    }

    std::vector<Char> split_chars(std::string_view s) const {
        std::vector<Char> out;
        out.reserve(s.size() + 1);
        for (size_t i = 0; i < s.size();) {
            const uint8_t b = uint8_t(s[i]);
            size_t len = b < 0x80 ? 1 : b >> 5 == 6 ? 2 : b >> 4 == 14 ? 3 : b >> 3 == 30 ? 4 : 0;
            uint32_t code = len == 1 ? b : len ? b & (0x7F >> len) : 0xFFFD;
            for (size_t k = 1; k < len; k++) {
                if (i + k >= s.size() || (uint8_t(s[i + k]) & 0xC0) != 0x80) { len = 0; break; }
                code = code << 6 | (uint8_t(s[i + k]) & 0x3F);
            }
            if (len == 0) { len = 1; code = 0xFFFD; }
            out.push_back({code, uint32_t(i), kind(code)});
            i += len;
        }
        out.push_back({0, uint32_t(s.size()), kOther});
        return out;
    }

    static size_t piece_end(const std::vector<Char>& c, size_t i) {
        const size_t n = c.size() - 1;
        auto is = [&](size_t j, Kind k) { return j < n && c[j].kind == k; };
        auto lower = [&](size_t j) { return j < n && c[j].code < 128 ? int(c[j].code | 32) : 0; };

        if (c[i].code == '\'') {
            const int a = lower(i + 1), b = lower(i + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        }
        size_t j = i;
        if (is(i, kSpace) || is(i, kOther)) j++;
        if (is(j, kLetter)) {
            while (is(j, kLetter)) j++;
            return j;
        }
        if (is(i, kNumber)) return i + 1;
        j = c[i].code == ' ' ? i + 1 : i;
        if (is(j, kOther)) {
            while (is(j, kOther)) j++;
            while (is(j, kNewline)) j++;
            return j;
        }
        size_t after_newline = 0;
        for (j = i; is(j, kSpace) || is(j, kNewline); j++)
            if (c[j].kind == kNewline) after_newline = j + 1;
        if (after_newline) return after_newline;
        return j < n && j - i > 1 ? j - 1 : j;
    }

    const Merge* find_merge(uint32_t left, uint32_t right) const {
        auto it = std::lower_bound(merges_.begin(), merges_.end(), std::pair(left, right),
                                   [](const Merge& m, const std::pair<uint32_t, uint32_t>& k) {
                                       return std::pair(m.left, m.right) < k;
                                   });
        return it != merges_.end() && it->left == left && it->right == right ? &*it : nullptr;
    }

    void bpe(std::string_view piece, std::vector<uint32_t>& out) const {
        std::vector<uint32_t> ids;
        for (char ch : piece) ids.push_back(byte_ids_[uint8_t(ch)]);
        std::vector<const Merge*> pair(ids.size(), nullptr);
        auto update = [&](size_t i) { pair[i] = i + 1 < ids.size() ? find_merge(ids[i], ids[i + 1]) : nullptr; };
        for (size_t i = 0; i < ids.size(); i++) update(i);
        while (true) {
            size_t best = ids.size();
            for (size_t i = 0; i < ids.size(); i++)
                if (pair[i] && (best == ids.size() || pair[i]->rank < pair[best]->rank)) best = i;
            if (best == ids.size()) break;
            ids[best] = pair[best]->merged;
            ids.erase(ids.begin() + best + 1);
            pair.erase(pair.begin() + best + 1);
            update(best);
            if (best > 0) update(best - 1);
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }

    uint32_t byte_ids_[256];
    std::vector<Range> letters_, numbers_;
    std::vector<Merge> merges_;
    std::vector<uint32_t> offsets_;
    std::vector<char> bytes_;
};
