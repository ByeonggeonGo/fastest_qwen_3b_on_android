#include <arm_neon.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "tokenizer.h"

struct FileHeader {
    char magic[4];  // "G8LM"
    uint32_t version;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab;
    uint32_t tied;
    float rope_theta;
    float norm_eps;
    uint32_t n_tensors;
    uint64_t file_size;
    uint8_t reserved[8];
};
static_assert(sizeof(FileHeader) == 64);

struct TensorEntry {
    char name[64];
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t reserved;
    uint64_t data_offset;
    uint64_t scale_offset;
};
static_assert(sizeof(TensorEntry) == 96);

constexpr uint32_t kVersion = 2;
constexpr uint32_t kF32 = 0, kQ4 = 1;
constexpr uint32_t kBlock = 32;
constexpr uint32_t kGrain = 8;

struct Q4Matrix {
    const uint8_t* q = nullptr;
    const __fp16* scale = nullptr;
    uint32_t rows = 0, cols = 0;
    const Q4Matrix* next = nullptr;

    const uint8_t* group_q(uint32_t g) const { return q + size_t(g) * cols * 2; }
    const __fp16* group_scale(uint32_t g) const { return scale + size_t(g) * (cols / kBlock) * 4; }
};

struct Layer {
    const float* attn_norm;
    Q4Matrix wq, wk, wv, wo;
    const float *bq, *bk, *bv;
    const float* ffn_norm;
    Q4Matrix gate, up, down;
};

class MappedFile {
public:
    explicit MappedFile(const char* path) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(std::string("파일을 열 수 없음: ") + path);
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size == 0) {
            close(fd);
            throw std::runtime_error("빈 파일이거나 크기를 읽을 수 없음");
        }
        size_ = size_t(st.st_size);
        void* p = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("mmap 실패");
        base_ = static_cast<const uint8_t*>(p);
    }
    ~MappedFile() { munmap(const_cast<uint8_t*>(base_), size_); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return base_; }
    size_t size() const { return size_; }

private:
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
};

class Model {
public:
    explicit Model(const char* path) : file_(path) {
        const uint8_t* base = file_.data();
        if (file_.size() < sizeof(FileHeader)) throw std::runtime_error("헤더가 잘림");
        memcpy(&cfg, base, sizeof(cfg));
        if (memcmp(cfg.magic, "G8LM", 4) != 0) throw std::runtime_error(".g8 파일이 아님");
        if (cfg.version != kVersion) throw std::runtime_error("파일 버전이 다름, 다시 변환할 것");
        if (cfg.file_size != file_.size()) throw std::runtime_error("파일이 잘림, 다시 복사할 것");
        if (cfg.n_tensors > (file_.size() - sizeof(FileHeader)) / sizeof(TensorEntry))
            throw std::runtime_error("텐서 표가 잘림");
        if (cfg.n_heads == 0 || cfg.dim % cfg.n_heads != 0)
            throw std::runtime_error("헤드 수가 잘못됨");

        auto* table = reinterpret_cast<const TensorEntry*>(base + sizeof(FileHeader));
        for (uint32_t i = 0; i < cfg.n_tensors; i++) {
            const TensorEntry& t = table[i];
            entries_.emplace(std::string(t.name, strnlen(t.name, sizeof(t.name))), &t);
        }

        const uint32_t d = cfg.dim, kv = head_dim() * cfg.n_kv_heads;
        layers.resize(cfg.n_layers);
        for (uint32_t i = 0; i < cfg.n_layers; i++) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            Layer& l = layers[i];
            l.attn_norm = f32(p + "input_layernorm.weight", d);
            l.wq = q4(p + "self_attn.q_proj.weight", d, d);
            l.wk = q4(p + "self_attn.k_proj.weight", kv, d);
            l.wv = q4(p + "self_attn.v_proj.weight", kv, d);
            l.wo = q4(p + "self_attn.o_proj.weight", d, d);
            l.bq = f32(p + "self_attn.q_proj.bias", d);
            l.bk = f32(p + "self_attn.k_proj.bias", kv);
            l.bv = f32(p + "self_attn.v_proj.bias", kv);
            l.ffn_norm = f32(p + "post_attention_layernorm.weight", d);
            l.gate = q4(p + "mlp.gate_proj.weight", cfg.ffn_dim, d);
            l.up = q4(p + "mlp.up_proj.weight", cfg.ffn_dim, d);
            l.down = q4(p + "mlp.down_proj.weight", d, cfg.ffn_dim);
            stage_end_.push_back(last_byte_);
        }
        final_norm = f32("model.norm.weight", d);
        embed = q4("model.embed_tokens.weight", cfg.vocab, d);
        lm_head = cfg.tied ? embed : q4("lm_head.weight", cfg.vocab, d);
        stage_end_.push_back(last_byte_);

        Q4Matrix* last = &lm_head;
        for (Layer& l : layers)
            for (Q4Matrix* w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down}) {
                last->next = w;
                last = w;
            }
        last->next = &lm_head;
    }

    size_t stage_end(uint32_t stage) const { return stage_end_[stage]; }

    double resident_ratio() const {
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        std::vector<unsigned char> in_ram((file_.size() + page - 1) / page);
        if (mincore(const_cast<uint8_t*>(file_.data()), file_.size(), in_ram.data()) != 0) return -1;
        size_t n = 0;
        for (unsigned char v : in_ram) n += v & 1;
        return double(n) / double(in_ram.size());
    }

    uint32_t head_dim() const { return cfg.dim / cfg.n_heads; }
    size_t bytes() const { return file_.size(); }
    const uint8_t* data() const { return file_.data(); }

    FileHeader cfg;
    Q4Matrix embed, lm_head;
    std::vector<Layer> layers;
    const float* final_norm;

private:
    const TensorEntry& find(const std::string& name, uint32_t dtype, uint32_t rows,
                            uint32_t cols) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) throw std::runtime_error("텐서 없음: " + name);
        const TensorEntry& t = *it->second;
        if (t.dtype != dtype || t.rows != rows || t.cols != cols)
            throw std::runtime_error("모양이나 타입이 다름: " + name);
        return t;
    }

    const uint8_t* at(uint64_t offset, uint64_t bytes, const std::string& name) {
        if (offset % 64 != 0 || offset > file_.size() || bytes > file_.size() - offset)
            throw std::runtime_error("텐서 위치가 잘못됨: " + name);
        last_byte_ = std::max(last_byte_, size_t(offset + bytes));
        return file_.data() + offset;
    }

    Q4Matrix q4(const std::string& name, uint32_t rows, uint32_t cols) {
        const TensorEntry& t = find(name, kQ4, rows, cols);
        if (cols % kBlock != 0 || rows % 4 != 0) throw std::runtime_error("크기가 4x32 의 배수가 아님: " + name);
        const uint64_t n = uint64_t(rows) * cols;
        return {at(t.data_offset, n / 2, name),
                reinterpret_cast<const __fp16*>(at(t.scale_offset, n / kBlock * 2, name)),
                rows, cols, nullptr};
    }

    const float* f32(const std::string& name, uint32_t n) {
        const TensorEntry& t = find(name, kF32, 1, n);
        return reinterpret_cast<const float*>(at(t.data_offset, uint64_t(n) * 4, name));
    }

    MappedFile file_;
    std::unordered_map<std::string, const TensorEntry*> entries_;
    std::vector<size_t> stage_end_;
    size_t last_byte_ = 0;
};

inline void use_cores(int first, int last) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = first; c <= last; c++) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
}
inline void use_little_cores() { use_cores(0, 3); }
inline void use_big_cores() { use_cores(4, 7); }

class Loader {
public:
    explicit Loader(const Model& m, unsigned n_threads = 4)
        : m_(m), parts_((m.bytes() + kPart - 1) / kPart), done_(parts_) {
        for (unsigned t = 0; t < n_threads; t++) threads_.emplace_back([this] { work(); });
    }
    ~Loader() {
        stop_ = true;
        for (auto& t : threads_) t.join();
    }
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;

    bool ready(uint32_t stage) const { return loaded_.load(std::memory_order_acquire) >= m_.stage_end(stage); }

    void wait(uint32_t stage) {
        if (ready(stage)) return;
        std::unique_lock lock(mutex_);
        progress_.wait(lock, [&] { return ready(stage); });
    }

private:
    static constexpr size_t kPart = 2 << 20;

    void work() {
        use_little_cores();
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        for (size_t i; !stop_ && (i = next_++) < parts_;) {
            const size_t end = std::min((i + 1) * kPart, m_.bytes());
            for (size_t at = i * kPart; at < end; at += page)
                (void)*static_cast<const volatile uint8_t*>(m_.data() + at);
            std::lock_guard lock(mutex_);
            done_[i] = true;
            while (prefix_ < parts_ && done_[prefix_]) prefix_++;
            loaded_.store(std::min(prefix_ * kPart, m_.bytes()), std::memory_order_release);
            progress_.notify_all();
        }
    }

    const Model& m_;
    const size_t parts_;
    std::vector<bool> done_;
    size_t prefix_ = 0;
    std::atomic<size_t> next_{0}, loaded_{0};
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::condition_variable progress_;
    std::vector<std::thread> threads_;
};

class ThreadPool {
public:
    explicit ThreadPool(unsigned n_threads = 4) : n_(n_threads), shares_(n_threads) {
        use_big_cores();
        for (unsigned t = 1; t < n_; t++) workers_.emplace_back([this, t] { work(t); });
    }
    ~ThreadPool() {
        stop_ = true;
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
        for (auto& w : workers_) w.join();
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    unsigned size() const { return n_; }

    template <class F>
    void run(const F& fn) {
        job_ = &fn;
        call_ = [](const void* job, unsigned t, unsigned n) { (*static_cast<const F*>(job))(t, n); };
        pending_.store(int(n_) - 1, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
        fn(0u, n_);
        for (int left; (left = pending_.load(std::memory_order_acquire)) != 0;) {
            preload(0, pending_, left);
            wait_change(pending_, left);
        }
    }

    template <class F>
    void split(uint32_t count, uint32_t grain, const F& fn) {
        for (unsigned t = 0; t < n_; t++) {
            shares_[t].next.store(share_begin(count, grain, t), std::memory_order_relaxed);
            shares_[t].end = t + 1 == n_ ? count : share_begin(count, grain, t + 1);
        }
        run([&](unsigned t, unsigned nt) {
            for (unsigned k = 0; k < nt; k++) {
                Share& s = shares_[(t + k) % nt];
                for (uint32_t i; (i = s.next.fetch_add(grain, std::memory_order_relaxed)) < s.end;)
                    fn(t, i, std::min(i + grain, s.end));
            }
        });
    }

    void allow_preload(bool on) { preload_on_ = on; }
    void preload_next(const Q4Matrix* w) { next_.store(preload_on_ ? w : nullptr, std::memory_order_relaxed); }

private:
    static constexpr size_t kPreload = 192 << 10;

    struct alignas(64) Share {
        std::atomic<uint32_t> next{0};
        uint32_t end = 0;
        const Q4Matrix* loading = nullptr;
        size_t loaded = 0;
    };

    uint32_t share_begin(uint32_t count, uint32_t grain, unsigned t) const {
        return uint32_t(uint64_t(count) * t / n_ / grain * grain);
    }

    void preload(unsigned t, const std::atomic<int>& a, int old) {
        const Q4Matrix* w = next_.load(std::memory_order_relaxed);
        if (!w) return;
        Share& s = shares_[t];
        if (s.loading != w) {
            s.loading = w;
            s.loaded = 0;
        }
        const uint32_t groups = w->rows / 4, first = share_begin(groups, kGrain, t);
        const size_t q_bytes = size_t(w->cols) * 2, group = q_bytes + w->cols / kBlock * 8;
        const size_t limit = std::min(kPreload, groups / n_ * group);
        while (s.loaded < limit && a.load(std::memory_order_relaxed) == old) {
            const uint32_t g = first + uint32_t(s.loaded / group);
            const size_t at = s.loaded % group;
            const bool in_q = at < q_bytes;
            const uint8_t* p = in_q ? w->group_q(g) + at
                                    : reinterpret_cast<const uint8_t*>(w->group_scale(g)) + (at - q_bytes);
            const size_t n = std::min<size_t>(1024, (in_q ? q_bytes : group) - at);
            for (size_t i = 0; i < n; i += 64) (void)*static_cast<const volatile uint8_t*>(p + i);
            s.loaded += n;
        }
    }

    void work(unsigned t) {
        use_big_cores();
        for (int seen = 0;; seen++) {
            preload(t, epoch_, seen);
            wait_change(epoch_, seen);
            if (stop_) return;
            call_(job_, t, n_);
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) pending_.notify_one();
        }
    }

    static void wait_change(std::atomic<int>& a, int old) {
        for (int i = 0; i < 20000; i++) {
            if (a.load(std::memory_order_acquire) != old) return;
            if (i % 256 == 255) sched_yield();
            else asm volatile("yield");
        }
        a.wait(old, std::memory_order_acquire);
    }

    const unsigned n_;
    std::vector<Share> shares_;
    std::vector<std::thread> workers_;
    const void* job_ = nullptr;
    void (*call_)(const void*, unsigned, unsigned) = nullptr;
    std::atomic<bool> stop_{false};
    bool preload_on_ = true;
    std::atomic<const Q4Matrix*> next_{nullptr};
    alignas(64) std::atomic<int> epoch_{0};
    alignas(64) std::atomic<int> pending_{0};
};

struct QInput {
    std::vector<int8_t> q;     // [n][cols]
    std::vector<float> scale;  // [n][cols/32]
    uint32_t n = 0, cols = 0;

    void resize(uint32_t n_, uint32_t cols_) {
        n = n_;
        cols = cols_;
        q.resize(size_t(n) * cols);
        scale.resize(size_t(n) * (cols / kBlock));
    }

    void set(const float* x, uint32_t n_, uint32_t cols_) {
        resize(n_, cols_);
        set_blocks(x, 0, scale.size());
    }

    void set_blocks(const float* x, size_t begin, size_t end) {
        for (size_t b = begin; b < end; b++) {
            float32x4_t v[8], peak = vdupq_n_f32(0);
            for (int i = 0; i < 8; i++) {
                v[i] = vld1q_f32(x + b * kBlock + i * 4);
                peak = vmaxq_f32(peak, vabsq_f32(v[i]));
            }
            const float s = vmaxvq_f32(peak) / 127;
            const float inv = s > 0 ? 1 / s : 0;
            scale[b] = s;
            int16x8_t h[4];
            for (int i = 0; i < 4; i++)
                h[i] = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[i * 2], inv))),
                                    vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[i * 2 + 1], inv))));
            vst1q_s8(q.data() + b * kBlock, vcombine_s8(vmovn_s16(h[0]), vmovn_s16(h[1])));
            vst1q_s8(q.data() + b * kBlock + 16, vcombine_s8(vmovn_s16(h[2]), vmovn_s16(h[3])));
        }
    }
};

template <int K>
inline void dot_rows4(const uint8_t* q, const __fp16* s, const int8_t* x, const float* xs,
                      uint32_t cols, float* y, size_t y_stride) {
    const uint32_t blocks = cols / kBlock;
    float32x4_t acc[K];
    for (auto& a : acc) a = vdupq_n_f32(0);
    for (uint32_t b = 0; b < blocks; b++) {
        int8x16_t lo[4], hi[4];
        for (int i = 0; i < 4; i++) {
            const uint8x16_t p = vld1q_u8(q + size_t(b) * 64 + i * 16);
            lo[i] = vreinterpretq_s8_u8(vshlq_n_u8(p, 4));
            hi[i] = vreinterpretq_s8_u8(vandq_u8(p, vdupq_n_u8(0xF0)));
        }
        const float32x4_t ws = vcvt_f32_f16(vld1_f16(s + b * 4));
        for (int k = 0; k < K; k++) {
            const int8_t* xk = x + size_t(k) * cols + b * kBlock;
            const int8x16_t x0 = vld1q_s8(xk), x1 = vld1q_s8(xk + 16);
            int32x4_t sum = vdupq_n_s32(0);
            sum = vdotq_laneq_s32(sum, lo[0], x0, 0);
            sum = vdotq_laneq_s32(sum, lo[1], x0, 1);
            sum = vdotq_laneq_s32(sum, lo[2], x0, 2);
            sum = vdotq_laneq_s32(sum, lo[3], x0, 3);
            sum = vdotq_laneq_s32(sum, hi[0], x1, 0);
            sum = vdotq_laneq_s32(sum, hi[1], x1, 1);
            sum = vdotq_laneq_s32(sum, hi[2], x1, 2);
            sum = vdotq_laneq_s32(sum, hi[3], x1, 3);
            acc[k] = vfmaq_f32(acc[k], vcvtq_f32_s32(sum), vmulq_n_f32(ws, xs[size_t(k) * blocks + b]));
        }
    }
    for (int k = 0; k < K; k++) vst1q_f32(y + k * y_stride, vmulq_n_f32(acc[k], 1.0f / 16));
}

template <class After>
inline void matmul(ThreadPool& pool, const Q4Matrix& w, const QInput& x, float* y, const After& after) {
    if (x.cols != w.cols) throw std::invalid_argument("matmul: 입력 크기가 행렬과 다름");
    pool.preload_next(x.n <= 2 ? w.next : nullptr);
    pool.split(w.rows / 4, kGrain, [&](unsigned, uint32_t begin, uint32_t end) {
        for (uint32_t k = 0; k < x.n; k += 4) {
            const int8_t* xq = x.q.data() + size_t(k) * w.cols;
            const float* xs = x.scale.data() + size_t(k) * (w.cols / kBlock);
            for (uint32_t g = begin; g < end; g++) {
                const uint8_t* q = w.group_q(g);
                const __fp16* s = w.group_scale(g);
                float* out = y + size_t(k) * w.rows + size_t(g) * 4;
                switch (x.n - k) {
                    case 1: dot_rows4<1>(q, s, xq, xs, w.cols, out, w.rows); break;
                    case 2: dot_rows4<2>(q, s, xq, xs, w.cols, out, w.rows); break;
                    case 3: dot_rows4<3>(q, s, xq, xs, w.cols, out, w.rows); break;
                    default: dot_rows4<4>(q, s, xq, xs, w.cols, out, w.rows); break;
                }
            }
        }
        after(begin * 4, end * 4);
    });
}

inline void matmul(ThreadPool& pool, const Q4Matrix& w, const QInput& x, float* y) {
    matmul(pool, w, x, y, [](uint32_t, uint32_t) {});
}

inline float32x4_t exp_f32(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
    float32x4_t r = vfmsq_n_f32(x, n, 0.693359375f);
    r = vfmsq_n_f32(r, n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.0f / 720);
    for (float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// out = x / rms(x) * w
inline void rms_norm(const float* x, const float* w, uint32_t n, float eps, float* out) {
    float32x4_t sum = vdupq_n_f32(0);
    for (uint32_t i = 0; i < n; i += 4) sum = vfmaq_f32(sum, vld1q_f32(x + i), vld1q_f32(x + i));
    const float k = 1 / std::sqrt(vaddvq_f32(sum) / float(n) + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * k * w[i];
}

inline void add(float* y, const float* x, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] += x[i];
}

// g = silu(g) * u,  silu(x) = x / (1 + e^-x)
inline void silu_mul(float* g, const float* u, size_t n) {
    const float32x4_t one = vdupq_n_f32(1);
    for (size_t i = 0; i < n; i += 4) {
        const float32x4_t x = vld1q_f32(g + i);
        const float32x4_t s = vdivq_f32(x, vaddq_f32(one, exp_f32(vnegq_f32(x))));
        vst1q_f32(g + i, vmulq_f32(s, vld1q_f32(u + i)));
    }
}

inline void softmax(float* x, uint32_t n) {
    const uint32_t padded = (n + 3) & ~3u;
    for (uint32_t i = n; i < padded; i++) x[i] = -INFINITY;
    float32x4_t peak = vdupq_n_f32(-INFINITY), sum = vdupq_n_f32(0);
    for (uint32_t i = 0; i < padded; i += 4) peak = vmaxq_f32(peak, vld1q_f32(x + i));
    peak = vdupq_n_f32(vmaxvq_f32(peak));
    for (uint32_t i = 0; i < padded; i += 4) {
        const float32x4_t e = exp_f32(vsubq_f32(vld1q_f32(x + i), peak));
        sum = vaddq_f32(sum, e);
        vst1q_f32(x + i, e);
    }
    const float k = 1 / vaddvq_f32(sum);
    for (uint32_t i = 0; i < padded; i++) x[i] *= i < n ? k : 0;
}

template <int H>
inline void attention_scores(const float* q, const __fp16* keys, uint32_t len, uint32_t dim, float scale,
                             float* score, size_t stride) {
    for (uint32_t p = 0; p < len; p++, keys += dim) {
        float32x4_t a[H], b[H];
        for (int h = 0; h < H; h++) a[h] = b[h] = vdupq_n_f32(0);
        for (uint32_t j = 0; j < dim; j += 8) {
            const float16x8_t k = vld1q_f16(keys + j);
            const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(k)), k1 = vcvt_high_f32_f16(k);
            for (int h = 0; h < H; h++) {
                a[h] = vfmaq_f32(a[h], k0, vld1q_f32(q + size_t(h) * dim + j));
                b[h] = vfmaq_f32(b[h], k1, vld1q_f32(q + size_t(h) * dim + j + 4));
            }
        }
        for (int h = 0; h < H; h++) score[h * stride + p] = vaddvq_f32(vaddq_f32(a[h], b[h])) * scale;
    }
}

template <int H>
inline void attention_mix(const float* weight, size_t stride, const __fp16* values, uint32_t len, uint32_t dim,
                          float* out) {
    std::fill(out, out + size_t(H) * dim, 0.0f);
    for (uint32_t p = 0; p < len; p += 4) {
        const uint32_t count = std::min(4u, len - p);
        const __fp16* v = values + size_t(p) * dim;
        float32x4_t w[H];
        for (int h = 0; h < H; h++) w[h] = vld1q_f32(weight + h * stride + p);
        for (uint32_t j = 0; j < dim; j += 8) {
            float32x4_t lo[4], hi[4];
            for (uint32_t i = 0; i < 4; i++) {
                const float16x8_t x = i < count ? vld1q_f16(v + size_t(i) * dim + j) : vdupq_n_f16(0);
                lo[i] = vcvt_f32_f16(vget_low_f16(x));
                hi[i] = vcvt_high_f32_f16(x);
            }
            for (int h = 0; h < H; h++) {
                float* o = out + size_t(h) * dim + j;
                float32x4_t a = vld1q_f32(o), b = vld1q_f32(o + 4);
                a = vfmaq_laneq_f32(a, lo[0], w[h], 0); b = vfmaq_laneq_f32(b, hi[0], w[h], 0);
                a = vfmaq_laneq_f32(a, lo[1], w[h], 1); b = vfmaq_laneq_f32(b, hi[1], w[h], 1);
                a = vfmaq_laneq_f32(a, lo[2], w[h], 2); b = vfmaq_laneq_f32(b, hi[2], w[h], 2);
                a = vfmaq_laneq_f32(a, lo[3], w[h], 3); b = vfmaq_laneq_f32(b, hi[3], w[h], 3);
                vst1q_f32(o, a);
                vst1q_f32(o + 4, b);
            }
        }
    }
}

class Transformer {
public:
    static constexpr uint32_t kBatch = 16;

    Transformer(const Model& m, Loader& loader, ThreadPool& pool, uint32_t max_ctx = 2048)
        : m_(m), loader_(loader), pool_(pool), max_ctx_(max_ctx), dim_(m.cfg.dim),
          ffn_(m.cfg.ffn_dim), heads_(m.cfg.n_heads), kv_heads_(m.cfg.n_kv_heads),
          head_dim_(m.head_dim()) {
        if (kv_heads_ == 0 || heads_ % kv_heads_ != 0 || head_dim_ % 8 != 0)
            throw std::runtime_error("지원하지 않는 헤드 구성");
        const size_t kv_dim = size_t(kv_heads_) * head_dim_;
        h_.resize(size_t(kBatch) * dim_);
        att_.resize(h_.size());
        q_.resize(h_.size());
        k_.resize(kBatch * kv_dim);
        v_.resize(kBatch * kv_dim);
        gate_.resize(size_t(kBatch) * ffn_);
        up_.resize(gate_.size());
        score_stride_ = (max_ctx_ + 3) & ~3u;
        scores_.resize(size_t(pool.size()) * 4 * score_stride_);

        const size_t cache = size_t(m.cfg.n_layers) * max_ctx_ * kv_dim;
        k_cache_.reset(new __fp16[cache]);
        v_cache_.reset(new __fp16[cache]);

        const uint32_t half = head_dim_ / 2;
        cos_.resize(size_t(max_ctx_) * half);
        sin_.resize(cos_.size());
        for (uint32_t i = 0; i < half; i++) {
            const double freq = std::pow(double(m.cfg.rope_theta), -2.0 * i / head_dim_);
            for (uint32_t p = 0; p < max_ctx_; p++) {
                cos_[size_t(p) * half + i] = float(std::cos(p * freq));
                sin_[size_t(p) * half + i] = float(std::sin(p * freq));
            }
        }
    }

    void push(const uint32_t* tokens, size_t n) {
        if (n > max_ctx_ - tokens_.size()) throw std::length_error("문맥 길이를 넘음");
        for (size_t i = 0; i < n; i++)
            if (tokens[i] >= m_.cfg.vocab) throw std::out_of_range("토큰 번호가 범위를 벗어남");
        if (!chunks_.empty() && chunks_.back().layer == 0) {
            Chunk& c = chunks_.back();
            const uint32_t more = uint32_t(std::min<size_t>(n, kBatch - c.n));
            c.n += more;
            c.x.resize(size_t(c.n) * dim_);
            tokens_.insert(tokens_.end(), tokens, tokens + more);
            tokens += more;
            n -= more;
        }
        while (n > 0) {
            const uint32_t batch = uint32_t(std::min<size_t>(n, kBatch));
            chunks_.push_back({uint32_t(tokens_.size()), batch, 0, std::vector<float>(size_t(batch) * dim_)});
            tokens_.insert(tokens_.end(), tokens, tokens + batch);
            tokens += batch;
            n -= batch;
        }
    }

    bool step() {
        if (chunks_.empty()) return false;
        for (size_t i = 0; i < chunks_.size(); i++) {
            Chunk& c = chunks_[i];
            if (i > 0 && chunks_[i - 1].layer <= c.layer) continue;
            if (!loader_.ready(c.layer)) continue;
            run_layer(c);
            return true;
        }
        loader_.wait(chunks_.front().layer);
        return true;
    }

    const float* logits(uint32_t n = 1) {
        while (step()) {}
        if (n == 0 || n > last_.n) throw std::invalid_argument("logits: 개수가 마지막 묶음보다 큼");
        loader_.wait(m_.cfg.n_layers);
        norm_input(&last_.x[size_t(last_.n - n) * dim_], m_.final_norm, n);
        logits_.resize(std::max(logits_.size(), size_t(n) * m_.cfg.vocab));
        matmul(pool_, m_.lm_head, in_, logits_.data());
        return logits_.data();
    }

    void rewind(uint32_t len) {
        while (step()) {}
        if (len < tokens_.size()) tokens_.resize(len);
    }

    void discard(uint32_t from, uint32_t count) {
        while (step()) {}
        const uint32_t len = uint32_t(tokens_.size());
        if (from + count > len) throw std::invalid_argument("discard: 범위가 문맥을 벗어남");
        pool_.run([&](unsigned t, unsigned nt) {
            std::vector<float> k(head_dim_);
            const uint32_t slots = m_.cfg.n_layers * kv_heads_;
            for (uint32_t s = slots * t / nt; s < slots * (t + 1) / nt; s++) {
                __fp16* keys = &k_cache_[size_t(s) * max_ctx_ * head_dim_];
                __fp16* values = &v_cache_[size_t(s) * max_ctx_ * head_dim_];
                for (uint32_t p = from + count; p < len; p++) {
                    const __fp16* src = keys + size_t(p) * head_dim_;
                    __fp16* dst = keys + size_t(p - count) * head_dim_;
                    for (uint32_t j = 0; j < head_dim_; j++) k[j] = src[j];
                    rotate(k.data(), count, -1);
                    for (uint32_t j = 0; j < head_dim_; j++) dst[j] = __fp16(k[j]);
                }
                std::copy(values + size_t(from + count) * head_dim_, values + size_t(len) * head_dim_,
                          values + size_t(from) * head_dim_);
            }
        });
        tokens_.erase(tokens_.begin() + from, tokens_.begin() + from + count);
    }

    const std::vector<uint32_t>& tokens() const { return tokens_; }
    uint32_t size() const { return uint32_t(tokens_.size()); }
    uint32_t max_ctx() const { return max_ctx_; }
    size_t vocab() const { return m_.cfg.vocab; }

private:
    struct Chunk {
        uint32_t pos = 0, n = 0, layer = 0;
        std::vector<float> x;
    };

    void run_layer(Chunk& c) {
        pool_.allow_preload(loader_.ready(m_.cfg.n_layers));
        if (c.layer == 0)
            for (uint32_t i = 0; i < c.n; i++) embed(tokens_[c.pos + i], &c.x[size_t(i) * dim_]);
        attention(c);
        mlp(c);
        if (++c.layer == m_.cfg.n_layers) {
            last_ = std::move(chunks_.front());
            chunks_.pop_front();
        }
    }

    void embed(uint32_t token, float* out) const {
        const uint8_t* q = m_.embed.group_q(token / 4) + token % 4 * 4;
        const __fp16* s = m_.embed.group_scale(token / 4) + token % 4;
        for (uint32_t b = 0; b < dim_ / kBlock; b++, q += 64, s += 4, out += kBlock) {
            for (uint32_t j = 0; j < 16; j++) {
                const uint8_t p = q[j / 4 * 16 + j % 4];
                out[j] = float(int8_t(p << 4) >> 4) * *s;
                out[j + 16] = float(int8_t(p) >> 4) * *s;
            }
        }
    }

    void norm_input(const float* x, const float* w, uint32_t n) {
        for (uint32_t i = 0; i < n; i++)
            rms_norm(x + size_t(i) * dim_, w, dim_, m_.cfg.norm_eps, &h_[size_t(i) * dim_]);
        in_.set(h_.data(), n, dim_);
    }

    void rotate(float* v, uint32_t pos, float direction = 1) const {
        const uint32_t half = head_dim_ / 2;
        const float *c = &cos_[size_t(pos) * half], *s = &sin_[size_t(pos) * half];
        for (uint32_t i = 0; i < half; i++) {
            const float a = v[i], b = v[i + half], sn = s[i] * direction;
            v[i] = a * c[i] - b * sn;
            v[i + half] = b * c[i] + a * sn;
        }
    }

    size_t cache_at(uint32_t layer, uint32_t kv_head, uint32_t pos) const {
        return ((size_t(layer) * kv_heads_ + kv_head) * max_ctx_ + pos) * head_dim_;
    }

    void attention(Chunk& c) {
        const Layer& l = m_.layers[c.layer];
        const uint32_t kv_dim = kv_heads_ * head_dim_;
        norm_input(c.x.data(), l.attn_norm, c.n);
        matmul(pool_, l.wq, in_, q_.data());
        matmul(pool_, l.wk, in_, k_.data());
        matmul(pool_, l.wv, in_, v_.data());

        for (uint32_t i = 0; i < c.n; i++) {
            float *k = &k_[size_t(i) * kv_dim], *v = &v_[size_t(i) * kv_dim];
            add(&q_[size_t(i) * dim_], l.bq, dim_);
            add(k, l.bk, kv_dim);
            add(v, l.bv, kv_dim);
            for (uint32_t h = 0; h < kv_heads_; h++) {
                rotate(k + h * head_dim_, c.pos + i);
                const size_t at = cache_at(c.layer, h, c.pos + i);
                for (uint32_t j = 0; j < head_dim_; j++) {
                    k_cache_[at + j] = __fp16(k[h * head_dim_ + j]);
                    v_cache_[at + j] = __fp16(v[h * head_dim_ + j]);
                }
            }
        }

        const uint32_t per_kv = heads_ / kv_heads_;
        const uint32_t groups = (per_kv + 3) / 4;
        pool_.split(c.n * kv_heads_ * groups, 1, [&](unsigned t, uint32_t job, uint32_t) {
            const uint32_t g = job % groups, kv = job / groups % kv_heads_, i = job / groups / kv_heads_;
            const uint32_t first = kv * per_kv + g * 4, count = std::min(4u, per_kv - g * 4);
            const size_t at = size_t(i) * dim_ + size_t(first) * head_dim_;
            float* score = &scores_[size_t(t) * 4 * score_stride_];
            switch (count) {
                case 1: attend<1>(c, i, kv, &q_[at], &att_[at], score); break;
                case 2: attend<2>(c, i, kv, &q_[at], &att_[at], score); break;
                case 3: attend<3>(c, i, kv, &q_[at], &att_[at], score); break;
                default: attend<4>(c, i, kv, &q_[at], &att_[at], score); break;
            }
        });

        in_.set(att_.data(), c.n, dim_);
        matmul_add(l.wo, in_, c);
    }

    void matmul_add(const Q4Matrix& w, const QInput& in, Chunk& c) {
        matmul(pool_, w, in, h_.data(), [&](uint32_t begin, uint32_t end) {
            for (size_t at = 0; at < c.x.size(); at += dim_) add(&c.x[at + begin], &h_[at + begin], end - begin);
        });
    }

    template <int H>
    void attend(const Chunk& c, uint32_t i, uint32_t kv, float* q, float* out, float* score) const {
        const uint32_t len = c.pos + i + 1;
        const size_t at = cache_at(c.layer, kv, 0);
        for (int h = 0; h < H; h++) rotate(q + size_t(h) * head_dim_, c.pos + i);
        attention_scores<H>(q, &k_cache_[at], len, head_dim_, 1 / std::sqrt(float(head_dim_)), score, score_stride_);
        for (int h = 0; h < H; h++) softmax(score + size_t(h) * score_stride_, len);
        attention_mix<H>(score, score_stride_, &v_cache_[at], len, head_dim_, out);
    }

    // x += down(silu(gate(x)) * up(x))
    void mlp(Chunk& c) {
        const Layer& l = m_.layers[c.layer];
        norm_input(c.x.data(), l.ffn_norm, c.n);
        matmul(pool_, l.gate, in_, gate_.data());
        down_in_.resize(c.n, ffn_);
        matmul(pool_, l.up, in_, up_.data(), [&](uint32_t begin, uint32_t end) {
            for (size_t i = 0; i < c.n; i++) {
                const size_t from = i * ffn_ + begin, to = i * ffn_ + end;
                silu_mul(&gate_[from], &up_[from], to - from);
                down_in_.set_blocks(gate_.data(), from / kBlock, to / kBlock);
            }
        });
        matmul_add(l.down, down_in_, c);
    }

    const Model& m_;
    Loader& loader_;
    ThreadPool& pool_;
    const uint32_t max_ctx_, dim_, ffn_, heads_, kv_heads_, head_dim_;
    std::vector<uint32_t> tokens_;
    std::deque<Chunk> chunks_;
    Chunk last_;
    uint32_t score_stride_;
    std::vector<float> h_, att_, q_, k_, v_, gate_, up_, logits_, scores_, cos_, sin_;
    std::unique_ptr<__fp16[]> k_cache_, v_cache_;
    QInput in_, down_in_;
};

class Sampler {
public:
    Sampler(uint32_t vocab, float temp) : vocab_(vocab), temp_(temp), rng_(std::random_device{}()) {}

    uint32_t pick(const float* logits, const uint32_t* context, size_t n) {
        work_.assign(logits, logits + vocab_);
        for (size_t i = 0; i < n; i++) {
            const uint32_t id = context[i];
            if (id < vocab_) work_[id] = logits[id] > 0 ? logits[id] / kPenalty : logits[id] * kPenalty;
        }
        if (temp_ <= 0) return uint32_t(std::max_element(work_.begin(), work_.end()) - work_.begin());

        uint32_t id[kTopK], count = 0;
        for (uint32_t i = 0; i < vocab_; i++) {
            if (count == kTopK && work_[i] <= work_[id[kTopK - 1]]) continue;
            uint32_t j = count < kTopK ? count++ : kTopK - 1;
            for (; j > 0 && work_[id[j - 1]] < work_[i]; j--) id[j] = id[j - 1];
            id[j] = i;
        }
        float p[kTopK], total = 0, kept = 0;
        for (uint32_t i = 0; i < count; i++) total += p[i] = std::exp((work_[id[i]] - work_[id[0]]) / temp_);
        uint32_t keep = 0;
        while (keep < count && kept < kTopP * total) kept += p[keep++];
        float r = std::uniform_real_distribution<float>(0, kept)(rng_);
        for (uint32_t i = 0; i + 1 < keep; i++)
            if ((r -= p[i]) < 0) return id[i];
        return id[keep - 1];
    }

private:
    static constexpr uint32_t kTopK = 20;
    static constexpr float kTopP = 0.8f, kPenalty = 1.05f;
    const uint32_t vocab_;
    const float temp_;
    std::mt19937 rng_;
    std::vector<float> work_;
};

inline std::vector<uint32_t> guess_next(const std::vector<uint32_t>& t, uint32_t count) {
    for (size_t n = 4; n >= 1; n--) {
        if (t.size() <= n) continue;
        const auto tail = t.end() - n;
        for (size_t i = t.size() - n; i-- > 0;) {
            if (!std::equal(tail, t.end(), t.begin() + i)) continue;
            const size_t from = i + n, limit = n == 1 ? std::min(count, 1u) : count;
            return {t.begin() + from, t.begin() + std::min(from + limit, t.size())};
        }
    }
    return {};
}

using Clock = std::chrono::steady_clock;

inline double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stats {
    uint32_t prompt = 0, made = 0, guessed = 0, guess_hit = 0, forgotten = 0;
    double first_ms = 0, total_ms = 0;
};

class Chat {
public:
    Chat(Transformer& net, const Tokenizer& tok, float temp, uint32_t guesses)
        : net_(net), tok_(tok), sampler_(tok.size(), temp), guesses_(guesses) {
        std::vector<uint32_t> t{Tokenizer::kImStart};
        tok.encode("system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.", t);
        close(t);
        net_.push(t.data(), t.size());
        system_len_ = net_.size();
    }

    bool idle() { return net_.step(); }

    void reset() {
        if (net_.size() > system_len_) net_.rewind(system_len_);
        turns_.clear();
    }

    template <class Emit>
    Stats ask(std::string_view question, uint32_t max_new, const Emit& emit) {
        const auto start = Clock::now();
        Stats st;
        std::vector<uint32_t> turn{Tokenizer::kImStart};
        tok_.encode("user\n" + std::string(question), turn);
        close(turn);
        turn.push_back(Tokenizer::kImStart);
        tok_.encode("assistant\n", turn);
        if (turn.size() + kReserve > net_.max_ctx() - system_len_) throw std::length_error("질문이 너무 김");
        st.prompt = uint32_t(turn.size());
        make_room(st.prompt + kReserve, false, st);
        turns_.push_back(net_.size());
        net_.push(turn.data(), turn.size());

        const float* logits = net_.logits();
        uint32_t next = sampler_.pick(logits, net_.tokens().data(), net_.size());
        st.first_ms = ms(start, Clock::now());
        bool going = accept(next, max_new, st, emit);
        while (going) {
            make_room(1 + guesses_, true, st);
            std::vector<uint32_t> batch = net_.tokens();
            batch.push_back(next);
            batch = guess_next(batch, guesses_);
            batch.insert(batch.begin(), next);
            const uint32_t base = net_.size(), n = uint32_t(batch.size());
            net_.push(batch.data(), n);
            logits = net_.logits(n);
            st.guessed += n - 1;
            for (uint32_t i = 0; i < n && going; i++) {
                next = sampler_.pick(logits + i * net_.vocab(), net_.tokens().data(), base + i + 1);
                going = accept(next, max_new, st, emit);
                if (i + 1 < n && next == batch[i + 1] && going) {
                    st.guess_hit++;
                } else {
                    net_.rewind(base + i + 1);
                    break;
                }
            }
        }
        st.total_ms = ms(start, Clock::now());

        std::vector<uint32_t> end;
        if (!is_end(next)) end.push_back(next);
        close(end);
        make_room(uint32_t(end.size()), true, st);
        net_.push(end.data(), end.size());
        return st;
    }

private:
    static constexpr uint32_t kReserve = 256;

    void close(std::vector<uint32_t>& t) const {
        t.push_back(Tokenizer::kImEnd);
        tok_.encode("\n", t);
    }

    static bool is_end(uint32_t id) { return id == Tokenizer::kImEnd || id == Tokenizer::kEndOfText; }

    template <class Emit>
    bool accept(uint32_t id, uint32_t max_new, Stats& st, const Emit& emit) const {
        if (is_end(id)) return false;
        st.made++;
        return emit(tok_.decode(id)) && st.made < max_new;
    }

    void make_room(uint32_t need, bool answering, Stats& st) {
        if (net_.size() + need <= net_.max_ctx()) return;
        need = std::max(need, net_.max_ctx() / 4);
        while (net_.size() + need > net_.max_ctx()) {
            uint32_t count;
            if (turns_.size() > (answering ? 1 : 0)) {
                count = (turns_.size() > 1 ? turns_[1] : net_.size()) - turns_[0];
                turns_.erase(turns_.begin());
            } else {
                count = (net_.size() - system_len_ + 1) / 2;
            }
            net_.discard(system_len_, count);
            for (uint32_t& t : turns_) t = std::max(system_len_, t - std::min(t, count));
            st.forgotten += count;
        }
    }

    Transformer& net_;
    const Tokenizer& tok_;
    Sampler sampler_;
    const uint32_t guesses_;
    uint32_t system_len_ = 0;
    std::vector<uint32_t> turns_;
};

#ifndef G8_NO_MAIN

void bench(const Model& m, ThreadPool& pool) {
    const uint32_t max_n = 16, d = m.cfg.dim, f = m.cfg.ffn_dim;
    std::vector<float> x(size_t(max_n) * f), y(size_t(max_n) * std::max(m.cfg.vocab, f));
    for (size_t i = 0; i < x.size(); i++) x[i] = float(int(i * 7919 % 2001) - 1000) / 1000;
    double base = 0;
    for (uint32_t n : {1, 2, 3, 4, 8, 16}) {
        QInput xd, xf;
        std::vector<double> t;
        const auto start = Clock::now();
        while (t.size() < 5 || ms(start, Clock::now()) < 2000) {
            const auto t0 = Clock::now();
            for (const Layer& l : m.layers) {
                xd.set(x.data(), n, d);
                for (auto* w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up}) matmul(pool, *w, xd, y.data());
                xf.set(x.data(), n, f);
                matmul(pool, l.down, xf, y.data());
            }
            matmul(pool, m.lm_head, xd, y.data());
            t.push_back(ms(t0, Clock::now()));
        }
        std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
        const double mid = t[t.size() / 2];
        if (n == 1) base = mid;
        printf("토큰 %2u개  %7.1f ms  (1개의 %.2f배)  토큰당 %5.1f ms\n", n, mid, mid / base, mid / n);
        fflush(stdout);
    }
}

class LineReader {
public:
    LineReader() {
        std::thread([s = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                std::lock_guard lock(s->mutex);
                s->lines.push_back(std::move(line));
                s->arrived.notify_one();
            }
            std::lock_guard lock(s->mutex);
            s->closed = true;
            s->arrived.notify_one();
        }).detach();
    }

    bool pop(std::string& line, bool wait) {
        std::unique_lock lock(state_->mutex);
        if (wait) state_->arrived.wait(lock, [&] { return !state_->lines.empty() || state_->closed; });
        if (state_->lines.empty()) return false;
        line = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }

private:
    struct State {
        std::mutex mutex;
        std::condition_variable arrived;
        std::deque<std::string> lines;
        bool closed = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
};

void usage(const char* exe) {
    fprintf(stderr,
            "사용법: %s <모델.g8>                        로딩만 확인\n"
            "        %s <모델.g8> --bench                행렬곱 속도 측정\n"
            "        %s <모델.g8> <토크나이저.tok> [옵션]  대화\n"
            "옵션:   -p <질문>   한 번만 답하고 끝낸다 (없으면 한 줄씩 입력받아 대화)\n"
            "        -t <온도>   기본 0.7, 0 이면 항상 같은 답\n"
            "        -n <개수>   답변 최대 토큰 수, 기본 512\n"
            "        -g <개수>   한 번에 검증할 n-gram 후보 수, 기본 2, 0 이면 끈다\n"
            "        --cold      RAM 에 남은 웨이트를 비우고 시작 (앱을 처음 켠 상황)\n",
            exe, exe, exe);
}

int main(int argc, char** argv) {
    const auto launch = Clock::now();
    const char *model_path = nullptr, *tok_path = nullptr, *prompt = nullptr;
    float temp = 0.7f;
    int max_new = 512, guesses = 2;
    bool do_bench = false, cold = false;
    for (int i = 1; i < argc; i++) {
        const std::string_view a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--bench") do_bench = true;
        else if (a == "--cold") cold = true;
        else if (a == "-p" && has_value) prompt = argv[++i];
        else if (a == "-t" && has_value) temp = float(atof(argv[++i]));
        else if (a == "-n" && has_value) max_new = atoi(argv[++i]);
        else if (a == "-g" && has_value) guesses = atoi(argv[++i]);
        else if (!a.starts_with('-') && !model_path) model_path = argv[i];
        else if (!a.starts_with('-') && !tok_path) tok_path = argv[i];
        else return usage(argv[0]), 1;
    }
    if (!model_path || max_new < 1 || guesses < 0 || guesses >= int(Transformer::kBatch)) return usage(argv[0]), 1;
    try {
        if (cold) {
            const int fd = open(model_path, O_RDONLY | O_CLOEXEC);
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
        const Model m(model_path);
        Loader loader(m);
        ThreadPool pool;
        if (do_bench || !tok_path) {
            loader.wait(m.cfg.n_layers);
            fprintf(stderr, "[로딩 %.1f초, %.2f GB, RAM 에 %.0f%%]\n", ms(launch, Clock::now()) / 1000,
                    m.bytes() / 1e9, m.resident_ratio() * 100);
            if (do_bench) bench(m, pool);
            return 0;
        }

        const Tokenizer tok(tok_path);
        Transformer net(m, loader, pool);
        Chat chat(net, tok, temp, uint32_t(guesses));
        std::unique_ptr<LineReader> input;
        if (!prompt) input = std::make_unique<LineReader>();
        while (true) {
            std::string line;
            if (prompt) {
                line = prompt;
            } else {
                fprintf(stderr, "\n> ");
                bool got;
                while (!(got = input->pop(line, false)) && chat.idle()) {}
                if (!got && !input->pop(line, true)) break;
                if (line.empty()) continue;
            }
            const double asked = ms(launch, Clock::now());
            try {
                const Stats s = chat.ask(line, uint32_t(max_new), [](std::string_view text) {
                    fwrite(text.data(), 1, text.size(), stdout);
                    return fflush(stdout) == 0;
                });
                printf("\n");
                fflush(stdout);
                fprintf(stderr, "[켠 지 %.2f초에 질문, 첫 토큰까지 %.2f초 (질문 %u토큰) | 생성 %u토큰 %.1f tok/s | 후보 적중 %u/%u",
                        asked / 1000, s.first_ms / 1000, s.prompt, s.made,
                        s.made > 1 ? (s.made - 1) * 1000 / (s.total_ms - s.first_ms) : 0.0, s.guess_hit, s.guessed);
                if (s.forgotten) fprintf(stderr, " | 문맥이 차서 앞 대화 %u토큰을 잊음", s.forgotten);
                fprintf(stderr, "]\n");
            } catch (const std::length_error& e) {
                fprintf(stderr, "[%s]\n", e.what());
            }
            if (prompt) break;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "오류: %s\n", e.what());
        return 1;
    }
}

#endif  // G8_NO_MAIN
