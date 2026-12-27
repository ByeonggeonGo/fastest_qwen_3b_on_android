// The part test.py runs on the phone. Includes the engine code as is and writes its values to files.
//   phone_test tokenizer <tok> <texts> <output>
//   phone_test logits <g8> <short tokens> <long tokens> <chat tokens> <range to cut from chat> <output>

#define G8_NO_MAIN
#include "../inference.cpp"

static std::vector<uint32_t> read_ids(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open file: ") + path);
    std::vector<uint32_t> v;
    for (uint32_t x; fread(&x, 4, 1, f) == 1;) v.push_back(x);
    fclose(f);
    return v;
}

static int test_tokenizer(char** a) {
    const Tokenizer tok(a[0]);
    FILE *in = fopen(a[1], "rb"), *out = fopen(a[2], "wb");
    int broken = 0;
    for (uint32_t n; fread(&n, 4, 1, in) == 1;) {
        std::string s(n, 0), back;
        if (fread(s.data(), 1, n, in) != n) return 1;
        std::vector<uint32_t> ids;
        tok.encode(s, ids);
        for (uint32_t id : ids) back += tok.decode(id);
        broken += back != s;
        const uint32_t count = uint32_t(ids.size());
        fwrite(&count, 4, 1, out);
        fwrite(ids.data(), 4, count, out);
    }
    fclose(in);
    fclose(out);
    printf("%d failed to decode back\n", broken);
    return broken != 0;
}

static int test_logits(char** a) {
    const Model m(a[0]);
    Loader loader(m);
    ThreadPool pool;
    const auto text = read_ids(a[1]), article = read_ids(a[2]), chat = read_ids(a[3]), cut = read_ids(a[4]);
    FILE* out = fopen(a[5], "wb");
    const size_t V = m.cfg.vocab;
    int bad = 0;
    auto check = [&](const char* what, const float* x, const std::vector<float>& y) {
        const bool same = std::equal(y.begin(), y.end(), x);
        printf("%s: %s\n", what, same ? "same" : "DIFFERENT!");
        bad += !same;
    };

    // Feeding one token at a time is the reference.
    Transformer net(m, loader, pool);
    std::vector<float> last;
    for (uint32_t id : text) {
        net.push(&id, 1);
        const float* y = net.logits();
        fwrite(y, 4, V, out);
        last.assign(y, y + V);
    }
    net.rewind(0);
    net.push(text.data(), text.size());
    check("several chunks at once", net.logits(), last);
    net.rewind(uint32_t(text.size()) - 5);
    const uint32_t junk[] = {1, 2, 3, 4, 5, 6, 7};
    net.push(junk, 7);
    net.logits(3);
    net.rewind(uint32_t(text.size()) - 5);
    net.push(text.data() + text.size() - 5, 5);
    check("after rewinding wrong drafts", net.logits(5) + 4 * V, last);

    net.rewind(0);
    const auto t0 = Clock::now();
    net.push(article.data(), article.size());
    fwrite(net.logits(8), 4, 8 * V, out);
    printf("prompt of %zu tokens: %.1f tok/s\n", article.size(), article.size() * 1000 / ms(t0, Clock::now()));

    // A context that forgot an old turn, and one that never had it
    net.rewind(0);
    net.push(chat.data(), chat.size());
    net.discard(cut[0], cut[1]);
    const uint32_t again = net.tokens().back();
    net.rewind(net.size() - 1);
    net.push(&again, 1);
    fwrite(net.logits(), 4, V, out);
    const std::vector<uint32_t> fresh = net.tokens();
    net.rewind(0);
    net.push(fresh.data(), fresh.size());
    fwrite(net.logits(), 4, V, out);
    fclose(out);
    return bad;
}

int main(int argc, char** argv) {
    try {
        if (argc == 5 && !strcmp(argv[1], "tokenizer")) return test_tokenizer(argv + 2);
        if (argc == 8 && !strcmp(argv[1], "logits")) return test_logits(argv + 2);
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
    }
    return 1;
}
