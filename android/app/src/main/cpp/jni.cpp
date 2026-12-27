#include <android/log.h>
#include <jni.h>

#define G8_NO_MAIN
#include "inference.cpp"

namespace {

struct Command {
    bool reset;
    std::string text;
};

std::mutex mutex;
std::condition_variable arrived;
std::deque<Command> commands;
std::atomic<bool> stopped{false};

void send(Command c) {
    std::lock_guard lock(mutex);
    commands.push_back(std::move(c));
    arrived.notify_one();
}

bool next(Command& c, bool wait) {
    std::unique_lock lock(mutex);
    if (wait) arrived.wait(lock, [] { return !commands.empty(); });
    if (commands.empty()) return false;
    c = std::move(commands.front());
    commands.pop_front();
    return true;
}

size_t whole_chars(std::string_view s) {
    for (size_t back = 1; back <= 3 && back <= s.size(); back++) {
        const uint8_t b = uint8_t(s[s.size() - back]);
        if ((b & 0xC0) == 0x80) continue;
        const size_t len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
        return len > back ? s.size() - back : s.size();
    }
    return s.size();
}

std::string to_string(JNIEnv* env, jstring s) {
    const char* p = env->GetStringUTFChars(s, nullptr);
    std::string out = p;
    env->ReleaseStringUTFChars(s, p);
    return out;
}

}  // namespace

extern "C" JNIEXPORT void JNICALL Java_local_g8_chat_Engine_loop(JNIEnv* env, jobject self, jstring model_path,
                                                                 jstring tok_path) {
    const jclass cls = env->GetObjectClass(self);
    const jmethodID on_text = env->GetMethodID(cls, "onText", "([B)V");
    const jmethodID on_done = env->GetMethodID(cls, "onDone", "(IFF)V");
    const jmethodID on_error = env->GetMethodID(cls, "onError", "([B)V");
    auto call = [&](jmethodID method, std::string_view s) {
        const jbyteArray bytes = env->NewByteArray(jsize(s.size()));
        env->SetByteArrayRegion(bytes, 0, jsize(s.size()), reinterpret_cast<const jbyte*>(s.data()));
        env->CallVoidMethod(self, method, bytes);
        env->DeleteLocalRef(bytes);
    };
    try {
        const Model model(to_string(env, model_path).c_str());
        Loader loader(model);
        ThreadPool pool;
        const Tokenizer tok(to_string(env, tok_path).c_str());
        Transformer net(model, loader, pool);
        Chat chat(net, tok, 0.7f, 2);
        while (true) {
            Command c;
            bool got;
            while (!(got = next(c, false)) && chat.idle()) {}
            if (!got) next(c, true);
            if (c.reset) {
                chat.reset();
                continue;
            }
            try {
                std::string pending;
                const Stats s = chat.ask(c.text, 1024, [&](std::string_view text) {
                    pending += text;
                    const size_t n = whole_chars(pending);
                    if (n > 0) call(on_text, std::string_view(pending).substr(0, n));
                    pending.erase(0, n);
                    return !stopped;
                });
                const double speed = s.made > 1 ? (s.made - 1) * 1000 / (s.total_ms - s.first_ms) : 0;
                env->CallVoidMethod(self, on_done, jint(s.made), jfloat(s.first_ms / 1000), jfloat(speed));
            } catch (const std::length_error& e) {
                call(on_error, e.what());
            }
        }
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, "g8", "%s", e.what());
        call(on_error, e.what());
    }
}

extern "C" JNIEXPORT void JNICALL Java_local_g8_chat_Engine_send(JNIEnv* env, jobject, jbyteArray text) {
    std::string s(size_t(env->GetArrayLength(text)), 0);
    env->GetByteArrayRegion(text, 0, jsize(s.size()), reinterpret_cast<jbyte*>(s.data()));
    stopped = false;
    send({false, std::move(s)});
}

extern "C" JNIEXPORT void JNICALL Java_local_g8_chat_Engine_stop(JNIEnv*, jobject) { stopped = true; }

extern "C" JNIEXPORT void JNICALL Java_local_g8_chat_Engine_reset(JNIEnv*, jobject) { send({true, {}}); }
