#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include "llama.h"

#define TAG "EthioLlama"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {
    std::mutex g_mutex;
    llama_model * g_model = nullptr;
    llama_context * g_ctx = nullptr;
    std::atomic<bool> g_stop_flag(false);
    std::atomic<bool> g_backend_ready(false);

    void free_locked() {
        if (g_ctx) {
            llama_free(g_ctx);
            g_ctx = nullptr;
        }
        if (g_model) {
            llama_free_model(g_model);
            g_model = nullptr;
        }
    }

    bool ends_with(const std::string & s, const std::string & suffix) {
        return s.size() >= suffix.size() &&
               s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    void emit_bytes(JNIEnv * env, jobject callback, jmethodID method, const std::string & bytes) {
        if (bytes.empty()) return;
        jbyteArray arr = env->NewByteArray(static_cast<jsize>(bytes.size()));
        if (!arr) return;
        env->SetByteArrayRegion(arr, 0, static_cast<jsize>(bytes.size()),
                                reinterpret_cast<const jbyte *>(bytes.data()));
        env->CallVoidMethod(callback, method, arr);
        env->DeleteLocalRef(arr);
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_tanahike_ethiostudy_LlamaEngine_nativeLoad(
        JNIEnv * env,
        jobject /* thiz */,
        jstring model_path,
        jint n_ctx,
        jint n_threads) {
    if (!model_path) return JNI_FALSE;
    const char * path = env->GetStringUTFChars(model_path, nullptr);
    if (!path) return JNI_FALSE;

    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_backend_ready.exchange(true)) {
        llama_backend_init();
    }
    free_locked();

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = true;
    mparams.use_mlock = false;

    g_model = llama_load_model_from_file(path, mparams);
    env->ReleaseStringUTFChars(model_path, path);

    if (!g_model) {
        LOGE("Failed to load GGUF model.");
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx > 256 ? n_ctx : 2048;
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    cparams.n_threads = n_threads > 0 ? n_threads : 4;
    cparams.n_threads_batch = cparams.n_threads;

    g_ctx = llama_new_context_with_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("Failed to initialize llama context.");
        free_locked();
        return JNI_FALSE;
    }

    LOGI("Loaded model (ctx=%d, threads=%d)", cparams.n_ctx, cparams.n_threads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_tanahike_ethiostudy_LlamaEngine_nativeStop(JNIEnv * /* env */, jobject /* thiz */) {
    g_stop_flag.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_tanahike_ethiostudy_LlamaEngine_nativeUnload(JNIEnv * /* env */, jobject /* thiz */) {
    g_stop_flag.store(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    free_locked();
}

extern "C" JNIEXPORT jint JNICALL
Java_com_tanahike_ethiostudy_LlamaEngine_nativeGenerate(
        JNIEnv * env,
        jobject /* thiz */,
        jstring prompt_str,
        jint max_tokens,
        jfloat temperature,
        jobject callback) {
    if (!prompt_str || !callback) return -1;

    jclass cb_cls = env->GetObjectClass(callback);
    jmethodID on_token = env->GetMethodID(cb_cls, "onToken", "([B)V");
    env->DeleteLocalRef(cb_cls);
    if (!on_token) return -2;

    const char * raw_prompt = env->GetStringUTFChars(prompt_str, nullptr);
    if (!raw_prompt) return -3;
    std::string prompt(raw_prompt);
    env->ReleaseStringUTFChars(prompt_str, raw_prompt);

    g_stop_flag.store(false);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_ctx) return -4;

    llama_kv_cache_clear(g_ctx);

    const int n_ctx = static_cast<int>(llama_n_ctx(g_ctx));
    const int n_prompt_max = static_cast<int>(prompt.size()) + 16;
    std::vector<llama_token> tokens(n_prompt_max);
    int n_prompt = llama_tokenize(
            g_model, prompt.c_str(), static_cast<int32_t>(prompt.size()),
            tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (n_prompt < 0) {
        tokens.resize(-n_prompt);
        n_prompt = llama_tokenize(
                g_model, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    }
    if (n_prompt <= 0) return -5;
    tokens.resize(n_prompt);

    if (n_prompt >= n_ctx - 16) {
        const int keep = n_ctx - 256;
        if (keep > 0 && n_prompt > keep) {
            tokens.erase(tokens.begin(), tokens.end() - keep);
            n_prompt = static_cast<int>(tokens.size());
        }
    }

    const int batch_limit = 512;
    for (int i = 0; i < n_prompt; i += batch_limit) {
        if (g_stop_flag.load()) return 0;
        const int chunk = std::min(batch_limit, n_prompt - i);
        llama_batch batch = llama_batch_get_one(tokens.data() + i, chunk);
        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("llama_decode failed during prompt prefill.");
            return -6;
        }
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.92f, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    const std::vector<std::string> stops = {"<|im_end|>", "<|endoftext|>", "<|im_start|>"};
    std::string pending;
    std::string output_buffer;
    int generated = 0;
    const int limit = std::min(max_tokens > 0 ? max_tokens : 512, n_ctx - n_prompt - 4);

    for (int i = 0; i < limit; ++i) {
        if (g_stop_flag.load()) break;

        llama_token tok = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_token_is_eog(g_model, tok)) break;

        char buf[256];
        int n = llama_token_to_piece(g_model, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            pending.append(buf, n);
            bool hit_stop = false;
            for (const auto & st : stops) {
                if (ends_with(pending, st)) {
                    pending.erase(pending.size() - st.size());
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) {
                output_buffer.append(pending);
                pending.clear();
                emit_bytes(env, callback, on_token, output_buffer);
                output_buffer.clear();
                break;
            }
            const size_t safe_len = pending.size() > 14 ? pending.size() - 14 : 0;
            if (safe_len > 0) {
                size_t cut = safe_len;
                while (cut > 0 && (static_cast<unsigned char>(pending[cut]) & 0xC0) == 0x80) {
                    --cut;
                }
                if (cut > 0) {
                    output_buffer.append(pending, 0, cut);
                    pending.erase(0, cut);
                    if (output_buffer.size() >= 32) {
                        emit_bytes(env, callback, on_token, output_buffer);
                        output_buffer.clear();
                    }
                }
            }
        }

        generated++;
        llama_batch next_batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(g_ctx, next_batch) != 0) break;
    }

    output_buffer.append(pending);
    if (!output_buffer.empty()) {
        emit_bytes(env, callback, on_token, output_buffer);
    }
    llama_sampler_free(smpl);
    return generated;
}
