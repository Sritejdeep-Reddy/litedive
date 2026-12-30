#include <jni.h>
#include <android/log.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

#include "ggml.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define LOG_TAG "LiteDiveVLM"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::mutex g_mutex;
std::mutex g_log_mutex;
std::vector<std::string> g_last_errors;
std::vector<std::string> g_hex_info;
size_t g_hex_info_reported = 0;
std::string g_backend_summary;
std::string g_native_lib_dir;

llama_model * g_model = nullptr;
llama_context * g_ctx = nullptr;
mtmd_context * g_mtmd = nullptr;
int g_n_threads = 4;
bool g_use_npu = false;
bool g_use_vit_npu = false;
bool g_backend_initialized = false;

// Hybrid recurrent + KV prefix-state cache (static system prompt before <__media__>)
bool g_prefix_valid = false;
std::string g_prefix_text;
llama_pos g_prefix_n_past = 0;
std::vector<uint8_t> g_prefix_state;
constexpr size_t kMaxPrefixStateBytes = 128 * 1024 * 1024; // 128 MB safety cap

void append_bounded(std::vector<std::string> & buf, const std::string & line, size_t max_items, size_t max_len) {
    std::string trimmed = line;
    while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r')) {
        trimmed.pop_back();
    }
    if (trimmed.empty()) return;
    if (trimmed.size() > max_len) trimmed = trimmed.substr(0, max_len);
    buf.push_back(trimmed);
    if (buf.size() > max_items) {
        buf.erase(buf.begin());
        if (&buf == &g_hex_info && g_hex_info_reported > 0) {
            g_hex_info_reported--;
        }
    }
}

void log_callback(enum ggml_log_level level, const char * text, void * /* user_data */) {
    if (!text) return;
    std::string line(text);

    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(
            level == GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_WARN,
            LOG_TAG, "%s", text
        );
        if (level == GGML_LOG_LEVEL_ERROR) {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            append_bounded(g_last_errors, line, 6, 180);
        }
    }

    if (line.find("ggml-hex:") != std::string::npos ||
        line.find("hwinfo:") != std::string::npos ||
        line.find("HMX FP16:") != std::string::npos ||
        line.find("measured max vmem") != std::string::npos) {
        __android_log_print(ANDROID_LOG_INFO, LOG_TAG, "[HEX] %s", text);
        std::lock_guard<std::mutex> lock(g_log_mutex);
        append_bounded(g_hex_info, line, 16, 180);
    }
}

void clear_last_error() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_last_errors.clear();
}

void clear_prefix_cache_locked() {
    g_prefix_valid = false;
    g_prefix_text.clear();
    g_prefix_n_past = 0;
    g_prefix_state.clear();
    g_prefix_state.shrink_to_fit();
}

std::string get_last_error() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::string out;
    for (size_t i = 0; i < g_last_errors.size(); ++i) {
        if (i > 0) out += " | ";
        out += g_last_errors[i];
    }
    return out;
}

std::string consume_hex_info() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::string out;
    for (size_t i = g_hex_info_reported; i < g_hex_info.size(); ++i) {
        if (!out.empty()) out += "\n";
        out += g_hex_info[i];
    }
    g_hex_info_reported = g_hex_info.size();
    return out;
}

ggml_backend_dev_t find_cpu_device() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return dev;
        }
    }
    return nullptr;
}

ggml_backend_dev_t find_npu_device() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        const char * desc = ggml_backend_dev_description(dev);
        std::string nstr(name ? name : "");
        std::string dstr(desc ? desc : "");
        if (nstr.find("HTP") != std::string::npos || dstr.find("Hexagon") != std::string::npos) {
            return dev;
        }
    }
    return nullptr;
}

std::string collect_backends() {
    const size_t n = ggml_backend_dev_count();
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        const char * desc = ggml_backend_dev_description(dev);
        if (!out.empty()) out += ", ";
        out += (name ? name : "?");
        if (desc && desc[0] != '\0') {
            out += "(";
            out += desc;
            out += ")";
        }
    }
    return out.empty() ? "none" : out;
}

void ensure_backend_init_locked() {
    if (g_backend_initialized) return;

    if (!g_native_lib_dir.empty()) {
        std::string adsp = g_native_lib_dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
        LOGI("Set ADSP_LIBRARY_PATH=%s", adsp.c_str());
    }
    // Let karusrus's automatic HMX FP16 probe run (no override needed on SM7635)
    ggml_log_set(log_callback, nullptr);
    llama_log_set(log_callback, nullptr);
    mtmd_helper_log_set(log_callback, nullptr);
    llama_backend_init();
    g_backend_initialized = true;
    g_backend_summary = collect_backends();
    LOGI("GGML backends: %s", g_backend_summary.c_str());
}

void release_locked() {
    clear_prefix_cache_locked();
    if (g_mtmd) {
        mtmd_free(g_mtmd);
        g_mtmd = nullptr;
    }
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

std::string jstring_to_std(JNIEnv * env, jstring s) {
    if (!s) return "";
    const char * chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

// Tokenize & evaluate a static text prefix, then snapshot KV + Gated DeltaNet recurrent state.
bool build_prefix_cache_locked(const std::string & prefix_text, int32_t n_batch, long * out_ms) {
    clear_prefix_cache_locked();
    if (!g_model || !g_ctx || prefix_text.empty()) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const llama_vocab * vocab = llama_model_get_vocab(g_model);

    int32_t n_tok = -llama_tokenize(
        vocab, prefix_text.c_str(), (int32_t) prefix_text.size(), nullptr, 0, true, true
    );
    if (n_tok <= 0) {
        LOGE("prefix tokenize failed n_tok=%d", n_tok);
        return false;
    }
    std::vector<llama_token> tokens(n_tok);
    int32_t got = llama_tokenize(
        vocab, prefix_text.c_str(), (int32_t) prefix_text.size(), tokens.data(), n_tok, true, true
    );
    if (got <= 0) {
        LOGE("prefix tokenize pass2 failed got=%d", got);
        return false;
    }
    tokens.resize(got);

    llama_memory_clear(llama_get_memory(g_ctx), true);
    for (int32_t i = 0; i < got; i += n_batch) {
        const int32_t chunk = (got - i) < n_batch ? (got - i) : n_batch;
        llama_batch batch = llama_batch_get_one(tokens.data() + i, chunk);
        int rc = llama_decode(g_ctx, batch);
        if (rc != 0) {
            LOGE("prefix llama_decode failed rc=%d at %d/%d", rc, i, got);
            llama_memory_clear(llama_get_memory(g_ctx), true);
            return false;
        }
    }

    const size_t state_sz = llama_state_seq_get_size(g_ctx, 0);
    if (state_sz == 0 || state_sz > kMaxPrefixStateBytes) {
        LOGE("prefix state size %zu out of bounds (max=%zu)", state_sz, kMaxPrefixStateBytes);
        llama_memory_clear(llama_get_memory(g_ctx), true);
        return false;
    }

    std::vector<uint8_t> buf(state_sz);
    const size_t written = llama_state_seq_get_data(g_ctx, buf.data(), state_sz, 0);
    if (written == 0) {
        LOGE("llama_state_seq_get_data returned 0");
        llama_memory_clear(llama_get_memory(g_ctx), true);
        return false;
    }
    buf.resize(written);

    g_prefix_state = std::move(buf);
    g_prefix_text = prefix_text;
    g_prefix_n_past = got;
    g_prefix_valid = true;

    if (out_ms) {
        *out_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0
        ).count();
    }
    LOGI("[%s] Cached prefix: %d tok, %zu KB in %ldms",
         g_use_npu ? "NPU" : "CPU", got, g_prefix_state.size() / 1024, out_ms ? *out_ms : 0L);
    return true;
}

} // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeConfigureEnv(
        JNIEnv * env,
        jobject /* thiz */,
        jstring jNativeLibDir) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const std::string dir = jstring_to_std(env, jNativeLibDir);
    if (!dir.empty()) {
        g_native_lib_dir = dir;
        std::string adsp = dir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
        LOGI("Configured ADSP_LIBRARY_PATH=%s", adsp.c_str());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeGetLastError(
        JNIEnv * env,
        jobject /* thiz */) {
    const std::string err = get_last_error();
    return env->NewStringUTF(err.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeGetHexInfo(
        JNIEnv * env,
        jobject /* thiz */) {
    const std::string info = consume_hex_info();
    return env->NewStringUTF(info.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeGetBackends(
        JNIEnv * env,
        jobject /* thiz */) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        ensure_backend_init_locked();
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> l(g_log_mutex);
        append_bounded(g_last_errors, std::string("backend init exception: ") + e.what(), 6, 180);
    }
    return env->NewStringUTF(g_backend_summary.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeInit(
        JNIEnv * env,
        jobject /* thiz */,
        jstring jModelPath,
        jstring jMmprojPath,
        jint nThreads,
        jint nCtx,
        jint imageMaxTokens,
        jboolean useNpu,
        jboolean useVitNpu) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_locked();
    clear_last_error();

    try {
        ensure_backend_init_locked();
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> l(g_log_mutex);
        append_bounded(g_last_errors, std::string("backend init exception: ") + e.what(), 6, 180);
        return JNI_FALSE;
    }

    const std::string model_path = jstring_to_std(env, jModelPath);
    const std::string mmproj_path = jstring_to_std(env, jMmprojPath);
    g_n_threads = nThreads > 0 ? nThreads : 4;
    g_use_npu = (useNpu == JNI_TRUE);
    g_use_vit_npu = g_use_npu && (useVitNpu == JNI_TRUE);

    static ggml_backend_dev_t s_devs[2] = { nullptr, nullptr };
    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t npu_dev = find_npu_device();

    if (g_use_npu) {
        if (!npu_dev) {
            std::lock_guard<std::mutex> l(g_log_mutex);
            append_bounded(g_last_errors, "No Hexagon HTP device found in [" + g_backend_summary + "]", 6, 180);
            LOGE("No Hexagon HTP device found in [%s]", g_backend_summary.c_str());
            return JNI_FALSE;
        }
        s_devs[0] = npu_dev;
        s_devs[1] = nullptr;
        mparams.devices = s_devs;
        mparams.n_gpu_layers = 99;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    } else {
        ggml_backend_dev_t cpu_dev = find_cpu_device();
        if (cpu_dev) {
            s_devs[0] = cpu_dev;
            s_devs[1] = nullptr;
            mparams.devices = s_devs;
        }
        mparams.n_gpu_layers = 0;
    }

    LOGI("Loading VLM model: %s (llm=%s, vit=%s, backends=[%s])",
         model_path.c_str(),
         g_use_npu ? "HTP0" : "CPU",
         g_use_vit_npu ? "HTP0" : "CPU",
         g_backend_summary.c_str());

    try {
        g_model = llama_model_load_from_file(model_path.c_str(), mparams);
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> l(g_log_mutex);
        append_bounded(g_last_errors, std::string("model load exception: ") + e.what(), 6, 180);
        LOGE("Exception loading model: %s", e.what());
        g_model = nullptr;
    }
    if (!g_model) {
        LOGE("Failed to load llama model: %s", get_last_error().c_str());
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = nCtx > 512 ? nCtx : 2048;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.flash_attn_type = g_use_npu ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.n_threads = g_n_threads;
    cparams.n_threads_batch = g_n_threads;

    try {
        g_ctx = llama_init_from_model(g_model, cparams);
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> l(g_log_mutex);
        append_bounded(g_last_errors, std::string("ctx init exception: ") + e.what(), 6, 180);
        LOGE("Exception creating context: %s", e.what());
        g_ctx = nullptr;
    }
    if (!g_ctx) {
        LOGE("Failed to create llama context: %s", get_last_error().c_str());
        release_locked();
        return JNI_FALSE;
    }

    mtmd_context_params mtmd_params = mtmd_context_params_default();
    // ViT runs on HTP0 when NPU+V is selected (requires #31104 F32/BF16 untiled fix in htp-repack.h)
    mtmd_params.use_gpu = g_use_vit_npu;
    mtmd_params.device = g_use_vit_npu ? npu_dev : nullptr;
    mtmd_params.flash_attn_type = g_use_vit_npu ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mtmd_params.print_timings = false;
    mtmd_params.n_threads = g_n_threads;
    mtmd_params.warmup = false;
    mtmd_params.image_max_tokens = (imageMaxTokens >= 128 && imageMaxTokens <= 512) ? imageMaxTokens : 256;

    LOGI("Loading mmproj: %s (vit_npu=%d, llm_npu=%d, max_img_tok=%d)",
         mmproj_path.c_str(), g_use_vit_npu ? 1 : 0, g_use_npu ? 1 : 0, mtmd_params.image_max_tokens);
    try {
        g_mtmd = mtmd_init_from_file(mmproj_path.c_str(), g_model, mtmd_params);
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> l(g_log_mutex);
        append_bounded(g_last_errors, std::string("mmproj init exception: ") + e.what(), 6, 180);
        LOGE("Exception loading mmproj: %s", e.what());
        g_mtmd = nullptr;
    }
    if (!g_mtmd) {
        LOGE("Failed to load mmproj: %s", get_last_error().c_str());
        release_locked();
        return JNI_FALSE;
    }

    LOGI("VLM initialized (llm=%s, vit=%s, threads=%d, ctx=%d)",
         g_use_npu ? "HTP0" : "CPU", g_use_vit_npu ? "HTP0" : "CPU", g_n_threads, (int) cparams.n_ctx);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeWarmPrefix(
        JNIEnv * env,
        jobject /* thiz */,
        jstring jPrefix) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_ctx) {
        return env->NewStringUTF("not loaded");
    }
    const std::string prefix = jstring_to_std(env, jPrefix);
    long ms = 0;
    bool ok = false;
    try {
        ok = build_prefix_cache_locked(prefix, 512, &ms);
    } catch (const std::exception & e) {
        LOGE("prefix warm exception: %s", e.what());
        ok = false;
    }
    if (!ok) {
        return env->NewStringUTF("prefix warm skipped");
    }
    std::string msg = std::to_string((int) g_prefix_n_past) + " tok, " +
                      std::to_string(g_prefix_state.size() / 1024) + " KB in " +
                      std::to_string(ms) + "ms";
    return env->NewStringUTF(msg.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeQuery(
        JNIEnv * env,
        jobject /* thiz */,
        jstring jImagePath,
        jstring jPrefix,
        jstring jSuffix,
        jint maxTokens) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_ctx || !g_mtmd) {
        return env->NewStringUTF("{\"error\":\"VLM not loaded\"}");
    }
    clear_last_error();

    const std::string image_path = jstring_to_std(env, jImagePath);
    const std::string prefix_raw = jstring_to_std(env, jPrefix);
    const std::string suffix_raw = jstring_to_std(env, jSuffix);
    const int32_t n_batch = 512;

    const auto t_start = std::chrono::steady_clock::now();

    // 1. Restore cached system-prompt prefix (hybrid KV + Gated DeltaNet recurrent state)
    int prefix_hit = 0;
    llama_pos n_past = 0;
    bool use_prefix = false;
    if (!prefix_raw.empty()) {
        if (g_prefix_valid && g_prefix_text == prefix_raw && !g_prefix_state.empty()) {
            llama_memory_clear(llama_get_memory(g_ctx), true);
            size_t restored = llama_state_seq_set_data(g_ctx, g_prefix_state.data(), g_prefix_state.size(), 0);
            if (restored > 0) {
                n_past = g_prefix_n_past;
                prefix_hit = 1;
                use_prefix = true;
            }
        }
        if (!use_prefix) {
            long warm_ms = 0;
            if (build_prefix_cache_locked(prefix_raw, n_batch, &warm_ms)) {
                n_past = g_prefix_n_past;
                use_prefix = true;
                prefix_hit = 0;
            }
        }
    }
    if (!use_prefix) {
        llama_memory_clear(llama_get_memory(g_ctx), true);
    }
    const auto t_prefix_done = std::chrono::steady_clock::now();
    const long pfx_restore_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_prefix_done - t_start).count();
    long llm_pp_ms = 0;
    long vit_ms = 0;

    // 2. Decode screenshot & tokenize suffix (or full prompt if prefix failed)
    const auto t_img0 = std::chrono::steady_clock::now();
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper bmp_wrap = mtmd_helper_bitmap_init_from_file(
        g_mtmd, image_path.c_str(), false, opt
    );
    if (!bmp_wrap.bitmap) {
        std::string msg = "{\"error\":\"Failed to decode screenshot: " + get_last_error() + "\"}";
        return env->NewStringUTF(msg.c_str());
    }

    const char * marker = mtmd_default_marker();
    std::string prompt_to_tok = use_prefix ? suffix_raw : (prefix_raw + suffix_raw);
    if (prompt_to_tok.find(marker) == std::string::npos) {
        prompt_to_tok = std::string(marker) + "\n" + prompt_to_tok;
    }

    mtmd_input_text text_in{};
    text_in.text = prompt_to_tok.c_str();
    text_in.text_len = prompt_to_tok.size();
    text_in.add_special = !use_prefix;
    text_in.parse_special = true;

    const mtmd_bitmap * bitmaps[1] = { bmp_wrap.bitmap };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    int32_t tok_res = mtmd_tokenize(g_mtmd, chunks, &text_in, bitmaps, 1);
    mtmd_bitmap_free(bmp_wrap.bitmap);
    vit_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_img0
    ).count();

    if (tok_res != 0) {
        mtmd_input_chunks_free(chunks);
        std::string msg = "{\"error\":\"mtmd_tokenize rc=" + std::to_string(tok_res) + ": " + get_last_error() + "\"}";
        return env->NewStringUTF(msg.c_str());
    }

    // 3. Evaluate chunks manually so ViT encode (CPU) and LLM prefill (NPU/CPU) are timed separately
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    const size_t n_suffix_tok = mtmd_helper_get_n_tokens(chunks);
    size_t n_img_tok = 0;
    int32_t eval_res = 0;

    try {
        for (size_t i = 0; i < n_chunks; ++i) {
            const bool logits_last = (i == n_chunks - 1);
            const auto * chunk = mtmd_input_chunks_get(chunks, i);
            const auto ctype = mtmd_input_chunk_get_type(chunk);

            if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                const auto tl0 = std::chrono::steady_clock::now();
                eval_res = mtmd_helper_eval_chunk_single(
                    g_mtmd, g_ctx, chunk, n_past, 0, n_batch, logits_last, &n_past
                );
                llm_pp_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - tl0
                ).count();
            } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                n_img_tok += mtmd_input_chunk_get_n_tokens(chunk);
                const auto tv0 = std::chrono::steady_clock::now();
                eval_res = mtmd_encode_chunk(g_mtmd, chunk);
                vit_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - tv0
                ).count();
                if (eval_res != 0) break;

                const auto tl0 = std::chrono::steady_clock::now();
                float * embd = mtmd_get_output_embd(g_mtmd);
                eval_res = mtmd_helper_decode_image_chunk(
                    g_mtmd, g_ctx, chunk, embd, n_past, 0, n_batch, &n_past, nullptr, nullptr
                );
                llm_pp_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - tl0
                ).count();
            }
            if (eval_res != 0) break;
        }
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> l(g_log_mutex);
        append_bounded(g_last_errors, std::string("eval exception: ") + e.what(), 6, 180);
        eval_res = -1;
    }
    mtmd_input_chunks_free(chunks);

    if (eval_res != 0) {
        std::string msg = "{\"error\":\"eval rc=" + std::to_string(eval_res) +
                          " tok=" + std::to_string(n_suffix_tok) + ": " + get_last_error() + "\"}";
        LOGE("%s", msg.c_str());
        return env->NewStringUTF(msg.c_str());
    }

    const auto t_prefill_end = std::chrono::steady_clock::now();

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    std::string generated;
    int n_gen = 0;
    const int limit = maxTokens > 16 ? maxTokens : 192;

    for (int i = 0; i < limit; ++i) {
        llama_token tok = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        char buf[256];
        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (n > 0) {
            generated.append(buf, n);
        }
        llama_batch batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(g_ctx, batch) != 0) {
            break;
        }
        n_gen++;
    }

    const auto t_end = std::chrono::steady_clock::now();
    const long decode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_prefill_end).count();
    const double decode_sec = std::chrono::duration<double>(t_end - t_prefill_end).count();
    const double tps = decode_sec > 0.001 ? n_gen / decode_sec : 0.0;
    const int prefix_tok = use_prefix ? (int) g_prefix_n_past : 0;
    const size_t prefix_kb = use_prefix ? (g_prefix_state.size() / 1024) : 0;

    llama_sampler_free(smpl);
    LOGI("[%s%s] pfx_ms=%ld vit=%ldms llm_pp=%ldms decode=%ldms tok=%d (%.1f tok/s) img=%zu pfx=%s(%dt/%zuKB)",
         g_use_npu ? "NPU" : "CPU", g_use_vit_npu ? "+V" : "",
         pfx_restore_ms, vit_ms, llm_pp_ms, decode_ms, n_gen, tps,
         n_img_tok, prefix_hit ? "HIT" : "MISS", prefix_tok, prefix_kb);

    // Format: __META__:pfx_restore_ms,vit_ms,llm_pp_ms,decode_ms,n_gen,tps,n_suffix_tok,n_img_tok,prefix_hit,prefix_tok,prefix_kb
    std::string out = "__META__:" + std::to_string(pfx_restore_ms) + "," +
                      std::to_string(vit_ms) + "," +
                      std::to_string(llm_pp_ms) + "," +
                      std::to_string(decode_ms) + "," +
                      std::to_string(n_gen) + "," +
                      std::to_string(tps) + "," +
                      std::to_string(n_suffix_tok) + "," +
                      std::to_string(n_img_tok) + "," +
                      std::to_string(prefix_hit) + "," +
                      std::to_string(prefix_tok) + "," +
                      std::to_string(prefix_kb) + "\n" + generated;
    return env->NewStringUTF(out.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeRelease(
        JNIEnv * /* env */,
        jobject /* thiz */) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_locked();
}

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1) & ~(align - 1);
}

bool read_exact(FILE * f, void * dst, size_t n) {
    return n == 0 || fread(dst, 1, n, f) == n;
}

bool write_exact(FILE * f, const void * src, size_t n) {
    return n == 0 || fwrite(src, 1, n, f) == n;
}

bool write_zeros(FILE * f, uint64_t n) {
    static const uint8_t z[4096] = {};
    while (n > 0) {
        size_t chunk = n > sizeof(z) ? sizeof(z) : (size_t) n;
        if (!write_exact(f, z, chunk)) return false;
        n -= chunk;
    }
    return true;
}

bool read_and_append(FILE * f, std::vector<uint8_t> & buf, size_t n) {
    if (n == 0) return true;
    size_t old = buf.size();
    buf.resize(old + n);
    return fread(buf.data() + old, 1, n, f) == n;
}

size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

bool copy_gguf_value(FILE * f, std::vector<uint8_t> & kv, uint32_t vt, bool is_align_key, uint64_t & alignment) {
    if (vt == 8) {
        uint64_t len = 0;
        if (!read_and_append(f, kv, sizeof(len))) return false;
        memcpy(&len, kv.data() + kv.size() - sizeof(len), sizeof(len));
        if (len > 64ULL * 1024 * 1024) return false;
        return read_and_append(f, kv, (size_t) len);
    } else if (vt == 9) {
        uint32_t et = 0;
        uint64_t len = 0;
        if (!read_and_append(f, kv, 12)) return false;
        memcpy(&et, kv.data() + kv.size() - 12, 4);
        memcpy(&len, kv.data() + kv.size() - 8, 8);
        if (et == 8) {
            for (uint64_t i = 0; i < len; ++i) {
                if (!copy_gguf_value(f, kv, 8, false, alignment)) return false;
            }
            return true;
        }
        size_t esz = gguf_scalar_size(et);
        if (esz == 0) return false;
        return read_and_append(f, kv, (size_t) (len * esz));
    } else {
        size_t sz = gguf_scalar_size(vt);
        if (sz == 0) return false;
        if (!read_and_append(f, kv, sz)) return false;
        if (is_align_key && vt == 4) {
            uint32_t a = 32;
            memcpy(&a, kv.data() + kv.size() - 4, 4);
            if (a >= 1 && (a & (a - 1)) == 0) alignment = a;
        }
        return true;
    }
}

struct QuantTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t src_type = 0;
    uint32_t dst_type = 0;
    uint64_t src_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t n_elems = 1;
    uint64_t src_bytes = 0;
    uint64_t dst_bytes = 0;
    bool convert = false;
};

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_litedive_agent_vlm_VlmEngine_nativeQuantizeMmprojQ40(
        JNIEnv * env,
        jobject /* thiz */,
        jstring jSrcPath,
        jstring jDstPath) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const std::string src_path = jstring_to_std(env, jSrcPath);
    const std::string dst_path = jstring_to_std(env, jDstPath);
    const std::string tmp_path = dst_path + ".tmp";
    const auto t0 = std::chrono::steady_clock::now();

    FILE * fin = fopen(src_path.c_str(), "rb");
    if (!fin) return env->NewStringUTF("ERR: failed to open source mmproj");

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_exact(fin, magic, 4) || memcmp(magic, "GGUF", 4) != 0 ||
        !read_exact(fin, &version, 4) || version != 3 ||
        !read_exact(fin, &n_tensors, 8) || !read_exact(fin, &n_kv, 8)) {
        fclose(fin);
        return env->NewStringUTF("ERR: invalid GGUF v3 header");
    }

    uint64_t alignment = 32;
    std::vector<uint8_t> kv_bytes;
    kv_bytes.reserve(64 * 1024);
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint64_t klen = 0;
        if (!read_and_append(fin, kv_bytes, 8)) {
            fclose(fin);
            return env->NewStringUTF("ERR: truncated KV key len");
        }
        memcpy(&klen, kv_bytes.data() + kv_bytes.size() - 8, 8);
        size_t key_start = kv_bytes.size();
        if (klen > 4096 || !read_and_append(fin, kv_bytes, (size_t) klen)) {
            fclose(fin);
            return env->NewStringUTF("ERR: truncated KV key");
        }
        bool is_align = (klen == 17 && memcmp(kv_bytes.data() + key_start, "general.alignment", 17) == 0);
        uint32_t vt = 0;
        if (!read_and_append(fin, kv_bytes, 4)) {
            fclose(fin);
            return env->NewStringUTF("ERR: truncated KV type");
        }
        memcpy(&vt, kv_bytes.data() + kv_bytes.size() - 4, 4);
        if (!copy_gguf_value(fin, kv_bytes, vt, is_align, alignment)) {
            fclose(fin);
            return env->NewStringUTF("ERR: failed to parse KV value");
        }
    }

    const auto * q80 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto * q40 = ggml_get_type_traits(GGML_TYPE_Q4_0);
    if (!q80 || !q40 || !q80->to_float || !q40->from_float_ref) {
        fclose(fin);
        return env->NewStringUTF("ERR: missing ggml Q8_0/Q4_0 type traits");
    }

    std::vector<QuantTensorInfo> tensors(n_tensors);
    uint64_t dst_cursor = 0;
    int converted_count = 0;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto & t = tensors[i];
        uint64_t nlen = 0;
        if (!read_exact(fin, &nlen, 8) || nlen > 4096) {
            fclose(fin);
            return env->NewStringUTF("ERR: invalid tensor name length");
        }
        t.name.resize((size_t) nlen);
        uint32_t nd = 0;
        if (!read_exact(fin, t.name.data(), (size_t) nlen) || !read_exact(fin, &nd, 4) || nd == 0 || nd > 4) {
            fclose(fin);
            return env->NewStringUTF("ERR: invalid tensor dims");
        }
        t.dims.resize(nd);
        t.n_elems = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_exact(fin, &t.dims[d], 8)) {
                fclose(fin);
                return env->NewStringUTF("ERR: truncated tensor dim");
            }
            t.n_elems *= t.dims[d];
        }
        if (!read_exact(fin, &t.src_type, 4) || !read_exact(fin, &t.src_offset, 8)) {
            fclose(fin);
            return env->NewStringUTF("ERR: truncated tensor type/offset");
        }
        const auto * st = ggml_get_type_traits((enum ggml_type) t.src_type);
        if (!st || st->blck_size <= 0) {
            fclose(fin);
            return env->NewStringUTF("ERR: unsupported tensor type");
        }
        t.src_bytes = (t.n_elems / (uint64_t) st->blck_size) * (uint64_t) st->type_size;

        if (t.src_type == (uint32_t) GGML_TYPE_Q8_0 && nd == 2 &&
            (t.dims[0] % 32 == 0) && (t.n_elems % 32 == 0)) {
            t.convert = true;
            t.dst_type = (uint32_t) GGML_TYPE_Q4_0;
            t.dst_bytes = (t.n_elems / 32ULL) * (uint64_t) q40->type_size;
            converted_count++;
        } else {
            t.convert = false;
            t.dst_type = t.src_type;
            t.dst_bytes = t.src_bytes;
        }
        dst_cursor = align_up_u64(dst_cursor, alignment);
        t.dst_offset = dst_cursor;
        dst_cursor += t.dst_bytes;
    }

    const int64_t pos_after_hdr = ftello(fin);
    if (pos_after_hdr < 0) {
        fclose(fin);
        return env->NewStringUTF("ERR: ftello failed");
    }
    const uint64_t src_data_start = align_up_u64((uint64_t) pos_after_hdr, alignment);

    FILE * fout = fopen(tmp_path.c_str(), "wb");
    if (!fout) {
        fclose(fin);
        return env->NewStringUTF("ERR: failed to open output tmp file");
    }

    bool ok = write_exact(fout, magic, 4) &&
              write_exact(fout, &version, 4) &&
              write_exact(fout, &n_tensors, 8) &&
              write_exact(fout, &n_kv, 8) &&
              write_exact(fout, kv_bytes.data(), kv_bytes.size());

    for (const auto & t : tensors) {
        if (!ok) break;
        uint64_t nlen = t.name.size();
        uint32_t nd = (uint32_t) t.dims.size();
        ok = write_exact(fout, &nlen, 8) &&
             write_exact(fout, t.name.data(), (size_t) nlen) &&
             write_exact(fout, &nd, 4) &&
             write_exact(fout, t.dims.data(), nd * 8) &&
             write_exact(fout, &t.dst_type, 4) &&
             write_exact(fout, &t.dst_offset, 8);
    }

    const int64_t out_after_hdr = ftello(fout);
    if (!ok || out_after_hdr < 0) {
        fclose(fin);
        fclose(fout);
        remove(tmp_path.c_str());
        return env->NewStringUTF("ERR: failed writing GGUF header");
    }
    const uint64_t dst_data_start = align_up_u64((uint64_t) out_after_hdr, alignment);
    ok = write_zeros(fout, dst_data_start - (uint64_t) out_after_hdr);

    // Stream buffers (< 1 MB total RAM)
    constexpr size_t kChunkBlocks = 1024;
    std::vector<uint8_t> in_q8(kChunkBlocks * q80->type_size);
    std::vector<float> fbuf(kChunkBlocks * 32);
    std::vector<uint8_t> out_q4(kChunkBlocks * q40->type_size);
    std::vector<uint8_t> raw_buf(256 * 1024);

    for (const auto & t : tensors) {
        if (!ok) break;
        if (fseeko(fin, (off_t) (src_data_start + t.src_offset), SEEK_SET) != 0) {
            ok = false;
            break;
        }
        const int64_t cur_out = ftello(fout);
        const uint64_t target_out = dst_data_start + t.dst_offset;
        if (cur_out < 0 || (uint64_t) cur_out > target_out || !write_zeros(fout, target_out - (uint64_t) cur_out)) {
            ok = false;
            break;
        }
        if (t.convert) {
            uint64_t rem_blocks = t.n_elems / 32ULL;
            while (rem_blocks > 0) {
                size_t nb = rem_blocks > kChunkBlocks ? kChunkBlocks : (size_t) rem_blocks;
                size_t n_el = nb * 32;
                if (!read_exact(fin, in_q8.data(), nb * q80->type_size)) {
                    ok = false;
                    break;
                }
                q80->to_float(in_q8.data(), fbuf.data(), (int64_t) n_el);
                q40->from_float_ref(fbuf.data(), out_q4.data(), (int64_t) n_el);
                if (!write_exact(fout, out_q4.data(), nb * q40->type_size)) {
                    ok = false;
                    break;
                }
                rem_blocks -= nb;
            }
        } else {
            uint64_t rem = t.src_bytes;
            while (rem > 0) {
                size_t chunk = rem > raw_buf.size() ? raw_buf.size() : (size_t) rem;
                if (!read_exact(fin, raw_buf.data(), chunk) || !write_exact(fout, raw_buf.data(), chunk)) {
                    ok = false;
                    break;
                }
                rem -= chunk;
            }
        }
    }

    const int64_t out_total_bytes = ok ? ftello(fout) : -1;
    const bool io_err = ferror(fin) || ferror(fout);
    fclose(fin);
    fclose(fout);

    if (!ok || io_err || out_total_bytes <= 0) {
        remove(tmp_path.c_str());
        return env->NewStringUTF("ERR: stream error while converting mmproj");
    }
    if (rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        remove(tmp_path.c_str());
        return env->NewStringUTF("ERR: failed to finalize mmproj-Q4_0.gguf");
    }

    const long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0
    ).count();
    std::string msg = "OK: " + std::to_string(converted_count) + " Q8_0->Q4_0 tensors, " +
                      std::to_string(out_total_bytes / (1024 * 1024)) + " MB in " +
                      std::to_string(ms) + "ms";
    LOGI("mmproj quantize: %s", msg.c_str());
    return env->NewStringUTF(msg.c_str());
}
