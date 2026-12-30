package com.litedive.agent.vlm

import android.content.Context
import android.graphics.Bitmap
import com.litedive.agent.accessibility.AgentAccessibilityService
import com.litedive.agent.perf.PerfMonitor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class VlmBackend(val id: String, val label: String, val useNpu: Boolean, val useVitNpu: Boolean) {
    CPU("cpu", "CPU", false, false),
    NPU("npu", "NPU", true, false),
    NPU_VIT("npu_vit", "NPU+V", true, true)
}

enum class VlmModelSpec(
    val id: String,
    val shortName: String,
    val displayName: String,
    val isQ40: Boolean,
    val approxSizeMb: Int,
    val modelUrl: String,
    val mmprojUrl: String,
    val modelFile: String,
    val mmprojFile: String
) {
    SICO_0_8B_Q4_0(
        id = "sico-0.8b-q4_0",
        shortName = "0.8B Q4_0",
        displayName = "Sico-GUI-0.8B (Q4_0)",
        isQ40 = true,
        approxSizeMb = 601,
        modelUrl = "https://huggingface.co/bartowski/Sico-GUI-0.8B-GGUF/resolve/main/Sico-GUI-0.8B-Q4_0.gguf",
        mmprojUrl = "https://huggingface.co/Xylolabs/Sico-GUI-0.8B-GGUF/resolve/main/mmproj-Q8_0.gguf",
        modelFile = "Sico-GUI-0.8B-Q4_0.gguf",
        mmprojFile = "mmproj-Q8_0.gguf"
    ),
    SICO_2B_Q4_0(
        id = "sico-2b-q4_0",
        shortName = "2B Q4_0",
        displayName = "Sico-GUI-2B (Q4_0)",
        isQ40 = true,
        approxSizeMb = 1527,
        modelUrl = "https://huggingface.co/prithivMLmods/microsoft-Sico-GUI-2B-GGUF/resolve/main/microsoft-Sico-GUI-2B.Q4_0.gguf",
        mmprojUrl = "https://huggingface.co/Xylolabs/Sico-GUI-2B-GGUF/resolve/main/mmproj-Q8_0.gguf",
        modelFile = "microsoft-Sico-GUI-2B.Q4_0.gguf",
        mmprojFile = "mmproj-Q8_0.gguf"
    ),
    SICO_0_8B(
        id = "sico-0.8b",
        shortName = "0.8B Q4_K",
        displayName = "Sico-GUI-0.8B (Q4_K_M)",
        isQ40 = false,
        approxSizeMb = 621,
        modelUrl = "https://huggingface.co/bartowski/Sico-GUI-0.8B-GGUF/resolve/main/Sico-GUI-0.8B-Q4_K_M.gguf",
        mmprojUrl = "https://huggingface.co/Xylolabs/Sico-GUI-0.8B-GGUF/resolve/main/mmproj-Q8_0.gguf",
        modelFile = "Sico-GUI-0.8B-Q4_K_M.gguf",
        mmprojFile = "mmproj-Q8_0.gguf"
    ),
    SICO_2B(
        id = "sico-2b",
        shortName = "2B Q4_K",
        displayName = "Sico-GUI-2B (Q4_K_M)",
        isQ40 = false,
        approxSizeMb = 1596,
        modelUrl = "https://huggingface.co/Xylolabs/Sico-GUI-2B-GGUF/resolve/main/Sico-GUI-2B-Q4_K_M.gguf",
        mmprojUrl = "https://huggingface.co/Xylolabs/Sico-GUI-2B-GGUF/resolve/main/mmproj-Q8_0.gguf",
        modelFile = "Sico-GUI-2B-Q4_K_M.gguf",
        mmprojFile = "mmproj-Q8_0.gguf"
    )
}

enum class VlmState {
    IDLE,
    DOWNLOADING,
    LOADING,
    THINKING
}

data class VlmAction(
    val type: String,
    val xNorm: Int? = null,
    val yNorm: Int? = null,
    val text: String? = null,
    val direction: String? = null,
    val raw: String = ""
)

data class VlmQueryMetrics(
    val backend: VlmBackend,
    val loadMs: Long,
    val pfxRestoreMs: Long,
    val vitMs: Long,
    val llmPrefillMs: Long,
    val prefillMs: Long,
    val decodeMs: Long,
    val totalMs: Long,
    val generatedTokens: Int,
    val suffixTokens: Int,
    val imageTokens: Int,
    val prefixHit: Boolean,
    val prefixTokens: Int,
    val prefixKb: Int,
    val tokPerSec: Float,
    val rawText: String,
    val action: VlmAction
)

/**
 * Local multimodal GUI fallback powered by llama.cpp (karusrus Hexagon v73 int-HMX fork) + mtmd.
 * Supports CPU, Hybrid NPU (ViT CPU + LLM HTP0), and Full NPU (ViT + LLM on HTP0 with #31104 fix).
 */
class VlmEngine(private val context: Context) {

    private var loadedModelId: String? = null
    private var loadedBackend: VlmBackend? = null
    private var loadedImgMaxTok: Int = 256
    private var loadedMmprojQ40: Boolean = false
    private var lastLoadMs: Long = 0L
    private var nativeLibLoaded = false
    private val queryMutex = Mutex()

    private external fun nativeConfigureEnv(nativeLibDir: String)

    private external fun nativeInit(
        modelPath: String,
        mmprojPath: String,
        nThreads: Int,
        nCtx: Int,
        imageMaxTokens: Int,
        useNpu: Boolean,
        useVitNpu: Boolean
    ): Boolean

    private external fun nativeQuantizeMmprojQ40(srcPath: String, dstPath: String): String
    private external fun nativeWarmPrefix(prefix: String): String

    private external fun nativeQuery(
        imagePath: String,
        prefix: String,
        suffix: String,
        maxTokens: Int
    ): String

    private external fun nativeRelease()
    private external fun nativeGetLastError(): String
    private external fun nativeGetHexInfo(): String
    private external fun nativeGetBackends(): String

    private fun ensureNativeLoaded(): Boolean {
        if (nativeLibLoaded) return true
        return try {
            System.loadLibrary("litedive_vlm")
            val libDir = context.applicationInfo.nativeLibraryDir.orEmpty()
            if (libDir.isNotEmpty()) {
                nativeConfigureEnv(libDir)
            }
            nativeLibLoaded = true
            true
        } catch (e: Throwable) {
            AgentAccessibilityService.appendLog("[VLM ERR] Native lib load failed: ${e.message}")
            false
        }
    }

    fun selectedModel(): VlmModelSpec {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_MODEL, VlmModelSpec.SICO_0_8B_Q4_0.id)
        return VlmModelSpec.values().firstOrNull { it.id == saved } ?: VlmModelSpec.SICO_0_8B_Q4_0
    }

    fun setSelectedModel(spec: VlmModelSpec) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_MODEL, spec.id).apply()
        if (loadedModelId != null && loadedModelId != spec.id) release()
    }

    fun selectedBackend(): VlmBackend {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_BACKEND, VlmBackend.NPU_VIT.id)
        val backend = VlmBackend.values().firstOrNull { it.id == saved } ?: VlmBackend.NPU_VIT
        PerfMonitor.setVlmBackend(backend.label)
        return backend
    }

    fun setSelectedBackend(backend: VlmBackend) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_BACKEND, backend.id).apply()
        PerfMonitor.setVlmBackend(backend.label)
        if (loadedBackend != null && loadedBackend != backend) release()
    }

    fun imageMaxTokens(): Int {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return prefs.getInt(KEY_IMG_TOK, 256).coerceIn(128, 512)
    }

    fun setImageMaxTokens(maxTok: Int) {
        val clamped = maxTok.coerceIn(128, 512)
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit().putInt(KEY_IMG_TOK, clamped).apply()
        if (loadedModelId != null && loadedImgMaxTok != clamped) release()
    }

    fun useMmprojQ40(): Boolean {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return prefs.getBoolean(KEY_MM_Q40, false)
    }

    fun setUseMmprojQ40(enabled: Boolean) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit().putBoolean(KEY_MM_Q40, enabled).apply()
        if (loadedModelId != null && loadedMmprojQ40 != enabled) release()
    }

    fun modelDir(spec: VlmModelSpec = selectedModel()): File {
        return File(context.filesDir, "vlm/${spec.id}")
    }

    fun mmprojQ40File(spec: VlmModelSpec = selectedModel()): File {
        return File(modelDir(spec), "mmproj-Q4_0.gguf")
    }

    suspend fun ensureMmprojQ40(spec: VlmModelSpec = selectedModel()): File? = withContext(Dispatchers.IO) {
        val src = File(modelDir(spec), spec.mmprojFile)
        val dst = mmprojQ40File(spec)
        if (dst.exists() && dst.length() > 10_000_000L) return@withContext dst
        if (!src.exists() || src.length() < 20_000_000L) {
            AgentAccessibilityService.appendLog("[VLM ERR] Download ${spec.shortName} first to build mmproj-Q4_0")
            return@withContext null
        }
        if (!ensureNativeLoaded()) return@withContext null
        AgentAccessibilityService.appendLog("[VLM] Converting ${spec.shortName} mmproj Q8_0 → Q4_0 on-device…")
        val res = runCatching { nativeQuantizeMmprojQ40(src.absolutePath, dst.absolutePath) }
            .getOrElse { "ERR: ${it.message}" }
        return@withContext if (res.startsWith("OK:")) {
            AgentAccessibilityService.appendLog("[VLM] mmproj-Q4_0 ready ($res)")
            dst
        } else {
            AgentAccessibilityService.appendLog("[VLM ERR] mmproj Q4_0 convert failed: $res")
            dst.delete()
            null
        }
    }

    fun isModelReady(spec: VlmModelSpec = selectedModel()): Boolean {
        val dir = modelDir(spec)
        val m = File(dir, spec.modelFile)
        val p = File(dir, spec.mmprojFile)
        return m.exists() && m.length() > 50_000_000L && p.exists() && p.length() > 20_000_000L
    }

    suspend fun downloadModel(
        spec: VlmModelSpec = selectedModel(),
        onProgress: (String) -> Unit
    ): Boolean = withContext(Dispatchers.IO) {
        _state.value = VlmState.DOWNLOADING
        val dir = modelDir(spec)
        dir.mkdirs()

        val files = listOf(
            spec.modelFile to spec.modelUrl,
            spec.mmprojFile to spec.mmprojUrl
        )
        try {
            for ((idx, pair) in files.withIndex()) {
                val (name, urlStr) = pair
                val target = File(dir, name)
                if (target.exists() && target.length() > 20_000_000L) continue

                onProgress("Downloading ${idx + 1}/2: $name")
                val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                    connectTimeout = 20_000
                    readTimeout = 60_000
                    instanceFollowRedirects = true
                }
                if (conn.responseCode !in 200..299) {
                    throw IllegalStateException("HTTP ${conn.responseCode} for $name")
                }

                val total = conn.contentLengthLong.coerceAtLeast(1L)
                var copied = 0L
                var lastPct = -1
                val tmp = File(dir, "$name.tmp")
                conn.inputStream.use { input ->
                    FileOutputStream(tmp).use { output ->
                        val buf = ByteArray(128 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                            copied += n
                            val pct = ((copied * 100L) / total).toInt()
                            if (pct != lastPct && pct % 5 == 0) {
                                lastPct = pct
                                onProgress("${spec.shortName} ${idx + 1}/2: $pct%")
                            }
                        }
                    }
                }
                if (target.exists()) target.delete()
                tmp.renameTo(target)
                conn.disconnect()
            }
            onProgress("${spec.displayName} ready")
            AgentAccessibilityService.appendLog("[VLM] Downloaded ${spec.displayName}")
            true
        } catch (e: Exception) {
            onProgress("VLM download failed: ${e.message}")
            AgentAccessibilityService.appendLog("[VLM ERR] Download failed: ${e.message}")
            false
        } finally {
            _state.value = VlmState.IDLE
        }
    }

    suspend fun ensureLoaded(
        spec: VlmModelSpec = selectedModel(),
        backend: VlmBackend = selectedBackend()
    ): Boolean = withContext(Dispatchers.Default) {
        val wantImgTok = imageMaxTokens()
        val wantQ40 = useMmprojQ40()
        if (loadedModelId == spec.id && loadedBackend == backend && loadedImgMaxTok == wantImgTok && loadedMmprojQ40 == wantQ40) {
            return@withContext true
        }
        if (!isModelReady(spec)) return@withContext false
        if (!ensureNativeLoaded()) return@withContext false

        _state.value = VlmState.LOADING
        PerfMonitor.setVlmBackend(backend.label)
        val startNs = System.nanoTime()
        return@withContext try {
            val dir = modelDir(spec)
            var mmFile = File(dir, spec.mmprojFile)
            var actualQ40 = false
            if (wantQ40) {
                val q40 = ensureMmprojQ40(spec)
                if (q40 != null) {
                    mmFile = q40
                    actualQ40 = true
                }
            }
            val backends = runCatching { nativeGetBackends() }.getOrDefault("?")
            val ok = nativeInit(
                File(dir, spec.modelFile).absolutePath,
                mmFile.absolutePath,
                4,
                2048,
                wantImgTok,
                backend.useNpu,
                backend.useVitNpu
            )
            val ms = (System.nanoTime() - startNs) / 1_000_000L
            val hexInfo = runCatching { nativeGetHexInfo() }.getOrDefault("")
            if (ok) {
                loadedModelId = spec.id
                loadedBackend = backend
                loadedImgMaxTok = wantImgTok
                loadedMmprojQ40 = wantQ40
                lastLoadMs = ms
                val warmInfo = runCatching { nativeWarmPrefix(buildSicoPrefix()) }.getOrDefault("")
                val warmHexInfo = runCatching { nativeGetHexInfo() }.getOrDefault("")
                val allHex = listOf(hexInfo, warmHexInfo).filter { it.isNotBlank() }.joinToString("\n")
                val mmTag = if (actualQ40) "Q4_0" else "Q8_0"
                AgentAccessibilityService.appendLog(
                    buildString {
                        append("[VLM] Loaded ${spec.displayName} on ${backend.label} in ${ms}ms (mm=$mmTag, img=$wantImgTok, devs=$backends)")
                        if (warmInfo.isNotBlank()) append("\n[VLM] Prefix cache: $warmInfo")
                        if (backend.useNpu && !spec.isQ40) {
                            append("\n[VLM TIP] Switch to Q4_0 for Hexagon integer-HMX prefill speedup.")
                        }
                        if (allHex.isNotBlank()) append("\n$allHex")
                    }
                )
            } else {
                loadedModelId = null
                loadedBackend = null
                val err = runCatching { nativeGetLastError() }.getOrDefault("")
                AgentAccessibilityService.appendLog(
                    buildString {
                        append("[VLM ERR] nativeInit failed on ${backend.label} (devs=$backends): $err")
                        if (hexInfo.isNotBlank()) append("\n$hexInfo")
                    }
                )
            }
            ok
        } finally {
            if (_state.value == VlmState.LOADING) _state.value = VlmState.IDLE
        }
    }

    suspend fun analyzeScreenshot(bitmap: Bitmap, userTask: String): VlmAction? {
        return queryWithMetrics(bitmap, userTask, selectedModel(), selectedBackend(), 192)?.action
    }

    suspend fun queryWithMetrics(
        bitmap: Bitmap,
        userTask: String,
        spec: VlmModelSpec = selectedModel(),
        backend: VlmBackend = selectedBackend(),
        maxTokens: Int = 128
    ): VlmQueryMetrics? = withContext(Dispatchers.IO) {
        queryMutex.withLock {
            if (!ensureLoaded(spec, backend)) {
                AgentAccessibilityService.appendLog("[VLM] ${spec.displayName} (${backend.label}) not ready")
                return@withLock null
            }

            _state.value = VlmState.THINKING
            val startNs = System.nanoTime()
            val imgFile = File.createTempFile("vlm_shot_", ".jpg", context.cacheDir)
            try {
                FileOutputStream(imgFile).use { out ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 82, out)
                }
                val rawOut = nativeQuery(
                    imgFile.absolutePath,
                    buildSicoPrefix(),
                    buildSicoSuffix(userTask),
                    maxTokens
                )
                val wallMs = (System.nanoTime() - startNs) / 1_000_000L

                val parsed = parseNativeOutput(rawOut, wallMs)
                val prefillMs = parsed.pfxRestoreMs + parsed.vitMs + parsed.llmPrefillMs
                PerfMonitor.recordVlm(parsed.totalMs, prefillMs, parsed.tokPerSec)

                val extraHex = runCatching { nativeGetHexInfo() }.getOrDefault("")
                val pfxTag = if (parsed.prefixHit) "HIT" else "MISS"
                AgentAccessibilityService.appendLog(
                    buildString {
                        append(
                            "[VLM:${backend.label} pfx=%dms vit=%dms llm=%dms dec=%dms %.1ft/s img=%dt %s(%dt/%dKB)] %s".format(
                                parsed.pfxRestoreMs,
                                parsed.vitMs,
                                parsed.llmPrefillMs,
                                parsed.decodeMs,
                                parsed.tokPerSec,
                                parsed.imageTokens,
                                pfxTag,
                                parsed.prefixTokens,
                                parsed.prefixKb,
                                parsed.body.take(320)
                            )
                        )
                        if (extraHex.isNotBlank()) append("\n$extraHex")
                    }
                )
                VlmQueryMetrics(
                    backend = backend,
                    loadMs = lastLoadMs,
                    pfxRestoreMs = parsed.pfxRestoreMs,
                    vitMs = parsed.vitMs,
                    llmPrefillMs = parsed.llmPrefillMs,
                    prefillMs = prefillMs,
                    decodeMs = parsed.decodeMs,
                    totalMs = parsed.totalMs,
                    generatedTokens = parsed.tokens,
                    suffixTokens = parsed.suffixTokens,
                    imageTokens = parsed.imageTokens,
                    prefixHit = parsed.prefixHit,
                    prefixTokens = parsed.prefixTokens,
                    prefixKb = parsed.prefixKb,
                    tokPerSec = parsed.tokPerSec,
                    rawText = parsed.body,
                    action = parseAction(parsed.body)
                )
            } catch (e: Exception) {
                AgentAccessibilityService.appendLog("[VLM ERR] Inference failed: ${e.message}")
                null
            } finally {
                imgFile.delete()
                _state.value = VlmState.IDLE
            }
        }
    }

    fun release() {
        if (nativeLibLoaded && loadedModelId != null) {
            runCatching { nativeRelease() }
        }
        loadedModelId = null
        loadedBackend = null
        _state.value = VlmState.IDLE
    }

    private data class NativeParsed(
        val pfxRestoreMs: Long,
        val vitMs: Long,
        val llmPrefillMs: Long,
        val decodeMs: Long,
        val totalMs: Long,
        val tokens: Int,
        val tokPerSec: Float,
        val suffixTokens: Int,
        val imageTokens: Int,
        val prefixHit: Boolean,
        val prefixTokens: Int,
        val prefixKb: Int,
        val body: String
    )

    private fun parseNativeOutput(rawOut: String, fallbackWallMs: Long): NativeParsed {
        if (rawOut.startsWith("__META__:")) {
            val nl = rawOut.indexOf('\n')
            if (nl > 9) {
                val nums = rawOut.substring(9, nl).split(',')
                val pfxMs = nums.getOrNull(0)?.toLongOrNull() ?: 0L
                val vit = nums.getOrNull(1)?.toLongOrNull() ?: 0L
                val llm = nums.getOrNull(2)?.toLongOrNull() ?: fallbackWallMs
                val decode = nums.getOrNull(3)?.toLongOrNull() ?: 0L
                val tok = nums.getOrNull(4)?.toIntOrNull() ?: 0
                val tps = nums.getOrNull(5)?.toFloatOrNull() ?: 0f
                val suffixTok = nums.getOrNull(6)?.toIntOrNull() ?: 0
                val imgTok = nums.getOrNull(7)?.toIntOrNull() ?: 0
                val pfxHit = nums.getOrNull(8)?.toIntOrNull() == 1
                val pfxTok = nums.getOrNull(9)?.toIntOrNull() ?: 0
                val pfxKb = nums.getOrNull(10)?.toIntOrNull() ?: 0
                val body = rawOut.substring(nl + 1).trim()
                return NativeParsed(
                    pfxRestoreMs = pfxMs,
                    vitMs = vit,
                    llmPrefillMs = llm,
                    decodeMs = decode,
                    totalMs = pfxMs + vit + llm + decode,
                    tokens = tok,
                    tokPerSec = tps,
                    suffixTokens = suffixTok,
                    imageTokens = imgTok,
                    prefixHit = pfxHit,
                    prefixTokens = pfxTok,
                    prefixKb = pfxKb,
                    body = body
                )
            }
        }
        return NativeParsed(
            pfxRestoreMs = 0L,
            vitMs = 0L,
            llmPrefillMs = fallbackWallMs,
            decodeMs = 0L,
            totalMs = fallbackWallMs,
            tokens = 0,
            tokPerSec = 0f,
            suffixTokens = 0,
            imageTokens = 0,
            prefixHit = false,
            prefixTokens = 0,
            prefixKb = 0,
            body = rawOut.trim()
        )
    }

    companion object {
        private const val PREFS_NAME = "litedive_vlm"
        private const val KEY_MODEL = "selected_model"
        private const val KEY_BACKEND = "selected_backend"
        private const val KEY_IMG_TOK = "image_max_tokens"
        private const val KEY_MM_Q40 = "use_mmproj_q40"

        private val _state = MutableStateFlow(VlmState.IDLE)
        val state: StateFlow<VlmState> = _state.asStateFlow()

        @Volatile
        private var sharedInstance: VlmEngine? = null

        fun getInstance(context: Context): VlmEngine {
            return sharedInstance ?: synchronized(this) {
                sharedInstance ?: VlmEngine(context.applicationContext).also { sharedInstance = it }
            }
        }

        fun buildSicoPrefix(): String {
            return """
                <|im_start|>system
                You are an Android GUI agent. Observe the screenshot (normalized coordinates scale_factor=1000).
                Respond immediately with ONE JSON action object or ONE concise sentence. Do NOT explain steps, list items, or think aloud:
                - {"action":"tap","x":500,"y":500}
                - {"action":"type","text":"hello"}
                - {"action":"scroll","direction":"down"}
                - {"action":"navigate","target":"back"}
                - {"action":"answer","text":"concise answer"}
                Do not make payments or enter passwords.<|im_end|>
                <|im_start|>user
            """.trimIndent() + "\n"
        }

        fun buildSicoSuffix(userTask: String): String {
            return "<__media__>\nTask: $userTask\nReply directly with no reasoning.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }

        fun buildSicoPrompt(userTask: String): String {
            return buildSicoPrefix() + buildSicoSuffix(userTask)
        }

        fun parseAction(raw: String): VlmAction {
            val cleaned = raw.replace(Regex("""<think>[\s\S]*?</think>"""), "").trim()
            val target = cleaned.ifBlank { raw }
            val jsonMatch = Regex("""\{[^{}]*"action"[^{}]*\}""").find(target)
            if (jsonMatch != null) {
                val objStr = jsonMatch.value
                val action = Regex(""""action"\s*:\s*"([^"]+)"""").find(objStr)?.groupValues?.get(1)?.lowercase()
                if (!action.isNullOrBlank()) {
                    val x = Regex(""""x"\s*:\s*(-?\d+)""").find(objStr)?.groupValues?.get(1)?.toIntOrNull()
                    val y = Regex(""""y"\s*:\s*(-?\d+)""").find(objStr)?.groupValues?.get(1)?.toIntOrNull()
                    val text = Regex(""""text"\s*:\s*"((?:\\.|[^"\\])*)"""").find(objStr)?.groupValues?.get(1)
                        ?.replace("\\\"", "\"")
                        ?.replace("\\n", "\n")
                        ?.takeIf { it.isNotBlank() }
                    val dir = Regex(""""(?:direction|target)"\s*:\s*"([^"]+)"""").find(objStr)?.groupValues?.get(1)
                        ?.takeIf { it.isNotBlank() }
                    return VlmAction(
                        type = action,
                        xNorm = x,
                        yNorm = y,
                        text = text,
                        direction = dir,
                        raw = raw
                    )
                }
            }
            val shortAnswerObj = Regex("""\{[^{}]*"answer"\s*:\s*"((?:\\.|[^"\\])*)"[^{}]*\}""").find(target)
            if (shortAnswerObj != null) {
                val ansText = shortAnswerObj.groupValues[1]
                    .replace("\\\"", "\"")
                    .replace("\\n", "\n")
                    .trim()
                if (ansText.isNotEmpty()) {
                    return VlmAction(type = "answer", text = ansText, raw = raw)
                }
            }
            return VlmAction(type = "answer", text = target.ifBlank { "No response" }, raw = raw)
        }
    }
}
