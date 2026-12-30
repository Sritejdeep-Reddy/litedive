package com.litedive.agent.voice

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineMoonshineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import com.litedive.agent.accessibility.AgentAccessibilityService
import com.litedive.agent.perf.PerfMonitor
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

enum class VoiceState {
    IDLE,
    DOWNLOADING,
    LOADING,
    LISTENING,
    TRANSCRIBING
}

enum class SttModelSpec(
    val id: String,
    val shortName: String,
    val displayName: String,
    val approxSizeMb: Int,
    val folderName: String,
    val baseUrl: String,
    val files: List<String>
) {
    MOONSHINE_TINY(
        id = "moonshine-tiny-v1",
        shortName = "Tiny v1",
        displayName = "Moonshine Tiny v1 (int8)",
        approxSizeMb = 124,
        folderName = "moonshine", // preserves existing download on device
        baseUrl = "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main",
        files = listOf(
            "preprocess.onnx",
            "encode.int8.onnx",
            "uncached_decode.int8.onnx",
            "cached_decode.int8.onnx",
            "tokens.txt"
        )
    ),
    MOONSHINE_BASE_V2(
        id = "moonshine-base-v2",
        shortName = "Base v2",
        displayName = "Moonshine Base v2 (quant)",
        approxSizeMb = 141,
        folderName = "stt/moonshine-base-v2",
        baseUrl = "https://huggingface.co/csukuangfj2/sherpa-onnx-moonshine-base-en-quantized-2026-02-27/resolve/main",
        files = listOf(
            "encoder_model.ort",
            "decoder_model_merged.ort",
            "tokens.txt"
        )
    ),
    WHISPER_BASE_EN(
        id = "whisper-base-en",
        shortName = "Whisper",
        displayName = "Whisper Base.en (int8)",
        approxSizeMb = 161,
        folderName = "stt/whisper-base-en",
        baseUrl = "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base.en/resolve/main",
        files = listOf(
            "base.en-encoder.int8.onnx",
            "base.en-decoder.int8.onnx",
            "base.en-tokens.txt"
        )
    ),
    PARAKEET_TDT_V2(
        id = "parakeet-tdt-0.6b-v2",
        shortName = "Parakeet",
        displayName = "Parakeet TDT 0.6B v2 (int8)",
        approxSizeMb = 659,
        folderName = "stt/parakeet-tdt-0.6b-v2",
        baseUrl = "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main",
        files = listOf(
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt"
        )
    )
}

/**
 * 100% offline speech-to-text powered by sherpa-onnx + Silero VAD (0.64 MB).
 * Mode B: Tap Mic to start an active session loop that executes each command on ~550ms pauses
 * and keeps listening until the user taps Mic again or says "stop litedive".
 */
class VoiceEngine(private val context: Context) {

    private var recognizer: OfflineRecognizer? = null
    private var loadedModelId: String? = null
    private var vad: Vad? = null
    private val sessionActive = AtomicBoolean(false)
    private var sessionJob: Job? = null

    fun modelDir(spec: SttModelSpec = selectedModel()): File {
        return File(context.filesDir, spec.folderName)
    }

    private val vadFile: File
        get() = File(context.filesDir, "stt/silero_vad.onnx")

    val isSessionActive: Boolean
        get() = sessionActive.get()

    fun selectedModel(): SttModelSpec {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_STT_MODEL, SttModelSpec.MOONSHINE_TINY.id)
        return SttModelSpec.values().firstOrNull { it.id == saved } ?: SttModelSpec.MOONSHINE_TINY
    }

    fun setSelectedModel(spec: SttModelSpec) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_STT_MODEL, spec.id).apply()
        if (loadedModelId != null && loadedModelId != spec.id) {
            stopSession()
            runCatching { recognizer?.release() }
            recognizer = null
            loadedModelId = null
        }
    }

    fun isVadReady(): Boolean {
        val f = vadFile
        return f.exists() && f.length() > 100_000L
    }

    fun isModelReady(spec: SttModelSpec = selectedModel()): Boolean {
        val dir = modelDir(spec)
        return spec.files.all { name ->
            val f = File(dir, name)
            val minBytes = if (name.endsWith(".txt")) 1_000L else 100_000L
            f.exists() && f.length() > minBytes
        }
    }

    private fun downloadFile(urlStr: String, target: File, onPct: (Int) -> Unit) {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 15_000
            readTimeout = 45_000
            instanceFollowRedirects = true
        }
        if (conn.responseCode !in 200..299) {
            val code = conn.responseCode
            conn.disconnect()
            throw IllegalStateException("HTTP $code for ${target.name}")
        }
        val total = conn.contentLengthLong.coerceAtLeast(1L)
        var copied = 0L
        var lastPct = -1
        val tmp = File(target.parentFile, "${target.name}.tmp")
        try {
            conn.inputStream.use { input ->
                FileOutputStream(tmp).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        copied += n
                        val pct = ((copied * 100L) / total).toInt()
                        if (pct != lastPct && pct % 10 == 0) {
                            lastPct = pct
                            onPct(pct)
                        }
                    }
                }
            }
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                throw IllegalStateException("Failed to save ${target.name}")
            }
        } finally {
            if (tmp.exists()) tmp.delete()
            conn.disconnect()
        }
    }

    private suspend fun ensureVadDownloaded(): Boolean = withContext(Dispatchers.IO) {
        if (isVadReady()) return@withContext true
        return@withContext try {
            vadFile.parentFile?.mkdirs()
            downloadFile(SILERO_VAD_URL, vadFile) {}
            AgentAccessibilityService.appendLog("[STT] Downloaded Silero VAD (0.6 MB)")
            true
        } catch (e: Exception) {
            AgentAccessibilityService.appendLog("[STT WARN] Silero VAD download failed: ${e.message} (using RMS fallback)")
            false
        }
    }

    suspend fun downloadModel(
        spec: SttModelSpec = selectedModel(),
        onProgress: (String) -> Unit
    ): Boolean = withContext(Dispatchers.IO) {
        _state.value = VoiceState.DOWNLOADING
        val dir = modelDir(spec)
        dir.mkdirs()

        try {
            ensureVadDownloaded()
            for ((idx, name) in spec.files.withIndex()) {
                val target = File(dir, name)
                val minBytes = if (name.endsWith(".txt")) 1_000L else 100_000L
                if (target.exists() && target.length() > minBytes) continue

                onProgress("DL ${spec.shortName} ${idx + 1}/${spec.files.size}: $name")
                downloadFile("${spec.baseUrl}/$name", target) { pct ->
                    onProgress("DL ${spec.shortName} ${idx + 1}/${spec.files.size}: $pct%")
                }
            }
            onProgress("${spec.shortName} ready")
            AgentAccessibilityService.appendLog("[STT] Downloaded ${spec.displayName} (${spec.files.size} files)")
            true
        } catch (e: Exception) {
            onProgress("Download failed: ${e.message}")
            AgentAccessibilityService.appendLog("[STT ERR] Model download failed: ${e.message}")
            false
        } finally {
            _state.value = VoiceState.IDLE
        }
    }

    private fun ensureVadLoaded(): Vad? {
        if (vad != null) return vad
        if (!isVadReady()) return null
        return try {
            val config = VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = vadFile.absolutePath,
                    threshold = 0.5f,
                    minSilenceDuration = 0.36f,
                    minSpeechDuration = 0.14f,
                    windowSize = VAD_WINDOW_SAMPLES,
                    maxSpeechDuration = 15.0f
                ),
                sampleRate = SAMPLE_RATE,
                numThreads = 1,
                provider = "cpu",
                debug = false
            )
            Vad(assetManager = null, config = config).also {
                vad = it
                AgentAccessibilityService.appendLog("[STT] Silero VAD loaded (16 kHz, 512-sample window)")
            }
        } catch (e: Exception) {
            AgentAccessibilityService.appendLog("[STT WARN] Failed to load Silero VAD: ${e.message}")
            null
        }
    }

    suspend fun ensureLoaded(spec: SttModelSpec = selectedModel()): Boolean = withContext(Dispatchers.Default) {
        if (recognizer != null && loadedModelId == spec.id) return@withContext true
        if (!isModelReady(spec)) return@withContext false

        _state.value = VoiceState.LOADING
        val startNs = System.nanoTime()
        try {
            runCatching { recognizer?.release() }
            recognizer = null
            loadedModelId = null

            val dir = modelDir(spec)
            val modelConfig = when (spec) {
                SttModelSpec.MOONSHINE_TINY -> OfflineModelConfig(
                    moonshine = OfflineMoonshineModelConfig(
                        preprocessor = File(dir, "preprocess.onnx").absolutePath,
                        encoder = File(dir, "encode.int8.onnx").absolutePath,
                        uncachedDecoder = File(dir, "uncached_decode.int8.onnx").absolutePath,
                        cachedDecoder = File(dir, "cached_decode.int8.onnx").absolutePath
                    ),
                    tokens = File(dir, "tokens.txt").absolutePath,
                    numThreads = 4,
                    debug = false,
                    provider = "cpu"
                )
                SttModelSpec.MOONSHINE_BASE_V2 -> OfflineModelConfig(
                    moonshine = OfflineMoonshineModelConfig(
                        encoder = File(dir, "encoder_model.ort").absolutePath,
                        mergedDecoder = File(dir, "decoder_model_merged.ort").absolutePath
                    ),
                    tokens = File(dir, "tokens.txt").absolutePath,
                    numThreads = 4,
                    debug = false,
                    provider = "cpu"
                )
                SttModelSpec.WHISPER_BASE_EN -> OfflineModelConfig(
                    whisper = OfflineWhisperModelConfig(
                        encoder = File(dir, "base.en-encoder.int8.onnx").absolutePath,
                        decoder = File(dir, "base.en-decoder.int8.onnx").absolutePath,
                        language = "en",
                        task = "transcribe",
                        tailPaddings = -1
                    ),
                    tokens = File(dir, "base.en-tokens.txt").absolutePath,
                    numThreads = 4,
                    debug = false,
                    provider = "cpu"
                )
                SttModelSpec.PARAKEET_TDT_V2 -> OfflineModelConfig(
                    transducer = OfflineTransducerModelConfig(
                        encoder = File(dir, "encoder.int8.onnx").absolutePath,
                        decoder = File(dir, "decoder.int8.onnx").absolutePath,
                        joiner = File(dir, "joiner.int8.onnx").absolutePath
                    ),
                    tokens = File(dir, "tokens.txt").absolutePath,
                    modelType = "nemo_transducer",
                    numThreads = 4,
                    debug = false,
                    provider = "cpu"
                )
            }
            val config = OfflineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
                modelConfig = modelConfig
            )
            recognizer = OfflineRecognizer(assetManager = null, config = config)
            loadedModelId = spec.id
            val ms = (System.nanoTime() - startNs) / 1_000_000L
            AgentAccessibilityService.appendLog("[STT] Loaded ${spec.displayName} on CPU in ${ms}ms (4 threads)")
            true
        } catch (e: Exception) {
            AgentAccessibilityService.appendLog("[STT ERR] Failed to load ${spec.displayName}: ${e.message}")
            false
        } finally {
            if (_state.value == VoiceState.LOADING) {
                _state.value = VoiceState.IDLE
            }
        }
    }

    fun startSession(scope: CoroutineScope, onCommand: (String) -> Unit) {
        if (sessionActive.get()) return
        sessionActive.set(true)
        sessionJob?.cancel()
        sessionJob = scope.launch(Dispatchers.IO) {
            runSessionLoop(onCommand)
        }
    }

    fun stopSession() {
        sessionActive.set(false)
        sessionJob?.cancel()
        sessionJob = null
        if (_state.value == VoiceState.LISTENING || _state.value == VoiceState.TRANSCRIBING) {
            _state.value = VoiceState.IDLE
        }
    }

    private suspend fun handleDecodedSegment(
        rec: OfflineRecognizer,
        samples: FloatArray,
        onCommand: (String) -> Unit
    ): Boolean {
        // Ignore ultra-short pops/clicks (< 280 ms)
        if (samples.size < (SAMPLE_RATE * 28) / 100) return false

        _state.value = VoiceState.TRANSCRIBING
        val startNs = System.nanoTime()
        val clean = try {
            val stream = rec.createStream()
            stream.acceptWaveform(samples, SAMPLE_RATE)
            rec.decode(stream)
            val text = rec.getResult(stream).text
            stream.release()
            normalizeTranscript(text)
        } catch (e: Exception) {
            AgentAccessibilityService.appendLog("[STT ERR] Decode failed: ${e.message}")
            ""
        }
        val ms = (System.nanoTime() - startNs) / 1_000_000L
        val audioMs = (samples.size * 1000L) / SAMPLE_RATE
        PerfMonitor.recordStt(ms)

        if (clean.isBlank()) return false
        AgentAccessibilityService.appendLog("[STT ${ms}ms | ${audioMs}ms audio] \"$clean\"")

        if (isStopSessionPhrase(clean)) {
            AgentAccessibilityService.appendLog("[STT] Session stopped by voice command")
            withContext(Dispatchers.Main) {
                onCommand("stop")
            }
            sessionActive.set(false)
            return true
        }

        withContext(Dispatchers.Main) {
            onCommand(clean)
        }
        return false
    }

    @SuppressLint("MissingPermission")
    private suspend fun runSessionLoop(onCommand: (String) -> Unit) {
        val spec = selectedModel()
        if (!ensureLoaded(spec)) {
            AgentAccessibilityService.appendLog("[STT] Download ${spec.shortName} model first")
            sessionActive.set(false)
            _state.value = VoiceState.IDLE
            return
        }
        val rec = recognizer ?: run {
            sessionActive.set(false)
            _state.value = VoiceState.IDLE
            return
        }

        // Best-effort download of tiny 0.64 MB Silero VAD if online; falls back to fixed rolling pre-roll RMS
        if (!isVadReady()) {
            ensureVadDownloaded()
        }
        val activeVad = ensureVadLoaded()
        activeVad?.reset()

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(SAMPLE_RATE / 4)

        var recorder: AudioRecord? = null
        try {
            val modeLabel = if (activeVad != null) "Silero VAD" else "Rolling RMS"
            AgentAccessibilityService.appendLog(
                "[STT] Mic session ON (${spec.shortName} + $modeLabel) — say \"stop litedive\" or tap Mic to stop"
            )

            val readSamples = if (activeVad != null) VAD_WINDOW_SAMPLES else CHUNK_SAMPLES
            val chunk = ShortArray(readSamples)
            val floatBuf = FloatArray(readSamples)
            val chunkMs = (readSamples * 1000L) / SAMPLE_RATE

            // True rolling pre-roll buffer so initial low-energy consonants (/s/ in "swipe", /f/, /p/, /t/, /k/)
            // right BEFORE speech onset are ALWAYS preserved.
            val preRoll = FloatRingBuffer(PRE_ROLL_SAMPLES)
            val utterance = ArrayList<Float>(SAMPLE_RATE * 5)
            var noiseFloor = 0.008

            while (sessionActive.get()) {
                if (recorder == null || recorder.state != AudioRecord.STATE_INITIALIZED) {
                    recorder?.release()
                    recorder = try {
                        AudioRecord(
                            MediaRecorder.AudioSource.VOICE_RECOGNITION,
                            SAMPLE_RATE,
                            AudioFormat.CHANNEL_IN_MONO,
                            AudioFormat.ENCODING_PCM_16BIT,
                            minBuf * 2
                        )
                    } catch (_: Exception) {
                        null
                    }
                    if (recorder == null || recorder.state != AudioRecord.STATE_INITIALIZED) {
                        delay(500L)
                        continue
                    }
                    runCatching { recorder?.startRecording() }
                }

                val activeRecorder = recorder
                _state.value = VoiceState.LISTENING

                if (activeVad != null) {
                    val read = activeRecorder.read(chunk, 0, chunk.size)
                    if (read <= 0) {
                        activeRecorder.release()
                        recorder = null
                        delay(400L)
                        continue
                    }
                    if (read < VAD_WINDOW_SAMPLES) continue
                    for (i in 0 until VAD_WINDOW_SAMPLES) {
                        floatBuf[i] = chunk[i] / 32768f
                    }
                    // Silero VAD already maintains its own onset padding buffer inside seg.samples.
                    // Do NOT prepend manual pre-roll here, or the first word gets duplicated (e.g. "Swipe Swipe Right").
                    activeVad.acceptWaveform(floatBuf)

                    var stopped = false
                    while (!activeVad.empty() && sessionActive.get()) {
                        val seg = activeVad.front()
                        activeVad.pop()
                        if (handleDecodedSegment(rec, seg.samples, onCommand)) {
                            stopped = true
                            break
                        }
                        _state.value = VoiceState.LISTENING
                    }
                    if (stopped) break
                } else {
                    // Fallback adaptive RMS mode WITH fixed rolling ring-buffer pre-roll
                    utterance.clear()
                    preRoll.clear()
                    var speechStarted = false
                    var speechFrames = 0
                    var silenceMs = 0L
                    var utteranceMs = 0L

                    while (sessionActive.get() && utteranceMs < MAX_UTTERANCE_MS) {
                        val read = activeRecorder.read(chunk, 0, chunk.size)
                        if (read <= 0) {
                            activeRecorder.release()
                            recorder = null
                            delay(400L)
                            break
                        }

                        var sumSq = 0.0
                        for (i in 0 until read) {
                            val f = chunk[i] / 32768f
                            floatBuf[i] = f
                            sumSq += f * f
                        }

                        val rms = sqrt(sumSq / read)
                        val triggerThreshold = (noiseFloor * 2.8).coerceIn(0.018, 0.065)
                        val continueThreshold = (noiseFloor * 1.9).coerceIn(0.012, 0.045)

                        if (!speechStarted) {
                            if (rms >= triggerThreshold) {
                                speechStarted = true
                                speechFrames = 1
                                silenceMs = 0L
                                utteranceMs = chunkMs
                                // Copy the true most-recent 500ms pre-roll BEFORE this chunk
                                val leadIn = preRoll.drainToArray()
                                for (s in leadIn) utterance.add(s)
                                for (i in 0 until read) utterance.add(floatBuf[i])
                            } else {
                                // Smoothly adapt noise floor on non-speech frames
                                noiseFloor = noiseFloor * 0.96 + rms * 0.04
                                preRoll.push(floatBuf, 0, read)
                            }
                        } else {
                            for (i in 0 until read) utterance.add(floatBuf[i])
                            utteranceMs += chunkMs
                            if (rms >= continueThreshold) {
                                speechFrames++
                                silenceMs = 0L
                            } else {
                                silenceMs += chunkMs
                                if (silenceMs >= TRAILING_SILENCE_MS) break
                            }
                        }
                    }

                    if (!sessionActive.get() || !speechStarted || speechFrames < MIN_SPEECH_FRAMES) {
                        continue
                    }
                    if (handleDecodedSegment(rec, utterance.toFloatArray(), onCommand)) {
                        break
                    }
                }
            }
        } finally {
            runCatching { recorder?.stop() }
            runCatching { recorder?.release() }
            sessionActive.set(false)
            _state.value = VoiceState.IDLE
        }
    }

    fun release() {
        stopSession()
        runCatching { recognizer?.release() }
        recognizer = null
        loadedModelId = null
        runCatching { vad?.release() }
        vad = null
        _state.value = VoiceState.IDLE
    }

    /** Fixed-capacity circular float buffer that always keeps the MOST RECENT N samples. */
    class FloatRingBuffer(private val capacity: Int) {
        private val data = FloatArray(capacity)
        private var writePos = 0
        private var count = 0

        fun push(src: FloatArray, offset: Int = 0, length: Int = src.size) {
            for (i in 0 until length) {
                data[writePos] = src[offset + i]
                writePos = (writePos + 1) % capacity
                if (count < capacity) count++
            }
        }

        fun drainToArray(): FloatArray {
            val out = FloatArray(count)
            val start = if (count < capacity) 0 else writePos
            for (i in 0 until count) {
                out[i] = data[(start + i) % capacity]
            }
            writePos = 0
            count = 0
            return out
        }

        fun clear() {
            writePos = 0
            count = 0
        }
    }

    companion object {
        private const val PREFS_NAME = "litedive_stt"
        private const val KEY_STT_MODEL = "selected_stt_model"

        private const val SAMPLE_RATE = 16_000
        private const val VAD_WINDOW_SAMPLES = 512 // exact Silero VAD 16kHz window (32 ms)
        private const val CHUNK_SAMPLES = 640 // 40ms frames for RMS fallback
        private const val PRE_ROLL_SAMPLES = SAMPLE_RATE / 2 // keep most recent 500ms lead-in
        private const val MIN_SPEECH_FRAMES = 3 // >= 120ms voiced energy
        private const val TRAILING_SILENCE_MS = 550L
        private const val MAX_UTTERANCE_MS = 18_000L

        private const val SILERO_VAD_URL =
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"

        private val stopSessionRegex = Regex(
            """\b(?:stop\s+lite\s*dive|exit\s+lite\s*dive|turn\s+off\s+(?:the\s+)?mic|mic\s+off|stop\s+listening)\b""",
            RegexOption.IGNORE_CASE
        )

        private val _state = MutableStateFlow(VoiceState.IDLE)
        val state: StateFlow<VoiceState> = _state.asStateFlow()

        @Volatile
        private var sharedInstance: VoiceEngine? = null

        fun getInstance(context: Context): VoiceEngine {
            return sharedInstance ?: synchronized(this) {
                sharedInstance ?: VoiceEngine(context.applicationContext).also { sharedInstance = it }
            }
        }

        fun isStopSessionPhrase(text: String): Boolean {
            return stopSessionRegex.containsMatchIn(text)
        }

        /** Strips Whisper/Moonshine trailing punctuation so CommandRouter matches cleanly. */
        fun normalizeTranscript(raw: String): String {
            return raw.trim()
                .replace(Regex("""[.!?,]+$"""), "")
                .replace(Regex("""\s+"""), " ")
                .trim()
        }
    }
}

