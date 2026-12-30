package com.litedive.agent.vlm

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import com.litedive.agent.accessibility.AgentAccessibilityService
import com.litedive.agent.perf.PerfMonitor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Locale

data class BenchmarkRow(
    val backend: VlmBackend,
    val loadMs: Long,
    val pfxRestoreMs: Long,
    val vitMs: Long,
    val llmPrefillMs: Long,
    val prefillMs: Long,
    val decodeMs: Long,
    val totalMs: Long,
    val tokens: Int,
    val suffixTokens: Int,
    val imageTokens: Int,
    val prefixHit: Boolean,
    val prefixTokens: Int,
    val prefixKb: Int,
    val tokPerSec: Float,
    val peakPssMb: Int,
    val tempDeltaC: Float,
    val outputPreview: String
)

/**
 * 3-way apples-to-apples on-device benchmark for Sico-GUI:
 * CPU vs Hybrid NPU (ViT CPU + LLM HTP0) vs Full NPU (ViT + LLM HTP0).
 */
object VlmBenchmark {

    private const val BENCH_PROMPT = "What is the cheapest ramen on this menu?"

    suspend fun runCpuVsNpu(context: Context, engine: VlmEngine): String = withContext(Dispatchers.IO) {
        val spec = engine.selectedModel()
        if (!engine.isModelReady(spec)) {
            return@withContext "Download ${spec.displayName} first to run the benchmark."
        }

        val testBitmap = createSyntheticMenuScreenshot()
        val rows = mutableListOf<BenchmarkRow>()

        try {
            for (backend in listOf(VlmBackend.CPU, VlmBackend.NPU, VlmBackend.NPU_VIT)) {
                AgentAccessibilityService.appendLog("[BENCH] Starting ${backend.label} (${spec.displayName})…")
                engine.release()
                val startSnap = PerfMonitor.sample(context)

                val metrics = engine.queryWithMetrics(
                    bitmap = testBitmap,
                    userTask = BENCH_PROMPT,
                    spec = spec,
                    backend = backend,
                    maxTokens = 96
                )
                val endSnap = PerfMonitor.sample(context)

                if (metrics != null) {
                    rows.add(
                        BenchmarkRow(
                            backend = backend,
                            loadMs = metrics.loadMs,
                            pfxRestoreMs = metrics.pfxRestoreMs,
                            vitMs = metrics.vitMs,
                            llmPrefillMs = metrics.llmPrefillMs,
                            prefillMs = metrics.prefillMs,
                            decodeMs = metrics.decodeMs,
                            totalMs = metrics.totalMs,
                            tokens = metrics.generatedTokens,
                            suffixTokens = metrics.suffixTokens,
                            imageTokens = metrics.imageTokens,
                            prefixHit = metrics.prefixHit,
                            prefixTokens = metrics.prefixTokens,
                            prefixKb = metrics.prefixKb,
                            tokPerSec = metrics.tokPerSec,
                            peakPssMb = maxOf(startSnap.appPssMb, endSnap.appPssMb),
                            tempDeltaC = endSnap.batteryTempC - startSnap.batteryTempC,
                            outputPreview = metrics.rawText.replace('\n', ' ').take(220)
                        )
                    )
                } else {
                    AgentAccessibilityService.appendLog("[BENCH ERR] ${backend.label} failed to run")
                }
                engine.release()
            }
        } finally {
            testBitmap.recycle()
            PerfMonitor.setVlmBackend(engine.selectedBackend().label)
        }

        formatReport(spec, engine.imageMaxTokens(), if (engine.useMmprojQ40()) "Q4_0" else "Q8_0", rows)
    }

    private fun formatReport(spec: VlmModelSpec, maxImgTok: Int, mmLabel: String, rows: List<BenchmarkRow>): String = buildString {
        appendLine("BENCHMARK: ${spec.displayName} | mm=$mmLabel | maxImg=$maxImgTok")
        appendLine("Prompt: \"$BENCH_PROMPT\"")
        if (!spec.isQ40) {
            appendLine("Note: Q4_K_M runs matmuls on HVX; use Q4_0 for integer-HMX prefill!")
        }
        appendLine("────────────────────────")
        if (rows.isEmpty()) {
            append("No successful runs. Check log for errors.")
            return@buildString
        }
        for (r in rows) {
            val pfx = if (r.prefixHit) "HIT ${r.prefixTokens}t/${r.prefixKb}KB" else "MISS ${r.prefixTokens}t"
            appendLine(String.format(Locale.US, "[%s] load=%dms | pfx=%dms | vit=%dms | llm=%dms | dec=%dms", r.backend.label, r.loadMs, r.pfxRestoreMs, r.vitMs, r.llmPrefillMs, r.decodeMs))
            appendLine(String.format(Locale.US, "     total=%dms | in=%dt (img=%d, %s)", r.totalMs, r.suffixTokens, r.imageTokens, pfx))
            appendLine(String.format(Locale.US, "     out=%dt (%.1f tok/s) | PSS=%dMB | ΔT=%+.1f°C", r.tokens, r.tokPerSec, r.peakPssMb, r.tempDeltaC))
            appendLine("     ans: ${r.outputPreview}")
        }
        val okRows = rows.filter { it.tokens > 0 && !it.outputPreview.startsWith("{\"error\"") }
        if (okRows.isNotEmpty()) {
            val fastest = okRows.minByOrNull { it.totalMs }!!
            val cpu = okRows.firstOrNull { it.backend == VlmBackend.CPU }
            val speedupStr = if (cpu != null && fastest.totalMs > 0) {
                String.format(Locale.US, " (%.2fx vs CPU", cpu.totalMs.toFloat() / fastest.totalMs.toFloat()) +
                    if (cpu.vitMs > 0 && fastest.vitMs > 0) {
                        String.format(Locale.US, " | vit %.2fx)", cpu.vitMs.toFloat() / fastest.vitMs.toFloat())
                    } else ")"
            } else ""
            appendLine("────────────────────────")
            appendLine("Fastest: ${fastest.backend.label}$speedupStr")
        }
    }

    private fun createSyntheticMenuScreenshot(): Bitmap {
        val w = 560
        val h = 760
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)

        c.drawColor(Color.parseColor("#FFFFFF"))

        val headerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#1E293B") }
        c.drawRect(0f, 0f, w.toFloat(), 96f, headerPaint)

        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 30f
            isFakeBoldText = true
        }
        c.drawText("Tokyo Ramen Menu", 32f, 60f, titlePaint)

        val items = listOf(
            "Shoyu Ramen" to "Rs 280",
            "Miso Ramen" to "Rs 220",
            "Tonkotsu Ramen" to "Rs 340",
            "Spicy Ramen" to "Rs 310"
        )

        val cardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#F1F5F9") }
        val namePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#0F172A")
            textSize = 28f
            isFakeBoldText = true
        }
        val pricePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#059669")
            textSize = 28f
            isFakeBoldText = true
        }

        items.forEachIndexed { idx, (name, price) ->
            val top = 130f + idx * 120f
            c.drawRoundRect(RectF(28f, top, w - 28f, top + 92f), 18f, 18f, cardPaint)
            c.drawText(name, 52f, top + 56f, namePaint)
            c.drawText(price, w - 165f, top + 56f, pricePaint)
        }

        val btnPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.parseColor("#2563EB") }
        c.drawRoundRect(RectF(28f, 635f, w - 28f, 710f), 20f, 20f, btnPaint)
        c.drawText("Search Menu", 190f, 682f, titlePaint)

        return bmp
    }
}
