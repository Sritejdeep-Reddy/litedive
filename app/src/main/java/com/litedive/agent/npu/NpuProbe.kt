package com.litedive.agent.npu

import android.content.Context
import android.os.Build
import java.io.File

data class NpuProbeResult(
    val socModel: String,
    val cdsprpcLoaded: Boolean,
    val adsprpcNodeExists: Boolean,
    val adsprpcNodeReadable: Boolean,
    val vendorQnnLibs: List<String>,
    val vendorHexagonLibs: List<String>,
    val appQnnLibs: List<String>,
    val sherpaQnnSupported: Boolean,
    val shortStatus: String
) {
    fun toDetailedReport(): String = buildString {
        appendLine("NPU / QNN HTP Probe")
        appendLine("• SoC: $socModel (board=${Build.BOARD}, hw=${Build.HARDWARE})")
        appendLine("• Android SDK: ${Build.VERSION.SDK_INT} (${Build.MODEL})")
        appendLine("• libcdsprpc.so loadable: ${if (cdsprpcLoaded) "YES" else "NO"}")
        appendLine("• /dev/adsprpc-smd: ${when {
            !adsprpcNodeExists -> "MISSING"
            adsprpcNodeReadable -> "READABLE"
            else -> "EXISTS (restricted)"
        }}")
        appendLine("• Vendor QNN libs: ${if (vendorQnnLibs.isEmpty()) "none found" else vendorQnnLibs.joinToString(", ")}")
        appendLine("• Vendor Hexagon libs: ${if (vendorHexagonLibs.isEmpty()) "none found" else vendorHexagonLibs.joinToString(", ")}")
        appendLine("• App-bundled QNN libs: ${if (appQnnLibs.isEmpty()) "none (add QAIRT v73 stubs+skel)" else appQnnLibs.joinToString(", ")}")
        appendLine("• sherpa-onnx QnnConfig: ${if (sherpaQnnSupported) "PRESENT" else "MISSING"}")
        append("• Current runtime: CPU (NPU active: 0%)")
    }
}

/**
 * Non-destructive on-device probe for Qualcomm Hexagon / QNN HTP readiness.
 * Checks FastRPC access, vendor libs, and sherpa-onnx QNN support without crashing on stock Android.
 */
object NpuProbe {

    @Volatile
    var lastResult: NpuProbeResult? = null
        private set

    fun run(context: Context): NpuProbeResult {
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.ifBlank { "unknown" }
        } else {
            Build.HARDWARE
        }

        val cdsprpcLoaded = runCatching {
            System.loadLibrary("cdsprpc")
            true
        }.getOrDefault(false)

        val adspNode = File("/dev/adsprpc-smd")
        val adspExists = runCatching { adspNode.exists() }.getOrDefault(false)
        val adspReadable = runCatching { adspNode.canRead() }.getOrDefault(false)

        val vendorLibDir = File("/vendor/lib64")
        val vendorFiles = runCatching { vendorLibDir.list()?.toList().orEmpty() }.getOrDefault(emptyList())
        val vendorQnn = vendorFiles.filter { it.startsWith("libQnn") && it.endsWith(".so") }.sorted().take(8)
        val vendorHex = vendorFiles.filter {
            (it.contains("hexagon", ignoreCase = true) || it.contains("cdsprpc", ignoreCase = true) || it.contains("adsprpc", ignoreCase = true)) &&
                it.endsWith(".so")
        }.sorted().take(8)

        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val appQnn = runCatching {
            nativeDir.list()?.filter { it.startsWith("libQnn") && it.endsWith(".so") }?.sorted().orEmpty()
        }.getOrDefault(emptyList())

        val sherpaQnnSupported = runCatching {
            Class.forName("com.k2fsa.sherpa.onnx.QnnConfig")
            true
        }.getOrDefault(false)

        val shortStatus = when {
            appQnn.isNotEmpty() && cdsprpcLoaded -> "NPU: 0% (CPU) · QNN Ready"
            cdsprpcLoaded && adspExists -> "NPU: 0% (CPU) · FastRPC OK (need QAIRT)"
            cdsprpcLoaded -> "NPU: 0% (CPU) · cdsprpc OK"
            else -> "NPU: 0% (CPU) · No FastRPC"
        }

        return NpuProbeResult(
            socModel = socModel,
            cdsprpcLoaded = cdsprpcLoaded,
            adsprpcNodeExists = adspExists,
            adsprpcNodeReadable = adspReadable,
            vendorQnnLibs = vendorQnn,
            vendorHexagonLibs = vendorHex,
            appQnnLibs = appQnn,
            sherpaQnnSupported = sherpaQnnSupported,
            shortStatus = shortStatus
        ).also { lastResult = it }
    }
}
