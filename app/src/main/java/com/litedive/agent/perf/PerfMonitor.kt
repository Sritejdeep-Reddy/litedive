package com.litedive.agent.perf

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.Environment
import android.os.PowerManager
import android.os.StatFs
import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File

data class PerfSnapshot(
    val sysRamUsedGb: Float = 0f,
    val sysRamTotalGb: Float = 8f,
    val sysRamPercent: Int = 0,
    val lowMemory: Boolean = false,
    val appPssMb: Int = 0,
    val nativeHeapMb: Int = 0,
    val appCpuPercent: Float = 0f,
    val gpuReadable: Boolean = false,
    val gpuBusyPercent: Int = 0,
    val vlmBackend: String = "CPU",
    val storageFreeGb: Float = 0f,
    val storageTotalGb: Float = 0f,
    val batteryPercent: Int = 0,
    val batteryTempC: Float = 0f,
    val thermalStatus: String = "OK",
    val lastSttMs: Long = 0L,
    val lastActionMs: Long = 0L,
    val lastVlmMs: Long = 0L,
    val lastVlmPrefillMs: Long = 0L,
    val lastVlmTokPerSec: Float = 0f,
    val ramHistory: List<Float> = emptyList(),
    val cpuHistory: List<Float> = emptyList(),
    val gpuHistory: List<Float> = emptyList()
)

/**
 * Lightweight Windows Task Manager-style sampler for non-rooted Android.
 * Tracks System RAM, App PSS / Native Heap, LiteDive CPU% (/proc/self/stat),
 * Adreno KGSL GPU% (when SELinux permits), Storage, Battery/Thermal, and STT/Action/VLM timings.
 */
object PerfMonitor {
    private const val HISTORY_SIZE = 60

    private val ramHist = ArrayDeque<Float>(HISTORY_SIZE)
    private val cpuHist = ArrayDeque<Float>(HISTORY_SIZE)
    private val gpuHist = ArrayDeque<Float>(HISTORY_SIZE)

    private var prevProcTicks = -1L
    private var prevWallMs = -1L
    private val numCores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

    @Volatile private var lastSttMs = 0L
    @Volatile private var lastActionMs = 0L
    @Volatile private var lastVlmMs = 0L
    @Volatile private var lastVlmPrefillMs = 0L
    @Volatile private var lastVlmTps = 0f
    @Volatile private var vlmBackend = "CPU"

    private val _snapshot = MutableStateFlow(PerfSnapshot())
    val snapshot: StateFlow<PerfSnapshot> = _snapshot.asStateFlow()

    fun recordStt(ms: Long) { lastSttMs = ms }
    fun recordAction(ms: Long) { lastActionMs = ms }
    fun setVlmBackend(label: String) { vlmBackend = label }
    fun recordVlm(totalMs: Long, prefillMs: Long, tokPerSec: Float) {
        lastVlmMs = totalMs
        lastVlmPrefillMs = prefillMs
        lastVlmTps = tokPerSec
    }

    fun sample(context: Context): PerfSnapshot {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)

        val totalGb = mi.totalMem / 1_073_741_824f
        val usedBytes = (mi.totalMem - mi.availMem).coerceAtLeast(0L)
        val usedGb = usedBytes / 1_073_741_824f
        val ramPct = if (mi.totalMem > 0L) ((usedBytes * 100L) / mi.totalMem).toInt() else 0

        val dbgMem = Debug.MemoryInfo()
        Debug.getMemoryInfo(dbgMem)
        val appPssMb = dbgMem.totalPss / 1024
        val nativeHeapMb = (Debug.getNativeHeapAllocatedSize() / 1_048_576L).toInt()

        val cpuPct = sampleAppCpuPercent()
        val gpuBusy = sampleAdrenoGpuBusyPercent()

        val stat = StatFs(Environment.getDataDirectory().path)
        val storageTotalGb = (stat.blockCountLong * stat.blockSizeLong) / 1_073_741_824f
        val storageFreeGb = (stat.availableBlocksLong * stat.blockSizeLong) / 1_073_741_824f

        val batIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = batIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val batPct = if (level >= 0 && scale > 0) (level * 100) / scale else 0
        val tempC = (batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f

        val thermal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
            when (pm.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "OK"
                PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
                PowerManager.THERMAL_STATUS_MODERATE -> "MOD"
                PowerManager.THERMAL_STATUS_SEVERE -> "HOT"
                PowerManager.THERMAL_STATUS_CRITICAL -> "CRIT"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERG"
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUT"
                else -> "OK"
            }
        } else {
            "N/A"
        }

        if (ramHist.size >= HISTORY_SIZE) ramHist.removeFirst()
        ramHist.addLast(ramPct.toFloat())
        if (cpuHist.size >= HISTORY_SIZE) cpuHist.removeFirst()
        cpuHist.addLast(cpuPct.coerceIn(0f, 100f))
        if (gpuHist.size >= HISTORY_SIZE) gpuHist.removeFirst()
        gpuHist.addLast((gpuBusy ?: 0).coerceIn(0, 100).toFloat())

        val snap = PerfSnapshot(
            sysRamUsedGb = usedGb,
            sysRamTotalGb = totalGb,
            sysRamPercent = ramPct,
            lowMemory = mi.lowMemory,
            appPssMb = appPssMb,
            nativeHeapMb = nativeHeapMb,
            appCpuPercent = cpuPct,
            gpuReadable = gpuBusy != null,
            gpuBusyPercent = gpuBusy ?: 0,
            vlmBackend = vlmBackend,
            storageFreeGb = storageFreeGb,
            storageTotalGb = storageTotalGb,
            batteryPercent = batPct,
            batteryTempC = tempC,
            thermalStatus = thermal,
            lastSttMs = lastSttMs,
            lastActionMs = lastActionMs,
            lastVlmMs = lastVlmMs,
            lastVlmPrefillMs = lastVlmPrefillMs,
            lastVlmTokPerSec = lastVlmTps,
            ramHistory = ramHist.toList(),
            cpuHistory = cpuHist.toList(),
            gpuHistory = gpuHist.toList()
        )
        _snapshot.value = snap
        return snap
    }

    private fun sampleAdrenoGpuBusyPercent(): Int? {
        // Path 1: Qualcomm KGSL direct percentage
        runCatching {
            val f = File("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage")
            if (f.exists() && f.canRead()) {
                val raw = f.readText().trim().replace("%", "").trim()
                return raw.toIntOrNull()?.coerceIn(0, 100)
            }
        }
        // Path 2: Qualcomm KGSL busy/total pair
        runCatching {
            val f = File("/sys/class/kgsl/kgsl-3d0/gpubusy")
            if (f.exists() && f.canRead()) {
                val parts = f.readText().trim().split(Regex("""\s+"""))
                val busy = parts.getOrNull(0)?.toLongOrNull() ?: return null
                val total = parts.getOrNull(1)?.toLongOrNull() ?: return null
                if (total > 0L) return ((busy * 100L) / total).toInt().coerceIn(0, 100)
            }
        }
        return null
    }

    private fun sampleAppCpuPercent(): Float {
        return try {
            val statLine = File("/proc/self/stat").readText()
            val closeParen = statLine.lastIndexOf(')')
            if (closeParen < 0) return 0f
            val fields = statLine.substring(closeParen + 2).split(' ')
            val utime = fields.getOrNull(11)?.toLongOrNull() ?: return 0f
            val stime = fields.getOrNull(12)?.toLongOrNull() ?: return 0f
            val totalTicks = utime + stime
            val nowMs = SystemClock.elapsedRealtime()

            val result = if (prevProcTicks >= 0L && nowMs > prevWallMs) {
                val deltaTicks = (totalTicks - prevProcTicks).coerceAtLeast(0L)
                val deltaSec = (nowMs - prevWallMs) / 1000f
                val cpuSec = deltaTicks / 100f
                ((cpuSec / deltaSec) / numCores * 100f).coerceIn(0f, 100f)
            } else {
                0f
            }
            prevProcTicks = totalTicks
            prevWallMs = nowMs
            result
        } catch (_: Exception) {
            0f
        }
    }
}
