package com.litedive.agent.overlay

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.Color
import android.graphics.PixelFormat
import android.os.Build
import android.os.IBinder
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.litedive.agent.MainActivity
import com.litedive.agent.R
import com.litedive.agent.accessibility.AgentAccessibilityService
import com.litedive.agent.perf.PerfMonitor
import com.litedive.agent.perf.PerfSparklineView
import com.litedive.agent.voice.VoiceEngine
import com.litedive.agent.voice.VoiceState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.Locale

class OverlayService : Service() {

    private lateinit var windowManager: WindowManager
    private lateinit var voiceEngine: VoiceEngine
    private var pillView: View? = null
    private var pillParams: WindowManager.LayoutParams? = null
    private var highlightView: HighlightOverlayView? = null
    private var perfJob: Job? = null
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        voiceEngine = VoiceEngine.getInstance(this)
        createNotificationChannel()
        startForegroundWithSafeType()

        attachHighlightOverlay()
        attachFloatingPill()

        serviceScope.launch {
            AgentAccessibilityService.highlightBounds.collect { rect ->
                highlightView?.showBounds(rect)
            }
        }
        _isRunning.value = true
    }

    private fun startForegroundWithSafeType() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val hasMic = ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
            val types = if (hasMic) {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            } else {
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
            }
            startForeground(NOTIFICATION_ID, notification, types)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_EMERGENCY_STOP -> {
                voiceEngine.stopSession()
                AgentAccessibilityService.instance?.runCommand("stop")
                stopSelf()
            }
            ACTION_STOP_SERVICE -> stopSelf()
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        perfJob?.cancel()
        voiceEngine.stopSession()
        serviceScope.cancel()
        pillView?.let { runCatching { windowManager.removeView(it) } }
        highlightView?.let { runCatching { windowManager.removeView(it) } }
        pillView = null
        pillParams = null
        highlightView = null
        _isRunning.value = false
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun attachHighlightOverlay() {
        val view = HighlightOverlayView(this)
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        )
        highlightView = view
        runCatching { windowManager.addView(view, params) }
    }

    @SuppressLint("ClickableViewAccessibility", "InflateParams")
    private fun attachFloatingPill() {
        val view = LayoutInflater.from(this).inflate(R.layout.overlay_pill, null)
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = 16
            y = 240
        }

        val handle = view.findViewById<TextView>(R.id.pillHandle)
        val btnMic = view.findViewById<Button>(R.id.btnPillMic)
        val btnCmd = view.findViewById<Button>(R.id.btnPillCmd)
        val btnPerf = view.findViewById<Button>(R.id.btnPillPerf)
        val btnDump = view.findViewById<Button>(R.id.btnPillDump)
        val btnStop = view.findViewById<Button>(R.id.btnPillStop)

        val cmdContainer = view.findViewById<LinearLayout>(R.id.pillCmdContainer)
        val etCommand = view.findViewById<EditText>(R.id.etPillCommand)
        val btnSend = view.findViewById<Button>(R.id.btnPillSend)

        val perfContainer = view.findViewById<LinearLayout>(R.id.pillPerfContainer)
        val tvPerfRam = view.findViewById<TextView>(R.id.tvPerfRam)
        val chartRam = view.findViewById<PerfSparklineView>(R.id.chartRam)
        val tvPerfCpu = view.findViewById<TextView>(R.id.tvPerfCpu)
        val chartCpu = view.findViewById<PerfSparklineView>(R.id.chartCpu)
        val tvPerfGpu = view.findViewById<TextView>(R.id.tvPerfGpu)
        val chartGpu = view.findViewById<PerfSparklineView>(R.id.chartGpu)
        val tvPerfDetails = view.findViewById<TextView>(R.id.tvPerfDetails)

        chartRam.setAccentColor(Color.parseColor("#00E5A0"))
        chartCpu.setAccentColor(Color.parseColor("#60A5FA"))
        chartGpu.setAccentColor(Color.parseColor("#FFB020"))

        val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager

        serviceScope.launch {
            VoiceEngine.state.collect { st ->
                when (st) {
                    VoiceState.IDLE -> {
                        btnMic.text = "Mic"
                        btnMic.setBackgroundColor(ContextCompat.getColor(this@OverlayService, R.color.accent_primary))
                    }
                    VoiceState.DOWNLOADING -> {
                        btnMic.text = "DL…"
                        btnMic.setBackgroundColor(ContextCompat.getColor(this@OverlayService, R.color.accent_warn))
                    }
                    VoiceState.LOADING -> {
                        btnMic.text = "Load"
                        btnMic.setBackgroundColor(ContextCompat.getColor(this@OverlayService, R.color.accent_warn))
                    }
                    VoiceState.LISTENING -> {
                        btnMic.text = "REC"
                        btnMic.setBackgroundColor(ContextCompat.getColor(this@OverlayService, R.color.accent_ok))
                    }
                    VoiceState.TRANSCRIBING -> {
                        btnMic.text = "STT"
                        btnMic.setBackgroundColor(ContextCompat.getColor(this@OverlayService, R.color.accent_warn))
                    }
                }
            }
        }

        fun setPerfVisible(visible: Boolean) {
            perfContainer.visibility = if (visible) View.VISIBLE else View.GONE
            perfJob?.cancel()
            if (visible) {
                perfJob = serviceScope.launch {
                    while (isActive) {
                        val s = PerfMonitor.sample(this@OverlayService)
                        val warnTag = if (s.lowMemory) " [LOW]" else ""
                        tvPerfRam.text = String.format(
                            Locale.US,
                            "RAM: %.1f / %.1f GB (%d%%)%s",
                            s.sysRamUsedGb, s.sysRamTotalGb, s.sysRamPercent, warnTag
                        )
                        tvPerfRam.setTextColor(
                            if (s.lowMemory || s.sysRamPercent >= 88) Color.parseColor("#FF4D5E")
                            else Color.parseColor("#00E5A0")
                        )
                        chartRam.update(s.ramHistory, 100f)

                        tvPerfCpu.text = String.format(Locale.US, "LiteDive CPU: %.1f%%", s.appCpuPercent)
                        chartCpu.update(s.cpuHistory, 100f)

                        if (s.gpuReadable) {
                            tvPerfGpu.text = String.format(Locale.US, "GPU (Adreno): %d%% · VLM: %s", s.gpuBusyPercent, s.vlmBackend)
                            chartGpu.visibility = View.VISIBLE
                            chartGpu.update(s.gpuHistory, 100f)
                        } else {
                            tvPerfGpu.text = "GPU: N/A (SELinux) · VLM: ${s.vlmBackend}"
                            chartGpu.visibility = View.GONE
                        }

                        val vlmPart = if (s.lastVlmTokPerSec > 0f) {
                            String.format(Locale.US, "%dms/%.1ft/s", s.lastVlmMs, s.lastVlmTokPerSec)
                        } else {
                            "${s.lastVlmMs}ms"
                        }
                        val npuLine = com.litedive.agent.npu.NpuProbe.lastResult?.shortStatus
                            ?: com.litedive.agent.npu.NpuProbe.run(this@OverlayService).shortStatus
                        tvPerfDetails.text = String.format(
                            Locale.US,
                            "App PSS: %d MB · Native: %d MB\n%s\nStorage: %.1f / %.0f GB free\nBat: %d%% · %.1f°C (%s)\nSTT: %dms · Act: %dms · VLM: %s",
                            s.appPssMb, s.nativeHeapMb,
                            npuLine,
                            s.storageFreeGb, s.storageTotalGb,
                            s.batteryPercent, s.batteryTempC, s.thermalStatus,
                            s.lastSttMs, s.lastActionMs, vlmPart
                        )
                        delay(500L)
                    }
                }
            }
        }

        fun setInputVisible(visible: Boolean) {
            if (visible) {
                cmdContainer.visibility = View.VISIBLE
                params.flags = params.flags and WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE.inv()
                runCatching { windowManager.updateViewLayout(view, params) }
                etCommand.requestFocus()
                etCommand.postDelayed({
                    imm.showSoftInput(etCommand, InputMethodManager.SHOW_IMPLICIT)
                }, 80L)
            } else {
                imm.hideSoftInputFromWindow(etCommand.windowToken, 0)
                cmdContainer.visibility = View.GONE
                params.flags = params.flags or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                runCatching { windowManager.updateViewLayout(view, params) }
            }
        }

        fun submitCommand() {
            val cmd = etCommand.text?.toString().orEmpty().trim()
            if (cmd.isEmpty()) return
            etCommand.setText("")
            setInputVisible(false)
            AgentAccessibilityService.instance?.runCommand(cmd)
        }

        var startX = 0
        var startY = 0
        var touchX = 0f
        var touchY = 0f
        handle.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    startX = params.x
                    startY = params.y
                    touchX = event.rawX
                    touchY = event.rawY
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    params.x = (startX - (event.rawX - touchX).toInt()).coerceAtLeast(0)
                    params.y = (startY + (event.rawY - touchY).toInt()).coerceAtLeast(0)
                    runCatching { windowManager.updateViewLayout(view, params) }
                    true
                }
                else -> false
            }
        }

        // Mode B: Tap Mic to start active session loop; tap again (or say "stop litedive") to stop
        btnMic.setOnClickListener {
            setInputVisible(false)
            val hasMic = ContextCompat.checkSelfPermission(
                this, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
            if (!hasMic) {
                AgentAccessibilityService.appendLog("[STT] Grant microphone permission inside LiteDive first")
                return@setOnClickListener
            }
            if (voiceEngine.isSessionActive) {
                voiceEngine.stopSession()
                AgentAccessibilityService.appendLog("[STT] Mic session OFF (tapped Mic)")
                return@setOnClickListener
            }
            voiceEngine.startSession(serviceScope) { transcript ->
                AgentAccessibilityService.instance?.runCommand(transcript)
            }
        }

        btnCmd.setOnClickListener {
            setInputVisible(cmdContainer.visibility != View.VISIBLE)
        }

        btnPerf.setOnClickListener {
            setPerfVisible(perfContainer.visibility != View.VISIBLE)
        }

        btnSend.setOnClickListener { submitCommand() }

        etCommand.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND || actionId == EditorInfo.IME_ACTION_DONE) {
                submitCommand()
                true
            } else {
                false
            }
        }

        btnDump.setOnClickListener {
            setInputVisible(false)
            AgentAccessibilityService.instance?.runCommand("dump")
        }

        btnStop.setOnClickListener {
            setInputVisible(false)
            voiceEngine.stopSession()
            AgentAccessibilityService.instance?.runCommand("stop")
            stopSelf()
        }

        pillView = view
        pillParams = params
        runCatching { windowManager.addView(view, params) }
    }

    private fun createNotificationChannel() {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "LiteDive Overlay",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Keeps the floating mic, perf monitor, and stop buttons active"
        }
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this, 1,
            Intent(this, OverlayService::class.java).setAction(ACTION_EMERGENCY_STOP),
            PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_litedive)
            .setContentTitle("LiteDive Phase 3 Active")
            .setContentText("Voice session + Perf monitor + Local VLM ready")
            .setOngoing(true)
            .setContentIntent(openIntent)
            .addAction(0, "STOP", stopIntent)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "litedive_overlay"
        private const val NOTIFICATION_ID = 1001
        const val ACTION_EMERGENCY_STOP = "com.litedive.agent.STOP"
        const val ACTION_STOP_SERVICE = "com.litedive.agent.STOP_SERVICE"

        private val _isRunning = MutableStateFlow(false)
        val isRunning: StateFlow<Boolean> = _isRunning.asStateFlow()
    }
}
