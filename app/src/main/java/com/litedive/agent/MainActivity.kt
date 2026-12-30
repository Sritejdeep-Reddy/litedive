package com.litedive.agent

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.inputmethod.EditorInfo
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.litedive.agent.accessibility.AgentAccessibilityService
import com.litedive.agent.databinding.ActivityMainBinding
import com.litedive.agent.overlay.OverlayService
import com.litedive.agent.vlm.VlmEngine
import com.litedive.agent.vlm.VlmModelSpec
import com.litedive.agent.vlm.VlmState
import com.litedive.agent.voice.VoiceEngine
import com.litedive.agent.voice.VoiceState
import kotlinx.coroutines.launch

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var voiceEngine: VoiceEngine
    private lateinit var vlmEngine: VlmEngine

    private val notifPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { _ ->
        startOverlayIfPermitted()
    }

    private val micPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { _ ->
        refreshPermissionBadges()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { v, insets ->
            val bars = insets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars())
            val pad = (16 * resources.displayMetrics.density).toInt()
            v.setPadding(bars.left + pad, bars.top + pad, bars.right + pad, bars.bottom + pad)
            insets
        }
        voiceEngine = VoiceEngine.getInstance(this)
        vlmEngine = VlmEngine.getInstance(this)

        binding.btnEnableA11y.setOnClickListener {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }

        binding.btnEnableOverlay.setOnClickListener {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
        }

        binding.btnEnableMic.setOnClickListener {
            micPermission.launch(Manifest.permission.RECORD_AUDIO)
        }

        binding.btnSwitchStt.setOnClickListener {
            val specs = com.litedive.agent.voice.SttModelSpec.values()
            val curIdx = specs.indexOf(voiceEngine.selectedModel()).coerceAtLeast(0)
            val next = specs[(curIdx + 1) % specs.size]
            voiceEngine.setSelectedModel(next)
            AgentAccessibilityService.appendLog("[STT] Switched model to ${next.displayName}")
            refreshPermissionBadges()
        }

        binding.btnDownloadModel.setOnClickListener {
            if (VoiceEngine.state.value == VoiceState.DOWNLOADING) return@setOnClickListener
            val spec = voiceEngine.selectedModel()
            binding.btnDownloadModel.isEnabled = false
            lifecycleScope.launch {
                voiceEngine.downloadModel(spec) { status ->
                    runOnUiThread { binding.tvModelStatus.text = status }
                }
                binding.btnDownloadModel.isEnabled = true
                refreshPermissionBadges()
            }
        }

        binding.btnSwitchVlm.setOnClickListener {
            val specs = VlmModelSpec.values()
            val curIdx = specs.indexOf(vlmEngine.selectedModel()).coerceAtLeast(0)
            val next = specs[(curIdx + 1) % specs.size]
            vlmEngine.setSelectedModel(next)
            refreshPermissionBadges()
        }

        binding.btnSwitchBackend.setOnClickListener {
            val backends = com.litedive.agent.vlm.VlmBackend.values()
            val curIdx = backends.indexOf(vlmEngine.selectedBackend()).coerceAtLeast(0)
            val next = backends[(curIdx + 1) % backends.size]
            vlmEngine.setSelectedBackend(next)
            AgentAccessibilityService.appendLog("[VLM] Switched backend to ${next.label}")
            refreshPermissionBadges()
        }

        binding.btnDownloadVlm.setOnClickListener {
            if (VlmEngine.state.value == VlmState.DOWNLOADING) return@setOnClickListener
            val spec = vlmEngine.selectedModel()
            binding.btnDownloadVlm.isEnabled = false
            lifecycleScope.launch {
                vlmEngine.downloadModel(spec) { status ->
                    runOnUiThread { binding.tvVlmStatus.text = status }
                }
                binding.btnDownloadVlm.isEnabled = true
                refreshPermissionBadges()
            }
        }

        binding.btnTestMic.setOnClickListener {
            if (!hasMicPermission()) {
                micPermission.launch(Manifest.permission.RECORD_AUDIO)
                return@setOnClickListener
            }
            if (voiceEngine.isSessionActive) {
                voiceEngine.stopSession()
                AgentAccessibilityService.appendLog("[STT] Mic session OFF")
                return@setOnClickListener
            }
            voiceEngine.startSession(lifecycleScope) { transcript ->
                runCommand(transcript)
            }
        }

        binding.btnToggleOverlay.setOnClickListener {
            if (OverlayService.isRunning.value) {
                stopService(Intent(this, OverlayService::class.java))
            } else {
                requestOverlayStart()
            }
        }

        binding.btnRunCmd.setOnClickListener {
            dispatchInputCommand()
        }

        binding.etCommand.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND || actionId == EditorInfo.IME_ACTION_DONE) {
                dispatchInputCommand()
                true
            } else {
                false
            }
        }

        binding.chipOpenSettings.setOnClickListener { runCommand("open settings") }
        binding.chipDump.setOnClickListener { runCommand("dump") }
        binding.chipNpuProbe.setOnClickListener {
            val res = com.litedive.agent.npu.NpuProbe.run(this)
            AgentAccessibilityService.appendLog(res.toDetailedReport())
        }
        binding.chipBench.setOnClickListener {
            binding.chipBench.isEnabled = false
            lifecycleScope.launch {
                val report = com.litedive.agent.vlm.VlmBenchmark.runCpuVsNpu(this@MainActivity, vlmEngine)
                AgentAccessibilityService.appendLog(report)
                binding.chipBench.isEnabled = true
            }
        }
        binding.chipMmproj.setOnClickListener {
            val enableQ40 = !vlmEngine.useMmprojQ40()
            if (!enableQ40) {
                vlmEngine.setUseMmprojQ40(false)
                binding.chipMmproj.text = "mm:Q8_0"
                AgentAccessibilityService.appendLog("[VLM] Switched mmproj to Q8_0")
                return@setOnClickListener
            }
            binding.chipMmproj.isEnabled = false
            lifecycleScope.launch {
                val out = vlmEngine.ensureMmprojQ40()
                if (out != null) {
                    vlmEngine.setUseMmprojQ40(true)
                    binding.chipMmproj.text = "mm:Q4_0"
                } else {
                    vlmEngine.setUseMmprojQ40(false)
                    binding.chipMmproj.text = "mm:Q8_0"
                }
                binding.chipMmproj.isEnabled = true
            }
        }
        binding.chipImgTok.setOnClickListener {
            val next = if (vlmEngine.imageMaxTokens() >= 256) 192 else 256
            vlmEngine.setImageMaxTokens(next)
            binding.chipImgTok.text = "img:$next"
            AgentAccessibilityService.appendLog("[VLM] Set image_max_tokens=$next")
        }
        binding.chipScrollDown.setOnClickListener { runCommand("scroll down") }
        binding.chipBack.setOnClickListener { runCommand("back") }
        binding.chipStop.setOnClickListener { runCommand("stop") }

        binding.btnCopyLog.setOnClickListener {
            val text = binding.tvLog.text?.toString().orEmpty()
            if (text.isBlank()) return@setOnClickListener
            val clipboard = getSystemService(android.content.ClipboardManager::class.java)
            clipboard?.setPrimaryClip(android.content.ClipData.newPlainText("LiteDive Execution Log", text))
            android.widget.Toast.makeText(this, "Execution log copied", android.widget.Toast.LENGTH_SHORT).show()
        }

        binding.btnClearLog.setOnClickListener {
            AgentAccessibilityService.clearLogs()
        }

        observeState()
    }

    override fun onResume() {
        super.onResume()
        refreshPermissionBadges()
    }

    private fun observeState() {
        lifecycleScope.launch {
            AgentAccessibilityService.isConnected.collect { connected ->
                binding.tvA11yStatus.text = if (connected) "Accessibility: ON" else "Accessibility: OFF"
                binding.tvA11yStatus.setTextColor(
                    ContextCompat.getColor(
                        this@MainActivity,
                        if (connected) R.color.accent_ok else R.color.accent_warn
                    )
                )
            }
        }

        lifecycleScope.launch {
            OverlayService.isRunning.collect { running ->
                binding.btnToggleOverlay.text = if (running) "Stop Overlay" else "Start Overlay"
            }
        }

        lifecycleScope.launch {
            VoiceEngine.state.collect { st ->
                binding.btnTestMic.text = when (st) {
                    VoiceState.IDLE -> "Mic Session"
                    VoiceState.DOWNLOADING -> "DL STT…"
                    VoiceState.LOADING -> "Load STT…"
                    VoiceState.LISTENING -> "REC (Tap off)"
                    VoiceState.TRANSCRIBING -> "Decoding…"
                }
            }
        }

        lifecycleScope.launch {
            AgentAccessibilityService.logs.collect { lines ->
                binding.tvLog.text = if (lines.isEmpty()) {
                    "Ready. Download Q4_0 for Hexagon v73 int-HMX, toggle NPU/CPU, and tap Bench CPU/NPU."
                } else {
                    lines.asReversed().joinToString("\n\n")
                }
            }
        }
    }

    private fun hasMicPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            this, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun refreshPermissionBadges() {
        val overlayGranted = Settings.canDrawOverlays(this)
        binding.tvOverlayStatus.text = if (overlayGranted) "Overlay: ON" else "Overlay: OFF"
        binding.tvOverlayStatus.setTextColor(
            ContextCompat.getColor(
                this,
                if (overlayGranted) R.color.accent_ok else R.color.accent_warn
            )
        )

        val micGranted = hasMicPermission()
        binding.tvMicStatus.text = if (micGranted) "Microphone: ON" else "Microphone: OFF"
        binding.tvMicStatus.setTextColor(
            ContextCompat.getColor(
                this,
                if (micGranted) R.color.accent_ok else R.color.accent_warn
            )
        )

        val sttSpec = voiceEngine.selectedModel()
        val sttReady = voiceEngine.isModelReady(sttSpec)
        val vadTag = if (voiceEngine.isVadReady()) "+VAD" else ""
        binding.btnSwitchStt.text = sttSpec.shortName
        if (VoiceEngine.state.value != VoiceState.DOWNLOADING) {
            binding.tvModelStatus.text = if (sttReady) {
                "STT: ${sttSpec.shortName}$vadTag Ready"
            } else {
                "STT: ${sttSpec.shortName} Missing"
            }
            binding.tvModelStatus.setTextColor(
                ContextCompat.getColor(
                    this,
                    if (sttReady) R.color.accent_ok else R.color.accent_warn
                )
            )
            binding.btnDownloadModel.text = if (sttReady) "Ready" else "DL (${sttSpec.approxSizeMb} MB)"
        }

        val spec = vlmEngine.selectedModel()
        val backend = vlmEngine.selectedBackend()
        val vlmReady = vlmEngine.isModelReady(spec)
        binding.btnSwitchVlm.text = spec.shortName
        binding.btnSwitchBackend.text = backend.label
        if (VlmEngine.state.value != VlmState.DOWNLOADING) {
            binding.tvVlmStatus.text = if (vlmReady) "VLM: ${spec.shortName} (${backend.label})" else "VLM: ${spec.shortName} Missing"
            binding.tvVlmStatus.setTextColor(
                ContextCompat.getColor(
                    this,
                    if (vlmReady) R.color.accent_ok else R.color.accent_warn
                )
            )
            binding.btnDownloadVlm.text = if (vlmReady) "Ready" else "DL (${spec.approxSizeMb} MB)"
        }
        binding.chipMmproj.text = if (vlmEngine.useMmprojQ40()) "mm:Q4_0" else "mm:Q8_0"
        binding.chipImgTok.text = "img:${vlmEngine.imageMaxTokens()}"
    }

    private fun requestOverlayStart() {
        if (!Settings.canDrawOverlays(this)) {
            startActivity(
                Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName")
                )
            )
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            notifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            startOverlayIfPermitted()
        }
    }

    private fun startOverlayIfPermitted() {
        if (!Settings.canDrawOverlays(this)) return
        ContextCompat.startForegroundService(this, Intent(this, OverlayService::class.java))
    }

    private fun dispatchInputCommand() {
        val cmd = binding.etCommand.text?.toString().orEmpty().trim()
        if (cmd.isEmpty()) return
        runCommand(cmd)
        binding.etCommand.setText("")
    }

    private fun runCommand(cmd: String) {
        val svc = AgentAccessibilityService.instance
        if (svc == null) {
            AgentAccessibilityService.appendLog("Enable LiteDive Accessibility Service first!")
            return
        }
        svc.runCommand(cmd)
    }
}
