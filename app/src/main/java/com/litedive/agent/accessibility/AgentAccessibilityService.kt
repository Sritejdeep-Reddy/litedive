package com.litedive.agent.accessibility

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.litedive.agent.model.CommandResult
import com.litedive.agent.model.ScrollDirection
import com.litedive.agent.model.UiNode
import com.litedive.agent.perf.PerfMonitor
import com.litedive.agent.router.CommandRouter
import com.litedive.agent.router.DeviceController
import com.litedive.agent.safety.SafetyGuard
import com.litedive.agent.vlm.VlmEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean

class AgentAccessibilityService : AccessibilityService(), DeviceController {

    private lateinit var router: CommandRouter
    private lateinit var vlmEngine: VlmEngine
    private val cancelled = AtomicBoolean(false)
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var activeChainJob: Job? = null

    @Volatile
    private var lastPackageName: String? = null

    override val activePackageName: String?
        get() = rootInActiveWindow?.packageName?.toString() ?: lastPackageName

    override fun onServiceConnected() {
        super.onServiceConnected()
        router = CommandRouter(this)
        vlmEngine = VlmEngine.getInstance(this)
        instance = this
        _isConnected.value = true
        appendLog("AccessibilityService connected (Phase 3: Fast + Voice + Local VLM)")
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString()
        if (!pkg.isNullOrBlank() && pkg != packageName) {
            lastPackageName = pkg
        }
    }

    override fun onInterrupt() {
        abortAll()
        appendLog("AccessibilityService interrupted")
    }

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        serviceScope.cancel()
        _isConnected.value = false
        if (instance === this) instance = null
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        serviceScope.cancel()
        _isConnected.value = false
        if (instance === this) instance = null
        super.onDestroy()
    }

    fun runCommand(command: String): CommandResult {
        val steps = CommandRouter.splitSteps(command)
        if (steps.isEmpty()) {
            return CommandResult(false, "Empty command", 0L)
        }
        // Always handle stop immediately
        if (steps.size == 1 && steps[0].lowercase() in setOf("stop", "cancel", "abort", "halt", "stop now", "stop litedive")) {
            val result = router.execute("stop", this)
            PerfMonitor.recordAction(result.elapsedMs)
            appendLog("[OK ${result.elapsedMs}ms] \"${steps[0]}\" -> ${result.message}")
            return result
        }

        activeChainJob?.cancel()
        clearAbort()

        if (steps.size == 1) {
            val single = steps[0]

            // Explicit visual question routes straight to Phase 3 VLM
            if (isVisualQuery(single)) {
                dispatchVlmFallback(single)
                return CommandResult(true, "Capturing screen for ${vlmEngine.selectedModel().displayName}…", 0L)
            }

            val searchMatch = Regex("""^search(?:\s+for)?\s+(.+)$""", RegexOption.IGNORE_CASE).find(single)
            if (searchMatch != null) {
                val query = searchMatch.groupValues[1].trim()
                val res = router.execute(single, this)
                PerfMonitor.recordAction(res.elapsedMs)
                if (!res.success && res.needsVlmFallback) {
                    appendLog("[AUTO] No input field open — trying \"tap search\" then typing \"$query\"")
                    val tapRes = router.execute("tap search", this)
                    if (tapRes.success) {
                        activeChainJob = serviceScope.launch {
                            val retry = waitAndRetrySearch(single)
                            PerfMonitor.recordAction(retry.elapsedMs)
                            val st = if (retry.success) "OK" else "ERR"
                            appendLog("[$st ${retry.elapsedMs}ms] \"$single\" -> ${retry.message}")
                        }
                        return CommandResult(true, "Tapped search bar, entering \"$query\"…", res.elapsedMs, tapRes.highlightBounds)
                    }
                }
                val status = if (res.success) "OK" else if (res.needsVlmFallback) "VLM?" else "ERR"
                appendLog("[$status ${res.elapsedMs}ms] \"$single\" -> ${res.message}")
                if (res.needsVlmFallback && vlmEngine.isModelReady()) {
                    dispatchVlmFallback(single)
                }
                return res
            }

            val result = router.execute(single, this)
            PerfMonitor.recordAction(result.elapsedMs)
            val status = if (result.success) "OK" else if (result.needsVlmFallback) "VLM?" else "ERR"
            appendLog("[$status ${result.elapsedMs}ms] \"$single\" -> ${result.message}")
            if (result.needsVlmFallback && vlmEngine.isModelReady()) {
                dispatchVlmFallback(single)
            }
            return result
        }

        // Multi-step chain execution — zero blind delays; poll only until the target screen/node appears
        appendLog("[CHAIN] Running ${steps.size} steps: ${steps.joinToString(" -> ")}")
        activeChainJob = serviceScope.launch {
            for ((idx, step) in steps.withIndex()) {
                if (cancelled.get()) {
                    appendLog("[CHAIN] Aborted before step ${idx + 1}: \"$step\"")
                    return@launch
                }
                val prevPkg = activePackageName
                var result = router.execute(step, this@AgentAccessibilityService)
                val searchMatch = Regex("""^search(?:\s+for)?\s+(.+)$""", RegexOption.IGNORE_CASE).find(step)
                if (!result.success && result.needsVlmFallback && searchMatch != null) {
                    val tapRes = router.execute("tap search", this@AgentAccessibilityService)
                    appendLog("[${if (tapRes.success) "OK" else "ERR"} ${tapRes.elapsedMs}ms] (auto) \"tap search\" -> ${tapRes.message}")
                    if (tapRes.success) {
                        result = waitAndRetrySearch(step)
                    }
                }
                val status = if (result.success) "OK" else if (result.needsVlmFallback) "VLM?" else "ERR"
                appendLog("[$status ${result.elapsedMs}ms] (${idx + 1}/${steps.size}) \"$step\" -> ${result.message}")
                if (!result.success) {
                    appendLog("[CHAIN] Stopped at step ${idx + 1}")
                    return@launch
                }
                if (idx < steps.lastIndex) {
                    val isAppLaunch = Regex("""^(?:open|launch|start)\s+""", RegexOption.IGNORE_CASE).containsMatchIn(step)
                    if (isAppLaunch) {
                        // Return the instant the foreground package changes (up to 1.5s cap)
                        waitForPackageChange(prevPkg)
                    }
                }
            }
            appendLog("[CHAIN] Completed ${steps.size} steps")
        }
        return CommandResult(true, "Running ${steps.size} chained steps…", 0L)
    }

    private suspend fun waitForPackageChange(previousPkg: String?, timeoutMs: Long = 1500L) {
        val start = System.currentTimeMillis()
        while (System.currentTimeMillis() - start < timeoutMs) {
            if (cancelled.get()) return
            val cur = activePackageName
            if (cur != null && cur != previousPkg && cur != packageName) return
            delay(40L)
        }
    }

    private suspend fun waitAndRetrySearch(step: String, timeoutMs: Long = 800L): CommandResult {
        val start = System.currentTimeMillis()
        var last = router.execute(step, this)
        while (!last.success && System.currentTimeMillis() - start < timeoutMs) {
            if (cancelled.get()) return last
            delay(40L)
            last = router.execute(step, this)
        }
        return last
    }

    private fun isVisualQuery(cmd: String): Boolean {
        val lower = cmd.lowercase().trim()
        return lower.startsWith("ask ") ||
            lower.startsWith("see ") ||
            lower.startsWith("look ") ||
            lower.startsWith("what ") ||
            lower.startsWith("which ") ||
            lower.startsWith("read ")
    }

    private var activeVlmJob: Job? = null

    private fun dispatchVlmFallback(task: String) {
        if (!vlmEngine.isModelReady()) {
            appendLog("[VLM] Not downloaded yet — open LiteDive to download Sico-GUI-0.8B")
            return
        }
        activeVlmJob?.cancel()
        captureScreenForVlm(maxEdgePx = 560) { bmp ->
            if (bmp == null) {
                appendLog("[VLM ERR] Screenshot capture failed")
                return@captureScreenForVlm
            }
            activeVlmJob?.cancel()
            activeVlmJob = serviceScope.launch {
                try {
                    val action = vlmEngine.analyzeScreenshot(bmp, task)
                    if (cancelled.get() || action == null) return@launch
                    when (action.type) {
                        "tap" -> {
                            val xNorm = action.xNorm ?: return@launch
                            val yNorm = action.yNorm ?: return@launch
                            val dm = resources.displayMetrics
                            val px = ((xNorm.coerceIn(0, 1000) / 1000f) * dm.widthPixels).toInt()
                            val py = ((yNorm.coerceIn(0, 1000) / 1000f) * dm.heightPixels).toInt()
                            val rect = Rect((px - 42).coerceAtLeast(0), (py - 42).coerceAtLeast(0), px + 42, py + 42)
                            highlight(rect)
                            tap(px, py, "VLM($xNorm,$yNorm)")
                            appendLog("[VLM TAP] ($px, $py) from norm ($xNorm, $yNorm)")
                        }
                        "type" -> action.text?.let { typeText(it, submit = false) }
                        "scroll" -> {
                            val dir = runCatching { ScrollDirection.valueOf((action.direction ?: "DOWN").uppercase()) }.getOrNull() ?: ScrollDirection.DOWN
                            scroll(dir)
                        }
                        "navigate" -> action.direction?.let { globalAction(it) }
                        "answer" -> appendLog("[VLM ANSWER] ${action.text.orEmpty()}")
                        else -> appendLog("[VLM] Raw: ${action.raw}")
                    }
                } finally {
                    if (!bmp.isRecycled) bmp.recycle()
                }
            }
        }
    }

    override fun dumpUiTree(): List<UiNode> {
        val root = rootInActiveWindow ?: return emptyList()
        val result = mutableListOf<UiNode>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)

        var nextId = 0
        val maxNodes = 250

        while (queue.isNotEmpty() && nextId < maxNodes) {
            val node = queue.removeFirst()
            val rect = Rect()
            node.getBoundsInScreen(rect)

            val text = node.text?.toString().orEmpty()
            val desc = node.contentDescription?.toString().orEmpty()
            val viewId = node.viewIdResourceName.orEmpty()
            val pkg = node.packageName?.toString().orEmpty()
            val cls = node.className?.toString().orEmpty()

            // Never match LiteDive's own Execution Log text (avoids self-tapping "[STT ...] ...")
            val isOwnLogView = pkg == packageName && viewId.endsWith(":id/tvLog")
            if (!isOwnLogView && !rect.isEmpty && (text.isNotBlank() || desc.isNotBlank() || node.isClickable || node.isEditable || node.isScrollable)) {
                result.add(
                    UiNode(
                        id = nextId++,
                        text = text,
                        contentDescription = desc,
                        className = cls,
                        viewId = viewId,
                        packageName = pkg,
                        bounds = rect,
                        isClickable = node.isClickable,
                        isEditable = node.isEditable,
                        isScrollable = node.isScrollable,
                        isFocused = node.isFocused || node.isAccessibilityFocused
                    )
                )
            }

            for (i in 0 until node.childCount) {
                val child = node.getChild(i) ?: continue
                if (child.isVisibleToUser) {
                    queue.add(child)
                }
            }
        }
        return result
    }

    override fun tap(x: Int, y: Int, labelForLog: String): Boolean {
        if (cancelled.get()) return false
        val block = SafetyGuard.checkActionAllowed(null, activePackageName)
        if (block != null) {
            appendLog(block)
            return false
        }
        val path = Path().apply { moveTo(x.toFloat(), y.toFloat()) }
        val stroke = GestureDescription.StrokeDescription(path, 0, 60)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        return dispatchGesture(gesture, null, null)
    }

    override fun tapNode(node: UiNode): Boolean {
        if (cancelled.get()) return false
        val block = SafetyGuard.checkActionAllowed(node, activePackageName)
        if (block != null) {
            appendLog(block)
            return false
        }

        // First try direct ACTION_CLICK on a matching accessible node (fastest path)
        val root = rootInActiveWindow
        if (root != null) {
            val matched = findRawNodeByBounds(root, node.bounds)
            if (matched != null) {
                var target: AccessibilityNodeInfo? = matched
                while (target != null && !target.isClickable) {
                    target = target.parent
                }
                if (target != null && target.performAction(AccessibilityNodeInfo.ACTION_CLICK)) {
                    return true
                }
            }
        }
        // Fallback to gesture tap at center coordinates
        return tap(node.centerX, node.centerY, node.label)
    }

    override fun typeText(text: String, submit: Boolean): Boolean {
        if (cancelled.get()) return false
        val block = SafetyGuard.checkActionAllowed(null, activePackageName)
        if (block != null) {
            appendLog(block)
            return false
        }
        val root = rootInActiveWindow ?: return false
        val editable = findFocusedOrFirstEditable(root) ?: return false

        editable.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        val typed = editable.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        if (typed && submit && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            editable.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
        }
        return typed
    }

    override fun scroll(direction: ScrollDirection): Boolean {
        if (cancelled.get()) return false

        // 1. Prefer native accessibility scroll on the largest visible scrollable container
        val root = rootInActiveWindow
        val scrollableNode = if (root != null) findLargestScrollable(root) else null
        if (scrollableNode != null && (direction == ScrollDirection.UP || direction == ScrollDirection.DOWN)) {
            val action = if (direction == ScrollDirection.DOWN) {
                AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
            } else {
                AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
            }
            if (scrollableNode.performAction(action)) {
                return true
            }
        }

        // 2. Gesture fallback strictly inside the scrollable node (or safe 36%-72% vertical band)
        val dm = resources.displayMetrics
        val bounds = Rect()
        val hasNodeBounds = scrollableNode != null && run {
            scrollableNode.getBoundsInScreen(bounds)
            bounds.width() > 80 && bounds.height() > 160
        }

        val cx = if (hasNodeBounds) bounds.exactCenterX() else dm.widthPixels / 2f
        val topY = if (hasNodeBounds) bounds.top + bounds.height() * 0.22f else dm.heightPixels * 0.36f
        val botY = if (hasNodeBounds) bounds.top + bounds.height() * 0.78f else dm.heightPixels * 0.72f
        val leftX = if (hasNodeBounds) bounds.left + bounds.width() * 0.20f else dm.widthPixels * 0.20f
        val rightX = if (hasNodeBounds) bounds.left + bounds.width() * 0.80f else dm.widthPixels * 0.80f

        val (startX, startY, endX, endY) = when (direction) {
            ScrollDirection.DOWN -> listOf(cx, botY, cx, topY)
            ScrollDirection.UP -> listOf(cx, topY, cx, botY)
            ScrollDirection.RIGHT -> listOf(rightX, (topY + botY) / 2f, leftX, (topY + botY) / 2f)
            ScrollDirection.LEFT -> listOf(leftX, (topY + botY) / 2f, rightX, (topY + botY) / 2f)
        }

        val path = Path().apply {
            moveTo(startX, startY)
            lineTo(endX, endY)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0, 260)
        return dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
    }

    private fun findLargestScrollable(root: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var best: AccessibilityNodeInfo? = null
        var bestArea = 0L
        val rect = Rect()
        var visited = 0
        while (queue.isNotEmpty() && visited++ < 250) {
            val node = queue.removeFirst()
            if (node.isScrollable && node.isVisibleToUser) {
                node.getBoundsInScreen(rect)
                val area = rect.width().toLong() * rect.height().toLong()
                if (area > bestArea) {
                    bestArea = area
                    best = node
                }
            }
            for (i in 0 until node.childCount) {
                node.getChild(i)?.let { queue.add(it) }
            }
        }
        return best
    }

    override fun globalAction(actionName: String): Boolean {
        val id = when (actionName.uppercase()) {
            "BACK" -> GLOBAL_ACTION_BACK
            "HOME" -> GLOBAL_ACTION_HOME
            "RECENTS" -> GLOBAL_ACTION_RECENTS
            "NOTIFICATIONS" -> GLOBAL_ACTION_NOTIFICATIONS
            "QUICK_SETTINGS" -> GLOBAL_ACTION_QUICK_SETTINGS
            else -> return false
        }
        return performGlobalAction(id)
    }

    override fun abortAll() {
        cancelled.set(true)
        activeChainJob?.cancel()
        activeChainJob = null
        activeVlmJob?.cancel()
        activeVlmJob = null
        _highlightBounds.value = null
    }

    override fun clearAbort() {
        cancelled.set(false)
    }

    override fun highlight(bounds: Rect?) {
        _highlightBounds.value = bounds?.let { Rect(it) }
    }

    /**
     * Phase 3 hook: captures a screenshot via AccessibilityService without MediaProjection dialog.
     */
    fun captureScreenForVlm(maxEdgePx: Int = 640, onResult: (Bitmap?) -> Unit) {
        takeScreenshot(
            Display.DEFAULT_DISPLAY,
            mainExecutor,
            object : TakeScreenshotCallback {
                override fun onSuccess(screenshot: ScreenshotResult) {
                    try {
                        val hw = Bitmap.wrapHardwareBuffer(screenshot.hardwareBuffer, screenshot.colorSpace)
                        val sw = hw?.copy(Bitmap.Config.ARGB_8888, false)
                        screenshot.hardwareBuffer.close()
                        if (sw == null) {
                            onResult(null)
                            return
                        }
                        val scale = maxEdgePx.toFloat() / maxOf(sw.width, sw.height).toFloat()
                        val scaled = if (scale < 1f) {
                            Bitmap.createScaledBitmap(
                                sw,
                                (sw.width * scale).toInt().coerceAtLeast(1),
                                (sw.height * scale).toInt().coerceAtLeast(1),
                                true
                            )
                        } else {
                            sw
                        }
                        onResult(scaled)
                    } catch (e: Exception) {
                        Log.e(TAG, "Failed to process screenshot", e)
                        onResult(null)
                    }
                }

                override fun onFailure(errorCode: Int) {
                    Log.w(TAG, "takeScreenshot failed: errorCode=$errorCode")
                    onResult(null)
                }
            }
        )
    }

    private fun findRawNodeByBounds(root: AccessibilityNodeInfo, target: Rect): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        val rect = Rect()
        var visited = 0
        while (queue.isNotEmpty() && visited++ < 250) {
            val node = queue.removeFirst()
            node.getBoundsInScreen(rect)
            if (rect == target) return node
            for (i in 0 until node.childCount) {
                node.getChild(i)?.let { queue.add(it) }
            }
        }
        return null
    }

    private fun findFocusedOrFirstEditable(root: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var firstEditable: AccessibilityNodeInfo? = null
        var visited = 0
        while (queue.isNotEmpty() && visited++ < 250) {
            val node = queue.removeFirst()
            if (node.isEditable && node.isVisibleToUser) {
                if (node.isFocused || node.isAccessibilityFocused) return node
                if (firstEditable == null) firstEditable = node
            }
            for (i in 0 until node.childCount) {
                node.getChild(i)?.let { queue.add(it) }
            }
        }
        return firstEditable
    }

    companion object {
        private const val TAG = "LiteDiveA11y"

        @Volatile
        var instance: AgentAccessibilityService? = null
            private set

        private val _isConnected = MutableStateFlow(false)
        val isConnected: StateFlow<Boolean> = _isConnected.asStateFlow()

        private val _logs = MutableStateFlow<List<String>>(emptyList())
        val logs: StateFlow<List<String>> = _logs.asStateFlow()

        private val _highlightBounds = MutableStateFlow<Rect?>(null)
        val highlightBounds: StateFlow<Rect?> = _highlightBounds.asStateFlow()

        fun appendLog(line: String) {
            Log.i(TAG, line)
            val updated = (_logs.value + line).takeLast(40)
            _logs.value = updated
        }

        fun clearLogs() {
            _logs.value = emptyList()
        }
    }
}
