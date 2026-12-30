package com.litedive.agent.router

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import com.litedive.agent.model.CommandResult
import com.litedive.agent.model.ScrollDirection
import com.litedive.agent.model.UiNode
import com.litedive.agent.safety.SafetyGuard
import kotlin.math.min

interface DeviceController {
    val activePackageName: String?
    fun dumpUiTree(): List<UiNode>
    fun tap(x: Int, y: Int, labelForLog: String): Boolean
    fun tapNode(node: UiNode): Boolean
    fun typeText(text: String, submit: Boolean): Boolean
    fun scroll(direction: ScrollDirection): Boolean
    fun globalAction(actionName: String): Boolean
    fun abortAll()
    fun clearAbort()
    fun highlight(bounds: android.graphics.Rect?)
}

/**
 * Zero-AI deterministic command router.
 * Handles global navigation, app launching, scrolling, typing, and fuzzy UI-tree tapping.
 * When no confident match exists, sets needsVlmFallback = true (hook for Phase 3).
 */
class CommandRouter(private val context: Context) {

    private val appAliases = mapOf(
        "maps" to "google maps",
        "yt" to "youtube",
        "camera" to "camera",
        "photos" to "photos",
        "gallery" to "photos",
        "browser" to "chrome",
        "settings" to "settings",
        "dialer" to "phone",
        "calc" to "calculator"
    )

    fun execute(rawCommand: String, controller: DeviceController): CommandResult {
        val startNs = System.nanoTime()
        val elapsed = { (System.nanoTime() - startNs) / 1_000_000L }

        val cmd = normalizeSpokenCommand(rawCommand)
        if (cmd.isEmpty()) {
            return CommandResult(false, "Empty command", elapsed())
        }
        val lower = cmd.lowercase()

        // 1. Emergency abort — always allowed, never blocked
        if (lower in setOf("stop", "cancel", "abort", "halt", "stop now")) {
            controller.abortAll()
            return CommandResult(true, "Aborted active actions", elapsed())
        }
        controller.clearAbort()

        // 2. Global system navigation
        when (lower) {
            "back", "go back" -> {
                val ok = controller.globalAction("BACK")
                return CommandResult(ok, if (ok) "Navigated back" else "Back failed", elapsed())
            }
            "home", "go home" -> {
                val ok = controller.globalAction("HOME")
                return CommandResult(ok, if (ok) "Went home" else "Home failed", elapsed())
            }
            "recents", "recent apps", "switch apps", "overview" -> {
                val ok = controller.globalAction("RECENTS")
                return CommandResult(ok, if (ok) "Opened recents" else "Recents failed", elapsed())
            }
            "notifications", "open notifications" -> {
                val ok = controller.globalAction("NOTIFICATIONS")
                return CommandResult(ok, if (ok) "Opened notifications" else "Notifications failed", elapsed())
            }
            "quick settings", "control center" -> {
                val ok = controller.globalAction("QUICK_SETTINGS")
                return CommandResult(ok, if (ok) "Opened quick settings" else "Quick settings failed", elapsed())
            }
        }

        // 3. UI Tree inspection (useful for debugging & Phase 3 hybrid prompt)
        if (lower in setOf("dump", "inspect", "tree", "list ui")) {
            val nodes = controller.dumpUiTree()
            val preview = nodes
                .filter { it.label.isNotBlank() || it.isClickable || it.isEditable }
                .take(25)
                .joinToString("\n") { it.toCompactLine() }
            val msg = "UI dump (${nodes.size} nodes, pkg=${controller.activePackageName ?: "?"}):\n$preview"
            return CommandResult(true, msg, elapsed())
        }

        // 4. Open app
        val openMatch = Regex("""^(?:open|launch|start)\s+(.+)$""", RegexOption.IGNORE_CASE).find(cmd)
        if (openMatch != null) {
            val query = openMatch.groupValues[1].trim()
            return handleOpenApp(query, elapsed)
        }

        // 5. Scroll / Swipe
        val scrollMatch = Regex("""^(?:scroll|swipe)\s+(up|down|left|right)$""", RegexOption.IGNORE_CASE).find(cmd)
        if (scrollMatch != null) {
            val dir = ScrollDirection.valueOf(scrollMatch.groupValues[1].uppercase())
            val blockReason = SafetyGuard.checkActionAllowed(null, controller.activePackageName)
            if (blockReason != null) {
                return CommandResult(false, blockReason, elapsed())
            }
            val ok = controller.scroll(dir)
            return CommandResult(ok, if (ok) "Scrolled ${dir.name.lowercase()}" else "Scroll failed", elapsed())
        }

        // 6. Type / Search
        val typeMatch = Regex("""^(type|enter|write|search(?:\s+for)?)\s+(.+)$""", RegexOption.IGNORE_CASE).find(cmd)
        if (typeMatch != null) {
            val verb = typeMatch.groupValues[1].lowercase()
            val payload = typeMatch.groupValues[2].trim()
            val submit = verb.startsWith("search")
            val blockReason = SafetyGuard.checkActionAllowed(null, controller.activePackageName)
            if (blockReason != null) {
                return CommandResult(false, blockReason, elapsed())
            }
            val ok = controller.typeText(payload, submit)
            return CommandResult(
                ok,
                if (ok) "${if (submit) "Searched" else "Typed"} \"$payload\"" else "No editable field found",
                elapsed(),
                needsVlmFallback = !ok
            )
        }

        // 7. Tap / Click / Press by visible label
        val tapMatch = Regex("""^(?:tap|click|press|select|hit)\s+(.+)$""", RegexOption.IGNORE_CASE).find(cmd)
        val rawTapQuery = tapMatch?.groupValues?.get(1)?.trim() ?: cmd
        val tapQuery = stripTapFillers(rawTapQuery)

        val nodes = controller.dumpUiTree()
        val best = findBestMatchingNode(nodes, tapQuery)
            ?: if (tapQuery != rawTapQuery) findBestMatchingNode(nodes, rawTapQuery) else null
        if (best == null) {
            return CommandResult(
                success = false,
                message = "No UI node matched \"$tapQuery\" — ready for Phase 3 VLM fallback",
                elapsedMs = elapsed(),
                needsVlmFallback = true
            )
        }

        val blockReason = SafetyGuard.checkActionAllowed(best.first, controller.activePackageName)
        if (blockReason != null) {
            return CommandResult(false, blockReason, elapsed(), highlightBounds = best.first.bounds)
        }

        controller.highlight(best.first.bounds)
        val ok = controller.tapNode(best.first)
        return CommandResult(
            success = ok,
            message = if (ok) {
                "Tapped \"${best.first.label.ifBlank { best.first.viewId }}\" (score=${best.second}) at (${best.first.centerX},${best.first.centerY})"
            } else {
                "Failed to tap \"${best.first.label}\""
            },
            elapsedMs = elapsed(),
            highlightBounds = best.first.bounds
        )
    }

    private fun handleOpenApp(query: String, elapsed: () -> Long): CommandResult {
        val pm = context.packageManager
        val cleaned = query
            .trim()
            .replace(Regex("""[,.:;!?]+$"""), "")
            .replace(Regex("""^(?:the|my|app)\s+""", RegexOption.IGNORE_CASE), "")
            .lowercase()
        val normalized = appAliases[cleaned] ?: cleaned

        val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val resolveInfos = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.queryIntentActivities(launcherIntent, PackageManager.ResolveInfoFlags.of(0))
        } else {
            @Suppress("DEPRECATION")
            pm.queryIntentActivities(launcherIntent, 0)
        }

        val scored = resolveInfos.mapNotNull { ri ->
            val label = ri.loadLabel(pm).toString()
            val pkg = ri.activityInfo.packageName
            val score = scoreTextMatch(normalized, label.lowercase())
                .coerceAtLeast(scoreTextMatch(normalized, pkg.substringAfterLast('.').lowercase()) - 5)
            // Require a strong match so partial junk tokens (e.g. "chat") never launch ChatGPT
            if (score >= 60) Triple(pkg, label, score) else null
        }.maxByOrNull { it.third }

        if (scored == null) {
            return CommandResult(false, "App \"$cleaned\" not found", elapsed(), needsVlmFallback = true)
        }

        val (pkg, label, _) = scored
        if (SafetyGuard.isPackageBlocked(pkg)) {
            return CommandResult(false, "Blocked by SafetyGuard: protected app \"$label\" ($pkg)", elapsed())
        }

        val launch = pm.getLaunchIntentForPackage(pkg)
            ?: return CommandResult(false, "No launch intent for \"$label\"", elapsed())

        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        context.startActivity(launch)
        return CommandResult(true, "Opened $label", elapsed())
    }

    companion object {
        // Split on commas as well as ;, &&, "then", and "and"
        private val chainDelimiterRegex = Regex("""\s*(?:,|;|&&|\bthen\b|\band\b)\s*""", RegexOption.IGNORE_CASE)

        private val tapFillerWords = setOf(
            "on", "the", "a", "an", "chat", "contact", "person", "button", "tab", "item", "option", "called", "named"
        )

        fun normalizeSpokenCommand(rawCommand: String): String {
            var s = rawCommand.trim()
                .replace(Regex("""[.,!?;:]+$"""), "")
                .replace(Regex("""\s+"""), " ")
                .trim()
            if (s.isEmpty()) return s

            // Single-phoneme clipped-onset & homophone fixes for short voice commands
            s = s.replace(
                Regex("""^(?:wipe|swype|pipe|white|quite|spike|snipe)\s+(up|down|left|right)$""", RegexOption.IGNORE_CASE),
                "swipe $1"
            )
            s = s.replace(
                Regex("""^(?:school|scrawl|stroll|crawl|skroll)\s+(up|down|left|right)$""", RegexOption.IGNORE_CASE),
                "scroll $1"
            )
            s = s.replace(Regex("""^(?:go\s+)?(?:bach|bag|bck)$""", RegexOption.IGNORE_CASE), "go back")
            s = s.replace(Regex("""^go\s+hom$""", RegexOption.IGNORE_CASE), "go home")
            s = s.replace(
                Regex("""^(open|launch|start)\s+(?:what(?:'s|s)?\s*up|what\s+app|watsapp|whats\s+app)$""", RegexOption.IGNORE_CASE),
                "$1 whatsapp"
            )
            return s
        }

        fun splitSteps(rawCommand: String): List<String> {
            return rawCommand.trim()
                .split(chainDelimiterRegex)
                .map { it.trim().replace(Regex("""^[.,!?;:]+|[.,!?;:]+$"""), "").trim() }
                .filter { it.isNotEmpty() }
        }

        fun stripTapFillers(rawQuery: String): String {
            val tokens = rawQuery.trim()
                .replace(Regex("""[.,!?;:]+$"""), "")
                .split(Regex("""\s+"""))
                .filter { it.isNotBlank() }
            val filtered = tokens.filterNot { it.lowercase() in tapFillerWords }
            return if (filtered.isNotEmpty()) filtered.joinToString(" ") else rawQuery.trim()
        }

        fun findBestMatchingNode(nodes: List<UiNode>, query: String): Pair<UiNode, Int>? {
            val q = query.trim().lowercase()
            if (q.isEmpty()) return null

            return nodes.mapNotNull { node ->
                val label = node.label.lowercase()
                val viewIdTail = node.viewId.substringAfter('/').lowercase().replace('_', ' ')
                var score = maxOf(
                    scoreTextMatch(q, label),
                    if (viewIdTail.isNotBlank()) scoreTextMatch(q, viewIdTail) - 10 else 0
                )
                if (score <= 0) return@mapNotNull null

                // Prefer clickable/editable nodes and smaller targeted bounds
                if (node.isClickable || node.isEditable) score += 20
                val area = node.bounds.width().toLong() * node.bounds.height().toLong()
                if (area in 1..400_000L) score += 5
                if (node.bounds.isEmpty) return@mapNotNull null

                node to score
            }.maxByOrNull { it.second }
        }

        fun scoreTextMatch(query: String, candidate: String): Int {
            if (candidate.isBlank() || query.isBlank()) return 0
            if (candidate == query) return 100
            if (candidate.startsWith(query)) return 85
            if (candidate.contains(query)) return 70

            val qTokens = query.split(Regex("""\s+""")).filter { it.length >= 2 }
            val cTokens = candidate.split(Regex("""[\s_\-/]+""")).filter { it.isNotEmpty() }
            if (qTokens.isEmpty() || cTokens.isEmpty()) return 0

            val matched = qTokens.count { qt ->
                cTokens.any { ct -> ct == qt || ct.startsWith(qt) || levenshtein(qt, ct) <= 1 && min(qt.length, ct.length) >= 4 }
            }
            if (matched == 0) return 0
            return (matched * 55) / qTokens.size
        }

        private fun levenshtein(a: String, b: String): Int {
            if (a == b) return 0
            if (a.isEmpty()) return b.length
            if (b.isEmpty()) return a.length
            val prev = IntArray(b.length + 1) { it }
            val curr = IntArray(b.length + 1)
            for (i in 1..a.length) {
                curr[0] = i
                for (j in 1..b.length) {
                    val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                    curr[j] = minOf(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
                }
                curr.copyInto(prev)
            }
            return prev[b.length]
        }
    }
}
