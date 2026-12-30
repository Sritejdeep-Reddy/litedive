package com.litedive.agent

import com.litedive.agent.router.CommandRouter
import com.litedive.agent.safety.SafetyGuard
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SafetyAndRouterTest {

    @Test
    fun blocksIndianPaymentAndBankingApps() {
        assertTrue(SafetyGuard.isPackageBlocked("com.google.android.apps.nbu.paisa.user"))
        assertTrue(SafetyGuard.isPackageBlocked("com.phonepe.app"))
        assertTrue(SafetyGuard.isPackageBlocked("net.one97.paytm"))
        assertTrue(SafetyGuard.isPackageBlocked("in.org.npci.upiapp"))
        assertTrue(SafetyGuard.isPackageBlocked("com.hdfc.bank.mobile"))
    }

    @Test
    fun allowsNormalApps() {
        assertFalse(SafetyGuard.isPackageBlocked("com.android.settings"))
        assertFalse(SafetyGuard.isPackageBlocked("com.google.android.apps.maps"))
        assertFalse(SafetyGuard.isPackageBlocked("com.litedive.agent"))
        // Should not false-positive on "display" containing "pay"
        assertFalse(SafetyGuard.isPackageBlocked("com.nothing.display.settings"))
    }

    @Test
    fun scoresTextMatchesCorrectly() {
        assertTrue(CommandRouter.scoreTextMatch("settings", "settings") == 100)
        assertTrue(CommandRouter.scoreTextMatch("maps", "google maps") >= 70)
        assertTrue(CommandRouter.scoreTextMatch("wi-fi", "wifi") >= 0)
        assertTrue(CommandRouter.scoreTextMatch("search", "search restaurants") >= 80)
        assertTrue(CommandRouter.scoreTextMatch("zzzzzz", "battery") == 0)
    }

    @Test
    fun checkActionAllowedBlocksPaymentLabels() {
        val payMsg = SafetyGuard.checkActionAllowed(
            node = null,
            activePackage = "com.phonepe.app"
        )
        assertNotNull(payMsg)

        val safeMsg = SafetyGuard.checkActionAllowed(
            node = null,
            activePackage = "com.android.settings"
        )
        assertNull(safeMsg)
    }

    @Test
    fun splitsChainedCommands() {
        val steps = CommandRouter.splitSteps("open maps and search mumbai")
        assertTrue(steps == listOf("open maps", "search mumbai"))

        val multi = CommandRouter.splitSteps("open maps; tap search then search mumbai && back")
        assertTrue(multi == listOf("open maps", "tap search", "search mumbai", "back"))
    }

    @Test
    fun normalizesVoiceTranscript() {
        assertTrue(
            com.litedive.agent.voice.VoiceEngine.normalizeTranscript("  Open maps and search Mumbai. ") ==
                "Open maps and search Mumbai"
        )
        assertTrue(
            com.litedive.agent.voice.VoiceEngine.normalizeTranscript("Stop!") == "Stop"
        )
    }

    @Test
    fun detectsStopLitedivePhrase() {
        assertTrue(com.litedive.agent.voice.VoiceEngine.isStopSessionPhrase("stop litedive"))
        assertTrue(com.litedive.agent.voice.VoiceEngine.isStopSessionPhrase("please stop lite dive now"))
        assertFalse(com.litedive.agent.voice.VoiceEngine.isStopSessionPhrase("open maps"))
    }

    @Test
    fun parsesVlmJsonAction() {
        val tap = com.litedive.agent.vlm.VlmEngine.parseAction("Thinking... {\"action\":\"tap\",\"x\":420,\"y\":680}")
        assertTrue(tap.type == "tap")
        assertTrue(tap.xNorm == 420)
        assertTrue(tap.yNorm == 680)

        val ans = com.litedive.agent.vlm.VlmEngine.parseAction("{\"action\":\"answer\",\"text\":\"Ramen is 250\"}")
        assertTrue(ans.type == "answer")
        assertTrue(ans.text == "Ramen is 250")

        val shortAns = com.litedive.agent.vlm.VlmEngine.parseAction("{\n  \"answer\": \"Miso Ramen Rs 220\"\n}")
        assertTrue(shortAns.type == "answer")
        assertTrue(shortAns.text == "Miso Ramen Rs 220")

        val thinkAns = com.litedive.agent.vlm.VlmEngine.parseAction("<think>step 1</think>{\"answer\":\"Miso Ramen\"}")
        assertTrue(thinkAns.type == "answer")
        assertTrue(thinkAns.text == "Miso Ramen")
    }

    @Test
    fun splitsCommaChainedCommandsAndStripsFillers() {
        val steps = CommandRouter.splitSteps("open WhatsApp, click on chat krish.")
        assertTrue(steps == listOf("open WhatsApp", "click on chat krish"))

        assertTrue(CommandRouter.stripTapFillers("on chat krish") == "krish")
        assertTrue(CommandRouter.stripTapFillers("the search button") == "search")
    }

    @Test
    fun normalizesClippedSpokenCommandsWithoutFalsePositives() {
        assertTrue(CommandRouter.normalizeSpokenCommand("Wipe right.") == "swipe right")
        assertTrue(CommandRouter.normalizeSpokenCommand("Wipe up") == "swipe up")
        assertTrue(CommandRouter.normalizeSpokenCommand("swype left") == "swipe left")
        assertTrue(CommandRouter.normalizeSpokenCommand("school down") == "scroll down")
        assertTrue(CommandRouter.normalizeSpokenCommand("go bach") == "go back")
        assertTrue(CommandRouter.normalizeSpokenCommand("open what's up") == "open whatsapp")
        // Non-directional words must remain untouched
        assertTrue(CommandRouter.normalizeSpokenCommand("wipe clean") == "wipe clean")
        assertTrue(CommandRouter.normalizeSpokenCommand("white background") == "white background")
    }

    @Test
    fun floatRingBufferKeepsMostRecentSamples() {
        val ring = com.litedive.agent.voice.VoiceEngine.FloatRingBuffer(4)
        ring.push(floatArrayOf(1f, 2f, 3f))
        ring.push(floatArrayOf(4f, 5f, 6f))
        val out = ring.drainToArray()
        assertTrue(out.contentEquals(floatArrayOf(3f, 4f, 5f, 6f)))
        assertTrue(ring.drainToArray().isEmpty())
    }
}
