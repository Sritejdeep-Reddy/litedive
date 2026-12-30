package com.litedive.agent.safety

import com.litedive.agent.model.UiNode

/**
 * Hardcoded safety guardrails enforced before any automated tap, gesture, or text input.
 * Blocks payment/banking/UPI apps (including major Indian apps) and high-risk action labels.
 */
object SafetyGuard {

    private val blockedPackagePrefixes = listOf(
        "com.google.android.apps.nbu.paisa.user", // Google Pay
        "com.phonepe.app",                         // PhonePe
        "net.one97.paytm",                         // Paytm
        "in.org.npci.upiapp",                      // BHIM
        "com.dreamplug.androidapp",                // CRED
        "com.mobikwik_new",                        // MobiKwik
        "com.freecharge.android",                  // Freecharge
        "com.amazon.mShop.android.shopping",       // Amazon (pay/checkout guard)
        "com.csam.icici.bank.imobile",             // ICICI iMobile
        "com.snapwork.hdfc",                       // HDFC MobileBanking
        "com.hdfcbank.payzapp",                    // PayZapp
        "com.sbi.lotusintouch",                    // YONO SBI
        "com.sbi.upi",                             // BHIM SBI Pay
        "com.axis.mobile",                         // Axis Mobile
        "com.msf.kbank.mobile",                    // Kotak811 / Kotak
        "com.bob.bobworld",                        // bob World
        "com.Version1",                            // Canara ai1
        "com.jio.myjio",                           // Jio (payment guard)
        "com.paypal.android.p2pmobile",            // PayPal
        "com.venmo",                               // Venmo
        "com.squareup.cash",                       // Cash App
        "com.android.vending"                      // Play Store purchases
    )

    private val blockedPackageKeywords = listOf(
        "bank", "wallet", "upi", "pay", "finance", "invest", "zerodha", "groww", "upstox", "broker"
    )

    private val dangerousLabelRegex = Regex(
        pattern = """\b(pay(\s+now)?|proceed\s+to\s+pay|buy(\s+now)?|purchase|place\s+order|checkout|send\s+money|transfer|confirm(\s+payment)?|authorize|authorise|delete(\s+all|\s+account)?|uninstall|factory\s+reset|erase\s+all|otp|enter\s+pin|upi\s+pin)\b""",
        options = setOf(RegexOption.IGNORE_CASE)
    )

    fun isPackageBlocked(packageName: String?): Boolean {
        if (packageName.isNullOrBlank()) return false
        val lower = packageName.lowercase()
        if (blockedPackagePrefixes.any { lower.startsWith(it.lowercase()) }) return true
        // Allow our own app and system UI
        if (lower == "com.litedive.agent" || lower == "com.android.systemui") return false
        return blockedPackageKeywords.any { keyword ->
            // Match keyword as a package segment to avoid false positives like "display"
            lower.split('.').any { seg -> seg == keyword || seg.endsWith("_$keyword") || seg.startsWith("${keyword}_") }
        }
    }

    fun checkActionAllowed(node: UiNode?, activePackage: String?): String? {
        val pkg = node?.packageName?.ifBlank { activePackage } ?: activePackage
        if (isPackageBlocked(pkg)) {
            return "Blocked by SafetyGuard: protected app ($pkg)"
        }
        val label = node?.label ?: return null
        if (label.isNotBlank() && dangerousLabelRegex.containsMatchIn(label)) {
            return "Blocked by SafetyGuard: sensitive action \"$label\""
        }
        return null
    }
}
