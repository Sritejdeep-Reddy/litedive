package com.litedive.agent.model

import android.graphics.Rect

data class UiNode(
    val id: Int,
    val text: String,
    val contentDescription: String,
    val className: String,
    val viewId: String,
    val packageName: String,
    val bounds: Rect,
    val isClickable: Boolean,
    val isEditable: Boolean,
    val isScrollable: Boolean,
    val isFocused: Boolean
) {
    val label: String
        get() = when {
            text.isNotBlank() -> text.trim()
            contentDescription.isNotBlank() -> contentDescription.trim()
            else -> ""
        }

    val centerX: Int
        get() = bounds.centerX()

    val centerY: Int
        get() = bounds.centerY()

    fun toCompactLine(): String {
        val flags = buildString {
            if (isClickable) append('C')
            if (isEditable) append('E')
            if (isScrollable) append('S')
            if (isFocused) append('F')
        }.ifEmpty { "-" }
        val shortClass = className.substringAfterLast('.')
        val lbl = label.replace('\n', ' ').take(60)
        return "#$id [$flags] $shortClass \"$lbl\" (${bounds.left},${bounds.top}-${bounds.right},${bounds.bottom})"
    }
}

data class CommandResult(
    val success: Boolean,
    val message: String,
    val elapsedMs: Long,
    val highlightBounds: Rect? = null,
    val needsVlmFallback: Boolean = false
)

enum class ScrollDirection {
    UP, DOWN, LEFT, RIGHT
}
