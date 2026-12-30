package com.litedive.agent.overlay

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.view.View

/**
 * Full-screen touch-passthrough overlay that draws a highlight ring/box
 * around the UI element being tapped by the agent.
 */
class HighlightOverlayView(context: Context) : View(context) {

    private var currentRect: RectF? = null
    private var fadeAlpha: Int = 0

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00E5A0")
        style = Paint.Style.STROKE
        strokeWidth = 7f
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#2200E5A0")
        style = Paint.Style.FILL
    }

    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00E5A0")
        style = Paint.Style.FILL
    }

    private val fadeRunnable = object : Runnable {
        override fun run() {
            fadeAlpha = (fadeAlpha - 24).coerceAtLeast(0)
            invalidate()
            if (fadeAlpha > 0) {
                postDelayed(this, 30L)
            } else {
                currentRect = null
            }
        }
    }

    fun showBounds(rect: Rect?) {
        removeCallbacks(fadeRunnable)
        if (rect == null || rect.isEmpty) {
            currentRect = null
            fadeAlpha = 0
            invalidate()
            return
        }
        val pad = 8f
        currentRect = RectF(
            rect.left - pad,
            rect.top - pad,
            rect.right + pad,
            rect.bottom + pad
        )
        fadeAlpha = 255
        invalidate()
        postDelayed(fadeRunnable, 900L)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val rect = currentRect ?: return
        if (fadeAlpha <= 0) return

        strokePaint.alpha = fadeAlpha
        fillPaint.alpha = (fadeAlpha * 0.2f).toInt()
        dotPaint.alpha = fadeAlpha

        canvas.drawRoundRect(rect, 22f, 22f, fillPaint)
        canvas.drawRoundRect(rect, 22f, 22f, strokePaint)
        canvas.drawCircle(rect.centerX(), rect.centerY(), 10f, dotPaint)
    }
}
