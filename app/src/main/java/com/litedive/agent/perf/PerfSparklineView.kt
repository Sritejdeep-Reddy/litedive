package com.litedive.agent.perf

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View

/**
 * Windows Task Manager-style rolling sparkline chart.
 */
class PerfSparklineView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var samples: List<Float> = emptyList()
    private var maxValue: Float = 100f
    private var lineColor: Int = Color.parseColor("#00E5A0")

    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#2A303A")
        strokeWidth = 1f
        style = Paint.Style.STROKE
    }

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = lineColor
        strokeWidth = 2.5f
        style = Paint.Style.STROKE
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(45, Color.red(lineColor), Color.green(lineColor), Color.blue(lineColor))
        style = Paint.Style.FILL
    }

    private val path = Path()
    private val fillPath = Path()

    fun setAccentColor(color: Int) {
        lineColor = color
        linePaint.color = color
        fillPaint.color = Color.argb(48, Color.red(color), Color.green(color), Color.blue(color))
        invalidate()
    }

    fun update(values: List<Float>, max: Float = 100f) {
        samples = values
        maxValue = max.coerceAtLeast(1f)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        // Background grid (3 horizontal lines)
        canvas.drawRect(0f, 0f, w, h, gridPaint)
        canvas.drawLine(0f, h * 0.25f, w, h * 0.25f, gridPaint)
        canvas.drawLine(0f, h * 0.50f, w, h * 0.50f, gridPaint)
        canvas.drawLine(0f, h * 0.75f, w, h * 0.75f, gridPaint)

        if (samples.size < 2) return
        val maxSlots = 60
        val stepX = w / (maxSlots - 1)
        val offset = (maxSlots - samples.size).coerceAtLeast(0)

        path.reset()
        fillPath.reset()
        samples.forEachIndexed { idx, v ->
            val x = (offset + idx) * stepX
            val ratio = (v / maxValue).coerceIn(0f, 1f)
            val y = h - (ratio * (h - 4f)) - 2f
            if (idx == 0) {
                path.moveTo(x, y)
                fillPath.moveTo(x, h)
                fillPath.lineTo(x, y)
            } else {
                path.lineTo(x, y)
                fillPath.lineTo(x, y)
            }
        }
        val lastX = (offset + samples.lastIndex) * stepX
        fillPath.lineTo(lastX, h)
        fillPath.close()

        canvas.drawPath(fillPath, fillPaint)
        canvas.drawPath(path, linePaint)
    }
}
