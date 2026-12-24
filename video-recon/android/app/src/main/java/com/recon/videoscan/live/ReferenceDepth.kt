package com.recon.videoscan.live

import kotlin.math.abs
import kotlin.math.roundToInt

/** Match XFeat pixels to independently confirmed, rectified depth. These
 * points are for map recovery only, never VIO updates or scale calibration. */
internal class ReferenceDepth(private val depth: ShortArray, private val support: ByteArray,
    private val w: Int, private val h: Int, private val k: FloatArray,
    private val rotation: FloatArray, private val centre: FloatArray) {
    init { require(depth.size == w * h && support.size == depth.size) }

    fun sample(candidates: FloatArray, calibration: CameraCalibration): FloatArray {
        val occupied = BooleanArray(16 * 10)
        val out = FloatArray(occupied.size * 3)
        var used = 0
        // Candidates are ranked by score. Keep the best supported feature in
        // each cell so one textured patch cannot monopolize the keyframe.
        for (j in 0 until candidates.size - 2 step 3) {
            val (rx, ry) = calibration.normalizedRay(candidates[j], candidates[j+1]) ?: continue
            val u = (rx * k[0] + k[2]).roundToInt()
            val v = (ry * k[1] + k[3]).roundToInt()
            if (u !in 1 until w-1 || v !in 1 until h-1) continue
            val cell = (v * 10 / h) * 16 + u * 16 / w
            if (occupied[cell]) continue
            val i = v * w + u
            val mm = depth[i].toInt()
            if (support[i].toInt() != -1 || mm !in 350..6000) continue
            fun agrees(index: Int) = support[index].toInt() == -1 &&
                abs(depth[index].toInt() - mm) <= maxOf(30, mm / 40)
            if (!agrees(i-1) || !agrees(i+1) || !agrees(i-w) || !agrees(i+w)) continue
            occupied[cell] = true
            val z = mm * .001f
            val x = rx.toFloat() * z
            val y = ry.toFloat() * z
            for (a in 0..2) out[used++] = centre[a] + rotation[3*a] * x +
                rotation[3*a+1] * y + rotation[3*a+2] * z
        }
        return out.copyOf(used)
    }
}
