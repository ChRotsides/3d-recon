package com.recon.videoscan.live

/**
 * Pair Camera2 results and image copies by the first-row sensor timestamp.
 * Both callbacks run on the camera handler. A central crop has the same
 * temporal centre as the full sensor. OpenVINS refines only the residual.
 */
internal class ExposureClock<T>(private val deliver: (T, Long) -> Unit) {
    private val pending = LinkedHashMap<Long, T>()
    private val results = LinkedHashMap<Long, Long>()
    private var lastImage = Long.MIN_VALUE
    private var lastTime = Long.MIN_VALUE
    private var previousCorrection = 0L

    fun image(start: Long, image: T) {
        if (start <= lastImage) return
        lastImage = start
        pending[start] = image
        drain()
    }

    fun result(start: Long, exposure: Long?, skew: Long?) {
        if (start <= lastImage && start !in pending) return
        val validExposure = exposure?.takeIf { it in 1..100_000_000L }
        val validSkew = skew?.takeIf { it in 0..100_000_000L }
        results[start] = if (validExposure != null && validSkew != null)
            (validExposure + validSkew) / 2 else -1L
        drain()
        while (results.size > 6) results.remove(results.keys.first())
    }

    private fun drain() {
        while (pending.isNotEmpty()) {
            val start = pending.keys.first()
            val correction = results.remove(start)
            // Bound waiting for missing metadata to one more camera frame.
            if (correction == null && pending.size < 2) return
            val frame = pending.remove(start) ?: continue
            if (correction != null && correction >= 0L) previousCorrection = correction
            val centre = start + previousCorrection
            if (centre <= lastTime) continue
            lastTime = centre
            deliver(frame, centre)
        }
    }
}
