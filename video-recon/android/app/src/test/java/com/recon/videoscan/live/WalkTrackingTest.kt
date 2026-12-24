package com.recon.videoscan.live

import org.junit.Assert.*
import org.junit.Test

class WalkTrackingTest {
    @Test fun timingUsesBothCallbackOrdersAndRejectsLateDuplicates() {
        val seen = mutableListOf<Pair<Int, Long>>()
        val clock = ExposureClock<Int> { i, t -> seen.add(i to t) }
        clock.result(1000000000, 19982648, 15912299)
        clock.image(1000000000, 1)
        clock.image(1033333333, 2)
        clock.result(1033333333, 4000000, 16000000)
        clock.result(1033333333, 4000000, 16000000)
        clock.image(1033333333, 3)
        assertEquals(listOf(1 to 1017947473L, 2 to 1043333333L), seen)
    }

    @Test fun lateCaptureMetadataCannotBlockCameraOrReorderIMU() {
        val seen = mutableListOf<Long>()
        val clock = ExposureClock<Int> { _, t -> seen.add(t) }
        clock.result(100, 8, 2)
        clock.image(100, 1)
        clock.image(130, 2)
        clock.result(160, 12, 4)
        clock.image(160, 3)
        clock.result(130, 1000, 1000)
        clock.result(190, -1, null)
        clock.image(190, 4)
        assertEquals(listOf(105L,135L,168L,198L), seen)
    }

    @Test fun missingFieldsUseMostRecentDeliveredExposure() {
        val seen = mutableListOf<Long>()
        val clock = ExposureClock<Int> { _, t -> seen.add(t) }
        clock.result(130, 8, null)
        clock.result(100, 8, 2)
        clock.image(100, 1)
        clock.image(130, 2)
        assertEquals(listOf(105L,135L), seen)
    }

    @Test fun referencesUseOnlyConfirmedGeometryAndLocalPose() {
        val w = 320; val h = 200
        val mm = ShortArray(w*h) { 2000 }
        val confidence = ByteArray(w*h) { 64 }
        val k = floatArrayOf(200f,200f,160f,100f)
        val r = floatArrayOf(0f,0f,1f, 0f,1f,0f, -1f,0f,0f)
        val c = floatArrayOf(1f,2f,3f)
        val cal = CameraCalibration(PinholeCamera(w,h,200.0,200.0,160.0,100.0),
            CameraCalibration.Model.RADTAN,0.0,0.0,0.0,0.0)
        val pixels = FloatArray(160*3) {
            when (it % 3) { 0 -> 10f + it/3%16*20; 1 -> 10f + it/3/16*20; else -> 1f }
        }
        val ref = ReferenceDepth(mm,confidence,w,h,k,r,c)
        fun points() = ref.sample(pixels + pixels,cal)
        assertEquals(0,points().size)
        confidence.fill(-1)
        val full = points()
        assertEquals(160*3,full.size)
        assertArrayEquals(floatArrayOf(3f,1.1f,4.5f),full.copyOf(3),.001f)
        for (i in mm.indices) if (i%2 == 1) mm[i] = 1000
        assertEquals(0,points().size)
    }

    @Test fun featureRaysCorrectDistortionAndRejectOutOfBoundsPixels() {
        val cam = PinholeCamera(960,540,600.0,600.0,480.0,270.0)
        val cal = CameraCalibration(cam, CameraCalibration.Model.RADTAN,.2,0.0,0.0,0.0)
        assertEquals(.5, cal.normalizedRay(795f,270f)!!.first, .0001)
        val fish = cal.copy(model = CameraCalibration.Model.EQUIDISTANT, d0=0.0)
        assertEquals(.5, fish.normalizedRay((480+600*kotlin.math.atan(.5)).toFloat(),270f)!!.first, .0001)
        assertNull(cal.normalizedRay(Float.NaN,10f))
        assertNull(cal.normalizedRay(960f,10f))
    }

    @Test fun noSilentMergingAcrossEstimatorResets() {
        assertTrue(shouldRetainMap(0,0,0))
        assertTrue(shouldRetainMap(3,5700,0))
        assertFalse(shouldRetainMap(0,5699,0))
        assertFalse(shouldRetainMap(0,0,123))
    }
}
