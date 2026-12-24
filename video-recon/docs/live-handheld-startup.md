# Handheld initialization

The Android archive previously removed OpenVINS' dynamic initializer, leaving
only a guarded still-start path. Shortening a timer cannot make that path work
while the phone moves. This change restores the existing visual/inertial dynamic
initializer and its covariance recovery; it does not replace the estimator or
roll back the timing, calibration, feature tracking, stationary measurements,
tracking-health gates or cloud-preserving recovery.

## Implementation

- Three-second sensor window; dynamic optimization limited to 50 iterations,
  0.5 seconds and two threads. This optimizer limit does **not** bound all
  preintegration, linear initialization, covariance recovery or camera startup.
- Request 120 startup features. Keep calibration fixed during initialization.
  The shipped configuration uses three degrees of accumulated rotation.
  Step sideways and turn gently toward a textured object.
- Quiet observations may still use the validated static initializer. If that
  path cannot accept ordinary hand motion, try the joint dynamic solver instead.
- Dynamic attempts use a temporary IMU state. Only finite state, finite positive
  semidefinite full covariance, valid timestamp and expected state ordering may
  be committed. Missing/non-monotonic IMU data are rejected. Never hard-zero the
  running velocity or grant fusion permission because a timer expired.
- A converged pure-rotation fixture exposed that an initialized IMU is not
  necessarily a useful scan start. Moving initialization also requires at least
  24 tracks spanning 0.8 seconds and median rotation-compensated displacement of
  eight pixels at a normalized image width of 960. The candidate must also
  pass the handheld speed and per-axis position uncertainty limits of 3 m/s
  and 0.75 m. These checks reduce premature starts. They cannot establish
  metric accuracy and may delay startup in a distant or low-texture scene.
- The first-reliable-pose wall time is logged separately from solver time.
  The UI removes “Support phone”, shows handheld guidance for at most five
  seconds, then explicitly reports that tracking is not ready if necessary.
  Automatic retries before first acquisition do not restart that visible clock.
  This is truthful deadline reporting, **not a guarantee of tracking in five
  seconds for every scene/motion**. Darkness, occlusion, lack of translational
  information and poor calibration can prevent initialization.

## Holding the phone still

In five quiet intervals the tracker saw 117 to 119 features per frame
(medians) but only 12 to 17 retained their identity across the long
window. The spatial trend was often unavailable. A failed rest check let
position uncertainty grow until Live Scan restarted.

`StillImageCheck` compares the same image patches to a fixed frame for
at least 1.5 seconds. It keeps up to 48 strong corners. At least 32 must
agree across at least four regions.
Half of all patches must be within 0.35 pixels and three quarters within
0.65 pixels at 960 px width. Dropped matches count against the fractions.
A failed comparison never certifies rest. A brief dropout of up to 200 ms
can preserve the fixed image if half the patches still agree. A valid hold
requires at least eight successful comparisons, including the current one,
and a success rate of at least 75%. Gaps invalidate the comparison.
The check can substitute for
missing trend or coverage evidence only with low measured displacement and stricter
inertial limits. A finite opposing trend, image excursion or failed IMU
check still prevents the correction. The existing EKF measurement and
innovation checks remain in place. Rest does not add depth anchors.

## Live Scan 0.8 validation

For 447 moving pairs from handheld diagnostics, the median image residual
after gyro compensation was 2.30 px at zero delay and 1.37 px at +18 ms.
The latter improved 79% of pairs. Scene translation also contributes to this
residual. The app computes the delay per frame from capture metadata.

The host replay compared the previous build with the corrected clock and
stronger moving-start checks. The two 450-frame recordings have exposure
times but lack rolling shutter skew. These runs assume 15,912,299 ns based
on the same handset's live camera logs. Reproduce the corrected timing with
`python tools/replay_live_recording.py RECORDING OUTPUT.csv --max-frames 450 --rolling-skew-ns 15912299`
from this directory's parent after building `live_recording_replay`.
Omit the skew option for legacy timestamps.

| Recording | First initialized frame (s) | Accepted updates | Peak position sigma (m) | Peak speed (m/s) |
| --- | ---: | ---: | ---: | ---: |
| A, previous | 2.63 | 12,647 | 0.110 | 0.586 |
| A, updated | 2.63 | 12,123 | 0.108 | 0.596 |
| B, previous | 2.70 | 1,576 | 1.744 | 3.197 |
| B, timing only | 3.00 | 847 | 1.222 | 4.554 |
| B, updated | 8.63 | 5,458 | 0.078 | 0.581 |

In B, the extra wait excluded an early solution with roughly two pixels of
rotation-compensated displacement. A third recording never initialized with
either build. Two repeated or non-increasing frame times were omitted in the
updated replay of that recording. The estimates describe filter behaviour.
There is no surveyed trajectory, and offline replay omits Android scheduling
and automatic restarts. More accepted updates alone cannot prove accuracy.

## Build dependencies

`HandheldInitialization.cmake` imports matching full sources from
`OV_FULL_ROOT=/home/charalambos/ai/vio/open_vins` (the existing local source tree),
and checks that initializer options exactly match the Android header. The
`shared_ptr<void>` helper in the original Android class retains its ABI; an
app-generated translation unit instantiates/casts the typed helper. Neither the
original Android sources nor `libopenvins.a` are modified.

Android Ceres 2.1.0 is built from commit
`f68321e7de8929fbcdb95dd42877531e64f72f66` under
`/home/charalambos/ai/phone/ceres-android-2.1.0`, installed in `install-arm64`.
It uses the same NDK 28.2.13676358, API 31, `c++_shared`, and Eigen 5.0.1 headers
as the existing app. One local CMake adaptation removes the Eigen major-version
constraint (`find_package(Eigen3 3.3 REQUIRED)` becomes
`find_package(Eigen3 REQUIRED)`); installed consumers still require the exact
Eigen version used to build Ceres. This combination requires regression tests,
not an assumption of upstream certification. Android Ceres/miniglog headers
explicitly precede the host environment's desktop Ceres/glog headers.

CMake options for the Ceres build:

```text
CMAKE_TOOLCHAIN_FILE=<NDK>/build/cmake/android.toolchain.cmake
ANDROID_ABI=arm64-v8a
ANDROID_PLATFORM=android-31
ANDROID_STL=c++_shared
CMAKE_BUILD_TYPE=Release
CMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG -g0
CMAKE_POSITION_INDEPENDENT_CODE=ON
Eigen3_DIR=/home/charalambos/ai/vio/env/share/eigen3/cmake
MINIGLOG=ON
BUILD_TESTING=OFF
BUILD_EXAMPLES=OFF
BUILD_BENCHMARKS=OFF
SUITESPARSE=OFF
CXSPARSE=OFF
LAPACK=OFF
BUILD_SHARED_LIBS=OFF
SCHUR_SPECIALIZATIONS=OFF
```

The new dependency's license is included in APK assets. Build and install it
before building the app; `Ceres_DIR` can point to another compatible Android
installation. Documentation: [OpenVINS dynamic initialization](https://docs.openvins.com/namespaceov__init.html)
and [Ceres Android build](https://ceres-solver.org/installation.html#android).

## Tests

`handheld_init_test` links the actual app native library. It exercises a
three-axis moving synthetic trajectory with 3.2 seconds of observations,
compares recovered body-frame velocity/gravity/bias to the fixture, and checks
that pure rotation and missing IMU data do not commit a state. This is not a
measured physical handheld startup and does not exercise image tracking itself.
The separate full-VIO rendered-image regression and Android Activity recovery
integration tests cover those respective paths.

On-phone checks so far: 3.2 s sensor history plus 0.274 s computation for the
moving initializer fixture. Body-frame velocity error was 0.0000024 m/s and
gravity-vector error 0.000023 m/s² in this idealized fixture. Pure rotation and
missing-IMU cases rejected without committing state. The unchanged 17-test
feature/geometry regression passes with the new startup settings: 5871/6347
accepted visual updates, 0.000304 m raw displacement over the final 0.97 s hold,
final speed 0.001055 m/s, and about 0.384 m displacement for its 0.4 m synthetic
translation. These are synthetic estimates, not measured handheld accuracy.
All 57 JVM tests and 41 host stationary/covariance tests pass.

The added full rendered moving-start test also passes on Android. It moves from
the first frame (no initial rest), renders a textured plane with the correct
camera homography, feeds matching IMU readings through VioManager and the actual
tracker, and checks continued visual updates. Initialization became available
at 3.2 s of simulated time; the first frame with six accepted visual updates was
at 4.1 s. The slowest camera-processing call took 0.160 s. There were 349 accepted
updates by 5.97 s. This is not the Activity's first-reliable-pose wall time or a
real camera/handheld measurement; it does validate that moving startup reaches
visual updates within the five-second target in that controlled fixture.

## APK

SHA-256: `f389ba66f772fcd70dd48dc963144eb7b613a124282841a61ee397c7efc2fe7b`.
The previous recovery build is not a handheld-start build; only this new native
library contains the restored dynamic initializer. The startup log must say
`handheld dynamic enabled`.

Installed successfully over wireless ADB on SM-S918B, 2026-09-06 00:05:43 local.
The actual Activity recovery regression passed again, archiving all 2067 fixture
points to `segment-5441138280219974257.ply`, rejecting the old fusion permit and
starting an empty independent segment. The normal scanner was relaunched as
PID 10036 and logs confirm `handheld dynamic enabled`. No fresh controlled
physical handheld motion measurement has been performed. Generated native build
cache is retained at `/tmp/vio-cxx-handheld.cR0uGz/cxx`; tracked cache files are
restored. Recordings, saved calibration and completed clouds were not deleted.
