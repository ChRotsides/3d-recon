# Persistent map recovery and depth quality

The 2D exploration view beside the orbit view uses light-grey observed space,
black unknown space, a green map-position dot and white wall outlines. A horizontal
slice within 60 cm of camera height uses cross-view-confirmed depth rays to reveal
space only as far as measured surfaces. Approximately vertical surface normals
need two supported observations before receiving a white wall mark. Furniture can
also create vertical boundaries; these are observed surfaces, not an architectural
floor-plan classification. The initial grid is 10 cm; it coarsens uniformly above
60,000 discovered cells. Pose and explored space share the persistent map frame.

After a tracker restart, an empty map with no saved view starts aligned.
If there is a confirmed cloud but no saved view, Live Scan saves the cloud
as an independent PLY segment before starting fresh. A failed save keeps the
old map and reports the error. This prevents a wait for a match that could
never succeed. The lower-level native map transfer still preserves confirmed
geometry and blocks fusion until alignment has been verified.

Brief tracking-quality dips pause fusion without invalidating the existing rigid
map transform. Healthy tracking in the same estimator resumes pose publication
and depth directly. Explicit pose discontinuities and tracker restarts require
verified relocalization. Previously every rejected frame triggered relocalization,
which locked a six-frame physical scan despite later healthy tracking. The phone
regression now checks brief-dip continuity and true-discontinuity rejection.
The camera overlay displays at most 180 ranked dots; this only reduces visual
clutter and does not remove measurements from the tracker.

When at least one reference exists, automatic recovery retains the native
TSDF and up to 32 keyframes. The local estimator can restart after three
seconds of persistent tracking failure. The cloud stays visible with fusion
paused. Revisit a saved view and translate sideways by more than 15 cm to
check alignment and scale. RESET saves the old cloud and starts a separate map.

Live Scan requests XFeat descriptors at 1 Hz during normal tracking and up
to 2.5 Hz during recovery. Until the first reference is saved, a frame with
at least 20 sparse anchors can retry after 250 ms. As a fallback, Live Scan
associates ranked XFeat pixels with confirmed depth from the same frame.
It undistorts each detector ray with the captured calibration, checks the
four adjacent depth samples and keeps one match per 16 by 10 grid cell.
These points only support matching. They never enter the estimator or a
future depth scale fit. Both paths use the same bounded worker and require
20 descriptor-to-landmark associations across six ray-grid cells. Matching uses
mutual nearest neighbours, a ratio test, PnP RANSAC, and reprojection checks.
Three consistent matches spanning at least 0.4 seconds, plus a translated baseline,
are required. Tilt disagreement and inconsistent translation scale are rejected.
Only a gravity-preserving rigid transform is applied to the published camera pose
and landmarks; the local EKF state and covariance remain internally consistent.
Depth processing starts as soon as local tracking is healthy and map alignment is
valid; it does not wait for a recovery keyframe. Descriptors for reference creation
are sampled at projected tracked-landmark locations, rather than requiring a new
detector peak to land within three pixels of a KLT track. If a retained map loses
alignment and no reference can be matched, the cloud remains held; the UI explains
how to recover or reset. Depth attempt/integration/support counters expose the
actual pipeline progress, including provisional depth awaiting a second view.

Relative depth requires at least eight agreeing feature anchors across four of
twelve image regions, with at least 65% agreement. Scale or inverse-depth affine
fits use robust hypotheses and inlier refinement. Inverse fits also require depth
variation. Metric predictions are checked against available feature anchors.
There is no reuse of old scale through missing or contradictory evidence.

Depth is reprojected from a previous translated view with a nearest-surface
z-buffer. Agreement within max(6 cm, 2.5% of depth) gives full weight. Newly seen
or occluding pixels remain provisional; contradictory farther surfaces are
rejected. Provisional observations cannot alter confirmed surfaces, carve free
space, or accumulate enough weight to become confirmed by themselves. They stay
in the TSDF awaiting additional evidence. Invalid borders and depth discontinuities
are excluded during both block allocation and voxel updates.

Live Scan extracts a surface between two sufficiently weighted voxels with
opposite TSDF signs. At least one endpoint must have received a full-confidence
depth measurement within one voxel of its centre. This avoids connecting carved
free space to the back of a foreground object without nearby evidence. A later
full-confidence update that pushes the fused distance beyond two voxels clears
that endpoint's support. The mask costs 64 bytes per 8×8×8 block. One byte per
input pixel caches confidence after edge rejection for the duration of fusion.

The preview and PLY export start at the voxel size (3 cm by default) and select
one best-supported sample per occupied cell. If the grid exceeds the point
budget (100,000 for preview, 1,000,000 for export), sampling restarts at twice
the cell size. The temporary grid holds at most one cell beyond that budget.
This leaves the internal TSDF resolution unchanged. Raw comparison mode bypasses
these checks.

### Native regression check

The Android native test `tsdf_quality_test` in `android/app/src/test/cpp`
moves a virtual camera sideways in 5 cm increments for 24 frames past a panel
at 2 m and a wall at 4 m. On the Linux host, the previous code produced 162
points more than 1 cm from both planes. The revised code produced zero and
retained all 1,632 panel and 5,346 wall samples by count. The test also checks
planes crossing block boundaries on every axis at positive and negative world
coordinates. These synthetic checks isolate fusion from pose and depth errors.
They do not measure handheld accuracy or phone latency.

## Evidence

`Android/data/com.recon.videoscan/files/depth-evidence/map-*/depth-*.bin.gz` captures
each completed depth prediction (including rejected fits), its exact timestamp,
estimator generation, map transform revision, model, fusion decision/reason, pose,
source and rectified intrinsics, distortion model, feature landmarks, raw prediction,
corrected millimetre depth, confidence mask, rectified RGBA and tracking grayscale.
Frame CSV poses remain in the local estimator frame; depth evidence poses are in
the persistent map frame. Do not mix these coordinate frames without alignment.

The asynchronous queue holds two frames. A full queue drops evidence, not tracking;
the summary records drops. Recording stops at a conservative 256 MiB uncompressed
budget per map; new sessions stop being recorded after the evidence root reaches
1 GiB on disk. Existing captures are never deleted. Automatic tracker restarts
share the map evidence folder. Pausing the activity closes the writer.

Decode a frame with `python tools/read_depth_evidence.py FILE --output /tmp/frame`.
It writes JSON metadata and NPZ arrays. Binary version 1 is gzip-compressed Java
DataOutputStream (big endian): magic DPTH, version, time(double), generation(long),
revision(long), model/reason(writeUTF), fused(boolean), four dimensions(int), then
length-prefixed pose(float), K(float), source calibration(double), landmarks(float),
prediction(float), depth(unsigned short), confidence/RGBA/gray(bytes). Confidence
values are 0 rejected, 64 provisional, 255 cross-view supported. Rejected fits can
have empty depth/confidence arrays.

## Limits

This is relocalization and conservative fusion, not bundle adjustment or a plane
constraint that forces a room to be square. Already fused drift is not undone.
Consistent monocular model bias can survive the cross-view test. A fresh physical
scan, with wall straightness measurements and recorded depth evidence, is needed
to validate the room geometry and phone performance. Existing recordings cannot
establish whether model distortion, pose drift, or changing depth scale dominated.

## Verification (2026-09-06)

- Debug APK built successfully; 66 JVM tests passed, including robust depth fitting,
  translated-view confidence, evidence serialization and quota preservation.
- `tsdf_quality_test` passed on the host: provisional surfaces stay unconfirmed,
  supported plane depth stays accurate, and spatial coarsening preserves separate
  left/centre/right regions under a tight point budget.
- `map_relocalizer_test` passed on the connected SM-S918B: known map transform
  recovered after repeated matches; unrelated descriptors and wrong tilt rejected.
- Python evidence decoder passed a binary round-trip check.
- The Activity recovery instrumentation was updated for map retention and compiled;
  it was not run in this validation. The application APK was not installed or launched.
- These are synthetic checks; physical scan accuracy and sustained performance
  remain unmeasured for this change.
