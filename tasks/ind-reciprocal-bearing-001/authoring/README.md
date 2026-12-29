# Reciprocal pointing during manual handling

**D04 Industrial Engineering · III. Super-Decoding · silent video**

The operation is to replay the pointing commands of a handling rig. Its virtual heads sit at the three scan midpoints and share the three local mesh frames. A change of grip can turn a head through a large angle with almost no change in its position. At one instant, reversing link XY gives `-R_Yᵀ R_X u_XY`. Simply negating the outgoing vector loses the relative orientation. The estimator has to keep the origins and the attitudes registered on a common timeline.

## Solvability Reason

The scans, calibrated first view and support plane set the scale, the three local frames and the resting configurations. The tin's sideways pause at frames 204–308, the can's label and thin dark tape edge at 436–460, the tabletop turns at 584–750 and the bottle nozzle at 840–944 expose shape and asymmetric features that distinguish otherwise similar views. Fit their perspective projections jointly over time, use the reidentified poses on both sides of each sleeve crossing to bridge the gaps, then transform and average the six lines of sight in their respective emitting frames. Exact individual poses under a sleeve are underdetermined, but even bridging all 11 publisher-flagged gaps from measured endpoints changes the worst two-second RMS by only 6.01°, and all five runs with perturbed visual readings stay within all three scoring limits.

## Relationship to other tasks

The comparison used the 122 baseline descriptions and the public PR titles available at the design review on 2026-12-29. The closest baseline, `game-rubik-blind-001`, asks for a discrete hidden state from hand motion. Here the handling is unconstrained in continuous space. Pause and zoom reveal printed text, fingertips and small patches of the hardware, while the pointing commands depend on out-of-plane motion and local axes.

* [#222](https://github.com/vision-last-exam/vision-last-exam/pull/222) concerns egocentric path tortuosity, total rotation and ranking. The order and phase of motion inside each lift matter here, even for paths of equal length and rotation.
* [#203](https://github.com/vision-last-exam/vision-last-exam/pull/203) uses stereo gripper tracking for clearance and jaw reconstruction. [#344](https://github.com/vision-last-exam/vision-last-exam/pull/344) uses a single RGB-D view of two interlocking parts. Here one color camera watches three independently moving bodies through regrips and overlapping hands.
* [#110](https://github.com/vision-last-exam/vision-last-exam/pull/110) concerns spacecraft matching, attitude slew and range. [#245](https://github.com/vision-last-exam/vision-last-exam/pull/245) concerns skateboard flip tricks. Each command in this task couples two changing positions and one changing attitude.

An earlier local study used the other three-body recording to measure distances and extrema. This task uses a different recording, all six directed lines, three independently moving coordinate systems and the complete steering history. No distance extrema or chosen probe subset are involved.

* [#464](https://github.com/vision-last-exam/vision-last-exam/pull/464) also involves rotations in moving frames during manual handling. Its two joints are constrained by a folding rule, with registered depth and the middle body's pose supplied. Here all three bodies move independently in a single color view. Each relative direction depends on two translation histories and the attitude of its emitting object. The reverse link has a different moving reference frame.

## Source and independent ground truth

The [Point2Pose project](https://point2pose.github.io/) released [YCBMultiTrack](https://huggingface.co/datasets/tzuyuanlin/YCBMultiTrack) in November 2026. This task uses its real recording `006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can` at revision `a2c55bf57fbbe7820275a0c34af4b88276448580`. The [pinned data card](https://huggingface.co/datasets/tzuyuanlin/YCBMultiTrack/blob/a2c55bf57fbbe7820275a0c34af4b88276448580/README.md) and the model archive's `ATTRIBUTION.md` specify CC BY 4.0. [NOTICE](../NOTICE) includes the authors, YCB credits, transformations, license link and full text.

[Section 4.1 of the paper](https://arxiv.org/html/2604.10415v2) describes the RealSense D435i recording, four to five physical markers per package, independent OptiTrack measurements, AprilTag-based camera extrinsic calibration and optimization for time alignment. The released `T_mesh2cam` stream is the measurement source. The original lab calibration session is unavailable for independent reconstruction. This task uses the publisher's frame correspondence without shifting, filtering or relabeling any motion sample. Frame numbers determine the answer. The 30 fps rate defines playback and controller timing.

Each native OBJ uses metres. Let `m_X` be the componentwise midpoint between its minimum and maximum vertices. For a published transform `[R_X | t_X]`, the new origin in camera millimetres is `1000 (R_X m_X + t_X)`. The public scan is `1000 (v - m_X)`. The axes are preserved. Public calibration contains only the initial poses, camera matrix and approximate table plane fitted to the first blue tabletop depth pixels. The scoring file contains normalized direction averages computed directly from the independent transforms.

## Selection and uncertainty

[SELECTION.md](SELECTION.md) and [protocol.json](protocol.json) froze the sample and tolerances at 08:15:56 UTC on 2026-12-29, before the first pixel tracker. The first out-of-image flag was at index 1105. Keeping the longest preceding prefix of complete 30-frame seconds gives frames 0–1079. The frame-zero calibration and all positions on that common timeline remain in use. Pair order was shuffled once. The initial CRF 14 encoding made the assets 36,158,755 bytes. CRF 16 reduced them to 24,110,326 bytes with exactly the same source frames. Inputs, instructions and scoring data were frozen at 08:19:07 UTC. The camera view is continuous and contains hands, sleeves and the handler's torso. Visual review included the upper band of every frame. No face, answer overlays or source identifiers were seen. The source consists of PNG frames without audio. The MP4 has one H.264 video stream and no soundtrack.

The original tracking benchmark scores visible frames. This replay also needs commands behind obstructions, where the publisher supplies measured poses. A zero mask-visibility flag can still leave part of a package visible. The 11 flagged runs contain 17 B, 81 C and 68 T body-frames. The can translates 227 mm across the run at 462–498 and turns 136° across 535–553. Those figures use the measured endpoints just outside the runs. The longest T run, 781–827, has only 0.11 mm of endpoint displacement and 0.04° of endpoint turn.

[The gap and noise experiment](sensitivity.json) replaces all flagged intervals together by linear translation and shortest-path rotation between their bracketing poses. The largest RMS values over all six commands are 1.51° globally, 6.01° in a two-second window and 0.0242 for increments. This is a sensitivity test with ideal endpoints. The visual solution must estimate its own endpoints. To account for uncertainty at the scale of a pixel, the fixed experiment also adds correlated errors to these bridged poses. At the primary 12-frame correlation time, the three 95th percentiles over 160 trials are 6.491°, 14.643° and 0.11578, giving the published limits by upward rounding. Longer correlations increase typical local error. Shorter correlations increase increment error. All tested durations are included. This budget depends on the stated assumptions.

## Physical cross-checks

[The independent audit](audit.json) reads the native metre meshes and maps one midpoint directly into the other mesh frame through a full 4 by 4 inverse. Its maximum difference over 1,080 commands was 0.00000716°. Every adjacent pair of matrices differs. The smallest head separation is 103.4 mm, and every six-unit-vector sum has length above 5.74. No projected scan vertex falls outside the frame in any of the 3,240 body-frames.

A second check compares the near projected scan surface with the source depth map on eroded interior pixels. The table reports frame medians. An occluding arm will often be hundreds of millimetres closer than the package. That is why the depth test keeps and reports those large discrepancies. Depth is absent from the public movie.

| Body | Median absolute depth difference, mm | Median fraction within 25 mm | Frames with a majority over 25 mm nearer | Longest such run |
|---|---:|---:|---:|---:|
| B | 6.43 | 96.4% | 131 | 59 |
| C | 10.10 | 91.2% | 104 | 29 |
| T | 10.27 | 88.9% | 97 | 68 |

The median signed residual of the blue tabletop is 0.004 mm in the first frame and −0.239 mm in the last. These checks assess aggregate consistency and leave uncertainty in individual occlusions. The RGB reconstruction RMS is 3.86 levels at the median frame on an 8-bit scale.

Bidirectionally checked image flow was compared with projected movement for frame offsets −5 to +5 over 523 B, 368 C and 242 T moving transitions. The smallest median discrepancy was at +1 for B and C, and 0 for T. At nominal alignment the medians were 0.834, 0.881 and 0.894 pixels respectively. Each was within 0.08 pixels of its own best lag. Shifting one or all measured streams by ±1 or ±2 frames with endpoint replication changes the full, window and increment metrics by at most 4.512°, 10.338° and 0.05985. None of those diagnostic shifts was applied to the answers.

## Visual reconstruction

The reference was built by inspecting the public recording and implementing a task-specific fit. Its input at run time is just the five workspace files. It uses two kinds of manual visual readings, both reviewable through [cue_sheets.py](cue_sheets.py).

1. [storyboard.py](../solution/storyboard.py) gives 112 coarse views. The centers are on a 16-pixel grid. Roll, elevation of the top and spin of the label are approximate categories in a viewing frame defined from the initial camera ray and gravity. The rows initialize the optimizer and give a loose pose prior. Grasp, contact and sleeve intervals come from inspection of the video.
2. [mounts.py](../solution/mounts.py) contains 57 readings of beads and the can medallion during calibration views, 84 feature readings in other views, and 14 estimated lid centers. Some lid centers lie under fingers and were inferred from partial arcs. Beads are indexed by their attachment layouts, with missing entries for hidden features. Their true locations are absent from the supplied scans. Their visibility lets the solver estimate axial spin from the asymmetric layout.

[fit.py](../solution/fit.py) first optimizes projected scan contours, rectified front print and short optical tracks. It then fits the unmodeled hardware from the tabletop turns, allowing uncertain yaw and small position corrections. Initial shape estimates use the visible bead spacing, approximate surface radii and bottle width. The two tin spheres are back-projected to a mid-depth plane. These approximations are tied to the image and the supplied metric geometry. The reconstruction uses no motion-capture coordinates for later frames.

The next pass treats the grip and object separately. It matches individual letters, localizes the bottle tip, uses a soft contact condition for the sideways tin, and finds the adhesive edge where the can's shaded cream label blends into the bench. The exposed bright edge on the other side constrains the projected width. During sleeve crossings, rigid interpolation links the reidentified views and optical flow on the sleeve is suppressed. For the long can crossing, image-plane motion near the endpoints also helps constrain the path. Body-specific fits initially use alternate frames while moving, sparse stationary knots and the last frame. A final pass uses silhouette evidence and regularized small corrections on every frame. All 1,080 poses per body then contribute to the prescribed averages.

After freezing the solution, [check_readings.py](check_readings.py) independently triangulated B and C features using the upright readings and published transforms, then compared projections with the other readings. T readings were tested one at a time using the other views. [The complete residuals](readings.json) have median / maximum discrepancies of 2.99 / 7.17 px for B, 2.49 / 8.95 px for C and 2.80 / 7.61 px for T. Approximate lid centers have 4.35 / 12.95 px. These discrepancies include registration, timing, shape and correspondence errors as well as reading uncertainty. The audit did not change any point.

## Complete runs

The author inspected aggregate errors to diagnose tracking failures and revisited the relevant video pixels. The tracker was developed on this recording. This is an explicit existence demonstration for the recording, with no claim of generalization. The six directions, every update and every tolerance stayed fixed. [attempts.json](attempts.json) retains each complete attempt, including failures, its code and answer digests, every pair's metrics, and diagnostics on each of the 18 consecutive 60-frame blocks. Scoring uses all 171 overlapping windows. A pose fit in a block is compared with the independent measurements only for diagnosis.

Each metric column below takes the maximum over all six directions. Angles are degrees and increments are dimensionless.

| Attempt | Main change | Global | Window | Increment | Reward |
|---|---|---:|---:|---:|---:|
| 1 | Sketch, contours, print and flow | 32.288 | 74.381 | 0.1555 | 0 |
| 2 | Joint estimation of bead geometry | 11.732 | 40.285 | 0.1596 | 0 |
| 3 | Letter and nozzle detection, grip and sleeve reasoning | 5.707 | 17.371 | 0.0572 | 0 |
| 4 | Shaded can edge, color boundaries and other visible bead tracks | 5.890 | 14.859 | 0.0618 | 1 |
| 5 | Suppress grip flow and relax depth dynamics | 5.158 | 12.104 | 0.0527 | 1 |
| 6 | Check bridge endpoints and silhouettes on the full timeline | 5.237 | 12.123 | 0.0522 | 1 |

The fourth attempt passed narrowly. On inspection, sleeve flow had twisted the bottle estimate while its cap still stood upright. The later reference uses the early stable grip and the visible bottle base and suppresses hand flow. The last pass uses every image, with small changes in both directions in the different error measures.

| Final link | Global | Window | Increment |
|---|---:|---:|---:|
| BC | 4.813 | 12.123 | 0.04478 |
| TB | 3.168 | 7.087 | 0.02224 |
| BT | 5.237 | 10.233 | 0.03998 |
| CB | 4.554 | 9.336 | 0.04949 |
| TC | 3.237 | 5.250 | 0.02560 |
| CT | 4.099 | 11.062 | 0.05222 |

A fresh replay of [all four stages](stages.json) reproduced each saved intermediate pose array exactly. The current coarse stage alone fails at 30.91° global RMS. Adding the hardware model still fails at 11.58° global and 40.32° window RMS. The full grip, occlusion and contact fit passes, as does the final all-frame pass.

## Robustness and shortcuts

[PROBES.md](PROBES.md) specifies the tests. [guides.json](guides.json) preserves all results. The ±1 px tests perturb the full set of 155 feature and lid readings. Test D removes 21 of 112 coarse views. M removes four lifting-view rows. A host interruption terminated the first D, M and S processes before any output. The same configurations were rerun without changes.

| Probe | Global | Window | Increment | Reward |
|---|---:|---:|---:|---:|
| J1 · points ±1 px | 5.180 | 11.744 | 0.05256 | 1 |
| J2 · points ±1 px, second seed | 5.295 | 12.000 | 0.05298 | 1 |
| S · centers ±4 px and angles ±4° | 5.244 | 12.080 | 0.05221 | 1 |
| D · drop every fifth interior sketch | 5.257 | 12.314 | 0.05228 | 1 |
| M · drop every fifth lifting row per body | 5.232 | 12.116 | 0.05217 | 1 |
| Blank · all readings, gray frames | 19.358 | 54.447 | 0.11783 | 0 |
| Sparse · rough sketch alone | 29.864 | 66.875 | 0.16126 | 0 |

The [prompt and non-media controls](controls.json) both fail. Holding the starting poses after reading all the JSON, CSV and text sidecars gives 110.31° on the worst link. For an independent uniformly random unit direction, the probability of landing within 7√2 degrees of any target is below 0.00745. Passing the global condition on a single link requires at least 90 of 180 such hits. The union bound for independent draws is below 10⁻¹³⁷ on that link alone.

[Generic tracking controls](generic.json) use only the public calibrations and images. They project the scans to select features, fit a robust perspective pose, and hold the last pose on failed fits. Adjacent Lucas–Kanade flow with 11, 17 and 27 pixel windows, first-view SIFT with match ratios 0.65, 0.80 and 0.95, and a combined tracker all score zero. The combined tracker accepts 857–1,059 pose updates per object, yet its worst global RMS is 78.89°. Accepted local matches can follow a hand or register the wrong face. These experiments test specific baselines and leave room for other approaches.

The [privileged controls](controls.json) give the estimator exact centers with frozen orientations, then exact orientations with frozen centers. Both fail. An ideal observer given exact 6D poses every 6, 12 or 18 frames and at the end can pass by interpolation. Strides of 24, 30, 60, 90 and 120 frames all fail. In particular the one-second stride yields 10.81° global and 29.27° window RMS. Snapshot information at a few landmarks is insufficient for this motion.

See [REPLAY.md](REPLAY.md) for the offline commands, source rebuild and verifier checks.
