# Reconstruct the gripper log

## Solvability reason

An occluded jaw still produces a characteristic motor spectrum in each direction, and 37 commissioning strokes tie that sound to physical travel and controller time. The fixed stereo rig and 159 labeled commissioning frames locate a point near the wrist collar even as the fingers disappear behind the tool. Pairing the strokes in time identifies unique intervals on the reconstructed path, whose endpoint averages and maximum heights can be checked against a separate pose logger. On all 15 cycles the largest absolute time, aperture, position and peak errors were 0.124 s, 4.279 mm, 46.639 mm and 16.280 mm, within the respective limits of 0.22 s, 5 mm, 55 mm and 25 mm.

## Selection and later audit

We explored a small-file subset of the archive, inspecting the media, controller operation counts and motor spectra. We chose four commissioning runs and three full test runs before building the end-to-end stereo and acoustic estimator. Its development timing and geometry were checked on these recordings. This is a designed task with a reference implementation, not an independently sampled estimate of performance on the whole archive. The three supplied tests retain every qualifying cycle. We did not remove cycles or swap recordings based on reference error.

As a **post hoc** selection check, we sorted the archive's HDF5 members by increasing compressed byte count. [pool.csv](pool.csv) pins ranks 1–14. Rank 5 was retrieved after the first pilot to complete this audit. The stroke counts under the published rule are 1, 2, 3, 2, 2, 3, 12, 9, 6, 10, 8, 4, 10 and 12. All seven records with six or more strokes appear in the task, four for commissioning and three for evaluation. No assertion of preregistration or coverage of larger files is intended. [pool.py](pool.py) verifies this finding without running the image or audio model.

## What is measured

[REASSEMBLE](https://doi.org/10.48436/0ewrv-8cb44), published by TU Wien Research Data in 2025, supplies uncut assembly trials. See [NOTICE](../NOTICE) for credit, changes and license. The three test runs come from January 2025. A separate four runs provide commissioning data. The public identifiers were permuted once, and [protocol.json](protocol.json) records the assignment and the SHA-256 of every original HDF5 member.

| Packet | Original session | Stereo pairs | Complete cycles |
|---|---|---:|---:|
| A | 2025-01-11-15-32-26 | 1,088 | 6 |
| B | 2025-01-14-11-28-33 | 1,491 | 6 |
| C | 2025-01-11-14-59-16 | 967 | 3 |

The evaluated targets do not consult annotations about successful actions, visual clicks or microphone detections. The gripper log is the sum of the two finger displacements in `robot_state/gripper_positions`, in meters before conversion. We apply the stroke and plateau rules in the [instructions](../instruction.md) directly to the logged updates. All holds have over 100 interior samples, with at most 0.810 mm peak-to-peak variation. The measured gaps range from 2.481 to 59.931 mm. The shortest interval between strokes is 1.790 s, well over twice the timing tolerance. The exact count and chronological order prevent any matching ambiguity.

At each pose sample the wrist gauge is defined by the rigid offset
`1000 * [x,y,z] - 240 * R(qw,qx,qy,qz) * [0,0,1]`.
The controller pose and timestamps come from `robot_state/pose` and `timestamps/pose`. This point is a defined tool coordinate. There is no physical marker at the mathematical center. A high point can be slightly below a reported endpoint mean because the average includes time on both sides of that endpoint. Eleven cycles reach at least 37 mm above both means, so copying the higher endpoint fails.

The clocks use the first measured-force timestamp as an internal origin. The first common 15 Hz tick covered by both cameras becomes public zero. The images are nearest actual exposures from `hama1` and `hama2`. Across seven runs the largest deviations from the grid and between paired exposures are 27.563 and 43.674 ms. A fixed mask on the upper right of view one removes an unrelated screen before resizing. A single linear-phase 2.4 kHz high-pass filter attenuates background commands in the decoded `hand_audio` channel. It is applied to complete source recordings before taking any excerpts. The three run tracks contain no inserted sounds, retiming or internal cuts. Quiet periods in the original microphone signal are preserved. The 24-bit PCM export limits additional quantization of faint motor sounds and does not imply 24 bits of source precision. The source contains no per-sample acoustic clock. The observed offset between motor and controller is an empirical calibration.

[ledger.json](ledger.json) stores stroke membership summaries and camera timing. [crosscheck.py](crosscheck.py) reads the logs again using a vector quaternion rotation, explicit interpolation brackets and a separate stroke grouping loop. It checks 150 scalar entries, all calibration labels, video decodes and WAV dimensions. Maximum disagreement was below 0.000000050 s or 0.0000005 mm, as expected from serialization. This verifies faithful extraction. It does not measure the absolute accuracy of robot kinematics.

## Why both modalities help

The main uncertainty in this industrial instrumentation problem is decoding hidden displacement and pose. A timing-only synchronization answer as in `ind-av-lathe-sync-001`, a machine fault category as in `ind-machine-fault-av-001`, or a single offset as in [the insertion task](https://github.com/vision-last-exam/vision-last-exam/pull/353) would omit the required stroke geometry. In particular, an unsuccessful attempt can make a sustained motor sound and yield a complete entry without a visible part moving.

The reference fits a regularized spectral classifier on central sections of commissioning pulses. It estimates the effective lost travel at the motor ramps from the calibration pulses and uses sound duration to estimate the remaining aperture. For vision, 16 approximate collar centers per view from the commissioning recordings fit the two projection matrices. The median and largest in-sample reprojection residuals are 2.64 and 6.59 exported pixels. These values quantify the calibration fit. A learned multichannel correlation filter scores likely wrist locations. Summing the responses at projections of the same candidate 3D position keeps both views consistent, then short temporal filtering rejects isolated false matches. The solution reads only public assets.

| Quantity | Mean absolute error | Maximum | Inclusive limit |
|---|---:|---:|---:|
| Closing time, s | 0.029 | 0.067 | 0.22 |
| Opening time, s | 0.050 | 0.124 | 0.22 |
| Aperture, mm | 1.616 | 4.279 | 5 |
| Closing point, Euclidean mm | 14.502 | 36.273 | 55 |
| Opening point, Euclidean mm | 19.504 | 46.638 | 55 |
| Peak height, mm | 7.893 | 16.280 | 25 |

Timing allows several camera exposures and observed recording skew. A 5 mm gap error corresponds to only 50 ms of nominal closing travel. Stereo uncertainty depends on viewing direction. Across the commissioning coordinates, linearization of the two projections gives a median of approximately 5.3 mm per pixel along the least constrained 3D direction. This, the collar's finite extent, camera asynchrony and depth discretization motivate looser 3D limits than for the vertical component alone.

Running [holds.py](holds.py) with 25 independent combinations of shifts of the two plateau edges by up to 100 ms changes a median by at most 0.207 mm across all 15 cycles. Some consecutive readings repeat the same encoder value. This tests window sensitivity, without assuming the rows are statistically independent. See the [blind pilot](FRONTIER.md) for the one aperture that crossed the stated threshold.

## Controls and limits

[controls.py](controls.py) gives 0 for a prompt-only constant log and a calibration-table-only estimate of typical gap and location, even granting the number of calibration sessions. Motor detection with a fixed location fails. Wrist motion minima with the correct cycle counts and a typical gap fail. Replacing just the gaps with one calibration median also fails. Taking peaks of total energy or of the strongest FFT bin fails even when granted the true counts and apertures. These are individual counterexamples to shortcuts. They do not preclude every possible solution using one modality.

The separate [stream checks](stream_controls.py) never decode video pixels. The only audio stream in each WAV file is 24-bit PCM. With FFprobe 7.0.2 every full packet is 3,072 bytes. Only the final partial packet varies, and there is no AAC or embedded sound. All runs have one H.264 stream each. The model trained on calibration sound and applied to the three microphone tracks recovers all 30 transition times and all 15 gaps within tolerance. Using the median calibration position for this sound-only estimate gets 0/30 endpoint positions and 5/15 heights. It scores 0.

To check whether compressed video statistics could substitute for spatial measurements, we fit 18 nearest-neighbor and ridge maps from packet sizes, keyframe flags and neighboring size summaries to the 159 calibration positions. The 180 packet-only attempts with duration and count guesses all fail. So do all 18 combinations with decoded motor audio. None recovers a single endpoint within 55 mm. Even supplying true counts to 144 packet-peak variants, or true times and gaps to the 18 position regressors, yields no passing table. The best such position model gets 7/15 heights. These are finite controls. Run `python authoring/stream_controls.py` with FFprobe on PATH to repeat them.


For a direct stereo control, give every method the true stroke times and compare the nearest 30 frame pairs at identical indices against the logged quarter-second positions. For 12, 24, 48 and 96 normalized cross-correlation templates per camera, the numbers beyond 55 mm are 14, 10, 13 and 6. The learned and temporally filtered stereo path misses none. Using grid steps of 12, 14 and 16 mm with respective filter penalties of 0.09, 0.12 and 0.16 also passes the full task.

The acoustic model is sensitive to calibration. With the published 0.15 s lag, changing the spectral regularizer from 0.15 to 0.09 or 0.22 and separately shortening the minimum tone from 0.12 to 0.10 s all pass. Raising that minimum to 0.14 s loses one cycle. Repeating training and inference with a lag of 0.13 s misses a cycle and 0.17 s produces a maximum 5.223 mm gap error. This is an offline inverse problem on specific recordings. The runs and thresholds were developed with the source measurements available and do not establish generalization to other robots.

## Reproduction

Only the optional source retrieval step needs network access. The three test and four commissioning members are under `data/` in the [source archive](https://researchdata.tuwien.ac.at/records/0ewrv-8cb44). The helper uses range requests and checks each ZIP entry's length, CRC and SHA-256. An existing directory of the same HDF5 members works directly. Use Python 3.11, h5py 3.16.0, NumPy 2.2.6, SciPy 1.15.3, opencv-python-headless 4.13.0.92 and the x86-64 static FFmpeg 7.0.2 binary packaged with imageio-ffmpeg. Different encoder builds can change compressed bytes. Run from the task root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
raw=$(mktemp -d)
out=$(mktemp -d)
python authoring/fetch.py "$raw"
ff=$(python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
python authoring/rebuild.py "$raw" "$out" --ffmpeg "$ff"
diff -qr environment/assets "$out/environment/assets"
cmp tests/gt.json "$out/tests/gt.json"
cmp authoring/ledger.json "$out/authoring/ledger.json"
python authoring/crosscheck.py "$raw"
python authoring/holds.py "$raw"
# Optional coverage audit, also downloads seven unused HDF5 members.
python authoring/pool.py "$raw"
python authoring/check_grader.py
python authoring/controls.py
python authoring/controls.py --step 12 --reg 0.09
python authoring/controls.py --step 16 --reg 0.16
```

The pinned rebuild reproduced the nine public files, the private ledger and the answer key byte for byte. The additional shell test checks 121 cases, including an exact 33–44–55 vector and a deviation orthogonal to it by only 10 raised to the power −70 mm. All comparisons use exact rational arithmetic on JSON decimals. The container verification returned 1 for the reference and 0 for an empty workspace. The public data amount to 28,406,820 bytes.
