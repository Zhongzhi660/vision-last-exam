# Reconstruct the gripper log

An assembly cell recorded several runs of a parallel-jaw gripper. Recover every close–reopen cycle in runs `A`, `B` and `C`. For each cycle, measure the two stroke times, the distance left between the jaws, the wrist positions at both strokes and the greatest wrist height reached in between. Count attempts even if a part slips, stays in place or is never picked up.

## Recordings and calibration

All inputs are in `/workspace/assets/`. Each run has a continuous color movie (`.mp4`) and a separate wrist microphone recording (`.wav`). Each movie frame pairs two fixed views side by side, left then right, each 480 by 360 pixels. Both cameras are sampled at their nearest exposures to the same 15 Hz grid. Individual exposure times differ from the grid by up to 28 ms. A fixed mask hides a peripheral screen in the left view. Zero-based frame n is at n/15 seconds. The mono 16 kHz, 24-bit PCM track starts at the same nominal zero. Use a separate clock for each run.

A common 2.4 kHz high-pass filter suppresses background speech in every microphone track, including calibration. No time intervals were removed from the test runs. The microphone has a large dynamic range, quiet intervals and loud contact transients. Keep playback volume low. There is a systematic recording offset. The middle of a motor sound typically trails the controller stroke time by about 0.15 s, with some variation. The normal free stroke speed is about 100 mm/s inward and roughly twice as fast outward, with ramps at the ends. Fully open is nominally 80 mm.

Use the commissioning data from other runs of this cell. The two calibration streams have independent indices.

- `bench.mp4` is a filmstrip of sampled grayscale stereo frames. Entry i of `frames_mm` in `bench.json` is the wrist gauge point for frame i in millimeters.
- `projection` in that file holds two approximate projection matrices, in view order. Multiply a matrix by [X,Y,Z,1] as a column, then divide the first two coordinates by the third. The result is local to that half-frame, in pixels, with (0,0) at the top left pixel center, u rightward and v downward. Allow several pixels of calibration error.
- `bench.wav` concatenates two-second recordings. Clip i starts at sample 32000 i and is centered on a controller stroke at local time 1.000 s. Entry i of `pulses` gives [before, after] jaw separations in millimeters. There may be other sounds or adjacent motion in the same clip.

## What the log measures

The gauge point is rigidly attached near the center of the metal wrist collar, 240 mm back from the controller pose origin along the tool axis toward the arm. Report [X,Y,Z] in the stationary cell coordinate system defined by the commissioning data. Positive Z is upward. The gauge stays on the wrist even when the jaws are empty.

The reference instrument records time-stamped jaw separation and wrist pose independently of the cameras. The following definitions specify the targets. The instrument logs for the test runs are withheld.

- Take jaw updates of at least 0.5 mm in absolute change, timed at the later sample. Group consecutive such updates in the same direction with at most 0.56 s between them. Retain groups with at least 8 mm net change between the median separations just before and just after the group. For first and last update times F and L, those windows in seconds are [F−0.075,F) and (L+0.10,L+0.26). In these runs qualifying strokes alternate, starting with a close from over 76 mm, then reopening to over 76 mm. Pair each close with the following reopen.
- `close_s` and `open_s` are the times in seconds of these strokes, each the mean of its update times weighted by absolute separation changes. These are times within the motion, even if there is no impact.
- `gap_mm` is the median separation during the hold, strictly after the last closing update plus 0.26 s and strictly before the first reopening update minus 0.15 s. The separation is stable in this interval.
- `at_close_mm` and `at_open_mm` are the mean gauge positions around the respective stroke times. Each mean uses 51 equally spaced samples of the linearly interpolated gauge trajectory, from 0.125 s before to 0.125 s after, including both ends.
- `peak_z_mm` is the maximum recorded gauge Z between the two stroke times, inclusive. Report an absolute coordinate.

## Submission and grading

Write a regular UTF-8 JSON file at `/workspace/answer.json`, at most 1,048,576 bytes, without a byte-order mark. Submit one object with exactly the keys `A`, `B`, `C`. Each value is an array of all cycles in chronological order by close time. Each cycle has precisely the following fields, with placeholders replaced by numbers.

```text
{
  "close_s": <number>,
  "open_s": <number>,
  "gap_mm": <number>,
  "at_close_mm": [<number>, <number>, <number>],
  "at_open_mm": [<number>, <number>, <number>],
  "peak_z_mm": <number>
}
```

Keys must be unique with no surrounding whitespace. Use finite JSON numbers only, with at most 100 coefficient digits after excluding leading zeros and an absolute decimal exponent at most 200 after accounting for fractional places. Strings and booleans are invalid as numbers.

Reward is 1 only if all runs have the correct counts and all corresponding rows pass every limit. Each time must be within 0.22 s, each gap within 5 mm, each position within 55 mm in three-dimensional Euclidean distance, and each peak height within 25 mm. Limits are inclusive. References are stored to seven decimal places in seconds and six in millimeters. Submitted numbers are compared without rounding. All other submissions score 0.
