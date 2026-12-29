# Keep three moving heads pointed at one another

A technician lifts, turns and exchanges three packages. We want to replay the motion on a test rig. Each package carries a **virtual pointing head** at the origin of its own coordinate system. At each update the rig needs two aim directions per head, one toward each of the other heads. Reconstruct those six steering traces from the recording and calibration.

The axes of each head turn with its package. A pair of heads can stay the same distance apart yet need very different steering commands. Aim at the other origin even if a hand or package blocks the line of sight. The virtual heads are geometric points, independent of any physical markers visible on the packages.

## Inputs

Use the files in `/workspace/assets/`.

* `handling.mp4` is one continuous view from a fixed camera. Index its 1,080 frames from 0 through 1079 in presentation order. Use every frame, including stationary periods and occlusions.
* **B** is the yellow bottle, **C** the red and white cylindrical can and **T** the rectangular tin with a gold lid. Keep each identity throughout the recording.
* `B.csv`, `C.csv` and `T.csv` are approximate surface scans. Each row after the header gives a point `x,y,z` in millimeters in that package's local axes. The scans omit the attached tracking hardware.
* In `mounts.json`, `pose0` gives the three local-to-camera poses at frame 0. A pose is a 3 by 4 matrix `[R | p]`. It maps a local point `x` to `R x + p` in camera coordinates. The last column `p` is the head position in millimeters.
* Camera X points right, Y down and Z forward. For a camera point `q`, divide the first two entries of `K q` by its third entry to obtain pixel column and row. Pixel (0, 0) is centered at the upper left. The support plane approximately satisfies `table.normal · q = table.offset_mm`. Packages can leave this plane.

## Steering traces

Use these ordered pairs, with the emitting head first.

```text
BC   TB   BT   CB   TC   CT
```

For any nonzero vector `v`, let `unit(v) = v / ||v||₂`. For pair XY at frame `t`, compute the unit vector toward Y expressed in the **current local axes of X**.

```text
u[t] = unit(transpose(R_X[t]) (p_Y[t] - p_X[t]))
```

Each trace has 180 updates. For update `b = 0, …, 179`, average the six instantaneous unit vectors from frames `6b` through `6b + 5`, then normalize the result.

```text
d[b] = unit(u[6b] + u[6b + 1] + … + u[6b + 5])
```

The reverse link uses the other package's axes. Compute it separately.

## Output

Write one regular UTF-8 JSON file to `/workspace/answer.json` of at most 65,536 bytes, without a byte-order mark. Submit one object with exactly the six pair identifiers above as keys, in any order. Each value is a list of exactly 180 vectors in chronological order. Each vector is a list of three JSON integers `[x, y, z]` in local axis order, each in **[−10000, 10000]**. A vector must have at least one nonzero component. For instance, multiply an estimated unit direction by 10000 and round each component to the nearest integer. The grader normalizes each submitted vector.

Duplicate keys, extra fields, booleans and floating-point literals are invalid.

## Scoring

The reference directions come from synchronized motion capture. Let `a[b]` be your normalized submission, `d[b]` the reference and `θ[b]` the angle between them in degrees. RMS means the square root of the arithmetic mean of the squared values.

For **each ordered pair** you must meet all three limits.

1. The RMS of `θ` over all 180 updates is at most **7 degrees**.
2. The RMS of `θ` in **every** contiguous window of 10 updates is at most **15 degrees**. The first window starts at update 0 and the last at 170.
3. Steering increments must also agree. For `b = 1, …, 179`, compute the dimensionless error `||(a[b] - a[b-1]) - (d[b] - d[b-1])||₂`. Its RMS over all 179 steps must be at most **0.12**.

The grader compares unrounded metrics with a numerical allowance of `1e-10` added to each limit. Reward is 1 if the complete file is valid and all six traces pass, and 0 otherwise.
