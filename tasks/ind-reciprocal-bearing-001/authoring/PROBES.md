# Robustness experiments

The sample and all scoring rules were fixed before tracking. These checks were planned after the fifth complete solve and before running any of these cue perturbations. They use the same recording, initial calibration, directed pairs and bins for every run. Keep the whole outcome, even if the reference method fails under a perturbation.

## Reference sensitivity

Run each from fresh in-memory configuration. Use NumPy's default generator with seed 20261229. Iterate in the written order of each input table. All random draws are independent and uniform on the specified intervals.

* **J1 and J2** move every manually read bead, medallion and lid center by up to one pixel along each image axis. Use the seed above for J1 and its successor for J2.
* **S** moves every rough screen center by up to four pixels along each axis and perturbs all three orientation categories by up to four degrees per component. Retain the time axis.
* **D** omits every fifth rough sketch row from each object, counted from one. Keep first and last rows to preserve the initialized motion range.
* **M** omits every fifth lifted-frame marker seed row per object, counted from one. Keep the calibration frame and the table-turn correspondences needed to define marker identity.
* **Blank** preserves every manual cue and every public non-media asset, replacing the images by constant middle gray. This measures how much information is carried by hand readings alone.
* **Sparse** uses only the piecewise rough sketch and approximate table constraints, with no marker reads and no image processing.

The label "manual" describes measurements made visually on the public movie while constructing the reference. The source of the scoring trajectories is a separate motion capture system. These are finite sensitivity tests of one estimator. A failure under a perturbation remains relevant to reproducibility even if a different estimator could recover the motion.

## Controls

1. Read only the task statement and command a constant direction. Separately read the statement and every JSON, CSV and text file in the supplied workspace, keeping the initial poses throughout.
2. Try adjacent Lucas–Kanade tracking and first-view SIFT matching with calibrated PnP. Vary tracking window or ratio test. Include the initial contour, print and optical-flow stage of the reference with its task-specific initialization.
3. Use measurement-stream controls with true centers but frozen attitudes, and with true attitudes but frozen centers. Give an idealized observer exact poses at regular strides of 6, 12, 18, 24, 30, 60, 90 and 120 frames plus the last frame. Interpolate translation linearly and orientation by the shortest rotation. These privileged diagnostics measure temporal information loss. No privileged values go into the reference or public calibration beyond the stated first frame.
