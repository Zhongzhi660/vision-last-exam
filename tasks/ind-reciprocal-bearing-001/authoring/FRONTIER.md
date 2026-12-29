# Offline blind trial

A single independent run scored **0**. The result describes that attempt only. The PR self-evaluation identifies the model and test configuration.

## Conditions

- The solver received a clean copy of the English instructions and 5 asset files with normalized file times. It had no parent conversation, reference implementation, labels, verifier access or grading feedback. The finalized answer was graded once, then rechecked for reproducibility against the same task.
- Network access was disabled (`web_search = 0`). Shell commands ran in a separate Linux network namespace with Landlock file restrictions. Local Python, numerical and image processing libraries, a compiler and inspection of the supplied or derived images were allowed. No outside data retrieval was permitted.
- 238 tool calls between 2026-12-29T08:29:02.503Z and 2026-12-29T09:46:12.434Z, spanning 77 min 9 s. This interval measures the gap between the first and last recorded calls, excluding time outside them. The pilot used a local harness separate from the Harbor oracle and empty-answer controls.

## Outcome

All six 180-command traces were present and valid. The solver reported fitting scan-based geometry and hand-marked image points to the footage, tracking contour, texture and marker evidence with a depth buffer and a joint temporal optimization, then bridging occlusion intervals from neighboring visible poses.

All six full-trace and all six increment checks passed. Two of the six worst-window checks failed. In the table below, a failing window is one of 171 contiguous ten-command intervals on that link.

| Link | Full RMS (degrees) | Worst two seconds (degrees) | Increment RMS | Failing windows |
|---|---:|---:|---:|---:|
| BC | 5.2697 | 18.3991 | 0.04102 | 8 |
| CB | 4.9159 | 15.2345 | 0.04187 | 2 |
| BT | 3.3404 | 5.7071 | 0.03445 | 0 |
| TB | 2.3698 | 5.4225 | 0.02134 | 0 |
| CT | 4.4151 | 7.9014 | 0.05109 | 0 |
| TC | 3.8724 | 8.0126 | 0.03892 | 0 |

The failures concentrate where the red-and-white can changes position behind the hand at frames 462–498. Both directions between the bottle and this can have their largest six-frame errors at frames 462–467. The worst BC window is 438–497. The failure is local, even though the complete trace would pass a global error check.

A separate rederivation used the measured 3D poses and an atan2 of cross-product length and dot product for the angle. It matched every aggregate to within 1e-11. Shifting all measured trajectories by −2, −1, 0, 1 and 2 frames with endpoint replication gave BC window maxima of 22.12°, 19.80°, 18.40°, 18.36° and 19.63°. The weaker CB failure disappears at positive shifts. BC exceeds 15° in all five runs. These are diagnostic comparisons, with no time shifts in scoring.

## Reproducibility identifiers

The input digest is SHA-256 over sorted UTF-8 lines of the form `<lowercase file SHA-256>  <relative path>\n`, with two spaces, forward slashes and one LF per line. Paths are relative to the blind workspace and consist of `instruction.md` and `assets/...`.

- Input digest `f619ab4aa836e43ef9445dfd1ac6b1c9cf9bd3fefe7308b765499e4478162305`
- Final submitted bytes SHA-256 `c0a1fe63cdeaf0aca4ac3e786f1973e4fdf7b65fc3fe7ec49f677ed67133db23`
