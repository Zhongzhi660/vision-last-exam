# Offline blind trial

A single independent run scored **0**. The result describes that attempt only. The PR self-evaluation identifies the model and test configuration.

## Conditions

- The solver received a clean copy of the English instructions and 9 asset files with normalized file times. It had no parent conversation, reference implementation, labels, verifier access or grading feedback. The finalized answer was graded once, then rechecked for reproducibility against the same task.
- Network access was disabled (`web_search = 0`). Shell commands ran in a separate Linux network namespace with Landlock file restrictions. Local Python, numerical and image processing libraries, a compiler and inspection of the supplied or derived images were allowed. No outside data retrieval was permitted.
- 147 tool calls between 2026-12-29T07:01:43.017Z and 2026-12-29T07:43:13.612Z, spanning 41 min 30 s. This interval measures the gap between the first and last recorded calls, excluding time outside them. The pilot used a local harness separate from the Harbor oracle and empty-answer controls.

## Outcome

The answer had all 15 complete cycles in the right order. It satisfied 89 of 90 numerical tests, counting each Euclidean position as one test. The only failure was the fourth closed aperture in run B. It reported 8.28 mm for a measured 2.480887 mm, an error of 5.799113 mm against the pre-existing 5 mm limit. Substituting just this measured aperture in a separate diagnostic copy changed the reward to 1. The submitted answer and the grading rule are unchanged.

The solver combined motor-band timing and hand-checked video frames, estimated travel by thresholding demodulated sound, and used stereo triangulation with bidirectional tracking. Its largest timing error was 0.056 s, its largest position error was 17.79 mm, and its largest peak-height error was 4.56 mm, rounding upward. The pilot came close to solving the task. At a nominal 100 mm/s, its aperture error corresponds to about 58 ms of motor travel. Distinguishing a nearly full stroke from a moderately shorter one was decisive.

The separate [hold audit](holds.py) found 4,878 interior measurements in this hold, ranging from 2.479 to 2.786 mm. Moving each edge independently by −100, −50, 0, 50 or 100 ms gave the same median in all 25 variants. This supports the target's stability. A single near miss gives limited evidence about the population success rate.

## Reproducibility identifiers

The input digest is SHA-256 over sorted UTF-8 lines of the form `<lowercase file SHA-256>  <relative path>\n`, with two spaces, forward slashes and one LF per line. Paths are relative to the blind workspace and consist of `instruction.md` and `assets/...`.

- Input digest `fb47df3009c2daa5c3a44b1baf68e9a61ffa1525e110670b3b367b2775ff0312`
- Final submitted bytes SHA-256 `a7a6cd319669e22a97eb66a3ae1a2268ad0a8c41beca5747f2321f2b9c273a34`
