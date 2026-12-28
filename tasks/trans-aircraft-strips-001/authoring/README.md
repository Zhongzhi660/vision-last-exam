# Restoring an aircraft recognition archive

**GPT-6.3 Astra received reward 0 on all four end-to-end trials.** The high trials completed 9 and 31 entries. The xhigh trials completed 24 and 50. All four used an airgapped solver (no web search) and submitted valid files on time. Even the best missed 24 photograph assignments.

An entry has a planform, front and side view in each of two drawing styles, plus four halftones taken from unknown viewpoints. The 360 drawings are loose. The 240 photographs have become 2,400 pieces with no pairing information. The interior strips can be reflected about either axis and have slipped by up to 24 pixels. A plausible match at any one stage can contradict the other photographs, the opposite margin, or a different projection of the same aircraft.

**What is verified.** The published page pairs and recorded cuts supply the [key](../tests/gt.json). The [worked solution](../solution/solve.py) assembles the strips and drawing groups from pixels alone. To relate photographs to drawings, it uses explicit [visual observations](../solution/observations.csv) written with access to the source and measurements of the print layout. Its recognition step includes judgment. The uniqueness checks below apply to the stated measurements and observations on this particular collection. We also test recognition separately without the written observations. Only the whole-task trials below measure end-to-end model performance.

## Offline self-evaluation

The [plan and input hashes](protocol.json) were fixed before these attempts. Each trial used a fresh Linux container, the English instruction and only the solver assets. The model could use a shell and inspect images. It could not see the scorer, reference files, other attempts or the auxiliary experiments below. Each run requested 4 CPUs, 8 GiB and a 10,800-second wall-clock limit including inference and tools. The solver was airgapped (network disabled, `web_search = 0`). An external harness relayed the prompt, tool results and images to a third-party Responses API. GPT-6.3 Astra and the reasoning levels below are the endpoint's reports. We cannot independently attest to the underlying service.

Each link below contains the submitted UTF-8 JSON and the scoring report. There is no partial reward. Exact entries require all six drawings and four complete photographs. The other columns isolate the sources of error. A photograph is indexed by its left margin. Its restoration includes the entire ordered sequence of strip IDs, corrections and the right margin, independently of the assigned design. A strip counts only if all four of picture, slot, reflection and height match. A design assignment links a left margin to P even if the restoration is imperfect.

| Attempt | Exact entries / 60 | Drawing groups / 60 | Restored / 240 | Correct owners / 240 | Exact strips / 1,920 | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [high1](blind_q-high1.json) | 9 | 44 | 240 | 115 | 1,920 | 0 |
| [high2](blind_q-high2.json) | 31 | 52 | 238 | 174 | 1,915 | 0 |
| [xhigh1](blind_q-xhigh1.json) | 24 | 47 | 240 | 173 | 1,920 | 0 |
| [xhigh2](blind_q-xhigh2.json) | 50 | 55 | 240 | 216 | 1,920 | 0 |
| [Inventory only](text_control.json) | 0 | 0 | 0 | 5 | 0 | 0 |

Full success in 0 of 4 valid visual trials. The independent high control kept the entire inventory and withheld every image. It placed 6/300 non-anchor drawings and 5/240 photographs with their correct owners. This is a check for an easy nonvisual shortcut. It is excluded from the visual total.

**One shared error.** Every trial exchanged S06 and S49 between P09 and P51. The two side silhouettes are 682 × 185 and 677 × 174 pixels after removing the white borders. Even the sum of the absolute differences between the plan lengths (659, 684) and profile lengths (682, 677) favors the wrong swap, 20 against 30 pixels. Look at the stepped nose and long raised cabin roof on S06 and W09. On S49 and W57 the nose glazing runs up to a smoother roof and a low gondola breaks the belly line. F20 has round engine fronts. F19 shows projections below them. See the Beaufort on PDF page 95 and Heinkel He 111 on page 121. The joint drawing assignment recovers both.

**The print was recoverable.** Three trials restored all 240 photographs. The second high trial found all 240 right margins but transposed T0440 and T0370 at positions 2 and 3 of L121, also changing the correction on T0370. It changed the corrections at position 7 of L121 and positions 4 and 6 of L171. Those two left margins still went to the right design. Its 66 ownership errors were on otherwise correctly restored pictures.

**Recognition errors persist with correct drawings.** In table order the four visual trials misfiled 55, 39, 38 and 12 intact photographs even when both the proposed and correct owners had all six drawings right. In the strongest trial the 24 misplaced photographs include the entire four-picture groups exchanged between P38 and P54. Inspect the continuous passenger cabin in L005 against S52 and the long dorsal transition into the fin in L136 against S34 (pages 55–56 and 41–42). The same trial exchanged L173 and L203 with L049 and L222 between P19 and P31. Compare the projecting underside of L173 with the much fuller, curved wing of L049 (pages 175–178). The nine photographs misfiled in every trial were L011, L088, L089, L108, L112, L128, L143, L184 and L205. The four trials did not always choose the same wrong owners.

| Attempt | Seconds | Model turns | Shell calls | Images shown | History reductions | Retriable events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| high1 | 10,635.0 | 258 | 170 | 87 | 3 | 15 |
| high2 | 10,763.4 | 279 | 162 | 123 | 4 | 14 |
| xhigh1 | 10,733.2 | 293 | 201 | 91 | 4 | 13 |
| xhigh2 | 10,754.6 | 277 | 176 | 104 | 3 | 14 |

Every listed attempt returned a valid complete file and a final message within the limit. The harness reported time remaining after each tool and warned during the final 240 seconds. The shell time limit per invocation was 900 seconds. Large histories could drop approximately the oldest third of tool interactions, retaining the original instruction and persistent files. The normal thresholds were 245,000 input tokens or 84 MiB of base64-encoded images. Transport retries and history reductions consume time and can affect performance. The receipts record them. Requests specified priority service. The gateway reported both default and priority service during the study, with the requested reasoning level throughout. The four visual trials share a gateway, model and harness. They do not establish a general failure rate or the time an expert human would require.

The harness returned 405/406 requested displays. The per-display limit was 10,000,000 bytes in lossless PNG. The 900-second shell timeout affected 0 commands.
Display request 117 of high2 was unavailable or too large. A later request for the same path succeeded.

[No visual starts were excluded](interrupted.json).

[review.py](review.py) identifies each changed drawing, misplaced photograph and broken reconstruction. Optionally it writes side-by-side panels for inspection.

## Source and independent answer

The [1943 recognition manual](https://archive.org/details/Fm30-30) prints a labeled aircraft entry on a pair of pages. See [NOTICE](../NOTICE) for provenance and credit. Count the cover of [this scan](https://archive.org/download/Fm30-30/Fm30-30.pdf) as page 1. The six illustrations on a selected odd page face the four photographs on the next page. The target is this original association. Variants and equipment can differ within an entry.

The selection keeps 60 of 82 candidate spreads. Exclusions include visible people, nearly indistinguishable variants, repeated plates, distant silhouettes and nonstandard layouts. For instance, page 52 closely repeats the photographs on page 46 despite a different facing entry. Page 52 was excluded. The design and reference method were developed with the pages available.

- [register.csv](register.csv) maps each selected drawing page to its six shuffled cards and the facing photograph page. [crops.csv](crops.csv) contains exclusive right and bottom bounds in source pixels. A and B are the upper and lower left pictures. C and D are the upper and lower right ones.
- [cuts.csv](cuts.csv) preserves the original sequence and corrections at cutting time. Each ID pool was independently shuffled with Python's `secrets.SystemRandom`. Interior operations and heights were drawn independently and recorded. [atlas.py](atlas.py) uses this saved realization to reproduce all cuts, permutations and the answer exactly.
- [rebuild.py](rebuild.py) verifies the PDF digest, extracts the native one-bit images, locates illustration components, excludes callouts and re-creates all 79 assets. The mask locates the drawing. Retained ink comes directly from the page. The 600 source panels are distinct. The rebuild here gave identical bytes for 79/79 files. Its fallback allows a different zlib encoding of identical pixels.
- A photograph of height at most 1,152 is centered in 1,200 rows, leaving at least 24 white rows at top and bottom. To generate a stored strip, translate by the negative correction and then reflect. Inversion reflects first, then applies the stated correction. Only white pixels can leave the frame. On reversing the cuts, all 240 pictures matched their original crops pixel for pixel.
- Only the inventory and 78 PNGs enter the solver image. Each PNG has only IHDR, IDAT and IEND chunks. Same-kind pieces have identical frame dimensions. The grid positions encode only inventory order. A uniform guess at the five drawing permutations with P held fixed already has probability `1/(60!)^5` of matching. This upper bound ignores all the photographic decisions.

## Reading the cut halftones

There are 9,212,160 possible unordered contacts after excluding two margins touching or a strip meeting itself. A direct search over 18 registrations per contact would make 165,818,880 local comparisons. The 1,920 strips produce 7,680 different ink patterns after considering both axes of reflection and removing all-white top and bottom rows. No other strip or orientation is pixel-identical after a lossless vertical shift. Testing for discarded ink still leaves all 20 choices for 1,906 strips, 16 for ten and 12 for four. Padding alone determines none of the corrections.

The ink dots are visible on both sides of a cut. Two adjacent columns often have ink on alternating rows. Compare boundary statistics to the ink on intact, nearby column boundaries in the pieces themselves. Broader changes in tone also constrain registration.

1. [restore.py](../solution/restore.py) records one side for each margin and both sides of each T piece. It measures 12 columns inward from each of 4,320 exposed edges. Each training example uses two adjacent 5-column × 16-row patches inside an uncut strip or margin. Symmetrize the empirical covariance over both reflection axes.
2. Compare the across-boundary and within-side covariance matrices by a generalized eigendecomposition. Retain both signs of correlation and weight each mode by `r/(1.001-r²)`. Sum patch comparisons down the edge with a filter. Normalize by the two sides' energies using the absolute weights. Add the correlation of the centered, vertically smoothed mean of the first four ink columns.
3. For every possible pair, consider both relative vertical directions and the nine relative shifts from −48 to +48 in steps of 12. Horizontal direction is implicit in which side touches its neighbor. Minimize `round(10^6 × (2 − combined similarity))`. Exclude direct margin-to-margin links and a strip meeting itself. Independently choosing each edge's best neighbor gets 12 sides wrong.
4. Relax the pairing to a square linear assignment. Its optimum is reciprocal here and contains no same-piece contacts. Following the unused side of each successive strip yields 240 disjoint chains. Each goes from a left margin through exactly eight distinct strips to a right margin. If a side has vertical sign `s` and offset `d`, a relative sign `t` and offset `u` give absolute sign `s t` and offset `d + s u` for the next piece. Every inferred offset is allowed, and every right margin ends upright at zero. All strips are used.
5. [seams.py](seams.py) checks integer row and column prices. Their sum at every chosen contact equals its cost. Every unused contact exceeds its price sum by at least 1,000 units in the recorded run. This proves a unique optimum even before requiring reciprocity and chain lengths, since every reciprocal matching is also a square assignment. Recomputing all 18 alignments on every chosen edge with double-precision accumulations gave a minimum gap of 3,194.7 units between first and second, with at most 4.8 units of numerical difference from the stored best costs in the task container. Both the selected sides and their registrations are fixed. Floating-point libraries can change the last digits.

| Seam score on the same pool | Wrong nearest sides | Wrong sides after assignment | Wrong sides or relative alignments after assignment |
| --- | ---: | ---: | ---: |
| Hamming distance of the outer column | 3,259 | 2,581 | 2,959 |
| Smoothed four-column ink density | 42 | 4 | 6 |
| Signed print statistics plus density | 12 | 0 | 0 |

The denominator is 4,320 sides. Each baseline searches both vertical directions and all relative lags. Smoothing is a strong starting point. Assembly is only one part of the question.

## Grouping the six drawing decks

[drawings.py](../solution/drawings.py) removes white padding and rotates U, V and W by −135°, +45° and −45° counterclockwise. It retains the native dimensions. Compare corresponding silhouettes and shaded masks at several resolutions and small displacements. For side profiles compare upper and lower ink quantiles, allowing reversal and linear tilt. Within each triplet use the shared wingspan, length and height. Peaks of the symmetric ink projection give extra evidence for the spacing of paired nacelles in the plan and front views.

Add the three cross-style costs and six within-style costs. Choose 60 disjoint tuples with each drawing used once. A restricted linear program adds improving tuples through [pricing.cpp](../solution/pricing.cpp). The first assignment matches 54 complete source groups. Three pairs exchange both side drawings. For each provisional group, [profiles.py](../solution/profiles.py) uses the other 59 as examples to predict lateral prominence from the profiles. The features include contours, internal gaps and ink at the nose and over the whole body. Add a penalty for disagreement and solve the assignment again. No page numbers or pretrained classifier enter this step.

[certificate.py](certificate.py) checks both assignments with a separate NumPy implementation. The six integer prices for any selected tuple sum to its cost. Every unused tuple exceeds its price sum. This check covers all `60^6 = 46,656,000,000` possible tuples by fixing P and U and lower-bounding the remaining costs before enumerating the survivors. Every complete assignment uses every price once.

| Drawing objective | Sum | Minimum excess per changed row | Gap to second place | Exchange at second place |
| --- | ---: | ---: | ---: | --- |
| Geometry and shape | 2,348,247 | 963 | 3,540 | S and W between P44 and P54 |
| With profile prediction | 2,614,623 | 1,740 | 6,364 | S and W between P12 and P54 |

Units are 0.0001 and only comparable within a stage. Four changed rows already cost more than the reported gap. Changing a single row is impossible. The program evaluates all 54,870 two-row exchanges and checks all potentially competitive three-row completions. In the closest final alternative the four-engine F41 would go with S20's slender tube and blunt end glazing. S34's large triangular dorsal transition to the fin would go to the two-engine F59. Check the corresponding views in the original pairs on PDF pages 41–42 and 85–86.

[baselines.py](baselines.py) compares size matching and direct same-view overlap. These give 1/60 complete groups with either raw or filled masks. Even choosing the best of 75 spanning trees of independently optimized pairwise assignments gives at most 8/60. The joint solution kept all 60 groups under four independent relabelings of the cost arrays at each of three profile weights, rotations perturbed by ±0.1° or ±0.25°, and thresholds of 65 or 115 instead of 90.

## Relating individual photographs to drawings

Smooth the one-bit photographs locally to read shape beneath the dot pattern. Inspect nacelle count and shape, the line of the cockpit roof, the wing root and tip, fin arrangement, floats, struts and gun positions. The [observations](../solution/observations.csv) contain one row of visual evidence per recovered photograph and per recovered drawing group. A photograph requires the listed traits. A drawing group is allowed to have the listed traits. An omitted photo trait is unconstrained. Omitting a compatible trait on a drawing can exclude a possible solution. Every individual trait is allowed on at least two designs. The observations are selective and subject to review.

| Traits | What to compare |
| --- | --- |
| one, two, three, four | Visible propeller or nacelle stations on the design. Mechanically coupled engines driving one propeller share one station. |
| singlefin, twinfin, ovalfin, flatfin, slant-fin | Count the vertical fins and look for an oval cap, flat crown or swept leading edge. |
| body, hull, booms, pylon | Conventional central fuselage, stepped boat hull, separated tail booms or a raised wing support. |
| bar-tail, round-tail, pointed-tail, high-tail, thin-tail | A near-straight bar or rounded outline of the horizontal tail, a tapering point, an elevated tailplane or a thin aft fuselage. |
| radial, spindle, chin, short-nose, long-nose, aft-spikes | Blunt circular versus streamlined cowling, projection under the nose, nose length relative to the wing and cockpit, or pointed extensions behind the nacelles. |
| short-hood, long-hood, split-hood, high-roof, low-roof | Extent of the canopy, a substantial opaque gap between glazed sections, or the height of the cabin above the fuselage. Thin glazing bars alone do not warrant split-hood. |
| glass, turret, mid-turret, aft-turret, windows, transport | Glazed nose, gun station, its position relative to wing and fin, cabin windows or a long passenger cabin. |
| highwing, lowwing, gull, upturn, struts | Attachment height, reversal of wing slope, raised outer panels or tips, and visible braces. |
| broad, narrow-wing, wide-root, taper, narrow-tip | Chord compared with span, root chord and degree of narrowing toward the outer panels. |
| straight-edge, straight-trailing, curved-wing, roundtip, clip-tip | Long straight section of the outline, straight rear edge, bowed planform, rounded tip or cut end. |
| deep-body, narrow-body, slender, long-body, belly | Body depth in profile, frontal width, build, body length or a local ventral bulge. |
| fixed-wheels, twin-floats, wing-floats | Exposed fixed undercarriage, two long main floats, or separate smaller floats under the wings. |
| mushroom, blunt-turret | A disk on a slender stalk above the fuselage, or a blunt glazed station at the end rather than a sharp taper. |

[recognize.py](../solution/recognize.py) retains a photo-to-design edge if all the observed photo traits are compatible. This leaves 455 edges for 240 photos, 158 with only one candidate. Find any feasible assignment of four photos per design. Draw an arc from the current owner of each photograph to every other compatible design. Any allocation that preserves the counts moves photographs in cycles, so each change is confined to one strongly connected component. Thirty components have one design. Seven have two or more.

For each candidate quartet, measure the smallest centered ink rectangle of each picture. For each of its three partitions into columns, add the absolute differences in widths within columns and the absolute difference of the two column height sums. Minimize this discrepancy over the partitions. A page may have unequal pictures, so there is no cutoff on a particular difference. Choose disjoint quartets minimizing the total. Resolve each component independently by branching on the design with fewest available quartets. The sum of the remaining per-design minima is a lower bound even if the same photograph appears in several minima.

[photo_audit.py](photo_audit.py) counts the feasible assignments before layout scoring and verifies the best and next distinct covers. Exchanging two columns or changing the order within a column is immaterial.

| Interacting designs | Feasible allocations | Best discrepancy (px) | Next (px) |
| --- | ---: | ---: | ---: |
| P07, P49 | 10 | 4 | 180 |
| P16, P17, P32, P41 | 8 | 52 | 172 |
| P50, P59 | 5 | 36 | 236 |
| P01, P19, P29, P31, P44, P48, P53, P58 | 10,656 | 132 | 164 |
| P11, P14, P24, P26, P39, P47 | 93 | 76 | 108 |
| P05, P09, P12, P21, P34, P40 | 144 | 344 | 352 |
| P35, P38 | 2 | 16 | 232 |

The visual requirements and capacity constraints alone leave 114,164,121,600 allocations. With the layout measurements, the best total is 1,600 and the next is 1,608. The best allocation agrees with all source pages. Using plain ink bounding boxes or halving or doubling the width contribution gives the same 240 assignments.

**The closest exchange.** The alternative moves L060 from P05 to P12, L084 from P12 to P40 and L162 from P40 to P05. Compare the tapered wing, plain tail cone and rounded fin of L060 with P05. The narrow bands across the vertical tail also recur on L224. The small silhouettes in L084 give little individual evidence. Use the nearly straight wings and close nacelles together with the other photographs and the four-per-design constraint. Look at the short rounded horizontal tail and the dorsal projection in L162 against S32. See PDF pages 163–164, 85–86 and 97–98. The best discrepancies on those three pages are 12, 168 and 16 pixels. After the exchange they become 8, 180 and 16 respectively. The four photographs on the first page alone would favor the wrong choice. A separate three-way visual comparison also recovered the published assignment.

**Sensitivity to visual judgments.** Delete each of the 948 required photo traits once. In 515 cases no new candidate appears. In 210 further cases no added link lies on a feasible cycle. In 29 cases a new cover ties or beats the preferred one. These are important observations to scrutinize. For instance, L208 shows a dark mushroom on a short stalk behind the cockpit, ahead of a larger rear blister. Compare S58 and S08 on PDF pages 87 and 91. L177 has a long, straight section of wing either side of two deep nacelles. The comparison with L020 involves the curved planform P51 and straighter P28.

**Restricted comparison.** For each of the 29 sensitive omissions and seven closest alternative covers, present the changed photographs and their competing six-view designs with new labels and random order. Supply only the counts common to both assignments. No names, keys, proposed links or score feedback. A single GPT-6.3 Astra high response per comparison gave 36/36 exact decisions and 94/94 assignments, covering 53 distinct photographs. These contrasts are selected with the worked solution. They test local discriminability. [contrasts.py](contrasts.py) reproduces the inputs, hashes and scoring in [contrasts.json](contrasts.json). The procedure does not test all possible errors in the written observations.

## Recognition without written observations

Can a solver obtain the associations from the supplied photographs and drawings without the author’s recognition table? Here is a separate calculation with raw visual readings from GPT-6.3 Astra high. It uses the pixel reconstruction above. It never sends the model page numbers, the cut record, the recognition notes, the key, proposed assignments or correctness feedback. Each request uses anonymous labels for designs and pictures with no tools or conversation history. The gateway returned 110 completed responses across the stages below. This is an assisted calculation. These responses are **not** additional attempts at the complete task.

**Initial recognition protocol.** [reading_inputs.py](reading_inputs.py) and [catalogue.py](catalogue.py) reproduce the randomized inputs and scoring from [catalogue.json](catalogue.json). The two-pass plan predates the first requests. In each pass, show every design and five photographs at a time. Change the ordering and the illustrations between passes. For each photograph, ask for four choices. Give the first 12, 9 or 6 points by stated confidence and the next three 4, 2 and 1. A capacity-four assignment maximizes total points. For a separate check, connect the pooled choice to any disagreeing first choice. Give a fresh request all the photographs allocated to the connected designs, splitting large components into groups of at most six. Accept the first complete response in each case. The 96 initial and nine comparison requests gave 480 valid rankings and nine valid allocations.

| Readout | Correct photographs / 240 | Exact groups / 60 |
| --- | ---: | ---: |
| First choices, pass 1 | 219 | 35 |
| First choices, pass 2 | 220 | 33 |
| Capacity four, pass 1 | 220 | 43 |
| Capacity four, pass 2 | 215 | 39 |
| Pooled with capacity four | 225 | 46 |
| Pooled with restricted comparisons | 234 | 54 |

**Including print layout.** The separate [layout plan and predictions](vote_layout.json) record a sensitivity check defined when 65 of the 96 requests were available, before comparison with the source. For each design allow any photograph with positive support in either pass or the restricted comparison. This gives 1,193 links and 631,940 candidate quartets. For each of the three layout discrepancies `d` defined above, use `log(1 + (d / 8)²)`, choosing the best partition. This softer cost allows for uneven printing. [vote_layout.py](vote_layout.py) maximizes votes minus the weighted discrepancy with a disjoint assignment. All nine predictions were saved before scoring.

| Points for the comparison choice | Layout weight 1 | Weight 2 | Weight 4 |
| --- | ---: | ---: | ---: |
| 0 | 231 | 232 | 232 |
| 6 | 234 | **236** | 238 |
| 12 | 234 | 234 | 238 |

The cells count correct photographs out of 240. The designated setting of 6 and 2 exchanges L064 with L096 and L194 with L203. The first pair illustrates the limits of a single viewing angle. The light perforations in the trailing surfaces of L096 are also visible in L183. The small spinner and the outlined star on the fuselage in L064 also occur on L188. Compare the other pictures with P50 and P59 on pages 65–66 and 33–34. Swapping the two raises the combined absolute layout discrepancy from 36 to 332 pixels.

**A failure of the shortlist.** Both independent passes put L203 with P55. Neither included its actual owner P19. The capacity constraint then displaces L194, even though both passes identify it confidently. Simply admitting every design and relying on the original votes and dimensions also leaves a real ambiguity. Exchanging L203 with L107 preserves both pages' discrepancies of 8 and 20 pixels and both pictures' equal votes for P55. Compare the exposed round wing engines and the central propeller in L107 to the single long nose of the damaged L203. Check F09 against F55, and pages 179–180 against 175–176. Resolving this requires another reading of the imagery.

**Exploratory follow-up.** After seeing the errors, we used a general disagreement rule. Connect all owners proposed by the nine layout settings for a photograph and any common first choice of both catalogue passes. For each of the five nontrivial components, present all assigned pictures, both drawing triplets per design and the measured widths and heights. The rule selected 48 photographs. [reconcile.py](reconcile.py) reconstructs and scores all [five responses](reconciliation.json). These replace each affected allocation outright. The resulting 238/240 correct assignments fix the four previous mistakes but exchange L181 and L229. P02 has an elliptical planform with a continuously curved trailing edge. P58 has longer straight sections, a bulkier body and a pronounced ventral radiator. Compare L229 with P02 and L181 with P58 on pages 79–82. Swapping them raises the absolute layout discrepancy from 48 to 160 pixels.

**Retrospective reconstruction.** Keep every photo-to-design link suggested in any of the six initial readouts, nine layout settings or final comparison pass. The union allows a photograph to move independently of the other decisions made in a request. This leaves 294 distinct links and 140,032 feasible allocations. Apply exactly the same disjoint cover and absolute discrepancy as in the worked solution. The best total is 1,600 and the next is 1,616. This recovers 240/240 owners. Each of the following smaller pools also recovered all 240 under the same rule.

| Retained proposals | Links | Feasible allocations | Gap (px) |
| --- | ---: | ---: | ---: |
| Designated layout and last comparison | 246 | 8 | 112 |
| All layout settings and last comparison | 253 | 112 | 16 |
| All 14 capacity-respecting readouts | 280 | 67,584 | 16 |
| All 16 readouts | 294 | 140,032 | 16 |

[replay_votes.py](replay_votes.py) recomputes the groups, the requests, the proposals and the final cover. For an isolated replay, retain just the loose assets, code and 110 reply texts with request digests. Omit the key, all CSV files except the inventory, all stored predictions, the source pages and all trial records. In a fresh network-disabled task container this reproduced all 110 request digests. The output matched the 60 source entries as JSON and received 1.0 when scored outside the solver container.

The final union and the five follow-up cases were designed with earlier errors known. They give a reproducible route to the published answer. They do not estimate how often a fresh solver would succeed. The uniqueness proofs for these covers depend on the evidence admitted by each procedure. None asserts that every possible observer would read every aircraft correctly.

## Reproduction

Use the task directory and its Dockerfile dependencies, including g++. The visual replay uses the saved responses and does not contact any model or site. The source check is optional and separately requires PyMuPDF and the PDF linked above.

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
python3 -B authoring/check.py
python3 -B authoring/baselines.py --relabel --sensitivity
python3 -B authoring/certificate.py environment/assets /tmp/drawings.json
python3 -B authoring/seams.py --baselines --compare-key --save /tmp/strips.json
python3 -B authoring/photo_audit.py /tmp/strips.json --omit
python3 -B authoring/contrasts.py /tmp/drawings.json /tmp/strips.json --images
python3 -B authoring/catalogue.py /tmp/drawings.json /tmp/strips.json --images
python3 -B authoring/vote_layout.py /tmp/drawings.json /tmp/strips.json
python3 -B authoring/reconcile.py /tmp/drawings.json /tmp/strips.json --images
python3 -B authoring/replay_votes.py /tmp/replies.json --pack
python3 -B authoring/replay_votes.py /tmp/answer.json --inputs /tmp/replies.json --images --sensitivity
VLE_WORKSPACE_DIR=/tmp VLE_LOG_DIR=/tmp/aircraft-check bash tests/test.sh
python3 -B authoring/review.py /tmp/aircraft-errors
python3 -B authoring/rebuild.py /path/to/Fm30-30.pdf
```

[check.py](check.py) verifies the input hashes and replays the stored submissions against the actual scorer. Four equivalent answers passed. It rejected 193 malformed or missing submissions and 6,840 structurally valid but incorrect ones. The latter include changes to every interior position, flip and height. The reward is binary. The finer counts in the verifier report award no partial credit.

In a separate local check, 2,755 pieces changed IDs and 1,441 interior strips received another reflection. The written observations moved with their pictures and planforms. A fresh network-disabled container with the new sheets and solution recovered all 60 entries after undoing the relabeling and reflections. This checks bookkeeping and reliance on order, with the same underlying visual evidence.
