# Auto Design implementation plan

**Auto Design** is AutoGrad's one-click gradient designer. The user specifies the physical geometry and an allowable field error. AutoGrad selects the winding parameters, routes the conductor, verifies its field and winding clearances, and produces a mold or concentric assembly. The recommendation is the strongest verified gradient per ampere among the candidates evaluated, with a preference for easier winding when efficiencies are close.

**Status as of 2026-12-11.** The selector, GUI, CLI, mold export and concentric assembly selection are implemented on the fork's `codex/auto-design` branch. Auto Design now includes a live 3D dimension preview, the Pipeline radial section for each selected mold, and English and Spanish parameter tooltips. The optimizer runs continuously and keeps five results per axis. Physical calibration is the remaining milestone. Start with the [Auto Design guide and example](AUTO_DESIGN.md).

### Score an existing final conductor

From the fork root with the project dependencies installed, pass the final STL and the three ROI semi-axes in millimetres. Keep the matching `*_current_path.npz` beside the STL.

```powershell
python -m halbach_coils.coilgen.field_score "path/to/Gradient_wire_0_with_leads.stl" --roi-mm 20 20 20 --max-error-pct 5
```

Use `--min-r2 0.98` to select the volume R² criterion. Omitting both tolerances produces a single-grid survey. JSON output records the scores, worst location, sampling counts and decision at each refinement. Threshold checks require two consecutive agreeing decisions, with up to three grids. Exit codes are 0 for a survey or passing result, 1 for failed or unresolved field quality, and 2 for invalid input.

## User inputs and results

| Input | Behavior |
| --- | --- |
| Geometry | Choose the axis or axes, cylinder dimensions, winding length, ROI radius or ellipsoid semi-axes, groove width and depth, and crossing-layer gap. Concentric designs also specify layer radii. Derive working radii and usable winding lengths through the existing configuration. Keep the requested geometry fixed during search. |
| Wire and scanner | Enter bare and insulated wire diameters. Inherit signed B₀ from scanner settings. Copper is the default. Derive fit decisions without manual bend, gap or wall settings. |
| Field tolerance | Default to **maximum sampled field deviation over the ROI (%)**. Also accept **minimum volume R²**, such as 0.98. Apply the criterion the user selected. Always report both metrics. An explicitly requested absolute gradient at a specified current or a bound on uniform offset is a separate requirement. |

The result shows signed slope in mT/m/A, peak field deviation and its XYZ location, volume R², closest wire gap and location, tightest bend and location, and terminal polarity. Include the chosen configuration, actual contour and routing decisions, analytical resistance, optional FastHenry results, and a plain-language reason for the choice. Keep the usual organized mold, field, and diagnostic outputs. Use the same request and ranking logic for the GUI and CLI.

## Field acceptance

1. Evaluate the actual retained winding **with both terminal leads** at 1 A using the existing Biot–Savart evaluator. Use physical XYZ and the signed component `B_parallel = B · B0_hat`. The modeled path runs between the terminals and excludes external supply wiring. Preserve the existing field and target-error reports. [Coordinate convention](B0_FRAME.md) · [Final field evaluator](../halbach_coils/coilgen/final_field.py)
2. Fit `B_parallel = b + ηu` using points throughout the ROI, where `u` is position along the requested gradient axis in metres. Use a deterministic, approximately volume-uniform validation grid independent of the solver target grid. Fit the slope and offset and compute R² on the interior samples. The existing solver grid repeats center and polar samples. A centerline fit would also miss off-axis distortions. [Target generation](../halbach_coils/coilgen/geometry.py)
3. Evaluate that same fit on both the interior and a separately sampled ellipsoid boundary, including the axial tips. With `r_u` the ROI semi-axis along the gradient, calculate `peak_error_pct = 100 × max(|B_parallel − b − ηu|) / (|η| × r_u)`. This percentage uses the fitted field amplitude from the ROI center to one edge. It assumes gain and uniform offset can be calibrated. Record the offset. Compute volume R² as `1 − Σ(residual²) / Σ((B_parallel − mean(B_parallel))²)`. Reject nonfinite or degenerate fits, including effectively zero slope or undefined R².
4. Re-evaluate finalists on a finer grid and refine around the worst locations. Record grid definitions and convergence. A threshold decision that changes with refinement requires another check. If the verification budget expires with the decision unstable, label it unresolved. Keep sampled peak deviation distinct from the existing error against the solver's target amplitude.

### Regression cases from the feasibility study

These are simulated results from the archived three-axis assembly with B₀ = +Y, 2 mm round wire, and 20 mm ROI semi-axes. The final current paths were checked against their saved conductor STL hashes. For the reported fit, use cell centers of a 17 × 17 × 17 Cartesian grid clipped to the interior of the sphere (2,553 points). For peak deviation, add 768 Fibonacci-sphere boundary points and the six axial tips. Surface gap is the closest nonlocal centerline distance minus the modeled 2 mm wire diameter, using the existing open-path adjacency rule.

| Axis | Efficiency (mT/m/A) | Volume R² | Peak deviation from fit | Closest wire gap |
| --- | ---: | ---: | ---: | ---: |
| Gx | 4.522 | 0.99995 | 2.08% | 0.021 mm |
| Gy | 1.291 | 0.99997 | 1.27% | 0.130 mm |
| Gz | 1.246 | 0.99707 | 16.36% | 0.470 mm |

An R²-only threshold of 0.98 admits all three on field quality. A 5% peak-error limit rejects Gz. A profile requiring 0.10 mm of clearance everywhere rejects the archived Gx on spacing. These examples test independent decisions. The local campaign is in `experiments/comparacion_pycoilgen/validation/assembly_final/` and is excluded from Git. Use small portable fixtures for automated tests and the full local paths for benchmark runs. [Historical validation and original target-error figures](VALIDATION.md)

## Candidate search

Use the same continuous generator in the GUI and CLI. Advance one attempt per axis in round-robin order. Preserve the user's physical geometry, ROI and criterion at every step.

1. Estimate packing capacity as the smaller of half the usable winding length and half the design circumference, divided by the larger of groove width and insulated diameter. Start near 42% of capacity to leave room for returns. This is a heuristic for contour levels, not a physical turn count. Favor paired Gz levels early, then include odd levels during exploration.
2. For a large radial ROI (at least 75% of bore radius), start at factors 100, 30 and 500 with nearby counts. For smaller ROIs bracket the configured factor with 100 and 20000. The 143 mm Gz case starts at 28, 24 and 32 levels. Its archived 28-level design at factor 8531 was a scale reference only.
3. Try neighboring counts around the leader, reducing density first when crowded. Refine regularization in log space using a quadratic minimum only inside a measured valley for similar counts and the same routing. Otherwise bisect measured intervals or try a smaller step. Adjust count using solved contour step divided by high current density. Vary cut side, bend smoothing and contour offset. Interleave broad deterministic probes so one local optimum cannot end the search.
4. Reuse the continuous solution for consecutive compatible counts. Limit internal cut retries to one per screening attempt. Reject failed connections and unresolved return patterns. Route leads and score the actual final conductor for every surviving candidate. Build and reload a mold only if it can enter the verified shortlist. Candidate failures return control to the search.
5. Persist a compact manifest, summary, counters and five leaders per axis. Only remove displaced directories owned by the new study. A single additional directory can exist during evaluation. Finish on explicit request or the optional per-axis CLI trial count. The search cannot prove a global optimum or infeasibility.

## Manufacturing acceptance

Use the insulated radius as the geometric bend floor and reject interfering wires or inaccessible terminals. Measure nonlocal gaps, bends, and conservative groove separation on the routed path. A negative web bound alone is inconclusive. Report it as an advisory. Check the full round conductor against the actual reloaded mold. For custom halves discard detached carving debris only if the total volume is at most 0.001 mm³ and less than one part per million of the main solid. Retain significant disconnected components for rejection. Real winding and print limits require physical tests.

## Ranking and failure behavior

Rank verified molds by absolute slope. Within 2% of the best remaining slope, favor the mean of four dimensionless margins, each clipped to [0, 1]. The reference scales are the greater of groove width minus diameter and 0.1 diameter for same-layer spacing, 0.1 diameter for overall wire gap and groove web, and 1.5 diameters for bend radius. These are soft preferences. Break ties by same-layer gap, peak error, power per squared gradient and directory. Fill remaining slots by distance from the chosen field limit, then geometric shortfall. Keep failed checks visible and ineligible for selection.

For multiple axes try retained verified combinations in descending weakest-axis efficiency. Only select a set passing joint validation. Finish with no_verified_design if none qualifies, distinguishing this from cancellation or a program error. Never relax a requested threshold.

## Implementation milestones

Complete the stages in order for a single axis, then add assembly selection. Reuse the current configuration, presets, job runner, localization, and output conventions. The checklist records completed and verified deliverables.

- [x] **1. Final-field scoring.** The CLI and reusable scorer reproduce all three archived cases on the first grid. With refinement, the 5% peak-error test returned 2.10% for Gx, 1.28% for Gy, and 16.48% for Gz. Tests cover signed B₀, uniform offset, off-axis distortion, degenerate fields, unstable decisions and the saved-conductor CLI.
- [x] **2. Manufacturing verdict.** The shared return-path verdict, positive round-wire gaps, whole-path bend check, terminal access and groove-web bounds run on the modeled geometry. A regression covers collision-free parallel turns that fail both the requested wire gap and the groove-wall limit.
- [x] **3. Headless single-axis selector.** The continuous search isolates candidates, reuses continuous solutions, retries routing and mold failures and retains the leading evidence. At two contour counts the cold and cached Gx centerlines matched within 10⁻¹² m when the evaluation order was reversed.
- [x] **4. One-click GUI and CLI.** Both entry points dispatch the same request to the same selector. A regression loads a Spanish R² request with signed B₀, saves it in the GUI and compares the resulting GUI and CLI requests. Cancelled studies retain their status and partial evidence.
- [x] **5. Concentric assembly selection.** The selector retains up to five verified molds per axis and tries combinations in order of weakest-axis efficiency. The retry regression rejects the first mold and the first assembled combination. A separate integration study used a fixed candidate list with the production winding, lead, field and CAD stages and exported a checked Gx/Gz set.
- [ ] **6. Physical validation.** Print the coupon, wind a selected prototype, and measure its field at known current across the stated ROI. Compare simulated and measured slope and field error, record the difficult winding locations, and use the evidence to calibrate the build profile.

### Continuous search checks

- The 446.5 mm tall Gz replay with 435 mm winding span, 125 mm spherical ROI and 2 mm wire reached 10.47% peak error at 24 levels and factor 100 on attempt six. After attempt seven the manifest and disk held the same five paths. A separate offset of 0.25 at the same count and factor reduced peak error to 10.15%. The requested 5% remained unmet. A separate R² ≥ 0.98 run at 28 levels and factor 100 verified both custom halves with R² 0.998998 and 11.38% peak error.
- A desktop example rejected the first interfering mold, then exported a verified 10-level Gx at 4.137 mT/m/A and 0.968% peak error. The retention regression runs 42 trials and checks the on-disk limit after every iteration.

### Historical finite-search verification studies

- The bundled Gx example screened 28 windings and evaluated ten terminal paths in 314 seconds. Its 39 mm outer radius, 170 mm mold height, 15 mm spherical ROI, 1.5 mm insulated wire, 3 × 3 mm groove and 8% peak-error limit selected 10 contours at regularization 100. The final slope was **4.137 mT/m/A**, volume R² **0.999975**, peak deviation **0.968%**, wire gap **≥ 1.406 mm** and minimum bend radius **1.870 mm**. The groove-wall lower bound was **0.107 mm** against a 0.10 mm requirement. An independent six-candidate reference on the same geometry verified one mold at 2.845 mT/m/A. Both trials used finite candidate sets.
- A second CLI run requested **R² ≥ 0.98**, a 10 mm spherical ROI and a 1 mm bend radius. A 3.991 mT/m/A candidate passed field and winding checks but its mold clipped the round wire. The selector recovered and exported a 3.606 mT/m/A design with R² 0.999928 and peak deviation 1.648%. It screened 28 windings and completed in 288 seconds.
- A reduced-mesh campaign screened 28 Gx, 33 Gy and 28 Gz candidates with 1.5 mm insulated wire and a 2 mm minimum bend radius. None passed all checks. Six additional reference candidates per axis also failed, taking 31, 69 and 35 seconds respectively. The Gy diagnostics included a winding with zero collisions and an unresolved return-path distribution.
- At a 1.5 mm minimum bend radius, a six-candidate Gx reference study at the production mesh took 78 seconds. Three candidates passed the field, bend and spacing checks, with slopes up to 4.536 mT/m/A. The reloaded 1.6 mm-wide grooves on all three interfered with the 1.5 mm round cable. This exposed a missing CAD check. The selector now checks every segment against its own exported former and tries the next finalist on failure.
- The focused two-layer CAD study used 3 mm-wide grooves, a 39 mm Gx outer radius and a 47 mm Gz outer radius, a 170 mm mold height and a 10 mm spherical ROI per axis. With a 1 mm bend requirement and 15% peak-error limit, the selected slopes were 3.606 and 1.278 mT/m/A. Both round cables passed their own groove-fit check. The assembler validated interlayer fit, keys, marks and the reloaded output parts.
- Use the bench commands in the [guide](AUTO_DESIGN.md) to crop coupons and compare paired-current field measurements. Record the wire, print process and signed measurements before describing any winding as physically validated.
- Release verification passed all 589 tests. The two CLI winners passed a separate reload of their exported molds and conductor hashes. The example produced three STL coupons at the closest turns, crossover and lead exit. A separate custom-shell test carved two input halves and verified their mutual fit and each half against the round cable.
- Running the bundled example again in an empty directory reproduced all 28 candidate settings and decisions, the same selected conductor coordinates, and a byte-identical mold STL (SHA-256).
