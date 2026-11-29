# Auto Design implementation plan

**Auto Design** is AutoGrad's one-click gradient designer. The user specifies the physical geometry and an allowable field error. AutoGrad selects the winding parameters, routes the conductor, verifies its field and winding clearances, and produces a mold or concentric assembly. The recommendation is the strongest verified gradient per ampere among the candidates evaluated, with a preference for easier winding when efficiencies are close.

**Status as of 2026-11-29.** The selector, GUI, CLI, mold export and concentric assembly selection are implemented on the fork's `codex/auto-design` branch. Auto Design now includes a live 3D dimension preview, the Pipeline radial section for each selected mold, and English and Spanish parameter tooltips. Physical calibration is the remaining milestone. Start with the [Auto Design guide and example](AUTO_DESIGN.md).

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
| Scanner and build profile | Remember the signed B₀ direction, wire material, conducting area or bare diameter, insulated outside diameter, required surface gaps, minimum printable wall between grooves, and minimum bend radius. Allow separate spacing requirements for neighboring turns and designed crossovers. Show the active values before launch. |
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

Use a bounded search over **Tikhonov regularization** and **integer contour level count**. Keep the existing axis-aware routing and recovery code responsible for interconnections, ramps and terminal routing. Track the effective settings after a recovery, because they can differ from the requested cut.

| Stage | Decision and handoff |
| --- | --- |
| 1. Preflight | Resolve the physical configuration and check the ROI against its own bore, shell wall and groove geometry, wire fit, winding length, and layer radii. Return an explicit dimensional conflict when one is provable. Use measured dimensions for a custom shell. |
| 2. Explore | Include the axis preset as a baseline. Start with about five regularization values spaced logarithmically across the existing axis-specific sweep range. For each, try about four contour counts from sparse to crowded. Estimate local pitch as the contour step divided by the surface gradient magnitude of the stream function. Use that estimate near crowded regions to place trials on both sides of the expected spacing limit. |
| 3. Screen | Connect and route the winding using the existing recovery paths. Check clearance and the actual return-path distribution. From the surviving windings, advance a mix of high-slope, low-error, and generously spaced designs. Retain a near-threshold field candidate because adding leads can change its rank. Preliminary fields qualify a candidate for more work. |
| 4. Refine | Try nearby integer level counts, including odd counts, and logarithmic midpoints in regularization where neighboring trials straddle a limit. Try fewer levels if every initial winding is crowded. Extend a promising search boundary once within budget. Deduplicate parameter pairs and preserve the baseline result for comparison. |
| 5. Verify finalists | Generate both terminal leads. Measure the actual open conductor, recompute its field, and apply every required field and manufacturing check. A promising winding with a terminal-only failure gets a bounded alternative lead route. Promote the next candidate if it still fails. |
| 6. Produce the winner | Apply the ranking below, carve the leading candidate's mold, and validate the reloaded STL. Try the next finalist if the mold fails. Publish the selected, verified artifact with its hashes and effective settings. |

The release starts with up to **20 coarse windings and eight local refinements per axis**. Each coarse regularization starts at 12 contours. The pitch estimate sets a density limit between 6 and 24 contours. The search also samples sparse and intermediate counts. Up to eight candidates enter the initial terminal checks, stopping early at six passes. Two intermediate contour counts can resolve a measured pass/fail bracket. When a stage runs out of viable candidates, the selector can try a bounded set of alternate connections or widen the cuts for a bend failure. If CAD eliminates every finalist, up to three further screened windings receive terminal and mold checks. Studies record the actual counts and elapsed time.

### Keep candidate evaluation affordable

- Reuse one continuous solve per regularization value across its contour-count trials. Isolate each candidate's mutable inputs. Downstream evaluation rescales the target field in place. Check cached and cold evaluations for equivalent results and repeat with reversed candidate order. [Engine stages](../pyCoilGen/pyCoilGen_release.py) · [Field normalization](../pyCoilGen/sub_functions/evaluate_field_errors.py)
- Use the same numerical stages for screening and manufacturing. Delay plots, full manufacturing exports and FastHenry until they affect the decision. Compute DC resistance from resistivity, path length and conducting area. Perform optional inductance extraction on the winner, or earlier when the user explicitly requires an electrical limit. [Gradient runner](../halbach_coils/coilgen/gradient.py) · [Electrical evaluation](../halbach_coils/coilgen/final_electrical.py)
- Give Auto Design, Sweep and Pipeline one shared winding verdict. The current sweep uses collision count to infer validity. Pipeline also checks unresolved return distribution. Use the regression where a physically clear Gy winding still fails its required return pattern. [Sweep](../halbach_coils/coilgen/sweep.py) · [Pipeline](../halbach_coils/run_pipeline.py) · [Return-path evidence](RETURN_PATH_REPRODUCTION.md)

## Manufacturing acceptance

| Check | Acceptance rule |
| --- | --- |
| Wire clearance | Measure nonlocal 3D segment distances and subtract the insulated outside diameter. Apply the required gap for the relevant pair of branches. Keep the connected-neighbor exclusion tied to actual wire size as the search distance grows. Include the closing segment of a pre-lead winding and use open-path rules for the final conductor. Record the location and positive margin on passing designs. [Wire geometry](../pyCoilGen/helpers/wire_geometry.py) |
| Grooves and return layers | Measure the remaining material between distinct same-layer grooves with their effective profile and expansion. Check intended junctions and underpasses using their assigned geometry. Require the requested return pattern, valid layer transitions and crossover clearance. [Geometry recovery](GEOMETRY_RECOVERY.md) |
| Bends and access | Evaluate bends on a physical arc-length scale along the winding, transitions and leads. Verify accessible groove entry, terminal exit and a usable winding direction at crossovers. The production lead path currently treats bend and groove recommendations as advisory. Auto Design must enforce the build profile and retain the limiting location. [Lead routing](../halbach_coils/coilgen/leads.py) · [Lead validation](../halbach_coils/coilgen/lead_surface.py) |
| Mold and assembly | Check permitted envelopes, groove walls and required openings, then reload the exported mold to verify integrity and fit. For concentric coils include interlayer conductors, other formers, alignment keys and B₀ marks when requested. [Assembly checks](../halbach_coils/coilgen/assembly.py) |

Calibrate build-profile limits with a printed coupon containing a close parallel pair, crossover and lead exit. Record the actual wire, print process and observed fit. Distinguish a design that passes simulation from a physically wound and measured prototype.

## Ranking and failure behavior

1. Admit finalists only when all requested checks have passed and terminal polarity produces the specified gradient. Record physical failures, incomplete evidence and worker errors separately.
2. Find the greatest verified efficiency at the required polarity. Include candidates within 2% of **that single best value** in the near-tie group. Revisit the band after physical winding trials.
3. Within the group prefer greater minimum same-layer turn clearance margin, then lower peak field error, then lower resistive power at equal gradient (`R/η²`). Resolve exact ties with a stable candidate identifier. If final CAD eliminates a candidate, apply the rule again to the remaining eligible set.
4. For concentric coils, retain two or three verified alternatives per axis. Try the leading combination and substitute alternatives for axes involved in an assembly conflict. Keep requested radii and per-axis ROIs fixed. With comparable current capability per axis, prefer the passing set with the highest weakest-axis efficiency. Publish the set after final assembly checks. [Batch geometry and fit](BATCH_AND_ASSEMBLY.md)

When the budget ends without a winner, report the best measured near miss and its limiting requirement in physical units. For example, “The best field-compliant winding left 0.12 mm of turn gap against 0.20 mm required.” Give the number of candidates evaluated at each stage. Distinguish a proven dimensional conflict from exhaustion of a finite search. Preserve diagnostics and cancellation status.

## Implementation milestones

Complete the stages in order for a single axis, then add assembly selection. Reuse the current configuration, presets, job runner, localization, and output conventions. The checklist records completed and verified deliverables.

- [x] **1. Final-field scoring.** The CLI and reusable scorer reproduce all three archived cases on the first grid. With refinement, the 5% peak-error test returned 2.10% for Gx, 1.28% for Gy, and 16.48% for Gz. Tests cover signed B₀, uniform offset, off-axis distortion, degenerate fields, unstable decisions and the saved-conductor CLI.
- [x] **2. Manufacturing verdict.** The shared return-path verdict, positive round-wire gaps, whole-path bend check, terminal access and groove-web bounds run on the modeled geometry. A regression covers collision-free parallel turns that fail both the requested wire gap and the groove-wall limit.
- [x] **3. Headless single-axis selector.** The bounded search isolates candidates, reuses continuous solutions, promotes finalists, retries routing and mold failures, and records the evidence for each trial. At two contour counts the cold and cached Gx centerlines matched within 10⁻¹² m when the evaluation order was reversed.
- [x] **4. One-click GUI and CLI.** Both entry points dispatch the same request to the same selector. A regression loads a Spanish R² request with signed B₀, saves it in the GUI and compares the resulting GUI and CLI requests. Cancelled studies retain their status and partial evidence.
- [x] **5. Concentric assembly selection.** The selector retains up to three verified molds per axis and tries combinations in order of weakest-axis efficiency. The retry regression rejects the first mold and the first assembled combination. A separate integration study used a fixed candidate list with the production winding, lead, field and CAD stages and exported a checked Gx/Gz set.
- [ ] **6. Physical validation.** Print the coupon, wind a selected prototype, and measure its field at known current across the stated ROI. Compare simulated and measured slope and field error, record the difficult winding locations, and use the evidence to calibrate the build profile.

### Verification studies

- The bundled Gx example screened 28 windings and evaluated ten terminal paths in 314 seconds. Its 39 mm outer radius, 170 mm mold height, 15 mm spherical ROI, 1.5 mm insulated wire, 3 × 3 mm groove and 8% peak-error limit selected 10 contours at regularization 100. The final slope was **4.137 mT/m/A**, volume R² **0.999975**, peak deviation **0.968%**, wire gap **≥ 1.406 mm** and minimum bend radius **1.870 mm**. The groove-wall lower bound was **0.107 mm** against a 0.10 mm requirement. An independent six-candidate reference on the same geometry verified one mold at 2.845 mT/m/A. Both trials used finite candidate sets.
- A second CLI run requested **R² ≥ 0.98**, a 10 mm spherical ROI and a 1 mm bend radius. A 3.991 mT/m/A candidate passed field and winding checks but its mold clipped the round wire. The selector recovered and exported a 3.606 mT/m/A design with R² 0.999928 and peak deviation 1.648%. It screened 28 windings and completed in 288 seconds.
- A reduced-mesh campaign screened 28 Gx, 33 Gy and 28 Gz candidates with 1.5 mm insulated wire and a 2 mm minimum bend radius. None passed all checks. Six additional reference candidates per axis also failed, taking 31, 69 and 35 seconds respectively. The Gy diagnostics included a winding with zero collisions and an unresolved return-path distribution.
- At a 1.5 mm minimum bend radius, a six-candidate Gx reference study at the production mesh took 78 seconds. Three candidates passed the field, bend and spacing checks, with slopes up to 4.536 mT/m/A. The reloaded 1.6 mm-wide grooves on all three interfered with the 1.5 mm round cable. This exposed a missing CAD check. The selector now checks every segment against its own exported former and tries the next finalist on failure.
- The focused two-layer CAD study used 3 mm-wide grooves, a 39 mm Gx outer radius and a 47 mm Gz outer radius, a 170 mm mold height and a 10 mm spherical ROI per axis. With a 1 mm bend requirement and 15% peak-error limit, the selected slopes were 3.606 and 1.278 mT/m/A. Both round cables passed their own groove-fit check. The assembler validated interlayer fit, keys, marks and the reloaded output parts.
- Use the bench commands in the [guide](AUTO_DESIGN.md) to crop coupons and compare paired-current field measurements. Record the wire, print process and signed measurements before describing any winding as physically validated.
- Release verification passed all 589 tests. The two CLI winners passed a separate reload of their exported molds and conductor hashes. The example produced three STL coupons at the closest turns, crossover and lead exit. A separate custom-shell test carved two input halves and verified their mutual fit and each half against the round cable.
- Running the bundled example again in an empty directory reproduced all 28 candidate settings and decisions, the same selected conductor coordinates, and a byte-identical mold STL (SHA-256).
