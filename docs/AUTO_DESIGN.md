# Auto Design

Launch **AutoGrad.bat**, select an output directory and open **Auto Design**.

1. Enter the axes, mold height, outer radii, winding lengths, ROI semi-axes, wire diameters, groove dimensions and layer gap in mm. For a single custom former, choose its two STL halves in mm. The app measures their cylindrical envelope. The scanner direction comes from the main B₀ setting. For a quick test, load the [example request](../halbach_coils/assets/auto_design_example.json).
2. Choose **maximum peak error** or **minimum R²**. Peak error compares the largest sampled deviation across the ROI and its boundary with the fitted field change from center to edge. R² measures the fit across the interior. A high R² can coexist with large local errors.
3. Click **Design gradient**. Each axis keeps its best five results. The table shows the last updated axis, total attempts, contour levels (N), Tikhonov factor (Tk), signed slope, R², peak error and verification status. A contour level can produce multiple loops.
4. Click **Finish with best** when ready. The search runs until you finish it, including after a passing design appears. Finishing waits for the current candidate, then checks assembly combinations for concentric sets. A difficult route or mold can take several minutes. The closest results remain available if none qualifies.

**Save design settings** writes a reusable request. **Load design settings** also accepts an earlier study's auto_design.json. It starts a fresh search with those dimensions and tolerance, ignoring legacy manual build limits. Keep the original custom STL files accessible.

## Inspecting dimensions

The **3D view** updates as you edit dimensions. Drag to rotate and use the mouse wheel to zoom. Each selected mold has its own color. Dotted rings show the ends of its active winding length. **Inspect layer** selects the ROI shown inside the molds and the layer shown in **Cylinder radial section**. The section shows the bore, outer radius, groove profile and wire diameter. For custom STL halves, the preview uses the measured cylindrical envelope. Hover over a parameter label or value for a short explanation in the current interface language.

## Command line

Run from this checkout with its project environment.

```powershell
.\.venv\Scripts\python.exe -m halbach_coils.coilgen.auto_design halbach_coils/assets/auto_design_example.json --output-dir results/one-click-example
```

Supply a new study directory for each run. For a bounded comparison append `--max-trials 8` (per axis). For a continuous run create an empty `.finish` file in the study directory to finish after the current attempt. Ctrl+C during search interrupts the active attempt and finalizes previously completed trials.

To require R² instead, replace the example's `"max_error_pct": 8` with `"min_r2": 0.98`. To design a set, add rows to `layers` with distinct axes and sufficient radial space. Optional keys include `keys`, `markers`, `fasthenry`, `output_language` (`en` or `es`), and `custom_shell_halves` (two paths for one axis).

## Reading the result

**Summary.txt** lists the current leaders and output paths. **auto_design.json** holds the request, counters, latest outcome, retained results and their evidence. Each axis keeps up to five candidates, with one temporary working directory across the study. Displaced candidate directories are deleted during the search. Copy any lower-ranked result you want to preserve before it is displaced.

Verified molds rank first. Within 2% of the strongest remaining slope magnitude, the selector favors space for winding, then lower peak error and electrical losses. Unfilled slots show near misses. A failed or unresolved field test, winding failure or failed CAD check cannot qualify. The CLI returns zero only for a verified result. Use the selected mold paths or the completed **Assembly/** parts for a set. Inspect field plots through **Results > Open field plots**.

The selector checks return routing, terminal access, insulated wire overlap and bend geometry. It derives a geometric bend floor from the wire radius. Tighter spacing, tighter bends and uncertain groove webs reduce winding preference. The conservative web estimate includes subtraction allowances. A negative bound prompts inspection and does not establish actual overlap. The exported mold must still pass connectivity and round-cable fit checks. The software cannot infer printer accuracy, enamel strain limits or actual winding access from dimensions alone. Inspect thin webs and test a coupon before fabrication.

## Winding coupon and field survey

For a completed study, crop printable samples from its selected mold with the command below. The tool verifies the selected STL hashes, extracts up to three 30 mm patches (turns, crossover and terminal exit where present), and reloads each exported file. Use a new output directory. Print in the planned material and orientation, wind with the specified insulated wire, and record measured wire diameter, wall survival, tightest bend, access at the crossover and fit at the exit.

```powershell
.\.venv\Scripts\python.exe -m halbach_coils.coilgen.auto_bench results/one-click-example/auto_design.json x coupons results/example-coupons
```

For field comparison, measure the signed component along B₀ at the same physical XYZ locations with equal and opposite currents. Use the documented terminal polarity and record current magnitude. Supply CSV columns `x_mm,y_mm,z_mm,b_plus_mT,b_minus_mT`. The tool subtracts each pair to cancel static background, divides by twice the current, and evaluates the simulated path at those same points. Sample across the ROI and near its edge.

```powershell
.\.venv\Scripts\python.exe -m halbach_coils.coilgen.auto_bench results/one-click-example/auto_design.json x survey field-map.csv --current-a 1
```

The output reports measured and simulated slopes, R² and peak fit errors on the survey points, plus the RMS difference, peak difference and its location. Positive current follows the selected winding's `positive_gradient_current` direction. Two points suffice for a slope. Take additional distributed samples to distinguish field curvature from a straight line. The model excludes external supply wiring. Store the raw readings, current calibration and build observations with the study so the fabrication profile can be revised from measured evidence.
