# Auto Design

Launch `AutoGrad.bat`, select an output directory and open **Auto Design**. Choose the gradients, enter the cylinder and winding dimensions in mm, then choose **Design gradient**. For a first simulation use **Load design settings** and open [the example request](../halbach_coils/assets/auto_design_example.json). Its allowances illustrate a numerical study. Set your wire and fabrication limits for your own design.

- Each selected axis takes a mold outer radius, active winding length and three ROI semi-axes. The layers share a mold height, wire/build profile and signed B₀. Radius determines nesting order. For a single custom former, choose its two mm STL halves. The GUI measures its dimensions.
- The insulated diameter determines physical fit. The bare diameter and selected material determine electrical area and analytical resistance. The turn and crossover gaps are surface-to-surface distances. The wall requirement bounds the plastic between separate grooves on the same layer. Minimum bend radius applies to the winding and both terminals.
- Choose maximum peak field error (%) or minimum volume R². The evaluator fits the signed field along B₀ across the ROI at 1 A. Peak error is relative to the fitted field change from the ROI center to one edge. Both measures appear in the result regardless of which one controls acceptance.
- **Stop** cancels the worker and its children and retains the study manifest and partial outputs. **Save design settings** writes a request you can reuse in either interface. FastHenry is optional.

## Inspecting dimensions

The **3D view** updates as you edit dimensions. Drag to rotate and use the mouse wheel to zoom. Each selected mold has its own color. Dotted rings show the ends of its active winding length. **Inspect layer** selects the ROI shown inside the molds and the layer shown in **Cylinder radial section**. The section shows the bore, outer radius, groove profile and wire diameter. For custom STL halves, the preview uses the measured cylindrical envelope. Hover over a parameter label or value for a short explanation in the current interface language.

## Command line

Run from this checkout with its project environment.

```powershell
.\.venv\Scripts\python.exe -m halbach_coils.coilgen.auto_design halbach_coils/assets/auto_design_example.json --output-dir results/one-click-example
```

Supply a new study directory for each run. To require R² instead, replace the example's `"max_error_pct": 8` with `"min_r2": 0.98`. To design a set, add rows to `layers` with distinct axes and sufficient radial space. Optional keys include `keys`, `markers`, `fasthenry`, `output_language` (`en` or `es`), and `custom_shell_halves` (two paths for one axis).

## Reading the result

Open **Summary.txt** for the selected axis, efficiency, field error, clearance, bend radius and output paths. **auto_design.json** holds each attempt, effective settings or the referenced geometry report, field refinement history, signed current direction, limiting physical locations, and checked CAD sources. A successful single-axis design has its mold under the selected candidate directory. For a completed multi-axis set use the STLs under **Assembly/** (localized in Spanish). Inspect the saved plots through **Results > Open field plots**.

The search spends its budget on regularization and contour levels, and tries alternative cuts and ramps on difficult geometries. Provisional estimates guide which paths receive expensive terminal and field checks. Every accepted path passes the final-conductor tests. The fit can calibrate a uniform offset and gain. Only sampled volume and boundary points contribute to the reported field quality.

Round-wire gaps use nonlocal segment distances. Groove checks use conservative separating bounds on the actual ordered sections, including subtraction allowances. A lower-bound failure means the requested web could not be established. Bend radius is evaluated at the wire-diameter length scale and on the analytic terminal curves. The final CAD check tests the full round cable against the triangles of its own exported mold, including bends between centerline samples. The solver also checks the return-layer pattern, accessible terminal ends, mold integrity and ROI occupancy. Wire installation through a specific printed crossover is a bench observation.

**No verified design** means the explored candidates failed, or calculations ended without sufficient evidence. Review the limiting dimensions and individual statuses before changing a requirement. The running, cancelled, error and complete states are recorded separately. The CLI returns zero for a completed verified design.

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
