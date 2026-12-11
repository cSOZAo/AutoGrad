"""Geometry-first interface for the same request used by the Auto Design CLI."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from halbach_coils.coilgen.auto_design import Layer, Request
from .advanced_controls import _HoverHelp
from .auto_preview import AutoPreview
from .runner import JobCancelled, WorkerRunner


HELP = {
    "Axis": "Include this gradient direction in the design.",
    "Outer radius": "Distance from the cylinder axis to the outside of this mold, in mm.",
    "Winding length": "Length along the cylinder available for this winding, in mm.",
    "ROI Rx": "Distance from the center to the edge of the field evaluation region along X, in mm.",
    "ROI Ry": "Distance from the center to the edge of the field evaluation region along Y, in mm.",
    "ROI Rz": "Distance from the center to the edge of the field evaluation region along Z, in mm.",
    "Cylinder height": "Full end-to-end length of the mold shared by all selected axes, in mm.",
    "Insulated diameter": "Outside diameter of the wire including insulation. Used to check winding clearance and groove fit.",
    "Bare diameter": "Diameter of the metal conductor used to calculate electrical resistance.",
    "Groove height": "Full radial dimension of the groove profile, in mm.",
    "Groove width": "Full width of the groove across the winding, in mm.",
    "Layer gap": "Radial spacing between the two groove layers of one winding, in mm.",
    "STL": "Use two STL halves in mm as the mold for one selected gradient.",
    "Generated cylinder": "Build the mold from the entered cylinder dimensions.",
    "Max. peak error (%)": "Largest allowed field deviation, as a percentage of the fitted field change from the ROI center to its edge.",
    "Minimum R²": "Minimum R² of the linear field fit inside the ROI. A value closer to 1 requires a more linear field.",
    "Standings": "N counts contour levels. Tk is the Tikhonov factor. Δ is peak field error. Only verified molds qualify.",
    "Inspect layer": "Choose the layer whose ROI and radial section are shown.",
}


class AutoPanel(ttk.Frame):
    def __init__(self, master, root):
        super().__init__(master, padding=10)
        self.root = root
        self.enabled, self.layer_fields, self.entries = {}, {}, {}
        self.custom_halves = None
        self._preview_pending = None
        self._tooltips = []
        self.split = ttk.Panedwindow(self, orient="horizontal")
        self.split.pack(fill="both", expand=True)
        form = ttk.Frame(self.split)
        self.split.add(form, weight=0)
        geometry = ttk.LabelFrame(form, text="Geometry (mm)", padding=6)
        geometry.pack(fill="x")
        columns = ("Axis", "Outer radius", "Winding length", "ROI Rx", "ROI Ry", "ROI Rz")
        for col, title in enumerate(columns):
            self._help(ttk.Label(geometry, text=title), title).grid(row=0, column=col, padx=3)
        for row, axis in enumerate("xyz", 1):
            self.enabled[axis] = tk.BooleanVar(value=axis == "x")
            self._help(
                ttk.Checkbutton(geometry, text="G" + axis, variable=self.enabled[axis]), "Axis"
            ).grid(row=row, column=0)
            values = [tk.StringVar(value=str(v)) for v in (39 + 6 * (row - 1), 161.5, 20, 20, 20)]
            self.layer_fields[axis] = values
            for col, var in enumerate(values, 1):
                self._help(ttk.Entry(geometry, textvariable=var, width=8), columns[col]).grid(
                    row=row, column=col, padx=3
                )
        build = ttk.LabelFrame(form, text="Wire and mold (mm)", padding=6)
        build.pack(fill="x", pady=5)
        fields = [
            ("height_mm", "Cylinder height", 170),
            ("wire_mm", "Insulated diameter", 2),
            ("bare_mm", "Bare diameter", 2),
            ("groove_height_mm", "Groove height", 4),
            ("groove_width_mm", "Groove width", 2),
            ("layer_gap_mm", "Layer gap", 0),
        ]
        for i, (key, label, value) in enumerate(fields):
            row, col = divmod(i, 2)
            self._help(ttk.Label(build, text=label), label).grid(
                row=row, column=col * 2, sticky="e", padx=4
            )
            var = self.entries[key] = tk.StringVar(value=str(value))
            self._help(ttk.Entry(build, width=8, textvariable=var), label).grid(
                row=row, column=col * 2 + 1, sticky="w"
            )
        self.shell_label = tk.StringVar(value="")
        self._help(ttk.Button(build, text="Choose STL halves (mm)", command=self._pick_halves), "STL").grid(
            row=5, column=0, columnspan=2
        )
        self._help(
            ttk.Button(build, text="Generated cylinder", command=self._clear_halves), "Generated cylinder"
        ).grid(row=5, column=2, columnspan=2)
        ttk.Label(build, textvariable=self.shell_label, wraplength=360).grid(
            row=6, column=0, columnspan=4, sticky="w"
        )
        options = ttk.Frame(form)
        options.pack(fill="x")
        self.material = "Cu"
        self.criteria = tk.StringVar(value="peak")
        for label, value in [("Max. peak error (%)", "peak"), ("Minimum R²", "r2")]:
            self._help(
                ttk.Radiobutton(
                    options, text=label, value=value, variable=self.criteria, command=self._change_tolerance
                ),
                label,
            ).pack(side="left", padx=4)
        self.tolerance = tk.StringVar(value="5")
        self._help(
            ttk.Entry(options, textvariable=self.tolerance, width=6),
            lambda: "Minimum R²" if self.criteria.get() == "r2" else "Max. peak error (%)",
        ).pack(side="left")
        self.board = ttk.Treeview(
            form,
            columns=("n", "tk", "slope", "r2", "peak", "status"),
            show="headings",
            height=5,
            selectmode="none",
        )
        for key, title, width in zip(
            self.board["columns"], ("N", "Tk", "mT/m/A", "R²", "Δ %", ""), (40, 65, 72, 70, 56, 115)
        ):
            self.board.heading(key, text=title)
            self.board.column(key, width=width, anchor="center")
        self._help(self.board, "Standings")
        self.board.pack(fill="x", pady=4)
        self.preview = AutoPreview(self.split, root.tr)
        self.split.add(self.preview, weight=1)
        self._help(self.preview.layer_box, "Inspect layer")
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=6)
        self.run_btn = ttk.Button(actions, text="Design gradient", command=self._run)
        self.run_btn.pack(side="left")
        self.stop = ttk.Button(actions, text="Finish with best", command=self._finish, state="disabled")
        self.stop.pack(side="left")
        ttk.Button(actions, text="Save design settings", command=self._save).pack(side="left", padx=4)
        ttk.Button(actions, text="Load design settings", command=self._load).pack(side="left")
        self.progress = ttk.Progressbar(actions, mode="indeterminate")
        self.progress.pack(side="left", padx=8)
        self.log = ScrolledText(self, height=3)
        self.log.pack(fill="x")
        self.runner = WorkerRunner(self.log, self.progress, root)
        dimensions = [self.entries[k] for k in self.entries]
        for var in [
            *self.enabled.values(),
            *(v for row in self.layer_fields.values() for v in row),
            *dimensions,
            root.b0_var,
        ]:
            var.trace_add("write", self._schedule_preview)
        self.bind("<Map>", self._schedule_preview, add="+")
        self.bind("<Destroy>", self._cancel_preview, add="+")

    def _help(self, widget, key):
        self._tooltips.append(
            _HoverHelp(widget, lambda: self.root.tr(HELP[key() if callable(key) else key]))
        )
        return widget

    def _cancel_preview(self, event=None):
        if (event is None or event.widget is self) and self._preview_pending is not None:
            self.after_cancel(self._preview_pending)
            self._preview_pending = None

    def _schedule_preview(self, *_):
        self._cancel_preview()
        if self.winfo_ismapped():
            self._preview_pending = self.after(160, self._redraw_preview)

    def _redraw_preview(self):
        self._cancel_preview()
        try:
            _, layers = Request(**self._geometry(), b0=self.root.b0_var.get()).configurations()
            self.preview.set_layers(layers)
        except (ValueError, OSError, OverflowError) as exc:
            message = str(exc)
            if message.startswith("could not convert string to float"):
                message = "Enter the design values to see the preview."
            self.preview.set_layers([], message)

    def retranslate(self):
        self._schedule_preview()

    def _clear_halves(self):
        self.custom_halves = None
        self.shell_label.set("")
        self._schedule_preview()

    def _pick_halves(self):
        from halbach_coils.coilgen.geometry import detect_fusion_cylinder_dims

        files = filedialog.askopenfilenames(parent=self.root, filetypes=[("STL", "*.stl")])
        if not files:
            return
        try:
            axes = [a for a, v in self.enabled.items() if v.get()]
            if len(files) != 2 or len(axes) != 1:
                raise ValueError(self.root.tr("Choose one axis and two STL halves."))
            dims = detect_fusion_cylinder_dims(*files)
            self.custom_halves = tuple(files)
            self.shell_label.set(" + ".join(Path(f).name for f in files))
            self.layer_fields[axes[0]][0].set(f"{dims['outer_r_m'] * 1000:.6g}")
            self.entries["height_mm"].set(f"{dims['axial_length_m'] * 1000:.6g}")
        except (OSError, ValueError) as exc:
            messagebox.showerror(self.root.tr("Invalid parameters"), str(exc), parent=self.root)

    def _change_tolerance(self):
        self.tolerance.set("5" if self.criteria.get() == "peak" else "0.98")

    def _geometry(self):
        values = {k: float(v.get()) for k, v in self.entries.items()}
        layers = []
        for axis, fields in self.layer_fields.items():
            if self.enabled[axis].get():
                radius, length, *roi = [float(v.get()) for v in fields]
                layers.append(Layer(axis, radius, length, roi))
        return dict(layers=layers, custom_shell_halves=self.custom_halves, **values)

    def request(self):
        tol = float(self.tolerance.get())
        req = Request(
            **self._geometry(),
            material=self.material,
            b0=self.root.b0_var.get(),
            max_error_pct=tol if self.criteria.get() == "peak" else None,
            min_r2=tol if self.criteria.get() == "r2" else None,
            output_language=self.root.language_var.get(),
        )
        req.configurations()
        return req

    def _save(self):
        try:
            req = self.request()
            name = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json")
            if name:
                Path(name).write_text(json.dumps(asdict(req), indent=2), encoding="utf8")
        except (ValueError, OSError) as exc:
            messagebox.showerror(self.root.tr("Invalid parameters"), str(exc), parent=self.root)

    def _load(self):
        name = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON", "*.json")])
        if not name:
            return
        try:
            data = json.loads(Path(name).read_text(encoding="utf8"))
            req = Request.from_dict(data.get("request", data))
            req.configurations()
            for k, v in asdict(req).items():
                if k in self.entries:
                    self.entries[k].set(str(v))
            for axis, var in self.enabled.items():
                var.set(any(layer.axis == axis for layer in req.layers))
            for layer in req.layers:
                for var, val in zip(
                    self.layer_fields[layer.axis], (layer.radius_mm, layer.winding_length_mm, *layer.roi_mm)
                ):
                    var.set(str(val))
            self.custom_halves = req.custom_shell_halves
            self.shell_label.set(" + ".join(Path(f).name for f in self.custom_halves or ()))
            self.material = req.material
            self.criteria.set("r2" if req.min_r2 is not None else "peak")
            self.tolerance.set(str(req.min_r2 if req.min_r2 is not None else req.max_error_pct))
            self.root.b0_var.set(req.b0)
            self.root.language_var.set(req.output_language)
            self.root._on_language_changed()
        except (KeyError, ValueError, TypeError, OSError) as exc:
            messagebox.showerror(self.root.tr("Invalid parameters"), str(exc), parent=self.root)

    def _leaders(self, axis, count, event, leaders):
        self.board.delete(*self.board.get_children())
        self.board.heading("status", text=f"G{axis.upper()} · #{count}")
        for n, factor, status, score in leaders:
            values = (
                [
                    f"{score['slope_mT_per_m_per_A']:.4g}",
                    f"{score['volume_r2']:.6f}",
                    f"{score['peak_error_pct']:.3f}",
                ]
                if score
                else ["—"] * 3
            )
            label = {
                "mold_verified": "Verified",
                "geometry_rejected": "Routing",
                "manufacturing_rejected": "Fit",
                "field_failed": "Field limit",
                "field_unresolved": "Unverified",
                "mold_rejected": "Mold fit",
            }.get(status, "Calculation failed")
            self.board.insert("", "end", values=(n, f"{factor:.4g}", *values, self.root.tr(label)))
        self.log.delete("1.0", "end-200l")

    def _finish(self):
        if self.runner.is_running:
            Path(self.runner.output_dir, ".finish").touch()
            self.stop.configure(state="disabled")
            self.runner.log(self.root.tr("Finishing the current candidate…") + "\n")

    def _set_running(self, running):
        self.stop.configure(state="normal" if running else "disabled")
        if running:
            self.progress.start(50)
        else:
            self.progress.stop()

    def _run(self):
        try:
            req = self.request()
            folder = self.root._get_output_dir()
            if not folder:
                raise ValueError(self.root.tr("Select an output directory first."))
            Path(folder).mkdir(parents=True, exist_ok=True)
            study = mkdtemp(prefix="AutoDesign-", dir=folder)
        except (ValueError, OSError) as exc:
            messagebox.showerror(self.root.tr("Invalid parameters"), str(exc), parent=self.root)
            return

        def done(report, err):
            if isinstance(err, JobCancelled):
                return
            if err:
                messagebox.showerror(self.root.tr("Auto Design"), str(err), parent=self.root)
            elif report["status"] == "complete":
                for rows in report["axes"].values():
                    for row in rows:
                        if row["directory"] in report["selected"].values():
                            self.root.show_field_plots(row["field_plots"])
                messagebox.showinfo(self.root.tr("Auto Design"), report["summary"], parent=self.root)
            else:
                messagebox.showwarning(
                    self.root.tr("Design needs revision"), report["summary"], parent=self.root
                )

        self.board.delete(*self.board.get_children())
        self.runner.run_job(
            "auto", SimpleNamespace(request=req, output_dir=study), on_done=done, on_progress=self._leaders
        )
