"""Live dimensions for the layers selected in Auto Design."""

import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from halbach_coils.coilgen.plot_arrows import ViewScaledArrow

from .plot_controls import cancel_draw_on_destroy, enable_3d_zoom
from .radial_section import draw_radial_section


class AutoPreview(ttk.Frame):
    def __init__(self, master, tr):
        super().__init__(master)
        self.tr = tr
        self.layers = {}
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 3))
        ttk.Label(bar, text="Inspect layer").pack(side="left")
        self.layer = tk.StringVar(self)
        self.layer_box = ttk.Combobox(bar, width=4, state="readonly", textvariable=self.layer)
        self.layer_box.pack(side="left", padx=5)
        self.layer_box.bind("<<ComboboxSelected>>", lambda _: self.draw())
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True)
        self.canvases = []
        for title in ("3D view: shell + ROI", "Cylinder radial section"):
            page = ttk.Frame(self.tabs)
            self.tabs.add(page, text=tr(title))
            fig = Figure(figsize=(4, 3), dpi=90)
            canvas = FigureCanvasTkAgg(fig, master=page)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.canvases.append(canvas)
        volume, section = self.canvases
        self.volume = volume.figure.add_subplot(projection="3d")
        volume.figure.subplots_adjust(left=0.04, right=0.94, bottom=0.18, top=0.94)
        self.section = section.figure.add_subplot()
        section.figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
        enable_3d_zoom(volume)
        cancel_draw_on_destroy(section)
        self.note = ttk.Label(self, justify="left", wraplength=420)
        self.note.pack(fill="x", pady=3)
        self.tabs.bind("<<NotebookTabChanged>>", self._describe)

    def _describe(self, _event=None):
        if self.layer.get() not in self.layers:
            return
        cfg = self.layers[self.layer.get()]
        if self.tabs.index("current") == 0:
            text = self.tr(
                "{axis} ROI: {x:g} × {y:g} × {z:g} mm (semi-axes). Dotted rings mark the winding ends.",
                axis=self.layer.get(),
                x=1000 * cfg.target.rx,
                y=1000 * cfg.target.ry,
                z=1000 * cfg.target.rz,
            )
        else:
            text = self.tr(
                "{axis} groove: {h:g} × {w:g} mm (radial × tangential). Wire Ø {wire:g} mm, bare Ø {bare:g} mm.",
                axis=self.layer.get(),
                h=1000 * cfg.groove_radial_height,
                w=1000 * cfg.groove_tangential_width,
                wire=1000 * cfg.wire.conductor_width,
                bare=1000 * cfg.wire.bare_diameter_m,
            )
        self.note.configure(text=text, foreground="")

    def set_layers(self, layers, message=""):
        self.layers = {f"G{cfg.gradient_axis}": cfg for cfg in layers}
        self.layer_box.configure(values=tuple(self.layers))
        if self.layer.get() not in self.layers:
            self.layer.set(next(iter(self.layers), ""))
        self.draw(message)

    def draw(self, message=""):
        tr = self.tr
        self.tabs.tab(0, text=tr("3D view: shell + ROI"))
        self.tabs.tab(1, text=tr("Cylinder radial section"))
        ax = self.volume
        ax.clear()
        self.section.clear()
        if not self.layers:
            ax.set_axis_off()
            self.section.set_axis_off()
            self.note.configure(text=tr(message), foreground="#a32323")
        else:
            ax.set_axis_on()
            selected = self.layers[self.layer.get()]
            height = 1000 * selected.cylinder.height
            theta = np.linspace(0, 2 * np.pi, 65)
            t, z = np.meshgrid(theta, [-height / 2, height / 2])
            colors = {"x": "#9851ae", "y": "#af831c", "z": "#25869b"}
            for name, cfg in self.layers.items():
                color = colors[cfg.gradient_axis]
                outer = 1000 * cfg.shell_outer_radius
                ax.plot_surface(
                    outer * np.cos(t), outer * np.sin(t), z, color=color, alpha=0.12, linewidth=0
                )
                for end in (-height / 2, height / 2):
                    for radius in (outer, 1000 * cfg.shell_inner_radius):
                        ax.plot(
                            radius * np.cos(theta),
                            radius * np.sin(theta),
                            zs=end,
                            color=color,
                            lw=0.9,
                            label=name if end > 0 and radius == outer else None,
                        )
                radius = 1000 * cfg.cylinder_design_radius
                half = height * cfg.cylinder.mesh_length_factor / 2
                for end in (-half, half):
                    ax.plot(radius * np.cos(theta), radius * np.sin(theta), zs=end, ls=":", color=color)
            u, v = np.meshgrid(theta[::2], np.linspace(0, np.pi, 17))
            rx, ry, rz = (1000 * getattr(selected.target, "r" + a) for a in "xyz")
            ax.plot_wireframe(
                rx * np.cos(u) * np.sin(v),
                ry * np.sin(u) * np.sin(v),
                rz * np.cos(v),
                rstride=2,
                cstride=2,
                color=colors[selected.gradient_axis],
                lw=0.6,
            )
            radius = 1000 * max(c.shell_outer_radius for c in self.layers.values())
            ax.set(
                xlim=(-radius, radius),
                ylim=(-radius, radius),
                zlim=(-height / 2, height / 2),
                xlabel="X [mm]",
                ylabel="Y [mm]",
                zlabel="Z [mm]",
            )
            ax.set_box_aspect((2 * radius, 2 * radius, height))
            ax.tick_params(labelsize=7)
            ViewScaledArrow(
                ax,
                [0, 0, 0],
                selected.b0_vector,
                fraction=0.26,
                label="B₀ " + selected.b0_direction.upper(),
                color="#a000a8",
            )
            ax.legend(loc="upper left", fontsize=8, frameon=False)
            draw_radial_section(self.section, selected, tr)
            self._describe()
        for canvas in self.canvases:
            canvas.draw_idle()
