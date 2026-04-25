"""
Main GUI for FieldView — Electric Field Visualization Tool.

Uses CustomTkinter for the interface with matplotlib embedded for rendering.
"""

import threading
import customtkinter as ctk
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from fieldview.physics import FieldSolver, TrajectorySimulator
from fieldview.visualization import SliceRenderer2D, Renderer3D
from fieldview.dialogs import AddObjectDialog

# CustomTkinter appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


class FieldViewApp(ctk.CTk):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.title("FieldView — Electric Field Visualizer")
        self.geometry("1400x900")
        self.minsize(1100, 700)
        self.configure(fg_color="#0a0a1a")

        # Physics engine
        self.solver = FieldSolver()
        self.trajectory_list = []  # list of (positions, velocities, times, label)

        # Build UI
        self._build_sidebar()
        self._build_canvas()

        # Bind resize
        self.bind("<Configure>", self._on_resize)

        # Initial render (empty)
        self.after(300, self._render)

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------

    def _build_sidebar(self):
        # Outer fixed-width container
        sidebar_container = ctk.CTkFrame(
            self, width=330, fg_color="#16213e", corner_radius=0,
        )
        sidebar_container.pack(side="left", fill="y")
        sidebar_container.pack_propagate(False)

        # Scrollable inner frame
        self.sidebar = ctk.CTkScrollableFrame(
            sidebar_container, fg_color="#16213e",
            corner_radius=0,
            scrollbar_button_color="#e94560",
        )
        self.sidebar.pack(fill="both", expand=True)

        # ── OBJECTS section ──
        self._section_label(self.sidebar, "OBJECTS")

        btn_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        btn_frame.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkButton(
            btn_frame, text="＋ Add Object", height=32,
            fg_color="#e94560", hover_color="#c73e54",
            font=("Segoe UI", 13, "bold"),
            command=self._add_object
        ).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(
            btn_frame, text="🗑", width=36, height=32,
            fg_color="#333", hover_color="#555",
            command=self._remove_selected
        ).pack(side="right", padx=(6, 0))

        # Object list
        self.object_listbox = ctk.CTkTextbox(
            self.sidebar, height=130, fg_color="#0f3460",
            text_color="#e0e0f0", font=("Consolas", 11),
            corner_radius=8, state="disabled",
            wrap="none",
        )
        self.object_listbox.pack(fill="x", padx=12, pady=(0, 8))

        self.selected_index = ctk.IntVar(value=-1)

        # ── DISPLAY section ──
        self._section_label(self.sidebar, "DISPLAY")

        self.show_field_var = ctk.BooleanVar(value=True)
        self.show_equi_var = ctk.BooleanVar(value=True)
        self.show_traj_var = ctk.BooleanVar(value=False)

        self._toggle_row(self.sidebar, "Field Lines",
                         self.show_field_var, "#e94560")
        self._toggle_row(self.sidebar, "Equipotential Lines",
                         self.show_equi_var, "#00d2ff")
        self._toggle_row(self.sidebar, "Particle Trajectory",
                         self.show_traj_var, "#00ff88")

        # Density slider
        density_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        density_frame.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(density_frame, text="Field Density:",
                     font=("Segoe UI", 11), text_color="#a0a0c0"
                     ).pack(side="left")
        self.density_var = ctk.DoubleVar(value=1.5)
        ctk.CTkSlider(
            density_frame, from_=0.5, to=4.0, variable=self.density_var,
            width=140, button_color="#e94560", button_hover_color="#c73e54",
            progress_color="#e94560",
        ).pack(side="right", padx=(8, 0))

        # Contour levels
        contour_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        contour_frame.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(contour_frame, text="Contour Levels:",
                     font=("Segoe UI", 11), text_color="#a0a0c0"
                     ).pack(side="left")
        self.contour_var = ctk.IntVar(value=20)
        ctk.CTkSlider(
            contour_frame, from_=5, to=50, variable=self.contour_var,
            width=140, button_color="#00d2ff", button_hover_color="#00a0cc",
            progress_color="#00d2ff",
        ).pack(side="right", padx=(8, 0))

        # ── VIEW section ──
        self._section_label(self.sidebar, "VIEW MODE")

        self.view_mode = ctk.StringVar(value="2D")
        self.view_radio_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.view_radio_frame.pack(fill="x", padx=12, pady=2)
        ctk.CTkRadioButton(
            self.view_radio_frame, text="2D Slice", variable=self.view_mode,
            value="2D", text_color="#e0e0f0",
            fg_color="#e94560", hover_color="#c73e54",
            command=self._on_view_change,
        ).pack(side="left", padx=(0, 16))
        ctk.CTkRadioButton(
            self.view_radio_frame, text="3D View", variable=self.view_mode,
            value="3D", text_color="#e0e0f0",
            fg_color="#e94560", hover_color="#c73e54",
            command=self._on_view_change,
        ).pack(side="left")

        # Slice controls
        self.slice_frame = ctk.CTkFrame(self.sidebar, fg_color="#0f3460",
                                         corner_radius=8)
        self.slice_frame.pack(fill="x", padx=12, pady=6)

        plane_row = ctk.CTkFrame(self.slice_frame, fg_color="transparent")
        plane_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(plane_row, text="Plane:", font=("Segoe UI", 11),
                     text_color="#a0a0c0").pack(side="left")
        self.plane_var = ctk.StringVar(value="xy")
        ctk.CTkOptionMenu(
            plane_row, variable=self.plane_var,
            values=["xy", "xz", "yz"], width=80,
            fg_color="#1a1a3e", button_color="#e94560",
            button_hover_color="#c73e54",
            dropdown_fg_color="#16213e",
        ).pack(side="right")

        offset_row = ctk.CTkFrame(self.slice_frame, fg_color="transparent")
        offset_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(offset_row, text="Offset:", font=("Segoe UI", 11),
                     text_color="#a0a0c0").pack(side="left")
        self.offset_var = ctk.DoubleVar(value=0.0)
        self.offset_slider = ctk.CTkSlider(
            offset_row, from_=-5.0, to=5.0, variable=self.offset_var,
            width=120, button_color="#e94560", progress_color="#e94560",
        )
        self.offset_slider.pack(side="right")
        self.offset_label = ctk.CTkLabel(offset_row, text="0.00",
                                          font=("Consolas", 11),
                                          text_color="#e0e0f0", width=45)
        self.offset_label.pack(side="right", padx=4)
        self.offset_var.trace_add("write", self._update_offset_label)

        # Domain range
        domain_frame = ctk.CTkFrame(self.sidebar, fg_color="#0f3460",
                                     corner_radius=8)
        domain_frame.pack(fill="x", padx=12, pady=6)
        ctk.CTkLabel(domain_frame, text="Domain Range",
                     font=("Segoe UI", 11, "bold"),
                     text_color="#e94560").pack(pady=(4, 2))

        range_row = ctk.CTkFrame(domain_frame, fg_color="transparent")
        range_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(range_row, text="Min:", font=("Segoe UI", 11),
                     text_color="#a0a0c0").pack(side="left")
        self.domain_min_var = ctk.StringVar(value="-5")
        ctk.CTkEntry(range_row, textvariable=self.domain_min_var, width=60,
                     fg_color="#1a1a3e", border_color="#444",
                     text_color="white").pack(side="left", padx=4)
        ctk.CTkLabel(range_row, text="Max:", font=("Segoe UI", 11),
                     text_color="#a0a0c0").pack(side="left", padx=(8, 0))
        self.domain_max_var = ctk.StringVar(value="5")
        ctk.CTkEntry(range_row, textvariable=self.domain_max_var, width=60,
                     fg_color="#1a1a3e", border_color="#444",
                     text_color="white").pack(side="left", padx=4)

        # Grid resolution
        res_row = ctk.CTkFrame(domain_frame, fg_color="transparent")
        res_row.pack(fill="x", padx=8, pady=(0, 4))
        ctk.CTkLabel(res_row, text="Grid:", font=("Segoe UI", 11),
                     text_color="#a0a0c0").pack(side="left")
        self.grid_var = ctk.IntVar(value=80)
        ctk.CTkSlider(
            res_row, from_=30, to=150, variable=self.grid_var,
            width=120, button_color="#e94560", progress_color="#e94560",
        ).pack(side="right")
        self.grid_label = ctk.CTkLabel(res_row, text="80",
                                        font=("Consolas", 11),
                                        text_color="#e0e0f0", width=35)
        self.grid_label.pack(side="right", padx=4)
        self.grid_var.trace_add("write", self._update_grid_label)

        # ── PARTICLE section ──
        self._section_label(self.sidebar, "PARTICLE TRAJECTORY")

        particle_frame = ctk.CTkFrame(self.sidebar, fg_color="#0f3460",
                                       corner_radius=8)
        particle_frame.pack(fill="x", padx=12, pady=4)

        # Particle params
        self.particle_vars = {}
        particle_fields = [
            ("Charge (C)", "q", "1e-6"),
            ("Mass (kg)", "m", "1e-7"),
            ("X₀ (m)", "x0", "2.0"),
            ("Y₀ (m)", "y0", "0.0"),
            ("Z₀ (m)", "z0", "0.0"),
            ("Vx (m/s)", "vx", "0.0"),
            ("Vy (m/s)", "vy", "100.0"),
            ("Vz (m/s)", "vz", "0.0"),
            ("dt (s)", "dt", "1e-5"),
            ("Max steps", "steps", "5000"),
        ]
        for label_text, key, default in particle_fields:
            row = ctk.CTkFrame(particle_frame, fg_color="transparent")
            row.pack(fill="x", padx=6, pady=1)
            ctk.CTkLabel(row, text=label_text, font=("Segoe UI", 11),
                         text_color="#a0a0c0", width=100,
                         anchor="w").pack(side="left")
            var = ctk.StringVar(value=default)
            ctk.CTkEntry(row, textvariable=var, width=100,
                         fg_color="#1a1a3e", border_color="#00ff88",
                         text_color="white",
                         font=("Consolas", 11)).pack(side="right", padx=(0, 4))
            self.particle_vars[key] = var

        ctk.CTkButton(
            particle_frame, text="▶  Simulate Trajectory", height=32,
            fg_color="#00ff88", text_color="#0a0a1a",
            hover_color="#00cc6a", font=("Segoe UI", 12, "bold"),
            command=self._simulate_trajectory
        ).pack(fill="x", padx=8, pady=(8, 4))

        # ── TRAJECTORY LIST section ──
        self._section_label(self.sidebar, "TRAJECTORIES")

        traj_list_frame = ctk.CTkFrame(self.sidebar, fg_color="#0f3460",
                                        corner_radius=8)
        traj_list_frame.pack(fill="x", padx=12, pady=4)

        self.traj_listbox = ctk.CTkTextbox(
            traj_list_frame, height=90, fg_color="#1a1a3e",
            text_color="#e0e0f0", font=("Consolas", 10),
            corner_radius=6, state="disabled", wrap="none",
        )
        self.traj_listbox.pack(fill="x", padx=6, pady=(6, 4))

        traj_btn_frame = ctk.CTkFrame(traj_list_frame, fg_color="transparent")
        traj_btn_frame.pack(fill="x", padx=6, pady=(0, 6))

        ctk.CTkLabel(traj_btn_frame, text="Del #:",
                     font=("Segoe UI", 11), text_color="#a0a0c0"
                     ).pack(side="left")
        self.traj_del_var = ctk.StringVar(value="")
        ctk.CTkEntry(
            traj_btn_frame, textvariable=self.traj_del_var, width=40,
            fg_color="#1a1a3e", border_color="#ff4444", text_color="white",
            font=("Consolas", 11)
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            traj_btn_frame, text="Delete", width=60, height=26,
            fg_color="#ff4444", hover_color="#cc3333",
            font=("Segoe UI", 10), text_color="white",
            command=self._delete_trajectory
        ).pack(side="left", padx=2)
        ctk.CTkButton(
            traj_btn_frame, text="Clear All", width=70, height=26,
            fg_color="#333", hover_color="#555",
            font=("Segoe UI", 10),
            command=self._clear_all_trajectories
        ).pack(side="right")

        # ── RENDER BUTTON ──
        ctk.CTkButton(
            self.sidebar, text="⟳  Refresh Plot", height=40,
            fg_color="#e94560", hover_color="#c73e54",
            font=("Segoe UI", 14, "bold"),
            command=self._render
        ).pack(fill="x", padx=12, pady=(12, 4))

        # Status bar
        self.status_label = ctk.CTkLabel(
            self.sidebar, text="Ready", font=("Segoe UI", 10),
            text_color="#666", anchor="w"
        )
        self.status_label.pack(fill="x", padx=12, pady=(4, 8))

    # ------------------------------------------------------------------
    # Canvas
    # ------------------------------------------------------------------

    def _build_canvas(self):
        self.canvas_frame = ctk.CTkFrame(self, fg_color="#0a0a1a",
                                          corner_radius=0)
        self.canvas_frame.pack(side="right", fill="both", expand=True)

        # Matplotlib figure with dark background
        self.fig = Figure(figsize=(8, 6), dpi=100, facecolor="#0a0a1a")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#1a1a2e")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Navigation toolbar
        toolbar_frame = ctk.CTkFrame(self.canvas_frame, fg_color="#16213e",
                                      height=36)
        toolbar_frame.pack(fill="x", side="bottom")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
        self.toolbar.configure(background="#16213e")
        for child in self.toolbar.winfo_children():
            try:
                child.configure(background="#16213e")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _section_label(self, parent, text):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=12, pady=(14, 4))
        ctk.CTkLabel(
            frame, text=text, font=("Segoe UI", 12, "bold"),
            text_color="#e94560"
        ).pack(side="left")
        # Divider line
        ctk.CTkFrame(frame, fg_color="#e94560", height=1).pack(
            side="left", fill="x", expand=True, padx=(8, 0), pady=1)

    def _toggle_row(self, parent, text, variable, color):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=2)
        ctk.CTkCheckBox(
            row, text=text, variable=variable,
            font=("Segoe UI", 12), text_color="#e0e0f0",
            fg_color=color, hover_color=color,
            checkmark_color="#0a0a1a",
        ).pack(side="left")

    def _update_offset_label(self, *args):
        try:
            self.offset_label.configure(text=f"{self.offset_var.get():.2f}")
        except Exception:
            pass

    def _update_grid_label(self, *args):
        try:
            self.grid_label.configure(text=f"{self.grid_var.get()}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Object management
    # ------------------------------------------------------------------

    def _add_object(self):
        AddObjectDialog(self, self._on_object_added)

    def _on_object_added(self, obj):
        self.solver.add_object(obj)
        self._refresh_object_list()
        self._render()

    def _remove_selected(self):
        if self.solver.objects:
            self.solver.remove_object(len(self.solver.objects) - 1)
            self._refresh_object_list()
            self._render()

    def _refresh_object_list(self):
        self.object_listbox.configure(state="normal")
        self.object_listbox.delete("1.0", "end")
        for i, obj in enumerate(self.solver.objects):
            prefix = f"[{i+1}] "
            self.object_listbox.insert("end", prefix + obj.description() + "\n")
        self.object_listbox.configure(state="disabled")

    # ------------------------------------------------------------------
    # View mode
    # ------------------------------------------------------------------

    def _on_view_change(self):
        # Rebuild the axes for 2D or 3D
        self.fig.clear()
        if self.view_mode.get() == "3D":
            self.ax = self.fig.add_subplot(111, projection="3d")
            self.slice_frame.pack_forget()
        else:
            self.ax = self.fig.add_subplot(111)
            # Re-show slice controls — pack after the view radio frame
            self.slice_frame.pack(fill="x", padx=12, pady=6,
                                  after=self.view_radio_frame)
        self._render()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self):
        """Render the current view."""
        if not self.solver.objects:
            # Reset to 2D axes for empty state message
            self.fig.clear()
            self.ax = self.fig.add_subplot(111)
            self.ax.set_facecolor("#1a1a2e")
            self.ax.text(0.5, 0.5, "Add objects to visualize the field",
                         transform=self.ax.transAxes, ha="center", va="center",
                         fontsize=16, color="#666", fontstyle="italic")
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            for spine in self.ax.spines.values():
                spine.set_visible(False)
            self.canvas.draw_idle()
            self.status_label.configure(text="No objects — add some to start")
            return

        self.status_label.configure(text="Computing...", text_color="#e94560")
        self.update_idletasks()

        try:
            d_min = float(self.domain_min_var.get())
            d_max = float(self.domain_max_var.get())
        except ValueError:
            d_min, d_max = -5.0, 5.0

        x_range = (d_min, d_max)
        y_range = (d_min, d_max)
        z_range = (d_min, d_max)

        try:
            # Prepare trajectory data for renderers (strip labels)
            traj_render = [(p, v, t) for p, v, t, _lbl in self.trajectory_list]

            if self.view_mode.get() == "2D":
                renderer = SliceRenderer2D(self.solver)
                renderer.render(
                    self.ax,
                    plane=self.plane_var.get(),
                    offset=self.offset_var.get(),
                    x_range=x_range, y_range=y_range,
                    n_grid=self.grid_var.get(),
                    show_field_lines=self.show_field_var.get(),
                    show_equipotential=self.show_equi_var.get(),
                    field_density=self.density_var.get(),
                    contour_levels=self.contour_var.get(),
                    trajectory_list=traj_render if traj_render else None,
                    show_trajectory=self.show_traj_var.get(),
                )
            else:
                # 3D
                if not hasattr(self.ax, 'set_zlabel'):
                    self.fig.clear()
                    self.ax = self.fig.add_subplot(111, projection="3d")
                renderer = Renderer3D(self.solver)
                renderer.render(
                    self.ax,
                    x_range=x_range, y_range=y_range, z_range=z_range,
                    n_grid=max(8, self.grid_var.get() // 8),
                    show_field_lines=self.show_field_var.get(),
                    show_equipotential=self.show_equi_var.get(),
                    trajectory_list=traj_render if traj_render else None,
                    show_trajectory=self.show_traj_var.get(),
                )

            self.fig.tight_layout()
            self.canvas.draw_idle()
            self.status_label.configure(text="Render complete ✓",
                                         text_color="#00ff88")
        except Exception as e:
            self.status_label.configure(text=f"Error: {e}",
                                         text_color="#ff4444")
            import traceback
            traceback.print_exc()

    # ------------------------------------------------------------------
    # Trajectory simulation
    # ------------------------------------------------------------------

    def _simulate_trajectory(self):
        if not self.solver.objects:
            self.status_label.configure(text="Add objects first!",
                                         text_color="#ff4444")
            return

        def safe_float(key, default=0.0):
            val = self.particle_vars[key].get().strip()
            return float(val) if val else default

        try:
            q = safe_float("q", 1e-6)
            m = safe_float("m", 1e-7)
            x0 = safe_float("x0", 2.0)
            y0 = safe_float("y0")
            z0 = safe_float("z0")
            vx = safe_float("vx")
            vy = safe_float("vy", 100.0)
            vz = safe_float("vz")
            dt = safe_float("dt", 1e-5)
            steps = int(safe_float("steps", 5000))
        except ValueError as e:
            self.status_label.configure(text=f"Invalid input: {e}",
                                         text_color="#ff4444")
            return

        try:
            d_max = float(self.domain_max_var.get())
        except ValueError:
            d_max = 5.0

        self.status_label.configure(text="Simulating trajectory...",
                                     text_color="#00ff88")
        self.update_idletasks()

        sim = TrajectorySimulator(self.solver, q, m)
        pos, vel, times = sim.simulate(
            [x0, y0, z0], [vx, vy, vz],
            dt=dt, max_steps=steps,
            domain_limit=abs(d_max) * 1.5
        )

        # Build label
        idx = len(self.trajectory_list) + 1
        label = (f"T{idx}: q={q:.0e} m={m:.0e} "
                 f"({x0:.1f},{y0:.1f},{z0:.1f}) "
                 f"v=({vx:.0f},{vy:.0f},{vz:.0f})")

        self.trajectory_list.append((pos, vel, times, label))
        self.show_traj_var.set(True)
        self._refresh_trajectory_list()
        self.status_label.configure(
            text=f"T{idx}: {len(pos)} pts, t={times[-1]:.4f} s",
            text_color="#00ff88"
        )
        self._render()

    def _refresh_trajectory_list(self):
        """Update the trajectory listbox."""
        self.traj_listbox.configure(state="normal")
        self.traj_listbox.delete("1.0", "end")
        for i, (pos, vel, times, label) in enumerate(self.trajectory_list):
            self.traj_listbox.insert("end",
                                     f"[{i+1}] {label}  ({len(pos)} pts)\n")
        if not self.trajectory_list:
            self.traj_listbox.insert("end", "  (no trajectories)\n")
        self.traj_listbox.configure(state="disabled")

    def _delete_trajectory(self):
        """Delete a specific trajectory by number."""
        try:
            idx_str = self.traj_del_var.get().strip()
            if not idx_str:
                return
            idx = int(idx_str) - 1  # 1-indexed input
            if 0 <= idx < len(self.trajectory_list):
                self.trajectory_list.pop(idx)
                self._refresh_trajectory_list()
                self.traj_del_var.set("")
                if not self.trajectory_list:
                    self.show_traj_var.set(False)
                self._render()
            else:
                self.status_label.configure(
                    text=f"No trajectory #{idx+1}",
                    text_color="#ff4444")
        except ValueError:
            self.status_label.configure(
                text="Enter a trajectory number",
                text_color="#ff4444")

    def _clear_all_trajectories(self):
        """Remove all trajectories."""
        self.trajectory_list.clear()
        self.show_traj_var.set(False)
        self._refresh_trajectory_list()
        self._render()

    # ------------------------------------------------------------------
    # Resize
    # ------------------------------------------------------------------

    def _on_resize(self, event=None):
        pass  # matplotlib handles canvas resize automatically
