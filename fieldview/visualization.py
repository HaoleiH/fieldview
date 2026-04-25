"""
Visualization engine for electric field rendering.

Provides 2D slice and 3D view renderers using matplotlib.
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
import matplotlib.cm as cm

from fieldview.physics import FieldSolver, ChargedRing, ChargedBlock


# ---------------------------------------------------------------------------
# 2D Slice Renderer
# ---------------------------------------------------------------------------

class SliceRenderer2D:
    """Render a 2D slice of the electric field on a matplotlib Axes."""

    def __init__(self, solver: FieldSolver):
        self.solver = solver

    def render(self, ax, plane="xy", offset=0.0,
               x_range=(-5, 5), y_range=(-5, 5), n_grid=80,
               show_field_lines=True, show_equipotential=True,
               field_density=1.5, contour_levels=20,
               trajectory_list=None, show_trajectory=True):
        """Draw field lines and equipotential on the given axes.

        Parameters
        ----------
        ax : matplotlib Axes
        plane : str – "xy", "xz", or "yz"
        offset : float – coordinate value of the slice on the 3rd axis
        x_range, y_range : tuple – plot extent for the two in-plane axes
        n_grid : int – grid resolution
        show_field_lines : bool
        show_equipotential : bool
        field_density : float – streamplot density
        contour_levels : int – number of equipotential lines
        trajectory_list : list of (positions, velocities, times) or None
        show_trajectory : bool
        """
        ax.clear()

        # Build 2D grid
        u = np.linspace(x_range[0], x_range[1], n_grid)
        v = np.linspace(y_range[0], y_range[1], n_grid)
        U, V = np.meshgrid(u, v)

        # Map to 3D
        if plane == "xy":
            X, Y, Z = U, V, np.full_like(U, offset)
            ax_labels = ("x", "y")
            idx_u, idx_v = 0, 1
        elif plane == "xz":
            X, Y, Z = U, np.full_like(U, offset), V
            ax_labels = ("x", "z")
            idx_u, idx_v = 0, 2
        else:  # yz
            X, Y, Z = np.full_like(U, offset), U, V
            ax_labels = ("y", "z")
            idx_u, idx_v = 1, 2

        # Compute fields
        Ex, Ey, Ez = self.solver.compute_total_field(X, Y, Z)
        V_pot = self.solver.compute_total_potential(X, Y, Z)

        # Select in-plane components
        field_components = [Ex, Ey, Ez]
        Fu = field_components[idx_u]
        Fv = field_components[idx_v]
        E_mag = np.sqrt(Ex**2 + Ey**2 + Ez**2)

        # Clamp extreme values for better visualization
        E_mag_clamped = np.clip(E_mag, 1e-10, np.percentile(E_mag, 99))

        # Background: field magnitude heatmap
        im = ax.pcolormesh(U, V, np.log10(E_mag_clamped + 1),
                           cmap="inferno", alpha=0.3, shading="auto")

        # Equipotential lines
        if show_equipotential:
            # Clip extreme potential values
            V_clipped = np.clip(V_pot, np.percentile(V_pot, 2),
                                np.percentile(V_pot, 98))
            try:
                cs = ax.contour(U, V, V_clipped, levels=contour_levels,
                                cmap="cool", linewidths=0.8, alpha=0.7)
            except Exception:
                pass  # Can fail with uniform potential

        # Field lines (streamplot)
        if show_field_lines:
            # Normalize for streamplot
            speed = np.sqrt(Fu**2 + Fv**2)
            speed = np.maximum(speed, 1e-30)
            lw = 1.0 + 2.0 * (speed / np.max(speed))
            try:
                ax.streamplot(u, v, Fu, Fv, color=np.log10(speed + 1),
                              cmap="YlOrRd", density=field_density,
                              linewidth=lw, arrowsize=1.2,
                              arrowstyle='->', broken_streamlines=False)
            except Exception:
                # Fallback: quiver
                skip = max(1, n_grid // 20)
                ax.quiver(U[::skip, ::skip], V[::skip, ::skip],
                          Fu[::skip, ::skip], Fv[::skip, ::skip],
                          np.log10(speed[::skip, ::skip] + 1),
                          cmap="YlOrRd", alpha=0.8)

        # Draw object markers
        self._draw_object_markers(ax, plane, offset, x_range, y_range)

        # Particle trajectories
        if show_trajectory and trajectory_list:
            # Distinct base colors for each trajectory
            traj_cmaps = [cm.plasma, cm.viridis, cm.spring, cm.winter,
                          cm.cool, cm.copper, cm.autumn, cm.summer]
            for ti, (positions, velocities, times) in enumerate(trajectory_list):
                cmap = traj_cmaps[ti % len(traj_cmaps)]
                traj_u = positions[:, idx_u]
                traj_v = positions[:, idx_v]
                t_norm = np.linspace(0, 1, len(traj_u))
                colors = cmap(t_norm)
                for i in range(len(traj_u) - 1):
                    ax.plot(traj_u[i:i+2], traj_v[i:i+2],
                            color=colors[i], linewidth=2, alpha=0.9)
                # Start marker
                ax.plot(traj_u[0], traj_v[0], 'o', color='#00ff88',
                        markersize=8, zorder=10)
                # End marker
                ax.plot(traj_u[-1], traj_v[-1], 's', color='#ff4444',
                        markersize=8, zorder=10)
                # Label
                ax.annotate(f"T{ti+1}", (traj_u[0], traj_v[0]),
                            fontsize=9, color='white', fontweight='bold',
                            xytext=(5, 5), textcoords='offset points',
                            zorder=11)

        ax.set_xlabel(ax_labels[0], fontsize=12, color="white")
        ax.set_ylabel(ax_labels[1], fontsize=12, color="white")
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_aspect("equal")
        ax.set_title(f"Electric Field — {plane.upper()} plane "
                     f"({['z', 'y', 'x'][idx_u + idx_v - 1]}={offset:.2f})",
                     fontsize=13, color="white", pad=10)

        # Dark theme
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#444")

    def _draw_object_markers(self, ax, plane, offset, x_range, y_range):
        """Draw charge positions as markers on the slice."""
        idx_map = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
        iu, iv, iw = idx_map[plane]

        for obj in self.solver.objects:
            if not obj.visible:
                continue
            positions, sign = obj.get_marker_positions()
            if len(positions) == 0:
                continue

            # Draw shape outlines for ring and block
            if isinstance(obj, ChargedRing):
                self._draw_ring_outline(ax, obj, plane, offset, sign)
            elif isinstance(obj, ChargedBlock):
                self._draw_block_outline(ax, obj, plane, offset, sign)
            else:
                # Filter points near the slice plane
                for pos in positions:
                    if abs(pos[iw] - offset) < 0.5:
                        color = "#ff4444" if sign > 0 else "#4488ff" if sign < 0 else "#aaaaaa"
                        ax.plot(pos[iu], pos[iv], 'o', color=color,
                                markersize=10, zorder=5,
                                markeredgecolor="white", markeredgewidth=1.5)
                        label = "+" if sign > 0 else "−" if sign < 0 else "●"
                        ax.annotate(label, (pos[iu], pos[iv]),
                                    fontsize=14, fontweight="bold",
                                    color="white", ha="center", va="center",
                                    zorder=6)

    def _draw_ring_outline(self, ax, obj, plane, offset, sign):
        """Draw ring cross-section or outline on the 2D slice."""
        idx_map = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
        iu, iv, iw = idx_map[plane]

        color = "#ff4444" if sign > 0 else "#4488ff" if sign < 0 else "#aaaaaa"

        axis_idx = {"x": 0, "y": 1, "z": 2}[obj.normal_axis]

        if axis_idx == iw:
            # Ring normal is along the slice normal → ring appears as circle
            if abs(obj.center[iw] - offset) < 0.5:
                circle = Circle((obj.center[iu], obj.center[iv]),
                                obj.radius, fill=False,
                                edgecolor=color, linewidth=2, linestyle="--",
                                zorder=5)
                ax.add_patch(circle)
        else:
            # Ring normal is in-plane → ring appears as two dots
            pts, _ = obj._sample_points()
            for pos in pts[::max(1, len(pts) // 6)]:
                if abs(pos[iw] - offset) < 0.3:
                    ax.plot(pos[iu], pos[iv], 'o', color=color,
                            markersize=5, zorder=5)

    def _draw_block_outline(self, ax, obj, plane, offset, sign):
        """Draw block cross-section rectangle on the 2D slice."""
        idx_map = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
        iu, iv, iw = idx_map[plane]

        extents = [obj.width, obj.height, obj.depth]
        half_w = extents[iw] / 2

        # Check if slice passes through the block
        if abs(obj.center[iw] - offset) <= half_w:
            color = "#ff4444" if sign > 0 else "#4488ff" if sign < 0 else "#aaaaaa"
            hu = extents[iu] / 2
            hv = extents[iv] / 2
            rect = Rectangle((obj.center[iu] - hu, obj.center[iv] - hv),
                              2 * hu, 2 * hv, fill=False,
                              edgecolor=color, linewidth=2, linestyle="--",
                              zorder=5)
            ax.add_patch(rect)


# ---------------------------------------------------------------------------
# 3D Renderer
# ---------------------------------------------------------------------------

class Renderer3D:
    """Render electric field in 3D using matplotlib's mplot3d."""

    def __init__(self, solver: FieldSolver):
        self.solver = solver

    def render(self, ax, x_range=(-5, 5), y_range=(-5, 5), z_range=(-5, 5),
               n_grid=15, show_field_lines=True, show_equipotential=True,
               trajectory_list=None, show_trajectory=True):
        """Draw 3D field visualization."""
        ax.clear()

        # Draw object markers in 3D
        for obj in self.solver.objects:
            if not obj.visible:
                continue
            positions, sign = obj.get_marker_positions()
            if len(positions) == 0:
                continue
            color = "#ff4444" if sign > 0 else "#4488ff" if sign < 0 else "#aaaaaa"
            sz = 80 if len(positions) < 20 else 20
            ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                       c=color, s=sz, depthshade=True, zorder=5,
                       edgecolors="white", linewidths=0.5)

        # 3D quiver for field arrows
        if show_field_lines:
            u = np.linspace(x_range[0], x_range[1], n_grid)
            v = np.linspace(y_range[0], y_range[1], n_grid)
            w = np.linspace(z_range[0], z_range[1], n_grid)
            X, Y, Z = np.meshgrid(u, v, w, indexing="ij")

            Ex, Ey, Ez = self.solver.compute_total_field(X, Y, Z)
            E_mag = np.sqrt(Ex**2 + Ey**2 + Ez**2)
            E_mag = np.maximum(E_mag, 1e-30)

            # Normalize arrows to unit length, color by magnitude
            Ex_n = Ex / E_mag
            Ey_n = Ey / E_mag
            Ez_n = Ez / E_mag

            # Scale arrow length
            scale = (x_range[1] - x_range[0]) / n_grid * 0.4
            log_mag = np.log10(E_mag.ravel() + 1)
            log_max = np.log10(E_mag.max() + 1)
            color_vals = log_mag / log_max if log_max > 0 else log_mag
            ax.quiver(X, Y, Z, Ex_n * scale, Ey_n * scale, Ez_n * scale,
                      color=cm.YlOrRd(color_vals),
                      arrow_length_ratio=0.3, linewidth=0.8, alpha=0.7)

        # Equipotential isosurfaces (simplified — draw contour on 3 mid-planes)
        if show_equipotential:
            self._draw_equipotential_slices(ax, x_range, y_range, z_range)

        # Particle trajectories in 3D
        if show_trajectory and trajectory_list:
            traj_cmaps = [cm.plasma, cm.viridis, cm.spring, cm.winter,
                          cm.cool, cm.copper, cm.autumn, cm.summer]
            for ti, (positions, velocities, times) in enumerate(trajectory_list):
                cmap = traj_cmaps[ti % len(traj_cmaps)]
                t_norm = np.linspace(0, 1, len(positions))
                colors = cmap(t_norm)
                for i in range(len(positions) - 1):
                    ax.plot3D(positions[i:i+2, 0], positions[i:i+2, 1],
                              positions[i:i+2, 2], color=colors[i], linewidth=2)
                ax.scatter(*positions[0], color="#00ff88", s=80, zorder=10,
                           marker="o", edgecolors="white")
                ax.scatter(*positions[-1], color="#ff4444", s=80, zorder=10,
                           marker="s", edgecolors="white")

        ax.set_xlabel("X", color="white")
        ax.set_ylabel("Y", color="white")
        ax.set_zlabel("Z", color="white")
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_zlim(z_range)
        ax.set_title("Electric Field — 3D View", fontsize=13,
                      color="white", pad=10)

        # Dark theme
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("#333")
        ax.yaxis.pane.set_edgecolor("#333")
        ax.zaxis.pane.set_edgecolor("#333")

    def _draw_equipotential_slices(self, ax, x_range, y_range, z_range,
                                    n_grid=40, levels=8):
        """Draw contour lines on the three mid-planes."""
        mid_x = (x_range[0] + x_range[1]) / 2
        mid_y = (y_range[0] + y_range[1]) / 2
        mid_z = (z_range[0] + z_range[1]) / 2

        # XY mid-plane
        u = np.linspace(x_range[0], x_range[1], n_grid)
        v = np.linspace(y_range[0], y_range[1], n_grid)
        U, V = np.meshgrid(u, v)
        Z_plane = np.full_like(U, mid_z)
        V_pot = self.solver.compute_total_potential(U, V, Z_plane)
        V_clip = np.clip(V_pot, np.percentile(V_pot, 5),
                         np.percentile(V_pot, 95))
        try:
            cs = ax.contour(U, V, V_clip, zdir="z", offset=mid_z,
                            levels=levels, cmap="cool", alpha=0.4,
                            linewidths=0.7)
        except Exception:
            pass
