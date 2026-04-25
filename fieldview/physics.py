"""
Physics engine for electric field computation.

Provides charged object models, field superposition, and particle trajectory simulation.
All SI units: meters, Coulombs, Volts, N/C, kg, seconds.
"""

import numpy as np
from abc import ABC, abstractmethod

# Coulomb constant  k = 1 / (4πε₀)
K_E = 8.9875517873681764e9  # N·m²/C²
EPSILON_0 = 8.854187817e-12  # F/m


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class ChargedObject(ABC):
    """Abstract base for all charged objects."""

    def __init__(self, name: str = ""):
        self.name = name
        self.visible = True

    @abstractmethod
    def compute_field(self, x, y, z):
        """Return (Ex, Ey, Ez) arrays at grid points (x, y, z)."""

    @abstractmethod
    def compute_potential(self, x, y, z):
        """Return V array at grid points (x, y, z)."""

    @abstractmethod
    def description(self) -> str:
        """Human-readable one-line summary."""

    @abstractmethod
    def get_marker_positions(self):
        """Return (positions_array, charge_sign) for visualization markers."""


# ---------------------------------------------------------------------------
# Point Charge
# ---------------------------------------------------------------------------

class PointCharge(ChargedObject):
    """Coulomb point charge."""

    def __init__(self, x0, y0, z0, charge, name=""):
        super().__init__(name or f"Point Q={charge:.2e} C")
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.charge = charge

    def compute_field(self, x, y, z):
        dx = x - self.x0
        dy = y - self.y0
        dz = z - self.z0
        r_sq = dx**2 + dy**2 + dz**2
        r_sq = np.maximum(r_sq, 1e-30)  # avoid singularity
        r = np.sqrt(r_sq)
        factor = K_E * self.charge / (r_sq * r)
        return factor * dx, factor * dy, factor * dz

    def compute_potential(self, x, y, z):
        dx = x - self.x0
        dy = y - self.y0
        dz = z - self.z0
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        r = np.maximum(r, 1e-15)
        return K_E * self.charge / r

    def description(self):
        sign = "+" if self.charge >= 0 else ""
        return f"Point Charge  {sign}{self.charge:.2e} C  at ({self.x0:.2f}, {self.y0:.2f}, {self.z0:.2f})"

    def get_marker_positions(self):
        return np.array([[self.x0, self.y0, self.z0]]), np.sign(self.charge)


# ---------------------------------------------------------------------------
# Line Charge (finite segment)
# ---------------------------------------------------------------------------

class LineCharge(ChargedObject):
    """Finite line segment with uniform linear charge density λ (C/m)."""

    def __init__(self, x1, y1, z1, x2, y2, z2, linear_density, n_samples=80, name=""):
        super().__init__(name or f"Line λ={linear_density:.2e} C/m")
        self.p1 = np.array([x1, y1, z1], dtype=float)
        self.p2 = np.array([x2, y2, z2], dtype=float)
        self.linear_density = linear_density
        self.n_samples = int(n_samples)
        self.length = np.linalg.norm(self.p2 - self.p1)

    def _sample_points(self):
        """Return (positions, dq) for integration."""
        t = np.linspace(0, 1, self.n_samples)
        pts = self.p1[None, :] + t[:, None] * (self.p2 - self.p1)[None, :]
        dl = self.length / self.n_samples
        dq = self.linear_density * dl
        return pts, dq

    def compute_field(self, x, y, z):
        pts, dq = self._sample_points()
        Ex = np.zeros_like(x)
        Ey = np.zeros_like(y)
        Ez = np.zeros_like(z)
        for p in pts:
            dx = x - p[0]
            dy = y - p[1]
            dz = z - p[2]
            r_sq = dx**2 + dy**2 + dz**2
            r_sq = np.maximum(r_sq, 1e-30)
            r = np.sqrt(r_sq)
            factor = K_E * dq / (r_sq * r)
            Ex += factor * dx
            Ey += factor * dy
            Ez += factor * dz
        return Ex, Ey, Ez

    def compute_potential(self, x, y, z):
        pts, dq = self._sample_points()
        V = np.zeros_like(x)
        for p in pts:
            r = np.sqrt((x - p[0])**2 + (y - p[1])**2 + (z - p[2])**2)
            r = np.maximum(r, 1e-15)
            V += K_E * dq / r
        return V

    def description(self):
        return (f"Line Charge  λ={self.linear_density:.2e} C/m  N={self.n_samples}  "
                f"({self.p1[0]:.1f},{self.p1[1]:.1f},{self.p1[2]:.1f}) → "
                f"({self.p2[0]:.1f},{self.p2[1]:.1f},{self.p2[2]:.1f})")

    def get_marker_positions(self):
        t = np.linspace(0, 1, 10)
        pts = self.p1[None, :] + t[:, None] * (self.p2 - self.p1)[None, :]
        return pts, np.sign(self.linear_density)


# ---------------------------------------------------------------------------
# Charged Ring (circular loop)
# ---------------------------------------------------------------------------

class ChargedRing(ChargedObject):
    """Circular ring of charge in a plane perpendicular to a given axis."""

    AXIS_MAP = {"x": 0, "y": 1, "z": 2}

    def __init__(self, cx, cy, cz, radius, normal_axis, charge, n_samples=120, name=""):
        super().__init__(name or f"Ring Q={charge:.2e} C")
        self.center = np.array([cx, cy, cz], dtype=float)
        self.radius = radius
        self.normal_axis = normal_axis.lower()  # 'x', 'y', or 'z'
        self.charge = charge
        self.n_samples = int(n_samples)

    def _sample_points(self):
        """Return (N,3) sample positions around the ring and dq per sample."""
        theta = np.linspace(0, 2 * np.pi, self.n_samples, endpoint=False)
        dq = self.charge / self.n_samples
        pts = np.zeros((self.n_samples, 3))

        if self.normal_axis == "z":
            pts[:, 0] = self.center[0] + self.radius * np.cos(theta)
            pts[:, 1] = self.center[1] + self.radius * np.sin(theta)
            pts[:, 2] = self.center[2]
        elif self.normal_axis == "y":
            pts[:, 0] = self.center[0] + self.radius * np.cos(theta)
            pts[:, 1] = self.center[1]
            pts[:, 2] = self.center[2] + self.radius * np.sin(theta)
        else:  # x
            pts[:, 0] = self.center[0]
            pts[:, 1] = self.center[1] + self.radius * np.cos(theta)
            pts[:, 2] = self.center[2] + self.radius * np.sin(theta)
        return pts, dq

    def compute_field(self, x, y, z):
        pts, dq = self._sample_points()
        Ex = np.zeros_like(x)
        Ey = np.zeros_like(y)
        Ez = np.zeros_like(z)
        for p in pts:
            dx = x - p[0]
            dy = y - p[1]
            dz = z - p[2]
            r_sq = dx**2 + dy**2 + dz**2
            r_sq = np.maximum(r_sq, 1e-30)
            r = np.sqrt(r_sq)
            factor = K_E * dq / (r_sq * r)
            Ex += factor * dx
            Ey += factor * dy
            Ez += factor * dz
        return Ex, Ey, Ez

    def compute_potential(self, x, y, z):
        pts, dq = self._sample_points()
        V = np.zeros_like(x)
        for p in pts:
            r = np.sqrt((x - p[0])**2 + (y - p[1])**2 + (z - p[2])**2)
            r = np.maximum(r, 1e-15)
            V += K_E * dq / r
        return V

    def description(self):
        sign = "+" if self.charge >= 0 else ""
        return (f"Ring  {sign}{self.charge:.2e} C  R={self.radius:.2f}  "
                f"N={self.n_samples}  axis={self.normal_axis}  "
                f"center=({self.center[0]:.2f}, "
                f"{self.center[1]:.2f}, {self.center[2]:.2f})")

    def get_marker_positions(self):
        pts, _ = self._sample_points()
        return pts[::max(1, len(pts)//20)], np.sign(self.charge)


# ---------------------------------------------------------------------------
# Charged Block (rectangular prism with uniform volume charge)
# ---------------------------------------------------------------------------

class ChargedBlock(ChargedObject):
    """Rectangular prism with uniform volume charge density."""

    def __init__(self, cx, cy, cz, width, height, depth, charge, n_per_dim=8, name=""):
        super().__init__(name or f"Block Q={charge:.2e} C")
        self.center = np.array([cx, cy, cz], dtype=float)
        self.width = width    # x extent
        self.height = height  # y extent
        self.depth = depth    # z extent
        self.charge = charge
        self.n_per_dim = int(n_per_dim)
        self.volume = width * height * depth

    def _sample_points(self):
        """Return (N,3) sample positions inside the block and dq per sample."""
        n = self.n_per_dim
        xs = np.linspace(self.center[0] - self.width / 2,
                         self.center[0] + self.width / 2, n)
        ys = np.linspace(self.center[1] - self.height / 2,
                         self.center[1] + self.height / 2, n)
        zs = np.linspace(self.center[2] - self.depth / 2,
                         self.center[2] + self.depth / 2, n)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        dq = self.charge / len(pts)
        return pts, dq

    def compute_field(self, x, y, z):
        pts, dq = self._sample_points()
        Ex = np.zeros_like(x)
        Ey = np.zeros_like(y)
        Ez = np.zeros_like(z)
        for p in pts:
            dx = x - p[0]
            dy = y - p[1]
            dz = z - p[2]
            r_sq = dx**2 + dy**2 + dz**2
            r_sq = np.maximum(r_sq, 1e-30)
            r = np.sqrt(r_sq)
            factor = K_E * dq / (r_sq * r)
            Ex += factor * dx
            Ey += factor * dy
            Ez += factor * dz
        return Ex, Ey, Ez

    def compute_potential(self, x, y, z):
        pts, dq = self._sample_points()
        V = np.zeros_like(x)
        for p in pts:
            r = np.sqrt((x - p[0])**2 + (y - p[1])**2 + (z - p[2])**2)
            r = np.maximum(r, 1e-15)
            V += K_E * dq / r
        return V

    def description(self):
        sign = "+" if self.charge >= 0 else ""
        total_pts = self.n_per_dim ** 3
        return (f"Block  {sign}{self.charge:.2e} C  "
                f"({self.width:.2f}×{self.height:.2f}×{self.depth:.2f})  "
                f"N={total_pts}  center=({self.center[0]:.2f}, "
                f"{self.center[1]:.2f}, {self.center[2]:.2f})")

    def get_marker_positions(self):
        # Return 8 corner positions for visualization
        hw, hh, hd = self.width / 2, self.height / 2, self.depth / 2
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corners.append([
                        self.center[0] + sx * hw,
                        self.center[1] + sy * hh,
                        self.center[2] + sz * hd,
                    ])
        return np.array(corners), np.sign(self.charge)


# ---------------------------------------------------------------------------
# Charged Plane (infinite)
# ---------------------------------------------------------------------------

class ChargedPlane(ChargedObject):
    """Infinite plane with uniform surface charge density σ."""

    def __init__(self, normal_axis, offset, surface_density, name=""):
        super().__init__(name or f"Plane σ={surface_density:.2e} C/m²")
        self.normal_axis = normal_axis.lower()  # 'x', 'y', or 'z'
        self.offset = offset
        self.surface_density = surface_density

    def compute_field(self, x, y, z):
        Ex = np.zeros_like(x)
        Ey = np.zeros_like(y)
        Ez = np.zeros_like(z)
        E_mag = self.surface_density / (2 * EPSILON_0)
        if self.normal_axis == "x":
            Ex = np.where(x > self.offset, E_mag, -E_mag)
        elif self.normal_axis == "y":
            Ey = np.where(y > self.offset, E_mag, -E_mag)
        else:
            Ez = np.where(z > self.offset, E_mag, -E_mag)
        return Ex, Ey, Ez

    def compute_potential(self, x, y, z):
        E_mag = self.surface_density / (2 * EPSILON_0)
        if self.normal_axis == "x":
            return -E_mag * np.abs(x - self.offset)
        elif self.normal_axis == "y":
            return -E_mag * np.abs(y - self.offset)
        else:
            return -E_mag * np.abs(z - self.offset)

    def description(self):
        return (f"Inf. Plane  σ={self.surface_density:.2e} C/m²  "
                f"normal={self.normal_axis}  offset={self.offset:.2f}")

    def get_marker_positions(self):
        return np.empty((0, 3)), 0


# ---------------------------------------------------------------------------
# Charged Sphere
# ---------------------------------------------------------------------------

class ChargedSphere(ChargedObject):
    """Uniformly charged sphere — equivalent to point charge outside."""

    def __init__(self, cx, cy, cz, radius, charge, name=""):
        super().__init__(name or f"Sphere Q={charge:.2e} C")
        self.center = np.array([cx, cy, cz], dtype=float)
        self.radius = radius
        self.charge = charge

    def compute_field(self, x, y, z):
        dx = x - self.center[0]
        dy = y - self.center[1]
        dz = z - self.center[2]
        r_sq = dx**2 + dy**2 + dz**2
        r = np.sqrt(np.maximum(r_sq, 1e-30))
        # Outside: same as point charge.  Inside: E proportional to r.
        # E_inside = (Q / (4πε₀R³)) * r_vec
        factor_out = K_E * self.charge / (r_sq * r)
        factor_in = K_E * self.charge / (self.radius**3)
        inside = r < self.radius
        factor = np.where(inside, factor_in, factor_out)
        return factor * dx, factor * dy, factor * dz

    def compute_potential(self, x, y, z):
        dx = x - self.center[0]
        dy = y - self.center[1]
        dz = z - self.center[2]
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        r = np.maximum(r, 1e-15)
        V_out = K_E * self.charge / r
        # Inside: V = kQ/(2R) * (3 - r²/R²)
        V_in = K_E * self.charge / (2 * self.radius) * (3 - (r / self.radius)**2)
        return np.where(r < self.radius, V_in, V_out)

    def description(self):
        sign = "+" if self.charge >= 0 else ""
        return (f"Sphere  {sign}{self.charge:.2e} C  R={self.radius:.2f}  "
                f"center=({self.center[0]:.2f}, {self.center[1]:.2f}, "
                f"{self.center[2]:.2f})")

    def get_marker_positions(self):
        return np.array([self.center]), np.sign(self.charge)


# ---------------------------------------------------------------------------
# Conductor at Voltage (placeholder — uses simple spherical conductor model)
# ---------------------------------------------------------------------------

class ConductorSphere(ChargedObject):
    """Spherical conductor held at a fixed voltage V.

    Equivalent charge: Q = V * R / k_e  (from V = kQ/R).
    """

    def __init__(self, cx, cy, cz, radius, voltage, name=""):
        super().__init__(name or f"Conductor V={voltage:.1f} V")
        self.center = np.array([cx, cy, cz], dtype=float)
        self.radius = radius
        self.voltage = voltage
        # Derive charge from voltage: V = kQ/R → Q = VR/k
        self.charge = voltage * radius / K_E

    def compute_field(self, x, y, z):
        dx = x - self.center[0]
        dy = y - self.center[1]
        dz = z - self.center[2]
        r_sq = dx**2 + dy**2 + dz**2
        r = np.sqrt(np.maximum(r_sq, 1e-30))
        factor = K_E * self.charge / (r_sq * r)
        # Inside conductor: E = 0
        inside = r < self.radius
        factor = np.where(inside, 0.0, factor)
        return factor * dx, factor * dy, factor * dz

    def compute_potential(self, x, y, z):
        dx = x - self.center[0]
        dy = y - self.center[1]
        dz = z - self.center[2]
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        r = np.maximum(r, 1e-15)
        V_out = K_E * self.charge / r
        return np.where(r < self.radius, self.voltage, V_out)

    def description(self):
        return (f"Conductor  V={self.voltage:.1f} V  R={self.radius:.2f}  "
                f"center=({self.center[0]:.2f}, {self.center[1]:.2f}, "
                f"{self.center[2]:.2f})")

    def get_marker_positions(self):
        return np.array([self.center]), 0  # neutral marker


# ---------------------------------------------------------------------------
# Field Solver — superposition
# ---------------------------------------------------------------------------

class FieldSolver:
    """Manage a collection of charged objects and compute total field."""

    def __init__(self):
        self.objects: list[ChargedObject] = []

    def add_object(self, obj: ChargedObject):
        self.objects.append(obj)

    def remove_object(self, index: int):
        if 0 <= index < len(self.objects):
            self.objects.pop(index)

    def clear(self):
        self.objects.clear()

    def compute_total_field(self, x, y, z):
        """Superpose fields from all objects. Returns (Ex, Ey, Ez)."""
        Ex = np.zeros_like(x, dtype=float)
        Ey = np.zeros_like(y, dtype=float)
        Ez = np.zeros_like(z, dtype=float)
        for obj in self.objects:
            if obj.visible:
                ex, ey, ez = obj.compute_field(x, y, z)
                Ex += ex
                Ey += ey
                Ez += ez
        return Ex, Ey, Ez

    def compute_total_potential(self, x, y, z):
        """Superpose potentials from all objects. Returns V."""
        V = np.zeros_like(x, dtype=float)
        for obj in self.objects:
            if obj.visible:
                V += obj.compute_potential(x, y, z)
        return V

    def compute_field_at_point(self, pos):
        """Compute field at a single 3D point. Returns (Ex, Ey, Ez) floats."""
        x = np.array([pos[0]])
        y = np.array([pos[1]])
        z = np.array([pos[2]])
        Ex, Ey, Ez = self.compute_total_field(x, y, z)
        return float(Ex[0]), float(Ey[0]), float(Ez[0])


# ---------------------------------------------------------------------------
# Particle Trajectory Simulator — RK4
# ---------------------------------------------------------------------------

class TrajectorySimulator:
    """Simulate a charged particle in an electric field using RK4 integration."""

    def __init__(self, field_solver: FieldSolver, particle_charge: float,
                 particle_mass: float):
        self.solver = field_solver
        self.q = particle_charge
        self.m = particle_mass

    def _acceleration(self, pos):
        """a = qE/m at position pos."""
        Ex, Ey, Ez = self.solver.compute_field_at_point(pos)
        return np.array([Ex, Ey, Ez]) * (self.q / self.m)

    def simulate(self, pos0, vel0, dt=1e-4, max_steps=5000,
                 domain_limit=10.0):
        """Run RK4 simulation.

        Parameters
        ----------
        pos0 : array-like (3,)
            Initial position [x, y, z].
        vel0 : array-like (3,)
            Initial velocity [vx, vy, vz].
        dt : float
            Time step.
        max_steps : int
            Maximum number of integration steps.
        domain_limit : float
            Stop if |x|, |y|, or |z| exceeds this value.

        Returns
        -------
        positions : ndarray (N, 3)
        velocities : ndarray (N, 3)
        times : ndarray (N,)
        """
        pos = np.array(pos0, dtype=float)
        vel = np.array(vel0, dtype=float)
        positions = [pos.copy()]
        velocities = [vel.copy()]
        times = [0.0]

        for i in range(max_steps):
            # RK4 integration on the second-order ODE
            # State: position, velocity
            k1v = self._acceleration(pos) * dt
            k1x = vel * dt

            k2v = self._acceleration(pos + 0.5 * k1x) * dt
            k2x = (vel + 0.5 * k1v) * dt

            k3v = self._acceleration(pos + 0.5 * k2x) * dt
            k3x = (vel + 0.5 * k2v) * dt

            k4v = self._acceleration(pos + k3x) * dt
            k4x = (vel + k3v) * dt

            vel = vel + (k1v + 2 * k2v + 2 * k3v + k4v) / 6
            pos = pos + (k1x + 2 * k2x + 2 * k3x + k4x) / 6

            positions.append(pos.copy())
            velocities.append(vel.copy())
            times.append(times[-1] + dt)

            # Check domain bounds
            if np.any(np.abs(pos) > domain_limit):
                break

        return np.array(positions), np.array(velocities), np.array(times)
