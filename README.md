# FieldView

FieldView is an interactive Python desktop application for visualizing electric fields and simulating charged particle trajectories. It is built using `customtkinter` for a modern dark-themed UI and `matplotlib` for high-quality 2D and 3D rendering.

## Features

*   **Multiple Object Types**: Add and combine various charged objects, including:
    *   Point Charges
    *   Finite Line Charges
    *   Charged Rings
    *   Charged Rectangular Blocks
    *   Infinite Planes
    *   Charged Spheres
    *   Spherical Conductors at a specific voltage
*   **2D Slice Visualization**: View the electric field and equipotential lines on any 2D plane (XY, XZ, YZ) at a given offset. Features streamplots for field lines and contour plots for equipotentials.
*   **3D Render Mode**: Visualize the electric field vectors in a 3D space using quiver plots, alongside the object positions.
*   **Particle Trajectory Simulation**: Simulate how a charged particle moves through the defined electric field using a 4th-order Runge-Kutta (RK4) integrator.
*   **Multiple Trajectories**: Track and display multiple particle trajectories simultaneously with distinct colors to compare different initial conditions.
*   **Scene Export/Import**: Save and load your configurations as JSON files. Choose between full exports (including bulky trajectory data points) or lightweight parameter-only exports for easy sharing.
*   **Adjustable Resolution**: Control the grid sampling resolution for rendering and the integration sample points for complex shapes (rings, blocks, lines) to balance performance and accuracy.

## Prerequisites

This project uses [`uv`](https://github.com/astral-sh/uv) for fast Python package management. Ensure you have `uv` installed.

## Installation

1.  Clone the repository or download the source code.
2.  Navigate to the project directory:
    ```bash
    cd fieldview
    ```
3.  Dependencies are managed automatically by `uv` using the `pyproject.toml` file.

## Usage

Launch the application using `uv`:

```bash
uv run python -m fieldview
```

### Application Controls

*   **Objects Panel**: Start by clicking "+ Add Object" to place charges into the simulation space. You can manage existing objects from the list.
*   **Display Settings**: Toggle field lines, equipotential contours, and particle trajectories. Adjust line density and contour levels.
*   **View Mode**: Switch between 2D Slice and 3D View. In 2D mode, you can select the slice plane (XY, XZ, YZ) and the offset along the normal axis.
*   **Particle Trajectory**: Configure a test particle's charge, mass, initial position, and initial velocity. Click "Simulate Trajectory" to calculate and render its path.
*   **Trajectories List**: View generated trajectories. You can delete specific trajectories by entering their number and clicking "Delete", or clear all of them at once.
*   **File I/O**: 
    *   `💾 Full`: Export the entire scene including calculated trajectory path data.
    *   `💾 Params`: Export only the object definitions and settings (generates a much smaller file suitable for sharing).
    *   `📂 Import`: Load a previously saved scene.
*   **Refresh Plot**: Manually trigger a re-render of the canvas.

## Technologies Used

*   Python
*   CustomTkinter
*   Matplotlib
*   NumPy
*   SciPy


## Examples

![Example 1](image1.png)

![Example 2](image2.png)