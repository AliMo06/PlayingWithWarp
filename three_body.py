import argparse
from collections import deque
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
import numpy as np
import warp as wp


# Simulation parameters
G = 1.0
DEFAULT_DT = 0.002
MIN_DT = 10e-6  # 0.00001
MAX_DT = 1.0

SUBSTEPS = 10
SOFTENING = 0.001
TRAIL_LENGTH = 300


@wp.kernel
def calculate_acceleration(
    positions: wp.array(dtype=wp.vec3),
    masses: wp.array(dtype=float),
    accelerations: wp.array(dtype=wp.vec3),
    softening: float,
):
    i = wp.tid()
    acceleration = wp.vec3(0.0, 0.0, 0.0)

    for j in range(3):
        if i != j:
            direction = positions[j] - positions[i]
            distance_sq = wp.dot(direction, direction) + softening * softening

            acceleration += (
                G * masses[j] * direction
                / (distance_sq * wp.sqrt(distance_sq))
            )

    accelerations[i] = acceleration


@wp.kernel
def kick_and_drift(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    accelerations: wp.array(dtype=wp.vec3),
    dt: float,
):
    i = wp.tid()

    # Half velocity update, then a full position update.
    velocity = velocities[i] + 0.5 * dt * accelerations[i]
    positions[i] = positions[i] + dt * velocity
    velocities[i] = velocity


@wp.kernel
def finish_kick(
    velocities: wp.array(dtype=wp.vec3),
    accelerations: wp.array(dtype=wp.vec3),
    dt: float,
):
    i = wp.tid()
    velocities[i] = velocities[i] + 0.5 * dt * accelerations[i]


def main():
    parser = argparse.ArgumentParser(
        description="Warp three-body simulation"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Warp device, for example cpu or cuda:0",
    )
    parser.add_argument(
        "--perturb",
        type=float,
        default=0.0,
        help="Add this amount to the first body's x velocity",
    )
    args = parser.parse_args()

    wp.init()
    device = args.device or wp.get_preferred_device()
    print(f"Running on {device}. Close the window to stop.")

    # Equal-mass, approximately figure-eight initial conditions.
    initial_positions = np.array(
        [
            [-0.97000436,  0.24308753, 0.0],
            [ 0.97000436, -0.24308753, 0.0],
            [ 0.0,         0.0,        0.0],
        ],
        dtype=np.float32,
    )

    initial_velocities = np.array(
        [
            [ 0.466203685,  0.43236573, 0.0],
            [ 0.466203685,  0.43236573, 0.0],
            [-0.93240737,  -0.86473146, 0.0],
        ],
        dtype=np.float32,
    )
    initial_velocities[0, 0] += args.perturb

    positions = wp.array(
        initial_positions,
        dtype=wp.vec3,
        device=device,
    )
    velocities = wp.array(
        initial_velocities,
        dtype=wp.vec3,
        device=device,
    )
    masses = wp.array(
        np.ones(3, dtype=np.float32),
        dtype=float,
        device=device,
    )
    accelerations = wp.zeros(
        3,
        dtype=wp.vec3,
        device=device,
    )

    def update_accelerations():
        wp.launch(
            calculate_acceleration,
            dim=3,
            inputs=[positions, masses, accelerations, SOFTENING],
            device=device,
        )

    update_accelerations()

    # Set up the figure and leave room below for controls.
    fig, ax = plt.subplots(figsize=(8, 9))
    fig.subplots_adjust(bottom=0.20)

    fig.patch.set_facecolor("#080b18")
    ax.set_facecolor("#080b18")
    ax.set_aspect("equal")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_title(
        "Three-Body Dance",
        color="white",
        fontsize=18,
        pad=15,
    )
    ax.tick_params(colors="white")

    for spine in ax.spines.values():
        spine.set_color("#64748b")

    colors = ["#52d8ff", "#ffcc66", "#ff6b9a"]
    trails = [deque(maxlen=TRAIL_LENGTH) for _ in range(3)]

    lines = [
        ax.plot([], [], color=color, linewidth=1.5, alpha=0.7)[0]
        for color in colors
    ]

    bodies = ax.scatter(
        initial_positions[:, 0],
        initial_positions[:, 1],
        s=120,
        c=colors,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )

    clock = ax.text(
        0.02,
        0.96,
        "Simulated time: 0.00",
        transform=ax.transAxes,
        color="white",
        verticalalignment="top",
    )

    simulated_time = 0.0
    current_dt = DEFAULT_DT

    # The slider stores log10(dt), so its full range is easy to use.
    slider_ax = fig.add_axes([0.20, 0.10, 0.50, 0.03])
    dt_slider = Slider(
        ax=slider_ax,
        label="Time step",
        valmin=math.log10(MIN_DT),
        valmax=math.log10(MAX_DT),
        valinit=math.log10(DEFAULT_DT),
        color="#52d8ff",
    )
    dt_slider.label.set_color("white")
    dt_slider.valtext.set_color("white")
    dt_slider.valtext.set_text(f"{current_dt:.6f}")

    button_ax = fig.add_axes([0.75, 0.075, 0.15, 0.055])
    reset_button = Button(
        button_ax,
        "Reset",
        color="#374963",
        hovercolor="#536f96",
    )
    reset_button.label.set_color("white")

    def on_slider_change(log_value):
        nonlocal current_dt

        current_dt = 10.0 ** log_value
        # Display the actual time step, not its logarithm.
        dt_slider.valtext.set_text(f"{current_dt:.6f}")
        fig.canvas.draw_idle()

    dt_slider.on_changed(on_slider_change)

    def on_reset(_event):
        nonlocal positions, velocities, simulated_time, current_dt

        # Restore the initial state, including any --perturb value.
        positions = wp.array(
            initial_positions,
            dtype=wp.vec3,
            device=device,
        )
        velocities = wp.array(
            initial_velocities,
            dtype=wp.vec3,
            device=device,
        )
        simulated_time = 0.0
        current_dt = DEFAULT_DT

        # The accelerations must match the restored positions.
        update_accelerations()

        for trail, line in zip(trails, lines):
            trail.clear()
            line.set_data([], [])

        bodies.set_offsets(initial_positions[:, :2])
        clock.set_text("Simulated time: 0.00")

        dt_slider.reset()
        dt_slider.valtext.set_text(f"{current_dt:.6f}")
        fig.canvas.draw_idle()

    reset_button.on_clicked(on_reset)

    def animate(_frame):
        nonlocal simulated_time

        for _ in range(SUBSTEPS):
            wp.launch(
                kick_and_drift,
                dim=3,
                inputs=[
                    positions,
                    velocities,
                    accelerations,
                    current_dt,
                ],
                device=device,
            )

            update_accelerations()

            wp.launch(
                finish_kick,
                dim=3,
                inputs=[velocities, accelerations, current_dt],
                device=device,
            )

            simulated_time += current_dt

        # Copy the three positions to the CPU for plotting.
        current = positions.numpy()
        bodies.set_offsets(current[:, :2])

        for i in range(3):
            trails[i].append((current[i, 0], current[i, 1]))
            trail = np.asarray(trails[i])
            lines[i].set_data(trail[:, 0], trail[:, 1])

        clock.set_text(f"Simulated time: {simulated_time:.2f}")
        return [bodies, clock, *lines]

    # Keep references to the animation and widgets while the window is open.
    animation = FuncAnimation(
        fig,
        animate,
        interval=20,
        blit=False,
        cache_frame_data=False,
    )

    plt.show()
    return animation


if __name__ == "__main__":
    main()