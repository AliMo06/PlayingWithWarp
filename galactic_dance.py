import argparse
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import warp as wp


# Simulation settings
CORE_ORBIT_RADIUS = 3.0
CORE_STRENGTH = 8.0
SOFTENING = 0.35
DT = 0.00025
SUBSTEPS = 3

# Angular speed for two equal masses orbiting their common center.
separation = 2.0 * CORE_ORBIT_RADIUS
core_acceleration = (
    CORE_STRENGTH
    * separation
    / (separation**2 + SOFTENING**2) ** 1.5
)
ORBIT_OMEGA = math.sqrt(core_acceleration / CORE_ORBIT_RADIUS)


@wp.kernel
def move_stars(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    core_x: float,
    core_y: float,
    dt: float,
):
    i = wp.tid()

    p = positions[i]
    v = velocities[i]

    # The cores sit on opposite sides of the origin.
    d1 = p - wp.vec3(core_x, core_y, 0.0)
    d2 = p - wp.vec3(-core_x, -core_y, 0.0)

    # Softening keeps acceleration finite near each core.
    r1_sq = wp.dot(d1, d1) + SOFTENING * SOFTENING
    r2_sq = wp.dot(d2, d2) + SOFTENING * SOFTENING

    acceleration = (
        -CORE_STRENGTH * d1 / (r1_sq * wp.sqrt(r1_sq))
        -CORE_STRENGTH * d2 / (r2_sq * wp.sqrt(r2_sq))
    )

    # Semi-implicit Euler integration.
    v = v + acceleration * dt
    p = p + v * dt

    velocities[i] = v
    positions[i] = p


def make_galaxies(num_stars, rng):
    """Create two rotating disks of stars around the initial cores."""
    positions = np.zeros((num_stars, 3), dtype=np.float32)
    velocities = np.zeros((num_stars, 3), dtype=np.float32)
    colors = np.zeros((num_stars, 4), dtype=np.float32)

    split = num_stars // 2

    for galaxy, (start, end) in enumerate(
        ((0, split), (split, num_stars))
    ):
        count = end - start
        side = 1.0 if galaxy == 0 else -1.0

        # Sample a disk with more stars toward its center.
        radius = 0.2 + 2.0 * np.sqrt(rng.random(count))
        angle = rng.uniform(0.0, 2.0 * math.pi, count)

        x = radius * np.cos(angle)
        y = radius * np.sin(angle)

        positions[start:end, 0] = side * CORE_ORBIT_RADIUS + x
        positions[start:end, 1] = y
        positions[start:end, 2] = rng.normal(0.0, 0.03, count)

        # Approximate circular speed around this galaxy's core.
        speed = np.sqrt(
            CORE_STRENGTH * radius**2
            / (radius**2 + SOFTENING**2) ** 1.5
        )

        # Add the core's own orbital velocity.
        velocities[start:end, 0] = -speed * np.sin(angle)
        velocities[start:end, 1] = (
            speed * np.cos(angle)
            + side * ORBIT_OMEGA * CORE_ORBIT_RADIUS
        )

        # Blue-white stars in one galaxy, gold-orange in the other.
        brightness = np.clip(1.2 - radius / 3.0, 0.45, 1.0)
        if galaxy == 0:
            colors[start:end, 0] = 0.35 * brightness
            colors[start:end, 1] = 0.75 * brightness
            colors[start:end, 2] = 1.0
        else:
            colors[start:end, 0] = 1.0
            colors[start:end, 1] = 0.65 * brightness
            colors[start:end, 2] = 0.25 * brightness
        colors[start:end, 3] = 0.8

    return positions, velocities, colors


def main():
    parser = argparse.ArgumentParser(description="A Warp-powered galactic dance")
    parser.add_argument("--particles", type=int, default=12000)
    parser.add_argument(
        "--device",
        default=None,
        help="Warp device, such as cpu or cuda:0; default selects automatically",
    )
    args = parser.parse_args()

    if args.particles < 2:
        parser.error("--particles must be at least 2")

    wp.init()
    device = args.device if args.device else wp.get_preferred_device()
    print(f"Running {args.particles:,} stars on {device}")

    rng = np.random.default_rng(42)
    initial_positions, initial_velocities, colors = make_galaxies(
        args.particles, rng
    )

    positions = wp.array(initial_positions, dtype=wp.vec3, device=device)
    velocities = wp.array(initial_velocities, dtype=wp.vec3, device=device)

    fig, ax = plt.subplots(figsize=(9, 9))
    fig.patch.set_facecolor("#050510")
    ax.set_facecolor("#050510")
    ax.set_aspect("equal")
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.axis("off")
    ax.set_title(
        "GALACTIC DANCE",
        color="white",
        fontsize=17,
        fontweight="bold",
        pad=12,
    )

    # Decorative background stars.
    background = rng.uniform(-9, 9, size=(300, 2))
    ax.scatter(
        background[:, 0],
        background[:, 1],
        s=rng.uniform(0.1, 1.5, size=300),
        c="white",
        alpha=0.35,
        linewidths=0,
    )

    stars = ax.scatter(
        initial_positions[:, 0],
        initial_positions[:, 1],
        s=1.0,
        c=colors,
        linewidths=0,
    )
    cores = ax.scatter(
        [CORE_ORBIT_RADIUS, -CORE_ORBIT_RADIUS],
        [0, 0],
        s=35,
        c=["#c8efff", "#ffe2a2"],
        linewidths=0,
    )

    time = 0.0

    def update(_frame):
        nonlocal time

        for _ in range(SUBSTEPS):
            core_x = CORE_ORBIT_RADIUS * math.cos(ORBIT_OMEGA * time)
            core_y = CORE_ORBIT_RADIUS * math.sin(ORBIT_OMEGA * time)

            wp.launch(
                move_stars,
                dim=args.particles,
                inputs=[positions, velocities, core_x, core_y, DT],
                device=device,
            )
            time += DT

        # Copy positions to the CPU for Matplotlib to display.
        points = positions.numpy()
        stars.set_offsets(points[:, :2])

        core_x = CORE_ORBIT_RADIUS * math.cos(ORBIT_OMEGA * time)
        core_y = CORE_ORBIT_RADIUS * math.sin(ORBIT_OMEGA * time)
        cores.set_offsets([[core_x, core_y], [-core_x, -core_y]])

        return stars, cores

    # Keep a reference to the animation while the window is open.
    animation = FuncAnimation(
        fig,
        update,
        interval=30,
        blit=False,
        cache_frame_data=False,
    )
    plt.show()
    return animation


if __name__ == "__main__":
    main()