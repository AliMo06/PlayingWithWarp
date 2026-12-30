import argparse
import math

import numpy as np
import pygame
import warp as wp

import galactic_dance as galaxy


# Window settings
WIDTH = 900
HEIGHT = 900

# Visible simulation coordinates range from -VIEW to +VIEW.
VIEW = 9.0

# Time-step slider settings.
# 10e-6 is equal to 0.00001.
MIN_DT = 10e-6
MAX_DT = 1.0

SLIDER_X = 100
SLIDER_Y = 60
SLIDER_WIDTH = 550

# Reset button position and size.
RESET_X = 700
RESET_Y = 30
RESET_WIDTH = 130
RESET_HEIGHT = 44


def dt_to_slider(dt):
    """Convert a time step into a slider position from 0 to 1."""
    return math.log(dt / MIN_DT) / math.log(MAX_DT / MIN_DT)


def slider_to_dt(value):
    """Convert a slider position from 0 to 1 into a time step."""
    return MIN_DT * (MAX_DT / MIN_DT) ** value


def main():
    parser = argparse.ArgumentParser(
        description="Warp galactic dance with Pygame rendering"
    )
    parser.add_argument(
        "--particles",
        type=int,
        default=12000,
        help="Number of stars to simulate",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Warp device, such as cpu or cuda:0",
    )
    args = parser.parse_args()

    if args.particles < 2:
        parser.error("--particles must be at least 2")

    wp.init()

    device = args.device or wp.get_preferred_device()
    print(f"Running {args.particles:,} stars on {device}")

    rng = np.random.default_rng(42)

    initial_positions, initial_velocities, colors = galaxy.make_galaxies(
        args.particles,
        rng,
    )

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

    # Convert colors from 0–1 floats to 0–255 RGB values.
    star_colors = (colors[:, :3] * 255).astype(np.uint8)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 26)

    reset_button = pygame.Rect(
        RESET_X,
        RESET_Y,
        RESET_WIDTH,
        RESET_HEIGHT,
    )

    # Start at the original simulation time step.
    slider_value = dt_to_slider(galaxy.DT)
    dragging_slider = False

    # Pygame surfarrays use (width, height, color) ordering.
    pixels = np.zeros((WIDTH, HEIGHT, 3), dtype=np.uint8)

    # Fixed background stars.
    background_x = rng.integers(0, WIDTH, size=300)
    background_y = rng.integers(0, HEIGHT, size=300)

    simulation_time = 0.0
    running = True

    while running:
        # Handle window, keyboard, slider, and button events.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mouse_x, mouse_y = event.pos

                    if reset_button.collidepoint(event.pos):
                        # Restore the original particle state.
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
                        simulation_time = 0.0
                        slider_value = dt_to_slider(galaxy.DT)
                        dragging_slider = False

                    elif (
                        SLIDER_X <= mouse_x <= SLIDER_X + SLIDER_WIDTH
                        and abs(mouse_y - SLIDER_Y) <= 20
                    ):
                        dragging_slider = True
                        slider_value = (
                            mouse_x - SLIDER_X
                        ) / SLIDER_WIDTH

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging_slider = False

            elif event.type == pygame.MOUSEMOTION:
                if dragging_slider:
                    slider_value = (
                        event.pos[0] - SLIDER_X
                    ) / SLIDER_WIDTH

        if not running:
            break

        # Clamp the slider and calculate the current time step.
        slider_value = max(0.0, min(1.0, slider_value))
        current_dt = slider_to_dt(slider_value)

        # Advance the Warp physics.
        for _ in range(galaxy.SUBSTEPS):
            core_x = galaxy.CORE_ORBIT_RADIUS * math.cos(
                galaxy.ORBIT_OMEGA * simulation_time
            )
            core_y = galaxy.CORE_ORBIT_RADIUS * math.sin(
                galaxy.ORBIT_OMEGA * simulation_time
            )

            wp.launch(
                galaxy.move_stars,
                dim=args.particles,
                inputs=[
                    positions,
                    velocities,
                    core_x,
                    core_y,
                    current_dt,
                ],
                device=device,
            )

            simulation_time += current_dt

        # Copy positions to the CPU for display.
        points = positions.numpy()

        # Clear the image and draw background stars.
        pixels[:] = (5, 5, 16)
        pixels[background_x, background_y] = (90, 90, 110)

        # Convert world coordinates to screen coordinates.
        screen_x = (points[:, 0] + VIEW) * WIDTH / (2 * VIEW)
        screen_y = (VIEW - points[:, 1]) * HEIGHT / (2 * VIEW)

        # Ignore particles outside the window or with invalid positions.
        visible = (
            np.isfinite(screen_x)
            & np.isfinite(screen_y)
            & (screen_x >= 0)
            & (screen_x < WIDTH)
            & (screen_y >= 0)
            & (screen_y < HEIGHT)
        )

        x = screen_x[visible].astype(np.int32)
        y = screen_y[visible].astype(np.int32)

        # Draw all visible stars at once.
        pixels[x, y] = star_colors[visible]

        pygame.surfarray.blit_array(screen, pixels)

        # Calculate and draw the galaxy cores.
        core_x = galaxy.CORE_ORBIT_RADIUS * math.cos(
            galaxy.ORBIT_OMEGA * simulation_time
        )
        core_y = galaxy.CORE_ORBIT_RADIUS * math.sin(
            galaxy.ORBIT_OMEGA * simulation_time
        )

        cores = (
            (core_x, core_y, (200, 240, 255)),
            (-core_x, -core_y, (255, 225, 160)),
        )

        for x_world, y_world, color in cores:
            px = int((x_world + VIEW) * WIDTH / (2 * VIEW))
            py = int((VIEW - y_world) * HEIGHT / (2 * VIEW))
            pygame.draw.circle(screen, color, (px, py), 4)

        # Dark panel behind the controls.
        pygame.draw.rect(
            screen,
            (15, 18, 35),
            (40, 10, 820, 90),
        )

        # Current time-step label.
        label = font.render(
            f"Time step: {current_dt:.6f}",
            True,
            (235, 235, 245),
        )
        screen.blit(label, (SLIDER_X, 20))

        # Slider track.
        pygame.draw.line(
            screen,
            (120, 130, 155),
            (SLIDER_X, SLIDER_Y),
            (SLIDER_X + SLIDER_WIDTH, SLIDER_Y),
            4,
        )

        # Slider handle.
        handle_x = int(SLIDER_X + slider_value * SLIDER_WIDTH)
        pygame.draw.circle(
            screen,
            (100, 210, 255),
            (handle_x, SLIDER_Y),
            9,
        )

        # Slider minimum and maximum labels.
        min_label = font.render(
            "0.00001",
            True,
            (180, 180, 195),
        )
        max_label = font.render(
            "1.0",
            True,
            (180, 180, 195),
        )

        screen.blit(
            min_label,
            (SLIDER_X, SLIDER_Y + 15),
        )
        screen.blit(
            max_label,
            (
                SLIDER_X + SLIDER_WIDTH - max_label.get_width(),
                SLIDER_Y + 15,
            ),
        )

        # Draw the reset button.
        mouse_over_reset = reset_button.collidepoint(pygame.mouse.get_pos())
        button_color = (80, 110, 160) if mouse_over_reset else (55, 75, 110)

        pygame.draw.rect(
            screen,
            button_color,
            reset_button,
            border_radius=6,
        )

        reset_label = font.render(
            "Reset",
            True,
            (255, 255, 255),
        )
        reset_label_rect = reset_label.get_rect(center=reset_button.center)
        screen.blit(reset_label, reset_label_rect)

        pygame.display.flip()

        # Cap the display at 60 frames per second.
        clock.tick(280)

        pygame.display.set_caption(
            f"Galactic Dance | {args.particles:,} stars | "
            f"{clock.get_fps():.0f} FPS"
        )

    pygame.quit()


if __name__ == "__main__":
    main()