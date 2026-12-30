import argparse
from collections import deque
import math

import numpy as np
import pygame
import warp as wp


# -------------------------------------------------------------------
# Simulation settings
# -------------------------------------------------------------------

G = 1.0
SOFTENING = 0.001

DEFAULT_DT = 0.002
MIN_DT = 10e-6  # 0.00001
MAX_DT = 1.0

SUBSTEPS = 10
TRAIL_LENGTH = 300


# -------------------------------------------------------------------
# Display settings
# -------------------------------------------------------------------

INITIAL_WIDTH = 900
INITIAL_HEIGHT = 900
FPS_LIMIT = 280

MIN_VIEW = 2.2
CAMERA_PADDING = 1.4
CAMERA_PAN_SPEED = 5.0
CAMERA_ZOOM_SPEED = 3.0

BACKGROUND = (5, 5, 16)
PANEL_COLOR = (15, 18, 35)
TEXT_COLOR = (235, 235, 245)

BODY_NAMES = ("Blue", "Gold", "Pink")

BODY_COLORS = (
    (100, 215, 255),
    (255, 200, 100),
    (255, 105, 150),
)

FORM_WIDTH = 800
FORM_HEIGHT = 400


# -------------------------------------------------------------------
# Warp physics
# -------------------------------------------------------------------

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
            distance_sq = (
                wp.dot(direction, direction)
                + softening * softening
            )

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

    # Half velocity update, followed by a full position update.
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


# -------------------------------------------------------------------
# Slider and layout helpers
# -------------------------------------------------------------------

def dt_to_slider(dt):
    return math.log(dt / MIN_DT) / math.log(MAX_DT / MIN_DT)


def slider_to_dt(value):
    return MIN_DT * (MAX_DT / MIN_DT) ** value


def get_layout(width, height):
    panel_height = 105

    slider_x = 25
    slider_y = 60

    button_width = 100
    button_x = max(slider_x + 100, width - button_width - 25)
    slider_width = max(50, button_x - slider_x - 25)

    reset_button = pygame.Rect(button_x, 30, button_width, 40)

    velocity_button = pygame.Rect(
        max(0, width - 180),
        max(panel_height, height - 53),
        160,
        38,
    )

    view_rect = pygame.Rect(
        0,
        panel_height,
        max(1, width),
        max(1, height - panel_height),
    )

    return (
        slider_x,
        slider_y,
        slider_width,
        reset_button,
        velocity_button,
        view_rect,
    )


# -------------------------------------------------------------------
# Camera and drawing helpers
# -------------------------------------------------------------------

def update_camera(
    points,
    view_rect,
    camera_x,
    camera_y,
    camera_view,
    frame_seconds,
):
    """Follow the bodies, zooming out when necessary to fit them."""
    xy = np.asarray(points[:, :2], dtype=np.float64)

    if not np.isfinite(xy).all():
        return camera_x, camera_y, camera_view

    min_x = float(np.min(xy[:, 0]))
    max_x = float(np.max(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    max_y = float(np.max(xy[:, 1]))

    target_x = (min_x + max_x) / 2.0
    target_y = (min_y + max_y) / 2.0

    pan_amount = 1.0 - math.exp(-CAMERA_PAN_SPEED * frame_seconds)
    camera_x += (target_x - camera_x) * pan_amount
    camera_y += (target_y - camera_y) * pan_amount

    max_dx = float(np.max(np.abs(xy[:, 0] - camera_x)))
    max_dy = float(np.max(np.abs(xy[:, 1] - camera_y)))

    short_side = max(1, min(view_rect.width, view_rect.height))

    required_view_x = max_dx * short_side / max(1, view_rect.width)
    required_view_y = max_dy * short_side / max(1, view_rect.height)

    target_view = max(
        MIN_VIEW,
        CAMERA_PADDING * max(required_view_x, required_view_y),
    )

    if target_view > camera_view:
        camera_view = target_view
    else:
        zoom_amount = 1.0 - math.exp(
            -CAMERA_ZOOM_SPEED * frame_seconds
        )
        camera_view += (target_view - camera_view) * zoom_amount

    return camera_x, camera_y, camera_view


def world_to_screen(
    x,
    y,
    camera_x,
    camera_y,
    camera_view,
    view_rect,
):
    if not math.isfinite(x) or not math.isfinite(y):
        return None

    short_side = max(1, min(view_rect.width, view_rect.height))
    pixels_per_unit = short_side / (2.0 * camera_view)

    screen_x = view_rect.centerx + (x - camera_x) * pixels_per_unit
    screen_y = view_rect.centery - (y - camera_y) * pixels_per_unit

    if not (
        view_rect.left <= screen_x < view_rect.right
        and view_rect.top <= screen_y < view_rect.bottom
    ):
        return None

    return int(screen_x), int(screen_y)


def draw_trail(
    surface,
    trail,
    color,
    camera_x,
    camera_y,
    camera_view,
    view_rect,
):
    previous = None

    for x, y in trail:
        point = world_to_screen(
            x,
            y,
            camera_x,
            camera_y,
            camera_view,
            view_rect,
        )

        if point is not None and previous is not None:
            pygame.draw.line(surface, color, previous, point, 2)

        previous = point


def draw_body(surface, point, color):
    if point is None:
        return

    x, y = point

    outer = tuple(int(component * 0.18) for component in color)
    middle = tuple(int(component * 0.45) for component in color)

    pygame.draw.circle(surface, outer, (x, y), 12)
    pygame.draw.circle(surface, middle, (x, y), 8)
    pygame.draw.circle(surface, color, (x, y), 5)
    pygame.draw.circle(surface, (255, 255, 255), (x, y), 2)


def nice_scale_length(max_length):
    if not math.isfinite(max_length) or max_length <= 0:
        return 1.0

    power = 10.0 ** math.floor(math.log10(max_length))
    fraction = max_length / power

    if fraction >= 5:
        multiplier = 5.0
    elif fraction >= 2:
        multiplier = 2.0
    else:
        multiplier = 1.0

    return multiplier * power


def draw_scale_bar(surface, view_rect, camera_view, font):
    if view_rect.width < 180 or view_rect.height < 80:
        return

    short_side = min(view_rect.width, view_rect.height)
    pixels_per_unit = short_side / (2.0 * camera_view)

    max_bar_pixels = min(150, view_rect.width - 50)
    world_length = nice_scale_length(max_bar_pixels / pixels_per_unit)
    bar_pixels = max(1, int(world_length * pixels_per_unit))

    x = view_rect.left + 25
    y = view_rect.bottom - 30
    color = (230, 230, 240)

    pygame.draw.line(surface, color, (x, y), (x + bar_pixels, y), 2)
    pygame.draw.line(surface, color, (x, y - 5), (x, y + 5), 2)
    pygame.draw.line(
        surface,
        color,
        (x + bar_pixels, y - 5),
        (x + bar_pixels, y + 5),
        2,
    )

    label = font.render(
        f"{world_length:.3g} simulation units",
        True,
        color,
    )
    surface.blit(label, (x, y - 25))


def draw_information(surface, positions, velocities, show_velocities, font):
    """Show 3D pairwise distances and optional 3D speeds."""
    points = np.asarray(positions, dtype=np.float64)

    if not np.isfinite(points).all():
        lines = [("Invalid positions - press Reset", TEXT_COLOR)]
    else:
        lines = [("Distances", TEXT_COLOR)]

        for a, b in ((0, 1), (0, 2), (1, 2)):
            distance = float(np.linalg.norm(points[a] - points[b]))
            lines.append(
                (
                    f"{BODY_NAMES[a]}-{BODY_NAMES[b]}: {distance:.3g}",
                    (200, 205, 220),
                )
            )

        if show_velocities and velocities is not None:
            lines.append(("Speeds", TEXT_COLOR))

            for i in range(3):
                velocity = np.asarray(velocities[i], dtype=np.float64)
                speed = float(np.linalg.norm(velocity))

                lines.append(
                    (
                        f"{BODY_NAMES[i]}: {speed:.3g} units/time",
                        BODY_COLORS[i],
                    )
                )

    rendered = [
        font.render(text, True, color)
        for text, color in lines
    ]

    padding = 10
    line_height = font.get_linesize()

    panel_width = max(item.get_width() for item in rendered) + 2 * padding
    panel_height = len(rendered) * line_height + 2 * padding

    panel = pygame.Surface(
        (panel_width, panel_height),
        pygame.SRCALPHA,
    )
    panel.fill((15, 18, 35, 210))

    for i, item in enumerate(rendered):
        panel.blit(item, (padding, padding + i * line_height))

    surface.blit(panel, (15, 115))


def draw_button(surface, rect, label, font, hovered=False):
    color = (80, 110, 160) if hovered else (55, 75, 110)
    pygame.draw.rect(surface, color, rect, border_radius=6)

    text = font.render(label, True, (255, 255, 255))
    surface.blit(text, text.get_rect(center=rect.center))


# -------------------------------------------------------------------
# In-window reset form
# -------------------------------------------------------------------

class ResetForm:
    def __init__(self, default_positions, default_velocities, font, small_font):
        self.font = font
        self.small_font = small_font

        # First 9 fields are positions; next 9 are velocities.
        self.values = [
            f"{default_positions[body, axis]:.9g}"
            for body in range(3)
            for axis in range(3)
        ]
        self.values.extend(
            f"{default_velocities[body, axis]:.9g}"
            for body in range(3)
            for axis in range(3)
        )

        self.active = 0
        self.cursor = len(self.values[0])
        self.select_all = False
        self.error = ""

        # Rectangles follow the same order as self.values.
        self.field_rects = []

        for group in range(2):
            for body in range(3):
                for axis in range(3):
                    x = 100 + group * 340 + axis * 110
                    y = 110 + body * 48
                    self.field_rects.append(
                        pygame.Rect(x, y, 105, 32)
                    )

        self.apply_button = pygame.Rect(495, 335, 120, 40)
        self.cancel_button = pygame.Rect(630, 335, 120, 40)

    def form_geometry(self, screen_size):
        """Return the scaled form rectangle and scale factor."""
        width, height = screen_size

        scale = min(
            1.0,
            max(1, width - 20) / FORM_WIDTH,
            max(1, height - 20) / FORM_HEIGHT,
        )

        scaled_width = max(1, int(FORM_WIDTH * scale))
        scaled_height = max(1, int(FORM_HEIGHT * scale))

        rect = pygame.Rect(
            (width - scaled_width) // 2,
            (height - scaled_height) // 2,
            scaled_width,
            scaled_height,
        )

        return rect, scale

    def screen_to_form(self, screen_pos, screen_size):
        rect, _ = self.form_geometry(screen_size)

        if not rect.collidepoint(screen_pos):
            return None

        # Use the actual scaled dimensions for accurate mouse mapping.
        return (
            (screen_pos[0] - rect.x) * FORM_WIDTH / rect.width,
            (screen_pos[1] - rect.y) * FORM_HEIGHT / rect.height,
        )

    def validate(self):
        """Return position and velocity arrays, or None if invalid."""
        try:
            numbers = [float(value) for value in self.values]
            float32_max = float(np.finfo(np.float32).max)

            if not all(
                math.isfinite(value) and abs(value) <= float32_max
                for value in numbers
            ):
                raise ValueError

            positions = np.array(
                numbers[:9],
                dtype=np.float32,
            ).reshape(3, 3)

            velocities = np.array(
                numbers[9:],
                dtype=np.float32,
            ).reshape(3, 3)

            return positions, velocities

        except (ValueError, OverflowError):
            self.error = "Enter finite numbers that fit in float32."
            return None

    def handle_event(self, event, screen_size):
        """
        Return:
          ("apply", (positions, velocities)) on submit,
          ("cancel", None) on cancel,
          or (None, None) otherwise.
        """
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            point = self.screen_to_form(event.pos, screen_size)

            if point is None:
                return None, None

            for i, rect in enumerate(self.field_rects):
                if rect.collidepoint(point):
                    self.active = i
                    self.cursor = len(self.values[i])
                    self.select_all = False
                    self.error = ""
                    return None, None

            if self.apply_button.collidepoint(point):
                result = self.validate()
                if result is not None:
                    return "apply", result

            elif self.cancel_button.collidepoint(point):
                return "cancel", None

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return "cancel", None

            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                result = self.validate()
                if result is not None:
                    return "apply", result
                return None, None

            if event.key == pygame.K_TAB:
                direction = -1 if event.mod & pygame.KMOD_SHIFT else 1
                self.active = (self.active + direction) % len(self.values)
                self.cursor = len(self.values[self.active])
                self.select_all = False
                return None, None

            value = self.values[self.active]

            if event.key == pygame.K_a and event.mod & pygame.KMOD_CTRL:
                self.select_all = True
                self.cursor = len(value)

            elif event.key == pygame.K_BACKSPACE:
                if self.select_all:
                    value = ""
                    self.cursor = 0
                elif self.cursor > 0:
                    value = value[:self.cursor - 1] + value[self.cursor:]
                    self.cursor -= 1
                self.select_all = False

            elif event.key == pygame.K_DELETE:
                if self.select_all:
                    value = ""
                    self.cursor = 0
                else:
                    value = value[:self.cursor] + value[self.cursor + 1:]
                self.select_all = False

            elif event.key == pygame.K_LEFT:
                self.cursor = max(0, self.cursor - 1)
                self.select_all = False

            elif event.key == pygame.K_RIGHT:
                self.cursor = min(len(value), self.cursor + 1)
                self.select_all = False

            elif event.key == pygame.K_HOME:
                self.cursor = 0
                self.select_all = False

            elif event.key == pygame.K_END:
                self.cursor = len(value)
                self.select_all = False

            elif (
                event.unicode
                and len(event.unicode) == 1
                and event.unicode in "0123456789eE+-."
            ):
                if self.select_all:
                    value = ""
                    self.cursor = 0
                    self.select_all = False

                if len(value) < 24:
                    value = (
                        value[:self.cursor]
                        + event.unicode
                        + value[self.cursor:]
                    )
                    self.cursor += 1

            self.values[self.active] = value
            self.error = ""

        return None, None

    def draw(self, screen):
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        screen.blit(overlay, (0, 0))

        form = pygame.Surface((FORM_WIDTH, FORM_HEIGHT))
        form.fill((20, 25, 45))

        pygame.draw.rect(
            form,
            (100, 130, 175),
            form.get_rect(),
            width=2,
            border_radius=8,
        )

        title = self.font.render("Reset simulation", True, TEXT_COLOR)
        form.blit(title, (25, 18))

        hint = self.small_font.render(
            "Edit initial values. Tab: next field   Ctrl+A: select value",
            True,
            (200, 205, 220),
        )
        form.blit(hint, (25, 48))

        position_title = self.small_font.render(
            "Position", True, TEXT_COLOR
        )
        velocity_title = self.small_font.render(
            "Velocity", True, TEXT_COLOR
        )
        form.blit(position_title, (100, 70))
        form.blit(velocity_title, (440, 70))

        for group in range(2):
            for axis, name in enumerate(("X", "Y", "Z")):
                label = self.small_font.render(name, True, TEXT_COLOR)
                form.blit(label, (100 + group * 340 + axis * 110, 90))

        for body, name in enumerate(BODY_NAMES):
            label = self.small_font.render(name, True, BODY_COLORS[body])
            form.blit(label, (15, 118 + body * 48))

        for i, rect in enumerate(self.field_rects):
            active = i == self.active

            field_color = (
                (45, 75, 115)
                if active and self.select_all
                else (8, 12, 25)
            )

            pygame.draw.rect(form, field_color, rect, border_radius=4)
            pygame.draw.rect(
                form,
                (100, 210, 255) if active else (100, 110, 135),
                rect,
                width=2 if active else 1,
                border_radius=4,
            )

            old_clip = form.get_clip()
            form.set_clip(rect.inflate(-8, -4))

            text = self.small_font.render(
                self.values[i],
                True,
                (245, 245, 250),
            )

            text_x = rect.x + 7
            text_y = rect.y + (rect.height - text.get_height()) // 2

            prefix = self.values[i][:self.cursor] if active else ""
            cursor_width = self.small_font.size(prefix)[0]
            scroll = (
                max(0, cursor_width - (rect.width - 16))
                if active else 0
            )

            form.blit(text, (text_x - scroll, text_y))

            if (
                active
                and not self.select_all
                and (pygame.time.get_ticks() // 500) % 2 == 0
            ):
                cursor_x = text_x + cursor_width - scroll
                pygame.draw.line(
                    form,
                    (255, 255, 255),
                    (cursor_x, rect.y + 6),
                    (cursor_x, rect.bottom - 6),
                )

            form.set_clip(old_clip)

        if self.error:
            message = self.small_font.render(
                self.error,
                True,
                (255, 140, 140),
            )
        else:
            message = self.small_font.render(
                "Enter: reset   |   Esc: cancel",
                True,
                (180, 190, 210),
            )

        form.blit(message, (25, 302))

        draw_button(form, self.apply_button, "Reset", self.font)
        draw_button(form, self.cancel_button, "Cancel", self.font)

        destination, _ = self.form_geometry(screen.get_size())

        if destination.size != form.get_size():
            form = pygame.transform.smoothscale(form, destination.size)

        screen.blit(form, destination)


# -------------------------------------------------------------------
# Main program
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Warp three-body simulation with Pygame rendering"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Warp device, such as cpu or cuda:0",
    )
    args = parser.parse_args()

    wp.init()
    device = args.device or wp.get_preferred_device()
    print(f"Running on {device}. Press Escape to quit.")

    # Original figure-eight starting conditions.
    # The reset form always opens with these defaults.
    default_positions = np.array(
        [
            [-0.97000436,  0.24308753, 0.0],
            [ 0.97000436, -0.24308753, 0.0],
            [ 0.0,         0.0,        0.0],
        ],
        dtype=np.float64,
    )

    default_velocities = np.array(
        [
            [ 0.466203685,  0.43236573, 0.0],
            [ 0.466203685,  0.43236573, 0.0],
            [-0.93240737,  -0.86473146, 0.0],
        ],
        dtype=np.float64,
    )

    starting_positions = default_positions.astype(np.float32)
    starting_velocities = default_velocities.astype(np.float32)

    positions = wp.array(
        starting_positions,
        dtype=wp.vec3,
        device=device,
    )
    velocities = wp.array(
        starting_velocities,
        dtype=wp.vec3,
        device=device,
    )
    masses = wp.array(
        np.ones(3, dtype=np.float32),
        dtype=float,
        device=device,
    )
    accelerations = wp.zeros(3, dtype=wp.vec3, device=device)

    def update_accelerations():
        wp.launch(
            calculate_acceleration,
            dim=3,
            inputs=[positions, masses, accelerations, SOFTENING],
            device=device,
        )

    update_accelerations()

    pygame.init()
    screen = pygame.display.set_mode(
        (INITIAL_WIDTH, INITIAL_HEIGHT),
        pygame.RESIZABLE,
    )

    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 26)
    small_font = pygame.font.Font(None, 22)

    rng = np.random.default_rng(42)
    background_stars = [
        (
            float(rng.random()),
            float(rng.random()),
            int(rng.integers(55, 140)),
        )
        for _ in range(300)
    ]

    trails = [deque(maxlen=TRAIL_LENGTH) for _ in range(3)]

    simulation_time = 0.0
    slider_value = dt_to_slider(DEFAULT_DT)
    dragging_slider = False
    show_velocities = False

    camera_x = 0.0
    camera_y = 0.0
    camera_view = MIN_VIEW

    current_positions = starting_positions.copy()
    reset_form = None
    running = True

    while running:
        width, height = screen.get_size()

        (
            slider_x,
            slider_y,
            slider_width,
            reset_button,
            velocity_button,
            view_rect,
        ) = get_layout(width, height)

        # -----------------------------------------------------------
        # Events
        # -----------------------------------------------------------

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue

            if event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(
                    event.size,
                    pygame.RESIZABLE,
                )
                width, height = screen.get_size()

                (
                    slider_x,
                    slider_y,
                    slider_width,
                    reset_button,
                    velocity_button,
                    view_rect,
                ) = get_layout(width, height)
                continue

            # While the form is open, it receives the input.
            if reset_form is not None:
                action, chosen_values = reset_form.handle_event(
                    event,
                    screen.get_size(),
                )

                if action == "cancel":
                    reset_form = None

                elif action == "apply":
                    chosen_positions, chosen_velocities = chosen_values

                    positions = wp.array(
                        chosen_positions,
                        dtype=wp.vec3,
                        device=device,
                    )
                    velocities = wp.array(
                        chosen_velocities,
                        dtype=wp.vec3,
                        device=device,
                    )

                    simulation_time = 0.0
                    slider_value = dt_to_slider(DEFAULT_DT)
                    dragging_slider = False

                    camera_x = 0.0
                    camera_y = 0.0
                    camera_view = MIN_VIEW

                    for trail in trails:
                        trail.clear()

                    current_positions = chosen_positions.copy()
                    update_accelerations()
                    reset_form = None

                continue

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mouse_x, mouse_y = event.pos

                    if reset_button.collidepoint(event.pos):
                        dragging_slider = False
                        reset_form = ResetForm(
                            default_positions,
                            default_velocities,
                            font,
                            small_font,
                        )

                    elif velocity_button.collidepoint(event.pos):
                        show_velocities = not show_velocities

                    elif (
                        slider_x <= mouse_x <= slider_x + slider_width
                        and abs(mouse_y - slider_y) <= 20
                    ):
                        dragging_slider = True
                        slider_value = (mouse_x - slider_x) / slider_width

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging_slider = False

            elif event.type == pygame.MOUSEMOTION:
                if dragging_slider:
                    slider_value = (event.pos[0] - slider_x) / slider_width

        if not running:
            break

        slider_value = max(0.0, min(1.0, slider_value))
        current_dt = slider_to_dt(slider_value)

        # -----------------------------------------------------------
        # Physics: paused while the reset form is open
        # -----------------------------------------------------------

        if reset_form is None:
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
                    inputs=[
                        velocities,
                        accelerations,
                        current_dt,
                    ],
                    device=device,
                )

                simulation_time += current_dt

            current_positions = positions.numpy()

            for i in range(3):
                trails[i].append(
                    (
                        float(current_positions[i, 0]),
                        float(current_positions[i, 1]),
                    )
                )

            frame_seconds = min(
                max(clock.get_time() / 1000.0, 0.001),
                0.1,
            )

            camera_x, camera_y, camera_view = update_camera(
                current_positions,
                view_rect,
                camera_x,
                camera_y,
                camera_view,
                frame_seconds,
            )

        # -----------------------------------------------------------
        # Draw simulation
        # -----------------------------------------------------------

        screen.fill(BACKGROUND)

        for star_x, star_y, brightness in background_stars:
            x = min(width - 1, int(star_x * width))
            y = min(height - 1, int(star_y * height))

            if x >= 0 and y >= 0:
                screen.set_at(
                    (x, y),
                    (brightness, brightness, brightness),
                )

        screen.set_clip(view_rect)

        for i in range(3):
            trail_color = tuple(
                int(component * 0.6)
                for component in BODY_COLORS[i]
            )

            draw_trail(
                screen,
                trails[i],
                trail_color,
                camera_x,
                camera_y,
                camera_view,
                view_rect,
            )

        for i in range(3):
            point = world_to_screen(
                float(current_positions[i, 0]),
                float(current_positions[i, 1]),
                camera_x,
                camera_y,
                camera_view,
                view_rect,
            )
            draw_body(screen, point, BODY_COLORS[i])

        screen.set_clip(None)

        # -----------------------------------------------------------
        # Draw top controls
        # -----------------------------------------------------------

        pygame.draw.rect(screen, PANEL_COLOR, (0, 0, width, 105))

        label = font.render(
            f"Time step: {current_dt:.6f}",
            True,
            TEXT_COLOR,
        )
        screen.blit(label, (slider_x, 20))

        pygame.draw.line(
            screen,
            (120, 130, 155),
            (slider_x, slider_y),
            (slider_x + slider_width, slider_y),
            4,
        )

        handle_x = int(slider_x + slider_value * slider_width)
        pygame.draw.circle(
            screen,
            (100, 210, 255),
            (handle_x, slider_y),
            9,
        )

        min_label = small_font.render(
            "0.00001",
            True,
            (180, 180, 195),
        )
        max_label = small_font.render(
            "1.0",
            True,
            (180, 180, 195),
        )

        screen.blit(min_label, (slider_x, slider_y + 15))
        screen.blit(
            max_label,
            (
                slider_x + slider_width - max_label.get_width(),
                slider_y + 15,
            ),
        )

        draw_button(
            screen,
            reset_button,
            "Reset",
            font,
            reset_button.collidepoint(pygame.mouse.get_pos()),
        )

        # -----------------------------------------------------------
        # Draw information and bottom controls
        # -----------------------------------------------------------

        draw_scale_bar(screen, view_rect, camera_view, small_font)

        current_velocities = (
            velocities.numpy() if show_velocities else None
        )

        draw_information(
            screen,
            current_positions,
            current_velocities,
            show_velocities,
            small_font,
        )

        velocity_text = (
            "Hide velocities" if show_velocities else "Show velocities"
        )

        draw_button(
            screen,
            velocity_button,
            velocity_text,
            small_font,
            velocity_button.collidepoint(pygame.mouse.get_pos()),
        )

        time_label = small_font.render(
            f"Simulated time: {simulation_time:.2f}",
            True,
            TEXT_COLOR,
        )
        screen.blit(time_label, (25, max(105, height - 80)))

        # Draw the reset form on top of everything else.
        if reset_form is not None:
            reset_form.draw(screen)

        pygame.display.flip()
        clock.tick(FPS_LIMIT)

        pygame.display.set_caption(
            f"Three-Body Dance | {clock.get_fps():.0f} FPS"
        )

    pygame.quit()


if __name__ == "__main__":
    main()