"""Game-controller discovery and simulation-only input mapping."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol


@dataclass(frozen=True)
class ControllerDevice:
    """A discovered SDL game controller; device IDs are runtime-only."""

    instance_id: int
    name: str
    axis_count: int
    button_count: int


@dataclass(frozen=True)
class ControllerSnapshot:
    """One timestamped controller poll, including all reported axes/buttons."""

    connected: bool
    name: str | None
    axes: tuple[float, ...]
    buttons: tuple[bool, ...]
    timestamp: datetime
    error: str | None = None


class ControllerBackend(Protocol):
    """Controller backend contract; implementations never command hardware."""

    def list_devices(self) -> tuple[ControllerDevice, ...]: ...

    def select_device(self, instance_id: int | None) -> None: ...

    def poll(self) -> ControllerSnapshot: ...

    def close(self) -> None: ...


class PygameControllerBackend:
    """Hot-pluggable SDL joystick reader using pygame's joystick subsystem."""

    def __init__(self) -> None:
        try:
            import pygame
        except ImportError as error:
            raise RuntimeError(
                "Controller support requires the simulator's pygame dependency."
            ) from error
        self._pygame = pygame
        self._selected_instance_id: int | None = None
        self._selected_index: int | None = None
        self._selected_joystick: object | None = None
        try:
            pygame.joystick.init()
        except pygame.error as error:
            raise RuntimeError(f"Could not initialize controller support: {error}") from error

    def list_devices(self) -> tuple[ControllerDevice, ...]:
        """Return currently attached joysticks and their actual control counts."""
        pygame = self._pygame
        try:
            pygame.joystick.init()
        except pygame.error as error:
            raise RuntimeError(f"Could not enumerate controllers: {error}") from error
        devices: list[ControllerDevice] = []
        for index in range(pygame.joystick.get_count()):
            try:
                joystick = pygame.joystick.Joystick(index)
                if not joystick.get_init():
                    joystick.init()
                devices.append(
                    ControllerDevice(
                        instance_id=int(joystick.get_instance_id()),
                        name=str(joystick.get_name()),
                        axis_count=int(joystick.get_numaxes()),
                        button_count=int(joystick.get_numbuttons()),
                    )
                )
            except (pygame.error, IndexError) as error:
                if self._selected_index == index:
                    self._drop_selection()
                continue
        if self._selected_instance_id is not None and not any(
            device.instance_id == self._selected_instance_id for device in devices
        ):
            self._drop_selection()
        return tuple(devices)

    def select_device(self, instance_id: int | None) -> None:
        """Select one discovered controller, or disconnect selection with None."""
        if instance_id is None:
            self._drop_selection()
            return
        devices = self.list_devices()
        selected = next(
            (device for device in devices if device.instance_id == instance_id),
            None,
        )
        if selected is None:
            self._drop_selection()
            return
        selected_index: int | None = None
        for index in range(self._pygame.joystick.get_count()):
            try:
                candidate = self._pygame.joystick.Joystick(index)
                if int(candidate.get_instance_id()) == instance_id:
                    selected_index = index
                    break
            except (self._pygame.error, IndexError):
                continue
        if selected_index is None:
            self._drop_selection()
            return
        self._drop_selection()
        joystick = self._pygame.joystick.Joystick(selected_index)
        if not joystick.get_init():
            joystick.init()
        self._selected_instance_id = instance_id
        self._selected_index = selected_index
        self._selected_joystick = joystick

    def poll(self) -> ControllerSnapshot:
        """Read current axes/buttons; disconnection returns an explicit empty frame."""
        now = datetime.now(timezone.utc)
        try:
            devices = self.list_devices()
            if self._selected_instance_id is None:
                return ControllerSnapshot(False, None, (), (), now)
            device = next(
                (
                    candidate
                    for candidate in devices
                    if candidate.instance_id == self._selected_instance_id
                ),
                None,
            )
            joystick = self._selected_joystick
            if device is None or joystick is None:
                self._drop_selection()
                return ControllerSnapshot(False, None, (), (), now)
            if self._pygame.display.get_init():
                self._pygame.event.pump()
            axes = tuple(
                _finite_axis(float(joystick.get_axis(index)))
                for index in range(device.axis_count)
            )
            buttons = tuple(
                bool(joystick.get_button(index))
                for index in range(device.button_count)
            )
            return ControllerSnapshot(True, device.name, axes, buttons, now)
        except (
            self._pygame.error,
            IndexError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            self._drop_selection()
            return ControllerSnapshot(
                False,
                None,
                (),
                (),
                now,
                error=f"Controller disconnected or unreadable: {error}",
            )

    def close(self) -> None:
        """Release the selected device and joystick subsystem."""
        self._drop_selection()
        self._pygame.joystick.quit()

    def _drop_selection(self) -> None:
        joystick = self._selected_joystick
        if joystick is not None:
            try:
                if joystick.get_init():
                    joystick.quit()
            except self._pygame.error:
                pass
        self._selected_instance_id = None
        self._selected_index = None
        self._selected_joystick = None


@dataclass(frozen=True)
class ControllerMapping:
    """User-selected axis bindings and dead zone; no device layout is assumed."""

    roll_axis: int | None = None
    pitch_axis: int | None = None
    yaw_axis: int | None = None
    throttle_axis: int | None = None
    deadzone: float = 0.12
    invert_roll: bool = False
    invert_pitch: bool = True
    invert_yaw: bool = False
    invert_throttle: bool = False

    def __post_init__(self) -> None:
        axes = (
            self.roll_axis,
            self.pitch_axis,
            self.yaw_axis,
            self.throttle_axis,
        )
        if any(
            axis is not None
            and (not isinstance(axis, int) or isinstance(axis, bool) or axis < 0)
            for axis in axes
        ):
            raise ValueError("Mapped controller axes must be non-negative integers.")
        selected = [axis for axis in axes if axis is not None]
        if len(set(selected)) != len(selected):
            raise ValueError("Each controller axis may be assigned only once.")
        if (
            not isinstance(self.deadzone, (int, float))
            or isinstance(self.deadzone, bool)
            or not math.isfinite(self.deadzone)
            or not 0.0 <= self.deadzone < 1.0
        ):
            raise ValueError("Controller deadzone must be finite and in [0, 1).")


def map_controller_inputs(
    snapshot: ControllerSnapshot,
    mapping: ControllerMapping,
    neutral_offsets: tuple[float, ...] = (),
) -> tuple[float, float, float, float]:
    """Convert selected analog axes to bounded simulated roll/pitch/yaw/throttle."""
    if not snapshot.connected:
        return (0.0, 0.0, 0.0, 0.0)

    axes = snapshot.axes
    bindings = (
        (mapping.roll_axis, mapping.invert_roll),
        (mapping.pitch_axis, mapping.invert_pitch),
        (mapping.yaw_axis, mapping.invert_yaw),
        (mapping.throttle_axis, mapping.invert_throttle),
    )
    values: list[float] = []
    for axis_index, inverted in bindings:
        if axis_index is None:
            values.append(0.0)
            continue
        if axis_index >= len(axes):
            values.append(0.0)
            continue
        offset = neutral_offsets[axis_index] if axis_index < len(neutral_offsets) else 0.0
        value = apply_deadzone(axes[axis_index] - offset, mapping.deadzone)
        values.append(-value if inverted else value)
    return (values[0], values[1], values[2], values[3])


def apply_deadzone(value: float, deadzone: float) -> float:
    """Clamp and rescale a normalized analog value outside its configured deadzone."""
    if not math.isfinite(value) or not math.isfinite(deadzone):
        raise ValueError("Analog values and deadzone must be finite.")
    if not 0.0 <= deadzone < 1.0:
        raise ValueError("deadzone must be in [0, 1).")
    clamped = max(-1.0, min(1.0, value))
    magnitude = abs(clamped)
    if magnitude <= deadzone:
        return 0.0
    return math.copysign((magnitude - deadzone) / (1.0 - deadzone), clamped)


def _finite_axis(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Controller returned a non-finite axis value.")
    return max(-1.0, min(1.0, value))
