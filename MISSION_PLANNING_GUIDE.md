# Mission Planning Guide

## Edit and run a simulated mission

1. Select **Mission Planning** in the Ground Control Mode selector.
2. Choose a registered Awareness Arena scenario and difficulty.
3. Edit the mission name and waypoint table. Coordinates are local ENU metres:
   East, North, Up.
4. Add or remove rows as needed. A newly added row starts at `(0, 0, 1)` m
   and is an editable default, not a measured position.
5. Select **Start Mission** to run the selected Arena scenario with the edited
   waypoint sequence.

The editor accepts 1 through 32 waypoints and requires three finite numeric
coordinates per row. Mission route planning and obstacle information come
from the selected synthetic Arena scenario and simulated perception. This is
not a validated physical path planner.

## Save and load

Use **Save Mission...** or **Load Mission...** for version 1 JSON files. The
document contains the mission name, registered scenario name, difficulty, and
ENU waypoints. Arena scene geometry, sensor settings, and runtime state are
not embedded; those are re-created from the named scenario.

Loading rejects malformed JSON, unknown fields or schema versions, invalid
numbers, and unavailable scenario names. Errors appear in the system console.

## Mission lifecycle

Pause, resume, cancel, and reset affect the simulator mission manager only.
Changing to Monitoring does not silently terminate an active simulation
mission; its status remains visible and available for pause/cancel. No
waypoint is sent to physical hardware.
