# HCD1 Flight Simulator

A standalone Windows desktop flight simulator for **HYPERCON HCD1** built with Python 3.12 and PySide6.

It supports **Demo Mode**, **HCD1 Assisted Mode**, and **HCD1 Autonomous Simulation Mode**, where HCD1's own `SensorSystem -> SensorFusion -> NavigationEstimator -> FlightController` pipeline drives the simulated quadcopter in a closed feedback loop.

> **Disclaimer**: Software simulation only. Not flight-ready control software; never connect to physical motors or hardware.

## Closed-Loop Architecture

```
Simulated Drone Physics (QuadcopterPhysics + Environment)
        ↓
Simulated Sensors (IMU, Barometer, GPS, Ultrasonic, Temp/Hum/Light) [SIM]
        ↓
HCD1 Adapter (JSON IPC over isolated Python subprocess)
        ↓
HCD1 SensorSystem → SensorFusion → NavigationEstimator → FlightController
        ↓
Validated Motor Commands [0.0..1.0] (FR, RL, FL, RR) [SIMULATED]
        ↓
Simulator Physics Engine → Repeat
```

## Simulation Modes

- **Demo Mode**: Built-in simulator autopilot controls the 3D drone.
- **HCD1 Assisted Mode**: HCD1 receives live sensors and produces navigation & control outputs for comparison, while the simulator retains motion control.
- **HCD1 Autonomous Mode**: HCD1's `FlightController` directly drives the simulated motors (`stabilize`, `altitude_hold`, `position_hold`, `waypoint`, `trajectory`). On communication failure or invalid outputs, the simulator zeroes all simulated motors and never silently falls back to the demo autopilot.
- **Simulator Autonomous Mode**: The simulator mission manager follows Awareness Arena waypoints using the simulated navigation estimate and camera-derived obstacle detections. This mode is a test harness, not a validated aircraft autonomy stack.
- **Free Flight**: Hold W/S for pitch, A/D for roll, Q/E for yaw, and Space/Shift to change collective throttle. Click the 3D viewport to focus keyboard controls. This applies a basic normalized motor mixer directly to simulated physics; it does not stabilize or control a real aircraft.
- **Direct Motor**: Set each of the four normalized simulated motor commands independently in the Manual Flight tab. These are desktop simulation inputs only.

## Ground Control Station

The top **Ground Control Mode** selector switches between **Manual**,
**Monitoring**, and **Mission Planning**. Manual enables simulation-only input
and flight-mode controls; Monitoring focuses the Vision / Awareness view and
disables new manual/flight-mode inputs; Mission Planning enables the Arena
scenario and waypoint editor. An already-running simulation or mission remains
visible while changing views. Leaving Manual clears momentary flight inputs;
leaving Free Flight/Direct Motor also returns the simulator to Demo mode.
The status banner always reports `HARDWARE: DISCONNECTED | SIMULATION ONLY`.

The Manual Flight tab includes editable keyboard bindings and optional SDL
controller selection, per-axis mapping, inversion, deadzone, and a neutral-axis
calibration action. Controller data is sampled only while the application is
active and only drives the simulator's Free Flight input path. On Windows,
`pygame-ce` is installed from the simulator requirements. No controller is
assumed to be connected.

The Vision / Awareness tab defaults to the generated simulated camera. Local
webcams are enumerated but remain unopened until explicitly selected and
applied. A local camera is preview-only: the awareness pipeline and object
table continue to use simulated camera observations, not the webcam frames.
Resolution, frame rate, timestamps, and camera errors are shown in the preview
status.

Mission Planning lets the user edit up to 32 local ENU waypoints (East, North,
Up in metres), select a registered Arena scenario, and save/load versioned
JSON mission files. The file preserves the scenario name, difficulty, mission
name, and waypoint list; Arena scene objects remain supplied by the selected
scenario. Mission execution remains simulation-only and is not a validated
flight plan.

See [Ground Control guide](GROUND_CONTROL_GUIDE.md),
[controller configuration](CONTROLLER_CONFIGURATION.md),
[camera configuration](CAMERA_CONFIGURATION.md),
[telemetry architecture](TELEMETRY_ARCHITECTURE.md),
[mission planning guide](MISSION_PLANNING_GUIDE.md), and
[hardware interface status](HARDWARE_INTERFACE_GUIDE.md).

## Awareness Arena

The Mission tab provides deterministic environments including empty space, stationary and moving obstacles, moving-drone/static-object and stationary-drone/moving-object cases, crossing trajectories, partial occlusion, enter/leave-view motion, narrow passages, reduced visibility, camera/GPS interruptions, intermittent frame/object/depth dropouts, noisy observations, multiple viewpoints, and targets at varied ranges, sizes, and yaw orientations. Dropout and noise scenarios use configurable seeds and reset to repeatable sequences. Mission startup samples a simulated local coordinate without letting a pre-existing GPS-outage toggle block the launch; the selected scenario's outage settings are then applied. This is only an initialization workaround, not GPS-independent localization: a mission may still hold while navigation inputs are unavailable. Choose **Custom (Arena)** in the Flight Pattern selector to launch the scenario and difficulty currently selected in the Mission tab. Changing the selector back to a standard pattern cancels the active Arena mission and returns to Demo mode; changing target altitude while Custom is selected does not restart the mission. Moving scene objects return to their initial positions on reset.

The awareness pipeline receives only the rendered camera image, an optional synthetic depth array, and pose estimates derived from simulated GPS, accelerometer, and magnetometer readings. The simulator renderer may generate synthetic depth from its scene, but it does not attach object labels or ground-truth coordinates to the perception input. Ground-truth boxes and scene state are used separately by benchmark/scoring code; they are not inputs to detection, tracking, map updates, or route planning.

`vision.camera_input` validates timezone-aware timestamps, image shape, depth shape/range, and simulation provenance. `vision.awareness` performs detection, associates image-space tracks, estimates 3D points from synthetic depth when pose inputs are available, and updates `vision.spatial_map`. The map is sparse: unrepresented voxels are **UNKNOWN**; only accepted range rays create **OBSERVED_FREE** cells along the ray and **OCCUPIED** cells at a return. A missing detection never clears occupied evidence or turns unknown space into free space. Low-confidence pose/range rays are rejected by a confidence threshold, leaving the map unknown rather than creating unsupported occupancy. This is expected under the default GPS noise: its estimated position uncertainty exceeds the 0.5 m voxel scale, and the perception-only benchmark does not apply a localization filter. The 3D viewport displays the aircraft at simulator state. Sensor-derived pose estimates remain available to the estimator, mission logic, and telemetry, but are not drawn as a second aircraft marker. Tracked-object records remain available in the Vision / Awareness dashboard and spatial-map data; colored object markers are not drawn in the viewport. Arena scene obstacle ground truth is not drawn as an awareness overlay. Persistent object records include first/last observation times, observation/miss counts, movement estimates, identity-confidence heuristics, position uncertainty where available, and the latest supported projected-dimension estimate.

Dimension output is limited to estimated **camera-projected width and height** when the detection is in-frame and its depth samples are consistent with one rendered surface. These values are extents in the camera plane, not intrinsic object dimensions; the renderer assigns center-forward depth to object pixels, so object depth/thickness remains unknown. Clipped, merged, or depth-inconsistent detections do not receive projected dimensions. The benchmark scores projected extents against independently generated synthetic bounding boxes, not against physical measurements. Monocular fallback range is still labeled `monocular_assumed_height` and depends on a configurable assumed height; it is not a measured object dimension. Existing mission replanning receives a coarse cylindrical **planning envelope** for a confirmed detection; the envelope is explicitly marked `is_assumed_envelope` and its radius/height are not object dimensions or validated clearances. Simulated GPS, attitude, camera/depth noise, and the simulator's internal position controller are approximations, not verified sensor or flight models. If usable pose/uncertainty is unavailable, world-coordinate cells remain unknown.

The Mission tab's **Validate Selected Scenario** button runs a deterministic synthetic evaluation and displays position error, projected-width error, detection F1, and map coverage. The evaluation uses scene truth only after the awareness update. Results are per-scenario and should not be interpreted as physical-system performance.

Mission routes are planned from waypoint geometry and persistent perception estimates. A route is rejected if the requested waypoint itself violates the obstacle clearance; mission targets inside a detected obstacle's safety margin are not treated as reachable. Paused, interrupted, cancelled, failed, and completed simulator-autonomous missions hold the current simulated position.

The route planner's geometric clearance is not a guarantee of dynamic collision avoidance. The simulated HCD1 position controller can overshoot or oscillate, including after a waypoint route is complete; that behavior is under investigation and must not be interpreted as safe physical flight behavior.

## JSON IPC Interface

- `init`: Initializes HCD1 modules (`config`, `sensors`, `sensor_fusion`, `navigation`, `sensor_logging`, `flight_controller`).
- `step`: Sends `{sensors, flight_control_enabled, setpoint, dt_s}` and returns `{has_valid_sensor_data, estimates, channel_statuses, motor_commands, controller_status, flight_mode, command_timestamp, desired_*, actual_*}`.
- `reset` / `shutdown`: Resets HCD1 estimators/controller or cleanly exits the subprocess.
- This newline-delimited JSON channel is between the Windows simulator and an isolated desktop Python process. It is not an ESP32 transport.

## Future ESP32 Sensor Protocol (Design Only)

The root `communication.py` defines a transport-independent, versioned JSON message schema and a deterministic in-memory transport. A future serial or network transport can carry one UTF-8 JSON object per line (LF terminated); no physical transport or ESP32 firmware is implemented.

The v1.0 envelope contains `protocol_version`, `message_id`, `message_type` (`sensor_data`, `status`, or `error`), timezone-aware ISO-8601 `sent_at`, `connection_status`, and `source`. A sensor sample contains `sensor_id`, `sensor_type`, its own timestamp, scalar/vector `value` (or null for missing), `unit`, and `reading_status`. Error messages use explicit `error_code` and `error_message`. Decoding rejects unknown protocol versions, missing/unexpected fields, invalid units/statuses, malformed timestamps, non-finite numbers, and invalid vector shapes. Message IDs and protocol version provide message/protocol identification; firmware version negotiation is not yet part of the schema.

The schema and simulated transport are tested with valid, malformed, incomplete, unsupported-version, non-finite, and recovery cases. Before hardware integration, define the actual ESP32 framing/transport, device and firmware identity, timeout/reconnect policy, and any checksum or authentication requirements; then test those against the selected board and verified sensor inventory.

## Calibration

The root `calibration.py` stores versioned, sensor-identified profiles with user-provided units, timestamps, and finite parameters. It validates and loads/saves metadata but does not apply calibration corrections. No calibration values are assumed or represented as physically measured.

## Installation & Launch

From the HYPERCON repository root:

```powershell
Set-Location .\hcd1_simulator
python -m pip install -r requirements.txt
python main.py
```

The simulator requirements include `PySide6`, `numpy`, `pytest`, and
`pygame-ce` (the latter provides optional SDL controller support). Local camera
preview uses PySide6 Qt Multimedia; no extra camera package is required.

If the terminal is already in `hcd1_simulator`, do not run `cd hcd1_simulator` again. Run:

```powershell
python main.py
```

Or run `.\launch_simulator.bat` from the simulator folder. The batch launcher changes to its own folder, so it can also be started directly from the repository root as `.\hcd1_simulator\launch_simulator.bat`.

## Running Tests

```powershell
pytest hcd1_simulator\tests -v
```

Phase-specific tests include vision tracking, GPS outages, mission replanning, Awareness Arena loading, sensor-only awareness inputs, and route-target progression. Performance tests report measured vision/estimator metrics when run with `-s`. Run the repeatable awareness benchmark from the simulator folder with:

```powershell
python benchmarks\awareness_benchmark.py
```

It reports nominal-noise and ideal-zero-noise synthetic cases, plus per-scenario measurements for every registered Arena course. Metrics include position and distance error, camera-projected width/height error where measurable, detection precision/recall/F1, track identity consistency and recovery, map coverage/classification, processing latency, and Python peak allocations. The ideal case still passes simulated sensor readings rather than scene truth into awareness. Ground truth is used only by the benchmark evaluator. The default 0.5 m voxel map intentionally rejects low-confidence rays; nominal GPS noise may therefore leave occupancy UNKNOWN. The ideal case is an upper-bound software check, not real-world performance. Results are machine- and run-dependent and do not establish physical-system performance or flight safety.
