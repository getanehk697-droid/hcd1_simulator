# HCD1 Ground Control Guide

## Launch

From the project directory:

```powershell
Set-Location .\hcd1_simulator
python -m pip install -r requirements.txt
python main.py
```

Or run `.\launch_simulator.bat` from the simulator folder. The application is
a Windows desktop simulation; it does not connect to an aircraft.

## Operating modes

Use the **Ground Control Mode** selector above the dashboard:

- **Manual**: exposes the simulated Free Flight and Direct Motor controls.
  Keyboard and game-controller commands affect only the simulator.
- **Monitoring**: opens Vision / Awareness and prevents new manual or flight
  mode commands. An already-running simulation or mission can continue to be
  observed and paused/cancelled through its controls.
- **Mission Planning**: opens the Arena scenario and editable waypoint
  controls. Missions run in the simulator only.

Switching away from Manual clears momentary input. Switching away from
Free Flight or Direct Motor returns the simulator to Demo mode. The hardware
banner remains `HARDWARE: DISCONNECTED | SIMULATION ONLY`.

## Main views

- **Manual Flight**: configure keyboard keys and optional game-controller
  axes; start Free Flight or adjust the simulated motor setpoints.
- **Vision / Awareness**: view generated synthetic camera frames, perception
  estimates, and mapping. An explicitly selected local webcam is a separate
  preview and is not used by awareness.
- **Navigation** and **Telemetry**: inspect simulator state and synthetic
  sensor readings.
- **Mission**: inspect Arena scenario status and decision history. Choose
  **Mission Planning** to edit scenario, difficulty, and waypoints.

No application view is an operator interface for physical flight. Simulated
attitude, GPS, depth, camera, sensor values, and mission results do not
establish real-world performance or safety.

## Validation

From `hcd1_simulator`:

```powershell
python -m pytest -q -p no:cacheprovider
python benchmarks\awareness_benchmark.py
```

The tests and benchmark use synthetic data. See
[Ground Control test report](GROUND_CONTROL_TEST_REPORT.md) for the recorded
validation run and limitations.
