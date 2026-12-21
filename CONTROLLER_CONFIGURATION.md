# Controller Configuration

Game controllers are optional desktop input devices. The simulator uses
`pygame-ce`/SDL for device discovery and polling; it never sends commands to
physical drone motors.

## Select and map a controller

1. Select **Manual** in the Ground Control Mode selector.
2. Open **Manual Flight** and choose a discovered controller.
3. Use **Connect / Reconnect** if the controller was unplugged or stopped
   responding.
4. Assign unique controller axes to Roll, Pitch, Yaw, and/or Throttle. The
   simulator does not assume a controller-specific axis layout.
5. Set the deadzone (default `0.12`) and use the Invert controls to match
   stick direction.
6. To offset a controller with a non-zero resting value, hold its controls at
   the intended neutral position and select **Set Current Axes as Neutral**.
   The captured offsets apply until a different device is selected or the
   application closes.

The mapping applies a deadzone and rescales values outside it to `[-1, 1]`.
Only configured axes contribute. Missing, disconnected, or unreadable
controller input contributes zero. The live status shows the received axes
and pressed button indices; buttons are informational and are not mapped to
flight actions.

## Keyboard input

Each Manual Flight action has a configurable key. Bindings must be unique.
Keyboard controls require the 3D viewport to have focus. Application
deactivation, viewport focus loss, leaving Manual mode, and stopping the
simulation clear momentary keyboard input.

Controller input is polled only while the application is active and the
simulator is in Free Flight. Leaving Manual mode or Free Flight clears the
simulated command inputs. A controller disconnect does not imply aircraft
disconnection because no aircraft connection exists.

## Limits

The current calibration captures one neutral offset; it does not measure
minimum/maximum travel, remove nonlinearities, identify a physical
controller, or validate flight behavior. Controller hardware has not been
verified as part of this software test run.
