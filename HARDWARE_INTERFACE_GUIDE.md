# Hardware Interface Status

## Current state

The Ground Control Station is software-only. Its persistent status banner is
`HARDWARE: DISCONNECTED | SIMULATION ONLY`. No drone telemetry transport,
ESP32 firmware, physical motor interface, or camera-to-perception connection
is implemented here.

`pygame-ce` reads a local desktop game controller. It does not communicate
with the drone. The Qt Multimedia camera adapter reads a local camera only
for an explicitly requested preview; it does not provide perception input,
depth, or flight control. Neither device indicates that HCD1 hardware is
connected.

## Before physical integration

Physical integration remains blocked on verification of the exact ESP32 board
revision and sensor inventory, pin assignments, electrical levels, power
requirements, transport/framing, firmware identity, timeouts, failure
handling, and safe hardware test procedures. Do not treat simulator units,
coordinates, sensor ranges, calibration offsets, or control response as
hardware specifications.

When hardware work is authorized and the parts are verified, implement
separate typed telemetry and actuator interfaces with explicit connection
state. Keep physical outputs disabled by default, require independent
hardware-in-the-loop tests, and preserve the simulator as a distinct backend.
