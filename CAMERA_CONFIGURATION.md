# Camera Configuration

## Default simulated camera

The Vision / Awareness view starts with the simulator-generated camera feed.
Synthetic frames may be processed by the simulator's awareness pipeline and
display simulated detections. No physical camera is opened at application
startup.

## Optional local preview

The application enumerates Windows camera devices using PySide6 Qt
Multimedia. Enumeration does not open a device. To preview one:

1. Open **Vision / Awareness**.
2. Select a `Local camera: ... [PREVIEW ONLY]` entry.
3. Click **Use Selected Source**.

The status reports initialization, connection/error state, frame timestamp,
resolution, and measured preview frame rate when frames arrive. Select
**Simulated camera [SIM]** and apply it to stop local capture and return the
display to the simulator feed.

Local preview frames are not passed to object detection, mapping, tracking,
navigation, or mission planning. While a local preview is displayed, the
dashboard explicitly states that awareness still uses the simulated feed.
Therefore local webcam imagery must not be interpreted as a live awareness
estimate.

## Hardware status

Camera devices discovered on this development computer are not proof of
camera access or successful capture. No camera is opened automatically; local
capture occurs only after explicit user selection. This adapter does not
provide depth, calibrated intrinsics, hardware synchronization, or an ESP32
camera interface.
