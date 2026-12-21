# ESP32 Embedded Architecture Guide

## Overview

This document identifies components that can be reused for ESP32 hardware integration and documents requirements for migrating from simulation to embedded execution.

---

## Existing Code That Can Be Reused

### Sensor Data Models (Copy to ESP32 Firmware)

The following dataclasses define sensor data structures that should be replicated in ESP32 firmware:

```python
# sensors/imu.py - ImuReading dataclass
@dataclass
class ImuReading:
    timestamp: datetime
    accel_m_s2: tuple[float, float, float]  # x, y, z acceleration
    gyro_dps: tuple[float, float, float]    # x, y, z angular rate
    mag_ut: tuple[float, float, float]      # x, y, z magnetic field

# sensors/barometer.py - BarometerReading dataclass
@dataclass
class BarometerReading:
    timestamp: datetime
    pressure_hpa: float    # hectopascals
    altitude_m: float      # meters above sea level
    temperature_c: float   # degrees Celsius

# sensors/gps.py - GpsReading dataclass
@dataclass
class GpsReading:
    timestamp: datetime
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    ground_speed_m_s: float
    satellites: int
    fix_type: str  # "none", "fix2d", "fix3d", "dgps"
```

### Data Serialization Format

```python
# SensorBundle.to_dict() format - JSON IPC structure
{
    "timestamp": "ISO8601 UTC",
    "sim_time_s": float,
    "is_simulated": bool,
    "imu": {"timestamp": "...", "accel_m_s2": [x,y,z], "gyro_dps": [x,y,z], "mag_ut": [x,y,z]},
    "barometer": {"timestamp": "...", "pressure_hpa": float, "altitude_m": float, "temperature_c": float},
    "gps": {...} or None,
    "ultrasonic_distance_cm": float | None,
    "humidity_percent": float,
    "light_level": float
}
```

### Kalman Filter Framework

```python
# ekf_navigation.py - 6-state EKF for position/velocity estimation
class NavigationEkf:
    # State: [x, y, z, vx, vy, vz] in ENU frame
    # Methods: predict(), update_gps_xy(), update_altitude()
```

### Flight Controller Logic

```python
# flight_controller.py - Mode structure
Modes: STABILIZE, ALTITUDE_HOLD, POSITION_HOLD, WAYPOINT, TRAJECTORY
Motor output: 4 floats [0, 1] for x-quad mixing
SAFE_HOLD: outputs zero motors when state invalid
```

---

## Desktop-Only Dependencies (Must Be Replaced)

| Component | Dependency | Replacement Required |
|-----------|------------|---------------------|
| UI Framework | PySide6 (Qt) | ESP32 cannot run Qt |
| Sensor Manager | `sensors/sensor_manager.py` | Must reimplement with hardware drivers |
| Ground Station | pygame joystick | Must use serial MAVLink or custom protocol |
| HCD1 Adapter | JSON IPC subprocess | Must replace with serial protocol |
| Renderer | Pygame/OpenSceneGraph | Must remove or use for logging only |
| Camera Simulation | `sensors/camera.py` | Must integrate real camera driver |

---

## ESP32/MPU6050 Requirements

### Hardware Components

| Component | Required | Notes |
|-----------|----------|-------|
| MCU | ESP32-WROOM-32 | USER-SUPPLIED: Dual-core Xtensa LX6, 4MB Flash |
| IMU | MPU6050 (GY-521) | USER-SUPPLIED: DMP present; firmware availability unverified |
| Barometer | BMP280/BME280 | UNKNOWN: Not listed in kit contents |
| GPS | Ublox NEO-6M+ | UNKNOWN: Not listed in kit contents |
| Ultrasonic | HC-SR04 | USER-SUPPLIED: Included in kit |
| Power | 5V→3.3V regulator | UNKNOWN: Power supply current capacity unverified |

### Communication Protocols

```python
# Required protocols for ESP32 firmware:
I2C:
    - MPU6050: Address 0x68, Accel/Gyro | USER-SUPPLIED: GY-521 module
    - BMP280/BME280: Address 0x76/0x77,Pressure/Temp | UNKNOWN: Not in kit
    - Optional magnetometer (AK09916, QMC5883L) | UNKNOWN: Not in kit

UART:
    - GPS: 9600-115200 baud, NMEA or UBX | UNKNOWN: Ublox NEO-6M not in kit
    - Telemetry: MAVLink or custom JSON to GCS | User-supplied implementation
    - CP2102/CH340 USB-to-Serial | UNKNOWN: Exact variant needs verification

GPIO:
    - HC-SR04: Trigger (output), Echo (input) | USER-SUPPLIED: Included in kit
    - ESCs: PWM outputs via ledc (1kHz-50kHz)
    - Breakout shield pins | UNKNOWN: Pin mapping unverified
```

### Memory Budget Estimate (ESP32-WROOM-32)

*USER-SUPPLIED: ESP32-WROOM-32 with 4MB Flash. Verify RAM allocation at runtime.*

```
Bootloader:      ~128 KB
App firmware:    ~1.5 MB
Heap:            512 KB estimated
Stack:           64 KB
Total:           ~4 MB usable
```

---

## Remaining Unknowns

1. **Motor/ESC Protocol** - HCD1 uses `[motor1, motor2, motor3, motor4]` with values in [0, 1], but real ESCs need:
   - PWM range (typically 1000-2000 μs)
   - Minimum arm/disarm sequences
   - Failsafe timeout behavior

2. **Sensor Calibration** - Simulation uses fixed noise parameters. Hardware needs:
   - IMU bias calibration (accel/gyro)
   - MPU6050 DMP calibration
   - Barometer sea level pressure offset
   - GPS coordinate system initialization

3. **Altitude Reference** - `sensor_fusion.py` blends altitude from:
   - Barometer (relative, needs offset; BMP280/BME280 not in kit)
   - GPS (absolute, noisy; Ublox NEO-6M not in kit)
   - Need to define which is primary

4. **Communication Latency** - JSON IPC is blocking. Serial protocol needs:
   - Message framing (length-prefixed or delimiter)
   - Timeout/retry logic
   - Heartbeat for link monitoring

5. **Power Management** - No power optimization in simulation
   - Deep sleep modes?
   - Sensor power cycling?
   - Battery voltage monitoring?

6. **Altitude Source** - Barometer not in kit; altitude estimation unavailable without additional sensor.

7. **Safety Thresholds** - `FlightController.SAFE_HOLD` outputs zero motors, but hardware needs:
   - Pre-arm checks
   - Failsafe altitude hold
   - Return-to-home trigger conditions

---

## Architecture Migration Path

```
┌─────────────────┐     ┌──────────────────────┐
│  Current HCD1   │     │   ESP32 Firmware     │
│  (Windows PC)   │     │   (Flight Controller)│
├─────────────────┤     ├──────────────────────┤
│ PySide6 UI      │     │ (none - use external │
│                 │     │   GCS like QGroundControl)│
│ Simulation      │     │                      │
│ Engine          │     │ ✓ Sensor drivers     │
│                 │     │ ✓ EKF (port)         │
│ hcd1_adapter.py │───→ │ ○ Serial protocol    │
│ (JSON IPC)      │     │                      │
│                 │     │ ✓ Motor mixing       │
│ sensor_manager  │────▶│ ○ Hardware read      │
│ (simulation)    │     │                       │
└─────────────────┘     └──────────────────────┘
```

---

## Immediate Next Steps

1. **Implement ESP32 sensor drivers** - Start with MPU6050 (GY-521) via I2C, HC-SR04 via GPIO
2. **Port EKF** - Translate `ekf_navigation.py` to Arduino/C++ or use ESP-IDF Kalman
3. **Replace hcd1_adapter** - Add serial protocol handler
4. **Add failsafe logic** - Implement proper safety states
5. **Create hardware test harness** - Validate sensor reads before flight tests

---

## Hardware Compatibility Verification

### Verified Facts
1. **Kit Contents**: LAFVIN ESP32 Ultimate Starter Kit (ASIN B0H6JWLDN5) includes ESP32-WROOM-32 module, GY-521 MPU6050, HC-SR04 ultrasonic
2. **MPU6050 Presence**: Sensor module included in kit
3. **Data Models Reuseable**: ImuReading, BarometerReading, GpsReading dataclasses directly map to sensor I2C/UART registers
4. **JSON Format Compatible**: ESP32 can emit same JSON structure for sensor fusion reuse
5. **EKF Algorithm Portable**: 6-state Kalman filter math is language-agnostic

### Unresolved Questions
1. **USB-to-Serial Chip**: CP2102 vs CH340 variant unconfirmed.
2. **MPU6050 DMP Firmware**: Present on chip but library compatibility unverified.
3. **Pin Mapping**: Breakout shield pin assignments require physical inspection.
4. **Power Supply Capacity**: Current rating under load unknown.
5. **Motor Driver Selection**: L293D or DC fan - configuration unconfirmed.

### Prioritized Next Steps
1. **Verify USB-to-Serial chip** - Check CP2102 vs CH340 marking on board
2. **Test I2C communication** - Confirm MPU6050 address 0x68 with GY-521 module
3. **Verify HC-SR04 connection** - Confirm ultrasonic sensor wiring
4. **Check DMP firmware** - Verify MPU6050 DMP availability and library compatibility
5. **Map GPIO pins** - Cross-reference breakout shield pinout with required interfaces
6. **Measure power supply** - Confirm 5V supply can handle ESP32 + sensors current draw