# LAFVIN ESP32 Ultimate Starter Kit Hardware Specification

**ASIN**: B0H6JWLDN5

---

## 1. ESP32 Board and Chip Identification

| Specification | Status | Details |
|---------------|--------|---------|
| Board Type | USER-SUPPLIED | ESP32-WROOM-32 module on DevKitC-style board |
| Chip | USER-SUPPLIED | ESP32-WROOM-32, Dual-core Xtensa LX6, up to 240 MHz |
| Flash | USER-SUPPLIED | 4 MB Flash |
| Wireless | USER-SUPPLIED | 2.4 GHz Wi-Fi, Bluetooth 4.2 |
| USB-to-Serial | UNKNOWN | Either CP2102 or CH340 (check onboard marking) |
| GPIO Header | USER-SUPPLIED | 38-pin GPIO breakout shield, DevKitC-style pinout |

---

## 2. MPU6050 Module Identification

| Specification | Status | Details |
|---------------|--------|---------|
| IMU Present | USER-SUPPLIED | GY-521 breakout with MPU6050 6-axis IMU |
| DMP Capability | USER-SUPPLIED | MPU6050 has onboard DMP, but DMP firmware availability unverified |
| I2C Address | UNKNOWN | Default 0x68 typical, verify physical wiring |
| Library Support | UNKNOWN | ESP32 MPU6050 libraries (e.g., ESP-IDF, Arduino) compatibility unverified |

---

## 3. Available Sensors and Specifications

| Sensor | Status | Specification |
|--------|--------|---------------|
| MPU6050 (IMU) | USER-SUPPLIED | 6-axis accel/gyro on GY-521, I2C, 3.5mA typical |
| HC-SR04 | USER-SUPPLIED | Ultrasonic distance sensor, 5V, GPIO trigger/echo |
| OLED (SSD1306) | USER-SUPPLIED | 0.96-inch OLED display, I2C interface |
| LCD (LCD1602) | USER-SUPPLIED | 16x2 character LCD with I2C backpack |
| Servo (SG90) | USER-SUPPLIED | Micro servo, PWM controlled |
| Stepper (28BYJ-48) | USER-SUPPLIED | 5V stepper with ULN2003 driver |
| Motor Driver (L293D) | USER-SUPPLIED | Dual H-bridge driver or small DC fan |
| Relay (5V) | USER-SUPPLIED | 5V relay module |
| DHT11 | USER-SUPPLIED | Temperature/humidity sensor, GPIO |
| HC-SR501 | USER-SUPPLIED | PIR motion sensor, GPIO |
| FC-51 | USER-SUPPLIED | Sound detection module, GPIO |
| LDR | USER-SUPPLIED | Light dependent resistor, analog |
| Thermistor | USER-SUPPLIED | Temperature sensor, analog |
| Water-level | USER-SUPPLIED | Water level sensor |
| RC522 | USER-SUPPLIED | RFID reader, SPI interface |
| Joystick | USER-SUPPLIED | Analog joystick module |
| IR Receiver | USER-SUPPLIED | HX1838 IR receiver with remote |
| GPS | UNKNOWN | Not listed in kit contents |
| Barometer | UNKNOWN | Not listed in kit contents |

---

## 4. Communication Interfaces and Compatibility

| Interface | Status | Details |
|-----------|--------|---------|
| I2C | USER-SUPPLIED | Available on breakout shield for MPU6050, OLED, LCD, etc. |
| SPI | USER-SUPPLIED | Available for RC522 RFID reader |
| UART | USER-SUPPLIED | Available via USB-to-serial (CP2102/CH340 unknown) |
| GPIO | USER-SUPPLIED | Multiple pins available on breakout shield |
| PWM | USER-SUPPLIED | ledc controller supports up to 16 channels for servos, motors |
| MAVLink Compatibility | UNKNOWN | Requires serial implementation |

---

## 5. Power Requirements and Limitations

| Specification | Status | Details |
|---------------|--------|---------|
| Input Voltage | USER-SUPPLIED | Designed for 5V via DC barrel jack |
| ESP32 Operating Voltage | USER-SUPPLIED | 3.3V regulated on-board |
| Peak Current Draw | UNKNOWN | ESP32: 240mA max; add sensor loads |
| Power Supply Capacity | UNKNOWN | Kit supply may be inadequate under load |

---

## 6. Hardware Details Requiring Physical Verification

| Item | Priority | Verification Method |
|------|----------|---------------------|
| USB-to-Serial chip | HIGH | Check for CP2102 or CH340 marking |
| MPU6050 address | HIGH | I2C scan at address 0x68 |
| DMP firmware availability | HIGH | Verify via GY-521 module |
| Power supply current rating | HIGH | Measure with multimeter under load |
| Actual GPIO pin mapping | HIGH | Physical inspection of breakout shield |

---

## Summary

**Verified**: ESP32-WROOM-32 module, DevKitC-style board, 38-pin breakout shield, MPU6050 and HC-SR04 sensors listed, extensive peripheral modules.

**Unknown**: USB-to-Serial variant, DMP firmware availability, pin assignments, power budget headroom.

**Note**: Kit does NOT include GPS or barometer modules.