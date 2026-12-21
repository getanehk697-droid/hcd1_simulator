"""6-DOF rigid-body quadcopter physics engine with motor lag, drag, and demo autopilot."""

from __future__ import annotations

import math
from dataclasses import dataclass

from simulator.drone_model import BatteryState, DroneParameters, DroneState
from simulator.environment import Environment, EnvironmentSample


def rotation_matrix_body_to_world(roll: float, pitch: float, yaw: float) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Compute ZYX Euler rotation matrix mapping body frame (+X fwd, +Y left, +Z up) to ENU."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def mat_vec_mul(
    m: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Multiply a 3x3 matrix by a 3-vector."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_t_vec_mul(
    m: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Multiply the transpose of a 3x3 matrix by a 3-vector (world -> body)."""
    return (
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class DemoFlightTarget:
    """Target setpoint for the built-in demonstration autopilot."""

    mode: str = "orbit"  # "idle", "hover", "orbit", "figure8", "position"
    target_altitude_m: float = 2.0
    orbit_radius_m: float = 3.0
    orbit_speed_rad_s: float = 0.45
    hover_position_enu_m: tuple[float, float] | None = None
    pattern_center_enu_m: tuple[float, float] | None = None
    target_position_enu_m: tuple[float, float, float] | None = None


class QuadcopterPhysics:
    """Modular 6-DOF quadcopter physics model (development simulation, not flight-validated)."""

    _MANUAL_AXIS_AUTHORITY = 0.2

    def __init__(
        self,
        params: DroneParameters | None = None,
        environment: Environment | None = None,
    ) -> None:
        self.params = params or DroneParameters()
        self.environment = environment or Environment()
        self.state = DroneState()
        self.demo_target = DemoFlightTarget()

    def reset(self) -> DroneState:
        """Reset drone to landed rest state at origin."""
        self.environment.reset()
        self.state = DroneState(
            battery=BatteryState(
                voltage_v=12.6,
                current_a=0.5,
                remaining_mah=self.params.battery_capacity_mah,
                remaining_percent=100.0,
            )
        )
        return self.state

    def compute_demo_motor_commands(self, target: DemoFlightTarget | None = None) -> tuple[float, float, float, float]:
        """Compute normalized [0..1] motor commands for demonstration flight modes."""
        tgt = target or self.demo_target
        if tgt.mode == "idle":
            return (0.0, 0.0, 0.0, 0.0)

        t = self.state.sim_time_s
        px, py, pz = self.state.position_enu_m
        vx, vy, vz = self.state.velocity_enu_m_s
        roll, pitch, yaw = self.state.orientation_rpy_rad
        p, q, r = self.state.angular_velocity_body_rad_s

        # Desired world position & velocity
        if tgt.mode == "hover":
            anchor = tgt.hover_position_enu_m or tgt.pattern_center_enu_m or (0.0, 0.0)
            des_x, des_y, des_z = anchor[0], anchor[1], tgt.target_altitude_m
            des_vx, des_vy, des_vz = 0.0, 0.0, 0.0
            des_yaw = 0.0
        elif tgt.mode == "position":
            target = tgt.target_position_enu_m
            if target is None:
                des_x, des_y, des_z = px, py, tgt.target_altitude_m
            else:
                des_x, des_y, des_z = target
            des_vx, des_vy, des_vz = 0.0, 0.0, 0.0
            des_yaw = 0.0
        elif tgt.mode == "figure8":
            w = tgt.orbit_speed_rad_s
            rad = tgt.orbit_radius_m
            center_x, center_y = tgt.pattern_center_enu_m or (0.0, 0.0)
            des_x = center_x + rad * math.sin(w * t)
            des_y = center_y + 0.5 * rad * math.sin(2.0 * w * t)
            des_z = tgt.target_altitude_m + 0.35 * math.sin(0.5 * w * t)
            des_vx = rad * w * math.cos(w * t)
            des_vy = rad * w * math.cos(2.0 * w * t)
            des_vz = 0.35 * 0.5 * w * math.cos(0.5 * w * t)
            des_yaw = math.atan2(des_vy, des_vx) if (abs(des_vx) + abs(des_vy)) > 0.05 else 0.0
        else:  # "orbit"
            w = tgt.orbit_speed_rad_s
            rad = tgt.orbit_radius_m
            center_x, center_y = tgt.pattern_center_enu_m or (0.0, 0.0)
            des_x = center_x + rad * math.cos(w * t)
            des_y = center_y + rad * math.sin(w * t)
            des_z = tgt.target_altitude_m + 0.25 * math.sin(0.6 * w * t)
            des_vx = -rad * w * math.sin(w * t)
            des_vy = rad * w * math.cos(w * t)
            des_vz = 0.25 * 0.6 * w * math.cos(0.6 * w * t)
            des_yaw = (w * t + math.pi / 2.0)

        # Position PD -> desired world horizontal acceleration
        ax_des = 1.6 * (des_x - px) + 1.4 * (des_vx - vx)
        ay_des = 1.6 * (des_y - py) + 1.4 * (des_vy - vy)
        az_des = 3.2 * (des_z - pz) + 2.2 * (des_vz - vz)

        # Convert world horizontal acceleration into desired roll/pitch in body frame
        cy, sy = math.cos(yaw), math.sin(yaw)
        ax_body = cy * ax_des + sy * ay_des
        ay_body = -sy * ax_des + cy * ay_des
        g = self.environment.config.gravity_m_s2
        des_pitch = _clamp(ax_body / g, -0.35, 0.35)
        des_roll = _clamp(-ay_body / g, -0.35, 0.35)

        # Hover normalized throttle
        hover_omega = math.sqrt((self.params.mass_kg * g) / (4.0 * self.params.thrust_coefficient))
        hover_cmd = hover_omega / self.params.max_motor_speed_rad_s
        throttle = _clamp(hover_cmd + 0.045 * az_des, 0.05, 0.92)

        # Attitude PD
        yaw_err = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        roll_cmd = 0.28 * (des_roll - roll) - 0.06 * p
        pitch_cmd = 0.28 * (des_pitch - pitch) - 0.06 * q
        yaw_cmd = 0.18 * yaw_err - 0.05 * r

        # X-quad mixer: 0:FR(+X,-Y,CCW), 1:RL(-X,+Y,CCW), 2:FL(+X,+Y,CW), 3:RR(-X,-Y,CW)
        m0 = _clamp(throttle - roll_cmd - pitch_cmd - yaw_cmd, 0.0, 1.0)
        m1 = _clamp(throttle + roll_cmd + pitch_cmd - yaw_cmd, 0.0, 1.0)
        m2 = _clamp(throttle + roll_cmd - pitch_cmd + yaw_cmd, 0.0, 1.0)
        m3 = _clamp(throttle - roll_cmd + pitch_cmd + yaw_cmd, 0.0, 1.0)
        return (m0, m1, m2, m3)

    def compute_manual_motor_commands(
        self,
        throttle: float,
        roll: float,
        pitch: float,
        yaw: float,
    ) -> tuple[float, float, float, float]:
        """Mix normalized manual flight inputs into simulated X-quad motor commands."""
        inputs = (throttle, roll, pitch, yaw)
        if any(not math.isfinite(value) for value in inputs):
            raise ValueError("Manual flight inputs must be finite.")
        if not 0.0 <= throttle <= 1.0:
            raise ValueError("Manual throttle must be in [0.0, 1.0].")
        if any(not -1.0 <= value <= 1.0 for value in (roll, pitch, yaw)):
            raise ValueError("Manual roll, pitch, and yaw inputs must be in [-1.0, 1.0].")

        authority = self._MANUAL_AXIS_AUTHORITY
        roll_cmd = roll * authority
        pitch_cmd = pitch * authority
        yaw_cmd = yaw * authority
        return (
            _clamp(throttle - roll_cmd - pitch_cmd - yaw_cmd, 0.0, 1.0),
            _clamp(throttle + roll_cmd + pitch_cmd - yaw_cmd, 0.0, 1.0),
            _clamp(throttle + roll_cmd - pitch_cmd + yaw_cmd, 0.0, 1.0),
            _clamp(throttle - roll_cmd + pitch_cmd + yaw_cmd, 0.0, 1.0),
        )

    def step(
        self,
        dt_s: float,
        motor_commands: tuple[float, float, float, float] | None = None,
    ) -> tuple[DroneState, EnvironmentSample]:
        """Advance physics by dt_s using internal substeps for numerical stability."""
        if dt_s <= 0.0:
            raise ValueError("Physics step dt_s must be positive.")

        substeps = max(1, math.ceil(dt_s / 0.005))
        sub_dt = dt_s / substeps
        env_sample = self.environment.sample(self.state.position_enu_m[2], self.state.sim_time_s)

        for _ in range(substeps):
            cmds = (
                motor_commands
                if motor_commands is not None
                else self.compute_demo_motor_commands()
            )
            cmds = tuple(_clamp(c, 0.0, 1.0) for c in cmds)  # type: ignore[assignment]
            env_sample = self._substep(sub_dt, cmds)

        return self.state, env_sample

    def _substep(
        self,
        dt: float,
        cmds: tuple[float, float, float, float],
    ) -> EnvironmentSample:
        p_cfg = self.params
        st = self.state
        env = self.environment.sample(st.position_enu_m[2], st.sim_time_s)

        # 1. First-order motor speed response
        alpha = _clamp(dt / max(p_cfg.motor_time_constant_s, 1e-4), 0.0, 1.0)
        new_omegas = []
        for i in range(4):
            target_omega = cmds[i] * p_cfg.max_motor_speed_rad_s
            new_omegas.append(st.motor_speeds_rad_s[i] + alpha * (target_omega - st.motor_speeds_rad_s[i]))
        w0, w1, w2, w3 = new_omegas

        # 2. Thrust & body torques
        kt = p_cfg.thrust_coefficient
        kq = p_cfg.torque_coefficient
        l_eff = p_cfg.arm_length_m / math.sqrt(2.0)

        f0, f1, f2, f3 = kt * w0 * w0, kt * w1 * w1, kt * w2 * w2, kt * w3 * w3
        total_thrust = f0 + f1 + f2 + f3

        tau_x = l_eff * ((f1 + f2) - (f0 + f3))
        tau_y = l_eff * ((f1 + f3) - (f0 + f2))
        tau_z = kq * ((w2 * w2 + w3 * w3) - (w0 * w0 + w1 * w1))

        # 3. Rotational dynamics (Euler rigid body with angular drag)
        p, q, r = st.angular_velocity_body_rad_s
        tau_x -= p_cfg.angular_drag_coeff * p
        tau_y -= p_cfg.angular_drag_coeff * q
        tau_z -= p_cfg.angular_drag_coeff * r

        ixx, iyy, izz = p_cfg.ixx_kg_m2, p_cfg.iyy_kg_m2, p_cfg.izz_kg_m2
        p_dot = (tau_x - (izz - iyy) * q * r) / ixx
        q_dot = (tau_y - (ixx - izz) * p * r) / iyy
        r_dot = (tau_z - (iyy - ixx) * p * q) / izz

        p += p_dot * dt
        q += q_dot * dt
        r += r_dot * dt

        roll, pitch, yaw = st.orientation_rpy_rad
        cr, sr = math.cos(roll), math.sin(roll)
        cp = max(0.1, math.cos(pitch))  # avoid gimbal lock singularity
        tp = math.sin(pitch) / cp

        roll_dot = p + (q * sr + r * cr) * tp
        pitch_dot = q * cr - r * sr
        yaw_dot = (q * sr + r * cr) / cp

        roll = _clamp(roll + roll_dot * dt, -1.2, 1.2)
        pitch = _clamp(pitch + pitch_dot * dt, -1.2, 1.2)
        yaw = math.atan2(math.sin(yaw + yaw_dot * dt), math.cos(yaw + yaw_dot * dt))

        # 4. Translational dynamics in ENU world frame
        rot = rotation_matrix_body_to_world(roll, pitch, yaw)
        thrust_world = mat_vec_mul(rot, (0.0, 0.0, total_thrust))

        vx, vy, vz = st.velocity_enu_m_s
        wx, wy, wz = env.wind_velocity_enu
        # Relative airspeed drag
        rel_vx, rel_vy, rel_vz = vx - wx, vy - wy, vz - wz
        drag_x = -p_cfg.linear_drag_coeff * rel_vx
        drag_y = -p_cfg.linear_drag_coeff * rel_vy
        drag_z = -p_cfg.linear_drag_coeff * rel_vz

        ax = (thrust_world[0] + drag_x) / p_cfg.mass_kg
        ay = (thrust_world[1] + drag_y) / p_cfg.mass_kg
        az = (thrust_world[2] + drag_z) / p_cfg.mass_kg - env.gravity_m_s2

        vx += ax * dt
        vy += ay * dt
        vz += az * dt

        px, py, pz = st.position_enu_m
        px += vx * dt
        py += vy * dt
        pz += vz * dt

        on_ground = False
        if pz <= 0.0:
            pz = 0.0
            on_ground = True
            if vz < 0.0:
                vz = 0.0
            if az < 0.0:
                az = 0.0
            # Ground friction & leveling when resting
            vx *= max(0.0, 1.0 - 8.0 * dt)
            vy *= max(0.0, 1.0 - 8.0 * dt)
            roll *= max(0.0, 1.0 - 8.0 * dt)
            pitch *= max(0.0, 1.0 - 8.0 * dt)
            p *= max(0.0, 1.0 - 8.0 * dt)
            q *= max(0.0, 1.0 - 8.0 * dt)
            r *= max(0.0, 1.0 - 8.0 * dt)

        # 5. Battery discharge simulation
        avg_cmd = sum(cmds) / 4.0
        current_a = 0.5 + p_cfg.battery_hover_current_a * (avg_cmd / 0.45) ** 1.5
        used_mah = current_a * 1000.0 * (dt / 3600.0)
        rem_mah = max(0.0, st.battery.remaining_mah - used_mah)
        rem_pct = 100.0 * (rem_mah / p_cfg.battery_capacity_mah)
        voltage = 9.9 + 2.7 * (rem_pct / 100.0) - 0.015 * current_a

        st.sim_time_s += dt
        st.position_enu_m = (px, py, pz)
        st.velocity_enu_m_s = (vx, vy, vz)
        st.acceleration_enu_m_s2 = (ax, ay, az)
        st.orientation_rpy_rad = (roll, pitch, yaw)
        st.angular_velocity_body_rad_s = (p, q, r)
        st.motor_speeds_rad_s = (w0, w1, w2, w3)
        st.motor_commands_normalized = cmds
        st.on_ground = on_ground
        st.battery = BatteryState(
            voltage_v=round(voltage, 2),
            current_a=round(current_a, 2),
            remaining_mah=rem_mah,
            remaining_percent=round(rem_pct, 1),
        )
        return env
