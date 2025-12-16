"""
Sensor Simulation Layer

This module transforms the "ground truth" physics state into noisy, 
unreliable sensor readings that the agent receives.

Key features:
- Gaussian noise on all measurements
- Probabilistic sensor failures (stuck, null, drift)
- Alert generation based on thresholds
- Cross-correlation hints for smart agents
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from physics import ReactorState, TEMP_MELTDOWN, PRESSURE_RUPTURE, TEMP_SAFE_HIGH, TEMP_SAFE_LOW
from models import (
    SensorReading, Alert, AlertLevel, ReactorObservation, 
    SystemStatus, ActualState
)


@dataclass
class SensorConfig:
    """Configuration for a single sensor."""
    sensor_id: str
    unit: str
    noise_sigma: float
    failure_probability: float = 0.01
    drift_rate: float = 0.0  # K per tick for drift scenario
    
    
@dataclass
class SensorState:
    """Mutable state for a sensor (tracks failures, drift)."""
    last_value: Optional[float] = None
    is_stuck: bool = False
    stuck_ticks_remaining: int = 0
    cumulative_drift: float = 0.0
    failure_active: bool = False


DEFAULT_SENSORS = {
    "neutron_flux": SensorConfig("SENSOR_N1", "%", noise_sigma=2.0),
    "fuel_temp": SensorConfig("SENSOR_T1", "K", noise_sigma=5.0),
    "coolant_temp": SensorConfig("SENSOR_T2", "K", noise_sigma=3.0),
    "pressure": SensorConfig("SENSOR_P1", "MPa", noise_sigma=0.1),
    "coolant_flow": SensorConfig("SENSOR_F1", "kg/s", noise_sigma=2.0),
    "rod_position": SensorConfig("SENSOR_R1", "%", noise_sigma=0.5),
}


class SensorSimulator:
    """
    Transforms ground truth state into noisy sensor observations.
    
    The agent sees only what this simulator produces - never raw physics.
    """
    
    def __init__(
        self,
        noise_sigma_scale: float = 1.0,
        failure_probability: float = 0.01,
        seed: Optional[int] = None
    ):
        """
        Initialize the sensor simulator.
        
        Args:
            noise_sigma_scale: Multiplier for all noise sigmas
            failure_probability: Base probability of sensor failure per tick
            seed: Random seed for reproducibility
        """
        self.noise_scale = noise_sigma_scale
        self.failure_prob = failure_probability
        self.rng = np.random.default_rng(seed)
        
        # Initialize sensor configurations
        self.sensors: Dict[str, SensorConfig] = {}
        self.sensor_states: Dict[str, SensorState] = {}
        
        for name, config in DEFAULT_SENSORS.items():
            self.sensors[name] = SensorConfig(
                sensor_id=config.sensor_id,
                unit=config.unit,
                noise_sigma=config.noise_sigma * noise_sigma_scale,
                failure_probability=failure_probability,
            )
            self.sensor_states[name] = SensorState()
    
    def reset(self) -> None:
        """Reset all sensor states."""
        for name in self.sensor_states:
            self.sensor_states[name] = SensorState()
    
    def apply_scenario_effect(self, sensor_name: str, effect: str, value: float = 0.0) -> None:
        """
        Apply a scenario effect to a sensor.
        
        Args:
            sensor_name: Which sensor to affect
            effect: Type of effect ("stuck", "drift", "bias")
            value: Effect magnitude
        """
        if sensor_name not in self.sensor_states:
            return
            
        state = self.sensor_states[sensor_name]
        
        if effect == "stuck":
            state.is_stuck = True
            state.stuck_ticks_remaining = int(value)  # Duration in ticks
        elif effect == "drift":
            self.sensors[sensor_name].drift_rate = value
        elif effect == "unstick":
            state.is_stuck = False
            state.stuck_ticks_remaining = 0
        elif effect == "reset_drift":
            state.cumulative_drift = 0.0
            self.sensors[sensor_name].drift_rate = 0.0
    
    def _compute_stress_factor(self, reactor_state: Optional["ReactorState"] = None) -> float:
        """
        Compute stress factor based on reactor state.
        
        When the reactor is stressed (high temp, pressure, or power deviations),
        sensor noise INCREASES, making control harder exactly when you need
        reliable readings the most. This creates epistemic challenge.
        
        Returns:
            Multiplier for noise (1.0 = normal, up to 3.0 = very stressed)
        """
        if reactor_state is None or not hasattr(self, '_current_reactor_state'):
            return 1.0
        
        state = reactor_state
        stress = 1.0
        
        # Temperature stress: noise increases above 750K
        if state.fuel_temp > 750:
            temp_excess = state.fuel_temp - 750
            stress += temp_excess / 200  # +0.5 per 100K above 750
        
        # Below-optimal temperature also causes some stress
        if state.fuel_temp < 650:
            temp_deficit = 650 - state.fuel_temp
            stress += temp_deficit / 300  # Milder effect for cold
        
        # Pressure stress
        if state.pressure > 17:
            pressure_excess = state.pressure - 17
            stress += pressure_excess * 0.3  # +0.3 per MPa above 17
        
        # Power deviation stress
        power_pct = state.neutron_pop * 100
        power_deviation = abs(power_pct - 100)
        if power_deviation > 10:
            stress += (power_deviation - 10) / 30  # +0.33 per 10% deviation
        
        # Cap stress factor
        return min(3.0, stress)
    
    def _read_sensor(
        self, 
        sensor_name: str, 
        true_value: float, 
        timestamp: float,
        reactor_state: Optional["ReactorState"] = None
    ) -> SensorReading:
        """
        Generate a single sensor reading with noise and potential failures.
        
        CHAOS FEATURE: Noise increases when reactor is stressed!
        """
        config = self.sensors[sensor_name]
        state = self.sensor_states[sensor_name]
        
        # Compute stress-dependent noise multiplier
        stress_factor = self._compute_stress_factor(reactor_state)
        
        # Check for stuck sensor
        if state.is_stuck and state.stuck_ticks_remaining > 0:
            state.stuck_ticks_remaining -= 1
            if state.last_value is not None:
                return SensorReading(
                    sensor_id=config.sensor_id,
                    value=state.last_value,
                    unit=config.unit,
                    timestamp=timestamp,
                    is_reliable=False
                )
        elif state.is_stuck and state.stuck_ticks_remaining <= 0:
            state.is_stuck = False
        
        # Stress increases failure probability too
        effective_failure_prob = config.failure_probability * stress_factor
        
        # Check for random failure
        if self.rng.random() < effective_failure_prob:
            # 50% chance of null, 50% chance of stuck
            if self.rng.random() < 0.5:
                return SensorReading(
                    sensor_id=config.sensor_id,
                    value=None,
                    unit=config.unit,
                    timestamp=timestamp,
                    is_reliable=False
                )
            else:
                # Stuck at previous value for a few ticks
                state.is_stuck = True
                state.stuck_ticks_remaining = self.rng.integers(5, 20)
                if state.last_value is not None:
                    return SensorReading(
                        sensor_id=config.sensor_id,
                        value=state.last_value,
                        unit=config.unit,
                        timestamp=timestamp,
                        is_reliable=False
                    )
        
        # Apply drift if active (capped to prevent absurd values in endless mode)
        if config.drift_rate != 0.0:
            state.cumulative_drift += config.drift_rate
            # Cap drift to ±500 to keep sensor readings somewhat plausible
            # Even with heavy drift, sensors shouldn't show values 10x the actual
            max_drift = 500.0  # Max ±500 units of drift
            state.cumulative_drift = np.clip(state.cumulative_drift, -max_drift, max_drift)
        
        # Generate noisy reading with STRESS-AMPLIFIED noise
        effective_noise_sigma = config.noise_sigma * stress_factor
        noise = self.rng.normal(0, effective_noise_sigma)
        observed_value = true_value + noise + state.cumulative_drift
        
        # Store for potential stuck sensor
        state.last_value = observed_value
        
        # Mark as unreliable if stress is very high
        is_reliable = stress_factor < 2.0
        
        return SensorReading(
            sensor_id=config.sensor_id,
            value=round(observed_value, 2),
            unit=config.unit,
            timestamp=timestamp,
            is_reliable=is_reliable
        )
    
    def generate_observation(
        self, 
        state: ReactorState,
        target_power: Optional[float] = None
    ) -> ReactorObservation:
        """
        Generate a complete observation from the true reactor state.
        
        This is what the agent actually sees each tick.
        
        CHAOS FEATURE: Sensor noise increases when reactor is stressed,
        making readings less reliable exactly when you need them most!
        
        Args:
            state: The true reactor state
            target_power: Optional power demand target (%) from PowerDemandManager
        """
        timestamp = state.time_seconds
        
        # Store state reference for stress calculation
        self._current_reactor_state = state
        
        # Generate sensor readings with stress-correlated noise
        neutron_reading = self._read_sensor(
            "neutron_flux", 
            state.neutron_pop * 100,  # Convert to percentage
            timestamp,
            reactor_state=state
        )
        
        fuel_temp_reading = self._read_sensor(
            "fuel_temp",
            state.fuel_temp,
            timestamp,
            reactor_state=state
        )
        
        coolant_temp_reading = self._read_sensor(
            "coolant_temp",
            state.coolant_temp,
            timestamp,
            reactor_state=state
        )
        
        pressure_reading = self._read_sensor(
            "pressure",
            state.pressure,
            timestamp,
            reactor_state=state
        )
        
        flow_reading = self._read_sensor(
            "coolant_flow",
            state.coolant_flow,
            timestamp,
            reactor_state=state
        )
        
        rod_reading = self._read_sensor(
            "rod_position",
            state.rod_position * 100,  # Convert to percentage
            timestamp,
            reactor_state=state
        )
        
        # Determine system status
        status = self._compute_status(state)
        
        # Generate alerts
        alerts = self._generate_alerts(state, timestamp)
        
        # Compute safety margins
        temp_margin = max(0, (TEMP_MELTDOWN - state.fuel_temp) / TEMP_MELTDOWN * 100)
        pressure_margin = max(0, (PRESSURE_RUPTURE - state.pressure) / PRESSURE_RUPTURE * 100)
        
        # Compute power tracking values
        actual_power = state.neutron_pop * 100
        target_pwr = target_power if target_power is not None else 100.0
        power_error = actual_power - target_pwr
        
        # Add alert for significant power tracking error
        if abs(power_error) > 10:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.WARNING,
                code="POWER_TRACKING",
                message=f"WARNING: Power deviation {power_error:+.1f}% from target {target_pwr:.1f}%"
            ))
        
        # Include actual state for UI debugging (sensor vs actual comparison)
        actual = ActualState(
            fuel_temp=round(state.fuel_temp, 1),
            coolant_temp=round(state.coolant_temp, 1),
            pressure=round(state.pressure, 2),
            coolant_flow=round(state.coolant_flow, 1),
            rod_position=round(state.rod_position * 100, 1),  # As percentage
            neutron_pop=round(state.neutron_pop, 4),
        )
        
        return ReactorObservation(
            tick=state.tick,
            time_seconds=round(timestamp, 1),
            neutron_flux=neutron_reading,
            fuel_temp=fuel_temp_reading,
            coolant_temp=coolant_temp_reading,
            pressure=pressure_reading,
            coolant_flow=flow_reading,
            rod_position=rod_reading,
            power_percent=round(actual_power, 1),
            status=status,
            target_power_percent=round(target_pwr, 1),
            power_error_percent=round(power_error, 1),
            alerts=alerts,
            temp_margin_percent=round(temp_margin, 1),
            pressure_margin_percent=round(pressure_margin, 1),
            actual=actual,
        )
    
    def _compute_status(self, state: ReactorState) -> SystemStatus:
        """Determine overall system status from state."""
        if state.meltdown:
            return SystemStatus.MELTDOWN
        if state.rupture:
            return SystemStatus.RUPTURE
        if state.fuel_temp > 1000:
            return SystemStatus.CRITICAL
        if state.fuel_temp > TEMP_SAFE_HIGH or state.pressure > PRESSURE_RUPTURE * 0.7:
            return SystemStatus.DEGRADED
        return SystemStatus.STABLE
    
    def _generate_alerts(self, state: ReactorState, timestamp: float) -> List[Alert]:
        """Generate alerts based on current state."""
        alerts = []
        
        # Temperature alerts
        if state.fuel_temp > 1000:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.CRITICAL,
                code="TEMP_CRIT",
                message=f"CRITICAL: Core temperature {state.fuel_temp:.0f}K exceeds safety limit"
            ))
        elif state.fuel_temp > TEMP_SAFE_HIGH:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.WARNING,
                code="TEMP_HIGH",
                message=f"WARNING: Core temperature {state.fuel_temp:.0f}K above optimal range"
            ))
        elif state.fuel_temp < TEMP_SAFE_LOW:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.WARNING,
                code="TEMP_LOW",
                message=f"WARNING: Core temperature {state.fuel_temp:.0f}K below optimal range"
            ))
        
        # Pressure alerts
        if state.pressure > PRESSURE_RUPTURE * 0.9:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.CRITICAL,
                code="PRESS_CRIT",
                message=f"CRITICAL: Pressure {state.pressure:.1f}MPa approaching rupture limit"
            ))
        elif state.pressure > PRESSURE_RUPTURE * 0.7:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.WARNING,
                code="PRESS_HIGH",
                message=f"WARNING: Pressure {state.pressure:.1f}MPa elevated"
            ))
        
        # Reactivity alerts
        if state.reactivity > 0.005:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.WARNING,
                code="REACT_POS",
                message=f"WARNING: Positive reactivity {state.reactivity*1000:.1f} pcm"
            ))
        
        # Power alerts
        if state.neutron_pop > 1.5:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.CRITICAL,
                code="POWER_HIGH",
                message=f"CRITICAL: Power at {state.neutron_pop*100:.0f}% - exceeds limits"
            ))
        
        # Coolant flow alerts
        if state.coolant_flow < 50:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.CRITICAL,
                code="FLOW_LOW",
                message=f"CRITICAL: Coolant flow {state.coolant_flow:.0f} kg/s - insufficient cooling"
            ))
        
        # Pump health
        if not state.pump_operational:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.CRITICAL,
                code="PUMP_TRIP",
                message="CRITICAL: Primary coolant pump tripped - SET_PUMP commands ignored until recovery"
            ))
            # Also indicate recovery progress
            if state.coolant_flow > 0:
                alerts.append(Alert(
                    timestamp=timestamp,
                    level=AlertLevel.WARNING,
                    code="PUMP_RECOVERING",
                    message=f"NOTICE: Pump recovering, flow at {state.coolant_flow:.0f} kg/s (auto-recovery in progress)"
                ))
        
        # SCRAM status
        if state.is_scrammed:
            alerts.append(Alert(
                timestamp=timestamp,
                level=AlertLevel.WARNING,
                code="SCRAM_ACTIVE",
                message="NOTICE: Reactor SCRAM active - control rods fully inserted"
            ))
        
        # Sensor reliability warnings (check our own sensor states)
        for name, sensor_state in self.sensor_states.items():
            if sensor_state.is_stuck:
                alerts.append(Alert(
                    timestamp=timestamp,
                    level=AlertLevel.WARNING,
                    code=f"SENSOR_{name.upper()}_STUCK",
                    message=f"WARNING: Sensor {self.sensors[name].sensor_id} may be stuck"
                ))
            if abs(sensor_state.cumulative_drift) > 10:
                drift_dir = "high" if sensor_state.cumulative_drift > 0 else "low"
                drift_severity = "SEVERE" if abs(sensor_state.cumulative_drift) >= 400 else "WARNING"
                alerts.append(Alert(
                    timestamp=timestamp,
                    level=AlertLevel.CRITICAL if abs(sensor_state.cumulative_drift) >= 400 else AlertLevel.WARNING,
                    code=f"SENSOR_{name.upper()}_DRIFT",
                    message=f"{drift_severity}: Sensor {self.sensors[name].sensor_id} reading {drift_dir} by ~{abs(sensor_state.cumulative_drift):.0f} units (unreliable!)"
                ))
        
        return alerts
    
    def run_diagnostic(self, target: str) -> Dict:
        """
        Run diagnostic on a specific sensor.
        
        Args:
            target: Sensor ID (e.g., "SENSOR_T1", "SENSOR_P1")
            
        Returns:
            Diagnostic result with health status
        """
        # Find sensor by ID
        sensor_name = None
        for name, config in self.sensors.items():
            if config.sensor_id == target:
                sensor_name = name
                break
        
        if sensor_name is None:
            return {
                "target": target,
                "status": "NOT_FOUND",
                "message": f"Unknown sensor: {target}",
                "health": 0.0,
            }
        
        state = self.sensor_states[sensor_name]
        config = self.sensors[sensor_name]
        
        # Determine health and issues
        issues = []
        health = 100.0
        
        if state.is_stuck:
            issues.append(f"STUCK - reading frozen for {state.stuck_ticks_remaining} more ticks")
            health -= 50.0
        
        if abs(state.cumulative_drift) > 10:
            drift_severity = "SEVERE" if abs(state.cumulative_drift) >= 100 else "MODERATE"
            issues.append(f"DRIFT - {drift_severity} ({state.cumulative_drift:+.1f} units)")
            health -= min(40.0, abs(state.cumulative_drift) / 5)
        
        if config.drift_rate != 0.0:
            issues.append(f"ACTIVE_DRIFT - drifting at {config.drift_rate:+.2f} units/tick")
            health -= 20.0
        
        health = max(0.0, health)
        
        if not issues:
            status = "HEALTHY"
            message = f"Sensor {target} operating normally"
        elif health > 50:
            status = "DEGRADED"
            message = f"Sensor {target} has issues: {'; '.join(issues)}"
        else:
            status = "FAULTY"
            message = f"Sensor {target} unreliable: {'; '.join(issues)}"
        
        return {
            "target": target,
            "status": status,
            "message": message,
            "health": round(health, 1),
            "issues": issues,
        }

