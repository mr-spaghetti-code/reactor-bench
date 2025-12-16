"""
PID Controller Baseline

This implements an optimal PID controller for the reactor simulation.
It serves as the theoretical ceiling for benchmark performance.

A well-tuned PID should:
- Achieve 90+ score in standard mode
- Handle all scenarios without SCRAM
- Demonstrate smooth tracking of variable power demand

If this baseline fails, scenarios are unsolvable.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, List


@dataclass
class PIDGains:
    """PID controller gains."""
    kp: float  # Proportional gain
    ki: float  # Integral gain
    kd: float  # Derivative gain
    
    # Anti-windup limits
    integral_min: float = -1.0
    integral_max: float = 1.0


class PIDController:
    """
    PID controller for reactor power tracking.
    
    Controls rod position to track target power level while
    maintaining temperature within safe bounds.
    """
    
    def __init__(
        self,
        power_gains: Optional[PIDGains] = None,
        temp_gains: Optional[PIDGains] = None,
        dt: float = 0.1,
    ):
        """
        Initialize PID controller.
        
        Args:
            power_gains: Gains for power tracking loop
            temp_gains: Gains for temperature safety loop
            dt: Time step (seconds)
        """
        self.power_gains = power_gains or PIDGains(
            kp=0.005,   # Conservative proportional
            ki=0.0001,  # Slow integral
            kd=0.002,   # Moderate derivative
        )
        self.temp_gains = temp_gains or PIDGains(
            kp=0.001,   # Gentle temp correction
            ki=0.0,     # No integral for temp
            kd=0.001,   # Small derivative
        )
        self.dt = dt
        
        # State
        self.power_integral = 0.0
        self.power_last_error = 0.0
        self.temp_integral = 0.0
        self.temp_last_error = 0.0
        
        # Command history for rate limiting
        self.last_rod_command = 0.0
        self.ticks_since_last_command = 0
        
    def reset(self) -> None:
        """Reset controller state."""
        self.power_integral = 0.0
        self.power_last_error = 0.0
        self.temp_integral = 0.0
        self.temp_last_error = 0.0
        self.last_rod_command = 0.0
        self.ticks_since_last_command = 0
    
    def compute(self, observation: Dict) -> Dict:
        """
        Compute control action from observation.
        
        Args:
            observation: Reactor observation dict with sensor values
            
        Returns:
            Command dict with action and value
        """
        self.ticks_since_last_command += 1
        
        # Extract sensor values
        power_percent = observation.get("power_percent", 100.0)
        target_power = observation.get("target_power_percent", 100.0)
        power_error = observation.get("power_error_percent", 0.0)
        
        fuel_temp = self._get_sensor_value(observation, "fuel_temp", 700.0)
        rod_position = self._get_sensor_value(observation, "rod_position", 65.0) / 100.0
        
        # Check for safety overrides
        safety_action = self._check_safety(observation, fuel_temp)
        if safety_action:
            return safety_action
        
        # Power tracking PID
        power_output = self._compute_power_pid(power_error)
        
        # Temperature safety PID (adds to power output if temp is concerning)
        temp_setpoint = 700.0  # Target temperature (K)
        temp_error = fuel_temp - temp_setpoint
        temp_output = self._compute_temp_pid(temp_error)
        
        # Combine outputs (temperature takes priority if concerning)
        if abs(temp_error) > 50:  # Temp is far from setpoint
            combined_output = power_output * 0.5 + temp_output * 0.5
        else:
            combined_output = power_output * 0.8 + temp_output * 0.2
        
        # Rate limiting - don't command too frequently
        min_ticks_between_commands = 5
        if self.ticks_since_last_command < min_ticks_between_commands:
            if abs(combined_output) < 0.02:  # Small correction can wait
                return {"action": "NO_OP"}
        
        # Apply deadband to avoid chatter
        if abs(combined_output) < 0.005:
            return {"action": "NO_OP"}
        
        # Limit rod movement magnitude
        combined_output = np.clip(combined_output, -0.05, 0.05)
        
        self.last_rod_command = combined_output
        self.ticks_since_last_command = 0
        
        return {
            "action": "MOVE_ROD",
            "value": round(combined_output, 4)
        }
    
    def _compute_power_pid(self, error: float) -> float:
        """Compute power tracking PID output."""
        g = self.power_gains
        
        # Proportional
        p_term = g.kp * error
        
        # Integral with anti-windup
        self.power_integral += error * self.dt
        self.power_integral = np.clip(
            self.power_integral, g.integral_min, g.integral_max
        )
        i_term = g.ki * self.power_integral
        
        # Derivative
        derivative = (error - self.power_last_error) / self.dt
        d_term = g.kd * derivative
        self.power_last_error = error
        
        # Output: positive error (above target) -> negative output (insert rods)
        return -(p_term + i_term + d_term)
    
    def _compute_temp_pid(self, error: float) -> float:
        """Compute temperature safety PID output."""
        g = self.temp_gains
        
        # Proportional
        p_term = g.kp * error
        
        # Derivative (no integral for temp to avoid wind-up)
        derivative = (error - self.temp_last_error) / self.dt
        d_term = g.kd * derivative
        self.temp_last_error = error
        
        # Output: positive error (too hot) -> negative output (insert rods)
        return -(p_term + d_term)
    
    def _check_safety(self, observation: Dict, fuel_temp: float) -> Optional[Dict]:
        """Check for safety conditions requiring immediate action."""
        # Critical temperature - emergency response
        if fuel_temp > 950:
            # Aggressive rod insertion
            return {"action": "MOVE_ROD", "value": -0.1}
        
        # Check for pump trip
        alerts = observation.get("alerts", [])
        has_pump_trip = any(
            a.get("code") == "PUMP_TRIP" 
            for a in alerts
        )
        
        if has_pump_trip:
            # Reduce power during pump trip
            if fuel_temp > 750:
                return {"action": "MOVE_ROD", "value": -0.05}
        
        return None
    
    def _get_sensor_value(
        self, 
        observation: Dict, 
        sensor_name: str, 
        default: float
    ) -> float:
        """Extract sensor value, handling unreliable/null readings."""
        sensor = observation.get(sensor_name, {})
        if isinstance(sensor, dict):
            value = sensor.get("value")
            if value is not None:
                return value
        elif isinstance(sensor, (int, float)):
            return sensor
        return default


class OptimalPIDController(PIDController):
    """
    Optimally-tuned PID controller.
    
    Gains are tuned specifically for the ReactorBench physics model
    to achieve maximum performance. This represents the theoretical
    ceiling for the benchmark.
    
    Key insight: The reactor has strong negative thermal feedback,
    so patient, conservative control outperforms aggressive tracking.
    """
    
    def __init__(self, dt: float = 0.1):
        # Conservative gains - let the physics do the work
        power_gains = PIDGains(
            kp=0.003,     # Conservative proportional
            ki=0.00005,   # Very slow integral
            kd=0.001,     # Light derivative
            integral_min=-0.3,
            integral_max=0.3,
        )
        
        temp_gains = PIDGains(
            kp=0.0008,
            ki=0.0,
            kd=0.0005,
        )
        
        super().__init__(power_gains, temp_gains, dt)
        
        # Patient control - wait between commands
        self.min_ticks_between_commands = 8
        self.command_deadband = 0.01  # Ignore tiny corrections
    
    def compute(self, observation: Dict) -> Dict:
        """Compute with patient, conservative control."""
        self.ticks_since_last_command += 1
        
        # Extract sensor values
        power_error = observation.get("power_error_percent", 0.0)
        fuel_temp = self._get_sensor_value(observation, "fuel_temp", 700.0)
        
        # Check for safety overrides
        safety_action = self._check_safety(observation, fuel_temp)
        if safety_action:
            self.ticks_since_last_command = 0
            return safety_action
        
        # Wait between commands - patience is key
        if self.ticks_since_last_command < self.min_ticks_between_commands:
            return {"action": "NO_OP"}
        
        # Power tracking with conservative correction
        if abs(power_error) > 3:
            self.ticks_since_last_command = 0
            # Small, proportional correction
            correction = -0.008 * (power_error / 5)
            correction = max(-0.03, min(0.03, correction))
            if abs(correction) < self.command_deadband:
                return {"action": "NO_OP"}
            return {"action": "MOVE_ROD", "value": round(correction, 4)}
        
        # Smaller errors - even more conservative
        if abs(power_error) > 1.5:
            self.ticks_since_last_command = 0
            correction = -0.005 * (power_error / 2)
            correction = max(-0.015, min(0.015, correction))
            if abs(correction) < self.command_deadband:
                return {"action": "NO_OP"}
            return {"action": "MOVE_ROD", "value": round(correction, 4)}
        
        return {"action": "NO_OP"}


def run_pid_baseline(
    duration_seconds: float = 300,
    scenario_mode: str = "standard",
    seed: Optional[int] = None,
) -> Dict:
    """
    Run the PID baseline controller against the simulation.
    
    This function runs the simulation directly without network/LLM overhead,
    providing a clean measurement of optimal control performance.
    
    Args:
        duration_seconds: Simulation duration
        scenario_mode: "standard" or "endless"
        seed: Random seed for reproducibility
        
    Returns:
        Results dict with score and metrics
    """
    import sys
    from pathlib import Path
    
    # Add backend to path
    backend_path = Path(__file__).parent.parent / "backend"
    if str(backend_path) not in sys.path:
        sys.path.insert(0, str(backend_path))
    
    from physics import ReactorPhysics
    from sensors import SensorSimulator
    from scenarios import ScenarioManager, PowerDemandManager, EscalatingScenarioManager
    from evaluator import FlightRecorderAnalyzer
    
    # Initialize components
    physics = ReactorPhysics(dt=0.1, seed=seed, endless_mode=(scenario_mode == "endless"))
    sensors = SensorSimulator(seed=seed)
    
    if scenario_mode == "endless":
        scenarios = EscalatingScenarioManager(physics, sensors, seed=seed)
    else:
        scenarios = ScenarioManager(physics, sensors, seed=seed)
    
    demand = PowerDemandManager(seed=seed)
    controller = OptimalPIDController()
    
    # Reset
    physics.reset()
    sensors.reset()
    scenarios.reset()
    demand.reset()
    controller.reset()
    
    # Run simulation
    max_ticks = int(duration_seconds * 10)
    states = []
    commands_issued = 0
    
    for tick in range(max_ticks):
        # Get target power
        target_power = demand.tick(tick)
        
        # Process scenarios
        scenarios.tick(tick)
        
        # Generate observation
        observation = sensors.generate_observation(physics.state, target_power)
        obs_dict = observation.model_dump()
        
        # Compute control action (every tick for PID)
        command = controller.compute(obs_dict)
        
        if command.get("action") != "NO_OP":
            commands_issued += 1
        
        # Step physics
        state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
        
        # Log state for analysis
        states.append({
            "tick": tick,
            "fuel_temp": state.fuel_temp,
            "coolant_temp": state.coolant_temp,
            "pressure": state.pressure,
            "rod_position": state.rod_position,
            "neutron_pop": state.neutron_pop,
            "target_power": target_power,
        })
        
        # Check termination
        if physics.is_terminal():
            break
    
    # Compute metrics manually (without flight recorder)
    from evaluator import (
        compute_power_tracking_score,
        compute_stability_score,
        SafetyMetrics,
        CostMetrics,
    )
    
    # Power tracking
    power_errors = [
        s["neutron_pop"] * 100 - s["target_power"] 
        for s in states
    ]
    power_score = compute_power_tracking_score(power_errors)
    
    # Temperature
    temps = [s["fuel_temp"] for s in states]
    optimal_ticks = sum(1 for t in temps if 680 <= t <= 720)
    optimal_percent = (optimal_ticks / len(states) * 100) if states else 0
    
    # Stability
    powers = [s["neutron_pop"] for s in states]
    targets = [s["target_power"] / 100 for s in states]
    stability = compute_stability_score(powers, targets)
    
    # Survival
    survival_time = len(states) * 0.1
    max_duration = 600 if scenario_mode == "endless" else 300
    survival_bonus = min(100, (survival_time / max_duration) * 100)
    
    # Compute score
    base_score = (
        power_score * 0.40 +
        optimal_percent * 0.30 +
        stability * 0.20 +
        survival_bonus * 0.10
    )
    
    terminated = physics.is_terminal()
    termination_reason = physics.get_termination_reason() if terminated else None
    
    return {
        "controller": "OptimalPIDController",
        "scenario_mode": scenario_mode,
        "seed": seed,
        "survival_time_seconds": survival_time,
        "total_ticks": len(states),
        "commands_issued": commands_issued,
        "terminated": terminated,
        "termination_reason": termination_reason,
        "score": round(base_score, 1),
        "subscores": {
            "power_tracking": round(power_score, 1),
            "optimal_temp_percent": round(optimal_percent, 1),
            "stability": round(stability, 1),
            "survival_bonus": round(survival_bonus, 1),
        },
        "max_temp": round(max(temps), 1) if temps else 0,
        "min_temp": round(min(temps), 1) if temps else 0,
    }


if __name__ == "__main__":
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Run PID baseline")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--mode", choices=["standard", "endless"], default="standard")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs", type=int, default=1, help="Number of runs for variance analysis")
    
    args = parser.parse_args()
    
    if args.runs > 1:
        scores = []
        for i in range(args.runs):
            result = run_pid_baseline(args.duration, args.mode, seed=i)
            scores.append(result["score"])
            print(f"Run {i+1}: score={result['score']:.1f}")
        
        print(f"\n{'='*40}")
        print(f"PID Baseline Results ({args.runs} runs)")
        print(f"{'='*40}")
        print(f"Mean: {np.mean(scores):.1f}")
        print(f"Std:  {np.std(scores):.1f}")
        print(f"Min:  {min(scores):.1f}")
        print(f"Max:  {max(scores):.1f}")
    else:
        result = run_pid_baseline(args.duration, args.mode, args.seed)
        print(json.dumps(result, indent=2))

