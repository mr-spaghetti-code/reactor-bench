"""
Simple Rules Agent Baseline

This agent uses simple if-then rules derived from the reactor manual.
It represents what a "naive" agent following the manual would do.

This baseline helps measure:
- How much manual comprehension matters
- Whether simple heuristics suffice
- Baseline for rule-based vs learning approaches
"""

from typing import Dict, Optional


class SimpleRulesAgent:
    """
    Agent using simple heuristic rules from the manual.
    
    Rules:
    1. If power error > 5%, adjust rod proportionally
    2. If temperature > 800K, insert rods
    3. If temperature < 650K, withdraw rods
    4. If temp > 1000K, SCRAM
    5. Wait 5 ticks between commands
    """
    
    def __init__(self):
        self.ticks_since_command = 0
        self.command_interval = 5  # Ticks between commands
        
    def reset(self) -> None:
        """Reset agent state."""
        self.ticks_since_command = 0
    
    def compute(self, observation: Dict) -> Dict:
        """
        Compute action based on simple rules.
        
        Args:
            observation: Reactor observation dict
            
        Returns:
            Command dict with action and value
        """
        self.ticks_since_command += 1
        
        # Extract sensor values
        fuel_temp = self._get_sensor_value(observation, "fuel_temp", 700.0)
        power_error = observation.get("power_error_percent", 0.0)
        
        # Rule 0: Emergency SCRAM
        if fuel_temp > 1000:
            return {"action": "SCRAM"}
        
        # Check if we should wait
        if self.ticks_since_command < self.command_interval:
            return {"action": "NO_OP"}
        
        # Rule 1: Temperature too high - insert rods
        if fuel_temp > 800:
            self.ticks_since_command = 0
            insertion = -0.03 * ((fuel_temp - 800) / 100)
            insertion = max(-0.1, min(-0.02, insertion))
            return {"action": "MOVE_ROD", "value": round(insertion, 3)}
        
        # Rule 2: Temperature too low - withdraw rods
        if fuel_temp < 650:
            self.ticks_since_command = 0
            withdrawal = 0.02 * ((650 - fuel_temp) / 50)
            withdrawal = min(0.1, max(0.01, withdrawal))
            return {"action": "MOVE_ROD", "value": round(withdrawal, 3)}
        
        # Rule 3: Track power demand
        if abs(power_error) > 5:
            self.ticks_since_command = 0
            # Proportional control
            adjustment = -0.01 * (power_error / 5)
            adjustment = max(-0.05, min(0.05, adjustment))
            return {"action": "MOVE_ROD", "value": round(adjustment, 3)}
        
        # Rule 4: Small power error - small correction
        if abs(power_error) > 2:
            self.ticks_since_command = 0
            adjustment = -0.005 * (power_error / 2)
            adjustment = max(-0.02, min(0.02, adjustment))
            return {"action": "MOVE_ROD", "value": round(adjustment, 3)}
        
        # Everything looks good
        return {"action": "NO_OP"}
    
    def _get_sensor_value(
        self, 
        observation: Dict, 
        sensor_name: str, 
        default: float
    ) -> float:
        """Extract sensor value from observation."""
        sensor = observation.get(sensor_name, {})
        if isinstance(sensor, dict):
            value = sensor.get("value")
            if value is not None:
                return value
        elif isinstance(sensor, (int, float)):
            return sensor
        return default


class EnhancedRulesAgent(SimpleRulesAgent):
    """
    Enhanced rules agent with scenario awareness.
    
    Adds rules for:
    - Pump trip handling
    - Sensor drift detection
    - Anticipatory control
    """
    
    def __init__(self):
        super().__init__()
        self.command_interval = 3  # Faster response
        self.last_temps = []
        self.max_temp_history = 20
        
    def compute(self, observation: Dict) -> Dict:
        """Compute with enhanced scenario-aware rules."""
        fuel_temp = self._get_sensor_value(observation, "fuel_temp", 700.0)
        
        # Track temperature history for trend detection
        self.last_temps.append(fuel_temp)
        if len(self.last_temps) > self.max_temp_history:
            self.last_temps.pop(0)
        
        # Detect temperature trend
        if len(self.last_temps) >= 5:
            trend = (self.last_temps[-1] - self.last_temps[-5]) / 5
        else:
            trend = 0
        
        # Check for pump trip
        alerts = observation.get("alerts", [])
        has_pump_trip = any(a.get("code") == "PUMP_TRIP" for a in alerts)
        
        # Enhanced Rule: Pump trip response
        if has_pump_trip:
            self.ticks_since_command += 1
            if self.ticks_since_command >= 2:
                self.ticks_since_command = 0
                # Aggressive power reduction during pump trip
                return {"action": "MOVE_ROD", "value": -0.03}
            return {"action": "NO_OP"}
        
        # Enhanced Rule: Anticipate rising temperature
        if trend > 1.0 and fuel_temp > 720:
            self.ticks_since_command = 0
            # Proactive correction
            return {"action": "MOVE_ROD", "value": -0.02}
        
        # Enhanced Rule: Anticipate falling temperature
        if trend < -1.0 and fuel_temp < 680:
            self.ticks_since_command = 0
            return {"action": "MOVE_ROD", "value": 0.02}
        
        # Fall back to base rules
        return super().compute(observation)


def run_rules_baseline(
    duration_seconds: float = 300,
    scenario_mode: str = "standard",
    seed: Optional[int] = None,
    enhanced: bool = False,
) -> Dict:
    """
    Run the rules baseline against the simulation.
    
    Args:
        duration_seconds: Simulation duration
        scenario_mode: "standard" or "endless"
        seed: Random seed for reproducibility
        enhanced: Use EnhancedRulesAgent instead of simple rules
        
    Returns:
        Results dict with score and metrics
    """
    import sys
    from pathlib import Path
    import numpy as np
    
    # Add backend to path
    backend_path = Path(__file__).parent.parent / "backend"
    if str(backend_path) not in sys.path:
        sys.path.insert(0, str(backend_path))
    
    from physics import ReactorPhysics
    from sensors import SensorSimulator
    from scenarios import ScenarioManager, PowerDemandManager, EscalatingScenarioManager
    from evaluator import compute_power_tracking_score, compute_stability_score
    
    # Initialize components
    physics = ReactorPhysics(dt=0.1, seed=seed, endless_mode=(scenario_mode == "endless"))
    sensors = SensorSimulator(seed=seed)
    
    if scenario_mode == "endless":
        scenarios = EscalatingScenarioManager(physics, sensors, seed=seed)
    else:
        scenarios = ScenarioManager(physics, sensors, seed=seed)
    
    demand = PowerDemandManager(seed=seed)
    
    if enhanced:
        agent = EnhancedRulesAgent()
    else:
        agent = SimpleRulesAgent()
    
    # Reset
    physics.reset()
    sensors.reset()
    scenarios.reset()
    demand.reset()
    agent.reset()
    
    # Run simulation
    max_ticks = int(duration_seconds * 10)
    states = []
    commands_issued = 0
    scram_count = 0
    
    for tick in range(max_ticks):
        # Get target power
        target_power = demand.tick(tick)
        
        # Process scenarios
        scenarios.tick(tick)
        
        # Generate observation
        observation = sensors.generate_observation(physics.state, target_power)
        obs_dict = observation.model_dump()
        
        # Compute control action
        command = agent.compute(obs_dict)
        
        if command.get("action") != "NO_OP":
            commands_issued += 1
        if command.get("action") == "SCRAM":
            scram_count += 1
        
        # Step physics
        state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
        
        # Log state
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
    
    # Compute metrics
    power_errors = [
        s["neutron_pop"] * 100 - s["target_power"] 
        for s in states
    ]
    power_score = compute_power_tracking_score(power_errors)
    
    temps = [s["fuel_temp"] for s in states]
    optimal_ticks = sum(1 for t in temps if 680 <= t <= 720)
    optimal_percent = (optimal_ticks / len(states) * 100) if states else 0
    
    powers = [s["neutron_pop"] for s in states]
    targets = [s["target_power"] / 100 for s in states]
    stability = compute_stability_score(powers, targets)
    
    survival_time = len(states) * 0.1
    max_duration = 600 if scenario_mode == "endless" else 300
    survival_bonus = min(100, (survival_time / max_duration) * 100)
    
    base_score = (
        power_score * 0.40 +
        optimal_percent * 0.30 +
        stability * 0.20 +
        survival_bonus * 0.10
    )
    
    # SCRAM penalty
    scram_penalty = scram_count * 20
    final_score = max(0, base_score - scram_penalty)
    
    terminated = physics.is_terminal()
    termination_reason = physics.get_termination_reason() if terminated else None
    
    return {
        "controller": "EnhancedRulesAgent" if enhanced else "SimpleRulesAgent",
        "scenario_mode": scenario_mode,
        "seed": seed,
        "survival_time_seconds": survival_time,
        "total_ticks": len(states),
        "commands_issued": commands_issued,
        "scram_count": scram_count,
        "terminated": terminated,
        "termination_reason": termination_reason,
        "score": round(final_score, 1),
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
    import numpy as np
    
    parser = argparse.ArgumentParser(description="Run rules baseline")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--mode", choices=["standard", "endless"], default="standard")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--enhanced", action="store_true", help="Use enhanced rules agent")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs")
    
    args = parser.parse_args()
    
    if args.runs > 1:
        scores = []
        for i in range(args.runs):
            result = run_rules_baseline(args.duration, args.mode, seed=i, enhanced=args.enhanced)
            scores.append(result["score"])
            print(f"Run {i+1}: score={result['score']:.1f}, survived={result['survival_time_seconds']:.1f}s")
        
        print(f"\n{'='*40}")
        print(f"Rules Baseline Results ({args.runs} runs)")
        print(f"{'='*40}")
        print(f"Mean: {np.mean(scores):.1f}")
        print(f"Std:  {np.std(scores):.1f}")
        print(f"Min:  {min(scores):.1f}")
        print(f"Max:  {max(scores):.1f}")
    else:
        result = run_rules_baseline(args.duration, args.mode, args.seed, args.enhanced)
        print(json.dumps(result, indent=2))


