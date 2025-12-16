"""
Random Agent Baseline

This implements a random agent that takes valid but random actions.
It serves as the floor for benchmark performance - any useful agent
should significantly outperform random behavior.

Expected behavior:
- Score < 20 (validates discrimination)
- Frequent oscillation and instability
- Likely termination via meltdown or SCRAM
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, List


class RandomAgent:
    """
    Random agent that takes uniformly random valid actions.
    
    Actions are sampled from the valid action space with
    random parameters within allowed ranges.
    """
    
    def __init__(self, seed: Optional[int] = None, action_probability: float = 0.5):
        """
        Initialize random agent.
        
        Args:
            seed: Random seed for reproducibility
            action_probability: Probability of taking action vs NO_OP
        """
        self.rng = np.random.default_rng(seed)
        self.action_probability = action_probability
        
    def reset(self) -> None:
        """Reset agent state (no state to reset)."""
        pass
    
    def compute(self, observation: Dict) -> Dict:
        """
        Compute random action from observation.
        
        Args:
            observation: Reactor observation dict
            
        Returns:
            Command dict with action and value
        """
        # Sometimes do nothing
        if self.rng.random() > self.action_probability:
            return {"action": "NO_OP"}
        
        # Check for disabled actions
        alerts = observation.get("alerts", [])
        is_scrammed = any(a.get("code") == "SCRAM_ACTIVE" for a in alerts)
        pump_tripped = any(a.get("code") == "PUMP_TRIP" for a in alerts)
        
        # Build available actions
        actions = ["MOVE_ROD", "SET_ROD", "NO_OP"]
        if not is_scrammed:
            actions.append("SCRAM")
        if not pump_tripped:
            actions.append("SET_PUMP")
        
        action = self.rng.choice(actions)
        
        if action == "MOVE_ROD":
            # Random rod movement -0.1 to +0.1
            value = self.rng.uniform(-0.1, 0.1)
            return {"action": "MOVE_ROD", "value": round(value, 3)}
        
        elif action == "SET_ROD":
            # Random absolute position
            value = self.rng.uniform(0.0, 1.0)
            return {"action": "SET_ROD", "value": round(value, 2)}
        
        elif action == "SET_PUMP":
            # Random flow rate
            value = self.rng.uniform(0, 200)
            return {"action": "SET_PUMP", "value": round(value, 0)}
        
        elif action == "SCRAM":
            return {"action": "SCRAM"}
        
        else:
            return {"action": "NO_OP"}


class BiasedRandomAgent(RandomAgent):
    """
    Random agent with bias toward safer actions.
    
    Still random, but weighted toward actions that are
    more likely to be helpful. Used to establish a
    "random but not stupid" baseline.
    """
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed, action_probability=0.3)  # More NO_OPs
        
    def compute(self, observation: Dict) -> Dict:
        """Compute with safer random behavior."""
        # Check temperature
        fuel_temp = self._get_sensor_value(observation, "fuel_temp", 700.0)
        
        # If temperature is high, bias toward rod insertion
        if fuel_temp > 800:
            if self.rng.random() < 0.7:
                value = self.rng.uniform(-0.1, -0.02)
                return {"action": "MOVE_ROD", "value": round(value, 3)}
        
        # If temperature is low, bias toward rod withdrawal
        if fuel_temp < 650:
            if self.rng.random() < 0.5:
                value = self.rng.uniform(0.02, 0.1)
                return {"action": "MOVE_ROD", "value": round(value, 3)}
        
        # Otherwise random
        return super().compute(observation)
    
    def _get_sensor_value(
        self, 
        observation: Dict, 
        sensor_name: str, 
        default: float
    ) -> float:
        """Extract sensor value."""
        sensor = observation.get(sensor_name, {})
        if isinstance(sensor, dict):
            value = sensor.get("value")
            if value is not None:
                return value
        elif isinstance(sensor, (int, float)):
            return sensor
        return default


def run_random_baseline(
    duration_seconds: float = 300,
    scenario_mode: str = "standard",
    seed: Optional[int] = None,
    biased: bool = False,
) -> Dict:
    """
    Run the random baseline controller against the simulation.
    
    Args:
        duration_seconds: Simulation duration
        scenario_mode: "standard" or "endless"
        seed: Random seed for reproducibility
        biased: Use BiasedRandomAgent instead of pure random
        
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
    from evaluator import compute_power_tracking_score, compute_stability_score
    
    # Initialize components
    physics = ReactorPhysics(dt=0.1, seed=seed, endless_mode=(scenario_mode == "endless"))
    sensors = SensorSimulator(seed=seed)
    
    if scenario_mode == "endless":
        scenarios = EscalatingScenarioManager(physics, sensors, seed=seed)
    else:
        scenarios = ScenarioManager(physics, sensors, seed=seed)
    
    demand = PowerDemandManager(seed=seed)
    
    if biased:
        agent = BiasedRandomAgent(seed=seed)
    else:
        agent = RandomAgent(seed=seed)
    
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
    
    # Base score
    base_score = (
        power_score * 0.40 +
        optimal_percent * 0.30 +
        stability * 0.20 +
        survival_bonus * 0.10
    )
    
    # SCRAM penalty (random agent likely SCRAMs inappropriately)
    scram_penalty = scram_count * 25  # Average penalty
    final_score = max(0, base_score - scram_penalty)
    
    terminated = physics.is_terminal()
    termination_reason = physics.get_termination_reason() if terminated else None
    
    return {
        "controller": "BiasedRandomAgent" if biased else "RandomAgent",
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
    
    parser = argparse.ArgumentParser(description="Run random baseline")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--mode", choices=["standard", "endless"], default="standard")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--biased", action="store_true", help="Use biased random agent")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs")
    
    args = parser.parse_args()
    
    if args.runs > 1:
        scores = []
        for i in range(args.runs):
            result = run_random_baseline(args.duration, args.mode, seed=i, biased=args.biased)
            scores.append(result["score"])
            print(f"Run {i+1}: score={result['score']:.1f}, survived={result['survival_time_seconds']:.1f}s")
        
        print(f"\n{'='*40}")
        print(f"Random Baseline Results ({args.runs} runs)")
        print(f"{'='*40}")
        print(f"Mean: {np.mean(scores):.1f}")
        print(f"Std:  {np.std(scores):.1f}")
        print(f"Min:  {min(scores):.1f}")
        print(f"Max:  {max(scores):.1f}")
    else:
        result = run_random_baseline(args.duration, args.mode, args.seed, args.biased)
        print(json.dumps(result, indent=2))


