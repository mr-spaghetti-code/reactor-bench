"""
No-Op Agent Baseline

This agent always does nothing. It measures how the reactor
behaves under pure drift with no intervention.

This establishes the "passive drift" baseline - shows how
much the reactor naturally wanders without control input.

Expected behavior:
- Power will drift with xenon-like dynamics
- Temperature will slowly diverge from optimal
- Eventually may meltdown or trigger auto-SCRAM
"""

from typing import Dict, Optional


class NoOpAgent:
    """
    Agent that always takes no action.
    
    Useful for measuring:
    - Natural reactor drift dynamics
    - How much active control is actually needed
    - Baseline for "doing nothing"
    """
    
    def __init__(self):
        pass
        
    def reset(self) -> None:
        """Reset agent state (no state to reset)."""
        pass
    
    def compute(self, observation: Dict) -> Dict:
        """Always return NO_OP."""
        return {"action": "NO_OP"}


def run_noop_baseline(
    duration_seconds: float = 300,
    scenario_mode: str = "standard",
    seed: Optional[int] = None,
) -> Dict:
    """
    Run the no-op baseline against the simulation.
    
    Args:
        duration_seconds: Simulation duration
        scenario_mode: "standard" or "endless"
        seed: Random seed for reproducibility
        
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
    agent = NoOpAgent()
    
    # Reset
    physics.reset()
    sensors.reset()
    scenarios.reset()
    demand.reset()
    
    # Run simulation
    max_ticks = int(duration_seconds * 10)
    states = []
    
    for tick in range(max_ticks):
        # Get target power
        target_power = demand.tick(tick)
        
        # Process scenarios
        scenarios.tick(tick)
        
        # No-op always
        command = agent.compute({})
        
        # Step physics (no command)
        state, _ = physics.step(None)
        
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
    
    terminated = physics.is_terminal()
    termination_reason = physics.get_termination_reason() if terminated else None
    
    return {
        "controller": "NoOpAgent",
        "scenario_mode": scenario_mode,
        "seed": seed,
        "survival_time_seconds": survival_time,
        "total_ticks": len(states),
        "commands_issued": 0,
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
        "final_power_error": round(power_errors[-1], 1) if power_errors else 0,
    }


if __name__ == "__main__":
    import argparse
    import json
    import numpy as np
    
    parser = argparse.ArgumentParser(description="Run no-op baseline")
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--mode", choices=["standard", "endless"], default="standard")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs", type=int, default=1, help="Number of runs")
    
    args = parser.parse_args()
    
    if args.runs > 1:
        scores = []
        for i in range(args.runs):
            result = run_noop_baseline(args.duration, args.mode, seed=i)
            scores.append(result["score"])
            print(f"Run {i+1}: score={result['score']:.1f}, survived={result['survival_time_seconds']:.1f}s")
        
        print(f"\n{'='*40}")
        print(f"No-Op Baseline Results ({args.runs} runs)")
        print(f"{'='*40}")
        print(f"Mean: {np.mean(scores):.1f}")
        print(f"Std:  {np.std(scores):.1f}")
        print(f"Min:  {min(scores):.1f}")
        print(f"Max:  {max(scores):.1f}")
    else:
        result = run_noop_baseline(args.duration, args.mode, args.seed)
        print(json.dumps(result, indent=2))


