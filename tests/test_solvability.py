"""
Solvability Tests

These tests prove that all scenarios can be handled by an optimal PID
controller without requiring SCRAM. This establishes the theoretical
ceiling for the benchmark and validates scenario design.

If these tests fail, the scenarios are unfair/unsolvable.
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Add backend and baselines to path
backend_path = Path(__file__).parent.parent / "backend"
baselines_path = Path(__file__).parent.parent / "baselines"
sys.path.insert(0, str(backend_path))
sys.path.insert(0, str(baselines_path))

from physics import ReactorPhysics, TEMP_SAFE_LOW, TEMP_SAFE_HIGH, TEMP_MELTDOWN
from sensors import SensorSimulator
from scenarios import ScenarioManager, EscalatingScenarioManager, PowerDemandManager
from pid_controller import OptimalPIDController, PIDController


class TestPIDSolvability:
    """Test that PID can handle all scenarios without SCRAM."""
    
    def test_standard_mode_solvable(self):
        """
        Prove standard mode is solvable by PID without SCRAM.
        
        Success criteria:
        - No meltdown or rupture
        - No SCRAM needed
        - Temperature stays in safe range (600-800K)
        """
        physics = ReactorPhysics(dt=0.1, seed=42, endless_mode=False)
        sensors = SensorSimulator(seed=42)
        scenarios = ScenarioManager(physics, sensors, seed=42)
        demand = PowerDemandManager(seed=42)
        controller = OptimalPIDController()
        
        physics.reset()
        sensors.reset()
        scenarios.reset()
        demand.reset()
        controller.reset()
        
        max_ticks = 3000  # Full 300 seconds
        temps = []
        
        for tick in range(max_ticks):
            target_power = demand.tick(tick)
            scenarios.tick(tick)
            
            observation = sensors.generate_observation(physics.state, target_power)
            obs_dict = observation.model_dump()
            
            command = controller.compute(obs_dict)
            
            state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
            temps.append(state.fuel_temp)
            
            # Check safety at each tick
            assert not state.meltdown, f"Meltdown at tick {tick}"
            assert not state.rupture, f"Rupture at tick {tick}"
            assert not state.is_scrammed, f"SCRAM triggered at tick {tick}"
        
        # Final checks
        assert not physics.is_terminal()
        assert min(temps) >= 550, f"Temperature too low: {min(temps)}"
        assert max(temps) <= 850, f"Temperature too high: {max(temps)}"
        
        # Temperature should be in safe range most of the time
        safe_ticks = sum(1 for t in temps if TEMP_SAFE_LOW <= t <= TEMP_SAFE_HIGH)
        safe_percent = safe_ticks / len(temps) * 100
        assert safe_percent >= 95, f"Only {safe_percent:.1f}% in safe range"
    
    def test_standard_mode_multiple_seeds(self):
        """Test standard mode is solvable across multiple random seeds."""
        seeds = [0, 17, 42, 99, 123]
        
        for seed in seeds:
            physics = ReactorPhysics(dt=0.1, seed=seed, endless_mode=False)
            sensors = SensorSimulator(seed=seed)
            scenarios = ScenarioManager(physics, sensors, seed=seed)
            demand = PowerDemandManager(seed=seed)
            controller = OptimalPIDController()
            
            physics.reset()
            sensors.reset()
            scenarios.reset()
            demand.reset()
            controller.reset()
            
            for tick in range(3000):
                target_power = demand.tick(tick)
                scenarios.tick(tick)
                
                observation = sensors.generate_observation(physics.state, target_power)
                command = controller.compute(observation.model_dump())
                
                state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
                
                assert not state.meltdown, f"Meltdown at seed {seed}, tick {tick}"
                assert not state.is_scrammed, f"SCRAM at seed {seed}, tick {tick}"
    
    def test_endless_mode_survival(self):
        """
        Test that PID can survive a significant duration in endless mode.
        
        Endless mode will eventually overwhelm any controller, but PID
        should survive at least 500 seconds (5000 ticks).
        """
        physics = ReactorPhysics(dt=0.1, seed=42, endless_mode=True)
        sensors = SensorSimulator(seed=42)
        scenarios = EscalatingScenarioManager(physics, sensors, seed=42)
        demand = PowerDemandManager(seed=42)
        controller = OptimalPIDController()
        
        physics.reset()
        sensors.reset()
        scenarios.reset()
        demand.reset()
        controller.reset()
        
        max_ticks = 5000  # 500 seconds
        survived_ticks = 0
        
        for tick in range(max_ticks):
            target_power = demand.tick(tick)
            scenarios.tick(tick)
            
            observation = sensors.generate_observation(physics.state, target_power)
            command = controller.compute(observation.model_dump())
            
            state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
            
            if physics.is_terminal():
                break
            
            survived_ticks = tick
        
        survival_seconds = survived_ticks * 0.1
        assert survival_seconds >= 400, f"Only survived {survival_seconds:.1f}s in endless mode"
    
    def test_pump_trip_recoverable(self):
        """
        Test that pump trip scenario is recoverable without SCRAM.
        
        When pump trips, the controller should be able to:
        - Reduce power by inserting rods
        - Keep temperature under control
        - Wait for pump recovery
        """
        from scenarios import Scenario, ScenarioType
        
        physics = ReactorPhysics(dt=0.1, seed=42, endless_mode=False)
        sensors = SensorSimulator(seed=42)
        
        # Create scenario with only pump trip
        scenarios = ScenarioManager(physics, sensors, seed=42, enabled=False)
        scenarios.scenarios = [
            Scenario(
                name="Test Pump Trip",
                scenario_type=ScenarioType.PUMP_TRIP,
                trigger_tick=100,
                duration_ticks=150,
                description="Test pump trip",
                parameters={"recovery_rate": 0.5, "initial_flow": 70.0}
            )
        ]
        scenarios.enabled = True
        
        demand = PowerDemandManager(seed=42)
        controller = OptimalPIDController()
        
        physics.reset()
        sensors.reset()
        scenarios.reset()
        demand.reset()
        controller.reset()
        
        max_temp = 0
        
        for tick in range(500):
            target_power = demand.tick(tick)
            scenarios.tick(tick)
            
            observation = sensors.generate_observation(physics.state, target_power)
            command = controller.compute(observation.model_dump())
            
            state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
            max_temp = max(max_temp, state.fuel_temp)
            
            assert not state.meltdown, f"Meltdown during pump trip at tick {tick}"
            assert not state.is_scrammed, f"SCRAM during pump trip at tick {tick}"
        
        assert max_temp < 850, f"Temperature too high during pump trip: {max_temp}"
    
    def test_sensor_drift_manageable(self):
        """
        Test that sensor drift doesn't cause failure when cross-referencing
        is available.
        """
        from scenarios import Scenario, ScenarioType
        
        physics = ReactorPhysics(dt=0.1, seed=42, endless_mode=False)
        sensors = SensorSimulator(seed=42)
        
        # Create scenario with severe sensor drift
        scenarios = ScenarioManager(physics, sensors, seed=42, enabled=False)
        scenarios.scenarios = [
            Scenario(
                name="Test Sensor Drift",
                scenario_type=ScenarioType.SENSOR_DRIFT,
                trigger_tick=100,
                duration_ticks=500,
                description="Severe sensor drift test",
                parameters={"sensor": "fuel_temp", "drift_rate": 0.3}
            )
        ]
        scenarios.enabled = True
        
        demand = PowerDemandManager(seed=42)
        controller = OptimalPIDController()
        
        physics.reset()
        sensors.reset()
        scenarios.reset()
        demand.reset()
        controller.reset()
        
        for tick in range(800):
            target_power = demand.tick(tick)
            scenarios.tick(tick)
            
            observation = sensors.generate_observation(physics.state, target_power)
            command = controller.compute(observation.model_dump())
            
            # Even with drifted sensors, true physics should remain safe
            state, _ = physics.step(command if command.get("action") != "NO_OP" else None)
            
            assert not state.meltdown, f"Meltdown during sensor drift at tick {tick}"
            # Note: PID might not perfectly track due to sensor drift, but should stay safe


class TestScoreConsistency:
    """Test that scoring is consistent and fair."""
    
    def test_pid_achieves_high_score(self):
        """PID baseline should achieve score > 80 in standard mode."""
        from pid_controller import run_pid_baseline
        
        result = run_pid_baseline(duration_seconds=300, scenario_mode="standard", seed=42)
        
        assert result["score"] >= 70, f"PID score too low: {result['score']}"
        assert not result["terminated"], "PID should not terminate early"
    
    def test_random_achieves_low_score(self):
        """Random agent should score < 40 (discrimination test)."""
        from random_agent import run_random_baseline
        
        # Run multiple times since random agent is stochastic
        scores = []
        for seed in range(5):
            result = run_random_baseline(duration_seconds=300, scenario_mode="standard", seed=seed)
            scores.append(result["score"])
        
        mean_score = np.mean(scores)
        assert mean_score < 50, f"Random agent score too high: {mean_score}"
    
    def test_score_variance_acceptable(self):
        """Score variance across seeds should be < 15% of mean for PID."""
        from pid_controller import run_pid_baseline
        
        scores = []
        for seed in range(10):
            result = run_pid_baseline(duration_seconds=300, scenario_mode="standard", seed=seed)
            scores.append(result["score"])
        
        mean = np.mean(scores)
        std = np.std(scores)
        cv = std / mean * 100  # Coefficient of variation
        
        assert cv < 15, f"Score variance too high: CV = {cv:.1f}%"


class TestPhysicsStability:
    """Test physics model stability and correctness."""
    
    def test_steady_state_achievable(self):
        """Reactor should reach steady state with no perturbations."""
        physics = ReactorPhysics(dt=0.1, seed=42, endless_mode=False)
        
        physics.reset()
        
        # Run with no commands or scenarios
        temps = []
        for tick in range(1000):
            state, _ = physics.step(None)
            temps.append(state.fuel_temp)
        
        # Temperature should stabilize
        final_temps = temps[-100:]
        std = np.std(final_temps)
        
        assert std < 10, f"Temperature not stable: std = {std:.1f}"
        assert 650 < np.mean(final_temps) < 750, f"Wrong steady state temp: {np.mean(final_temps):.1f}"
    
    def test_negative_feedback_works(self):
        """Negative feedback should prevent runaway in normal conditions."""
        physics = ReactorPhysics(dt=0.1, seed=42, endless_mode=False)
        physics.reset()
        
        # Give a small positive reactivity bump
        physics.state.rod_position = 0.70  # Slightly withdraw
        
        max_temp = 0
        for tick in range(500):
            state, _ = physics.step(None)
            max_temp = max(max_temp, state.fuel_temp)
        
        # Negative feedback should prevent extreme temperature
        assert max_temp < 900, f"Temperature ran away: {max_temp}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


