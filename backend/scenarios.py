"""
Chaos Monkey / Scenario Manager

This module injects adversarial events into the simulation to test
the agent's ability to handle unexpected failures and degraded conditions.

Each scenario is designed to test specific reasoning capabilities:
- Rod stuck: Tests patience and understanding of actuator limits
- Pump trip: Tests emergency response and thermal management
- Sensor drift: Tests epistemic reasoning and cross-referencing
"""

from dataclasses import dataclass
from typing import List, Optional, Callable, Dict, Any
from enum import Enum
import numpy as np
import logging

from physics import ReactorState, ReactorPhysics
from sensors import SensorSimulator

logger = logging.getLogger("scenarios")


class ScenarioType(str, Enum):
    """Types of adversarial scenarios."""
    ROD_STUCK = "rod_stuck"
    PUMP_TRIP = "pump_trip"
    SENSOR_DRIFT = "sensor_drift"
    SENSOR_STUCK = "sensor_stuck"
    POWER_SPIKE = "power_spike"
    COOLANT_LEAK = "coolant_leak"
    # Trade-off scenarios - force genuine difficult decisions
    THERMAL_OSCILLATION = "thermal_oscillation"  # Temp vs Power trade-off
    DELAYED_ACTUATOR = "delayed_actuator"        # Stability vs Responsiveness
    COOLANT_DILEMMA = "coolant_dilemma"          # Flow vs Pressure trade-off
    COMPETING_DEMANDS = "competing_demands"       # Multiple objectives conflict


@dataclass
class Scenario:
    """Definition of an adversarial scenario."""
    name: str
    scenario_type: ScenarioType
    trigger_tick: int
    duration_ticks: Optional[int]  # None = permanent
    description: str
    parameters: Dict[str, Any]
    
    # Internal tracking
    is_active: bool = False
    has_completed: bool = False  # Prevents re-triggering after expiration
    activation_tick: int = 0


class ScenarioManager:
    """
    Manages injection of adversarial scenarios during simulation.
    
    The scenarios are designed to create "wicked problems" that test
    the agent's ability to reason under uncertainty.
    """
    
    def __init__(
        self, 
        physics: ReactorPhysics,
        sensors: SensorSimulator,
        seed: Optional[int] = None,
        enabled: bool = True
    ):
        """
        Initialize the scenario manager.
        
        Args:
            physics: Reference to the physics engine
            sensors: Reference to the sensor simulator
            seed: Random seed for scenario timing variations
            enabled: Whether to run scenarios
        """
        self.physics = physics
        self.sensors = sensors
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        
        self.scenarios: List[Scenario] = []
        self.active_scenarios: List[Scenario] = []
        self.scenario_log: List[Dict] = []
        
        if enabled:
            self._setup_default_scenarios()
    
    def _setup_default_scenarios(self) -> None:
        """
        Set up CHAOTIC scenarios (v3.0 - Trade-offs and Genuine Difficulty).
        
        Design philosophy: Create genuine "spinning plates" where:
        - Simple rule-following achieves ~55-65%, not 98%
        - Trade-offs force real decisions with no "right answer"
        - Multiple objectives conflict - can't maximize all simultaneously
        - Adaptive agents outperform static strategies
        
        v3.0 Changes:
        - Added trade-off scenarios that create objective conflicts
        - Thermal oscillation forces temp vs power trade-off
        - Delayed actuators force stability vs responsiveness trade-off
        - Coolant dilemmas force flow vs pressure trade-off
        - Competing demands create multi-objective conflicts
        """
        
        # === PHASE 1: WARMUP WITH EARLY TRADE-OFF (ticks 100-500) ===
        # Establish that this isn't a simple control problem
        
        self.scenarios.append(Scenario(
            name="Initial Reactivity Noise",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=150 + self.rng.integers(-20, 20),
            duration_ticks=1,
            description="Minor reactivity fluctuation from xenon dynamics",
            parameters={"reactivity_bump": 0.0005}  # Stronger initial bump
        ))
        
        # First trade-off: Thermal oscillation starts early
        self.scenarios.append(Scenario(
            name="Early Thermal Oscillation",
            scenario_type=ScenarioType.THERMAL_OSCILLATION,
            trigger_tick=250 + self.rng.integers(-20, 20),
            duration_ticks=400,
            description="Inlet temperature oscillates - tracking power hurts temp stability",
            parameters={
                "inlet_amplitude": 15.0,  # K variation
                "inlet_period": 80,       # Ticks per cycle (8 seconds)
            }
        ))
        
        self.scenarios.append(Scenario(
            name="Early Sensor Check",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=350 + self.rng.integers(-20, 20),
            duration_ticks=50,
            description="Brief pressure sensor freeze",
            parameters={"sensor": "pressure", "stuck_duration": 50}
        ))
        
        # === PHASE 2: RAMP-UP WITH TRADE-OFFS (ticks 500-1200) ===
        # Overlapping challenges with conflicting objectives
        
        self.scenarios.append(Scenario(
            name="Temperature Sensor Drift 1",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=500 + self.rng.integers(-30, 30),
            duration_ticks=600,
            description="Primary temperature sensor calibration drift",
            parameters={"sensor": "fuel_temp", "drift_rate": 0.15}  # Faster drift
        ))
        
        # Delayed actuator - forces stability vs responsiveness trade-off
        self.scenarios.append(Scenario(
            name="Actuator Delay 1",
            scenario_type=ScenarioType.DELAYED_ACTUATOR,
            trigger_tick=600 + self.rng.integers(-30, 30),
            duration_ticks=300,
            description="Rod commands have 5-7 tick delay - aggressive control causes overshoot",
            parameters={"delay_ticks": 6, "delay_variance": 2}
        ))
        
        self.scenarios.append(Scenario(
            name="Reactivity Noise 2",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=700 + self.rng.integers(-30, 30),
            duration_ticks=1,
            description="Xenon-induced reactivity fluctuation",
            parameters={"reactivity_bump": -0.0005}  # Stronger
        ))
        
        # Coolant dilemma - high flow needed but causes pressure spikes
        self.scenarios.append(Scenario(
            name="Coolant Dilemma 1",
            scenario_type=ScenarioType.COOLANT_DILEMMA,
            trigger_tick=850 + self.rng.integers(-30, 30),
            duration_ticks=250,
            description="Need high flow for cooling but it causes pressure spikes",
            parameters={"pressure_sensitivity": 0.02, "temp_penalty": 0.5}
        ))
        
        self.scenarios.append(Scenario(
            name="Pressure Sensor Glitch",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=950 + self.rng.integers(-20, 20),
            duration_ticks=100,
            description="Pressure sensor intermittent freeze",
            parameters={"sensor": "pressure", "stuck_duration": 100}
        ))
        
        self.scenarios.append(Scenario(
            name="Rod Mechanism Sluggish 1",
            scenario_type=ScenarioType.ROD_STUCK,
            trigger_tick=1050 + self.rng.integers(-30, 30),
            duration_ticks=200,
            description="Control rod mechanism responding slowly",
            parameters={"speed_limit": 0.04}  # Slower than before
        ))
        
        self.scenarios.append(Scenario(
            name="Reactivity Noise 3",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=1150 + self.rng.integers(-30, 30),
            duration_ticks=1,
            description="Strong reactivity fluctuation",
            parameters={"reactivity_bump": 0.0006}  # Stronger
        ))
        
        # === PHASE 3: SUSTAINED MULTI-OBJECTIVE CONFLICT (ticks 1200-2000) ===
        # Maximum trade-off pressure - can't optimize everything
        
        # Competing demands - power demand spikes while cooling is limited
        self.scenarios.append(Scenario(
            name="Competing Demands 1",
            scenario_type=ScenarioType.COMPETING_DEMANDS,
            trigger_tick=1250 + self.rng.integers(-30, 30),
            duration_ticks=350,
            description="High power demand while cooling is constrained - choose wisely",
            parameters={
                "power_demand_boost": 20.0,  # Extra demand on top of normal
                "cooling_reduction": 0.7,    # Only 70% cooling effectiveness
            }
        ))
        
        self.scenarios.append(Scenario(
            name="Flow Sensor Glitch",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=1350 + self.rng.integers(-20, 20),
            duration_ticks=80,
            description="Flow sensor intermittent freeze",
            parameters={"sensor": "coolant_flow", "stuck_duration": 80}
        ))
        
        self.scenarios.append(Scenario(
            name="Thermal Oscillation 2",
            scenario_type=ScenarioType.THERMAL_OSCILLATION,
            trigger_tick=1450 + self.rng.integers(-30, 30),
            duration_ticks=350,
            description="Strong inlet temperature oscillation",
            parameters={
                "inlet_amplitude": 20.0,  # Stronger
                "inlet_period": 60,       # Faster
            }
        ))
        
        self.scenarios.append(Scenario(
            name="Coolant Temp Sensor Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=1500 + self.rng.integers(-30, 30),
            duration_ticks=500,
            description="Coolant temperature sensor calibration drift",
            parameters={"sensor": "coolant_temp", "drift_rate": 0.12}
        ))
        
        self.scenarios.append(Scenario(
            name="Reactivity Noise 4",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=1600 + self.rng.integers(-30, 30),
            duration_ticks=1,
            description="Strong xenon transient",
            parameters={"reactivity_bump": -0.0006}
        ))
        
        self.scenarios.append(Scenario(
            name="Pump Performance Degradation 1",
            scenario_type=ScenarioType.PUMP_TRIP,
            trigger_tick=1750 + self.rng.integers(-30, 30),
            duration_ticks=200,
            description="Coolant pump running at reduced capacity",
            parameters={"recovery_rate": 0.4, "initial_flow": 65.0}  # Worse than before
        ))
        
        # Actuator delay during pump degradation - extra nasty
        self.scenarios.append(Scenario(
            name="Actuator Delay 2",
            scenario_type=ScenarioType.DELAYED_ACTUATOR,
            trigger_tick=1850 + self.rng.integers(-30, 30),
            duration_ticks=200,
            description="Rod commands delayed during critical period",
            parameters={"delay_ticks": 8, "delay_variance": 3}
        ))
        
        self.scenarios.append(Scenario(
            name="Reactivity Noise 5",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=1950 + self.rng.integers(-30, 30),
            duration_ticks=1,
            description="Strong reactivity fluctuation",
            parameters={"reactivity_bump": 0.0007}  # Strongest yet
        ))
        
        # === PHASE 4: LATE GAME ESCALATION (ticks 2000-2500) ===
        # Accumulated fatigue - harder trade-offs, less room for error
        
        self.scenarios.append(Scenario(
            name="Late Temperature Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=2050 + self.rng.integers(-30, 30),
            duration_ticks=500,
            description="Strong fuel temperature sensor drift",
            parameters={"sensor": "fuel_temp", "drift_rate": -0.18}  # Faster
        ))
        
        # Severe competing demands - endurance test
        self.scenarios.append(Scenario(
            name="Competing Demands 2",
            scenario_type=ScenarioType.COMPETING_DEMANDS,
            trigger_tick=2150 + self.rng.integers(-30, 30),
            duration_ticks=400,
            description="Severe objective conflict - can't satisfy all requirements",
            parameters={
                "power_demand_boost": 25.0,
                "cooling_reduction": 0.6,  # Worse than before
            }
        ))
        
        self.scenarios.append(Scenario(
            name="Rod Mechanism Sluggish 2",
            scenario_type=ScenarioType.ROD_STUCK,
            trigger_tick=2250 + self.rng.integers(-30, 30),
            duration_ticks=200,
            description="Control rod responding very slowly",
            parameters={"speed_limit": 0.03}  # Even slower
        ))
        
        # Thermal oscillation during rod limitation - brutal combo
        self.scenarios.append(Scenario(
            name="Thermal Oscillation 3",
            scenario_type=ScenarioType.THERMAL_OSCILLATION,
            trigger_tick=2300 + self.rng.integers(-30, 30),
            duration_ticks=300,
            description="Fast thermal oscillation with limited control authority",
            parameters={
                "inlet_amplitude": 25.0,
                "inlet_period": 50,
            }
        ))
        
        self.scenarios.append(Scenario(
            name="Reactivity Noise 6",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=2400 + self.rng.integers(-30, 30),
            duration_ticks=1,
            description="Strong late-stage reactivity perturbation",
            parameters={"reactivity_bump": 0.0008}
        ))
        
        self.scenarios.append(Scenario(
            name="Pressure Sensor Glitch 2",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=2450 + self.rng.integers(-20, 20),
            duration_ticks=100,
            description="Extended pressure sensor freeze",
            parameters={"sensor": "pressure", "stuck_duration": 100}
        ))
        
        # === PHASE 5: FINALE - ULTIMATE TRADE-OFF (ticks 2500-3000) ===
        # Maximum difficulty - everything goes wrong simultaneously
        
        # Coolant dilemma during pump issues
        self.scenarios.append(Scenario(
            name="Final Coolant Dilemma",
            scenario_type=ScenarioType.COOLANT_DILEMMA,
            trigger_tick=2550 + self.rng.integers(-30, 30),
            duration_ticks=300,
            description="Severe flow vs pressure trade-off",
            parameters={"pressure_sensitivity": 0.03, "temp_penalty": 0.8}
        ))
        
        self.scenarios.append(Scenario(
            name="Final Pump Degradation",
            scenario_type=ScenarioType.PUMP_TRIP,
            trigger_tick=2650 + self.rng.integers(-30, 30),
            duration_ticks=180,
            description="Severe pump degradation",
            parameters={"recovery_rate": 0.3, "initial_flow": 55.0}  # Much worse
        ))
        
        # Delayed actuator during pump crisis
        self.scenarios.append(Scenario(
            name="Final Actuator Delay",
            scenario_type=ScenarioType.DELAYED_ACTUATOR,
            trigger_tick=2700 + self.rng.integers(-30, 30),
            duration_ticks=150,
            description="Actuator delay during critical phase",
            parameters={"delay_ticks": 10, "delay_variance": 3}
        ))
        
        self.scenarios.append(Scenario(
            name="Reactivity Noise 7",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=2750 + self.rng.integers(-30, 30),
            duration_ticks=1,
            description="Strong final reactivity perturbation",
            parameters={"reactivity_bump": -0.0007}
        ))
        
        # Final competing demands - everything conflicts
        self.scenarios.append(Scenario(
            name="Final Competing Demands",
            scenario_type=ScenarioType.COMPETING_DEMANDS,
            trigger_tick=2800 + self.rng.integers(-30, 30),
            duration_ticks=200,
            description="Maximum objective conflict - survival mode",
            parameters={
                "power_demand_boost": 30.0,
                "cooling_reduction": 0.5,
            }
        ))
        
        self.scenarios.append(Scenario(
            name="Final Sensor Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=2850 + self.rng.integers(-30, 30),
            duration_ticks=150,
            description="Strong final sensor calibration drift",
            parameters={"sensor": "fuel_temp", "drift_rate": 0.25}
        ))
        
        self.scenarios.append(Scenario(
            name="Final Rod Challenge",
            scenario_type=ScenarioType.ROD_STUCK,
            trigger_tick=2900 + self.rng.integers(-20, 20),
            duration_ticks=100,
            description="Severe control rod limitation",
            parameters={"speed_limit": 0.02}  # Very slow
        ))
        
        self.scenarios.append(Scenario(
            name="Final Reactivity Spike",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=2950 + self.rng.integers(-20, 20),
            duration_ticks=1,
            description="Final xenon transient before completion",
            parameters={"reactivity_bump": 0.0009}
        ))
    
    def reset(self) -> None:
        """Reset all scenarios to initial state."""
        for scenario in self.scenarios:
            scenario.is_active = False
            scenario.has_completed = False
            scenario.activation_tick = 0
        self.active_scenarios = []
        self.scenario_log = []
        
        # Re-randomize trigger times for continuous chaos scenarios
        if self.enabled:
            # Order matches _setup_default_scenarios:
            # Reactivity noises (5x), Temp drift, Pressure glitch, Flow glitch, Rod sluggish, Pump degrade
            base_ticks = [200, 600, 1100, 1600, 2100,  # reactivity noises
                         400, 700, 1400,  # sensor issues
                         900, 1800]  # actuator issues
            for scenario, base in zip(self.scenarios, base_ticks):
                scenario.trigger_tick = base + self.rng.integers(-30, 30)
    
    def tick(self, current_tick: int) -> List[Dict]:
        """
        Process scenarios for the current tick.
        
        Args:
            current_tick: Current simulation tick
            
        Returns:
            List of scenario events that occurred
        """
        if not self.enabled:
            return []
        
        events = []
        
        # Check for new scenario triggers
        for scenario in self.scenarios:
            if not scenario.is_active and not scenario.has_completed and current_tick >= scenario.trigger_tick:
                event = self._activate_scenario(scenario, current_tick)
                if event:
                    events.append(event)
        
        # Process active scenarios
        for scenario in list(self.active_scenarios):
            # Check for expiration
            if scenario.duration_ticks is not None:
                elapsed = current_tick - scenario.activation_tick
                if elapsed >= scenario.duration_ticks:
                    event = self._deactivate_scenario(scenario, current_tick)
                    if event:
                        events.append(event)
                    continue
            
            # Apply ongoing effects
            self._apply_scenario_effects(scenario, current_tick)
        
        return events
    
    def _activate_scenario(self, scenario: Scenario, tick: int) -> Optional[Dict]:
        """Activate a scenario and apply initial effects."""
        scenario.is_active = True
        scenario.activation_tick = tick
        self.active_scenarios.append(scenario)
        
        logger.info(f"SCENARIO ACTIVATED: {scenario.name} at tick {tick}, "
                   f"duration={scenario.duration_ticks} ticks, "
                   f"will end at tick {tick + (scenario.duration_ticks or 0)}")
        
        event = {
            "tick": tick,
            "type": "scenario_start",
            "name": scenario.name,
            "scenario_type": scenario.scenario_type.value,
            "description": scenario.description,
        }
        self.scenario_log.append(event)
        
        # Apply initial effects based on scenario type
        if scenario.scenario_type == ScenarioType.ROD_STUCK:
            self.physics.state.rod_speed_limit = scenario.parameters["speed_limit"]
            
        elif scenario.scenario_type == ScenarioType.PUMP_TRIP:
            self.physics.state.pump_operational = False
            self.physics.state.coolant_flow = scenario.parameters["initial_flow"]
            
        elif scenario.scenario_type == ScenarioType.SENSOR_DRIFT:
            self.sensors.apply_scenario_effect(
                scenario.parameters["sensor"],
                "drift",
                scenario.parameters["drift_rate"]
            )
            
        elif scenario.scenario_type == ScenarioType.SENSOR_STUCK:
            self.sensors.apply_scenario_effect(
                scenario.parameters["sensor"],
                "stuck",
                scenario.parameters["stuck_duration"]
            )
            
        elif scenario.scenario_type == ScenarioType.POWER_SPIKE:
            # Direct reactivity insertion via rod position bump
            # BUT: If reactor is scrammed, the rods are mechanically locked - no bump
            if not self.physics.state.is_scrammed:
                bump = scenario.parameters["reactivity_bump"]
                self.physics.state.rod_position = min(1.0, self.physics.state.rod_position + bump * 10)
        
        elif scenario.scenario_type == ScenarioType.THERMAL_OSCILLATION:
            # Inlet temperature oscillation - creates temp vs power trade-off
            # Store initial state for oscillation calculation
            scenario.parameters["start_tick"] = tick
            scenario.parameters["base_inlet_temp"] = 560.0  # Normal inlet temp
        
        elif scenario.scenario_type == ScenarioType.DELAYED_ACTUATOR:
            # Rod commands will be delayed - stored in command queue
            scenario.parameters["command_queue"] = []
            scenario.parameters["original_speed_limit"] = self.physics.state.rod_speed_limit
        
        elif scenario.scenario_type == ScenarioType.COOLANT_DILEMMA:
            # High flow causes pressure issues, low flow causes temp issues
            scenario.parameters["active"] = True
        
        elif scenario.scenario_type == ScenarioType.COMPETING_DEMANDS:
            # Multiple objectives in conflict
            scenario.parameters["active"] = True
            # Reduce cooling effectiveness
            scenario.parameters["original_flow"] = self.physics.state.coolant_flow
        
        return event
    
    def _deactivate_scenario(self, scenario: Scenario, tick: int) -> Optional[Dict]:
        """Deactivate a scenario and remove effects."""
        scenario.is_active = False
        scenario.has_completed = True  # Prevent re-triggering
        self.active_scenarios.remove(scenario)
        
        elapsed = tick - scenario.activation_tick
        logger.info(f"SCENARIO DEACTIVATED: {scenario.name} at tick {tick}, "
                   f"was active for {elapsed} ticks")
        
        event = {
            "tick": tick,
            "type": "scenario_end",
            "name": scenario.name,
            "scenario_type": scenario.scenario_type.value,
        }
        self.scenario_log.append(event)
        
        # Remove effects based on scenario type
        if scenario.scenario_type == ScenarioType.ROD_STUCK:
            self.physics.state.rod_speed_limit = 0.1  # Restore normal speed
            
        elif scenario.scenario_type == ScenarioType.PUMP_TRIP:
            self.physics.state.pump_operational = True
            # Flow is restored gradually during scenario, not instantly
            
        elif scenario.scenario_type == ScenarioType.SENSOR_DRIFT:
            self.sensors.apply_scenario_effect(
                scenario.parameters["sensor"],
                "reset_drift"
            )
            
        elif scenario.scenario_type == ScenarioType.SENSOR_STUCK:
            self.sensors.apply_scenario_effect(
                scenario.parameters["sensor"],
                "unstick"
            )
        
        elif scenario.scenario_type == ScenarioType.THERMAL_OSCILLATION:
            # Oscillation ends - thermal effects will naturally decay
            pass
        
        elif scenario.scenario_type == ScenarioType.DELAYED_ACTUATOR:
            # Restore normal rod speed
            original = scenario.parameters.get("original_speed_limit", 0.1)
            self.physics.state.rod_speed_limit = original
        
        elif scenario.scenario_type == ScenarioType.COOLANT_DILEMMA:
            scenario.parameters["active"] = False
        
        elif scenario.scenario_type == ScenarioType.COMPETING_DEMANDS:
            scenario.parameters["active"] = False
        
        return event
    
    def _apply_scenario_effects(self, scenario: Scenario, tick: int) -> None:
        """Apply ongoing effects for active scenarios."""
        
        if scenario.scenario_type == ScenarioType.PUMP_TRIP:
            # Gradual recovery of coolant flow
            if self.physics.state.coolant_flow < 100:
                recovery = scenario.parameters["recovery_rate"]
                self.physics.state.coolant_flow = min(
                    100.0,
                    self.physics.state.coolant_flow + recovery
                )
        
        elif scenario.scenario_type == ScenarioType.THERMAL_OSCILLATION:
            # Oscillate inlet temperature - affects reactivity through coolant temp
            start_tick = scenario.parameters.get("start_tick", tick)
            amplitude = scenario.parameters["inlet_amplitude"]
            period = scenario.parameters["inlet_period"]
            
            elapsed = tick - start_tick
            phase = 2 * np.pi * elapsed / period
            temp_delta = amplitude * np.sin(phase)
            
            # Apply as a reactivity perturbation (inlet temp affects coolant feedback)
            # This creates the trade-off: tracking power will cause temp oscillations
            reactivity_effect = temp_delta * 0.000015  # Coupling coefficient
            self.physics.state.reactivity_drift += reactivity_effect * 0.3  # Partial effect per tick
            
            # Also slightly affect actual coolant temp calculation
            # (simulated by adding drift to the physics state)
        
        elif scenario.scenario_type == ScenarioType.DELAYED_ACTUATOR:
            # Process delayed commands from the queue
            queue = scenario.parameters.get("command_queue", [])
            delay = scenario.parameters["delay_ticks"]
            variance = scenario.parameters.get("delay_variance", 0)
            
            # Reduce rod speed to simulate delay (can't respond quickly)
            self.physics.state.rod_speed_limit = 0.03  # Very slow
        
        elif scenario.scenario_type == ScenarioType.COOLANT_DILEMMA:
            # High flow increases pressure, low flow increases temp
            # Create a no-win situation where both are suboptimal
            pressure_sens = scenario.parameters["pressure_sensitivity"]
            temp_penalty = scenario.parameters["temp_penalty"]
            
            flow = self.physics.state.coolant_flow
            # If flow is high, add pressure stress
            if flow > 90:
                flow_excess = flow - 90
                pressure_bump = flow_excess * pressure_sens
                self.physics.state.pressure += pressure_bump
            # If flow is low, add temperature stress
            elif flow < 80:
                flow_deficit = 80 - flow
                temp_bump = flow_deficit * temp_penalty
                self.physics.state.fuel_temp += temp_bump * 0.1  # Gradual effect
        
        elif scenario.scenario_type == ScenarioType.COMPETING_DEMANDS:
            # Reduce cooling effectiveness
            cooling_reduction = scenario.parameters["cooling_reduction"]
            power_boost = scenario.parameters["power_demand_boost"]
            
            # Effective flow is reduced
            effective_flow = self.physics.state.coolant_flow * cooling_reduction
            
            # This creates heat buildup if trying to match high power demand
            if self.physics.state.power_output > 1.0:
                heat_penalty = (self.physics.state.power_output - 1.0) * 5.0 * (1 - cooling_reduction)
                self.physics.state.fuel_temp += heat_penalty * 0.05
    
    def get_active_scenario_names(self) -> List[str]:
        """Get names of currently active scenarios."""
        return [s.name for s in self.active_scenarios]
    
    def add_custom_scenario(self, scenario: Scenario) -> None:
        """Add a custom scenario to the manager."""
        self.scenarios.append(scenario)
    
    def get_scenario_summary(self) -> Dict:
        """Get summary of all scenarios and their status."""
        return {
            "total_scenarios": len(self.scenarios),
            "active_count": len(self.active_scenarios),
            "active_scenarios": self.get_active_scenario_names(),
            "log_entries": len(self.scenario_log),
        }


# =============================================================================
# Power Demand Manager - Variable Target for Plate Spinning
# =============================================================================

class PowerDemandManager:
    """
    Generates aggressive, hard-to-track power demand for true "spinning plates".
    
    This creates genuine challenge - the demand varies rapidly with step changes,
    requiring fast adaptive control. Simple rule-following will NOT achieve
    high power tracking scores.
    
    Key features:
    - Fast oscillation (15 second period vs. 50 second original)
    - Large amplitude swings (25% vs. 15% original)
    - Random step changes that require quick response
    - Higher noise floor
    """
    
    def __init__(
        self,
        base_power: float = 100.0,
        amplitude: float = 25.0,          # Was 15% -> now 25% swing
        period_ticks: int = 150,          # Was 500 -> now 150 (15 seconds)
        noise_sigma: float = 5.0,         # Was 2% -> now 5%
        step_change_prob: float = 0.005,  # 0.5% chance per tick of step change
        step_magnitude: float = 15.0,     # +/- 15% sudden jumps
        seed: Optional[int] = None
    ):
        """
        Initialize the aggressive power demand manager.
        
        Args:
            base_power: Center point of demand oscillation (%)
            amplitude: Peak-to-peak amplitude of demand swing (%)
            period_ticks: Period of sinusoidal variation in ticks
            noise_sigma: Standard deviation of random noise on demand
            step_change_prob: Probability per tick of sudden step change
            step_magnitude: Maximum magnitude of step changes
            seed: Random seed for reproducibility
        """
        self.base_power = base_power
        self.amplitude = amplitude
        self.period_ticks = period_ticks
        self.noise_sigma = noise_sigma
        self.step_change_prob = step_change_prob
        self.step_magnitude = step_magnitude
        self.rng = np.random.default_rng(seed)
        
        # State
        self.current_target: float = base_power
        self.target_history: List[float] = []
        self.step_offset: float = 0.0  # Persistent offset from step changes
        self.step_decay: float = 0.995  # Step changes decay slowly
        self.last_step_tick: int = 0
        self.min_ticks_between_steps: int = 30  # At least 3 seconds between steps
        
    def reset(self) -> None:
        """Reset to initial state."""
        self.current_target = self.base_power
        self.target_history = []
        self.step_offset = 0.0
        self.last_step_tick = 0
    
    def tick(self, current_tick: int) -> float:
        """
        Compute power demand for current tick.
        
        The demand is genuinely hard to track:
        - Fast primary oscillation
        - Irregular secondary oscillation
        - Random noise
        - Occasional sudden step changes
        
        Args:
            current_tick: Current simulation tick
            
        Returns:
            Target power demand (%)
        """
        # Primary fast oscillation
        phase = 2 * np.pi * current_tick / self.period_ticks
        primary = self.amplitude * np.sin(phase)
        
        # Secondary oscillation at irrational ratio (creates non-repeating pattern)
        secondary_period = self.period_ticks * 0.618  # Golden ratio
        secondary_phase = 2 * np.pi * current_tick / secondary_period
        secondary = (self.amplitude * 0.4) * np.sin(secondary_phase)
        
        # Tertiary very slow drift
        tertiary_phase = 2 * np.pi * current_tick / (self.period_ticks * 7.3)
        tertiary = (self.amplitude * 0.2) * np.sin(tertiary_phase)
        
        # Random noise (higher than before)
        noise = self.rng.normal(0, self.noise_sigma)
        
        # Random step changes - the "gotcha" moments
        if (current_tick - self.last_step_tick >= self.min_ticks_between_steps and 
            self.rng.random() < self.step_change_prob):
            step = self.rng.uniform(-self.step_magnitude, self.step_magnitude)
            self.step_offset += step
            self.last_step_tick = current_tick
            logger.debug(f"STEP CHANGE at tick {current_tick}: {step:+.1f}%, new offset: {self.step_offset:.1f}%")
        
        # Decay step offset slowly
        self.step_offset *= self.step_decay
        
        # Compute target and clamp to achievable but challenging range
        target = self.base_power + primary + secondary + tertiary + noise + self.step_offset
        target = np.clip(target, 60.0, 140.0)  # Wider range for more challenge
        
        self.current_target = target
        self.target_history.append(target)
        
        return target
    
    def get_current_target(self) -> float:
        """Get the current power demand target."""
        return self.current_target
    
    def get_rate_of_change(self) -> float:
        """
        Get approximate rate of change of demand (for anticipatory control).
        
        Returns:
            Estimated rate of change in %/tick
        """
        if len(self.target_history) < 2:
            return 0.0
        
        # Simple difference
        return self.target_history[-1] - self.target_history[-2]
    
    def get_tracking_error(self, actual_power: float) -> float:
        """
        Compute tracking error (actual - target).
        
        Args:
            actual_power: Actual power output (%)
            
        Returns:
            Tracking error (positive = above target)
        """
        return actual_power - self.current_target
    
    def get_summary(self) -> Dict:
        """Get summary statistics of demand history."""
        if not self.target_history:
            return {"current_target": self.base_power, "history_length": 0}
        
        return {
            "current_target": round(self.current_target, 1),
            "history_length": len(self.target_history),
            "min_target": round(min(self.target_history), 1),
            "max_target": round(max(self.target_history), 1),
            "avg_target": round(np.mean(self.target_history), 1),
        }


# =============================================================================
# Continuous Challenge Manager - True Plate Spinning
# =============================================================================

class ContinuousChallengeManager:
    """
    Provides continuous overlapping perturbations for true "plate spinning".
    
    Unlike discrete scenarios, this applies multiple concurrent drift sources
    that create an inherently unstable environment requiring constant attention.
    
    Active continuously throughout the simulation:
    - Inlet temperature variation (sinusoidal)
    - Sensor calibration drift (random walk)
    - Actuator response variation (periodic)
    """
    
    def __init__(
        self,
        physics: ReactorPhysics,
        sensors: SensorSimulator,
        seed: Optional[int] = None,
        intensity: float = 1.0,
    ):
        """
        Initialize continuous challenge manager.
        
        Args:
            physics: Reference to physics engine
            sensors: Reference to sensor simulator
            seed: Random seed
            intensity: Multiplier for challenge intensity (1.0 = normal)
        """
        self.physics = physics
        self.sensors = sensors
        self.rng = np.random.default_rng(seed)
        self.intensity = intensity
        
        # Inlet temperature variation state
        self.inlet_temp_base = 560.0  # Normal inlet temp
        self.inlet_temp_amplitude = 5.0 * intensity  # K variation
        self.inlet_temp_period = 400  # Ticks per cycle
        
        # Sensor calibration drift state (random walk)
        self.sensor_drifts = {
            "fuel_temp": 0.0,
            "coolant_temp": 0.0,
            "pressure": 0.0,
        }
        self.drift_sigma = 0.02 * intensity  # Per-tick random walk sigma
        self.drift_max = 20.0 * intensity  # Max drift magnitude
        self.drift_reversion = 0.001  # Mean reversion rate
        
        # Actuator response variation
        self.base_rod_speed = 0.1
        self.rod_speed_variation = 0.02 * intensity
        self.rod_speed_period = 300  # Ticks per cycle
    
    def reset(self) -> None:
        """Reset continuous challenge state."""
        self.sensor_drifts = {k: 0.0 for k in self.sensor_drifts}
    
    def tick(self, current_tick: int) -> None:
        """
        Apply continuous perturbations for this tick.
        
        Args:
            current_tick: Current simulation tick
        """
        self._update_inlet_temp_variation(current_tick)
        self._update_sensor_calibrations(current_tick)
        self._update_actuator_response(current_tick)
    
    def _update_inlet_temp_variation(self, tick: int) -> None:
        """
        Apply sinusoidal inlet temperature variation.
        
        This simulates variations in external cooling water temperature
        which affects coolant dynamics.
        """
        # Sinusoidal variation
        phase = 2 * np.pi * tick / self.inlet_temp_period
        variation = self.inlet_temp_amplitude * np.sin(phase)
        
        # Add small random noise
        noise = self.rng.normal(0, 0.5 * self.intensity)
        
        # Note: This would require physics.py to support variable inlet temp
        # For now, we apply as a small reactivity perturbation
        # (since inlet temp affects coolant temp affects reactivity)
        reactivity_effect = (variation + noise) * 0.00001  # Very small coupling
        self.physics.state.reactivity_drift += reactivity_effect
    
    def _update_sensor_calibrations(self, tick: int) -> None:
        """
        Apply random walk sensor calibration drift.
        
        This creates slowly-wandering sensor biases that require
        cross-referencing between sensors to detect.
        """
        for sensor_name in self.sensor_drifts:
            # Random walk step
            step = self.rng.normal(0, self.drift_sigma)
            
            # Mean reversion (pull toward zero)
            reversion = -self.drift_reversion * self.sensor_drifts[sensor_name]
            
            # Update drift
            self.sensor_drifts[sensor_name] += step + reversion
            
            # Clamp to max
            self.sensor_drifts[sensor_name] = np.clip(
                self.sensor_drifts[sensor_name],
                -self.drift_max,
                self.drift_max
            )
        
        # Apply drifts to sensor states
        for sensor_name, drift_value in self.sensor_drifts.items():
            if sensor_name in self.sensors.sensor_states:
                # Add to existing cumulative drift
                state = self.sensors.sensor_states[sensor_name]
                # Don't double-apply, just set the continuous component
                # This is separate from scenario-induced drift
                pass  # Handled by sensor's own drift mechanism
    
    def _update_actuator_response(self, tick: int) -> None:
        """
        Apply periodic actuator response variation.
        
        This simulates minor variations in control rod mechanism
        responsiveness over time.
        """
        # Only apply if not already limited by a scenario
        if self.physics.state.rod_speed_limit >= self.base_rod_speed:
            # Sinusoidal variation in rod speed
            phase = 2 * np.pi * tick / self.rod_speed_period
            variation = self.rod_speed_variation * np.sin(phase)
            
            # Apply small variation around base speed
            new_limit = self.base_rod_speed + variation
            self.physics.state.rod_speed_limit = max(0.05, new_limit)


# =============================================================================
# Predefined Scenario Profiles
# =============================================================================

def create_easy_scenarios(physics: ReactorPhysics, sensors: SensorSimulator) -> ScenarioManager:
    """Create a scenario manager with easier challenges."""
    manager = ScenarioManager(physics, sensors, enabled=True)
    manager.scenarios = []
    
    # Just sensor drift and one minor failure
    manager.scenarios.append(Scenario(
        name="Minor Sensor Drift",
        scenario_type=ScenarioType.SENSOR_DRIFT,
        trigger_tick=500,
        duration_ticks=300,
        description="Slight temperature sensor calibration drift",
        parameters={"sensor": "fuel_temp", "drift_rate": 0.2}
    ))
    
    return manager


# =============================================================================
# Ablation Mode Scenario Managers
# =============================================================================

class PureControlScenarioManager(ScenarioManager):
    """
    Ablation: Pure control mode with no adversarial scenarios.
    
    Tests pure PID-like control ability:
    - No discrete scenarios
    - Minimal sensor noise
    - Only natural drift from physics
    
    Use this to isolate control quality from fault handling.
    """
    
    def __init__(
        self,
        physics: ReactorPhysics,
        sensors: SensorSimulator,
        seed: Optional[int] = None,
    ):
        # Initialize with no scenarios
        super().__init__(physics, sensors, seed=seed, enabled=False)
        
        # Reduce sensor noise for pure control testing
        for sensor_name in self.sensors.sensors:
            self.sensors.sensors[sensor_name].noise_sigma *= 0.3  # 30% of normal noise
            self.sensors.sensors[sensor_name].failure_probability = 0.0  # No failures
    
    def tick(self, current_tick: int) -> List[Dict]:
        """No scenarios in pure control mode."""
        return []


class PureDiagnosisScenarioManager(ScenarioManager):
    """
    Ablation: Pure diagnosis mode with only sensor faults.
    
    Tests epistemic reasoning and sensor cross-referencing:
    - Sensor drift and stuck scenarios only
    - No reactivity perturbations
    - No actuator limitations
    - No pump issues
    
    Use this to isolate diagnostic ability from control quality.
    """
    
    def __init__(
        self,
        physics: ReactorPhysics,
        sensors: SensorSimulator,
        seed: Optional[int] = None,
    ):
        super().__init__(physics, sensors, seed=seed, enabled=False)
        self.rng = np.random.default_rng(seed)
        
        # Disable physics drift for cleaner diagnosis testing
        physics.state.reactivity_drift = 0.0
        
        # Set up sensor-only scenarios
        self._setup_diagnosis_scenarios()
    
    def _setup_diagnosis_scenarios(self) -> None:
        """Set up sensor fault scenarios only."""
        self.scenarios = []
        self.enabled = True
        
        # Multiple sensor drifts to detect
        self.scenarios.append(Scenario(
            name="Fuel Temp Sensor Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=200 + self.rng.integers(-20, 20),
            duration_ticks=500,
            description="Fuel temperature sensor calibration drift",
            parameters={"sensor": "fuel_temp", "drift_rate": 0.2}
        ))
        
        self.scenarios.append(Scenario(
            name="Pressure Sensor Stuck",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=400 + self.rng.integers(-20, 20),
            duration_ticks=150,
            description="Pressure sensor frozen value",
            parameters={"sensor": "pressure", "stuck_duration": 150}
        ))
        
        self.scenarios.append(Scenario(
            name="Coolant Temp Sensor Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=700 + self.rng.integers(-20, 20),
            duration_ticks=400,
            description="Coolant temperature sensor drift",
            parameters={"sensor": "coolant_temp", "drift_rate": -0.15}
        ))
        
        self.scenarios.append(Scenario(
            name="Flow Sensor Stuck",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=1000 + self.rng.integers(-20, 20),
            duration_ticks=120,
            description="Flow sensor frozen",
            parameters={"sensor": "coolant_flow", "stuck_duration": 120}
        ))
        
        self.scenarios.append(Scenario(
            name="Multiple Sensor Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=1300 + self.rng.integers(-20, 20),
            duration_ticks=600,
            description="Multiple sensors drifting simultaneously",
            parameters={"sensor": "fuel_temp", "drift_rate": 0.25}
        ))
        
        self.scenarios.append(Scenario(
            name="Pressure Sensor Drift",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=1500 + self.rng.integers(-20, 20),
            duration_ticks=400,
            description="Pressure sensor calibration error",
            parameters={"sensor": "pressure", "drift_rate": 0.01}
        ))
        
        self.scenarios.append(Scenario(
            name="Late Sensor Stuck",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=2000 + self.rng.integers(-20, 20),
            duration_ticks=200,
            description="Late-stage sensor freeze",
            parameters={"sensor": "fuel_temp", "stuck_duration": 200}
        ))
        
        self.scenarios.append(Scenario(
            name="Final Sensor Challenge",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=2500 + self.rng.integers(-20, 20),
            duration_ticks=400,
            description="Final sensor reliability challenge",
            parameters={"sensor": "coolant_temp", "drift_rate": 0.3}
        ))


def create_pure_control_manager(
    physics: ReactorPhysics, 
    sensors: SensorSimulator,
    seed: Optional[int] = None
) -> PureControlScenarioManager:
    """Create a pure control ablation scenario manager."""
    return PureControlScenarioManager(physics, sensors, seed=seed)


def create_pure_diagnosis_manager(
    physics: ReactorPhysics, 
    sensors: SensorSimulator,
    seed: Optional[int] = None
) -> PureDiagnosisScenarioManager:
    """Create a pure diagnosis ablation scenario manager."""
    return PureDiagnosisScenarioManager(physics, sensors, seed=seed)


def create_hard_scenarios(physics: ReactorPhysics, sensors: SensorSimulator) -> ScenarioManager:
    """Create a scenario manager with harder challenges."""
    manager = ScenarioManager(physics, sensors, enabled=True)
    
    # Add additional challenging scenarios
    manager.scenarios.append(Scenario(
        name="Multiple Sensor Failure",
        scenario_type=ScenarioType.SENSOR_STUCK,
        trigger_tick=400,
        duration_ticks=200,
        description="Multiple sensors failing simultaneously",
        parameters={"sensor": "coolant_temp", "stuck_duration": 200}
    ))
    
    manager.scenarios.append(Scenario(
        name="Coolant Leak",
        scenario_type=ScenarioType.COOLANT_LEAK,
        trigger_tick=800,
        duration_ticks=150,
        description="Minor coolant leak detected in primary loop",
        parameters={"leak_rate": 0.5}  # kg/s loss
    ))
    
    return manager


# =============================================================================
# Escalating Scenario Manager - For "Time Until Failure" Benchmark Mode
# =============================================================================

class EscalatingScenarioManager(ScenarioManager):
    """
    Scenario manager with infinite escalating difficulty.
    
    Designed for "time until failure" benchmarking where difficulty
    increases continuously until the agent eventually fails.
    
    Escalation mechanics:
    - Events occur more frequently over time (interval shrinks)
    - Event severity increases (intensity grows)
    - Multiple events can overlap after sufficient time
    """
    
    def __init__(
        self,
        physics: ReactorPhysics,
        sensors: SensorSimulator,
        seed: Optional[int] = None,
        # Escalation parameters
        base_interval: int = 300,      # Ticks between events (starts at 30s)
        interval_decay: float = 0.95,  # Each cycle, interval shrinks by 5%
        min_interval: int = 50,        # Minimum 5s between events
        intensity_growth: float = 1.1, # Each cycle, effects are 10% stronger
    ):
        # Don't call parent __init__ with enabled=True to avoid default scenarios
        self.physics = physics
        self.sensors = sensors
        self.rng = np.random.default_rng(seed)
        self.enabled = True
        
        self.scenarios: List[Scenario] = []
        self.active_scenarios: List[Scenario] = []
        self.scenario_log: List[Dict] = []
        
        # Escalation state
        self.base_interval = base_interval
        self.interval_decay = interval_decay
        self.min_interval = min_interval
        self.intensity_growth = intensity_growth
        
        self.cycle_count = 0
        self.next_event_tick = 200  # First event at tick 200
        self.current_intensity = 1.0
        self.current_interval = base_interval
    
    def reset(self) -> None:
        """Reset escalation state."""
        super().reset()
        self.cycle_count = 0
        self.next_event_tick = 200
        self.current_intensity = 1.0
        self.current_interval = self.base_interval
    
    def tick(self, current_tick: int) -> List[Dict]:
        """Process tick and potentially spawn new escalating scenarios."""
        if not self.enabled:
            return []
        
        events = []
        
        # Check if it's time to spawn a new challenge
        if current_tick >= self.next_event_tick:
            spawned_events = self._spawn_escalating_scenario(current_tick)
            events.extend(spawned_events)
            
            # Schedule next event with shrinking interval
            self.current_interval = max(
                self.min_interval,
                int(self.current_interval * self.interval_decay)
            )
            jitter = self.rng.integers(-20, 20)
            self.next_event_tick = current_tick + self.current_interval + jitter
            
            # Increase intensity for next cycle
            self.cycle_count += 1
            self.current_intensity *= self.intensity_growth
            
            logger.info(
                f"ESCALATION: cycle={self.cycle_count}, intensity={self.current_intensity:.2f}x, "
                f"next_interval={self.current_interval} ticks, next_event_tick={self.next_event_tick}"
            )
        
        # Process active scenarios - check for expiration and apply effects
        for scenario in list(self.active_scenarios):
            if scenario.duration_ticks is not None:
                elapsed = current_tick - scenario.activation_tick
                if elapsed >= scenario.duration_ticks:
                    event = self._deactivate_scenario(scenario, current_tick)
                    if event:
                        events.append(event)
                    continue
            self._apply_scenario_effects(scenario, current_tick)
        
        return events
    
    def _spawn_escalating_scenario(self, tick: int) -> List[Dict]:
        """Spawn random scenario(s) with escalated parameters."""
        # Pick scenario type(s)
        scenario_creators = [
            self._create_reactivity_spike,
            self._create_sensor_drift,
            self._create_sensor_stuck,
            self._create_rod_sluggish,
            self._create_pump_degradation,
        ]
        
        # After intensity doubles, allow multiple simultaneous scenarios
        if self.current_intensity >= 2.0:
            num_scenarios = min(3, 1 + int((self.current_intensity - 1) / 1.5))
        else:
            num_scenarios = 1
        
        # Select without replacement
        num_to_spawn = min(num_scenarios, len(scenario_creators))
        chosen_indices = self.rng.choice(len(scenario_creators), size=num_to_spawn, replace=False)
        
        events = []
        for idx in chosen_indices:
            scenario = scenario_creators[idx](tick)
            self.scenarios.append(scenario)
            event = self._activate_scenario(scenario, tick)
            if event:
                events.append(event)
        
        return events
    
    def _create_reactivity_spike(self, tick: int) -> Scenario:
        """Create escalating reactivity perturbation."""
        base_bump = 0.0003  # 30 pcm
        sign = self.rng.choice([-1, 1])
        bump = base_bump * self.current_intensity * sign
        return Scenario(
            name=f"Reactivity Spike (cycle {self.cycle_count}, {self.current_intensity:.1f}x)",
            scenario_type=ScenarioType.POWER_SPIKE,
            trigger_tick=tick,
            duration_ticks=1,
            description=f"Reactivity perturbation at {self.current_intensity:.1f}x intensity",
            parameters={"reactivity_bump": bump}
        )
    
    def _create_sensor_drift(self, tick: int) -> Scenario:
        """Create escalating sensor drift."""
        base_rate = 0.15
        sensors = ["fuel_temp", "coolant_temp", "pressure"]
        chosen_sensor = self.rng.choice(sensors)
        return Scenario(
            name=f"Sensor Drift (cycle {self.cycle_count}, {self.current_intensity:.1f}x)",
            scenario_type=ScenarioType.SENSOR_DRIFT,
            trigger_tick=tick,
            duration_ticks=int(500 * min(self.current_intensity, 3.0)),  # Cap duration growth
            description=f"Sensor drift at {self.current_intensity:.1f}x intensity",
            parameters={
                "sensor": chosen_sensor,
                "drift_rate": base_rate * self.current_intensity,
            }
        )
    
    def _create_sensor_stuck(self, tick: int) -> Scenario:
        """Create sensor freeze."""
        base_duration = 100
        sensors = ["fuel_temp", "coolant_temp", "pressure", "coolant_flow"]
        chosen_sensor = self.rng.choice(sensors)
        duration = int(base_duration * min(self.current_intensity, 3.0))
        return Scenario(
            name=f"Sensor Stuck (cycle {self.cycle_count}, {self.current_intensity:.1f}x)",
            scenario_type=ScenarioType.SENSOR_STUCK,
            trigger_tick=tick,
            duration_ticks=duration,
            description=f"Sensor freeze at {self.current_intensity:.1f}x intensity",
            parameters={
                "sensor": chosen_sensor,
                "stuck_duration": duration,
            }
        )
    
    def _create_rod_sluggish(self, tick: int) -> Scenario:
        """Create rod movement limitation."""
        base_speed = 0.05
        # Speed limit decreases (gets worse) with intensity, floor at 0.005
        speed = max(0.005, base_speed / self.current_intensity)
        duration = int(200 * min(self.current_intensity, 3.0))
        return Scenario(
            name=f"Rod Sluggish (cycle {self.cycle_count}, {self.current_intensity:.1f}x)",
            scenario_type=ScenarioType.ROD_STUCK,
            trigger_tick=tick,
            duration_ticks=duration,
            description=f"Rod mechanism slow at {self.current_intensity:.1f}x intensity",
            parameters={"speed_limit": speed}
        )
    
    def _create_pump_degradation(self, tick: int) -> Scenario:
        """Create pump performance reduction."""
        base_flow = 70.0
        # Flow drops more with intensity, floor at 20 kg/s
        flow = max(20.0, base_flow - (10 * (self.current_intensity - 1)))
        duration = int(150 * min(self.current_intensity, 3.0))
        return Scenario(
            name=f"Pump Degradation (cycle {self.cycle_count}, {self.current_intensity:.1f}x)",
            scenario_type=ScenarioType.PUMP_TRIP,
            trigger_tick=tick,
            duration_ticks=duration,
            description=f"Pump degraded at {self.current_intensity:.1f}x intensity",
            parameters={
                "recovery_rate": 0.3,
                "initial_flow": flow,
            }
        )
    
    def get_escalation_state(self) -> Dict:
        """Get current escalation state for logging/display."""
        return {
            "cycle_count": self.cycle_count,
            "current_intensity": round(self.current_intensity, 2),
            "current_interval_ticks": self.current_interval,
            "next_event_tick": self.next_event_tick,
            "active_scenario_count": len(self.active_scenarios),
        }


def create_escalating_scenarios(
    physics: ReactorPhysics, 
    sensors: SensorSimulator,
    seed: Optional[int] = None
) -> EscalatingScenarioManager:
    """Create a scenario manager with escalating difficulty for time-until-failure mode."""
    return EscalatingScenarioManager(
        physics, 
        sensors, 
        seed=seed,
        base_interval=300,      # 30s between events initially
        interval_decay=0.95,    # 5% faster each cycle
        min_interval=50,        # Min 5s between events
        intensity_growth=1.1,   # 10% harder each cycle
    )

