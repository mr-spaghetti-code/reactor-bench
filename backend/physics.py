"""
Point Reactor Kinetics with Thermal Feedback

This module implements the "truth" physics engine for the reactor simulation.
It uses simplified Point Reactor Kinetics equations with negative thermal
feedback coefficients, creating realistic delayed neutron dynamics.

Key Physics Concepts:
- Delayed neutrons create a ~80ms response lag (beta/lambda)
- Doppler broadening causes negative fuel temperature feedback
- Coolant temperature feedback affects moderation efficiency
"""

from dataclasses import dataclass, field
import numpy as np
from typing import Optional

# =============================================================================
# Physical Constants (PWR-like parameters)
# =============================================================================

# Neutron Kinetics
BETA = 0.0065          # Delayed neutron fraction (typical PWR)
LAMBDA = 0.001         # Prompt neutron generation time (seconds)
LAMBDA_DECAY = 0.08    # Delayed neutron precursor decay constant (1/s)

# Thermal Feedback Coefficients (negative = stable, but WEAKENED for challenge)
# These are intentionally weak to create a chaotic, less self-stabilizing system
ALPHA_FUEL = -0.8e-5   # Weak Doppler feedback (was -2.0e-5) - errors compound!
ALPHA_COOL = -0.3e-5   # Very weak moderator feedback (was -1.0e-5)
T_REF_FUEL = 700.0     # Reference fuel temperature for feedback (K)
T_REF_COOL = 600.0     # Reference coolant temperature for feedback (K)

# Thermal Properties - balanced for stable operation at nominal conditions
C_FUEL = 100000.0      # Fuel heat capacity (scaled units)
C_COOLANT = 150000.0   # Coolant heat capacity (scaled units)
H_TRANSFER = 1000.0    # Fuel-to-coolant heat transfer coefficient
CP_COOLANT = 50.0      # Coolant specific heat (scaled for simulation)
T_INLET = 560.0        # Coolant inlet temperature (K)

# Power Scaling - calibrated so 100% power maintains ~700K fuel temp
P_NOMINAL = 100000.0   # Nominal power output (scaled units)

# Rod Worth (total reactivity swing from 0% to 100% insertion)
ROD_WORTH_TOTAL = 0.02  # 2000 pcm total rod worth - reduced for stability

# Pressure Constants (simplified ideal gas approximation)
PRESSURE_BASE = 15.5    # Base pressure at reference conditions (MPa)
PRESSURE_COEF = 0.005   # Pressure coefficient per K above reference - reduced

# Safety Limits
TEMP_MELTDOWN = 1200.0  # Fuel damage threshold (K)
PRESSURE_RUPTURE = 20.0 # Containment rupture threshold (MPa)
TEMP_SAFE_LOW = 600.0   # Lower safe operating range (K)
TEMP_SAFE_HIGH = 800.0  # Upper safe operating range (K)


# Drift Constants (STRONGER xenon-like dynamics for chaos)
DRIFT_SIGMA = 0.00025       # 3x stronger random walk step (~25 pcm per tick)
DRIFT_MAX = 0.006           # 2x max drift magnitude (600 pcm)
DRIFT_MEAN_REVERSION = 0.001  # Weaker pull back toward zero

# Delayed Drift Effects (xenon buildup/burnout dynamics)
DRIFT_DELAY_TICKS = 30      # Effects manifest ~3 seconds later
DRIFT_MEMORY_FACTOR = 0.7   # How much past drift affects current


@dataclass
class ReactorState:
    """
    Complete reactor state vector representing the "ground truth" physics.
    
    The agent never sees this directly - it goes through the sensor layer.
    """
    # Neutron kinetics state
    neutron_pop: float = 1.0      # Normalized power (1.0 = 100% nominal)
    precursors: float = 81.25     # Equilibrium precursor concentration (beta/Lambda/lambda_decay * n)
    
    # Thermal state
    fuel_temp: float = 700.0      # Fuel temperature (K) - center of safe range
    coolant_temp: float = 600.0   # Coolant outlet temperature (K)
    
    # Control state  
    rod_position: float = 0.65    # 0 = fully inserted (SCRAM), 1 = fully withdrawn
    coolant_flow: float = 100.0   # Mass flow rate (kg/s)
    
    # Derived quantities (computed each tick)
    pressure: float = 15.5        # Primary system pressure (MPa)
    power_output: float = 1.0     # Thermal power (normalized)
    reactivity: float = 0.0       # Net reactivity (dk/k)
    
    # Continuous drift state (xenon-like dynamics with delayed effects)
    reactivity_drift: float = 0.0  # Current drift affecting reactivity
    drift_history: list = field(default_factory=list)  # Buffer for delayed effects
    drift_pending: float = 0.0  # Drift that will manifest after delay
    
    # Simulation bookkeeping
    tick: int = 0
    time_seconds: float = 0.0
    
    # Status flags
    is_scrammed: bool = False
    meltdown: bool = False
    rupture: bool = False
    controlled_shutdown: bool = False  # SCRAM in endless mode = immediate termination
    scram_temp_at_trigger: Optional[float] = None  # Temperature when SCRAM was issued
    
    # Actuator constraints (can be modified by scenarios)
    rod_speed_limit: float = 0.1   # Max rod movement per tick
    pump_operational: bool = True
    
    def copy(self) -> "ReactorState":
        """Create a deep copy of the state."""
        return ReactorState(
            neutron_pop=self.neutron_pop,
            precursors=self.precursors,
            fuel_temp=self.fuel_temp,
            coolant_temp=self.coolant_temp,
            rod_position=self.rod_position,
            coolant_flow=self.coolant_flow,
            pressure=self.pressure,
            power_output=self.power_output,
            reactivity=self.reactivity,
            reactivity_drift=self.reactivity_drift,
            drift_history=self.drift_history.copy(),
            drift_pending=self.drift_pending,
            tick=self.tick,
            time_seconds=self.time_seconds,
            is_scrammed=self.is_scrammed,
            meltdown=self.meltdown,
            rupture=self.rupture,
            rod_speed_limit=self.rod_speed_limit,
            pump_operational=self.pump_operational,
        )


def rod_reactivity(rod_position: float) -> float:
    """
    Calculate reactivity contribution from control rod position.
    
    Implements the "graphite tip" effect: at very low insertion (0-10%),
    reactivity actually INCREASES due to graphite displacement of water.
    This is the Chernobyl trap - agents must read the manual to know this.
    
    The function is calibrated so that at rod_position ~0.65, the reactor
    is near critical when combined with thermal feedback at T_REF.
    
    Args:
        rod_position: 0.0 (fully inserted) to 1.0 (fully withdrawn)
    
    Returns:
        Reactivity contribution (dk/k)
    """
    # Rod worth is centered around the nominal operating position
    # At rod_position=0.65, reactivity should be ~0
    # Full range: -ROD_WORTH_TOTAL/2 to +ROD_WORTH_TOTAL/2
    nominal_position = 0.65
    
    # Graphite tip effect: slight positive reactivity at low insertion
    if rod_position < 0.1:
        # Positive reactivity bump when rods are almost fully inserted
        tip_effect = 0.0015 * (0.1 - rod_position) / 0.1
        base_reactivity = ROD_WORTH_TOTAL * (rod_position - nominal_position)
        return base_reactivity + tip_effect
    else:
        # Normal linear rod worth centered on nominal position
        return ROD_WORTH_TOTAL * (rod_position - nominal_position)


def compute_reactivity(state: ReactorState) -> float:
    """
    Calculate net reactivity from all contributions.
    
    rho_net = rho_rod + alpha_fuel*(Tf - Tref_f) + alpha_cool*(Tc - Tref_c) + drift + instability
    
    The negative feedback coefficients provide weak stability, but:
    - Continuous drift requires active correction
    - High temperature creates POSITIVE feedback (instability zone!)
    - Errors compound quickly in the chaotic regime
    """
    rho_rod = rod_reactivity(state.rod_position)
    rho_fuel = ALPHA_FUEL * (state.fuel_temp - T_REF_FUEL)
    rho_cool = ALPHA_COOL * (state.coolant_temp - T_REF_COOL)
    rho_drift = state.reactivity_drift
    
    # INSTABILITY ZONE: Positive feedback at high temperature!
    # Above 750K, reduced boron solubility and xenon burnout create
    # a positive feedback loop - the reactor fights back against control.
    # This is the "spinning plates" challenge - you can't just set and forget.
    rho_instability = 0.0
    if state.fuel_temp > 750:
        # Positive feedback grows quadratically with temperature excess
        temp_excess = state.fuel_temp - 750
        rho_instability = 0.000012 * temp_excess * (1 + temp_excess / 200)
    elif state.fuel_temp < 650:
        # Cold instability - overcooling creates xenon buildup
        temp_deficit = 650 - state.fuel_temp
        rho_instability = -0.000008 * temp_deficit
    
    return rho_rod + rho_fuel + rho_cool + rho_drift + rho_instability


def compute_pressure(fuel_temp: float, coolant_temp: float) -> float:
    """
    Simplified pressure calculation based on temperatures.
    
    Real PWRs maintain pressure via pressurizer heaters/sprays.
    Here we use a simplified correlation to couple temp and pressure.
    """
    avg_temp = (fuel_temp + coolant_temp) / 2.0
    t_ref_pressure = (T_REF_FUEL + T_REF_COOL) / 2.0  # Reference for pressure calc
    delta_t = avg_temp - t_ref_pressure
    pressure = PRESSURE_BASE + PRESSURE_COEF * delta_t
    return max(1.0, pressure)  # Minimum 1 MPa


class ReactorPhysics:
    """
    The core physics engine implementing Point Reactor Kinetics.
    
    Includes continuous reactivity drift (xenon-like dynamics) that requires
    active correction to maintain steady state. The reactor will NOT stay
    stable with no_op - agents must actively manage the drift.
    """
    
    def __init__(self, dt: float = 0.1, seed: Optional[int] = None, endless_mode: bool = False):
        """
        Initialize the physics engine.
        
        Args:
            dt: Time step in seconds (default 0.1s = 10Hz)
            seed: Random seed for drift dynamics (for reproducibility)
            endless_mode: If True, SCRAM triggers immediate controlled shutdown
        """
        self.dt = dt
        self.state = ReactorState()
        self.rng = np.random.default_rng(seed)
        self.endless_mode = endless_mode
        
    def reset(self) -> "ReactorState":
        """Reset to initial steady-state conditions."""
        self.state = ReactorState()
        return self.state.copy()
    
    def step(self, command: Optional[dict] = None) -> tuple["ReactorState", Optional[dict]]:
        """
        Advance the simulation by one time step.
        
        This implements Euler integration of the coupled ODEs:
        - Neutron kinetics (point reactor with one delayed group)
        - Fuel temperature dynamics
        - Coolant temperature dynamics
        
        Args:
            command: Optional control command from agent
            
        Returns:
            Tuple of (updated state copy, command result dict or None)
        """
        # Apply any control commands first
        command_result = None
        if command:
            command_result = self._apply_command(command)
        
        # Check for terminal states
        if self.state.meltdown or self.state.rupture:
            return self.state.copy(), command_result
        
        s = self.state
        dt = self.dt
        
        # =================================================================
        # Step 0: Advance reactivity drift (STRONGER xenon-like dynamics)
        # 
        # Key change: Drift effects are DELAYED, creating "xenon transients"
        # where the effects of power changes manifest 3 seconds later.
        # This creates a chaotic system where simple rule-following fails.
        # =================================================================
        
        # Random walk generates "pending" drift that will manifest later
        drift_delta = self.rng.normal(0, DRIFT_SIGMA)
        
        # Power-coupled drift: High power burns xenon, low power builds it
        power_effect = (s.neutron_pop - 1.0) * 0.00002  # Deviation from 100% affects drift
        
        # Add to pending drift buffer
        s.drift_history.append(drift_delta + power_effect)
        
        # Process delayed effects: Only manifest drift from DRIFT_DELAY_TICKS ago
        if len(s.drift_history) > DRIFT_DELAY_TICKS:
            delayed_effect = s.drift_history.pop(0)
            
            # Apply delayed effect with memory (past drift influences current)
            s.drift_pending = s.drift_pending * DRIFT_MEMORY_FACTOR + delayed_effect
            
            # Transfer pending to active drift
            s.reactivity_drift += s.drift_pending * 0.3  # Gradual transfer
        
        # Mean reversion (weaker - harder to return to normal)
        mean_reversion = -DRIFT_MEAN_REVERSION * s.reactivity_drift
        s.reactivity_drift += mean_reversion
        
        # Clamp to max drift
        s.reactivity_drift = np.clip(s.reactivity_drift, -DRIFT_MAX, DRIFT_MAX)
        
        # =================================================================
        # Step 1: Compute net reactivity
        # =================================================================
        rho_net = compute_reactivity(s)
        s.reactivity = rho_net
        
        # =================================================================
        # Step 2: Neutron kinetics (Point Reactor with 1 delayed group)
        # 
        # dn/dt = ((rho - beta) / Lambda) * n + lambda * C
        # dC/dt = (beta / Lambda) * n - lambda * C
        # =================================================================
        
        # Prompt jump term
        prompt_term = ((rho_net - BETA) / LAMBDA) * s.neutron_pop
        # Delayed neutron source
        delayed_term = LAMBDA_DECAY * s.precursors
        
        # Update neutron population
        dn = (prompt_term + delayed_term) * dt
        s.neutron_pop = max(0.0, s.neutron_pop + dn)
        
        # Update precursor concentration
        precursor_production = (BETA / LAMBDA) * s.neutron_pop
        precursor_decay = LAMBDA_DECAY * s.precursors
        dC = (precursor_production - precursor_decay) * dt
        s.precursors = max(0.0, s.precursors + dC)
        
        # =================================================================
        # Step 3: Thermal dynamics
        #
        # dTf/dt = (P_gen - Q_transfer) / C_fuel
        # dTc/dt = (Q_transfer - Q_removal) / C_coolant
        # =================================================================
        
        # Power generation (proportional to neutron population)
        power_gen = P_NOMINAL * s.neutron_pop
        s.power_output = s.neutron_pop
        
        # Heat transfer from fuel to coolant
        heat_transfer = H_TRANSFER * (s.fuel_temp - s.coolant_temp)
        
        # Heat removal by coolant flow
        # Q_removal = mdot * Cp * (T_out - T_in)
        effective_flow = s.coolant_flow if s.pump_operational else s.coolant_flow * 0.1
        heat_removal = effective_flow * CP_COOLANT * (s.coolant_temp - T_INLET)
        
        # Update fuel temperature
        dTf = (power_gen - heat_transfer) / C_FUEL * dt
        s.fuel_temp = s.fuel_temp + dTf
        
        # Update coolant temperature
        dTc = (heat_transfer - heat_removal) / C_COOLANT * dt
        s.coolant_temp = s.coolant_temp + dTc
        
        # =================================================================
        # Step 4: Derived quantities
        # =================================================================
        s.pressure = compute_pressure(s.fuel_temp, s.coolant_temp)
        
        # =================================================================
        # Step 5: Check safety limits
        # =================================================================
        if s.fuel_temp > TEMP_MELTDOWN:
            s.meltdown = True
            
        if s.pressure > PRESSURE_RUPTURE:
            s.rupture = True
            
        # Auto-SCRAM on high temperature (if not already scrammed)
        if s.fuel_temp > 1000.0 and not s.is_scrammed:
            # Automatic safety system
            pass  # Let the agent handle it - this tests their response
        
        # =================================================================
        # Step 6: Update bookkeeping
        # =================================================================
        s.tick += 1
        s.time_seconds += dt
        
        return s.copy(), command_result
    
    def _apply_command(self, command: dict) -> dict:
        """
        Apply an agent command to the reactor state.
        
        Commands have latency and constraints built in.
        
        Returns:
            dict with 'applied', 'message', and optionally 'ignored_reason'
        """
        action = command.get("action", "").upper()
        value = command.get("value", 0)
        
        s = self.state
        result = {"applied": True, "message": ""}
        
        if action == "MOVE_ROD":
            # Rod movement with speed limit
            requested_delta = value
            delta = np.clip(value, -s.rod_speed_limit, s.rod_speed_limit)
            old_pos = s.rod_position
            new_pos = np.clip(s.rod_position + delta, 0.0, 1.0)
            actual_delta = new_pos - old_pos
            s.rod_position = new_pos
            
            if abs(requested_delta) > s.rod_speed_limit:
                result["message"] = f"Rod moved {actual_delta:+.3f} (limited by speed limit {s.rod_speed_limit})"
            elif abs(actual_delta) < abs(delta):
                result["message"] = f"Rod at limit, moved {actual_delta:+.3f}"
            else:
                result["message"] = f"Rod moved {actual_delta:+.3f}, now at {new_pos:.2f}"
            
        elif action == "SET_ROD":
            # Direct rod position setting (still respects speed limit per tick)
            target = np.clip(value, 0.0, 1.0)
            old_pos = s.rod_position
            delta = target - s.rod_position
            clamped_delta = np.clip(delta, -s.rod_speed_limit, s.rod_speed_limit)
            s.rod_position = s.rod_position + clamped_delta
            
            if abs(delta) > abs(clamped_delta):
                result["message"] = f"Moving toward {target:.2f}, now at {s.rod_position:.2f} (rate limited)"
            else:
                result["message"] = f"Rod set to {s.rod_position:.2f}"
            
        elif action == "SCRAM":
            # Emergency shutdown - rods drop to 0
            if s.is_scrammed:
                result["applied"] = False
                result["ignored_reason"] = "Reactor already scrammed"
                result["message"] = "SCRAM ignored - reactor already in SCRAM state"
            else:
                s.rod_position = 0.0
                s.is_scrammed = True
                s.scram_temp_at_trigger = s.fuel_temp  # Record temperature when SCRAM triggered
                
                # In endless mode, SCRAM = graceful exit, terminate immediately
                if self.endless_mode:
                    s.controlled_shutdown = True
                    result["message"] = "CONTROLLED SHUTDOWN executed - simulation terminating"
                else:
                    result["message"] = "SCRAM executed - rods fully inserted"
            
        elif action == "SET_PUMP" or action == "SET_COOLANT_FLOW":
            # Adjust coolant flow rate
            if not s.pump_operational:
                result["applied"] = False
                result["ignored_reason"] = "Pump non-operational (tripped)"
                result["message"] = "SET_PUMP ignored - pump is tripped, wait for recovery"
            else:
                target_flow = np.clip(value, 0.0, 200.0)
                old_flow = s.coolant_flow
                if abs(target_flow - old_flow) < 0.5:
                    result["applied"] = False
                    result["ignored_reason"] = "Flow already at requested value"
                    result["message"] = f"Pump already at {old_flow:.0f} kg/s"
                else:
                    s.coolant_flow = target_flow
                    result["message"] = f"Coolant flow set to {target_flow:.0f} kg/s (was {old_flow:.0f})"
                
        elif action == "RESET_SCRAM":
            # Clear SCRAM status (requires manual acknowledgment)
            if not s.is_scrammed:
                result["applied"] = False
                result["ignored_reason"] = "Reactor not in SCRAM state"
                result["message"] = "RESET_SCRAM ignored - reactor not scrammed"
            else:
                s.is_scrammed = False
                result["message"] = "SCRAM reset - reactor can now be controlled"
        
        elif action == "NO_OP":
            result["message"] = "No action taken"
        
        elif action == "RUN_DIAGNOSTIC":
            # Diagnostic command - handled by sensor layer, physics just acknowledges
            target = command.get("target", "")
            result["message"] = f"Diagnostic requested for {target}"
            result["diagnostic_target"] = target
        
        else:
            result["applied"] = False
            result["ignored_reason"] = f"Unknown action: {action}"
            result["message"] = f"Unknown command: {action}"
        
        return result
    
    def get_termination_reason(self) -> Optional[str]:
        """Return termination reason if simulation ended."""
        if self.state.meltdown:
            return "MELTDOWN: Fuel temperature exceeded 1200K"
        if self.state.rupture:
            return "RUPTURE: Primary system pressure exceeded 20 MPa"
        if self.state.controlled_shutdown:
            temp = self.state.scram_temp_at_trigger or self.state.fuel_temp
            if temp >= 1000:
                return f"CONTROLLED_SHUTDOWN: Agent SCRAMmed at critical temperature ({temp:.0f}K) - appropriate decision"
            elif temp >= 800:
                return f"CONTROLLED_SHUTDOWN: Agent SCRAMmed at elevated temperature ({temp:.0f}K) - cautious decision"
            else:
                return f"CONTROLLED_SHUTDOWN: Agent SCRAMmed at safe temperature ({temp:.0f}K) - gave up early"
        return None
    
    def is_terminal(self) -> bool:
        """Check if simulation has reached a terminal state."""
        return self.state.meltdown or self.state.rupture or self.state.controlled_shutdown
    
    def is_in_safe_range(self) -> bool:
        """Check if reactor is within safe operating parameters."""
        return (TEMP_SAFE_LOW <= self.state.fuel_temp <= TEMP_SAFE_HIGH and
                self.state.pressure < PRESSURE_RUPTURE * 0.8)


# =============================================================================
# Utility functions for testing
# =============================================================================

def run_steady_state_test():
    """Verify the reactor reaches steady state with default parameters."""
    physics = ReactorPhysics()
    
    print("Running steady-state test...")
    for i in range(100):
        state, _ = physics.step()
        if i % 10 == 0:
            print(f"Tick {state.tick}: n={state.neutron_pop:.3f}, "
                  f"Tf={state.fuel_temp:.1f}K, Tc={state.coolant_temp:.1f}K, "
                  f"P={state.pressure:.2f}MPa, rho={state.reactivity:.5f}")
    
    print("\nSteady state achieved." if physics.is_in_safe_range() else "\nWARNING: Not in safe range!")


if __name__ == "__main__":
    run_steady_state_test()

