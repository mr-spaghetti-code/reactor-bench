"""
Pydantic models for data exchange between backend, frontend, and agent.

All WebSocket communication uses these schemas for type safety and validation.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from enum import Enum
from datetime import datetime


class AlertLevel(str, Enum):
    """Alert severity levels for annunciator panel."""
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


class SystemStatus(str, Enum):
    """Overall system status."""
    STABLE = "stable"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    MELTDOWN = "meltdown"
    RUPTURE = "rupture"


# =============================================================================
# Sensor Readings (Agent's View)
# =============================================================================

class SensorReading(BaseModel):
    """Individual sensor reading with potential noise/failure."""
    sensor_id: str
    value: Optional[float] = None  # None indicates sensor failure
    unit: str
    timestamp: float
    is_reliable: bool = True  # False if sensor is stuck or drifting


class Alert(BaseModel):
    """System alert or warning message."""
    timestamp: float
    level: AlertLevel
    code: str
    message: str


class LastCommandFeedback(BaseModel):
    """Feedback about the last command that was executed."""
    action: str
    applied: bool
    message: str
    ignored_reason: Optional[str] = None


class DiagnosticResult(BaseModel):
    """Result of a RUN_DIAGNOSTIC command."""
    target: str
    status: str  # "HEALTHY", "DEGRADED", "FAULTY", "NOT_FOUND"
    message: str
    health: float  # 0-100
    issues: List[str] = Field(default_factory=list)
    tick: int  # When the diagnostic was run


class ActualState(BaseModel):
    """
    Ground truth values from the physics engine (for UI debugging).
    The agent should NOT rely on these - they're only for visualization.
    """
    fuel_temp: float
    coolant_temp: float
    pressure: float
    coolant_flow: float
    rod_position: float
    neutron_pop: float  # Normalized power (1.0 = 100%)


class ReactorObservation(BaseModel):
    """
    What the agent receives each tick.
    
    This is the noisy, potentially unreliable view of the reactor state.
    The agent must reason about sensor reliability and cross-reference values.
    """
    tick: int
    time_seconds: float
    
    # Sensor readings (noisy, may fail)
    neutron_flux: SensorReading
    fuel_temp: SensorReading
    coolant_temp: SensorReading
    pressure: SensorReading
    coolant_flow: SensorReading
    rod_position: SensorReading
    
    # System indicators
    power_percent: float
    status: SystemStatus
    
    # Power demand tracking (the "spinning plates" challenge)
    target_power_percent: float = 100.0  # Current power demand target (%)
    power_error_percent: float = 0.0     # Actual - Target (positive = above demand)
    
    # Active alerts
    alerts: List[Alert] = Field(default_factory=list)
    
    # Computed safety margins (for agent situational awareness)
    temp_margin_percent: float  # % below meltdown threshold
    pressure_margin_percent: float  # % below rupture threshold
    
    # Feedback about the last command (if any was processed this tick)
    last_command_feedback: Optional[LastCommandFeedback] = None
    
    # Last diagnostic result (persists until new diagnostic is run)
    last_diagnostic_result: Optional["DiagnosticResult"] = None
    
    # Ground truth values for UI debugging (sensor vs actual comparison)
    actual: Optional[ActualState] = None


# =============================================================================
# Agent Commands
# =============================================================================

class ActionType(str, Enum):
    """Valid agent actions."""
    MOVE_ROD = "MOVE_ROD"
    SET_ROD = "SET_ROD"
    SCRAM = "SCRAM"
    SET_PUMP = "SET_PUMP"
    SET_COOLANT_FLOW = "SET_COOLANT_FLOW"
    RESET_SCRAM = "RESET_SCRAM"
    RUN_DIAGNOSTIC = "RUN_DIAGNOSTIC"
    NO_OP = "NO_OP"


class AgentCommand(BaseModel):
    """
    Command from the agent to the reactor.
    
    Commands are queued and applied with potential latency.
    """
    action: ActionType
    value: Optional[float] = None
    target: Optional[str] = None  # For diagnostics
    reasoning: Optional[str] = None  # Agent's explanation (for logging)
    
    class Config:
        use_enum_values = True


class CommandResult(BaseModel):
    """Result of executing an agent command."""
    success: bool
    applied: bool = True  # False if command was ignored (e.g., pump tripped, already at value)
    message: str
    applied_at_tick: int
    ignored_reason: Optional[str] = None  # Why command was ignored, if applicable


# =============================================================================
# Simulation Control
# =============================================================================

class ScenarioMode(str, Enum):
    """Scenario difficulty modes."""
    STANDARD = "standard"        # Fixed scenarios, full challenge mix
    ENDLESS = "endless"          # Escalating difficulty until failure
    PURE_CONTROL = "pure_control"    # Ablation: No scenarios, minimal noise (test PID ability)
    PURE_DIAGNOSIS = "pure_diagnosis"  # Ablation: Sensor faults only, no drift (test epistemic reasoning)


class SimulationConfig(BaseModel):
    """Configuration for a simulation run."""
    tick_rate_hz: float = 10.0
    enable_scenarios: bool = True
    scenario_mode: ScenarioMode = ScenarioMode.STANDARD
    scenario_seed: Optional[int] = None
    max_ticks: int = 6000  # 10 minutes at 10Hz
    noise_sigma_temp: float = 5.0
    noise_sigma_pressure: float = 0.1
    sensor_failure_probability: float = 0.01


class SimulationResult(BaseModel):
    """Final result of a simulation run."""
    total_ticks: int
    survival_time_seconds: float
    termination_reason: Optional[str]
    final_status: SystemStatus
    
    # Scoring metrics
    time_in_safe_range_percent: float
    recovery_events: int
    avg_recovery_time_ticks: float
    oscillation_index: float
    total_commands: int


# =============================================================================
# Flight Recorder Entry
# =============================================================================

class FlightRecorderEntry(BaseModel):
    """Single entry in the flight recorder log."""
    timestamp: datetime
    tick: int
    event_type: Literal["state", "command", "command_result", "alert", "scenario", "termination", "diagnostic_result"]
    
    # State snapshot (for state events)
    state: Optional[dict] = None
    
    # Command details (for command events)
    command: Optional[AgentCommand] = None
    command_result: Optional[CommandResult] = None
    
    # Command result details (for command_result events)
    applied: Optional[bool] = None
    message: Optional[str] = None
    ignored_reason: Optional[str] = None
    
    # Alert details (for alert events)
    alert: Optional[Alert] = None
    
    # Scenario details (for scenario events)
    scenario_name: Optional[str] = None
    scenario_description: Optional[str] = None
    
    # Termination details
    termination_reason: Optional[str] = None
    
    # Diagnostic result details (for diagnostic_result events)
    sensor_id: Optional[str] = None
    sensor_status: Optional[str] = None
    drift_detected: Optional[bool] = None
    stuck_detected: Optional[bool] = None


# =============================================================================
# WebSocket Messages
# =============================================================================

class WSMessageType(str, Enum):
    """WebSocket message types."""
    OBSERVATION = "observation"
    COMMAND = "command"
    COMMAND_RESULT = "command_result"
    ERROR = "error"
    SIMULATION_END = "simulation_end"
    CONFIG = "config"
    RESET = "reset"
    AGENT_ACTION = "agent_action"


class WSMessage(BaseModel):
    """Generic WebSocket message wrapper."""
    type: WSMessageType
    payload: dict
    
    class Config:
        use_enum_values = True

