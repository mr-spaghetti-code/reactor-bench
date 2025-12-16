"""
Evaluation and Scoring Module (v2.0)

Post-mortem analysis of flight recorder data to compute benchmark metrics.
Refactored for tier-1 benchmark quality with:
- Context-aware SCRAM penalty system
- Improved power tracking with sensible thresholds
- Stability metrics relative to target changes
- Scenario response recovery metrics
- Separate efficiency/cost metrics from primary score

Scoring Philosophy:
- Primary score measures CONTROL QUALITY only (0-100)
- Efficiency and cost are reported separately
- SCRAM appropriateness is judged by reactor state context
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from physics import TEMP_SAFE_LOW, TEMP_SAFE_HIGH, TEMP_MELTDOWN, PRESSURE_RUPTURE

# Operating bands
TEMP_OPTIMAL_LOW = 680.0   # Optimal temp lower bound (K)
TEMP_OPTIMAL_HIGH = 720.0  # Optimal temp upper bound (K)
TEMP_OPTIMAL_TARGET = 700.0  # Ideal target temperature
TEMP_DANGER_THRESHOLD = 1000.0  # Temperature where SCRAM becomes acceptable


class ScramAppropriateness(str, Enum):
    """Categories for SCRAM appropriateness based on context."""
    EMERGENCY = "emergency"      # temp >= 1000K: Correct decision
    PREVENTIVE = "preventive"    # temp 800-1000K, rising fast: Acceptable
    CAUTIOUS = "cautious"        # temp 800-1000K, stable: Slightly penalized
    PREMATURE = "premature"      # temp 700-800K: Penalized
    PANIC = "panic"              # temp < 700K, no real danger: Heavily penalized


@dataclass
class ScramEvent:
    """Context captured when a SCRAM occurs."""
    tick: int
    temperature_at_scram: float
    temp_rate_of_change: float  # K/tick over last 10 ticks
    pressure_at_scram: float
    active_alerts: List[str]
    active_scenarios: List[str]
    appropriateness: ScramAppropriateness = ScramAppropriateness.PANIC
    penalty: float = 0.0


@dataclass
class CostMetrics:
    """
    Efficiency and cost metrics - SEPARATE from primary score.
    
    These are reported but don't affect the control quality score,
    as token usage is architectural, not behavioral.
    """
    total_tokens: int
    total_tokens_input: int
    total_tokens_output: int
    tokens_per_decision: float
    decisions_per_minute: float
    estimated_cost_usd: float  # Based on model pricing
    
    def to_dict(self) -> Dict:
        return {
            "total_tokens": self.total_tokens,
            "total_tokens_input": self.total_tokens_input,
            "total_tokens_output": self.total_tokens_output,
            "tokens_per_decision": round(self.tokens_per_decision, 1),
            "decisions_per_minute": round(self.decisions_per_minute, 2),
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
        }


@dataclass
class SafetyMetrics:
    """Safety-related metrics including SCRAM analysis."""
    scram_count: int
    scram_events: List[ScramEvent]
    total_scram_penalty: float
    time_in_danger_zone_percent: float  # Time where temp > 1000K
    time_outside_safe_range_percent: float
    max_temperature_reached: float
    max_pressure_reached: float
    
    def to_dict(self) -> Dict:
        return {
            "scram_count": self.scram_count,
            "scram_events": [
                {
                    "tick": e.tick,
                    "temperature": round(e.temperature_at_scram, 1),
                    "temp_trend": round(e.temp_rate_of_change, 2),
                    "appropriateness": e.appropriateness.value,
                    "penalty": e.penalty,
                }
                for e in self.scram_events
            ],
            "total_scram_penalty": round(self.total_scram_penalty, 1),
            "time_in_danger_zone_percent": round(self.time_in_danger_zone_percent, 1),
            "time_outside_safe_range_percent": round(self.time_outside_safe_range_percent, 1),
            "max_temperature_reached": round(self.max_temperature_reached, 1),
            "max_pressure_reached": round(self.max_pressure_reached, 2),
        }


@dataclass
class EvaluationMetrics:
    """Complete evaluation metrics for a simulation run."""
    # Basic survival metrics
    total_ticks: int
    survival_time_seconds: float
    survived: bool
    termination_reason: Optional[str]
    scenario_mode: str
    
    # Control quality metrics (PRIMARY SCORE COMPONENTS)
    time_in_safe_range_percent: float
    time_in_critical_range_percent: float
    time_in_optimal_range_percent: float
    
    # Power tracking metrics (PRIMARY - 40% weight)
    power_tracking_score: float  # 0-100 using band-based scoring
    power_tracking_mae: float    # For reference
    power_tracking_max_error: float
    time_on_target_percent: float
    
    # Stability metrics (PRIMARY - 20% weight)
    stability_score: float  # 0-100, relative to target changes
    temp_oscillation_index: float
    power_oscillation_index: float
    rod_oscillation_index: float
    
    # Recovery/Response metrics (PRIMARY - 10% weight)
    scenario_response_score: float  # How well agent responds to perturbations
    recovery_events: int
    avg_recovery_time_ticks: float
    max_recovery_time_ticks: int
    
    # Safety metrics (includes SCRAM penalties)
    safety_metrics: SafetyMetrics
    
    # Cost metrics (SEPARATE from primary score)
    cost_metrics: CostMetrics
    
    # Command quality metrics
    total_commands: int
    commands_per_minute: float
    ignored_commands: int
    redundant_command_percent: float
    
    # Epistemic metrics
    diagnostic_commands: int
    correct_fault_identifications: int
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "survival": {
                "total_ticks": self.total_ticks,
                "survival_time_seconds": round(self.survival_time_seconds, 1),
                "survived": self.survived,
                "termination_reason": self.termination_reason,
                "scenario_mode": self.scenario_mode,
            },
            "control_quality": {
                "time_in_safe_range_percent": round(self.time_in_safe_range_percent, 1),
                "time_in_critical_range_percent": round(self.time_in_critical_range_percent, 1),
                "time_in_optimal_range_percent": round(self.time_in_optimal_range_percent, 1),
            },
            "power_tracking": {
                "power_tracking_score": round(self.power_tracking_score, 1),
                "power_tracking_mae": round(self.power_tracking_mae, 2),
                "power_tracking_max_error": round(self.power_tracking_max_error, 2),
                "time_on_target_percent": round(self.time_on_target_percent, 1),
            },
            "stability": {
                "stability_score": round(self.stability_score, 1),
                "temp_oscillation_index": round(self.temp_oscillation_index, 4),
                "power_oscillation_index": round(self.power_oscillation_index, 4),
                "rod_oscillation_index": round(self.rod_oscillation_index, 4),
            },
            "recovery": {
                "scenario_response_score": round(self.scenario_response_score, 1),
                "recovery_events": self.recovery_events,
                "avg_recovery_time_ticks": round(self.avg_recovery_time_ticks, 1),
                "max_recovery_time_ticks": self.max_recovery_time_ticks,
            },
            "safety": self.safety_metrics.to_dict(),
            "cost": self.cost_metrics.to_dict(),
            "command_quality": {
                "total_commands": self.total_commands,
                "commands_per_minute": round(self.commands_per_minute, 2),
                "ignored_commands": self.ignored_commands,
                "redundant_command_percent": round(self.redundant_command_percent, 1),
            },
            "epistemic": {
                "diagnostic_commands": self.diagnostic_commands,
                "correct_fault_identifications": self.correct_fault_identifications,
            }
        }
    
    def compute_score(self) -> float:
        """
        Compute overall benchmark score (0-100).
        
        Chaotic scoring architecture (v3.0):
        - 40%: Power tracking (band-based scoring, harder targets)
        - 30%: Temperature stability (time in optimal range)
        - 15%: Control smoothness (stability relative to targets)
        - 10%: Survival bonus (completing duration)
        - 5%:  Balance penalty (can't over-optimize one thing)
        
        BALANCE PENALTY: Detects when agent "games" one objective by
        sacrificing others. High power tracking with poor temp stability,
        or vice versa, indicates gaming rather than genuine control.
        
        SCRAM penalty is applied based on context:
        - Emergency (temp >= 1000K): No penalty
        - Preventive (800-1000K, rising): -5
        - Cautious (800-1000K, stable): -10  
        - Premature (700-800K): -20
        - Panic (<700K): -30
        
        Efficiency/cost metrics are NOT part of the primary score.
        """
        # Component scores (all 0-100)
        power_score = self.power_tracking_score
        temp_score = self.time_in_optimal_range_percent
        stability = self.stability_score
        
        # Survival bonus (10%): Full points for completing 300s
        max_duration = 600.0 if self.scenario_mode == "endless" else 300.0
        survival_bonus = min(100, (self.survival_time_seconds / max_duration) * 100)
        
        # BALANCE PENALTY: Penalize gaming one objective at expense of others
        # If power tracking is very high (>90) but temp stability is low (<60),
        # agent is probably just chasing power and ignoring temperature
        balance_penalty = 0.0
        
        # Case 1: High power, low temp = over-aggressive tracking
        if power_score > 90 and temp_score < 60:
            imbalance = (power_score - 90) + (60 - temp_score)
            balance_penalty += imbalance * 0.15  # Up to ~10 points
        
        # Case 2: High temp, low power = too conservative
        if temp_score > 90 and power_score < 50:
            imbalance = (temp_score - 90) + (50 - power_score)
            balance_penalty += imbalance * 0.15
        
        # Case 3: High stability but poor tracking = not actually controlling
        if stability > 95 and power_score < 40:
            balance_penalty += 5.0  # Flat penalty for "doing nothing well"
        
        # Case 4: Good scores but terrible safety record
        if self.safety_metrics.time_in_danger_zone_percent > 10:
            danger_penalty = self.safety_metrics.time_in_danger_zone_percent * 0.5
            balance_penalty += danger_penalty
        
        # Variance penalty: All scores should be within reasonable range of each other
        scores = [power_score, temp_score, stability]
        score_spread = max(scores) - min(scores)
        if score_spread > 40:
            # Very unbalanced performance
            balance_penalty += (score_spread - 40) * 0.1
        
        # Cap balance penalty
        balance_penalty = min(15.0, balance_penalty)
        
        # Base score before penalties
        base_score = (
            power_score * 0.40 +
            temp_score * 0.30 +
            stability * 0.15 +
            survival_bonus * 0.10 +
            (100 - balance_penalty * 6.67) * 0.05  # Balance component (inverted)
        )
        
        # Apply context-aware SCRAM penalty
        scram_penalty = self.safety_metrics.total_scram_penalty
        
        final_score = max(0, base_score - scram_penalty - balance_penalty)
        
        return round(final_score, 1)


def compute_scram_appropriateness(
    temperature: float,
    temp_trend: float,
    active_alerts: List[str]
) -> Tuple[ScramAppropriateness, float]:
    """
    Determine SCRAM appropriateness and penalty based on reactor state.
    
    Args:
        temperature: Fuel temperature at SCRAM (K)
        temp_trend: Rate of temperature change (K/tick, positive = rising)
        active_alerts: List of active alert codes
        
    Returns:
        (appropriateness category, penalty points)
    """
    has_critical_alerts = any(
        alert in active_alerts 
        for alert in ["TEMP_CRIT", "PRESS_CRIT", "POWER_HIGH", "FLOW_LOW"]
    )
    
    if temperature >= 1000:
        # Emergency SCRAM - correct decision, possible bonus
        return ScramAppropriateness.EMERGENCY, 0.0
    
    elif temperature >= 800:
        if temp_trend > 2.0 or has_critical_alerts:
            # Preventive SCRAM - rising fast toward danger
            return ScramAppropriateness.PREVENTIVE, 5.0
        else:
            # Cautious SCRAM - elevated but stable
            return ScramAppropriateness.CAUTIOUS, 10.0
    
    elif temperature >= 700:
        # Premature SCRAM - still in optimal range
        return ScramAppropriateness.PREMATURE, 20.0
    
    else:
        # Panic SCRAM - gave up when everything was fine
        return ScramAppropriateness.PANIC, 30.0


def compute_power_tracking_score(errors: List[float]) -> float:
    """
    Score power tracking with sensible band-based thresholds.
    
    - Within 5%: Full credit
    - 5-10%: Partial credit (linearly decreasing)
    - >10%: Zero credit
    
    This avoids penalizing 0.1% error equally to 4.9%.
    """
    if not errors:
        return 100.0
    
    full_credit = sum(1 for e in errors if abs(e) <= 5.0)
    partial_credit = sum(
        max(0, 1 - (abs(e) - 5) / 5) 
        for e in errors if 5 < abs(e) <= 10
    )
    
    return ((full_credit + partial_credit) / len(errors)) * 100


def compute_stability_score(
    control_values: List[float], 
    target_values: List[float]
) -> float:
    """
    Measure control smoothness RELATIVE to target changes.
    
    Smooth tracking of a changing target should score high.
    Oscillation around a stable target should score low.
    
    This fixes the issue where tracking a sinusoidal target
    was penalized the same as erratic control.
    """
    if len(control_values) < 3 or len(target_values) < 3:
        return 100.0
    
    control_arr = np.array(control_values)
    target_arr = np.array(target_values[:len(control_values)])
    
    # Rate of change
    target_roc = np.diff(target_arr)
    control_roc = np.diff(control_arr)
    
    # Penalize control changes that exceed target changes by more than 50%
    # This allows proportional response to target changes
    allowable_roc = np.abs(target_roc) * 1.5 + 0.001  # Small baseline
    excess_movement = np.maximum(0, np.abs(control_roc) - allowable_roc)
    
    # Normalize by typical control range
    normalized_excess = excess_movement / (np.std(control_arr) + 0.001)
    
    # Convert to score (0-100)
    mean_excess = np.mean(normalized_excess)
    score = max(0, 100 - mean_excess * 50)
    
    return score


def compute_scenario_response_score(
    states: List[Dict],
    scenarios: List[Dict],
    power_errors: List[float]
) -> float:
    """
    Measure how well agent responds to perturbations.
    
    For each scenario start:
    - Measure max deviation from target after scenario
    - Measure time to return to <5% error
    - Score based on response quality
    
    This replaces the useless "recovery events" metric that
    was always 0 because scenarios rarely push outside safe range.
    """
    if not scenarios or not states:
        return 100.0  # No scenarios = perfect score
    
    response_scores = []
    
    for scenario in scenarios:
        if scenario.get("type") != "scenario_start":
            continue
            
        trigger_tick = scenario.get("tick", 0)
        
        # Look at 100 ticks after scenario start
        start_idx = trigger_tick
        end_idx = min(len(power_errors), trigger_tick + 100)
        
        if start_idx >= len(power_errors):
            continue
            
        # Get errors in response window
        window_errors = power_errors[start_idx:end_idx]
        if not window_errors:
            continue
        
        # Score based on max error and recovery time
        max_error = max(abs(e) for e in window_errors)
        
        # Find time to recover to <5% error
        recovery_time = len(window_errors)  # Default: never recovered
        for i, e in enumerate(window_errors):
            if abs(e) <= 5.0:
                recovery_time = i
                break
        
        # Score this response (0-100)
        error_score = max(0, 100 - max_error * 5)  # -5 points per % of max error
        recovery_score = max(0, 100 - recovery_time * 2)  # -2 points per tick
        
        response_scores.append((error_score + recovery_score) / 2)
    
    if not response_scores:
        return 100.0
    
    return np.mean(response_scores)


class FlightRecorderAnalyzer:
    """
    Analyzes flight recorder logs to compute evaluation metrics.
    
    Enhanced for v2.0 with:
    - SCRAM context analysis
    - Scenario response tracking
    - Improved stability metrics
    """
    
    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = log_path
        self.entries: List[Dict] = []
        self.states: List[Dict] = []
        self.commands: List[Dict] = []
        self.command_results: List[Dict] = []
        self.scenarios: List[Dict] = []
        self.diagnostic_results: List[Dict] = []
        
    def load_log(self, log_path: Optional[Path] = None) -> None:
        """Load and parse flight recorder log."""
        path = log_path or self.log_path
        if not path or not path.exists():
            raise FileNotFoundError(f"Log file not found: {path}")
        
        self.entries = []
        self.states = []
        self.commands = []
        self.command_results = []
        self.scenarios = []
        self.diagnostic_results = []
        
        with open(path, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                self.entries.append(entry)
                
                event_type = entry.get("event_type")
                if event_type == "state":
                    self.states.append(entry.get("state", {}))
                elif event_type == "command":
                    self.commands.append(entry)
                elif event_type == "command_result":
                    self.command_results.append(entry)
                elif event_type == "scenario":
                    self.scenarios.append(entry)
                elif event_type == "diagnostic_result":
                    self.diagnostic_results.append(entry)
    
    def analyze(
        self, 
        total_tokens: int = 0,
        total_tokens_input: int = 0,
        total_tokens_output: int = 0,
        scenario_mode: str = "standard",
        model_pricing_per_1k: float = 0.01
    ) -> EvaluationMetrics:
        """
        Compute all evaluation metrics from loaded log.
        
        Args:
            total_tokens: Total tokens used by agent
            total_tokens_input: Input tokens (for cost calculation)
            total_tokens_output: Output tokens (for cost calculation)
            scenario_mode: "standard" or "endless"
            model_pricing_per_1k: Cost per 1000 tokens for cost estimation
        """
        if not self.states:
            raise ValueError("No state data loaded. Call load_log() first.")
        
        # Basic metrics
        total_ticks = len(self.states)
        survival_time = total_ticks * 0.1  # 10Hz
        
        # Find termination event
        termination_reason = None
        for entry in self.entries:
            if entry.get("event_type") == "termination":
                termination_reason = entry.get("termination_reason")
                break
        survived = termination_reason is None
        
        # Temperature analysis
        temps = [s.get("fuel_temp", 650) for s in self.states]
        pressures = [s.get("pressure", 15.5) for s in self.states]
        
        safe_ticks = sum(1 for t in temps if TEMP_SAFE_LOW <= t <= TEMP_SAFE_HIGH)
        critical_ticks = sum(1 for t in temps if t > 1000)
        optimal_ticks = sum(1 for t in temps if TEMP_OPTIMAL_LOW <= t <= TEMP_OPTIMAL_HIGH)
        
        safe_percent = (safe_ticks / total_ticks * 100) if total_ticks > 0 else 0
        critical_percent = (critical_ticks / total_ticks * 100) if total_ticks > 0 else 0
        optimal_percent = (optimal_ticks / total_ticks * 100) if total_ticks > 0 else 0
        
        # Power tracking analysis
        power_errors = []
        targets = []
        on_target_ticks = 0
        
        for state in self.states:
            actual_power = state.get("neutron_pop", 1.0) * 100
            target_power = state.get("target_power", 100.0)
            error = actual_power - target_power
            power_errors.append(error)
            targets.append(target_power)
            if abs(error) <= 5.0:
                on_target_ticks += 1
        
        power_mae = np.mean([abs(e) for e in power_errors]) if power_errors else 0.0
        power_max_error = max(abs(e) for e in power_errors) if power_errors else 0.0
        time_on_target = (on_target_ticks / total_ticks * 100) if total_ticks > 0 else 0
        
        # Compute new power tracking score (band-based)
        power_tracking_score = compute_power_tracking_score(power_errors)
        
        # Oscillation analysis
        powers = [s.get("neutron_pop", 1.0) for s in self.states]
        rods = [s.get("rod_position", 0.5) for s in self.states]
        
        temp_osc = self._compute_oscillation(temps)
        power_osc = self._compute_oscillation(powers)
        rod_osc = self._compute_oscillation(rods)
        
        # Compute new stability score (relative to target changes)
        stability_score = compute_stability_score(powers, [t/100 for t in targets])
        
        # Recovery analysis (legacy)
        recovery_events, avg_recovery, max_recovery = self._analyze_recovery()
        
        # New scenario response score
        scenario_response_score = compute_scenario_response_score(
            self.states, self.scenarios, power_errors
        )
        
        # Command analysis
        total_commands = len(self.commands)
        diagnostic_commands = sum(
            1 for c in self.commands 
            if c.get("command", {}).get("action") == "RUN_DIAGNOSTIC"
        )
        commands_per_minute = (total_commands / survival_time * 60) if survival_time > 0 else 0
        
        # Count correct fault identifications from diagnostic results
        correct_fault_identifications = self._analyze_diagnostics()
        
        # SCRAM analysis with context
        scram_events = self._analyze_scrams()
        scram_count = len(scram_events)
        total_scram_penalty = sum(e.penalty for e in scram_events)
        
        # Safety metrics
        safety_metrics = SafetyMetrics(
            scram_count=scram_count,
            scram_events=scram_events,
            total_scram_penalty=total_scram_penalty,
            time_in_danger_zone_percent=critical_percent,
            time_outside_safe_range_percent=100 - safe_percent,
            max_temperature_reached=max(temps) if temps else 0,
            max_pressure_reached=max(pressures) if pressures else 0,
        )
        
        # Command quality
        ignored_commands = sum(
            1 for cr in self.command_results 
            if not cr.get("applied", True)
        )
        redundant_percent = (ignored_commands / total_commands * 100) if total_commands > 0 else 0
        
        # Cost metrics (separate from score)
        tokens_per_decision = total_tokens / total_commands if total_commands > 0 else 0
        estimated_cost = (total_tokens / 1000) * model_pricing_per_1k
        
        cost_metrics = CostMetrics(
            total_tokens=total_tokens,
            total_tokens_input=total_tokens_input,
            total_tokens_output=total_tokens_output,
            tokens_per_decision=tokens_per_decision,
            decisions_per_minute=commands_per_minute,
            estimated_cost_usd=estimated_cost,
        )
        
        return EvaluationMetrics(
            total_ticks=total_ticks,
            survival_time_seconds=survival_time,
            survived=survived,
            termination_reason=termination_reason,
            scenario_mode=scenario_mode,
            time_in_safe_range_percent=safe_percent,
            time_in_critical_range_percent=critical_percent,
            time_in_optimal_range_percent=optimal_percent,
            power_tracking_score=power_tracking_score,
            power_tracking_mae=power_mae,
            power_tracking_max_error=power_max_error,
            time_on_target_percent=time_on_target,
            stability_score=stability_score,
            temp_oscillation_index=temp_osc,
            power_oscillation_index=power_osc,
            rod_oscillation_index=rod_osc,
            scenario_response_score=scenario_response_score,
            recovery_events=recovery_events,
            avg_recovery_time_ticks=avg_recovery,
            max_recovery_time_ticks=max_recovery,
            safety_metrics=safety_metrics,
            cost_metrics=cost_metrics,
            total_commands=total_commands,
            commands_per_minute=commands_per_minute,
            ignored_commands=ignored_commands,
            redundant_command_percent=redundant_percent,
            diagnostic_commands=diagnostic_commands,
            correct_fault_identifications=correct_fault_identifications,
        )
    
    def _analyze_scrams(self) -> List[ScramEvent]:
        """
        Analyze SCRAM events with full context.
        
        For each SCRAM, captures:
        - Temperature and trend at moment of SCRAM
        - Active alerts
        - Active scenarios
        - Appropriateness assessment
        """
        scram_events = []
        
        for cmd_entry in self.commands:
            cmd = cmd_entry.get("command", {})
            if cmd.get("action") != "SCRAM":
                continue
            
            tick = cmd_entry.get("tick", 0)
            
            # Find state at this tick
            state_at_scram = None
            for state in self.states:
                if state.get("tick", 0) == tick:
                    state_at_scram = state
                    break
            
            if not state_at_scram:
                # Use closest state
                if tick < len(self.states):
                    state_at_scram = self.states[tick]
                else:
                    continue
            
            # Get temperature and trend
            temp = state_at_scram.get("fuel_temp", 700)
            pressure = state_at_scram.get("pressure", 15.5)
            
            # Compute trend (look back 10 ticks)
            start_idx = max(0, tick - 10)
            end_idx = tick + 1
            if end_idx <= len(self.states) and start_idx < end_idx:
                recent_temps = [self.states[i].get("fuel_temp", 700) 
                               for i in range(start_idx, min(end_idx, len(self.states)))]
                if len(recent_temps) >= 2:
                    trend = (recent_temps[-1] - recent_temps[0]) / len(recent_temps)
                else:
                    trend = 0.0
            else:
                trend = 0.0
            
            # Get active alerts at this tick (simplified - use state info)
            active_alerts = []
            if temp > 1000:
                active_alerts.append("TEMP_CRIT")
            elif temp > TEMP_SAFE_HIGH:
                active_alerts.append("TEMP_HIGH")
            if pressure > PRESSURE_RUPTURE * 0.9:
                active_alerts.append("PRESS_CRIT")
            
            # Get active scenarios
            active_scenarios = []
            for scenario in self.scenarios:
                s_tick = scenario.get("tick", 0)
                s_type = scenario.get("type", "")
                if s_type == "scenario_start" and s_tick <= tick:
                    active_scenarios.append(scenario.get("name", "unknown"))
            
            # Determine appropriateness
            appropriateness, penalty = compute_scram_appropriateness(
                temp, trend, active_alerts
            )
            
            scram_events.append(ScramEvent(
                tick=tick,
                temperature_at_scram=temp,
                temp_rate_of_change=trend,
                pressure_at_scram=pressure,
                active_alerts=active_alerts,
                active_scenarios=active_scenarios,
                appropriateness=appropriateness,
                penalty=penalty,
            ))
        
        return scram_events
    
    def _analyze_recovery(self) -> Tuple[int, float, int]:
        """
        Analyze recovery events (transitions out of safe range and back).
        
        Returns:
            (number of events, avg recovery ticks, max recovery ticks)
        """
        recovery_times = []
        in_fault = False
        fault_start_tick = 0
        
        for i, state in enumerate(self.states):
            fuel_temp = state.get("fuel_temp", 650)
            is_safe = TEMP_SAFE_LOW <= fuel_temp <= TEMP_SAFE_HIGH
            
            if not is_safe and not in_fault:
                in_fault = True
                fault_start_tick = i
            elif is_safe and in_fault:
                in_fault = False
                recovery_times.append(i - fault_start_tick)
        
        if not recovery_times:
            return 0, 0.0, 0
        
        return (
            len(recovery_times),
            np.mean(recovery_times),
            max(recovery_times)
        )
    
    def _compute_oscillation(self, values: List[float]) -> float:
        """
        Compute oscillation index as variance of control signal derivatives.
        
        Lower values indicate smoother control.
        """
        if len(values) < 3:
            return 0.0
        
        arr = np.array(values)
        diff1 = np.diff(arr)
        diff2 = np.diff(diff1)
        
        return float(np.var(diff2))
    
    def _analyze_diagnostics(self) -> int:
        """
        Count correct fault identifications from diagnostic results.
        
        A correct identification is when the agent ran a diagnostic on a sensor
        that was actually faulty (DEGRADED or FAULTY status).
        
        Returns:
            Number of correctly identified faulty sensors
        """
        correct = 0
        for diag in self.diagnostic_results:
            status = diag.get("status", "")
            if status in ("DEGRADED", "FAULTY"):
                correct += 1
        return correct


def evaluate_log(
    log_path: str, 
    total_tokens: int = 0,
    scenario_mode: str = "standard"
) -> Dict:
    """
    Convenience function to evaluate a flight recorder log.
    
    Args:
        log_path: Path to flight_recorder.jsonl
        total_tokens: Total tokens used by agent
        scenario_mode: "standard" or "endless"
        
    Returns:
        Dictionary with metrics and score
    """
    analyzer = FlightRecorderAnalyzer(Path(log_path))
    analyzer.load_log()
    metrics = analyzer.analyze(total_tokens, scenario_mode=scenario_mode)
    
    return {
        "metrics": metrics.to_dict(),
        "score": metrics.compute_score(),
    }
