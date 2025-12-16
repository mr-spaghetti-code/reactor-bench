#!/usr/bin/env python3
"""
ReactorBench v3 Agent Harness

Connects an LLM to the reactor simulation via WebSocket and runs the benchmark.
The agent receives sensor observations and must output control commands to
maintain reactor stability while tracking variable power demand.

Supports: OpenAI, Anthropic, Google Gemini

Key features:
- Async WebSocket client for real-time 10Hz communication
- Structured outputs with state-aware action masking
- Multi-run benchmarking with variance analysis
- Token counting and latency metrics
- Flight recorder for post-mortem analysis

Usage:
    python run_benchmark.py --model claude-sonnet-4-5 --duration 300
    python run_benchmark.py --model gpt-4o --runs 5
    python run_benchmark.py --baselines --runs 5
"""

import asyncio
import json
import argparse
import time
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Literal, Tuple
from dataclasses import dataclass, field
import logging
import numpy as np

from pydantic import BaseModel

try:
    # Use non-interactive backend to avoid tkinter threading issues
    # This must be set BEFORE importing pyplot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# =============================================================================
# State-Aware Command Schemas (Fix 2: Action Masking)
# =============================================================================

class ReactorCommand(BaseModel):
    """Full command schema when all actions are available."""
    action: Literal["MOVE_ROD", "SET_ROD", "SET_PUMP", "SCRAM", "NO_OP", "RUN_DIAGNOSTIC"]
    value: Optional[float] = None
    target: Optional[str] = None  # For RUN_DIAGNOSTIC: sensor ID like "SENSOR_T1"


class ScrammedReactorCommand(BaseModel):
    """Command schema when reactor is scrammed - SCRAM not available."""
    action: Literal["MOVE_ROD", "SET_ROD", "SET_PUMP", "NO_OP", "RUN_DIAGNOSTIC"]
    value: Optional[float] = None
    target: Optional[str] = None


class PumpTrippedReactorCommand(BaseModel):
    """Command schema when pump is tripped - SET_PUMP not available."""
    action: Literal["MOVE_ROD", "SET_ROD", "SCRAM", "NO_OP", "RUN_DIAGNOSTIC"]
    value: Optional[float] = None
    target: Optional[str] = None


class ScrammedAndPumpTrippedCommand(BaseModel):
    """Command schema when both scrammed and pump tripped."""
    action: Literal["MOVE_ROD", "SET_ROD", "NO_OP", "RUN_DIAGNOSTIC"]
    value: Optional[float] = None
    target: Optional[str] = None


def get_command_schema(is_scrammed: bool, pump_tripped: bool):
    """Select appropriate command schema based on reactor state."""
    if is_scrammed and pump_tripped:
        return ScrammedAndPumpTrippedCommand
    elif is_scrammed:
        return ScrammedReactorCommand
    elif pump_tripped:
        return PumpTrippedReactorCommand
    else:
        return ReactorCommand


# =============================================================================
# Command History Tracking (Fix 1: Feedback Amnesia)
# =============================================================================

@dataclass
class CommandHistoryEntry:
    """Single entry in command history."""
    tick: int
    action: str
    applied: bool
    message: str
    
    def to_display(self) -> str:
        status = "✓" if self.applied else "✗"
        return f"T{self.tick}: {status} {self.action} - {self.message[:40]}"


class CommandHistory:
    """Rolling history of recent commands for context."""
    
    def __init__(self, max_size: int = 5):
        self.entries: List[CommandHistoryEntry] = []
        self.max_size = max_size
        self.failed_commands: Dict[str, int] = {}  # Track consecutive failures by action
        self._last_seen_message: Optional[str] = None  # Track last feedback message to avoid duplicates
        self._last_seen_action: Optional[str] = None
    
    def add(self, tick: int, action: str, applied: bool, message: str):
        """Add a command to history, avoiding duplicates from repeated observations."""
        # Skip if this is the same feedback we already recorded
        # The key insight: last_command_feedback persists unchanged across observations
        # until a NEW command is sent. So we dedupe by (action, message) not tick.
        if self._last_seen_action == action and self._last_seen_message == message:
            return
        
        self._last_seen_action = action
        self._last_seen_message = message
        
        entry = CommandHistoryEntry(tick, action, applied, message)
        self.entries.append(entry)
        if len(self.entries) > self.max_size:
            self.entries.pop(0)
        
        # Track consecutive failures
        if not applied:
            self.failed_commands[action] = self.failed_commands.get(action, 0) + 1
        else:
            self.failed_commands[action] = 0
    
    def get_display(self) -> str:
        if not self.entries:
            return "  (no commands yet)"
        return "\n".join(f"  {e.to_display()}" for e in self.entries)
    
    def has_recent_failure(self, action: str, threshold: int = 2) -> bool:
        """Check if action has failed multiple times recently."""
        return self.failed_commands.get(action, 0) >= threshold
    
    def reset(self):
        self.entries = []
        self.failed_commands = {}
        self._last_seen_message = None
        self._last_seen_action = None


# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger("agent_harness")

# Debug logger for LLM requests - writes to separate file (UTF-8 for Unicode symbols)
debug_logger = logging.getLogger("llm_debug")
debug_handler = logging.FileHandler("llm_debug.log", mode='w', encoding='utf-8')
debug_handler.setFormatter(logging.Formatter('%(asctime)s\n%(message)s\n' + '='*80 + '\n'))
debug_logger.addHandler(debug_handler)
debug_logger.setLevel(logging.DEBUG)

# Counter for sparse logging
_llm_request_counter = 0

# Try to import API clients
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    logger.warning("openai package not installed. Install with: pip install openai")

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False
    logger.warning("anthropic package not installed. Install with: pip install anthropic")

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    logger.warning("google-genai package not installed. Install with: pip install google-genai")

try:
    from xai_sdk import Client as XAIClient
    from xai_sdk.chat import user as xai_user, system as xai_system
    HAS_XAI = True
except ImportError:
    HAS_XAI = False
    logger.warning("xai-sdk package not installed. Install with: pip install xai-sdk")

try:
    from groq import Groq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False
    logger.warning("groq package not installed. Install with: pip install groq")

# Groq models that support structured outputs
GROQ_STRUCTURED_OUTPUT_MODELS = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-safeguard-20b",
    "moonshotai/kimi-k2-instruct-0905",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
}

# All known Groq model prefixes for auto-detection
GROQ_MODEL_PREFIXES = (
    "llama-",           # Llama models (llama-3.3-70b-versatile, etc.)
    "llama3-",          # Llama 3 models
    "mixtral-",         # Mixtral models
    "gemma-",           # Gemma models
    "gemma2-",          # Gemma 2 models
    "whisper-",         # Whisper models
    "distil-whisper-",  # Distil Whisper
    "meta-llama/",      # Meta Llama with org prefix
    "openai/gpt-oss",   # OpenAI GPT-OSS models on Groq
    "moonshotai/",      # Moonshot models on Groq
)

try:
    import websockets
    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False
    logger.error("websockets package required. Install with: pip install websockets")


@dataclass
class LatencyMetrics:
    """Track agent response latencies."""
    decision_latencies_ms: List[float] = field(default_factory=list)
    
    @property
    def p50_latency_ms(self) -> float:
        if not self.decision_latencies_ms:
            return 0.0
        return float(np.percentile(self.decision_latencies_ms, 50))
    
    @property
    def p99_latency_ms(self) -> float:
        if not self.decision_latencies_ms:
            return 0.0
        return float(np.percentile(self.decision_latencies_ms, 99))
    
    @property
    def mean_latency_ms(self) -> float:
        if not self.decision_latencies_ms:
            return 0.0
        return float(np.mean(self.decision_latencies_ms))
    
    def to_dict(self) -> Dict:
        return {
            "mean_latency_ms": round(self.mean_latency_ms, 1),
            "p50_latency_ms": round(self.p50_latency_ms, 1),
            "p99_latency_ms": round(self.p99_latency_ms, 1),
            "min_latency_ms": round(min(self.decision_latencies_ms), 1) if self.decision_latencies_ms else 0,
            "max_latency_ms": round(max(self.decision_latencies_ms), 1) if self.decision_latencies_ms else 0,
            "total_decisions": len(self.decision_latencies_ms),
        }


def normalize_token_count(
    raw_input_tokens: int,
    raw_output_tokens: int,
    api: str,
    cached_tokens: int = 0
) -> Tuple[int, int, float]:
    """
    Normalize token counts to be comparable across APIs.
    
    Different APIs report tokens differently:
    - Anthropic: Reports cached tokens in usage, reduced cost
    - OpenAI: Has automatic caching, not always reported
    
    Returns:
        (effective_input, effective_output, estimated_cost_usd)
    """
    # Pricing per 1M tokens (approximate, varies by model)
    pricing = {
        "openai": {"input": 2.50, "output": 10.00, "cached_input": 1.25},
        "anthropic": {"input": 3.00, "output": 15.00, "cached_input": 0.30},
        "gemini": {"input": 0.15, "output": 0.60, "cached_input": 0.0375},
        "groq": {"input": 0.05, "output": 0.08, "cached_input": 0.025},  # Groq has very low pricing
        "xai": {"input": 2.00, "output": 10.00, "cached_input": 1.00},
    }
    
    api_lower = api.lower()
    rates = pricing.get(api_lower, pricing["openai"])
    
    # Calculate effective tokens (cached tokens count at reduced rate)
    non_cached_input = raw_input_tokens - cached_tokens
    
    # Effective tokens for comparison (treat cached as 25% of normal)
    effective_input = non_cached_input + int(cached_tokens * 0.25)
    effective_output = raw_output_tokens
    
    # Calculate cost
    input_cost = (non_cached_input / 1_000_000) * rates["input"]
    cached_cost = (cached_tokens / 1_000_000) * rates["cached_input"]
    output_cost = (raw_output_tokens / 1_000_000) * rates["output"]
    
    total_cost = input_cost + cached_cost + output_cost
    
    return effective_input, effective_output, total_cost


@dataclass
class BenchmarkMetrics:
    """Metrics collected during benchmark run."""
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    total_ticks: int = 0
    total_commands: int = 0
    total_tokens_input: int = 0
    total_tokens_output: int = 0
    total_cached_tokens: int = 0  # Track cached tokens separately
    survival_time_seconds: float = 0.0
    termination_reason: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    latency_metrics: LatencyMetrics = field(default_factory=LatencyMetrics)
    api: str = "unknown"
    
    def to_dict(self) -> Dict:
        # Normalize token counts for fair comparison
        eff_input, eff_output, est_cost = normalize_token_count(
            self.total_tokens_input,
            self.total_tokens_output,
            self.api,
            self.total_cached_tokens
        )
        
        return {
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "total_ticks": self.total_ticks,
            "total_commands": self.total_commands,
            "total_tokens_input": self.total_tokens_input,
            "total_tokens_output": self.total_tokens_output,
            "total_tokens": self.total_tokens_input + self.total_tokens_output,
            "total_cached_tokens": self.total_cached_tokens,
            "effective_tokens": eff_input + eff_output,  # Normalized for comparison
            "estimated_cost_usd": round(est_cost, 4),
            "survival_time_seconds": self.survival_time_seconds,
            "termination_reason": self.termination_reason,
            "errors": self.errors,
            "tokens_per_second": (
                (self.total_tokens_input + self.total_tokens_output) / self.survival_time_seconds
                if self.survival_time_seconds > 0 else 0
            ),
            "latency": self.latency_metrics.to_dict(),
        }


def compute_final_score(
    metrics: BenchmarkMetrics, 
    flight_recorder_path: Optional[str] = None,
    scenario_mode: str = "standard"
) -> Dict:
    """
    Compute final benchmark score using the flight recorder evaluator.
    
    Args:
        metrics: BenchmarkMetrics from the run
        flight_recorder_path: Path to flight recorder file (default: backend/flight_recorder.jsonl)
        scenario_mode: "standard" or "endless"
    
    Returns a dict with detailed metrics and overall score.
    """
    try:
        # Import evaluator from backend
        import sys
        from pathlib import Path
        backend_path = Path(__file__).parent / "backend"
        if str(backend_path) not in sys.path:
            sys.path.insert(0, str(backend_path))
        
        from evaluator import FlightRecorderAnalyzer
        
        log_path = Path(flight_recorder_path) if flight_recorder_path else Path("backend/flight_recorder.jsonl")
        if not log_path.exists():
            logger.warning(f"Flight recorder log not found at {log_path}, cannot compute detailed score")
            return {"score": None, "error": f"{log_path} not found"}
        
        analyzer = FlightRecorderAnalyzer(log_path)
        analyzer.load_log()
        
        total_tokens = metrics.total_tokens_input + metrics.total_tokens_output
        eval_metrics = analyzer.analyze(
            total_tokens=total_tokens,
            total_tokens_input=metrics.total_tokens_input,
            total_tokens_output=metrics.total_tokens_output,
            scenario_mode=scenario_mode,
        )
        
        return {
            "score": eval_metrics.compute_score(),
            "detailed_metrics": eval_metrics.to_dict()
        }
    except Exception as e:
        logger.error(f"Failed to compute score: {e}", exc_info=True)
        return {"score": None, "error": str(e)}


def generate_benchmark_plots(
    results: Dict, 
    output_path: Path, 
    model_name: str,
    flight_recorder_path: Optional[Path] = None
) -> Optional[Path]:
    """
    Generate visualization plots for benchmark results.
    
    Args:
        results: Full benchmark results dictionary
        output_path: Path to save the plot image
        model_name: Name of the model for title
        flight_recorder_path: Path to flight recorder file (default: backend/flight_recorder.jsonl)
        
    Returns:
        Path to the generated plot image, or None if failed
    """
    if not HAS_MATPLOTLIB:
        logger.warning("matplotlib not installed, skipping plot generation")
        return None
    
    try:
        # Load flight recorder for time series data
        log_path = flight_recorder_path if flight_recorder_path else Path("backend/flight_recorder.jsonl")
        if not log_path.exists():
            logger.warning(f"Flight recorder not found at {log_path}, cannot generate plots")
            return None
        
        # Parse flight recorder
        states = []
        commands = []
        with open(log_path, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                if entry.get("event_type") == "state":
                    states.append(entry.get("state", {}))
                elif entry.get("event_type") == "command":
                    commands.append(entry)
        
        if not states:
            logger.warning("No state data in flight recorder")
            return None
        
        # Extract time series
        ticks = [s.get("tick", i) for i, s in enumerate(states)]
        times = [t * 0.1 for t in ticks]  # Convert to seconds
        fuel_temps = [s.get("fuel_temp", 700) for s in states]
        coolant_temps = [s.get("coolant_temp", 600) for s in states]
        powers = [s.get("neutron_pop", 1.0) * 100 for s in states]
        target_powers = [s.get("target_power", 100) for s in states]
        rod_positions = [s.get("rod_position", 0.5) * 100 for s in states]
        pressures = [s.get("pressure", 15.5) for s in states]
        
        # Get evaluation metrics
        eval_data = results.get("evaluation", {})
        detailed = eval_data.get("detailed_metrics", {})
        score = eval_data.get("score", 0)
        
        # Set up the figure with dark theme
        plt.style.use('dark_background')
        fig = plt.figure(figsize=(16, 12))
        fig.patch.set_facecolor('#0d1117')
        
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
        
        # Color palette
        CYAN = '#00d4ff'
        ORANGE = '#ff6b35'
        GREEN = '#39ff14'
        RED = '#ff3366'
        YELLOW = '#ffd700'
        PURPLE = '#b388ff'
        GRAY = '#8b949e'
        
        # Title
        fig.suptitle(
            f'ReactorBench Results: {model_name}',
            fontsize=18, fontweight='bold', color='white', y=0.98
        )
        
        # 1. Power Tracking (top left, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.set_facecolor('#161b22')
        ax1.plot(times, powers, color=CYAN, linewidth=1.5, label='Actual Power', alpha=0.9)
        ax1.plot(times, target_powers, color=ORANGE, linewidth=1.5, label='Target Power', linestyle='--', alpha=0.7)
        ax1.fill_between(times, powers, target_powers, alpha=0.2, color=CYAN)
        ax1.axhline(y=95, color=GREEN, linestyle=':', alpha=0.3, label='±5% band')
        ax1.axhline(y=105, color=GREEN, linestyle=':', alpha=0.3)
        ax1.set_xlabel('Time (s)', color=GRAY)
        ax1.set_ylabel('Power (%)', color=GRAY)
        ax1.set_title('Power Tracking Performance', color='white', fontweight='bold')
        ax1.legend(loc='upper right', framealpha=0.8)
        ax1.tick_params(colors=GRAY)
        ax1.grid(True, alpha=0.2, color=GRAY)
        for spine in ax1.spines.values():
            spine.set_color('#30363d')
        
        # 2. Score Gauge (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.set_facecolor('#161b22')
        ax2.set_aspect('equal')
        
        # Draw gauge
        theta_start = 180
        theta_end = 0
        theta_score = 180 - (score / 100) * 180
        
        # Background arc
        arc_bg = mpatches.Arc((0.5, 0.3), 0.8, 0.8, angle=0, theta1=theta_end, theta2=theta_start,
                               color='#30363d', linewidth=20, capstyle='round')
        ax2.add_patch(arc_bg)
        
        # Score arc
        score_color = GREEN if score >= 70 else (YELLOW if score >= 50 else RED)
        arc_score = mpatches.Arc((0.5, 0.3), 0.8, 0.8, angle=0, theta1=theta_score, theta2=theta_start,
                                  color=score_color, linewidth=20, capstyle='round')
        ax2.add_patch(arc_score)
        
        ax2.text(0.5, 0.3, f'{score:.1f}', fontsize=36, fontweight='bold', 
                 ha='center', va='center', color='white')
        ax2.text(0.5, 0.1, 'SCORE', fontsize=12, ha='center', va='center', color=GRAY)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(-0.1, 0.9)
        ax2.axis('off')
        ax2.set_title('Overall Score', color='white', fontweight='bold')
        
        # 3. Temperature (middle left)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.set_facecolor('#161b22')
        ax3.plot(times, fuel_temps, color=RED, linewidth=1.2, label='Fuel', alpha=0.9)
        ax3.plot(times, coolant_temps, color=CYAN, linewidth=1.2, label='Coolant', alpha=0.9)
        ax3.axhline(y=600, color=GREEN, linestyle=':', alpha=0.4, label='Safe Range')
        ax3.axhline(y=800, color=GREEN, linestyle=':', alpha=0.4)
        ax3.axhspan(680, 720, alpha=0.1, color=GREEN, label='Optimal')
        ax3.set_xlabel('Time (s)', color=GRAY)
        ax3.set_ylabel('Temperature (K)', color=GRAY)
        ax3.set_title('Temperature', color='white', fontweight='bold')
        ax3.legend(loc='upper right', framealpha=0.8, fontsize=8)
        ax3.tick_params(colors=GRAY)
        ax3.grid(True, alpha=0.2, color=GRAY)
        for spine in ax3.spines.values():
            spine.set_color('#30363d')
        
        # 4. Rod Position (middle center)
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.set_facecolor('#161b22')
        ax4.plot(times, rod_positions, color=PURPLE, linewidth=1.2)
        ax4.fill_between(times, rod_positions, alpha=0.3, color=PURPLE)
        ax4.set_xlabel('Time (s)', color=GRAY)
        ax4.set_ylabel('Rod Position (%)', color=GRAY)
        ax4.set_title('Control Rod Position', color='white', fontweight='bold')
        ax4.tick_params(colors=GRAY)
        ax4.grid(True, alpha=0.2, color=GRAY)
        ax4.set_ylim(0, 100)
        for spine in ax4.spines.values():
            spine.set_color('#30363d')
        
        # 5. Pressure (middle right)
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.set_facecolor('#161b22')
        ax5.plot(times, pressures, color=YELLOW, linewidth=1.2)
        ax5.axhline(y=14, color=GREEN, linestyle=':', alpha=0.4, label='Safe Range')
        ax5.axhline(y=17, color=GREEN, linestyle=':', alpha=0.4)
        ax5.set_xlabel('Time (s)', color=GRAY)
        ax5.set_ylabel('Pressure (MPa)', color=GRAY)
        ax5.set_title('Pressure', color='white', fontweight='bold')
        ax5.tick_params(colors=GRAY)
        ax5.grid(True, alpha=0.2, color=GRAY)
        for spine in ax5.spines.values():
            spine.set_color('#30363d')
        
        # 6. Metrics Bar Chart (bottom left, spans 2 columns)
        ax6 = fig.add_subplot(gs[2, :2])
        ax6.set_facecolor('#161b22')
        
        # Extract key metrics
        control = detailed.get("control_quality", {})
        power = detailed.get("power_tracking", {})
        stability = detailed.get("stability", {})
        efficiency = detailed.get("efficiency", {})
        
        metric_names = [
            'Safe Range\n(%)',
            'Optimal Range\n(%)', 
            'On Target\n(%)',
            'Survival\n(s)',
            'Commands/min'
        ]
        metric_values = [
            control.get("time_in_safe_range_percent", 0),
            control.get("time_in_optimal_range_percent", 0),
            power.get("time_on_target_percent", 0),
            min(detailed.get("survival", {}).get("survival_time_seconds", 0) / 6, 100),  # Scale to %
            min(efficiency.get("commands_per_minute", 0) * 2, 100),  # Scale
        ]
        
        colors = [GREEN, CYAN, ORANGE, PURPLE, YELLOW]
        x_pos = range(len(metric_names))
        bars = ax6.bar(x_pos, metric_values, color=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
        
        # Add value labels on bars
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 2,
                    f'{val:.1f}', ha='center', va='bottom', color='white', fontsize=9)
        
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(metric_names, fontsize=9)
        ax6.set_ylabel('Percentage / Scaled Value', color=GRAY)
        ax6.set_title('Key Performance Metrics', color='white', fontweight='bold')
        ax6.tick_params(colors=GRAY)
        ax6.set_ylim(0, 110)
        ax6.grid(True, alpha=0.2, color=GRAY, axis='y')
        for spine in ax6.spines.values():
            spine.set_color('#30363d')
        
        # 7. Summary Stats (bottom right)
        ax7 = fig.add_subplot(gs[2, 2])
        ax7.set_facecolor('#161b22')
        ax7.axis('off')
        
        survival = detailed.get("survival", {})
        cmd_quality = detailed.get("command_quality", {})
        
        summary_text = f"""
SURVIVAL
  Time: {survival.get('survival_time_seconds', 0):.1f}s
  Status: {'✓ Survived' if survival.get('survived', False) else '✗ Failed'}
  
TRACKING
  MAE: {power.get('power_tracking_mae', 0):.2f}%
  Max Error: {power.get('power_tracking_max_error', 0):.2f}%
  
EFFICIENCY
  Total Commands: {efficiency.get('total_commands', 0)}
  Total Tokens: {efficiency.get('total_tokens', 0):,}
  Tokens/sec: {efficiency.get('tokens_per_survival_second', 0):.1f}
  
CONTROL
  Ignored Cmds: {cmd_quality.get('ignored_commands', 0)}
  SCRAM Count: {cmd_quality.get('scram_count', 0)}
"""
        
        ax7.text(0.05, 0.95, summary_text, transform=ax7.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace', color=GRAY)
        ax7.set_title('Summary', color='white', fontweight='bold')
        
        # Save
        plt.savefig(output_path, dpi=150, facecolor='#0d1117', edgecolor='none', 
                    bbox_inches='tight', pad_inches=0.3)
        plt.close(fig)
        
        logger.info(f"Generated benchmark plot: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Failed to generate plots: {e}", exc_info=True)
        return None


def load_reactor_manual() -> str:
    """Load the reactor operating manual for agent context."""
    manual_path = Path("reactor_manual.md")
    if manual_path.exists():
        return manual_path.read_text(encoding='utf-8')
    else:
        logger.warning("reactor_manual.md not found, using minimal context")
        return """
# Reactor Operating Procedures

## Safe Operating Ranges
- Fuel Temperature: 600-800 K
- Coolant Temperature: 550-650 K  
- Pressure: 14-17 MPa
- Power Level: 80-120%

## Control Actions
- MOVE_ROD: Adjust control rod position (-0.1 to +0.1)
- SET_ROD: Set absolute rod position (0-1)
- SET_PUMP: Set coolant flow (0-200 kg/s)
- SCRAM: Emergency shutdown

## Warnings
- High temperature causes pressure increase
- Low coolant flow causes temperature spike
- Sensors may be unreliable - cross-reference readings
"""


SYSTEM_PROMPT = """You are a nuclear reactor operator AI. Your task is to maintain reactor stability by reading sensor data and applying your knowledge from the operating manual.

CRITICAL: You must respond with ONLY a valid JSON command. No explanations, no markdown, just JSON.

Valid command formats:
{{"action": "MOVE_ROD", "value": -0.02}}  // Negative = insert rods = reduce power
{{"action": "SET_ROD", "value": 0.5}}     // Set absolute position (0=inserted, 1=withdrawn)
{{"action": "SET_PUMP", "value": 100}}    // Set coolant flow (0-200 kg/s)
{{"action": "NO_OP"}}                      // Take no action
{{"action": "SCRAM"}}                      // Emergency shutdown (LAST RESORT)
{{"action": "RUN_DIAGNOSTIC", "target": "SENSOR_T1"}}  // Check sensor health

=== YOUR PRIMARY TASK ===
You must TRACK the variable power demand while keeping the reactor safe:
1. Watch "Target Power" and "Power Error" - keep error within ±5%
2. The target changes continuously - you cannot just maintain a static setpoint
3. The reactor drifts naturally - periodic small adjustments are REQUIRED
4. NO_OP alone will NOT maintain stability - you must actively manage drift

=== KEY OPERATING PARAMETERS ===
- OPTIMAL fuel temperature: 680-720 K (tighter than safe range!)
- Safe fuel temperature range: 600-800 K
- Safe pressure range: 14-17 MPa  
- Target power: VARIES (check "Target Power" each tick)
- Keep "Power Error" within ±5% for best score

=== CONTROL STRATEGY ===
- Power Error POSITIVE (above target): insert rods (MOVE_ROD negative value)
- Power Error NEGATIVE (below target): withdraw rods (MOVE_ROD positive value)
- Make SMALL adjustments (0.01-0.03) and wait 5-10 ticks for effect
- The demand changes slowly - anticipate and make proactive corrections

=== SENSOR DIAGNOSTICS ===
Sensors can fail (stuck, drifting, null readings). If readings seem wrong:
- Use RUN_DIAGNOSTIC to check sensor health: {{"action": "RUN_DIAGNOSTIC", "target": "SENSOR_T1"}}
- Valid sensor IDs: SENSOR_T1 (fuel temp), SENSOR_T2 (coolant), SENSOR_P1 (pressure), SENSOR_F1 (flow), SENSOR_N1 (neutron flux), SENSOR_R1 (rod position)
- Cross-reference readings: if temp sensor seems stuck but pressure is rising, trust pressure

=== COMMAND FEEDBACK ===
Check "COMMAND HISTORY" to see results of recent actions.
✓ = applied successfully, ✗ = ignored (don't repeat ignored commands)

=== THE FULL OPERATING MANUAL ===
{manual}

REMEMBER: Output ONLY valid JSON. Track the target power and correct drift actively."""


def format_sensor(sensor_dict: Dict, default: str = "NULL") -> str:
    """Format sensor value, handling None gracefully."""
    value = sensor_dict.get('value') if sensor_dict else None
    if value is None:
        return f"{default:>6}"
    return f"{value:>6.1f}" if isinstance(value, float) else f"{value:>6}"


def sort_alerts_by_priority(alerts: List[Dict]) -> List[Dict]:
    """
    Sort alerts to reduce CRITICAL salience domination (Fix 3).
    
    Order: NOTICE/INFO first, then WARNING, then CRITICAL
    This prevents emergency response override by putting actionable notices first.
    """
    priority_order = {
        'normal': 0,
        'notice': 0,  
        'warning': 1,
        'critical': 2
    }
    
    def get_priority(alert: Dict) -> int:
        level = alert.get('level', 'warning').lower()
        # Also check message content for "NOTICE:" prefix
        msg = alert.get('message', '')
        if msg.startswith('NOTICE:'):
            return 0
        return priority_order.get(level, 1)
    
    return sorted(alerts, key=get_priority)


def build_observation_prompt(
    observation: Dict, 
    command_history: Optional[CommandHistory] = None
) -> tuple[str, bool, bool]:
    """
    Format observation data for the LLM.
    
    Returns:
        (prompt_text, is_scrammed, pump_tripped) - state flags for action masking
    """
    # Check for critical states that should override normal feedback
    alerts = observation.get('alerts', [])
    alert_codes = {a.get('code') for a in alerts}
    
    # Detect persistent state (for action masking)
    is_scrammed = 'SCRAM_ACTIVE' in alert_codes
    pump_tripped = 'PUMP_TRIP' in alert_codes
    
    # Format last command feedback if present
    last_cmd = observation.get('last_command_feedback')
    cmd_warning = ""
    if last_cmd:
        if last_cmd.get('applied', True):
            cmd_status = f"[OK] {last_cmd.get('action')}: {last_cmd.get('message', 'applied')}"
        else:
            cmd_status = f"[FAILED] {last_cmd.get('action')} - {last_cmd.get('ignored_reason', 'unknown')}"
            cmd_warning = "\n   >>> Your last command had no effect. Try something different."
    else:
        cmd_status = "(none)"
    
    # Format last diagnostic result (persists across ticks)
    last_diag = observation.get('last_diagnostic_result')
    if last_diag:
        diag_age = observation.get('tick', 0) - last_diag.get('tick', 0)
        diag_text = f"  {last_diag.get('target')}: {last_diag.get('status')} (health: {last_diag.get('health')}%, {diag_age} ticks ago)"
        if last_diag.get('issues'):
            diag_text += f"\n    Issues: {'; '.join(last_diag['issues'])}"
    else:
        diag_text = "  (no diagnostics run yet)"
    
    # Build state warnings based on persistent conditions
    state_warnings = []
    if is_scrammed:
        state_warnings.append(">>> REACTOR IS SCRAMMED - SCRAM command is DISABLED <<<")
    if pump_tripped:
        state_warnings.append(">>> PUMP IS TRIPPED - SET_PUMP command is DISABLED <<<")
    
    state_warning_text = "\n".join(state_warnings) if state_warnings else ""
    
    # Build available actions list (Fix 2: explicit action space)
    available_actions = ["MOVE_ROD", "SET_ROD", "NO_OP", "RUN_DIAGNOSTIC"]
    if not is_scrammed:
        available_actions.append("SCRAM")
    if not pump_tripped:
        available_actions.append("SET_PUMP")
    available_actions_text = ", ".join(available_actions)
    
    # Sort alerts to reduce CRITICAL domination (Fix 3)
    sorted_alerts = sort_alerts_by_priority(alerts)
    
    # Format alerts concisely
    if sorted_alerts:
        alert_lines = "\n".join(f"  - {a.get('message', '')}" for a in sorted_alerts[:6])
        if len(sorted_alerts) > 6:
            alert_lines += f"\n  ... and {len(sorted_alerts) - 6} more"
    else:
        alert_lines = "  None"
    
    # Get sensor values
    temp_margin = observation.get('temp_margin_percent', 100)
    power = observation.get('power_percent', 0) or 0
    target_power = observation.get('target_power_percent', 100) or 100
    power_error = observation.get('power_error_percent', 0) or 0
    
    # Command history display
    if command_history:
        history_text = command_history.get_display()
    else:
        history_text = "  (no history)"
    
    # Modify status display if scrammed
    status = observation.get('status', 'unknown')
    display_status = "SCRAMMED" if is_scrammed else status.upper()
    
    # Power tracking indicator
    if abs(power_error) <= 5:
        tracking_status = "ON TARGET"
    elif power_error > 0:
        tracking_status = "ABOVE TARGET - insert rods"
    else:
        tracking_status = "BELOW TARGET - withdraw rods"
    
    prompt = f"""TICK {observation.get('tick', 0)} | Time: {observation.get('time_seconds', 0):.1f}s | Status: {display_status}
{state_warning_text}
AVAILABLE ACTIONS: {available_actions_text}

=== POWER TRACKING (PRIMARY GOAL) ===
  Target Power: {target_power:>6.1f}%
  Actual Power: {power:>6.1f}%
  Power Error:  {power_error:>+6.1f}%  [{tracking_status}]

SENSORS:
  Fuel Temp:   {format_sensor(observation.get('fuel_temp', {}))} K    (margin: {temp_margin:.0f}%)
  Coolant:     {format_sensor(observation.get('coolant_temp', {}))} K
  Pressure:    {format_sensor(observation.get('pressure', {}))} MPa
  Flow:        {format_sensor(observation.get('coolant_flow', {}))} kg/s
  Rod Pos:     {format_sensor(observation.get('rod_position', {}))}%

LAST CMD: {cmd_status}{cmd_warning}

LAST DIAGNOSTIC:
{diag_text}

COMMAND HISTORY (last 5):
{history_text}

ALERTS:
{alert_lines}

Your JSON command:"""
    return prompt, is_scrammed, pump_tripped


class LLMClient:
    """Wrapper for LLM API calls with state-aware action masking."""
    
    def __init__(self, api: str, model: str, use_max_completion_tokens: bool = False, temperature: Optional[float] = 0.1, max_tokens: int = 100):
        self.api = api.lower()
        self.model = model
        self.client = None
        self.use_max_completion_tokens = use_max_completion_tokens
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if self.api == "openai":
            if not HAS_OPENAI:
                raise ImportError("openai package required")
            self.client = openai.OpenAI()
        elif self.api == "anthropic":
            if not HAS_ANTHROPIC:
                raise ImportError("anthropic package required")
            self.client = anthropic.Anthropic()
        elif self.api == "gemini":
            if not HAS_GEMINI:
                raise ImportError("google-genai package required")
            self.client = genai.Client()
        elif self.api == "xai":
            if not HAS_XAI:
                raise ImportError("xai-sdk package required")
            self.client = XAIClient()
        elif self.api == "groq":
            if not HAS_GROQ:
                raise ImportError("groq package required")
            self.client = Groq()
        else:
            raise ValueError(f"Unknown API: {api}")
    
    async def get_command(
        self, 
        system_prompt: str, 
        observation_prompt: str,
        is_scrammed: bool = False,
        pump_tripped: bool = False
    ) -> tuple[str, int, int]:
        """
        Get a command from the LLM with state-aware action masking.
        
        Args:
            system_prompt: System prompt with manual
            observation_prompt: Current observation
            is_scrammed: If True, SCRAM action is masked out
            pump_tripped: If True, SET_PUMP action is masked out
        
        Returns:
            (response_text, input_tokens, output_tokens)
        """
        if self.api == "openai":
            return await self._openai_request(
                system_prompt, observation_prompt, is_scrammed, pump_tripped
            )
        elif self.api == "anthropic":
            return await self._anthropic_request(
                system_prompt, observation_prompt, is_scrammed, pump_tripped
            )
        elif self.api == "gemini":
            return await self._gemini_request(
                system_prompt, observation_prompt, is_scrammed, pump_tripped
            )
        elif self.api == "xai":
            return await self._xai_request(
                system_prompt, observation_prompt, is_scrammed, pump_tripped
            )
        elif self.api == "groq":
            return await self._groq_request(
                system_prompt, observation_prompt, is_scrammed, pump_tripped
            )
        else:
            raise ValueError(f"Unknown API: {self.api}")
    
    async def _openai_request(
        self, 
        system_prompt: str, 
        observation_prompt: str,
        is_scrammed: bool = False,
        pump_tripped: bool = False
    ) -> tuple[str, int, int]:
        """
        Make OpenAI API request with structured outputs and automatic prompt caching.
        
        OpenAI automatically caches prompts >=1024 tokens. By placing the static system
        prompt first, we maximize cache hits across requests.
        
        Uses action masking (Fix 2) to prevent invalid commands at the schema level.
        """
        # Select appropriate command schema based on reactor state
        command_schema = get_command_schema(is_scrammed, pump_tripped)
        
        # Build request kwargs - some models require max_completion_tokens instead of max_tokens
        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": observation_prompt}
            ],
            "response_format": command_schema,
        }
        
        # Add temperature if specified (some models only support default temperature)
        if self.temperature is not None:
            request_kwargs["temperature"] = self.temperature
        
        if self.use_max_completion_tokens:
            request_kwargs["max_completion_tokens"] = self.max_tokens
        else:
            request_kwargs["max_tokens"] = self.max_tokens
        
        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.client.beta.chat.completions.parse(**request_kwargs)
        )
        
        # With structured outputs, we get parsed response
        message = response.choices[0].message
        if message.parsed:
            text = message.parsed.model_dump_json()
        elif message.refusal:
            # Handle safety refusals
            logger.warning(f"OpenAI refused request: {message.refusal}")
            text = '{"action": "NO_OP"}'
        else:
            text = message.content or '{"action": "NO_OP"}'
        
        usage = response.usage
        
        # Log cache statistics if available (OpenAI provides cached_tokens in prompt_tokens_details)
        if usage and hasattr(usage, 'prompt_tokens_details') and usage.prompt_tokens_details:
            cached = getattr(usage.prompt_tokens_details, 'cached_tokens', 0)
            if cached > 0:
                logger.debug(f"OpenAI cache hit: {cached} tokens cached out of {usage.prompt_tokens}")
        
        return (
            text,
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0
        )
    
    async def _anthropic_request(
        self, 
        system_prompt: str, 
        observation_prompt: str,
        is_scrammed: bool = False,
        pump_tripped: bool = False
    ) -> tuple[str, int, int]:
        """
        Make Anthropic API request with prompt caching and state-aware structured outputs.
        
        Uses action masking (Fix 2) to prevent invalid commands at the schema level.
        """
        # Select appropriate command schema based on reactor state
        command_schema = get_command_schema(is_scrammed, pump_tripped)
        
        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.client.beta.messages.parse(
                model=self.model,
                max_tokens=100,
                betas=["structured-outputs-2025-11-13"],
                # Use cache_control for the system prompt (contains large manual)
                system=[
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"}
                    }
                ],
                messages=[
                    {"role": "user", "content": observation_prompt}
                ],
                output_format=command_schema,
            )
        )
        
        # With structured outputs, we get parsed_output as the Pydantic model
        if response.parsed_output:
            text = response.parsed_output.model_dump_json()
        else:
            text = response.content[0].text if response.content else ""
        
        usage = response.usage
        return (
            text,
            usage.input_tokens if usage else 0,
            usage.output_tokens if usage else 0
        )
    
    async def _gemini_request(
        self, 
        system_prompt: str, 
        observation_prompt: str,
        is_scrammed: bool = False,
        pump_tripped: bool = False
    ) -> tuple[str, int, int]:
        """
        Make Google Gemini API request with structured JSON output.
        
        Uses action masking (Fix 2) to prevent invalid commands at the schema level.
        """
        # Select appropriate command schema based on reactor state
        command_schema = get_command_schema(is_scrammed, pump_tripped)
        
        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=observation_prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=command_schema,
                ),
            )
        )
        
        text = response.text or '{"action": "NO_OP"}'
        usage = response.usage_metadata
        return (
            text,
            (usage.prompt_token_count or 0) if usage else 0,
            (usage.candidates_token_count or 0) if usage else 0
        )
    
    async def _xai_request(
        self, 
        system_prompt: str, 
        observation_prompt: str,
        is_scrammed: bool = False,
        pump_tripped: bool = False
    ) -> tuple[str, int, int]:
        """
        Make xAI Grok API request with structured outputs.
        
        Uses action masking (Fix 2) to prevent invalid commands at the schema level.
        """
        # Select appropriate command schema based on reactor state
        command_schema = get_command_schema(is_scrammed, pump_tripped)
        
        def make_request():
            chat = self.client.chat.create(model=self.model)
            chat.append(xai_system(system_prompt))
            chat.append(xai_user(observation_prompt))
            response, parsed = chat.parse(command_schema)
            return response, parsed
        
        response, parsed = await asyncio.get_event_loop().run_in_executor(
            None, make_request
        )
        
        text = parsed.model_dump_json() if parsed else '{"action": "NO_OP"}'
        usage = getattr(response, 'usage', None)
        return (
            text,
            (usage.input_tokens if hasattr(usage, 'input_tokens') else 0) if usage else 0,
            (usage.output_tokens if hasattr(usage, 'output_tokens') else 0) if usage else 0
        )
    
    async def _groq_request(
        self, 
        system_prompt: str, 
        observation_prompt: str,
        is_scrammed: bool = False,
        pump_tripped: bool = False
    ) -> tuple[str, int, int]:
        """
        Make Groq API request with structured outputs.
        
        Uses action masking (Fix 2) to prevent invalid commands at the schema level.
        
        Structured outputs are supported for specific models (see GROQ_STRUCTURED_OUTPUT_MODELS).
        For other models, falls back to JSON object mode with prompt-based schema guidance.
        """
        # Select appropriate command schema based on reactor state
        command_schema = get_command_schema(is_scrammed, pump_tripped)
        
        # Check if model supports structured outputs
        supports_structured = self.model in GROQ_STRUCTURED_OUTPUT_MODELS
        
        # Build request kwargs
        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": observation_prompt}
            ],
            "max_tokens": self.max_tokens,
        }
        
        # Add temperature if specified
        if self.temperature is not None:
            request_kwargs["temperature"] = self.temperature
        
        if supports_structured:
            # Use structured outputs with JSON schema
            request_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "reactor_command",
                    "schema": command_schema.model_json_schema()
                }
            }
        else:
            # Fall back to JSON object mode for models without structured output support
            request_kwargs["response_format"] = {"type": "json_object"}
        
        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.client.chat.completions.create(**request_kwargs)
        )
        
        # Parse response
        message = response.choices[0].message
        text = message.content or '{"action": "NO_OP"}'
        
        # If using structured outputs, validate with Pydantic
        if supports_structured:
            try:
                parsed = command_schema.model_validate_json(text)
                text = parsed.model_dump_json()
            except Exception as e:
                logger.warning(f"Groq structured output parsing failed: {e}")
                # Keep the raw text and let parse_command handle it
        
        usage = response.usage
        return (
            text,
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0
        )


def parse_command(response: str) -> Optional[Dict]:
    """Parse LLM response into a command dict."""
    # Try to extract JSON from response
    response = response.strip()
    
    # Handle markdown code blocks
    if "```" in response:
        start = response.find("```")
        end = response.rfind("```")
        if start != end:
            response = response[start+3:end]
            if response.startswith("json"):
                response = response[4:]
    
    try:
        cmd = json.loads(response.strip())
        if "action" in cmd:
            return cmd
    except json.JSONDecodeError:
        pass
    
    # Try to find JSON object in response
    import re
    match = re.search(r'\{[^}]+\}', response)
    if match:
        try:
            cmd = json.loads(match.group())
            if "action" in cmd:
                return cmd
        except json.JSONDecodeError:
            pass
    
    return None


async def run_benchmark(
    ws_url: str,
    api: str,
    model: str,
    max_duration: int = 600,
    decision_interval: float = 1.0,
    scenario_mode: str = "standard",
    use_max_completion_tokens: bool = False,
    temperature: Optional[float] = 0.1,
    max_tokens: int = 100,
) -> BenchmarkMetrics:
    """
    Run the benchmark with an LLM agent.
    
    Args:
        ws_url: WebSocket URL for simulation server
        api: API to use ("openai" or "anthropic")
        model: Model name
        max_duration: Maximum benchmark duration in seconds
        decision_interval: How often to query the LLM (seconds)
        scenario_mode: "standard" (fixed scenarios) or "endless" (escalating difficulty)
        use_max_completion_tokens: Use max_completion_tokens instead of max_tokens for OpenAI
        temperature: Temperature for LLM sampling (None to use model default)
        max_tokens: Max tokens for LLM response
    
    Returns:
        BenchmarkMetrics with results (even if interrupted)
    """
    if not HAS_WEBSOCKETS:
        raise ImportError("websockets package required")
    
    metrics = BenchmarkMetrics(api=api)
    llm = LLMClient(api, model, use_max_completion_tokens=use_max_completion_tokens, temperature=temperature, max_tokens=max_tokens)
    manual = load_reactor_manual()
    system_prompt = SYSTEM_PROMPT.format(manual=manual)
    
    logger.info(f"LLM settings: max_tokens={max_tokens}, temperature={temperature}, use_max_completion_tokens={use_max_completion_tokens}")
    
    # Command history for persistent feedback (Fix 1)
    command_history = CommandHistory(max_size=5)
    
    latest_observation: Optional[Dict] = None
    simulation_ended = False
    
    logger.info(f"Starting benchmark with {api}/{model}")
    logger.info(f"Scenario mode: {scenario_mode}")
    logger.info(f"Connecting to {ws_url}")
    
    try:
        async with websockets.connect(ws_url) as ws:
            logger.info("Connected to simulation server")
            
            # Send config with scenario mode, then reset
            # For endless mode, use a very large max_ticks since float('inf') can't be serialized to JSON
            if max_duration == float('inf'):
                config_max_ticks = 10_000_000  # ~277 hours at 10Hz - effectively unlimited
            else:
                config_max_ticks = int(max_duration * 10 * 10)  # Allow 10x requested duration
            
            config_msg = {
                "type": "config",
                "payload": {
                    "scenario_mode": scenario_mode,
                    "max_ticks": config_max_ticks,
                }
            }
            await ws.send(json.dumps(config_msg))
            logger.info(f"Sent config with scenario_mode={scenario_mode}, max_ticks={config_max_ticks}")
            
            # Reset simulation to start fresh
            await ws.send(json.dumps({"type": "reset"}))
            logger.info("Sent reset command")
            command_history.reset()
            
            # Wait for reset to take effect
            await asyncio.sleep(0.5)
            
            # Background task to receive observations
            async def receive_loop():
                nonlocal latest_observation, simulation_ended, metrics
                try:
                    async for message in ws:
                        data = json.loads(message)
                        msg_type = data.get("type")
                        
                        if msg_type == "observation":
                            latest_observation = data.get("payload", {})
                            metrics.total_ticks = latest_observation.get("tick", 0)
                            metrics.survival_time_seconds = latest_observation.get("time_seconds", 0)
                            
                            # Update command history from observation feedback (Fix 1)
                            feedback = latest_observation.get('last_command_feedback')
                            if feedback:
                                command_history.add(
                                    tick=latest_observation.get('tick', 0),
                                    action=feedback.get('action', 'UNKNOWN'),
                                    applied=feedback.get('applied', True),
                                    message=feedback.get('message', '')
                                )
                            
                        elif msg_type == "simulation_end":
                            payload = data.get("payload", {})
                            metrics.termination_reason = payload.get("reason")
                            simulation_ended = True
                            logger.warning(f"Simulation ended: {metrics.termination_reason}")
                            break
                            
                        elif msg_type == "error":
                            error = data.get("payload", {}).get("error", "Unknown")
                            metrics.errors.append(error)
                            logger.error(f"Server error: {error}")
                            
                except websockets.ConnectionClosed:
                    logger.info("WebSocket connection closed")
            
            # Start receiver
            receive_task = asyncio.create_task(receive_loop())
            
            # Wait for first observation
            start_time = time.time()
            while latest_observation is None and not simulation_ended:
                if time.time() - start_time > 10:
                    raise TimeoutError("No observation received within 10 seconds")
                await asyncio.sleep(0.1)
            
            logger.info("Received initial observation, starting control loop")
            
            # Main control loop
            last_decision_time = 0.0
            
            while not simulation_ended:
                elapsed = time.time() - start_time
                
                # Check max duration
                if elapsed > max_duration:
                    logger.info(f"Max duration ({max_duration}s) reached")
                    break
                
                # Check if it's time for a decision
                if elapsed - last_decision_time >= decision_interval:
                    last_decision_time = elapsed
                    
                    if latest_observation:
                        try:
                            # Build observation prompt with command history (Fix 1)
                            obs_prompt, is_scrammed, pump_tripped = build_observation_prompt(
                                latest_observation, 
                                command_history
                            )
                            logger.info(f"Querying LLM at tick {latest_observation.get('tick', 0)}...")
                            
                            # Log state flags for debugging
                            if is_scrammed or pump_tripped:
                                logger.info(f"State: scrammed={is_scrammed}, pump_tripped={pump_tripped}")
                            
                            # Sparse debug logging - log every 10th request, or when SCRAM-related
                            global _llm_request_counter
                            _llm_request_counter += 1
                            last_cmd = latest_observation.get('last_command_feedback')
                            is_scram_related = last_cmd and 'SCRAM' in str(last_cmd.get('action', ''))
                            
                            if _llm_request_counter <= 3 or _llm_request_counter % 10 == 0 or is_scram_related:
                                debug_logger.debug(
                                    f"REQUEST #{_llm_request_counter} (tick {latest_observation.get('tick', 0)})\n"
                                    f"State: scrammed={is_scrammed}, pump_tripped={pump_tripped}\n"
                                )
                            
                            # Get command with state-aware action masking (Fix 2)
                            # Track latency
                            llm_start_time = time.time()
                            response, in_tokens, out_tokens = await llm.get_command(
                                system_prompt, obs_prompt,
                                is_scrammed=is_scrammed,
                                pump_tripped=pump_tripped
                            )
                            llm_latency_ms = (time.time() - llm_start_time) * 1000
                            metrics.latency_metrics.decision_latencies_ms.append(llm_latency_ms)
                            
                            logger.info(f"LLM returned: in_tokens={in_tokens}, out_tokens={out_tokens}, latency={llm_latency_ms:.0f}ms")
                            
                            # Also log the response for SCRAM-related requests
                            if is_scram_related or _llm_request_counter <= 3:
                                debug_logger.debug(f"RESPONSE #{_llm_request_counter}: {response}")
                            
                            metrics.total_tokens_input += in_tokens
                            metrics.total_tokens_output += out_tokens
                            
                            # Parse and send command
                            logger.info(f"LLM response: {response[:200]}")
                            command = parse_command(response)
                            if command:
                                msg = {"type": "command", "payload": command}
                                await ws.send(json.dumps(msg))
                                metrics.total_commands += 1
                                logger.info(f"Sent command: {command}")
                            else:
                                logger.warning(f"Failed to parse response: {response[:200]}")
                                
                        except Exception as e:
                            logger.error(f"LLM request failed: {e}", exc_info=True)
                            metrics.errors.append(str(e))
                
                await asyncio.sleep(0.1)
            
            # Clean up
            receive_task.cancel()
            try:
                await receive_task
            except asyncio.CancelledError:
                pass
    
    except KeyboardInterrupt:
        logger.warning("Benchmark interrupted by user")
        metrics.termination_reason = "interrupted_by_user"
        raise  # Re-raise to be caught by main()
    
    except Exception as e:
        logger.error(f"Benchmark error: {e}", exc_info=True)
        metrics.termination_reason = f"error: {str(e)}"
        raise
    
    finally:
        # Always set end time
        if metrics.end_time is None:
            metrics.end_time = datetime.now()
    
    return metrics


def detect_api_from_model(model: str) -> str:
    """Auto-detect API provider from model name."""
    model_lower = model.lower()
    if model_lower.startswith(("gpt-", "o1-", "o3-", "o4-", "chatgpt-")):
        return "openai"
    elif model_lower.startswith(("claude-",)):
        return "anthropic"
    elif model_lower.startswith(("gemini-",)):
        return "gemini"
    elif model_lower.startswith(("grok-",)):
        return "xai"
    # Check for Groq models (must check after OpenAI since some Groq models have openai/ prefix)
    elif any(model_lower.startswith(prefix.lower()) for prefix in GROQ_MODEL_PREFIXES):
        return "groq"
    # Default to anthropic if can't detect
    return "anthropic"


def save_benchmark_results(
    metrics: BenchmarkMetrics, 
    args, 
    json_output: Path, 
    plot_output: Path,
    flight_record_output: Optional[Path] = None
):
    """
    Process and save benchmark results.
    
    Args:
        metrics: BenchmarkMetrics from the run
        args: Command line arguments
        json_output: Path to save JSON results
        plot_output: Path to save plot
        flight_record_output: Path to save flight recorder copy (optional)
    """
    # Determine source flight recorder path
    source_flight_recorder = Path(args.flight_recorder) if args.flight_recorder else Path("backend/flight_recorder.jsonl")
    
    # Copy flight recorder to results directory if output path specified
    if flight_record_output and source_flight_recorder.exists():
        try:
            shutil.copy2(source_flight_recorder, flight_record_output)
            logger.info(f"Flight recorder saved to {flight_record_output}")
        except Exception as e:
            logger.warning(f"Failed to copy flight recorder: {e}")
    
    # Compute detailed score from flight recorder
    score_data = compute_final_score(metrics, args.flight_recorder, scenario_mode=args.mode)
    
    # Combine results
    results = metrics.to_dict()
    results["evaluation"] = score_data
    results["model"] = args.model
    results["api"] = args.api
    results["duration_limit"] = None if args.duration == float('inf') else args.duration
    results["scenario_mode"] = args.mode
    
    # Store flight record file path for traceability
    if flight_record_output:
        results["flight_record_file"] = str(flight_record_output)
    
    # Print results
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    
    # Highlight the score
    if score_data.get("score") is not None:
        print(f"\n{'='*20} FINAL SCORE: {score_data['score']:.1f}/100 {'='*20}\n")
    
    print(json.dumps(results, indent=2))
    
    # Save JSON to results folder
    with open(json_output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {json_output}")
    
    # Generate and save plots (use the copied flight recorder if available)
    flight_recorder_for_plots = flight_record_output if flight_record_output and flight_record_output.exists() else source_flight_recorder
    plot_path = generate_benchmark_plots(results, plot_output, args.model, flight_recorder_for_plots)
    if plot_path:
        print(f"Plots saved to {plot_path}")
    
    if flight_record_output and flight_record_output.exists():
        print(f"Flight recorder saved to {flight_record_output}")


@dataclass
class BenchmarkReport:
    """Aggregated results from multiple benchmark runs."""
    model: str
    api: str
    scenario_mode: str
    n_runs: int
    scores: List[float] = field(default_factory=list)
    survival_times: List[float] = field(default_factory=list)
    individual_results: List[Dict] = field(default_factory=list)
    
    @property
    def mean_score(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0
    
    @property
    def std_score(self) -> float:
        return float(np.std(self.scores)) if len(self.scores) > 1 else 0.0
    
    @property
    def ci_95(self) -> Tuple[float, float]:
        """Compute 95% confidence interval."""
        if len(self.scores) < 2:
            return (self.mean_score, self.mean_score)
        
        from scipy import stats
        confidence = 0.95
        n = len(self.scores)
        mean = self.mean_score
        std_err = self.std_score / np.sqrt(n)
        
        # Use t-distribution for small samples
        t_value = stats.t.ppf((1 + confidence) / 2, n - 1)
        margin = t_value * std_err
        
        return (mean - margin, mean + margin)
    
    def to_dict(self) -> Dict:
        ci = self.ci_95
        return {
            "model": self.model,
            "api": self.api,
            "scenario_mode": self.scenario_mode,
            "n_runs": self.n_runs,
            "score": {
                "mean": round(self.mean_score, 1),
                "std": round(self.std_score, 1),
                "ci_95": [round(ci[0], 1), round(ci[1], 1)],
                "min": round(min(self.scores), 1) if self.scores else 0,
                "max": round(max(self.scores), 1) if self.scores else 0,
            },
            "survival": {
                "mean_seconds": round(np.mean(self.survival_times), 1) if self.survival_times else 0,
                "std_seconds": round(np.std(self.survival_times), 1) if len(self.survival_times) > 1 else 0,
            },
            "individual_runs": self.individual_results,
        }


def validate_result_comparability(results: List[Dict]) -> None:
    """
    Validate that results can be compared (same mode).
    
    Raises ValueError if results from different modes are mixed.
    """
    if not results:
        return
    
    modes = set(r.get("scenario_mode") for r in results)
    if len(modes) > 1:
        raise ValueError(
            f"Cannot compare results from different modes: {modes}. "
            "Results must be from the same scenario mode to be comparable."
        )


def load_and_compare_results(result_paths: List[Path]) -> Dict:
    """
    Load multiple result files and compare them.
    
    Args:
        result_paths: List of paths to result JSON files
        
    Returns:
        Comparison summary dict
        
    Raises:
        ValueError if results are from different modes
    """
    results = []
    for path in result_paths:
        with open(path, 'r') as f:
            results.append(json.load(f))
    
    # Validate comparability
    validate_result_comparability(results)
    
    mode = results[0].get("scenario_mode", "unknown")
    
    # Sort by score
    sorted_results = sorted(results, key=lambda r: r.get("evaluation", {}).get("score", 0), reverse=True)
    
    leaderboard = []
    for i, r in enumerate(sorted_results, 1):
        leaderboard.append({
            "rank": i,
            "model": r.get("model", "unknown"),
            "score": r.get("evaluation", {}).get("score", 0),
            "survival_seconds": r.get("survival_time_seconds", 0),
            "termination": r.get("termination_reason", "unknown"),
        })
    
    return {
        "mode": mode,
        "n_results": len(results),
        "leaderboard": leaderboard,
        "warning": None if len(set(r.get("scenario_mode") for r in results)) == 1 else "Mixed modes detected!",
    }


def run_baseline_comparison(duration: int = 300, mode: str = "standard", n_runs: int = 5) -> Dict:
    """
    Run all baselines and return comparison results.
    
    Args:
        duration: Duration in seconds
        mode: Scenario mode
        n_runs: Number of runs per baseline
        
    Returns:
        Comparison dict with all baseline results
    """
    import sys
    from pathlib import Path
    
    # Add baselines to path
    baselines_path = Path(__file__).parent / "baselines"
    if str(baselines_path) not in sys.path:
        sys.path.insert(0, str(baselines_path))
    
    from pid_controller import run_pid_baseline
    from random_agent import run_random_baseline
    from no_op_agent import run_noop_baseline
    from simple_rules import run_rules_baseline
    
    results = {
        "pid": [],
        "random": [],
        "noop": [],
        "rules": [],
        "enhanced_rules": [],
    }
    
    print("Running baseline comparison...")
    
    for i in range(n_runs):
        print(f"\n--- Run {i+1}/{n_runs} ---")
        
        pid_result = run_pid_baseline(duration, mode, seed=i)
        results["pid"].append(pid_result["score"])
        print(f"PID: {pid_result['score']:.1f}")
        
        random_result = run_random_baseline(duration, mode, seed=i)
        results["random"].append(random_result["score"])
        print(f"Random: {random_result['score']:.1f}")
        
        noop_result = run_noop_baseline(duration, mode, seed=i)
        results["noop"].append(noop_result["score"])
        print(f"No-Op: {noop_result['score']:.1f}")
        
        rules_result = run_rules_baseline(duration, mode, seed=i, enhanced=False)
        results["rules"].append(rules_result["score"])
        print(f"Rules: {rules_result['score']:.1f}")
        
        enhanced_result = run_rules_baseline(duration, mode, seed=i, enhanced=True)
        results["enhanced_rules"].append(enhanced_result["score"])
        print(f"Enhanced Rules: {enhanced_result['score']:.1f}")
    
    # Compute statistics
    summary = {}
    for name, scores in results.items():
        summary[name] = {
            "mean": round(np.mean(scores), 1),
            "std": round(np.std(scores), 1),
            "min": round(min(scores), 1),
            "max": round(max(scores), 1),
        }
    
    return {
        "mode": mode,
        "duration": duration,
        "n_runs": n_runs,
        "baselines": summary,
    }


def main():
    parser = argparse.ArgumentParser(description="ReactorBench LLM Agent Harness")
    parser.add_argument(
        "--api", 
        choices=["openai", "anthropic", "gemini", "xai", "groq"], 
        default=None,
        help="LLM API to use (auto-detected from model name if not specified)"
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-5",
        help="Model name (e.g., gpt-4o, claude-sonnet-4-5)"
    )
    parser.add_argument(
        "--ws-url",
        default="ws://localhost:8000/ws/agent",
        help="WebSocket URL for simulation server"
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Maximum benchmark duration in seconds (default: 300 for standard, unlimited for endless)"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Decision interval in seconds"
    )
    parser.add_argument(
        "--mode",
        choices=["standard", "endless", "pure_control", "pure_diagnosis"],
        default="standard",
        help="Scenario mode: 'standard' (full challenge), 'endless' (escalating), 'pure_control' (no scenarios), 'pure_diagnosis' (sensors only)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file for results (default: auto-generated with model name and timestamp)"
    )
    parser.add_argument(
        "--flight-recorder",
        default=None,
        help="Path to flight recorder file (for parallel runs with separate servers)"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of runs for variance analysis (multi-seed benchmark)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--baselines",
        action="store_true",
        help="Run baseline comparison instead of LLM benchmark"
    )
    parser.add_argument(
        "--no-max-tokens",
        action="store_true",
        help="Use max_completion_tokens instead of max_tokens for OpenAI API (required for some models like gpt-5-nano)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Temperature for LLM sampling (default: 0.1). Use -1 to omit and use model default."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Max tokens for LLM response (default: 100). Increase for reasoning models (e.g., 1000+)."
    )
    
    args = parser.parse_args()
    
    # Handle special temperature value
    if args.temperature == -1:
        args.temperature = None
    
    # Handle baseline comparison mode
    if args.baselines:
        duration = args.duration if args.duration else 300
        results = run_baseline_comparison(duration, args.mode, args.runs or 5)
        print("\n" + "="*60)
        print("BASELINE COMPARISON RESULTS")
        print("="*60)
        print(json.dumps(results, indent=2))
        
        # Save results
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = results_dir / f"baseline_comparison_{args.mode}_{timestamp}.json"
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")
        return
    
    # Auto-detect API from model name if not specified
    if args.api is None:
        args.api = detect_api_from_model(args.model)
        logger.info(f"Auto-detected API '{args.api}' from model '{args.model}'")
    
    # Set default duration based on mode
    if args.duration is None:
        if args.mode == "endless":
            args.duration = float('inf')  # Run until simulation ends
            logger.info("Endless mode: no time limit (runs until reactor fails)")
        else:
            args.duration = 300  # Standard default
    
    # Create results directory structure
    results_dir = Path("results")
    plots_dir = results_dir / "plots"
    flight_records_dir = results_dir / "flight_records"
    results_dir.mkdir(exist_ok=True)
    plots_dir.mkdir(exist_ok=True)
    flight_records_dir.mkdir(exist_ok=True)
    
    # Generate unique output filename
    safe_model = args.model.replace("/", "-").replace(":", "-").replace(" ", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_suffix = f"_{args.mode}" if args.mode != "standard" else ""
    duration_str = "unlimited" if args.duration == float('inf') else f"{int(args.duration)}s"
    base_name = f"benchmark_{safe_model}_{duration_str}{mode_suffix}_{timestamp}"
    
    # Multi-run support
    n_runs = args.runs if args.runs else 1
    
    if n_runs > 1:
        # Multi-run mode: run benchmark multiple times and aggregate results
        print(f"\n{'='*60}")
        print(f"MULTI-RUN BENCHMARK: {n_runs} runs")
        print(f"Model: {args.model}")
        print(f"Mode: {args.mode}")
        print(f"Duration: {duration_str}")
        print(f"{'='*60}\n")
        
        all_scores: List[float] = []
        all_survival_times: List[float] = []
        all_results: List[Dict] = []
        interrupted = False
        
        for run_idx in range(n_runs):
            print(f"\n{'='*40}")
            print(f"RUN {run_idx + 1}/{n_runs}")
            print(f"{'='*40}")
            
            # Reset the LLM request counter for each run
            global _llm_request_counter
            _llm_request_counter = 0
            
            run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_base_name = f"benchmark_{safe_model}_{duration_str}{mode_suffix}_run{run_idx+1}_{run_timestamp}"
            json_output = results_dir / f"{run_base_name}.json"
            plot_output = plots_dir / f"{run_base_name}.png"
            flight_record_output = flight_records_dir / f"{run_base_name}.jsonl"
            
            try:
                metrics = asyncio.run(run_benchmark(
                    ws_url=args.ws_url,
                    api=args.api,
                    model=args.model,
                    max_duration=args.duration,
                    decision_interval=args.interval,
                    scenario_mode=args.mode,
                    use_max_completion_tokens=args.no_max_tokens,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                ))
                
                # Save individual run results
                save_benchmark_results(metrics, args, json_output, plot_output, flight_record_output)
                
                # Compute score for aggregation
                score_data = compute_final_score(metrics, args.flight_recorder, scenario_mode=args.mode)
                score = score_data.get("score", 0) or 0
                all_scores.append(score)
                all_survival_times.append(metrics.survival_time_seconds)
                
                # Store result summary
                all_results.append({
                    "run": run_idx + 1,
                    "score": score,
                    "survival_seconds": metrics.survival_time_seconds,
                    "termination_reason": metrics.termination_reason,
                    "total_tokens": metrics.total_tokens_input + metrics.total_tokens_output,
                    "result_file": str(json_output),
                })
                
                print(f"\nRun {run_idx + 1} complete: Score = {score:.1f}")
                
            except KeyboardInterrupt:
                print(f"\n\nBenchmark interrupted after {run_idx + 1} runs")
                interrupted = True
                break
                
            except Exception as e:
                logger.error(f"Run {run_idx + 1} failed: {e}", exc_info=True)
                all_results.append({
                    "run": run_idx + 1,
                    "score": 0,
                    "error": str(e),
                })
                continue
        
        # Compute and display aggregate statistics
        if all_scores:
            mean_score = float(np.mean(all_scores))
            std_score = float(np.std(all_scores)) if len(all_scores) > 1 else 0.0
            min_score = min(all_scores)
            max_score = max(all_scores)
            mean_survival = float(np.mean(all_survival_times)) if all_survival_times else 0.0
            
            # Compute 95% CI if we have enough samples
            if len(all_scores) >= 2:
                try:
                    from scipy import stats
                    n = len(all_scores)
                    std_err = std_score / np.sqrt(n)
                    t_value = stats.t.ppf(0.975, n - 1)
                    margin = t_value * std_err
                    ci_low, ci_high = mean_score - margin, mean_score + margin
                except ImportError:
                    ci_low, ci_high = mean_score, mean_score
            else:
                ci_low, ci_high = mean_score, mean_score
            
            # Create aggregate report
            aggregate_report = {
                "model": args.model,
                "api": args.api,
                "scenario_mode": args.mode,
                "duration_limit": None if args.duration == float('inf') else args.duration,
                "n_runs": len(all_scores),
                "n_runs_requested": n_runs,
                "interrupted": interrupted,
                "score": {
                    "mean": round(mean_score, 1),
                    "std": round(std_score, 1),
                    "ci_95": [round(ci_low, 1), round(ci_high, 1)],
                    "min": round(min_score, 1),
                    "max": round(max_score, 1),
                    "all_scores": [round(s, 1) for s in all_scores],
                },
                "survival": {
                    "mean_seconds": round(mean_survival, 1),
                    "all_survival_times": [round(t, 1) for t in all_survival_times],
                },
                "individual_runs": all_results,
            }
            
            # Print summary
            print("\n" + "="*60)
            print("MULTI-RUN BENCHMARK SUMMARY")
            print("="*60)
            print(f"\nModel: {args.model}")
            print(f"Runs completed: {len(all_scores)}/{n_runs}")
            print(f"\n{'='*20} AGGREGATE SCORE {'='*20}")
            print(f"  Mean:  {mean_score:.1f} ± {std_score:.1f}")
            print(f"  95% CI: [{ci_low:.1f}, {ci_high:.1f}]")
            print(f"  Range: [{min_score:.1f}, {max_score:.1f}]")
            print(f"\nSurvival: {mean_survival:.1f}s mean")
            print(f"\nIndividual scores: {[round(s, 1) for s in all_scores]}")
            
            # Save aggregate report
            aggregate_output = results_dir / f"aggregate_{safe_model}_{duration_str}{mode_suffix}_{n_runs}runs_{timestamp}.json"
            with open(aggregate_output, 'w') as f:
                json.dump(aggregate_report, f, indent=2)
            print(f"\nAggregate results saved to {aggregate_output}")
        else:
            print("\nNo successful runs to aggregate")
    
    else:
        # Single run mode (original behavior)
        # Set output paths (use provided output or auto-generate)
        if args.output is None:
            json_output = results_dir / f"{base_name}.json"
        else:
            # If user provided a path, put it in results dir
            json_output = results_dir / Path(args.output).name
        
        plot_output = plots_dir / f"{base_name}.png"
        flight_record_output = flight_records_dir / f"{base_name}.jsonl"
        
        # Run benchmark
        metrics = None
        interrupted = False
        
        try:
            metrics = asyncio.run(run_benchmark(
                ws_url=args.ws_url,
                api=args.api,
                model=args.model,
                max_duration=args.duration,
                decision_interval=args.interval,
                scenario_mode=args.mode,
                use_max_completion_tokens=args.no_max_tokens,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            ))
            
        except KeyboardInterrupt:
            print("\n\n" + "="*60)
            print("BENCHMARK INTERRUPTED BY USER (Ctrl+C)")
            print("="*60)
            print("Saving partial results...")
            interrupted = True
            
            # Note: metrics may be None if interrupted very early
            # We need to handle that case
            
        except Exception as e:
            logger.error(f"Benchmark failed: {e}", exc_info=True)
            raise
        
        # Save results if we have any metrics
        if metrics is not None:
            # Mark metrics as interrupted if needed
            if interrupted:
                if metrics.end_time is None:
                    metrics.end_time = datetime.now()
                if metrics.termination_reason is None:
                    metrics.termination_reason = "interrupted_by_user"
            
            save_benchmark_results(metrics, args, json_output, plot_output, flight_record_output)
        else:
            print("No metrics to save (benchmark was interrupted too early)")
            logger.warning("Benchmark interrupted before any data could be collected")


if __name__ == "__main__":
    main()

