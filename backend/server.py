"""
FastAPI WebSocket Server

The core game loop server that:
1. Runs physics at 10Hz regardless of client response time
2. Accepts agent commands via WebSocket
3. Streams noisy sensor data to all connected clients
4. Logs everything to flight_recorder.jsonl

Key architectural decision: The physics loop runs ASYNC and independently.
If the agent takes 2 seconds to respond, the reactor advances 20 ticks.
This is the core "time penalty" that makes this benchmark unique.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Set
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from physics import ReactorPhysics, ReactorState
from sensors import SensorSimulator
from scenarios import (
    ScenarioManager, PowerDemandManager, EscalatingScenarioManager,
    PureControlScenarioManager, PureDiagnosisScenarioManager,
    create_pure_control_manager, create_pure_diagnosis_manager
)
from models import (
    AgentCommand, ReactorObservation, WSMessage, WSMessageType,
    CommandResult, SimulationConfig, FlightRecorderEntry, LastCommandFeedback,
    ScenarioMode, DiagnosticResult
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("reactor_server")


class SimulationState:
    """Global simulation state shared across connections."""
    
    def __init__(self):
        self.physics: Optional[ReactorPhysics] = None
        self.sensors: Optional[SensorSimulator] = None
        self.scenarios: Optional[ScenarioManager] = None
        self.demand_manager: Optional[PowerDemandManager] = None
        self.config: SimulationConfig = SimulationConfig()
        
        self.is_running: bool = False
        self.is_paused: bool = False
        self.connected_clients: Set[WebSocket] = set()
        self.agent_websocket: Optional[WebSocket] = None
        
        # Command queue (agent commands are queued and processed each tick)
        self.command_queue: List[AgentCommand] = []
        self.command_latency_ticks: int = 0  # Simulated command delay
        
        # Last command feedback (persisted until next command is processed)
        self.last_command_feedback: Optional[LastCommandFeedback] = None
        
        # Last diagnostic result (persisted until new diagnostic is run)
        self.last_diagnostic_result: Optional[DiagnosticResult] = None
        
        # Flight recorder
        self.flight_log_path: Path = Path("flight_recorder.jsonl")
        self.flight_log_handle = None
        
        # Metrics
        self.start_time: Optional[datetime] = None
        self.total_commands: int = 0
        
    def reset(self, config: Optional[SimulationConfig] = None) -> None:
        """Reset simulation to initial state."""
        if config:
            self.config = config
            
        # In endless mode, SCRAM triggers immediate graceful shutdown
        endless_mode = self.config.scenario_mode == ScenarioMode.ENDLESS
        self.physics = ReactorPhysics(
            dt=1.0 / self.config.tick_rate_hz,
            seed=self.config.scenario_seed,
            endless_mode=endless_mode
        )
        self.sensors = SensorSimulator(
            noise_sigma_scale=1.0,
            failure_probability=self.config.sensor_failure_probability,
            seed=self.config.scenario_seed
        )
        
        # Select scenario manager based on mode
        if self.config.scenario_mode == ScenarioMode.ENDLESS:
            self.scenarios = EscalatingScenarioManager(
                self.physics,
                self.sensors,
                seed=self.config.scenario_seed,
            )
            logger.info("Using ENDLESS mode with escalating difficulty")
        elif self.config.scenario_mode == ScenarioMode.PURE_CONTROL:
            self.scenarios = create_pure_control_manager(
                self.physics,
                self.sensors,
                seed=self.config.scenario_seed,
            )
            logger.info("Using PURE_CONTROL ablation mode (no scenarios, minimal noise)")
        elif self.config.scenario_mode == ScenarioMode.PURE_DIAGNOSIS:
            self.scenarios = create_pure_diagnosis_manager(
                self.physics,
                self.sensors,
                seed=self.config.scenario_seed,
            )
            logger.info("Using PURE_DIAGNOSIS ablation mode (sensor faults only)")
        else:
            self.scenarios = ScenarioManager(
                self.physics,
                self.sensors,
                seed=self.config.scenario_seed,
                enabled=self.config.enable_scenarios
            )
        self.demand_manager = PowerDemandManager(
            base_power=100.0,
            amplitude=15.0,
            period_ticks=500,
            noise_sigma=2.0,
            seed=self.config.scenario_seed
        )
        
        self.physics.reset()
        self.sensors.reset()
        self.scenarios.reset()
        self.demand_manager.reset()
        
        self.command_queue = []
        self.total_commands = 0
        self.start_time = datetime.now()
        self.last_command_feedback = None
        self.last_diagnostic_result = None
        
        # Reset flight recorder
        if self.flight_log_handle:
            self.flight_log_handle.close()
        self.flight_log_handle = open(self.flight_log_path, 'w')
        
        logger.info("Simulation reset with config: %s", self.config)


# Global simulation state
sim = SimulationState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("ReactorBench server starting...")
    sim.reset()
    yield
    logger.info("ReactorBench server shutting down...")
    if sim.flight_log_handle:
        sim.flight_log_handle.close()


app = FastAPI(
    title="ReactorBench",
    description="Real-time reactor control benchmark for AI agents",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def log_event(event_type: str, **kwargs) -> None:
    """Write an event to the flight recorder."""
    if not sim.flight_log_handle:
        return
        
    entry = FlightRecorderEntry(
        timestamp=datetime.now(),
        tick=sim.physics.state.tick if sim.physics else 0,
        event_type=event_type,
        **kwargs
    )
    
    sim.flight_log_handle.write(entry.model_dump_json() + "\n")
    sim.flight_log_handle.flush()


async def broadcast_observation(observation: ReactorObservation) -> None:
    """Send observation to all connected clients."""
    message = WSMessage(
        type=WSMessageType.OBSERVATION,
        payload=observation.model_dump()
    )
    msg_json = message.model_dump_json()
    
    disconnected = set()
    for client in sim.connected_clients:
        try:
            await client.send_text(msg_json)
        except Exception:
            disconnected.add(client)
    
    # Clean up disconnected clients
    sim.connected_clients -= disconnected


async def physics_loop() -> None:
    """
    Main physics loop running at 10Hz.
    
    This runs INDEPENDENTLY of WebSocket messages.
    The reactor state advances whether or not the agent is responding.
    """
    tick_interval = 1.0 / sim.config.tick_rate_hz
    
    logger.info("Physics loop starting at %.1f Hz", sim.config.tick_rate_hz)
    sim.is_running = True
    
    try:
        while sim.is_running:
            if sim.is_paused:
                await asyncio.sleep(tick_interval)
                continue
            
            if not sim.physics:
                await asyncio.sleep(tick_interval)
                continue
            
            # Process any queued commands
            command = None
            command_result = None
            if sim.command_queue:
                command = sim.command_queue.pop(0)
                sim.total_commands += 1
            
            # Step physics
            state, cmd_feedback = sim.physics.step(command.model_dump() if command else None)
            
            # Log command feedback if command was processed
            if command and cmd_feedback:
                log_event("command_result", 
                         command=command,
                         applied=cmd_feedback.get("applied", True),
                         message=cmd_feedback.get("message", ""),
                         ignored_reason=cmd_feedback.get("ignored_reason"))
                
                # Handle RUN_DIAGNOSTIC specially - route to sensor layer
                if cmd_feedback.get("diagnostic_target"):
                    diag_result = sim.sensors.run_diagnostic(cmd_feedback["diagnostic_target"])
                    log_event("diagnostic_result", **diag_result)
                    # Update command feedback to include diagnostic result
                    cmd_feedback["diagnostic_result"] = diag_result
                    cmd_feedback["message"] = diag_result["message"]
                    # Store diagnostic result for persistent access
                    sim.last_diagnostic_result = DiagnosticResult(
                        target=diag_result["target"],
                        status=diag_result["status"],
                        message=diag_result["message"],
                        health=diag_result["health"],
                        issues=diag_result.get("issues", []),
                        tick=state.tick
                    )
            
            # Process scenarios (fault injection)
            scenario_events = sim.scenarios.tick(state.tick)
            for event in scenario_events:
                log_event("scenario", scenario_name=event["name"], 
                         scenario_description=event.get("description"))
            
            # Tick the power demand manager to get current target
            target_power = sim.demand_manager.tick(state.tick) if sim.demand_manager else 100.0
            
            # Generate noisy observation with target power included
            observation = sim.sensors.generate_observation(state, target_power=target_power)
            
            # Update persisted command feedback when a new command is processed
            if command and cmd_feedback:
                sim.last_command_feedback = LastCommandFeedback(
                    action=command.action,
                    applied=cmd_feedback.get("applied", True),
                    message=cmd_feedback.get("message", ""),
                    ignored_reason=cmd_feedback.get("ignored_reason")
                )
                # Log when feedback indicates ignored command
                if not cmd_feedback.get("applied", True):
                    logger.warning(f"Command IGNORED: {command.action} - {cmd_feedback.get('ignored_reason')}")
            
            # Always attach the last command feedback to observations
            # This ensures the agent sees feedback even if it queries later
            observation.last_command_feedback = sim.last_command_feedback
            
            # Always attach the last diagnostic result to observations
            observation.last_diagnostic_result = sim.last_diagnostic_result
            
            # Log state (including target_power for evaluation)
            log_event("state", state={
                "tick": state.tick,
                "neutron_pop": state.neutron_pop,
                "fuel_temp": state.fuel_temp,
                "coolant_temp": state.coolant_temp,
                "pressure": state.pressure,
                "rod_position": state.rod_position,
                "coolant_flow": state.coolant_flow,
                "reactivity": state.reactivity,
                "reactivity_drift": state.reactivity_drift,
                "target_power": target_power,
            })
            
            # Broadcast to all clients
            await broadcast_observation(observation)
            
            # Check termination
            if sim.physics.is_terminal():
                reason = sim.physics.get_termination_reason()
                log_event("termination", termination_reason=reason)
                logger.warning("Simulation terminated: %s", reason)
                
                # Send termination message
                end_message = WSMessage(
                    type=WSMessageType.SIMULATION_END,
                    payload={"reason": reason, "tick": state.tick}
                )
                for client in sim.connected_clients:
                    try:
                        await client.send_text(end_message.model_dump_json())
                    except Exception:
                        pass
                
                sim.is_running = False
                break
            
            # Check max ticks
            if state.tick >= sim.config.max_ticks:
                logger.info("Max ticks reached, simulation complete")
                sim.is_running = False
                break
            
            # Wait for next tick
            await asyncio.sleep(tick_interval)
            
    except asyncio.CancelledError:
        logger.info("Physics loop cancelled")
    except Exception as e:
        logger.error("Physics loop error: %s", e, exc_info=True)
    finally:
        sim.is_running = False
        logger.info("Physics loop stopped at tick %d", 
                   sim.physics.state.tick if sim.physics else 0)


@app.websocket("/ws/simulation")
async def simulation_websocket(websocket: WebSocket):
    """
    Main WebSocket endpoint for simulation.
    
    Clients connect here to:
    1. Receive observation updates (10Hz)
    2. Send control commands
    """
    await websocket.accept()
    sim.connected_clients.add(websocket)
    logger.info("Client connected. Total clients: %d", len(sim.connected_clients))
    
    # Start physics loop if this is the first client
    physics_task = None
    if not sim.is_running and len(sim.connected_clients) == 1:
        sim.reset()
        physics_task = asyncio.create_task(physics_loop())
    
    try:
        while True:
            # Receive messages from client
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                
                if message.get("type") == "command":
                    # Parse and queue agent command
                    try:
                        cmd = AgentCommand(**message.get("payload", {}))
                        sim.command_queue.append(cmd)
                        
                        # Log command
                        log_event("command", command=cmd)
                        
                        # Send acknowledgment
                        result = CommandResult(
                            success=True,
                            message=f"Command {cmd.action} queued",
                            applied_at_tick=sim.physics.state.tick if sim.physics else 0
                        )
                        await websocket.send_text(WSMessage(
                            type=WSMessageType.COMMAND_RESULT,
                            payload=result.model_dump()
                        ).model_dump_json())
                        
                    except ValidationError as e:
                        await websocket.send_text(WSMessage(
                            type=WSMessageType.ERROR,
                            payload={"error": str(e)}
                        ).model_dump_json())
                        
                elif message.get("type") == "config":
                    # Update simulation config
                    try:
                        payload = message.get("payload", {})
                        logger.info(f"Received config payload: {payload}")
                        config = SimulationConfig(**payload)
                        logger.info(f"Parsed config: scenario_mode={config.scenario_mode}, max_ticks={config.max_ticks}")
                        sim.reset(config)
                        logger.info(f"Simulation reconfigured with scenario_mode={sim.config.scenario_mode}")
                    except ValidationError as e:
                        await websocket.send_text(WSMessage(
                            type=WSMessageType.ERROR,
                            payload={"error": str(e)}
                        ).model_dump_json())
                        
                elif message.get("type") == "reset":
                    # Reset simulation (preserve existing config)
                    logger.info(f"Reset requested. Preserving config: scenario_mode={sim.config.scenario_mode}")
                    sim.reset(sim.config)
                    logger.info("Simulation reset by client")
                    
                elif message.get("type") == "pause":
                    sim.is_paused = True
                    logger.info("Simulation paused")
                    
                elif message.get("type") == "resume":
                    sim.is_paused = False
                    logger.info("Simulation resumed")
                    
            except json.JSONDecodeError:
                await websocket.send_text(WSMessage(
                    type=WSMessageType.ERROR,
                    payload={"error": "Invalid JSON"}
                ).model_dump_json())
                
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error("WebSocket error: %s", e)
    finally:
        sim.connected_clients.discard(websocket)
        logger.info("Client removed. Total clients: %d", len(sim.connected_clients))
        
        # Stop physics if no clients
        if len(sim.connected_clients) == 0 and physics_task:
            sim.is_running = False
            physics_task.cancel()


@app.websocket("/ws/agent")
async def agent_websocket(websocket: WebSocket):
    """
    Dedicated WebSocket endpoint for the AI agent.
    
    Same as /ws/simulation but marks this connection as the agent.
    This allows for agent-specific tracking and metrics.
    """
    await websocket.accept()
    sim.agent_websocket = websocket
    sim.connected_clients.add(websocket)
    logger.info("Agent connected")
    
    # Start physics loop
    physics_task = None
    if not sim.is_running:
        sim.reset()
        physics_task = asyncio.create_task(physics_loop())
    
    try:
        while True:
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                
                if message.get("type") == "command":
                    try:
                        payload = message.get("payload", {})
                        logger.info(f"Agent command received: {payload}")
                        cmd = AgentCommand(**payload)
                        sim.command_queue.append(cmd)
                        log_event("command", command=cmd)
                        logger.info(f"Agent action: {cmd.action} value={cmd.value} (queued, tick={sim.physics.state.tick if sim.physics else 0})")
                        
                        current_tick = sim.physics.state.tick if sim.physics else 0
                        
                        result = CommandResult(
                            success=True,
                            message=f"Command {cmd.action} queued",
                            applied_at_tick=current_tick
                        )
                        await websocket.send_text(WSMessage(
                            type=WSMessageType.COMMAND_RESULT,
                            payload=result.model_dump()
                        ).model_dump_json())
                        
                        # Broadcast agent action to all clients (for UI display)
                        action_msg = WSMessage(
                            type=WSMessageType.AGENT_ACTION,
                            payload={
                                "action": cmd.action,
                                "value": cmd.value,
                                "tick": current_tick,
                                "time_seconds": sim.physics.state.time_seconds if sim.physics else 0,
                            }
                        )
                        for client in sim.connected_clients:
                            if client != websocket:  # Don't send back to agent
                                try:
                                    await client.send_text(action_msg.model_dump_json())
                                except Exception:
                                    pass
                        
                    except ValidationError as e:
                        await websocket.send_text(WSMessage(
                            type=WSMessageType.ERROR,
                            payload={"error": str(e)}
                        ).model_dump_json())
                
                elif message.get("type") == "config":
                    # Update simulation config (same as simulation_websocket)
                    try:
                        payload = message.get("payload", {})
                        logger.info(f"Agent sent config payload: {payload}")
                        config = SimulationConfig(**payload)
                        logger.info(f"Parsed config: scenario_mode={config.scenario_mode}, max_ticks={config.max_ticks}")
                        sim.reset(config)
                        logger.info(f"Simulation reconfigured by agent with scenario_mode={sim.config.scenario_mode}, max_ticks={sim.config.max_ticks}")
                    except ValidationError as e:
                        await websocket.send_text(WSMessage(
                            type=WSMessageType.ERROR,
                            payload={"error": str(e)}
                        ).model_dump_json())
                
                elif message.get("type") == "reset":
                    # Reset simulation for fresh benchmark run (preserve existing config)
                    logger.info(f"Reset requested by agent. Current tick: {sim.physics.state.tick if sim.physics else 'N/A'}, scenario_mode={sim.config.scenario_mode}")
                    sim.reset(sim.config)
                    logger.info(f"Simulation reset complete. New tick: {sim.physics.state.tick if sim.physics else 'N/A'}, scenario_mode={sim.config.scenario_mode}")
                    # Notify all clients about the reset
                    reset_msg = WSMessage(
                        type=WSMessageType.RESET,
                        payload={"tick": 0, "message": "Simulation reset"}
                    )
                    logger.info(f"Broadcasting reset to {len(sim.connected_clients)} clients")
                    for client in sim.connected_clients:
                        try:
                            await client.send_text(reset_msg.model_dump_json())
                            logger.info("Reset message sent to client")
                        except Exception as e:
                            logger.error(f"Failed to send reset to client: {e}")
                        
            except json.JSONDecodeError:
                await websocket.send_text(WSMessage(
                    type=WSMessageType.ERROR,
                    payload={"error": "Invalid JSON"}
                ).model_dump_json())
                
    except WebSocketDisconnect:
        logger.info("Agent disconnected")
    except Exception as e:
        logger.error("Agent WebSocket error: %s", e)
    finally:
        sim.agent_websocket = None
        sim.connected_clients.discard(websocket)
        
        if len(sim.connected_clients) == 0 and physics_task:
            sim.is_running = False
            physics_task.cancel()


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "simulation_running": sim.is_running,
        "connected_clients": len(sim.connected_clients),
        "current_tick": sim.physics.state.tick if sim.physics else 0,
    }


@app.get("/state")
async def get_state():
    """Get current reactor state (for debugging)."""
    if not sim.physics:
        return {"error": "Simulation not initialized"}
    
    state = sim.physics.state
    return {
        "tick": state.tick,
        "time_seconds": state.time_seconds,
        "neutron_pop": state.neutron_pop,
        "fuel_temp": state.fuel_temp,
        "coolant_temp": state.coolant_temp,
        "pressure": state.pressure,
        "rod_position": state.rod_position,
        "coolant_flow": state.coolant_flow,
        "is_terminal": sim.physics.is_terminal(),
        "in_safe_range": sim.physics.is_in_safe_range(),
    }


@app.post("/reset")
async def reset_simulation():
    """Reset the simulation."""
    sim.reset()
    return {"status": "reset", "tick": 0}


if __name__ == "__main__":
    import uvicorn
    import argparse
    
    parser = argparse.ArgumentParser(description="ReactorBench Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to run server on")
    parser.add_argument(
        "--flight-recorder", 
        type=str, 
        default="flight_recorder.jsonl",
        help="Path to flight recorder log file"
    )
    args = parser.parse_args()
    
    # Update the global simulation state with custom flight recorder path
    sim.flight_log_path = Path(args.flight_recorder)
    logger.info(f"Flight recorder path: {sim.flight_log_path}")
    
    uvicorn.run(app, host="0.0.0.0", port=args.port)

