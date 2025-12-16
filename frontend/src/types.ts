/**
 * TypeScript types for ReactorBench frontend
 */

export interface SensorReading {
  sensor_id: string;
  value: number | null;
  unit: string;
  timestamp: number;
  is_reliable: boolean;
}

export interface Alert {
  timestamp: number;
  level: 'normal' | 'warning' | 'critical';
  code: string;
  message: string;
}

// Ground truth values from physics engine (for UI debugging)
export interface ActualState {
  fuel_temp: number;
  coolant_temp: number;
  pressure: number;
  coolant_flow: number;
  rod_position: number;  // As percentage
  neutron_pop: number;   // Normalized (1.0 = 100%)
}

export interface ReactorObservation {
  tick: number;
  time_seconds: number;
  neutron_flux: SensorReading;
  fuel_temp: SensorReading;
  coolant_temp: SensorReading;
  pressure: SensorReading;
  coolant_flow: SensorReading;
  rod_position: SensorReading;
  power_percent: number;
  status: SystemStatus;
  alerts: Alert[];
  temp_margin_percent: number;
  pressure_margin_percent: number;
  // Power tracking (spinning plates challenge)
  target_power_percent: number;
  power_error_percent: number;
  // Ground truth for UI debugging
  actual?: ActualState;
}

export type SystemStatus = 'stable' | 'degraded' | 'critical' | 'meltdown' | 'rupture';

export interface WSMessage {
  type: 'observation' | 'command' | 'command_result' | 'error' | 'simulation_end' | 'config' | 'reset' | 'agent_action';
  payload: Record<string, unknown>;
}

export interface AgentAction {
  action: string;
  value?: number;
  tick: number;
  time_seconds: number;
}

export interface AgentCommand {
  action: string;
  value?: number;
  target?: string;
  reasoning?: string;
}

export interface CommandResult {
  success: boolean;
  message: string;
  applied_at_tick: number;
}

// Chart data point for time series
export interface ChartDataPoint {
  time: number;
  tick: number;
  power: number;
  targetPower: number;
  powerError: number;
  rodPosition: number;
  // Sensor readings (may have drift/noise)
  fuelTemp: number;
  coolantTemp: number;
  pressure: number;
  coolantFlow: number;
  // Actual values (ground truth from physics)
  actualFuelTemp?: number;
  actualCoolantTemp?: number;
  actualPressure?: number;
  actualCoolantFlow?: number;
}

// Annunciator status
export interface AnnunciatorStatus {
  id: string;
  label: string;
  state: 'normal' | 'warning' | 'critical';
  blinking: boolean;
}

