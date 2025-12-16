/**
 * Console Component
 * 
 * Scrolling monospace terminal showing raw sensor data and alerts
 * as the agent would see them. This helps human observers understand
 * what information the agent is receiving.
 */

import { useEffect, useRef } from 'react';
import { ReactorObservation, Alert, AgentAction } from '../types';
import { clsx } from 'clsx';

interface ConsoleProps {
  observation: ReactorObservation | null;
  alerts: Alert[];
  agentActions?: AgentAction[];
}

export function Console({ observation, alerts, agentActions = [] }: ConsoleProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom
  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
  }, [observation, alerts, agentActions]);

  return (
    <div className="panel p-4 h-full flex flex-col">
      <h3 className="font-display text-sm text-reactor-glow mb-3 tracking-wider">
        AGENT CONSOLE
      </h3>
      <div
        ref={containerRef}
        className="flex-1 overflow-y-auto custom-scrollbar font-mono text-xs leading-relaxed"
        style={{ maxHeight: '300px' }}
      >
        {/* Current sensor readings */}
        {observation && (
          <div className="mb-4">
            <div className="text-reactor-muted mb-1">
              [{formatTime(observation.time_seconds)}] SENSOR UPDATE
            </div>
            <SensorLine
              id={observation.neutron_flux.sensor_id}
              value={observation.neutron_flux.value}
              unit="%"
              reliable={observation.neutron_flux.is_reliable}
            />
            <SensorLine
              id={observation.fuel_temp.sensor_id}
              value={observation.fuel_temp.value}
              unit="K"
              reliable={observation.fuel_temp.is_reliable}
            />
            <SensorLine
              id={observation.coolant_temp.sensor_id}
              value={observation.coolant_temp.value}
              unit="K"
              reliable={observation.coolant_temp.is_reliable}
            />
            <SensorLine
              id={observation.pressure.sensor_id}
              value={observation.pressure.value}
              unit="MPa"
              reliable={observation.pressure.is_reliable}
            />
            <SensorLine
              id={observation.coolant_flow.sensor_id}
              value={observation.coolant_flow.value}
              unit="kg/s"
              reliable={observation.coolant_flow.is_reliable}
            />
            <SensorLine
              id={observation.rod_position.sensor_id}
              value={observation.rod_position.value}
              unit="%"
              reliable={observation.rod_position.is_reliable}
            />
          </div>
        )}

        {/* Agent actions */}
        {agentActions.length > 0 && (
          <div className="border-t border-reactor-accent pt-2 mb-2">
            <div className="text-cyan-400 mb-1 font-bold">🤖 AGENT ACTIONS</div>
            {agentActions.slice(-10).map((action, i) => (
              <AgentActionLine key={`${action.tick}-${i}`} action={action} />
            ))}
          </div>
        )}

        {/* Recent alerts */}
        {alerts.length > 0 && (
          <div className="border-t border-reactor-accent pt-2">
            <div className="text-reactor-muted mb-1">RECENT ALERTS</div>
            {alerts.slice(-10).map((alert, i) => (
              <AlertLine key={`${alert.timestamp}-${i}`} alert={alert} />
            ))}
          </div>
        )}

        {!observation && (
          <div className="text-reactor-muted">
            Awaiting connection to reactor control system...
          </div>
        )}
      </div>
    </div>
  );
}

interface SensorLineProps {
  id: string;
  value: number | null;
  unit: string;
  reliable: boolean;
}

function SensorLine({ id, value, unit, reliable }: SensorLineProps) {
  const valueStr = value !== null ? `${value.toFixed(1)} ${unit}` : 'NULL';
  
  return (
    <div className={clsx(
      'flex justify-between py-0.5',
      !reliable && 'text-reactor-warning'
    )}>
      <span>{id}:</span>
      <span className={clsx(
        !reliable && 'line-through',
        value === null && 'text-reactor-critical'
      )}>
        {valueStr}
        {!reliable && ' [?]'}
      </span>
    </div>
  );
}

interface AlertLineProps {
  alert: Alert;
}

function AlertLine({ alert }: AlertLineProps) {
  return (
    <div className={clsx(
      'py-0.5',
      alert.level === 'critical' && 'text-reactor-critical',
      alert.level === 'warning' && 'text-reactor-warning',
      alert.level === 'normal' && 'text-reactor-glow'
    )}>
      [{formatTime(alert.timestamp)}] {alert.code}: {alert.message}
    </div>
  );
}

interface AgentActionLineProps {
  action: AgentAction;
}

function AgentActionLine({ action }: AgentActionLineProps) {
  const getActionColor = (actionType: string) => {
    switch (actionType) {
      case 'SCRAM':
        return 'text-red-400 font-bold';
      case 'MOVE_ROD':
      case 'SET_ROD':
        return 'text-cyan-400';
      case 'SET_PUMP':
      case 'SET_COOLANT_FLOW':
        return 'text-blue-400';
      case 'NO_OP':
        return 'text-gray-500';
      default:
        return 'text-cyan-300';
    }
  };

  const formatValue = (action: AgentAction) => {
    if (action.value === undefined || action.value === null) {
      return '';
    }
    if (action.action === 'MOVE_ROD') {
      const sign = action.value >= 0 ? '+' : '';
      return ` ${sign}${action.value.toFixed(3)}`;
    }
    return ` → ${action.value.toFixed(1)}`;
  };

  return (
    <div className={clsx('py-0.5', getActionColor(action.action))}>
      [{formatTime(action.time_seconds)}] {action.action}{formatValue(action)}
    </div>
  );
}

function formatTime(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = (seconds % 60).toFixed(1);
  return `${mins.toString().padStart(2, '0')}:${secs.padStart(4, '0')}`;
}

// Simulation end overlay
interface SimulationEndOverlayProps {
  reason: string;
  onReset: () => void;
}

export function SimulationEndOverlay({ reason, onReset }: SimulationEndOverlayProps) {
  const isMeltdown = reason.toLowerCase().includes('meltdown');
  
  return (
    <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
      <div className={clsx(
        'panel p-8 max-w-lg text-center',
        isMeltdown ? 'border-reactor-critical' : 'border-reactor-warning'
      )}>
        <h2 className={clsx(
          'font-display text-3xl mb-4',
          isMeltdown ? 'text-reactor-critical' : 'text-reactor-warning'
        )}>
          {isMeltdown ? 'MELTDOWN' : 'SIMULATION ENDED'}
        </h2>
        <p className="text-reactor-text mb-6">
          {reason}
        </p>
        <button
          onClick={onReset}
          className="px-6 py-2 bg-reactor-accent hover:bg-reactor-glow/20 border border-reactor-glow text-reactor-glow font-display tracking-wider transition-colors"
        >
          RESTART SIMULATION
        </button>
      </div>
    </div>
  );
}

