/**
 * Annunciator Panel Component
 * 
 * A grid of status indicator lights mimicking a nuclear control room
 * annunciator panel. Lights change color and blink based on reactor state.
 */

import { useMemo } from 'react';
import { ReactorObservation, SystemStatus, AnnunciatorStatus } from '../types';
import { clsx } from 'clsx';

interface AnnunciatorProps {
  observation: ReactorObservation | null;
}

// Threshold constants
const TEMP_SAFE_LOW = 600;
const TEMP_SAFE_HIGH = 800;
const TEMP_OPTIMAL_LOW = 680;
const TEMP_OPTIMAL_HIGH = 720;
const TEMP_CRITICAL = 1000;
const PRESSURE_WARNING = 17;
const PRESSURE_CRITICAL = 19;
const FLOW_WARNING = 50;
const POWER_ERROR_WARNING = 10;
const POWER_ERROR_CRITICAL = 20;

export function Annunciator({ observation }: AnnunciatorProps) {
  const indicators = useMemo((): AnnunciatorStatus[] => {
    if (!observation) {
      return getDefaultIndicators();
    }

    const fuelTemp = observation.fuel_temp.value ?? 650;
    const pressure = observation.pressure.value ?? 15.5;
    const coolantFlow = observation.coolant_flow.value ?? 100;
    const status = observation.status;
    const powerError = Math.abs(observation.power_error_percent ?? 0);

    return [
      {
        id: 'core',
        label: 'CORE STATUS',
        state: status === 'meltdown' || status === 'rupture' ? 'critical' :
               status === 'critical' ? 'critical' :
               status === 'degraded' ? 'warning' : 'normal',
        blinking: status === 'critical' || status === 'meltdown',
      },
      {
        id: 'tracking',
        label: 'PWR TRACKING',
        state: powerError > POWER_ERROR_CRITICAL ? 'critical' :
               powerError > POWER_ERROR_WARNING ? 'warning' : 'normal',
        blinking: powerError > POWER_ERROR_CRITICAL,
      },
      {
        id: 'temp',
        label: 'CORE TEMP',
        state: fuelTemp > TEMP_CRITICAL ? 'critical' :
               fuelTemp > TEMP_SAFE_HIGH || fuelTemp < TEMP_SAFE_LOW ? 'warning' :
               fuelTemp > TEMP_OPTIMAL_HIGH || fuelTemp < TEMP_OPTIMAL_LOW ? 'warning' : 'normal',
        blinking: fuelTemp > TEMP_CRITICAL,
      },
      {
        id: 'pressure',
        label: 'PRESSURE',
        state: pressure > PRESSURE_CRITICAL ? 'critical' :
               pressure > PRESSURE_WARNING ? 'warning' : 'normal',
        blinking: pressure > PRESSURE_CRITICAL,
      },
      {
        id: 'coolant',
        label: 'COOLANT FLOW',
        state: coolantFlow < FLOW_WARNING / 2 ? 'critical' :
               coolantFlow < FLOW_WARNING ? 'warning' : 'normal',
        blinking: coolantFlow < FLOW_WARNING / 2,
      },
      {
        id: 'scram',
        label: 'SCRAM',
        state: observation.alerts.some(a => a.code === 'SCRAM_ACTIVE') ? 'warning' : 'normal',
        blinking: false,
      },
      {
        id: 'sensor_t1',
        label: 'SENSOR T1',
        state: !observation.fuel_temp.is_reliable ? 'warning' : 'normal',
        blinking: false,
      },
      {
        id: 'sensor_p1',
        label: 'SENSOR P1',
        state: !observation.pressure.is_reliable ? 'warning' : 'normal',
        blinking: false,
      },
    ];
  }, [observation]);

  return (
    <div className="panel p-4">
      <h3 className="font-display text-sm text-reactor-glow mb-4 tracking-wider">
        ANNUNCIATOR PANEL
      </h3>
      <div className="grid grid-cols-4 gap-3">
        {indicators.map((ind) => (
          <IndicatorTile key={ind.id} indicator={ind} />
        ))}
      </div>
    </div>
  );
}

interface IndicatorTileProps {
  indicator: AnnunciatorStatus;
}

function IndicatorTile({ indicator }: IndicatorTileProps) {
  return (
    <div
      className={clsx(
        'flex flex-col items-center justify-center p-2 rounded border',
        indicator.state === 'normal' && 'border-reactor-accent bg-reactor-panel',
        indicator.state === 'warning' && 'border-reactor-warning bg-reactor-warning/10',
        indicator.state === 'critical' && 'border-reactor-critical bg-reactor-critical/10'
      )}
    >
      <div
        className={clsx(
          'indicator mb-2',
          indicator.state === 'normal' && 'indicator-normal',
          indicator.state === 'warning' && 'indicator-warning',
          indicator.state === 'critical' && 'indicator-critical',
          indicator.blinking && indicator.state === 'critical' && 'animate-blink-critical'
        )}
      />
      <span className="text-xs text-center text-reactor-muted font-medium">
        {indicator.label}
      </span>
    </div>
  );
}

function getDefaultIndicators(): AnnunciatorStatus[] {
  return [
    { id: 'core', label: 'CORE STATUS', state: 'normal', blinking: false },
    { id: 'tracking', label: 'PWR TRACKING', state: 'normal', blinking: false },
    { id: 'temp', label: 'CORE TEMP', state: 'normal', blinking: false },
    { id: 'pressure', label: 'PRESSURE', state: 'normal', blinking: false },
    { id: 'coolant', label: 'COOLANT FLOW', state: 'normal', blinking: false },
    { id: 'scram', label: 'SCRAM', state: 'normal', blinking: false },
    { id: 'sensor_t1', label: 'SENSOR T1', state: 'normal', blinking: false },
    { id: 'sensor_p1', label: 'SENSOR P1', state: 'normal', blinking: false },
  ];
}

// Status summary bar
interface StatusBarProps {
  observation: ReactorObservation | null;
  isConnected: boolean;
}

export function StatusBar({ observation, isConnected }: StatusBarProps) {
  const statusColor = useMemo(() => {
    if (!isConnected) return 'bg-gray-500';
    if (!observation) return 'bg-gray-500';
    
    switch (observation.status) {
      case 'stable': return 'bg-reactor-glow';
      case 'degraded': return 'bg-reactor-warning';
      case 'critical': return 'bg-reactor-critical animate-pulse';
      case 'meltdown': return 'bg-reactor-critical animate-blink-critical';
      case 'rupture': return 'bg-reactor-critical animate-blink-critical';
      default: return 'bg-gray-500';
    }
  }, [observation, isConnected]);

  const statusText = observation?.status?.toUpperCase() ?? 'DISCONNECTED';
  
  // Power tracking status
  const powerError = observation?.power_error_percent ?? 0;
  const absError = Math.abs(powerError);

  return (
    <div className="flex items-center gap-4 px-4 py-2 bg-reactor-panel border-b border-reactor-accent">
      <div className={clsx('w-3 h-3 rounded-full', statusColor)} />
      <span className="font-display text-sm tracking-wider">
        SYSTEM: {isConnected ? statusText : 'OFFLINE'}
      </span>
      {observation && (
        <>
          <span className="text-reactor-muted">|</span>
          <span className="text-xs text-reactor-muted">
            TICK: {observation.tick}
          </span>
          <span className="text-xs text-reactor-muted">
            T+{observation.time_seconds.toFixed(1)}s
          </span>
          <span className="text-reactor-muted">|</span>
          <span className="text-xs">
            TARGET: 
            <span className="ml-1 text-reactor-warning">
              {(observation.target_power_percent ?? 100).toFixed(1)}%
            </span>
          </span>
          <span className="text-xs">
            ERROR: 
            <span className={clsx(
              'ml-1',
              absError <= 5 ? 'text-reactor-glow' :
              absError <= 10 ? 'text-reactor-warning' : 'text-reactor-critical'
            )}>
              {powerError >= 0 ? '+' : ''}{powerError.toFixed(1)}%
            </span>
          </span>
          <span className="text-reactor-muted">|</span>
          <span className="text-xs">
            TEMP MARGIN: 
            <span className={clsx(
              'ml-1',
              observation.temp_margin_percent > 50 ? 'text-reactor-glow' :
              observation.temp_margin_percent > 20 ? 'text-reactor-warning' : 'text-reactor-critical'
            )}>
              {observation.temp_margin_percent.toFixed(0)}%
            </span>
          </span>
        </>
      )}
    </div>
  );
}

