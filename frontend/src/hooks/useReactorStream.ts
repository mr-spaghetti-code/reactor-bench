/**
 * WebSocket hook for reactor data streaming
 * 
 * Uses a circular buffer to store incoming data points and
 * requestAnimationFrame to throttle React state updates to 30fps.
 * This prevents render thrashing at the 10Hz physics tick rate.
 */

import { useEffect, useState, useRef, useCallback } from 'react';
import { ReactorObservation, ChartDataPoint, WSMessage, Alert, AgentAction } from '../types';

const BUFFER_SIZE = 600; // 60 seconds at 10Hz
const TARGET_FPS = 30;

interface UseReactorStreamOptions {
  url?: string;
  autoConnect?: boolean;
}

interface UseReactorStreamReturn {
  data: ChartDataPoint[];
  latestObservation: ReactorObservation | null;
  alerts: Alert[];
  agentActions: AgentAction[];
  isConnected: boolean;
  error: string | null;
  simulationEnded: boolean;
  endReason: string | null;
  connect: () => void;
  disconnect: () => void;
  sendCommand: (action: string, value?: number) => void;
  reset: () => void;
}

export function useReactorStream(options: UseReactorStreamOptions = {}): UseReactorStreamReturn {
  const {
    url = 'ws://localhost:8000/ws/simulation',
    autoConnect = true,
  } = options;

  // State for React rendering (updated at 30fps)
  const [data, setData] = useState<ChartDataPoint[]>([]);
  const [latestObservation, setLatestObservation] = useState<ReactorObservation | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [agentActions, setAgentActions] = useState<AgentAction[]>([]);
  const [isConnected, setIsConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [simulationEnded, setSimulationEnded] = useState(false);
  const [endReason, setEndReason] = useState<string | null>(null);

  // Refs for high-frequency data (not triggering renders)
  const socketRef = useRef<WebSocket | null>(null);
  const bufferRef = useRef<ChartDataPoint[]>([]);
  const latestObsRef = useRef<ReactorObservation | null>(null);
  const alertsBufferRef = useRef<Alert[]>([]);
  const agentActionsBufferRef = useRef<AgentAction[]>([]);
  const frameIdRef = useRef<number | null>(null);
  const lastFrameTimeRef = useRef<number>(0);

  // Convert observation to chart data point
  const observationToChartPoint = (obs: ReactorObservation): ChartDataPoint => ({
    time: obs.time_seconds,
    tick: obs.tick,
    power: obs.power_percent,
    targetPower: obs.target_power_percent ?? 100,
    powerError: obs.power_error_percent ?? 0,
    rodPosition: obs.rod_position.value ?? 0,
    // Sensor readings (may have drift/noise)
    fuelTemp: obs.fuel_temp.value ?? 0,
    coolantTemp: obs.coolant_temp.value ?? 0,
    pressure: obs.pressure.value ?? 0,
    coolantFlow: obs.coolant_flow.value ?? 0,
    // Actual values (ground truth from physics)
    actualFuelTemp: obs.actual?.fuel_temp,
    actualCoolantTemp: obs.actual?.coolant_temp,
    actualPressure: obs.actual?.pressure,
    actualCoolantFlow: obs.actual?.coolant_flow,
  });

  // Animation frame loop for throttled state updates
  const updateLoop = useCallback((timestamp: number) => {
    const elapsed = timestamp - lastFrameTimeRef.current;
    const frameInterval = 1000 / TARGET_FPS;

    if (elapsed >= frameInterval) {
      lastFrameTimeRef.current = timestamp;

      // Update React state from buffer
      if (bufferRef.current.length > 0) {
        setData([...bufferRef.current]);
      }
      if (latestObsRef.current) {
        setLatestObservation(latestObsRef.current);
      }
      if (alertsBufferRef.current.length > 0) {
        setAlerts([...alertsBufferRef.current.slice(-20)]); // Keep last 20 alerts
      }
      if (agentActionsBufferRef.current.length > 0) {
        setAgentActions([...agentActionsBufferRef.current.slice(-50)]); // Keep last 50 actions
      }
    }

    frameIdRef.current = requestAnimationFrame(updateLoop);
  }, []);

  // WebSocket message handler
  const handleMessage = useCallback((event: MessageEvent) => {
    try {
      const message: WSMessage = JSON.parse(event.data);

      if (message.type === 'observation') {
        const obs = message.payload as unknown as ReactorObservation;
        latestObsRef.current = obs;

        // Add to circular buffer
        const point = observationToChartPoint(obs);
        bufferRef.current.push(point);
        if (bufferRef.current.length > BUFFER_SIZE) {
          bufferRef.current.shift();
        }

        // Accumulate alerts
        if (obs.alerts && obs.alerts.length > 0) {
          alertsBufferRef.current.push(...obs.alerts);
          // Keep buffer bounded
          if (alertsBufferRef.current.length > 100) {
            alertsBufferRef.current = alertsBufferRef.current.slice(-100);
          }
        }
      } else if (message.type === 'simulation_end') {
        const payload = message.payload as { reason?: string };
        setSimulationEnded(true);
        setEndReason(payload.reason || 'Unknown');
      } else if (message.type === 'reset') {
        // Server-initiated reset (e.g., from benchmark agent)
        bufferRef.current = [];
        alertsBufferRef.current = [];
        agentActionsBufferRef.current = [];
        latestObsRef.current = null;
        setData([]);
        setAlerts([]);
        setAgentActions([]);
        setLatestObservation(null);
        setSimulationEnded(false);
        setEndReason(null);
        console.log('Simulation reset by server');
      } else if (message.type === 'agent_action') {
        // Agent performed an action
        const action = message.payload as unknown as AgentAction;
        agentActionsBufferRef.current.push(action);
        // Keep buffer bounded
        if (agentActionsBufferRef.current.length > 100) {
          agentActionsBufferRef.current = agentActionsBufferRef.current.slice(-100);
        }
      } else if (message.type === 'error') {
        const payload = message.payload as { error?: string };
        setError(payload.error || 'Unknown error');
      }
    } catch (e) {
      console.error('Failed to parse WebSocket message:', e);
    }
  }, []);

  // Connect to WebSocket
  const connect = useCallback(() => {
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      return;
    }

    setError(null);
    setSimulationEnded(false);
    setEndReason(null);

    const ws = new WebSocket(url);

    ws.onopen = () => {
      setIsConnected(true);
      setError(null);
      // Start animation loop
      frameIdRef.current = requestAnimationFrame(updateLoop);
    };

    ws.onclose = () => {
      setIsConnected(false);
      if (frameIdRef.current) {
        cancelAnimationFrame(frameIdRef.current);
      }
    };

    ws.onerror = () => {
      setError('WebSocket connection failed');
      setIsConnected(false);
    };

    ws.onmessage = handleMessage;

    socketRef.current = ws;
  }, [url, handleMessage, updateLoop]);

  // Disconnect from WebSocket
  const disconnect = useCallback(() => {
    if (socketRef.current) {
      socketRef.current.close();
      socketRef.current = null;
    }
    if (frameIdRef.current) {
      cancelAnimationFrame(frameIdRef.current);
      frameIdRef.current = null;
    }
    setIsConnected(false);
  }, []);

  // Send command to server
  const sendCommand = useCallback((action: string, value?: number) => {
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      const message: WSMessage = {
        type: 'command',
        payload: { action, value },
      };
      socketRef.current.send(JSON.stringify(message));
    }
  }, []);

  // Reset simulation
  const reset = useCallback(() => {
    bufferRef.current = [];
    alertsBufferRef.current = [];
    agentActionsBufferRef.current = [];
    latestObsRef.current = null;
    setData([]);
    setAlerts([]);
    setAgentActions([]);
    setLatestObservation(null);
    setSimulationEnded(false);
    setEndReason(null);

    if (socketRef.current?.readyState === WebSocket.OPEN) {
      socketRef.current.send(JSON.stringify({ type: 'reset' }));
    }
  }, []);

  // Auto-connect on mount
  useEffect(() => {
    if (autoConnect) {
      connect();
    }

    return () => {
      disconnect();
    };
  }, [autoConnect, connect, disconnect]);

  return {
    data,
    latestObservation,
    alerts,
    agentActions,
    isConnected,
    error,
    simulationEnded,
    endReason,
    connect,
    disconnect,
    sendCommand,
    reset,
  };
}

