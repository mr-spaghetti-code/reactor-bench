/**
 * Main Dashboard Component
 * 
 * Three synchronized Recharts line charts displaying:
 * 1. Power Output vs Control Rod Position
 * 2. Fuel Temperature vs Coolant Temperature
 * 3. Coolant Flow Rate & Pressure
 * 
 * All charts share a synchronized X-axis (time) with a 60-second sliding window.
 */

import { useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
  ReferenceArea,
} from 'recharts';
import { ChartDataPoint } from '../types';

interface DashboardProps {
  data: ChartDataPoint[];
}

// Safety thresholds
const TEMP_SAFE_LOW = 600;
const TEMP_SAFE_HIGH = 800;
const TEMP_CRITICAL = 1000;
const TEMP_MELTDOWN = 1200;
const PRESSURE_WARNING = 17;
const PRESSURE_CRITICAL = 19;

export function Dashboard({ data }: DashboardProps) {
  // Get time range for X-axis (last 60 seconds)
  const timeRange = useMemo(() => {
    if (data.length === 0) return { min: 0, max: 60 };
    const latest = data[data.length - 1]?.time ?? 60;
    return {
      min: Math.max(0, latest - 60),
      max: latest,
    };
  }, [data]);

  // Custom tooltip formatter
  const formatTime = (value: number) => `${value.toFixed(1)}s`;

  return (
    <div className="grid grid-cols-1 gap-4 h-full">
      {/* Chart 1: Power Tracking (Actual vs Target) */}
      <div className="panel p-4">
        <h3 className="font-display text-sm text-reactor-glow mb-2 tracking-wider">
          POWER TRACKING (Target vs Actual)
        </h3>
        <ResponsiveContainer width="100%" height={180}>
          <LineChart data={data} syncId="reactor">
            <CartesianGrid strokeDasharray="3 3" stroke="#1a2f23" />
            <XAxis
              dataKey="time"
              domain={[timeRange.min, timeRange.max]}
              tickFormatter={formatTime}
              stroke="#5a6a62"
              fontSize={10}
            />
            <YAxis
              yAxisId="power"
              domain={[60, 140]}
              stroke="#00ff88"
              fontSize={10}
              label={{ value: 'Power %', angle: -90, position: 'insideLeft', fill: '#00ff88', fontSize: 10 }}
            />
            <YAxis
              yAxisId="error"
              orientation="right"
              domain={[-50, 50]}
              allowDataOverflow={true}
              stroke="#ff66aa"
              fontSize={10}
              tickCount={5}
              label={{ value: 'Error %', angle: 90, position: 'insideRight', fill: '#ff66aa', fontSize: 10 }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#121a16',
                border: '1px solid #1a2f23',
                borderRadius: '4px',
                fontSize: '11px',
              }}
              labelStyle={{ color: '#5a6a62' }}
            />
            <Legend wrapperStyle={{ fontSize: '11px' }} />
            
            {/* Target band (+/- 5% error) */}
            <ReferenceArea yAxisId="error" y1={-5} y2={5} fill="#00ff88" fillOpacity={0.1} />
            <ReferenceLine yAxisId="error" y={0} stroke="#5a6a62" strokeDasharray="5 5" />
            
            {/* Target power (dashed) */}
            <Line
              yAxisId="power"
              type="monotone"
              dataKey="targetPower"
              stroke="#ffaa00"
              strokeWidth={2}
              strokeDasharray="5 5"
              dot={false}
              name="Target Power %"
              isAnimationActive={false}
            />
            {/* Actual power */}
            <Line
              yAxisId="power"
              type="monotone"
              dataKey="power"
              stroke="#00ff88"
              strokeWidth={2}
              dot={false}
              name="Actual Power %"
              isAnimationActive={false}
            />
            {/* Power error */}
            <Line
              yAxisId="error"
              type="monotone"
              dataKey="powerError"
              stroke="#ff66aa"
              strokeWidth={1.5}
              dot={false}
              name="Power Error %"
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Chart 2: Temperatures (Sensor vs Actual) */}
      <div className="panel p-4">
        <h3 className="font-display text-sm text-reactor-glow mb-2 tracking-wider">
          CORE TEMPERATURES <span className="text-reactor-muted text-xs">(solid=sensor, dashed=actual)</span>
        </h3>
        <ResponsiveContainer width="100%" height={180}>
          <LineChart data={data} syncId="reactor">
            <CartesianGrid strokeDasharray="3 3" stroke="#1a2f23" />
            <XAxis
              dataKey="time"
              domain={[timeRange.min, timeRange.max]}
              tickFormatter={formatTime}
              stroke="#5a6a62"
              fontSize={10}
            />
            <YAxis
              domain={[400, 1400]}
              stroke="#ff6644"
              fontSize={10}
              label={{ value: 'Temp (K)', angle: -90, position: 'insideLeft', fill: '#ff6644', fontSize: 10 }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#121a16',
                border: '1px solid #1a2f23',
                borderRadius: '4px',
                fontSize: '11px',
              }}
              labelStyle={{ color: '#5a6a62' }}
            />
            <Legend wrapperStyle={{ fontSize: '11px' }} />
            
            {/* Safety zones */}
            <ReferenceArea y1={TEMP_SAFE_LOW} y2={TEMP_SAFE_HIGH} fill="#00ff88" fillOpacity={0.1} />
            <ReferenceArea y1={TEMP_CRITICAL} y2={TEMP_MELTDOWN} fill="#ff3333" fillOpacity={0.15} />
            
            {/* Threshold lines */}
            <ReferenceLine y={TEMP_SAFE_HIGH} stroke="#ffaa00" strokeDasharray="5 5" label={{ value: 'SAFE', fill: '#ffaa00', fontSize: 9 }} />
            <ReferenceLine y={TEMP_CRITICAL} stroke="#ff6644" strokeDasharray="3 3" label={{ value: 'CRITICAL', fill: '#ff6644', fontSize: 9 }} />
            <ReferenceLine y={TEMP_MELTDOWN} stroke="#ff3333" strokeWidth={2} label={{ value: 'MELTDOWN', fill: '#ff3333', fontSize: 9 }} />
            
            {/* Sensor readings (solid) */}
            <Line
              type="monotone"
              dataKey="fuelTemp"
              stroke="#ff6644"
              strokeWidth={2}
              dot={false}
              name="Fuel Sensor (K)"
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="coolantTemp"
              stroke="#44aaff"
              strokeWidth={1.5}
              dot={false}
              name="Coolant Sensor (K)"
              isAnimationActive={false}
            />
            
            {/* Actual values (dashed) */}
            <Line
              type="monotone"
              dataKey="actualFuelTemp"
              stroke="#ff6644"
              strokeWidth={1.5}
              strokeDasharray="4 4"
              dot={false}
              name="Fuel Actual (K)"
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="actualCoolantTemp"
              stroke="#44aaff"
              strokeWidth={1}
              strokeDasharray="4 4"
              dot={false}
              name="Coolant Actual (K)"
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Chart 3: Coolant Flow & Pressure (Sensor vs Actual) */}
      <div className="panel p-4">
        <h3 className="font-display text-sm text-reactor-glow mb-2 tracking-wider">
          COOLANT FLOW / PRESSURE <span className="text-reactor-muted text-xs">(solid=sensor, dashed=actual)</span>
        </h3>
        <ResponsiveContainer width="100%" height={180}>
          <LineChart data={data} syncId="reactor">
            <CartesianGrid strokeDasharray="3 3" stroke="#1a2f23" />
            <XAxis
              dataKey="time"
              domain={[timeRange.min, timeRange.max]}
              tickFormatter={formatTime}
              stroke="#5a6a62"
              fontSize={10}
            />
            <YAxis
              yAxisId="flow"
              domain={[0, 200]}
              stroke="#22ddaa"
              fontSize={10}
              label={{ value: 'Flow (kg/s)', angle: -90, position: 'insideLeft', fill: '#22ddaa', fontSize: 10 }}
            />
            <YAxis
              yAxisId="pressure"
              orientation="right"
              domain={[10, 22]}
              stroke="#aa66ff"
              fontSize={10}
              label={{ value: 'Press (MPa)', angle: 90, position: 'insideRight', fill: '#aa66ff', fontSize: 10 }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#121a16',
                border: '1px solid #1a2f23',
                borderRadius: '4px',
                fontSize: '11px',
              }}
              labelStyle={{ color: '#5a6a62' }}
            />
            <Legend wrapperStyle={{ fontSize: '11px' }} />
            
            {/* Pressure thresholds */}
            <ReferenceLine yAxisId="pressure" y={PRESSURE_WARNING} stroke="#ffaa00" strokeDasharray="5 5" />
            <ReferenceLine yAxisId="pressure" y={PRESSURE_CRITICAL} stroke="#ff3333" strokeDasharray="3 3" />
            
            {/* Sensor readings (solid) */}
            <Line
              yAxisId="flow"
              type="monotone"
              dataKey="coolantFlow"
              stroke="#22ddaa"
              strokeWidth={2}
              dot={false}
              name="Flow Sensor"
              isAnimationActive={false}
            />
            <Line
              yAxisId="pressure"
              type="monotone"
              dataKey="pressure"
              stroke="#aa66ff"
              strokeWidth={1.5}
              dot={false}
              name="Pressure Sensor"
              isAnimationActive={false}
            />
            
            {/* Actual values (dashed) */}
            <Line
              yAxisId="flow"
              type="monotone"
              dataKey="actualCoolantFlow"
              stroke="#22ddaa"
              strokeWidth={1}
              strokeDasharray="4 4"
              dot={false}
              name="Flow Actual"
              isAnimationActive={false}
            />
            <Line
              yAxisId="pressure"
              type="monotone"
              dataKey="actualPressure"
              stroke="#aa66ff"
              strokeWidth={1}
              strokeDasharray="4 4"
              dot={false}
              name="Pressure Actual"
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

