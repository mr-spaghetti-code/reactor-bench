/**
 * ReactorBench Control Room Dashboard
 * 
 * Main application layout providing real-time visualization of
 * the reactor simulation. The layout mimics a nuclear control room
 * with strip charts, annunciator panel, and system console.
 */

import { useReactorStream } from './hooks/useReactorStream';
import { Dashboard } from './components/Dashboard';
import { Annunciator, StatusBar } from './components/Annunciator';
import { Console, SimulationEndOverlay } from './components/Console';

function App() {
  const {
    data,
    latestObservation,
    alerts,
    agentActions,
    isConnected,
    error,
    simulationEnded,
    endReason,
    connect,
    reset,
  } = useReactorStream({
    url: 'ws://localhost:8000/ws/simulation',
    autoConnect: true,
  });

  return (
    <div className="h-screen flex flex-col bg-reactor-bg">
      {/* Header */}
      <header className="border-b border-reactor-accent">
        <div className="flex items-center justify-between px-6 py-3">
          <div className="flex items-center gap-4">
            <h1 className="font-display text-xl text-reactor-glow tracking-widest">
              REACTOR<span className="text-reactor-text">BENCH</span>
            </h1>
            <span className="text-xs text-reactor-muted font-mono">
              v1.0.0 | CONTROL ROOM INTERFACE
            </span>
          </div>
          <div className="flex items-center gap-4">
            {!isConnected && (
              <button
                onClick={connect}
                className="px-4 py-1 text-sm border border-reactor-glow text-reactor-glow hover:bg-reactor-glow/10 transition-colors"
              >
                CONNECT
              </button>
            )}
            {isConnected && (
              <button
                onClick={reset}
                className="px-4 py-1 text-sm border border-reactor-warning text-reactor-warning hover:bg-reactor-warning/10 transition-colors"
              >
                RESET
              </button>
            )}
          </div>
        </div>
        <StatusBar observation={latestObservation} isConnected={isConnected} />
      </header>

      {/* Error banner */}
      {error && (
        <div className="bg-reactor-critical/20 border-b border-reactor-critical px-6 py-2">
          <span className="text-reactor-critical text-sm">
            ERROR: {error}
          </span>
        </div>
      )}

      {/* Main content */}
      <main className="flex-1 flex overflow-hidden p-4 gap-4">
        {/* Left: Charts */}
        <div className="flex-1 flex flex-col min-w-0">
          <Dashboard data={data} />
        </div>

        {/* Right: Panels */}
        <div className="w-80 flex flex-col gap-4">
          <Annunciator observation={latestObservation} />
          <div className="flex-1 min-h-0">
            <Console observation={latestObservation} alerts={alerts} agentActions={agentActions} />
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-reactor-accent px-6 py-2">
        <div className="flex items-center justify-between text-xs text-reactor-muted">
          <span>
            {isConnected ? (
              <>
                <span className="inline-block w-2 h-2 rounded-full bg-reactor-glow mr-2" />
                CONNECTED TO SIMULATION ENGINE
              </>
            ) : (
              <>
                <span className="inline-block w-2 h-2 rounded-full bg-gray-500 mr-2" />
                DISCONNECTED
              </>
            )}
          </span>
          <span>
            DATA POINTS: {data.length} | ALERTS: {alerts.length} | AGENT ACTIONS: {agentActions.length}
          </span>
        </div>
      </footer>

      {/* Simulation end overlay */}
      {simulationEnded && endReason && (
        <SimulationEndOverlay reason={endReason} onReset={reset} />
      )}
    </div>
  );
}

export default App;

