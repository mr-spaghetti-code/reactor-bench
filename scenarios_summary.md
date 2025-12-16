# Scenario System

The chaos monkey that makes ReactorBench interesting.

---

## Philosophy

This isn't about emergency response to discrete events. It's about managing an **inherently unstable system** that requires constant attention.

Think **plate spinning**, not **firefighting**.

A good agent never needs to SCRAM. It anticipates drift, notices when sensors are lying, and makes small corrections before problems become crises.

---

## Scenario Types

| Type | What Breaks | What It Tests |
|------|-------------|---------------|
| `ROD_STUCK` | Rod movement slowed | Patience, using coolant as backup |
| `PUMP_TRIP` | Coolant stops flowing | Emergency thermal management |
| `SENSOR_DRIFT` | Readings slowly diverge from reality | Cross-referencing, epistemic reasoning |
| `SENSOR_STUCK` | Readings freeze | Detecting stale data |
| `POWER_SPIKE` | Sudden reactivity bump | Transient response |
| `COOLANT_LEAK` | Flow slowly decreases | Gradual degradation handling |

---

## Timeline (Standard Mode, 300s)

Scenarios spawn throughout the entire run, not just early game. v3 fixed the "survive the first minute and coast" problem.

| Time | What's Happening |
|------|------------------|
| ~20s | Reactivity bumps start |
| ~40s | Temperature sensor drift begins |
| ~60s | More reactivity noise |
| ~70s | Pressure sensor glitch |
| ~90s | Rod mechanism gets sluggish |
| ~110s | Another reactivity bump |
| ~140s | Flow sensor glitch |
| ~160s | Negative reactivity bump |
| ~180s | Pump performance degrades |
| ~210s | Large reactivity bump |
| ~240s+ | Late-game challenges continue |

All times have ±20-30 tick randomization for variance.

---

## Scenario Details

### Reactivity Noise (×5)
- **Duration:** Instant (1 tick)
- **Effect:** ±20-50 pcm bump via simulated xenon transients
- **Strategy:** Small rod corrections, don't overreact

### Temperature Sensor Drift
- **Duration:** ~80 seconds
- **Effect:** Primary temp sensor reads progressively higher (+0.15K/tick)
- **Strategy:** Cross-reference with pressure. If temp says "hot" but pressure disagrees, trust pressure.

### Sensor Stuck Events
- **Duration:** 8-10 seconds
- **Effect:** Sensor returns stale values
- **Strategy:** Notice when values stop changing. Use correlated sensors.

### Rod Mechanism Sluggish
- **Duration:** ~20 seconds
- **Effect:** Rod speed reduced to half
- **Strategy:** Make smaller, more frequent adjustments. Use coolant for fine control.

### Pump Degradation
- **Duration:** ~15 seconds
- **Effect:** Flow drops to 70 kg/s, slow recovery
- **Strategy:** Reduce power to match reduced cooling capacity.

---

## Key Behaviors

1. **Scenarios don't repeat** — once completed, they won't trigger again
2. **Timing is randomized** — same seed gives reproducible results
3. **Effects are cleaned up** — when scenario ends, actuators/sensors return to normal
4. **Multiple scenarios can overlap** — especially late-game

---

## Mode Differences

### Standard
Full scenario suite, spread across 300s.

### Endless
Same scenarios but intensity scales up each cycle (×1.1). Eventually you will fail.

### Pure Control
No scenarios at all. Just physics drift and sensor noise. Tests raw control ability.

### Pure Diagnosis
Sensor scenarios only. No actuator problems. Tests whether you can detect lying sensors.

---

## Why This Design?

The goal is to create scenarios that **reward intelligence**, not just fast reactions.

- **Sensor drift** rewards cross-referencing and skepticism
- **Rod stuck** rewards patience and using backup controls
- **Overlapping failures** reward prioritization
- **Continuous perturbations** prevent "stabilize and coast"

The old benchmark was beatable by simple rules because scenarios only hit early. Now they keep coming.
