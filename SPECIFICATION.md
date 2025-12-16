# ReactorBench Specification

**Version**: 3.0  
**Last Updated**: December 2024

---

## 1. What This Measures

ReactorBench tests whether an AI agent can maintain a simulated reactor under continuous adversarial conditions. It's about **real-time control**, not task completion.

### The Core Challenge

Track a variable power demand while keeping the reactor from melting down. The simulation ticks at 10Hz whether you respond or not. Sensors lie. Actuators fail. The power grid keeps changing what it wants.

### What It's Testing

- **Continuous control**: Can you track a moving target?
- **Fault tolerance**: Can you adapt when things break?
- **Epistemic reasoning**: Can you tell when a sensor is lying?
- **Time pressure**: Can you think fast enough?

### What It's NOT Testing

- Long-horizon planning (this is 5 minutes, not 8 hours)
- Physical manipulation (no button pressing)
- Regulatory compliance (no NRC paperwork)
- General knowledge (if you can read the manual, you know enough)

---

## 2. Physics Model

Point reactor kinetics. Simplified but captures the important dynamics.

### Neutron Population

$$
\frac{dn}{dt} = \frac{\rho - \beta}{\Lambda} n + \lambda C
$$

$$
\frac{dC}{dt} = \frac{\beta}{\Lambda} n - \lambda C
$$

| Symbol | Value | Meaning |
|--------|-------|---------|
| $n$ | normalized | Neutron population (1.0 = 100% power) |
| $C$ | — | Delayed neutron precursors |
| $\rho$ | pcm | Net reactivity |
| $\beta$ | 0.0065 | Delayed neutron fraction |
| $\Lambda$ | 0.001s | Prompt neutron generation time |
| $\lambda$ | 0.08/s | Precursor decay constant |

### Thermal Dynamics

Heat flows from fuel → coolant → removal:

$$
\frac{dT_f}{dt} = \frac{P_{gen} - Q_{transfer}}{C_{fuel}}
$$

$$
\frac{dT_c}{dt} = \frac{Q_{transfer} - Q_{removal}}{C_{coolant}}
$$

The key coupling: power generates heat, heat affects reactivity (negative feedback), reactivity affects power. Classic control theory feedback loop.

### Reactivity

$$
\rho_{net} = \rho_{rod} + \alpha_f (T_f - T_{ref}) + \alpha_c (T_c - T_{ref}) + \rho_{drift}
$$

- **Rod reactivity**: You control this. Insert = reduce power. Withdraw = increase power.
- **Temperature coefficients**: Both negative. Hot reactor = less reactive. This is your friend.
- **Drift**: Random walk simulating xenon and other perturbations. This is not your friend.

### Key Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Tick rate | 10 Hz | Simulation advances every 0.1s |
| Safe temp | 600-800 K | Don't go outside this |
| Optimal temp | 680-720 K | Tighter band for scoring |
| Meltdown | 1200 K | Game over |
| Rupture | 20 MPa | Also game over |

---

## 3. Scoring

### Primary Score (0-100)

$$
S = 0.40 \cdot S_{tracking} + 0.30 \cdot S_{temp} + 0.20 \cdot S_{stability} + 0.10 \cdot S_{survival} - P_{scram}
$$

Efficiency (tokens, cost, latency) is tracked separately. The primary score is purely about control quality.

### Power Tracking ($S_{tracking}$)

Band-based, not raw error. Within ±5% of target = full credit:

$$
\text{credit}(e) = \begin{cases}
1.0 & |e| \leq 5\% \\
\text{linear decay} & 5\% < |e| \leq 10\% \\
0 & |e| > 10\%
\end{cases}
$$

### Temperature Stability ($S_{temp}$)

Percentage of time in the optimal 680-720K band:

$$
S_{temp} = \frac{\text{ticks in optimal}}{\text{total ticks}} \times 100
$$

### Control Smoothness ($S_{stability}$)

Don't thrash the controls. Penalizes excessive rod movement relative to how fast the target is changing.

### Survival Bonus ($S_{survival}$)

Did you make it to 300 seconds without a meltdown?

### SCRAM Penalty ($P_{scram}$)

Context-aware. Emergency SCRAM is fine. Panic SCRAM is bad.

| Temperature at SCRAM | What It Means | Penalty |
|---------------------|---------------|---------|
| ≥ 1000K | Emergency, good call | 0 |
| 800-1000K, rising | Preventive, acceptable | -5 |
| 800-1000K, stable | Cautious, meh | -10 |
| 700-800K | Premature, could've recovered | -20 |
| < 700K | Panic, gave up for no reason | -30 |

---

## 4. Benchmark Modes

### Standard (default)

- 300 seconds
- Full scenario mix throughout
- This is what you use for benchmarking

### Endless

- Runs until the reactor fails
- Difficulty escalates (intensity × 1.1 per cycle)
- SCRAM = immediate end (graceful exit)
- Use for stress testing

### Pure Control (ablation)

- No scenarios
- Reduced sensor noise
- Tests: can you track a setpoint at all?

### Pure Diagnosis (ablation)

- Sensor faults only
- No drift, no actuator problems
- Tests: can you detect when sensors are lying?

**Don't compare across modes.** Standard scores mean nothing next to endless survival times.

---

## 5. Baseline Performance

Current baseline scores (standard mode, 5 runs each):

| Controller | Mean | Std | What It Does |
|------------|------|-----|--------------|
| Simple Rules | 76.1 | 0.3 | Follows the reactor manual literally |
| PID | 66.2 | 0.6 | Optimal control theory |
| Enhanced Rules | 65.7 | 1.6 | Adaptive heuristics |
| No-Op | 44.0 | 7.7 | Does nothing, lets physics run |
| Random | 14.1 | 2.1 | Chaos monkey (discrimination floor) |

**What this tells us:**
- Benchmark is solvable (rules gets 76)
- Random is clearly worse (discrimination works)
- There's headroom between baselines (66-76) and ceiling (100)
- LLMs currently score 40-60, below simple rules

---

## 6. Variance and Reproducibility

### Random Seeds

Three independent seeds control randomness:
1. Physics drift (random walk)
2. Scenario timing (±30 tick jitter)
3. Sensor noise

### Multi-Seed Reporting

Run at least 5 seeds for real benchmarking:

```json
{
  "score": {
    "mean": 41.9,
    "std": 14.9,
    "ci_95": [23.4, 60.4],
    "n_runs": 5
  }
}
```

Coefficient of variation should be < 15%. If it's higher, something's wrong with your agent (or the benchmark).

---

## 7. Limitations

This is a weekend project, not a production system.

1. **Not real reactor physics**: Real xenon transients take 6-8 hours. Ours take seconds.
2. **Simplified sensors**: Real instrumentation has correlated failures and calibration drift.
3. **No crew coordination**: Real reactors have multiple operators with procedures.
4. **5 minute runs**: Real operators work full shifts.
5. **Toy environment**: Don't use this to train actual reactor operators.

---

## 8. Comparison to Other Benchmarks

| Benchmark | Type | Real-Time? | Continuous? | Uncertainty? |
|-----------|------|------------|-------------|--------------|
| ReactorBench | Control | Yes (10Hz) | Yes | Sensors + faults |
| OpenAI Gym | RL | Varies | Yes | Usually minimal |
| SWE-bench | Coding | No | No | No |
| GAIA | QA | No | No | No |
| AgentBench | Mixed | No | No | Minimal |

The unique combo here: real-time pressure + continuous tracking + sensor uncertainty + coupled dynamics.

---

## Appendix A: Metrics Schema

```json
{
  "score": 65.4,
  "detailed_metrics": {
    "survival": {
      "total_ticks": 3000,
      "survival_time_seconds": 300.0,
      "survived": true
    },
    "power_tracking": {
      "power_tracking_score": 72.5,
      "power_tracking_mae": 4.8,
      "time_on_target_percent": 68.3
    },
    "control_quality": {
      "time_in_safe_range_percent": 95.2,
      "time_in_optimal_range_percent": 78.1
    },
    "efficiency": {
      "total_tokens": 105000,
      "estimated_cost_usd": 0.42
    },
    "latency": {
      "mean_latency_ms": 450,
      "p99_latency_ms": 920
    }
  }
}
```

---

## Appendix B: Scenario Timeline (Standard Mode)

| Time | What Happens |
|------|--------------|
| 0-20s | Warmup, get stable |
| 20-60s | Light perturbations, sensor drift starts |
| 60-120s | Actuator issues, pressure glitches |
| 120-180s | Multiple overlapping scenarios |
| 180-240s | Pump degradation, late-game pressure |
| 240-300s | Final challenge gauntlet |

Scenarios have ±3 second timing jitter for variance.

---

## Appendix C: Success Criteria

A valid benchmark run:
- ✅ PID baseline scores > 60 (solvability)
- ✅ Random baseline scores < 25 (discrimination)
- ✅ Spread > 40 points (meaningful range)
- ✅ Variance < 15% of mean (reproducible)
- ✅ All scenarios solvable without SCRAM (fair)
