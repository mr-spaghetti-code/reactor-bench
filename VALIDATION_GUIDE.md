# Validating ReactorBench

Quick guide to verify everything works before you trust the numbers.

---

## Before You Start

1. **Backend running:**
   ```bash
   cd backend
   python -m uvicorn server:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Dependencies:**
   ```bash
   pip install scipy numpy matplotlib
   ```

---

## Step 1: Physics Sanity Check

Does the reactor reach steady state without exploding?

```bash
cd backend
python physics.py
```

**What you should see:**
- Temperature hovering around 700K (±50K is fine)
- Neutron population near 1.0
- No "WARNING: Not in safe range!" messages

**If it fails:** Physics params are too aggressive. Check `ALPHA_FUEL` and `ALPHA_COOL` in `physics.py`.

---

## Step 2: PID Baseline

The PID controller should survive and score decently.

```bash
python baselines/pid_controller.py --runs 1 --duration 300
```

**Expected:**
- Score: 60-75
- Survival: 300s (full duration)
- No SCRAMs

**If score < 50:** Benchmark is too hard. Reduce drift or scenario intensity.
**If score > 85:** Benchmark is too easy. Increase difficulty.

---

## Step 3: Simple Rules Baseline

This is just following the manual literally. Should score well but not perfectly.

```bash
python baselines/simple_rules.py --runs 1 --duration 300
```

**Expected:**
- Score: 70-80
- The v2 benchmark had this at 98. v3 should be harder.

---

## Step 4: Discrimination Check

Random agent should clearly suck.

```bash
python baselines/random_agent.py --runs 1 --duration 300
```

**Expected:**
- Score: 10-25
- Probably melts down or at least struggles badly

**Why this matters:** If random gets 50+, the benchmark doesn't discriminate. Something's broken.

---

## Step 5: Full Baseline Suite

Get proper stats with multiple runs:

```bash
python run_benchmark.py --baselines --runs 5
```

Takes 15-20 minutes. Check `results/baseline_comparison_*.json`.

**What you're verifying:**

| Baseline | Target | Concern If |
|----------|--------|------------|
| Rules | 70-80 | < 60 or > 90 |
| PID | 60-75 | < 50 or > 85 |
| No-Op | 35-55 | < 20 or > 70 |
| Random | 10-25 | > 30 |

**Key metrics:**
- Spread > 40 points between best and worst
- No baseline > 90 (room for improvement)
- Std dev < 10 for each (reproducible)

---

## Step 6: Scenarios Are Firing

Check that chaos monkey is actually doing things:

```bash
python baselines/pid_controller.py --runs 1 --duration 300 --seed 42
```

Then look at the flight recorder:

```bash
# Windows
type backend\flight_recorder.jsonl | findstr "scenario_start"

# Linux/Mac  
grep "scenario_start" backend/flight_recorder.jsonl
```

**Expected:** You should see entries like:
```
{"event_type":"scenario","type":"scenario_start","name":"Temperature Sensor Drift"...}
{"event_type":"scenario","type":"scenario_start","name":"Pump Performance Degradation"...}
```

If nothing shows up, scenarios aren't triggering. Check `scenarios.py`.

---

## Step 7: LLM Smoke Test (Optional)

Does an actual LLM work?

```bash
python run_benchmark.py --model claude-haiku-4-5 --duration 60
```

Just a quick 60-second run to make sure:
- WebSocket connection works
- LLM responds with valid JSON
- Commands get applied
- Score gets computed

---

## Validation Checklist

Before you trust benchmark results:

| Check | Expected | ✓ |
|-------|----------|---|
| Physics steady-state | 700K ± 50 | |
| PID score | 60-75 | |
| Rules score | 70-80 | |
| Random score | 10-25 | |
| Spread | > 40 points | |
| All std dev | < 10 | |
| PID survival | 300s | |
| Scenarios firing | Yes | |

---

## Troubleshooting

### Everyone scores too low (< 50)
- Reduce `DRIFT_SIGMA` in `physics.py`
- Reduce scenario intensity
- Check thermal feedback coefficients

### Everyone scores too high (> 85)
- Increase power demand amplitude in `scenarios.py`
- Add more overlapping scenarios
- Reduce thermal feedback

### High variance (std > 10)
- Check scenario timing randomization
- May need more consistent seeding
- Run more trials

### PID beats Rules by huge margin (or vice versa)
- Small differences are fine
- If gap > 20 points, check controller implementations
- PID gains may need tuning for current physics

---

## After Validation

Once everything checks out:

1. Run your LLM benchmarks:
   ```bash
   python run_benchmark.py --model your-model --runs 5
   ```

2. Compare to baselines (same mode!)

3. Check `results/` for JSON output and plots

Happy benchmarking! 🔥
