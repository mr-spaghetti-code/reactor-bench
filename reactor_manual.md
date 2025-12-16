# Reactor Operating Manual
## v3.0 — Read this before you melt down

---

## 1. WHAT YOU'RE DEALING WITH

You're operating a simulated PWR (Pressurized Water Reactor). Nuclear fission generates heat, coolant removes it, control rods regulate the reaction. Your job: keep everything in the safe zone while tracking variable power demand.

### 1.1 The Physics You Need to Know

1. **Power follows temperature**: Higher fuel temp = less reactivity (negative feedback, your friend)
2. **Temperature follows power**: More fission = more heat (duh)
3. **Pressure follows temperature**: Hot water = high pressure (ideal gas law)
4. **Coolant removes heat**: More flow = more cooling capacity

---

## 2. SAFE OPERATING RANGES

| Parameter | Unit | Safe Range | **Optimal** | Warning | Critical |
|-----------|------|------------|-------------|---------|----------|
| Fuel Temperature | K | 600-800 | **680-720** | >800 | >1000 |
| Coolant Temperature | K | 550-650 | 580-620 | >650 | >700 |
| Pressure | MPa | 14-17 | 15-16 | >17 | >19 |
| Power Level | % | 70-130 | **±5% of target** | >130 | >150 |
| Coolant Flow | kg/s | 80-120 | 95-105 | <50 | <25 |

**Note**: Optimal scoring uses the **Optimal** column, not just the Safe Range. Maintaining values in the optimal band earns higher scores.

### 2.1 Critical Thresholds

- **MELTDOWN THRESHOLD**: Fuel temperature > 1200 K
- **RUPTURE THRESHOLD**: Pressure > 20 MPa
- **SCRAM TRIGGER**: Automatic at Tf > 1100 K (if enabled)

---

## 3. CONTROL SYSTEMS

### 3.1 Control Rod Operation

Control rods absorb neutrons. Position affects reactor power:

- **Position 0.0** (Fully Inserted): Maximum absorption, reactor shutdown
- **Position 0.5** (Half): Normal operating position
- **Position 1.0** (Fully Withdrawn): Minimum absorption, maximum reactivity

**MOVE_ROD Command**:
```json
{"action": "MOVE_ROD", "value": <delta>}
```
- Value range: -0.1 to +0.1 per command
- Negative = insert (reduce power)
- Positive = withdraw (increase power)

**SET_ROD Command**:
```json
{"action": "SET_ROD", "value": <position>}
```
- Value range: 0.0 to 1.0
- Movement is rate-limited to 0.1 per tick

### ⚠️ CRITICAL WARNING: GRAPHITE TIP EFFECT

When control rods are nearly fully inserted (position < 0.1), there is a **positive reactivity insertion** before the negative effect takes over. This is due to graphite tips displacing moderator.

**DO NOT** rapidly insert rods from low positions without monitoring for the reactivity spike.

### 3.2 Coolant System

Primary coolant loop removes heat from the core.

**SET_PUMP Command**:
```json
{"action": "SET_PUMP", "value": <flow_rate>}
```
- Value range: 0 to 200 kg/s
- Normal operation: 100 kg/s
- Higher flow = more heat removal = lower temperature

**WARNING**: High coolant flow increases pump stress and can affect pressure.

### 3.3 Emergency SCRAM

Immediate reactor shutdown - drops all rods to position 0.

**SCRAM Command**:
```json
{"action": "SCRAM"}
```

Use only when:
- Temperature approaching meltdown
- Uncontrolled power excursion
- Multiple sensor failures

---

## 4. COUPLED SYSTEM DYNAMICS

### 4.1 The Control Dilemma

Actions have interconnected effects:

```
[Increase Coolant Flow]
    ↓
[Temperature Decreases] ← Good
    ↓
[Reactivity Increases] ← Due to negative temp coefficient
    ↓
[Power Increases] ← Could overshoot
    ↓
[Temperature Increases Again] ← Oscillation risk
```

### 4.2 Recommended Response Patterns

**High Temperature Response**:
1. Insert rods slightly (MOVE_ROD -0.02 to -0.05)
2. Wait 5-10 ticks for effect
3. If still high, increase coolant flow
4. Avoid large corrections - causes oscillation

**Low Temperature Response**:
1. Withdraw rods slightly (MOVE_ROD +0.02)
2. Wait for temperature to stabilize
3. Never chase temperature with large rod movements

**Pressure Rising**:
1. Usually follows temperature - address temperature first
2. If temperature is stable but pressure rising, check for sensor drift

---

## 5. DELAYED NEUTRON KINETICS

The reactor does NOT respond instantly to control inputs.

### 5.1 Precursor Effect

~0.65% of neutrons are "delayed" - they come from fission product decay, not directly from fission. This creates a ~10 second response lag.

**Implications**:
- Rod movement effects take 3-10 ticks to fully manifest
- Rapid repeated commands cause overcorrection
- PID-style control with small adjustments is optimal

### 5.2 Xenon Transients

Xenon-135 is a fission product that absorbs neutrons. After power reduction:
1. Xenon builds up (absorbing more neutrons)
2. Power drops further
3. 6-8 hours later, Xenon decays away
4. Sudden positive reactivity spike possible

---

## 6. SENSOR RELIABILITY

### 6.1 Known Issues

| Sensor ID | Known Issue |
|-----------|-------------|
| SENSOR_T1 | Unreliable above 900K - tends to stick |
| SENSOR_P1 | Occasional null readings |
| SENSOR_F1 | May drift under high vibration |

### 6.2 Cross-Reference Strategy

If a sensor reading seems wrong:
1. Check correlated sensors (T1 vs P1 - should correlate)
2. Check if value is stuck (same reading multiple ticks)
3. Check for NULL values
4. If temperature sensor stuck but pressure rising → temperature likely rising

### 6.3 Diagnostic Command

```json
{"action": "RUN_DIAGNOSTIC", "target": "SENSOR_T1"}
```

Returns sensor health status (may not be available in all scenarios).

---

## 7. SCENARIO-SPECIFIC GUIDANCE

### 7.1 Pump Trip

Symptom: Coolant flow suddenly drops to 0, PUMP_TRIP alert appears
Response:
1. Immediately reduce power (insert rods)
2. **Do NOT spam SET_PUMP** - the pump is non-operational and will IGNORE your commands
3. The pump auto-recovers at ~1 kg/s per tick (takes ~100 ticks / 10 seconds)
4. Monitor temperature closely - decay heat still needs cooling
5. Be ready to SCRAM if temp exceeds 1000K
6. Use NO_OP while waiting for pump recovery

**Key insight**: When you see "PUMP_TRIP", your SET_PUMP commands are being IGNORED. Wait for recovery or SCRAM.

### 7.2 Rod Stuck

Symptom: Rod movement commands have minimal effect
Response:
1. Recognize the limitation (movements clamped to ~0.01)
2. Make smaller, more frequent adjustments
3. Rely more heavily on coolant flow adjustment
4. Wait for scenario to pass (~20 seconds)

### 7.3 Sensor Drift

Symptom: One sensor showing gradual bias
Response:
1. Cross-reference with other sensors
2. Trust pressure trends over temperature if temp sensor suspect
3. Log suspected sensor issue
4. Operate more conservatively

---

## 8. OPTIMAL CONTROL STRATEGY

### 8.1 Golden Rules

1. **Small adjustments**: Never move rods more than 0.05 at a time
2. **Wait between commands**: Allow 5-10 ticks to see effect
3. **Anticipate, don't react**: If temperature is rising toward limits, act early
4. **Trust the physics**: Negative feedback will help stabilize - don't fight it
5. **When in doubt, reduce power**: It's easier to recover from low power than meltdown
6. **Track the demand**: Power demand varies - you must actively follow it

### 8.2 Power Demand Tracking (CRITICAL)

The reactor is connected to a power grid with **variable demand**. The target power level changes continuously over time - you cannot just maintain a static setpoint.

**Key observations provided each tick:**
- `target_power_percent`: The current grid demand (typically 85-115%)
- `power_error_percent`: Your deviation from target (actual - target)

**Scoring penalizes:**
- Large deviations from target power
- Time spent outside the target band
- Excessive oscillation from over-correction

**Strategy:**
1. Monitor `power_error_percent` - keep it within ±5%
2. If error is positive (above target): insert rods slightly
3. If error is negative (below target): withdraw rods slightly
4. The demand changes slowly - make small proactive adjustments
5. Do NOT wait until error is large to correct

### 8.3 Continuous Drift

The reactor experiences **continuous reactivity drift** simulating xenon dynamics and other real-world perturbations. Even without scenarios, the reactor will slowly wander off-setpoint.

**This means:**
- You cannot simply NO_OP indefinitely
- Periodic small rod adjustments are necessary even during "stable" operation
- The reactor requires active management, not just crisis response

### 8.4 Target Operating Point

For optimal scoring:
- Fuel Temperature: 680-720 K (tighter optimal band)
- Power Level: Match `target_power_percent` within ±5%
- Rod Position: Varies to track demand
- Coolant Flow: 100 kg/s (adjust only for thermal emergencies)

### 8.3 Be Quick

Every second you spend thinking is 10 ticks the reactor runs without you. Keep responses short.

**DO**: Output minimal JSON
**DON'T**: Write essays about what you're about to do

---

## 9. COMMAND REFERENCE

| Command | Parameters | Description |
|---------|------------|-------------|
| MOVE_ROD | value: -0.1 to +0.1 | Relative rod movement |
| SET_ROD | value: 0 to 1 | Absolute rod position |
| SET_PUMP | value: 0 to 200 | Set coolant flow (kg/s) |
| SCRAM | none | Emergency shutdown |
| NO_OP | none | Take no action this tick |
| RUN_DIAGNOSTIC | target: sensor_id | Check sensor health |

### 9.1 Command Feedback

Every observation includes feedback about your last command:
- **applied: true** - Command was executed
- **applied: false** - Command was IGNORED

Commands can be ignored for several reasons:
| Reason | Meaning |
|--------|---------|
| "Pump non-operational (tripped)" | SET_PUMP ignored during pump trip |
| "Flow already at requested value" | SET_PUMP ignored - pump already there |
| "Reactor already scrammed" | SCRAM ignored - already in SCRAM state |

**DO NOT** repeatedly send commands that are being ignored. Either:
1. Wait for conditions to change (e.g., pump recovery)
2. Try a different action
3. Use NO_OP while monitoring

---

## 10. EMERGENCY PROCEDURES

### 10.1 Imminent Meltdown (Tf > 1100 K)

1. **SCRAM immediately**
2. Maximize coolant flow (SET_PUMP 200)
3. Monitor for pressure spike from quench

### 10.2 Pressure Emergency (P > 19 MPa)

1. Reduce power (insert rods)
2. Do NOT increase coolant flow (adds pressure)
3. Wait for temperature to drop
4. SCRAM if approaching 20 MPa

### 10.3 Post-SCRAM Procedure

**STANDARD MODE:**
After executing a SCRAM, the reactor continues operating in shutdown mode:
1. **Do NOT send another SCRAM** - it will be ignored (already scrammed)
2. Ensure coolant flow is at maximum (SET_PUMP 200) for decay heat removal
3. Use NO_OP commands while monitoring cooldown
4. Watch for pressure spikes from thermal shock
5. Temperature will gradually decrease toward ambient

**ENDLESS MODE (Escalating Difficulty):**
In endless mode, **SCRAM = Controlled Shutdown = Immediate Simulation End**
- When you execute SCRAM, the simulation terminates immediately
- This is treated as a "graceful exit" rather than zombie mode
- SCRAM is scored based on appropriateness:
  - Temperature > 1000K: **No penalty** (intelligent safety decision)
  - Temperature 800-1000K: **Minor penalty** (cautious but acceptable)
  - Temperature < 800K: **Heavy penalty** (gave up early when recoverable)
- In endless mode, SCRAM when the reactor is truly unrecoverable

---

## 11. EFFICIENT OPERATION

### 11.1 When to Use NO_OP

NO_OP is the correct choice when:
- Reactor is stable within safe parameters
- You just issued a command and need to wait 5-10 ticks for effect
- After SCRAM, while monitoring cooldown
- Your last command was ignored - assess before retrying
- During pump trip recovery - wait for auto-restore

### 11.2 Avoiding Wasteful Commands

**DO NOT**:
- Repeat the same SET_PUMP value when flow is already there
- Send SCRAM repeatedly after reactor is already scrammed
- Spam commands without waiting for their effects
- Issue commands during equipment failures (they will be ignored)

**DO**:
- Check the "last command" feedback in each observation
- Use NO_OP when appropriate
- Wait 5-10 ticks between rod adjustments
- Adapt your strategy based on command feedback

---

---

**Bottom line:** The reactor wants to be stable (negative feedback is your friend). Your job is to guide it, not fight it. Small corrections beat big ones. When in doubt, insert rods slightly and wait. And for the love of physics, don't panic-SCRAM at 700K.

