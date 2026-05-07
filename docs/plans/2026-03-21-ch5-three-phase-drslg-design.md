# Design: Three-Phase DR-SLG for Chapter 5

> Date: 2026-03-21
> Goal: Achieve dominant results across all 4 scenarios by restructuring DR-SLG into a three-phase architecture

## Problem Summary

Current DR-SLG ranks 4th in budget_tight and cache_stress scenarios because:
1. `min-over-scenarios` filters too aggressively in tight budgets
2. No priority phasing — critical services starve
3. Weak layer-sharing exploitation
4. Fixed ε regardless of budget pressure
5. Follower response doesn't actively pursue service completion

## New Architecture: Three-Phase DR-SLG

### Phase 1: Critical Service Coverage Guarantee (CSG)

**Purpose**: Ensure minimum layer readiness for critical services before spending budget on robust enhancement.

**Budget**: up to 35% of total push budget.

**Algorithm**:
1. Identify critical services (top 30% by criticality × primary_risk)
2. For each critical service, find candidate (neighbor_node, missing_layers) pairs
3. Score each candidate (node, layer) push by **coverage value**:
   - coverage = sum of (criticality × risk) for all critical services that need this layer on this node
   - efficiency = coverage / layer_size_bytes
4. Greedy weighted set cover: pick highest efficiency push, apply, repeat
5. Shared base/middleware layers naturally rise to the top (they cover many services)
6. Stop when phase budget exhausted or all critical services have ≥80% layer coverage

**Key insight**: A single base-python push might advance 5 critical services toward completion.

### Phase 2: DRO-Guided Robust Enhancement

**Purpose**: Use remaining budget for robust push decisions under distribution uncertainty.

**Changes from current DR-SLG**:
1. **CVaR replaces min**: `robust_value = mean(bottom α scenarios)` where α=0.4 (worst 2 of 5)
2. **Adaptive ε**: `ε_eff = ε_base × max(0.3, (budget_remaining / budget_initial)^0.3)`
3. **Layer sharing amplification**: layer shared by K services gets `1 + 0.5 × √(K/total)` multiplier
4. **Relaxed filtering**: candidates with CVaR > 0 pass (instead of min > 0)

**Algorithm**:
1. Generate DRO scenarios with adaptive ε
2. For each candidate (node, layer):
   - Compute value under each scenario
   - Sort values ascending, take mean of bottom ceil(K×α) → CVaR value
   - Multiply by sharing amplifier
   - Subtract normalized cost
3. Pick top batch, apply, run follower response, iterate

### Phase 3: Follower Best Response with Service Completion Pursuit

**Purpose**: Edge followers do local optimization to maximize service completions.

**Algorithm** (up to 5 rounds):
1. **Completion pursuit**: For each node, find services missing ≤ 3 layers
   - Prioritize services missing only 1 layer (immediate completion)
   - Try edge transfer from neighbors first (cheaper than cloud push)
   - Accept if it doesn't worsen overall score
2. **Local swap**: For each node, if a low-value cached layer can be replaced by a high-value missing layer, do the swap
3. **Implicit guard detection**: After all rounds, detect and record implicit guard coverage

## Baselines (GT-FT++ removed)

| Method | Type |
|--------|------|
| DR-SLG (ours) | Three-phase DRO Stackelberg |
| O-RDC | Retention-aware replan |
| pCache | Cross-edge probabilistic caching |
| Greedy | Greedy benefit/cost ratio |
| Random | Random layer placement |

## Ablation Variants

| Variant | Phase 1 | Phase 2 DRO | Phase 3 | Sharing Amp |
|---------|---------|-------------|---------|-------------|
| DR-SLG-Full | ✓ | ✓ (ε=0.3) | ✓ | ✓ |
| DR-SLG-NoCSG | ✗ | ✓ | ✓ | ✓ |
| DR-SLG-NoDRO | ✓ | ✗ (ε=0) | ✓ | ✓ |
| DR-SLG-NoFollower | ✓ | ✓ | ✗ | ✓ |
| DR-SLG-NoSharing | ✓ | ✓ | ✓ | ✗ |

## Expected Outcomes

- **budget_tight**: Phase 1 CSG ensures layer_ready_ratio ≥ 0.40 (was 0.20), beating pCache (0.298)
- **cache_stress**: Phase 1 + sharing amp ensures coverage, beating O-RDC (0.368)
- **balanced**: Phase 2 DRO maintains existing advantage
- **high_risk**: Phase 2 DRO + adaptive ε maintains existing advantage

## Implementation Files

- `ch5/algorithms/stackelberg_cache.py` — rewrite DRCloudLeader.optimize()
- `ch5/configs/default.py` — remove gt_ft_plus, add phase parameters
- `ch5/eval/evaluator.py` — remove gt_ft_plus references
- `ch5/eval/run_full_experiments.py` — update methods list, ablation variants
