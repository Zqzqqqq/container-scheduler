# RSDQL Paper Baseline Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implement the original-paper RSDQL baseline in chapter 3 of the new stack and evaluate it with the same main-table metrics as the existing baselines and TS-GAT-DQL.

**Architecture:** Add a new single-stage DQN-based placement algorithm named `rsdql_paper` that only selects deployment nodes for a fixed set of container instances. The fixed container counts are derived from the same demand heuristic used by TS-GAT-DQL, while reward computation follows the original paper: a terminal joint cost is computed once per episode and shared back to all steps.

**Tech Stack:** Python, PyTorch, torch_geometric, pytest, dataclasses, existing chapter 3 evaluator/training CLI.

---

### Task 1: Add failing reward and heuristic tests

**Files:**
- Create: `tests/ch3/test_rsdql_paper.py`
- Test: `tests/ch3/test_rsdql_paper.py`

**Step 1: Write the failing test**

Add tests that assert:
- fixed container counts are deterministic for the same scene seed
- different scene seeds produce different fixed-count signatures when scene demand changes
- the paper reward returns `0` for episode 1
- the paper reward returns `-100` for invalid deployments
- all transitions in an episode receive the same shared reward

**Step 2: Run test to verify it fails**

Run: `pytest tests/ch3/test_rsdql_paper.py -v`
Expected: FAIL because `ch3.algorithms.rsdql_paper` and its helpers do not exist yet.

**Step 3: Write minimal implementation**

Create helper structures and reward functions with only the behavior needed by the tests.

**Step 4: Run test to verify it passes**

Run: `pytest tests/ch3/test_rsdql_paper.py -v`
Expected: PASS

### Task 2: Add failing evaluator and CLI integration tests

**Files:**
- Modify: `tests/ch3/test_evaluator.py`
- Modify: `tests/integration/test_ch3_eval_cli.py`
- Modify: `tests/integration/test_ch3_tsgatdql.py`

**Step 1: Write the failing test**

Extend the tests to assert:
- `Chapter3PlacementEvaluator` can evaluate `rsdql_paper`
- `ch3.eval.cli --algorithms rsdql_paper` writes the standard summary files
- `python -m ch3.train.rsdql_paper` saves a checkpoint and emits warmup/seed logging

**Step 2: Run test to verify it fails**

Run: `pytest tests/ch3/test_evaluator.py tests/integration/test_ch3_eval_cli.py tests/integration/test_ch3_tsgatdql.py -v`
Expected: FAIL because evaluator/CLI/training entrypoint do not know `rsdql_paper`.

**Step 3: Write minimal implementation**

Add placeholders only as needed to make the tests import and reach the new algorithm hook.

**Step 4: Run test to verify it passes**

Run the same pytest command.
Expected: PASS

### Task 3: Implement `rsdql_paper` algorithm and config

**Files:**
- Create: `ch3/algorithms/rsdql_paper.py`
- Create: `ch3/configs/rsdql_paper.py`
- Modify: `ch3/algorithms/__init__.py`
- Modify: `ch3/configs/__init__.py`

**Step 1: Write the failing test**

Ensure the existing tests now assert:
- `plan(scene)` returns a valid `DeploymentPlan`
- total deployed instances equals the sum of fixed container counts
- action space is node-only and no instance-count network is present

**Step 2: Run test to verify it fails**

Run: `pytest tests/ch3/test_rsdql_paper.py -v`
Expected: FAIL because the algorithm object is incomplete.

**Step 3: Write minimal implementation**

Implement:
- `Chapter3RSDQLPaperConfig`
- `Chapter3RSDQLPaperPlacementAlgorithm`
- one `NodeSelectionDQN`
- fixed container count generation from the TS-GAT-DQL heuristic
- per-step node placement with deferred reward sharing

**Step 4: Run test to verify it passes**

Run: `pytest tests/ch3/test_rsdql_paper.py -v`
Expected: PASS

### Task 4: Implement paper joint cost and reward sharing

**Files:**
- Modify: `ch3/algorithms/rsdql_paper.py`
- Test: `tests/ch3/test_rsdql_paper.py`

**Step 1: Write the failing test**

Add assertions for:
- `C_com` decreases when interacting containers are colocated
- `V_usage` increases when load is more imbalanced
- better cost updates `MinCost` and improves reward

**Step 2: Run test to verify it fails**

Run: `pytest tests/ch3/test_rsdql_paper.py -v`
Expected: FAIL because cost calculation does not yet reflect the paper objective.

**Step 3: Write minimal implementation**

Implement the paper-style joint cost and reward update:
- `cost = beta * normalize(C_com) + (1 - beta) * normalize(V_usage)`
- first episode reward `0`
- invalid placement reward `-100`
- improved-cost reward update using `MinCost` and `REWARD`
- identical shared reward written to each transition in the episode

**Step 4: Run test to verify it passes**

Run: `pytest tests/ch3/test_rsdql_paper.py -v`
Expected: PASS

### Task 5: Integrate training/evaluation entrypoints

**Files:**
- Create: `ch3/train/rsdql_paper.py`
- Modify: `ch3/eval/evaluator.py`
- Modify: `ch3/eval/cli.py`

**Step 1: Write the failing test**

Use the integration tests to require:
- `python -m ch3.train.rsdql_paper` returns JSON summary with checkpoint paths
- `python -m ch3.eval.cli --algorithms rsdql_paper --model-path ...` evaluates a trained checkpoint

**Step 2: Run test to verify it fails**

Run: `pytest tests/integration/test_ch3_tsgatdql.py tests/integration/test_ch3_eval_cli.py -v`
Expected: FAIL because the new CLI entrypoint and evaluator branch do not exist.

**Step 3: Write minimal implementation**

Implement:
- runtime preflight reuse
- multi-seed training loop with warmup
- standard logging with `train_seed`, `seed_count`, `warmup_active`
- evaluator support for `rsdql_paper`

**Step 4: Run test to verify it passes**

Run the same pytest command.
Expected: PASS

### Task 6: Verify full regression and smoke behavior

**Files:**
- Test: `tests/ch3/test_rsdql_paper.py`
- Test: `tests/ch3/test_evaluator.py`
- Test: `tests/integration/test_ch3_eval_cli.py`
- Test: `tests/integration/test_ch3_tsgatdql.py`

**Step 1: Run targeted tests**

Run: `pytest tests/ch3/test_rsdql_paper.py tests/ch3/test_evaluator.py tests/integration/test_ch3_eval_cli.py tests/integration/test_ch3_tsgatdql.py -q`
Expected: PASS

**Step 2: Run broader regression**

Run: `pytest -q`
Expected: PASS

**Step 3: Run training smoke**

Run: `python -m ch3.train.rsdql_paper --episodes 2 --train-seeds 42 43 --eval-seeds 142 --num-edge-servers 8 --num-users 12 --num-services 4`
Expected: JSON summary with checkpoint paths and warmup metadata.

**Step 4: Run evaluation smoke**

Run: `python -m ch3.eval.cli --algorithms rsdql_paper --model-path <checkpoint> --scene-seeds 142 143 --num-edge-servers 8 --num-users 12 --num-services 4`
Expected: JSON summary and generated `chapter3_summary.json/csv`.
