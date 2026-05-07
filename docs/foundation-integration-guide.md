# Foundation Integration Guide

## Purpose

This document explains how new chapter code should integrate with the current
`foundation/` layer in this repository.

It is written for Chapter 4 work, but the same rules apply to any later chapter.
The goal is to reuse the existing simulation pipeline instead of creating a
parallel runtime stack.

## Current Repository Flow

The repository is organized as a core-first monorepo:

- `foundation/` contains shared simulation infrastructure
- `ch3/`, `ch4/`, `ch5/` contain chapter-local research logic
- `tests/` validates both foundation behavior and package boundaries

The expected day-to-day usage flow is:

```powershell
python -m pip install -e .[dev]
pytest
python -m foundation.smoke
python -m ch3.train.smoke
```

`foundation/` is the stable base. New chapter code should plug into it instead
of replacing it.

## Dependency Boundary

The import boundary is strict:

- `foundation/` must not import `ch3`, `ch4`, or `ch5`
- chapter packages may import `foundation`
- chapter packages must not import each other

For Chapter 4 this means:

- migration policy code belongs in `ch4/`
- scaling policy code belongs in `ch4/`
- experiment configs, train entrypoints, evaluation entrypoints, and reports all
  belong in `ch4/`
- only chapter-agnostic runtime helpers may be added to `foundation/`

If a change is named after a chapter concept and is only useful for one chapter,
it should stay out of `foundation/`.

## Foundation Interfaces You Reuse

Chapter code should be built on the existing flow:

1. Define experiment parameters in a chapter config object.
2. Convert the chapter config into `foundation.contracts.scenes.SceneSpec`.
3. Build a deterministic scene with `foundation.scenes.builder.SceneBuilder`.
4. Run the episode with `foundation.simulator.runner.SimulationRunner`.
5. Add chapter-specific evaluation and reporting outside `foundation/`.

The main reusable interfaces are:

- `SceneSpec`: shared description of dataset path, seed, workload, mobility, and
  episode settings
- `SceneBuilder`: deterministic conversion from `SceneSpec` to a built scene
- `DeploymentPlan`: initial service-to-node placement plan
- `PlacementHook.plan(scene)`: creates the initial deployment
- `RuntimeControlHook.on_tick(context)`: applies runtime control during an
  episode
- `PostEpisodeHook.on_episode_end(context, metrics)`: collects chapter-specific
  outputs after an episode
- `RuntimeMetrics.diagnostics`: carries chapter-specific metrics without
  replacing the base metrics object

The current runner is already shaped for this workflow:

- initial placement happens once before the episode starts
- runtime control can run on each tick
- post-episode analysis can observe the raw runtime state and metrics

That means Chapter 4 should extend the existing execution path, not fork it.

## Use Chapter 3 as the Reference Pattern

Chapter 3 already shows the intended repository pattern:

- `ch3/configs/` adapts chapter parameters into `SceneSpec`
- `ch3/algorithms/` holds placement logic
- `ch3/train/` assembles config, scene builder, algorithm, and runner
- `ch3/eval/` runs repeated episodes and writes summaries
- `ch3/reports/` formats output files

When adding Chapter 4, keep the same shape:

- `ch4/configs/`: scenario and experiment configuration
- `ch4/algorithms/`: initial placement and runtime control logic
- `ch4/train/`: experiment entrypoints
- `ch4/eval/`: batch evaluation entrypoints
- `ch4/reports/`: chapter-local summary generation

This keeps all chapter code discoverable and avoids pushing paper-specific logic
into `foundation/`.

## Recommended Chapter 4 Integration Strategy

Chapter 4 should be integrated as a unified runtime-control chapter.

The recommended mapping is:

- old scene-generation logic -> `SceneSpec` plus `SceneBuilder`
- old initial deployment logic -> `PlacementHook.plan`
- old migration decision loop -> `RuntimeControlHook.on_tick`
- old scaling decision loop -> `RuntimeControlHook.on_tick`
- old per-episode summary logic -> `PostEpisodeHook.on_episode_end`
- old result files -> `results/ch4/` or a dedicated Chapter 4 model directory

The important design choice is that migration and scaling should share one
runtime control path. Inside Chapter 4 you can still support:

- migration only
- scaling only
- joint migration and scaling

But those modes should all run through the same `SimulationRunner`.

## What Belongs in Foundation

Only add code to `foundation/` when it is generic and reusable by multiple
chapters.

Good examples:

- helper methods for safe container movement between nodes
- helper methods for adding or removing container instances
- generic accounting hooks for runtime events
- generic diagnostics fields for runtime metrics

Bad examples:

- a class named after Chapter 4
- a migration policy tied to one paper section
- a scaling rule that depends on Chapter 4 objective names
- chapter-local output formatting

If you are unsure, ask whether the code would still make sense in Chapter 5. If
the answer is no, it probably belongs in `ch4/`.

## Minimal Chapter Integration Checklist

Before writing any new chapter code, confirm the following:

1. The chapter config can fully describe the scene through `SceneSpec`.
2. Initial placement can be expressed as a `DeploymentPlan`.
3. Runtime decisions can be expressed through `RuntimeControlHook`.
4. Extra chapter metrics can be written into `RuntimeMetrics.diagnostics`.
5. Report generation stays inside the chapter package.
6. The chapter does not import another chapter package.

If one of these points does not hold, first adjust the shared interface in a
chapter-agnostic way instead of creating a parallel execution path.

## Validation After Integration

After future Chapter 4 code is added, validate integration with:

```powershell
pytest
python -m foundation.smoke
python -m ch3.train.smoke
```

Then add Chapter 4 specific smoke and evaluation commands using the same style
as Chapter 3.

## Summary

The rule for this repository is simple:

- `foundation/` owns the reusable simulation runtime
- chapter packages adapt research logic to foundation contracts
- Chapter 4 should integrate by reusing `SceneSpec`, `SceneBuilder`,
  `SimulationRunner`, placement hooks, runtime control hooks, and diagnostics
- do not create a second runtime stack for migration and scaling

If Chapter 4 follows that rule, it will stay compatible with the current
architecture and the existing import-boundary tests.
