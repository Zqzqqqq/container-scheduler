# Architecture

## Goal

This repository separates shared simulation infrastructure from chapter-specific research code.

## Layers

### Foundation

`foundation/` owns:

- dataset loading
- deterministic scene construction
- shared entities
- topology generation
- simulation lifecycle
- metrics contracts
- objective helpers
- seed propagation utilities

### Chapters

`ch3/`, `ch4/`, and `ch5/` own:

- chapter-local configs
- chapter-local algorithms
- chapter-local train and evaluation entrypoints
- report generation specific to the chapter

## Dependency Rule

- `foundation/` must not import from `ch3/`, `ch4/`, or `ch5/`
- chapter packages may import from `foundation/`
- chapter packages must not import each other

## Determinism

Static scene generation is controlled by `SceneSpec.seed`.
The same `SceneSpec` and seed must always produce the same scene fingerprint.
