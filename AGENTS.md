# Working principles for this repository

Read this before any task. It records the owner's standing preferences so they do not have to be repeated.

## What we are building

A framework for validated, event-sourced agent state: models propose changes, a deterministic kernel validates and applies them, and every change is logged and replayable. The aim is something people can adopt and find useful. A paper and a maintained Python library are later outcomes. They should inform decisions (for example the choice of Python) but must never drive them.

## Philosophy (decided; do not re-argue)

- Usefulness is a direction, not a checklist. Do not demand a strict definition of it.
- Build and iterate first. Do not spend effort on packaging, docs sites, release process or paper framing until the owner says there is evidence it is worth it.
- Pareto, not one metric. There is no single primary goal. Configurations (profiles) sit at different points on a front of task success, token and step cost, latency, reliability and auditability. Different sub-agents may run at different points at once.
- Modular: a small fixed kernel plus swappable policies. A policy exists only if it moves a named axis and has a planned measurement.
- Hybrid authorship: the framework does what can be done deterministically, and the model does what needs judgment.
- Type safety is a core reason for this project: a model must not be able to waste steps on wrong types. Enforce types at runtime, not only in annotations.
- Python is the implementation language. The TypeScript in `state/` is a reference only.
- The design is mutable. Existing code and docs are a starting point, not a constraint. When evidence contradicts the design, change the design and record the change and its reason.
- The ambition goes beyond polishing the current implementation. The aim is a design that can compete with the best current state systems, so conceptual soundness matters as much as working code.
- Keep the direction in view. While implementing, check that the work still serves the stated intent, and say so when it does not.

## Working rules

Efficiency
- Every check has a stated reason and a budget (tool calls or scope). Cover each guarantee once; never repeat the same check. At the budget, stop and report what is unchecked.
- Read only the files the task names. Do not explore the whole repository.

Code quality
- No unnecessary files. Add a file only when the task lists it or you justify it in `notes/QUESTIONS.md`.
- No dead code, commented-out code, unused parameters, print statements or bare TODOs.
- No duplicate logic. Grep for an existing helper before adding one.
- Imports flow one way, with no cycles. Functions stay under about 40 lines and modules under about 400. Split along module boundaries, or log why not.
- Full type annotations. Short docstrings that state the guarantee, not what the code does.
- Tests parametrize instead of copy-pasting and share fixtures. Each test guards a stated guarantee.
- Do not modify existing files unless the task says to.

Ambiguity
- When the spec is silent or unclear, pick the simplest option, record the question and your choice in `notes/QUESTIONS.md`, and continue. Do not stall and do not over-engineer.

Communication
- Be brief. Give real opinions, and disagree with reasons when something looks wrong. Do not agree just to agree. Do not re-raise settled decisions.
- Handoff notes (`AUDIT.md`, `STATUS.md`, `QUESTIONS.md`) go in `notes/`, which is git-ignored, never in the package.
