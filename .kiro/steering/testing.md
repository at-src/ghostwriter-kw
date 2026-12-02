---
inclusion: fileMatch
fileMatchPattern: ["tests/**", "pyproject.toml"]
---

# Testing

## Tools and commands

- pytest and Hypothesis, run through the project environment: `.venv/Scripts/python -m pytest` (Windows) or `.venv/bin/python -m pytest`.
- Unit tests in `tests/unit/`, mirroring the package. Property tests in `tests/properties/`.

## When tests run

- Per sub-task: only the basic tests for the new code, and only those are run.
- At the end of a top-level task: one test pass over the whole task, then the full suite, a round of fixes, and the full suite again. A top-level task is complete when the full suite passes.
- Trivial steps are checked trivially (an import, `pip list`, a version check), never with a dedicated test file.

## How much to test

- Size tests to the risk. Prefer one table-driven test over many near-identical ones. Do not test the same behaviour twice because two sub-tasks touch it.
- Property tests are kept for properties where a real defect is likely or costly. The list lives in the spec's `design.md`, and each property test names its design property.
- Property tests run 3 Hypothesis examples by default (the `fast` profile in `tests/conftest.py`) and 100 with `GHOSTWRITER_FULL_TESTS=1` (the `full` profile). A property test sets no `max_examples` of its own.

## Models and hardware

- Unit tests never load real model weights. The lip-reading model, the speech model and the cleanup LLM are replaced by fakes behind the same interfaces.
- Tests that load real weights or need a GPU are marked `gpu` and are skipped when no GPU or weights are present.
- Tests that need a camera or microphone use recorded fixture frames and audio, never live devices.

## Traceability

- Each property test is named after its design property and carries a comment linking it to the spec, for example `# ghostwriter Property 3: <property name>`.
- Each test states the requirement it validates in its docstring.

## Rules

- **No network.** Model downloads and any remote service are faked.
- **No real secrets** in tests or fixtures.
- **Bug fixes start with a failing test** that reproduces the bug.
- A test that fails is fixed by fixing the code, unless the test itself is wrong; in that case explain why before changing it.
- Fixtures are small, synthetic and committed under `tests/fixtures/`. They never contain video or audio of real people other than clips the user has recorded of themselves and agreed to commit.
