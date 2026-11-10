# VISHGUARD Governance Documentation Design

**Date:** 2026-11-10
**Status:** Approved for planning
**Scope:** Project documentation only

## 1. Purpose

Create the missing governance documents needed to establish a reliable
baseline for VISHGUARD development without presenting planned models or
experiments as implemented work.

The documentation must distinguish:

- verified repository state;
- approved project policies;
- proposed future work;
- open decisions and unverified dataset claims.

## 2. Files

### `docs/ROADMAP.md`

Maintain the prioritized development sequence.

It will contain:

- the repository baseline as of 2026-11-10;
- status definitions;
- P0 through P3 work items;
- rationale, dependencies, affected areas, and verification criteria;
- a short progress log that is appended to rather than rewritten.

No speculative sprint dates or completion claims will be copied from the
research blueprint.

### `docs/DECISIONS.md`

Maintain an append-only architectural decision log.

It will contain:

- a decision-record template;
- accepted decisions already supported by project documentation;
- proposed or unresolved choices clearly marked as open;
- consequences and evidence for every accepted decision.

Initial accepted decisions will be limited to the Python-oriented research
direction, independent text/audio/multimodal evaluation, DVC-based large-data
versioning, baseline-first development, leakage prevention, and reproducible
experiment records. Specific libraries and model architectures will remain
open until evaluated.

### `docs/EXPERIMENTS.md`

Maintain the authoritative experiment index.

It will contain:

- a statement that no repository-backed model results currently exist;
- a required experiment-record template;
- required provenance fields for Git revision, DVC hash, split revision,
  environment, seed, parameters, metrics, and artifacts;
- rules preventing test-set tuning and undocumented result replacement.

No dataset statistics or model metrics will be entered as experimental
results without reproducible evidence.

### Existing documentation

Make minimal consistency changes to:

- `docs/PROJECT_OVERVIEW.md` to link the governance documents and state where
  progress, decisions, and results are recorded;
- `docs/ARCHITECTURE.md` to distinguish the current repository baseline from
  the target architecture and link accepted decisions;
- `README.md` only if a concise documentation index is needed.

The existing research blueprint remains a proposal. It will not be silently
treated as an accepted implementation plan.

## 3. Information Model

The documents have separate responsibilities:

```text
PROJECT_OVERVIEW.md  -> project purpose and research objectives
ARCHITECTURE.md      -> current and target system structure
DECISIONS.md         -> why binding choices were made
ROADMAP.md           -> what should happen next and current progress
EXPERIMENTS.md       -> what was run and what evidence it produced
RESEARCH_BLUEPRINT.md-> detailed research proposal, not implementation proof
```

Repeated dataset facts should point to a future canonical dataset manifest
rather than being copied into additional files.

## 4. Editing Rules

- Preserve existing historical text unless a small clarification is required.
- Mark facts, proposals, and open questions explicitly.
- Do not fabricate dataset validation, model results, or completed work.
- Use repository-relative paths and stable identifiers for cross-references.
- Keep entries concise enough to remain maintainable by the project team.
- Record future changes by appending progress, decision, and experiment
  entries instead of overwriting prior evidence.

## 5. Verification

Documentation work is complete when:

1. All three missing files exist and have distinct responsibilities.
2. Every claimed current capability is supported by a repository file.
3. Planned files and technologies are clearly labeled as planned.
4. There are no fabricated experiment records or metrics.
5. Cross-references resolve to existing documentation paths.
6. Markdown and whitespace checks pass.
7. `git diff` contains documentation changes only.

## 6. Non-Goals

- Inspecting or modifying dataset contents.
- Changing DVC configuration or downloading data.
- Selecting the final ML, audio, tracking, or deployment stack.
- Implementing source code, tests, models, training, or inference.
- Reproducing the empirical claims in `RESEARCH_BLUEPRINT.md` during this
  documentation task.
