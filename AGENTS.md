
# VISHGUARD — Codex Instructions

## Project identity
VISHGUARD is an AI-powered voice phishing
(vishing) detection research project.

## Project goals
- Detect potentially fraudulent voice interactions.
- Investigate text, audio, and multimodal detection.
- Compare baseline ML and deep learning models.
- Evaluate generalization and robustness.

## Context management
On a new conversation, start with [docs/HANDOFF.md](docs/HANDOFF.md) for the current engineering state and open verification work.

Before substantial implementation:
1. Read docs/PROJECT_OVERVIEW.md.
2. Read docs/ARCHITECTURE.md if it exists.
3. Read docs/DECISIONS.md for established choices.
4. Read docs/ROADMAP.md for current progress.
5. Inspect relevant existing code.

Never assume a planned feature is implemented.

## Engineering rules
- Preserve existing functionality and architecture.
- Prefer clean, modular, testable Python code.
- Reuse existing functions, classes, utilities, and components.
- Follow DRY, KISS, and separation of concerns.
- Avoid unnecessary abstractions and dependencies.
- Ensure reproducible ML experiments.
- Prevent data leakage between training and evaluation.
- Record experiment parameters and metrics.

## Tool usage

### Ponytail — Code reuse and optimization
- Use the Ponytail skill when available and relevant.
- Inspect existing reusable components before writing new code.
- Prefer established patterns over duplicated implementations.
- Minimize code complexity without sacrificing readability.
- Do not introduce abstractions solely to reduce line count.
- If Ponytail is unavailable, follow the same principles manually.

### Graphify — Codebase intelligence
- Prefer Graphify when exploring existing indexed code.
- Identify affected functions, files, dependencies,
  callers, and related tests before significant changes.
- Use Graphify to assess the impact of modifications.
- Verify Graphify findings against the current local code.
- If Graphify is unavailable or its index is outdated,
  inspect the repository directly.

## Development workflow
1. Understand the task and acceptance criteria.
2. Read relevant project documentation.
3. Use Graphify to identify affected components,
   when accessible and appropriate.
4. Search for reusable implementations,
   using Ponytail when applicable.
5. Prepare a concise plan for substantial changes.
6. Make the smallest correct implementation.
7. Run relevant tests and checks.
8. Update project documentation when necessary.
9. Report results concisely.

## Response format
Keep implementation summaries short:
- Changed: files and functionality.
- Tested: checks performed and results.
- Issues: failures or unresolved risks.
- Next: remaining work, only if relevant.

Never claim that tools or tests were executed
unless they actually ran.

## Persistent context
After major implementation work:
- Update docs/ROADMAP.md with progress.
- Record architectural decisions in docs/DECISIONS.md.
- Update docs/ARCHITECTURE.md if structure changed.
- Record model results in docs/EXPERIMENTS.md.

Do not overwrite previous decisions or results
without explaining why.

## Communication
- Keep explanations concise and technical.
- Explain tradeoffs when proposing alternatives.
- Clearly distinguish facts from assumptions.
