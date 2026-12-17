# Roadmap task template

Copy this file for a new project and add a row to `ROADMAP.md`. One project
per file; keep the file self-contained so any phase can be handed to an AI
coding agent without context from the others. Each phase must end green on
`uv run pytest -q`, `uv run ruff check .` and `uv run ty check`.

# <Project title>

Status: in flight | user-run | done | unscheduled
Depends on: <project file or none>
Next: <the single next concrete step, or "—" when done>

## Motivation

Why this exists, what breaks without it, and the intended end state.

## Phases

- [ ] **Phase 0 — Name.** What is done. *Acceptance:* objective, runnable
      check (name the test file / command).
- [ ] **Phase 1 — Name.** ...

## Notes

Decisions made along the way, benchmarks, links. Keep this section short;
history lives in git. Delete notes that a later change made obsolete rather
than appending "superseded" notes.
