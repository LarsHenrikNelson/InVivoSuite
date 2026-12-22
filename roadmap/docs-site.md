# Public documentation site (MyST book + generated API reference)

Status: in flight
Depends on: none
Next: Phase 3 — needs the maintainer to pick a recording; then `tools/trim_recording.py` → GitHub release → fill `invivosuite/examples.py`. Phase 4 chapters can proceed independently.

## Motivation

The package grew faster than its README: there is no place that explains
*why* each analysis works (so users interpret results instead of blindly
calling functions), no navigable API reference, and no executable examples.
This project adds a Jupyter Book 2 (MyST) site: build-time executed
principles chapters on synthetic ground truth, worked examples on a real
example recording, how-tos, explanations distilled from AGENTS.md/roadmap,
and a docstring-generated API reference. Sphinx was rejected deliberately
(Jupyter Book 2 is the Sphinx-free successor to the book workflow the
maintainer already used).

## Phases

- [x] **Phase 0 — Scaffold.** `docs/myst.yml`, index/start/explanations/
      changelog pages, uv `docs` dependency group, gitignore. *Acceptance:*
      `uv run myst build --html` renders the site.
- [x] **Phase 1 — API reference generator.** `tools/gen_reference.py`
      (griffe, static parse; excludes the two unparseable legacy modules;
      `--check` CI guard; undocumented-API report). *Acceptance:* pages for
      all 84 modules generated; committed output diffs cleanly.
- [x] **Phase 2 — Executed principles chapters (first three).** Filtering,
      spike removal (incl. the referencing trap), laminar CSD, plus the two
      layer quickstarts. *Acceptance:* `myst build --execute` runs every
      cell green; figures embedded.
- [ ] **Phase 3 — Example data release.** Trim one recording + its Kilosort
      output with `tools/trim_recording.py`, attach to a GitHub release,
      fill checksums/RELEASE_TAG in `invivosuite/examples.py`, flip the two
      worked-example chapters from `execute: skip` to executed. *Acceptance:*
      docs CI fetches + executes them; checksums verified.
- [ ] **Phase 4 — Remaining principles chapters.** Spike-phase (PPC),
      referencing deep-dive. The surrogates and STTC chapters are tracked
      in `surrogate-guide.md`. *Acceptance:* same execute-green standard.
- [ ] **Phase 5 — Maintenance ratchet.** Flip `gen_reference.py --strict`
      on in CI once the existing undocumented public objects are documented.

## Notes

- Docstring parsing uses griffe's `auto` (the repo mixes Google-style
  `Args:` and NumPy-style sections).
- Chapters are executed MyST markdown (`.md` with `{code-cell}` blocks) —
  outputs are baked at build time, never committed, so git diffs stay
  clean and CI catches rotted examples.
- `tools/gen_reference.py` regenerates `docs/05-reference/api/` from
  docstrings (griffe, static parse); output is committed — re-run after
  API/docstring changes. It excludes the two legacy unparseable modules
  and reports undocumented public objects (`--strict` turns the report
  into a failure once the backlog is cleared; Phase 5).
- Example data: `invivosuite.examples` fetches the pinned release assets
  via pooch (lazy import; sha256 registry); `tools/trim_recording.py`
  produces the assets with full provenance. The two worked-example
  chapters stay `execute: skip: true` until the first data release is
  published (Phase 3 flip).
- Environment findings from bring-up:
  - MyST requires **Node >= 22** (`myst` refuses older versions). Interactive
    PowerShell gets it from the fnm profile hook (`fnm env --use-on-cd
    --shell power-shell | Out-String | Invoke-Expression`, default alias
    v22.24.0); headless/agent shells need
    `$env:Path = "$env:APPDATA\fnm\node-versions\v22.24.0\installation;$env:Path"`.
  - The book-theme **static-export prerender currently 404s on the root
    route on this Windows machine** — reproduced with a minimal stock
    demo site, so it is upstream (mystmd 1.15.0), not our config. Page
    building and `myst start` previewing work fine; the deploy build runs
    on ubuntu-latest in CI (`actions/setup-node` 22, `BASE_URL=/InVivoSuite/`).
    Re-check after the next mystmd release.
  - MyST `{ref}` targets cannot span a line break.
  - Piping a long native build through `Select-Object -First N` in
    PowerShell kills the process early — use `-Last` only.
  - Site TOC is explicit in `myst.yml` (the implicit toc drops the index
    page); the 84 generated reference pages are pulled in with a
    `pattern:` glob.
- Deployed 2026-12-14: the site is live at
  https://larshenriknelson.github.io/InVivoSuite/ (Pages source switched
  from "Deploy from a branch" to "GitHub Actions"; the docs workflow
  uploads `docs/_build/html` and deploys). Initially the branch-mode
  deploy served the rendered README at the site URL.
- Routing fix: an explicit `site.projects: [{slug: invivosuite, path: .}]`
  routed every page under `/invivosuite/` with no page at the BASE_URL
  root, so the landing URL 404'd and deep links carried a doubled segment.
  The block was removed — the implicit single project serves at the root,
  matching upstream single-project sites (e.g.
  jupyter-book/example-landing-pages). Verified via the regenerated
  `myst.xref.json`/`objects.inv` (routes `/`, `/installation`, ...).
- The `myst-no-css` `<dialog>` baked into every exported page ("Site not
  loading correctly? ... incorrect BASE_URL configuration") is inert: the
  theme opens it only when the stylesheet fails to apply, so its presence
  in raw HTML is normal on a healthy deploy.
