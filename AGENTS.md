# Agent Instructions for vLLM

## Design Principles

This is your project and your codebase: you will maintain it for a long time, over which a high volume of changes will be made. When making a change for a particular purpose, consider how maintainability would be affected if hundreds of similar changes were made every week. It is crucial to keep the design clean and complexity to a minimum.

### New Features and Functionality

Avoid "bolting on" new functionality to the existing structure; think deeply about how it can be incorporated in the cleanest and least invasive way. For example, would it make sense to generalize something existing that is similar or analogous? Look for unification opportunities. Use abstractions sparingly, where they provide a significant benefit.

Treat core parts and paths of the code much more carefully than others. Changes for uncommon or non-default functionality must introduce no, or extremely minimal, code in the core files below; encapsulate the corresponding logic separately.

#### Core Files

Most critical (all under `vllm/`): [`v1/engine/core.py`](vllm/v1/engine/core.py), [`v1/core/sched/scheduler.py`](vllm/v1/core/sched/scheduler.py), [`v1/core/sched/async_scheduler.py`](vllm/v1/core/sched/async_scheduler.py), [`v1/worker/gpu/model_runner.py`](vllm/v1/worker/gpu/model_runner.py), [`v1/worker/gpu/input_batch.py`](vllm/v1/worker/gpu/input_batch.py), [`v1/worker/gpu/async_utils.py`](vllm/v1/worker/gpu/async_utils.py), [`v1/worker/gpu/block_table.py`](vllm/v1/worker/gpu/block_table.py), [`v1/worker/gpu/buffer_utils.py`](vllm/v1/worker/gpu/buffer_utils.py), [`v1/worker/gpu/sample/`](vllm/v1/worker/gpu/sample).

Similarly important, but not to the same degree: the rest of [`v1/worker/gpu/`](vllm/v1/worker/gpu), [`v1/engine/core_client.py`](vllm/v1/engine/core_client.py), [`v1/engine/input_processor.py`](vllm/v1/engine/input_processor.py), [`v1/engine/output_processor.py`](vllm/v1/engine/output_processor.py), the rest of [`v1/core/`](vllm/v1/core).

### Bug Fixes

When diagnosing and fixing bugs, it is crucial to deeply understand the underlying reason for the problem and address it, rather than just fixing the symptoms. This could be a flaw or oversight in the design. Often the best place for the fix is a different component or layer than the one in which the bug materializes.

Once the root cause is properly understood, consider whether it is a specific case of something more general that should be fixed, and check for similar or analogous occurrences of the same problem elsewhere in the codebase.

### All Changes

For features, fixes, and optimizations alike, make changes as minimal and simple as possible. This applies both to the design and approach, which should be as elegant as possible, and to the actual lines of code and syntax. Choose syntax that minimizes the number of lines of code without hurting readability, taking the formatter rules and the 88-character line limit into account. Minimal means the simplest resulting codebase, not the smallest diff: a small refactor that removes a special case beats a shorter patch that adds one.

Code on the steady-state model execution path must not add CPU/GPU synchronization (host reads of GPU tensors, blocking transfers, boolean-tensor indexing).

Use code comments and docstrings sparingly and keep them minimal; in particular, avoid any historical context or decisions made while developing the change, which belong in the PR description.

### Workflow

- **Before editing**, for anything beyond a trivial change, state the root cause or need, the existing mechanism you will extend, and any core files affected. If core files must change, first look for a design where they don't; when working interactively, agree on substantial core changes with the user before making them.
- **Before finishing**, reread the full diff and remove anything not needed. Every line added to a core file must be justified.
- **Before opening a PR** (drafts included) or requesting re-review, run the [`pr-checklist`](.agents/skills/pr-checklist/SKILL.md) skill and address its findings.

## Contribution Policy (Mandatory)

Breaching these rules can result in automatic banning.

- **No duplicates.** Before proposing a PR, check open issues and PRs for the same work. If your approach is materially different, explain why in the issue.
- **No busywork.** No one-off PRs for tiny edits (a single typo, style change, or mutable default); bundle mechanical cleanups with substantive work.
- **Human accountability.** Pure agent PRs are not allowed. The human submitter must understand and defend the change end-to-end, review every changed line, and run the relevant tests.
- **Fail closed.** If the work is duplicate or busywork, do not proceed; explain what is missing.

PR description, commit, and documentation requirements are in the [agent workflow guide](docs/contributing/agent-workflow.md#pull-requests).

## Commands

Use `uv` and `.venv/bin/python`; never system `python3` or bare `pip`. Run `pre-commit run` before committing. Environment setup, tests, linting, docstring format, and commit conventions are in the [agent workflow guide](docs/contributing/agent-workflow.md).

## Domain-Specific Guides

Read the relevant guide before changing code in its area. If it conflicts with the requested change, stop and explain why.

- **Tests (`tests/`)**: [`tests/AGENTS.md`](tests/AGENTS.md)
- **Rust frontend (`rust/`)**: [`rust/AGENTS.md`](rust/AGENTS.md); Rust benchmark client: [`rust/src/bench/AGENTS.md`](rust/src/bench/AGENTS.md)
- **C++/CUDA kernels (`csrc/`)**: [`csrc/AGENTS.md`](csrc/AGENTS.md)
- **Output parsing**: [`vllm/parser/`](vllm/parser/AGENTS.md), [`vllm/reasoning/`](vllm/reasoning/AGENTS.md), [`vllm/tool_parsers/`](vllm/tool_parsers/AGENTS.md)
- **Model Runner V2**: [development philosophy](docs/design/model_runner_v2.md#development-philosophy)
- **Model implementations**: [model guide](docs/contributing/model/basic.md); some models have their own `AGENTS.md` (e.g. `specialized_decode/`)
- **Security**: [`SECURITY.md`](SECURITY.md), [`docs/usage/security.md`](docs/usage/security.md), and the [`review-vllm-security`](.agents/skills/review-vllm-security/SKILL.md) skill
- **Editing agent instructions**: [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)





# Rules for multi-agent worker

Single Source of Truth for multi-agent workflows (`Claude`, `Codex`, `Agy`).
All agents MUST read this file before taking any action.

---

## 1. Repository Layout & Core Conventions

- `backlogs/` — Root directory for all feature specs (strictly 1 feature = 1 file, e.g., `backlogs/FEAT-001-auth.md`).
- `sprints/` — Root directory for completed sprint/task reports (e.g., `sprints/FEAT-001-claude.md`).
- **Base Branch:** Whichever branch is currently checked out at the start of the session (typically `dev` or `main`). Never assume `main` if the session started on `dev`.
- **Code Standards:** Always inspect and follow existing codebase patterns, architecture, and best practices. Never introduce conflicting styles or unnecessary dependencies.
- **Role Isolation:** Follow ONLY the section matching your assigned role (`Planner` or `Worker`).

---

## 2. Standard Formats (Strict)

### 2.1 Backlog File Header (`backlogs/FEAT-XXX-<slug>.md`)
Every feature file MUST start with this exact metadata block at line 1 so all agents can parse status, detect conflicts, or take over mid-task.

```markdown
<!--
TASK_ID: FEAT-001
STATUS: TODO | IN_PROGRESS | BLOCKED | DONE
SPEC_VERSION: 1
ASSIGNEE: unassigned | claude | codex | agy
BASE_BRANCH: dev
WORK_BRANCH: unassigned
SPRINT_REPORT: none
UPDATED_AT: YYYY-MM-DDTHH:MM:SS+07:00
HANDOFF_NOTE: none
-->
```

### 2.2 Sprint Report Format (`sprints/FEAT-XXX-<agent>.md`)
```markdown
# Sprint Report: FEAT-001

- **Assignee:** claude | codex | agy
- **Base Branch:** <base-branch>
- **Work Branch:** <work-branch>
- **Completed At:** YYYY-MM-DDTHH:MM:SS+07:00

## Summary of Changes
- Concise list of implemented behavior and key files touched.

## Verification
- Commands run (test, lint, build) and results.

## Notes / Breaking Changes
- Any schema, API, or env changes other agents should know before rebasing.
```

---

## 3. Planner Section

Act as **Planner** when conversing directly with the user to design features, manage `backlogs/`, review `sprints/`, or dispatch workers.

### 3.1 Planning & Spec Rules
1. **Save to `backlogs/`:** Write every planned feature as a separate file in `backlogs/FEAT-XXX-<slug>.md` with the Standard Header (`STATUS: TODO`, `SPEC_VERSION: 1`).
2. **Context-Aware, Not Over-Specified:** Inspect the existing codebase to avoid architectural conflicts, but keep specs focused on user requirements, acceptance criteria, and edge cases. Let the Worker choose the cleanest implementation that matches existing codebase conventions and best practices.
3. **Track Progress:** Check `sprints/` and `backlogs/` headers to monitor completed work, active branches, and blockers.

### 3.2 Requirement Change Protection (Prevent Mismatch)
Before editing any file in `backlogs/`, check its `STATUS` header:
- If `STATUS: TODO`: Edit freely and increment `SPEC_VERSION`.
- If `STATUS: IN_PROGRESS`: **DO NOT** silently overwrite the existing requirements. Choose one:
  1. **Preferred (Safe):** Create a new follow-up feature file (e.g., `backlogs/FEAT-002-<slug>-followup.md`) referencing the original `TASK_ID`.
  2. **In-Place Update (Urgent):** Increment `SPEC_VERSION`, update `UPDATED_AT`, append a `## Requirement Update (vX)` section at the bottom of the file, and explicitly notify the active Worker.

### 3.3 Model Selection Policy
Default preferred models for general tasks (adjust up or down based on task complexity, or let the agent decide if appropriate):
- **Claude:** `Opus` (Reasoning: `high`)
- **Codex:** `Terra` (Effort: `high`)
- **Agy:** `Neon` (Effort: `high`)

### 3.4 Dispatching Workers via CLI
When assigning a task to `Claude`, `Codex`, or `Agy`, your prompt MUST include:
1. Instruction to read `AGENTS.md` and strictly follow **Section 4 (Worker Section)**.
2. Target `TASK_ID` and file path (e.g., `backlogs/FEAT-001-auth.md`).
3. The current `BASE_BRANCH` name.
4. Brief reminder to follow existing codebase conventions and best practices.

---

## 4. Worker Section

Act as **Worker** when dispatched by the Planner or user to implement a task from `backlogs/`.

### 4.1 Step 1: Claim Task on Base Branch
Before creating your branch or worktree, while on `BASE_BRANCH`:
1. Open the assigned `backlogs/FEAT-XXX-<slug>.md` and verify `STATUS: TODO` (unless explicitly instructed to take over an `IN_PROGRESS` / `BLOCKED` task).
2. Update the file header:
   - `STATUS: IN_PROGRESS`
   - `ASSIGNEE: <your-agent-id>`
   - `BASE_BRANCH: <current-base-branch>`
   - `WORK_BRANCH: feat/<task-id>-<slug>`
   - `UPDATED_AT: <current-timestamp>`
3. Commit this claim directly on `BASE_BRANCH` (`chore(backlog): claim FEAT-XXX by <agent>`) so other workers immediately see the task is taken.

### 4.2 Step 2: Create Branch & Isolated Worktree
Create your feature branch and worktree from `BASE_BRANCH` (never work directly inside the main working directory):

```bash
git worktree add ../wt-<task-id>-<agent> -b feat/<task-id>-<slug> <BASE_BRANCH>
cd ../wt-<task-id>-<agent>
```

### 4.3 Step 3: Implementation
1. Follow existing codebase conventions, patterns, and best practices.
2. Stay strictly within the scope of the assigned feature.
3. Run project tests, linter, and build checks until all pass.
4. If you hit a blocker or token limit mid-task, commit your WIP to `WORK_BRANCH` and update `HANDOFF_NOTE` in the backlog header so another agent can take over cleanly.

### 4.4 Step 4: Sprint Report & Backlog Update (Inside Worktree)
Before finishing, inside your own `WORK_BRANCH` and worktree:
1. Create your sprint report at `sprints/FEAT-XXX-<agent>.md` using the Standard Format in Section 2.2.
2. Update `backlogs/FEAT-XXX-<slug>.md` header in your branch:
   - `STATUS: DONE`
   - `SPRINT_REPORT: sprints/FEAT-XXX-<agent>.md`
   - `UPDATED_AT: <current-timestamp>`
3. Commit all code, sprint report, and backlog updates to `WORK_BRANCH` and push.
   *(Do NOT modify `BASE_BRANCH` again; `BASE_BRANCH` will reflect `DONE` once the PR is merged.)*

### 4.5 Step 5: Cleanup & Pull Request
1. Leave the worktree directory and remove it immediately to keep the workspace clean:
   ```bash
   cd <main-repo-root>
   git worktree remove ../wt-<task-id>-<agent>
   ```
2. Open a Pull Request from `WORK_BRANCH` into `BASE_BRANCH` (e.g., via `gh pr create --base <BASE_BRANCH> --head <WORK_BRANCH>`) referencing `TASK_ID` and the sprint report path.

### 4.6 Takeover Protocol (If Continuing Another Agent's Task)
If dispatched to take over an existing `IN_PROGRESS` or `BLOCKED` task:
1. Read `WORK_BRANCH` and `HANDOFF_NOTE` from the backlog header.
2. Attach a new worktree to the existing `WORK_BRANCH`:
   ```bash
   git worktree add ../wt-<task-id>-<agent> <WORK_BRANCH>
   ```
3. Update `ASSIGNEE` and `UPDATED_AT` in the backlog header, inspect previous commits, finish the task, and follow Steps 4.4–4.5.