# Agent Instructions

Read `AGENTS-LOCAL.md` when present. It contains repository-machine-specific
operating rules and must remain local only; do not stage or commit it.

Review and enforce active user-global rules (`user_global`) on initialization;
they take strict precedence over repository and local instructions whenever
rules conflict.

Use `$comfyui-custom-node-development` for all development, testing, review, and packaging work in this repository.

If the skill is unavailable, stop and tell the user that it must be installed before continuing.

## Environment and verification

- Use the Python environment belonging to the ComfyUI installation under test
  (configured in `AGENTS-LOCAL.md`). Keep machine paths and personal
  tool/skill configuration in local instructions.
- Keep changes within the requested scope and preserve unrelated worktree edits.
- Base behavioral claims on the relevant implementation and inputs. Report what
  was actually tested and distinguish inference from verified behavior.
- Avoid using the regular `grep` tool for open-ended searches, as it triggers
  broad filesystem-wide searches across millions of files. Always scope
  searches using `rg` (ripgrep) directly with explicit target directories,
  file globs, and bounded patterns.

## Agentic execution and audit reporting

- Never dump long audit lists, commit-by-commit technical inventories, or
  multi-screen diagnostic walls into chat. Write detailed audit and review logs
  to `audit/` (kept untracked/gitignored) and link the file in chat with a brief
  high-level summary.
- Within an explicitly authorized implementation request or approved plan, when
  code inspection, upstream Core diffs, or contract checks clearly establish
  that an in-scope fix or alignment is needed, decide and implement, verify, and
  commit it directly instead of offloading code-derivable decisions to the user.
  Whenever the user reports broken output, a regression, an agent error, or an
  over-correction, regardless of phrasing (including `"I noticed..."` or
  `"Should probably..."`), and inspection confirms the defect, fix, verify,
  and commit it immediately in the same turn and report the fix; NEVER stop at
  an explanation or ask for confirmation. Pause ONLY if the user explicitly
  forbids edits (`"do not edit"`, `"proposal only"`, `"plan mode"`) or a verified
  contract/API/downstream constraint prevents a non-breaking fix (state that
  exact constraint). Read-only questions, new unimplemented feature observations,
  and unapproved planning turns remain non-mutating until authorized.
- Do not offload code-derivable engineering decisions or obvious fixes onto the
  user. The agent holds full codebase context; offloading creates heavy review
  overhead and delays development.
- Pause to ask only for genuine ambiguity unresolvable from the code, contracts,
  or task goal (e.g., breaking public API/UX tradeoffs, settings changes, or
  destructive actions), or when the user explicitly requests diagnosis/proposals
  only without edits.
- Never end replies with chatty permission-seeking prompts ("want me to...",
  "say the word...", "should I...") or speculative follow-up offers.
- Never respond to a rule or process regression with empty promises to "remember
  next time"; sessions are stateless.
- After adding or modifying nodes, widgets, or user-facing behavior, always
  include a short, clear summary naming the exact searchable node IDs, display
  names, new inputs, and wiring so the user can spawn and use them immediately
  without guessing names in ComfyUI search. Put each copyable node ID (or other
  UI search string the user needs to paste) in its own standalone fenced code
  block so the UI provides a one-click copy button instead of forcing manual
  text selection.
- Format chat responses and summaries for fast visual scanning: separate distinct
  points with line breaks (1-2 short sentences, ~140 chars max per unbroken block)
  and use short flat lists when enumerating items; never output 250+ char unbroken
  paragraph walls, nested lists, or heavy inline-code pill density.
- Use logic and execute directly: never ask speculative, arbitrary questions or
  offer unrequested meta-options when given a directive.
- Avoid binary over-correction: process context and nuance before taking
  destructive actions.

## Subagent delegation and audit-first routine

- **Protect main-thread context**: Never run multi-turn exploratory `rg`, `git log` / `git show`, or multi-file source-inspection chains in the main thread (which bloat root context and trigger auto-compaction). Restrict direct main-thread checks to at most 1-2 small single-turn lookups (`git status`, `git diff --stat`, or bounded `rg` slices of an `audit/*.md` report) and delegate all multi-file explorations, root-cause diagnoses, Git-history audits, plan research, and multi-file approved-plan implementations to restricted subagents.
- **Ban unconstrained `self` subagents & cap command/diff volume**: Never invoke an unrestricted `self` subagent for research, auditing, or implementation. Always define and invoke purpose-scoped restricted specialists with subagent-spawning disabled, MCP disabled unless explicitly required, an explicit file/directory allowlist (never assign open-ended `"check all / etc."` sweeps; zero adjacent refactors, unrequested features, or extra test functions), a hard tool-turn & shell-call cap (`<= 2-3` batched shell calls and `<= 4` total tool turns for auditors; `<= 5` turns for workers) with zero follow-up passes (record any uninspected item as unknown and write `audit/*.md` immediately), a single-failure anti-loop stop rule (after one failed command or test, apply at most one deterministic in-scope fix or stop immediately and record the exact state in `audit/`; never loop through ad-hoc `python -c` or PowerShell retry variants), per-command output caps (`<= 120` lines; on `500+` line files, NEVER run unfiltered `git show <hash> -- <large_file>`; narrow first with `--stat`, `-U1 -G'<bounded_regex>'` / `-S`, or `rg -n -m <cap>`), and strict `rg`-only inspection rules (zero `Get-Content`, zero built-in `grep`).
- **Zero repository edits without an approved plan (auditor tool lockdown)**: During read-only questions, behavioral observations, Git/codebase audits, and planning mode, subagents are strictly **read-only across the repository**. Auditor subagents with command/write tools enabled must explicitly forbid file-edit tools (`0` edit calls), allow **at most one file-write call** targeting ONLY their assigned untracked `audit/<report_name>.md` file (zero writes to `local/`, temp dirs, or repo files), and restrict shell commands strictly to read-only `rg` and read-only `git` (`status`, `log`, `diff`, `show`; forbidding `python`, `pytest`, `node`, `Set-Content`, `Out-File`, `New-Item`, shell redirection `>`/`>>`, formatters, and mutating `git` commands). Launch a mutating implementation worker **only after** explicit user plan approval (or an unambiguous direct edit directive), locked strictly to the approved file list, and never commit or push inside a subagent.
- **Parallel disjoint audits & zero conflation**: Split distinct audit angles across parallel restricted subagents writing to separate `audit/<topic>.md` files. Enforce zero conflation in every report: keep distinct files, distinct runtime modes, and verified code/commit-diff facts (commit hash, ISO date, file path, line range) strictly separated from inferred runtime behavior.
- **Mandatory `audit/` output, `<= 3`-line subagent return, & slot hygiene**: Every audit or implementation/verification subagent must write full line-cited findings, diff notes, and test/formatter/scanner logs to its assigned untracked `audit/<report_name>.md` file and return **`<= 3` short lines** to the main thread containing **only** the clickable `file://` link (or exact path) to that `audit/*.md` file and a 1-2 sentence factual status headline (zero code blocks, diffs, or command logs in the reply). Inspect `audit/*.md` from the main thread in bounded `rg` slices after checking line count so outputs never truncate. Terminate completed non-browser subagents once their `audit/*.md` output is verified so idle agents do not consume active subagent slots.
- **Quiet wait yields, decision-complete plans, & root Git closeout**: Emit at most one 1-sentence factual status line when yielding to wait for subagents. Synthesize audit reports into a decision-complete plan (`implementation_plan.md` artifact or `plans/*.md`) with per-file line-range links, exact unified diffs, and verification commands before editing. After an authorized worker finishes edits and verification, the main thread reviews `git status` and the exact diff, verifies test-ratio and registry-scanner invariants, commits only the authorized tracked files (never `audit/`, `plans/`, `local/`, or `AGENTS-LOCAL.md`), and reports exact Git closeout status.

## Repository-Specific Instructions

Before implementing or reviewing tensor I/O, saving, model merging, LoRA merging,
LoRA application, extraction, or resizing, read and follow
`docs/IMPLEMENTATION_INVARIANTS.md`. That tracked file is the authoritative
repository contract for UEL usage, tensor lifecycle, atomic saving, low-bit
handling, and LoRA alpha normalization.

## Test selection

- Use `tests/run_tests.py` as the repository-owned selector.
- Use the installation's Python environment. Before running tests, identify the
  changed behavior and the uncertainty execution would resolve; choose the
  smallest useful verification. These rules govern routine test selection even
  when a skill suggests broader automatic gates.
- Comments, prose, labels, and tooltip wording normally need diff inspection
  only. For simple constants, defaults, forwarding, or conditions, trace the
  caller and consumer; use a syntax check only when useful. Static inspection
  is sufficient when it resolves the relevant question.
- For a behavioral bug, prefer an existing exact regression:
  `--test tests/test_example.py::test_behavior`. Repeat `--test` for several
  relevant cases. A Python file or `.mjs` file can also be selected explicitly.
- For shared algorithms/interfaces, inspect affected callers and select tests
  for those consumers. Use an explicit `--group` only when narrower selections
  cannot reasonably cover the changed behavior; use `--final` deliberately for
  broad coverage, never as a routine completion or commit requirement.
- `--changed` and `--changed --dry-run` provide optional coverage suggestions.
  They are not mandatory gates. Multiple matching groups do not require running
  them all; editing a test file does not require running that entire file.
  README prose does not require registration, module-structure, or SAM3 tests.
- Always read existing docstrings and contract comments on functions before
  editing them. Record non-obvious invariants, edge cases, and bug-fix contracts
  in concise docstrings instead of persisting regression or mock tests in the
  repository beyond the active implementation or bug-fix task; discard temporary
  verification tests once the fix is confirmed unless the user explicitly asks
  to keep them.
- Do not add tests merely because a function changed. Avoid assertions that
  mirror constants, arithmetic, or obvious return structures without protecting
  a meaningful external contract. Reuse existing coverage; do not persist
  fix-specific unit or mock tests when a concise docstring protects the contract.
- Strictly limit test additions to protect the test-to-code ratio: add AT MOST ONE
  contract/integration test per new node verifying schema validity, tooltips,
  execution, and output contracts. Never create separate test functions for internal
  helpers, regex token variations, substring formatting, or arithmetic permutations.
- A test must address an identifiable failure mode or uncertainty. Passing
  mocked tests establishes only their assertions, not model-generation behavior.
- Reuse completed results. Rerun only when relevant behavior, dependencies, or
  assertions changed, or a diagnosed failure requires another run. Unrelated
  edits in the same source file do not invalidate all prior results. A failing
  targeted test does not automatically justify a broader suite. Do not repeat
  successful selections merely to produce a final report; unresolved failures
  remain failures.
- Verification cost includes agent tokens, user money, and runtime. Prefer
  narrower evidence when testing would greatly exceed the edit's cost, unless
  a concrete risk requires broader coverage. Exercise judgment without routine
  permission questions.
- Keep `tests/test_groups.toml` as an advisory coverage catalog. Missing mappings
  are not a demand to create tests or run `--final`. Existing untracked test
  files may be selected explicitly without staging unrelated artifacts.

## First-principles node design and reference porting

- Every input and output must be derived from first principles: single
  responsibility, purposeful naming, and zero redundant parameters. "Zero
  redundant parameters" applies strictly to values deterministically derivable
  from existing inputs or fixed model invariants (never expose redundant inputs
  or manual calculations when they can be derived deterministically from inputs,
  tensors, or model metadata).
- For autogrow inputs (`io.Autogrow.Input`), always normalize input keys across
  `kwargs` and input dictionaries by stripping dot prefixes (`k.split(".")[-1]`)
  so dynamic sockets passed by the ComfyUI frontend are never silently dropped.

## Strict reference porting, migration, and adaptation contract

Whenever migrating, converting, or adapting code, algorithms, or ideas from any
external reference repository (including checkouts under `references_local/` or
`reference/`), paper implementation, or third-party node pack, treat the
reference strictly as an algorithmic specification—never as a template for
names, architecture, nodes, constants, or I/O. Every rule below is mandatory and
stateful; no violation may be committed with an intent to "clean up later."

### 1. Strict naming and zero reference bleed

- Never reuse or carry over the reference repository's name, paper/project
  acronym, author handle, node IDs, display names, widget names, socket names,
  internal dictionary/payload keys, config keys, helper/class/function names,
  or branding in code, search aliases, descriptions, tooltips, README, or guides.
- All identifiers must follow this repository's established conventions:
  PascalCase `<ModelOrDomain><Capability>` for node IDs, clean display names
  under `ModelUtils/...` categories, domain-matched `snake_case` for helpers and
  inputs, and `modelutils_*` for internal payload/metadata keys.
- Never add dual-key readers, compatibility shims, or payload aliases for an
  external pack's private internal dict keys or socket couplings unless the user
  explicitly requests interoperability with that specific external pack.

### 2. Mandatory existing-node absorption and single-responsibility gate

- Before creating any new node class or production module, inspect existing
  files in `nodes/` (`nodes/merger.py`, `nodes/lora_merger.py`,
  `nodes/lora_resize.py`, `nodes/model_analysis.py`,
  `nodes/minimax_h3_lora_convert.py`, `nodes/minimax_h3_fold.py`, etc.) and
  shared helpers (`nodes/uel_io.py`, `nodes/artifact_paths.py`,
  `nodes/quantization_guard.py`, `nodes/lora_alpha.py`, `nodes/device_utils.py`,
  `nodes/extraction_stream.py`) to determine whether the capability belongs on
  an existing node or helper.
- Never create a new node that duplicates, splits, or bypasses an established
  repository role, and never combine unrelated responsibilities into one node.
- A new node is allowed ONLY when no existing node owns that socket/lifecycle
  boundary AND the new node has one atomic responsibility. When a boundary
  tradeoff is genuinely ambiguous, ask the user before creating the node rather
  than guessing.

### 3. Zero hidden magic constants, arbitrary thresholds, or invariant drift

- Never copy numeric literals, empirical thresholds, presets, scale multipliers,
  weights, or silent drop/clipping heuristics from a reference repo into backend
  helpers as hidden constants.
- Before writing code, classify every non-trivial constant into one of three
  explicit states:
  1. **True model/architecture invariant** (e.g., MiniMax H3 24 fps, `17k + 5`
     grid, VAE stride, patch size, attention head dims): must match the actual
     target model invariant—never copy a conflicting reference constant.
  2. **Deterministically derivable**: compute directly from existing inputs,
     tensors, or model metadata; never hardcode or expose a redundant widget.
  3. **Non-derivable tunable threshold/heuristic**: either expose it as an
     explicit, documented node input (`advanced=True` when secondary) with a
     sensible default, or omit the arbitrary heuristic branch entirely.

### 4. Zero dead external paths and mandatory native ComfyUI lifecycle

- Never port optional imports, subprocess calls, temp-directory round-trips, or
  fallback paths for external wheels/binaries not installed in the active
  ComfyUI environment. Build solely on libraries already present in the ComfyUI
  environment or explicitly authorized by the user.
- Never port global/module-level weight caches, double CPU weight allocations,
  hardcoded global device selection (`get_torch_device()` /
  `unet_offload_device()` instead of inheriting the patched model's devices),
  live instance monkey-patching (`model.attr = ...`), silent overwrites of
  existing `patches_replace` hooks, or flags that disable Core memory/prefetch
  features.
- All ported weights and runtime hooks must use native ComfyUI lifecycles and
  repository invariants (`docs/IMPLEMENTATION_INVARIANTS.md`): UEL async
  safetensors streaming (`MemoryEfficientSafeOpen` + `async_stream`) and
  `atomic_uel_writer`, `nodes/artifact_paths.py` for persistent outputs,
  inherited `load_device`/`offload_device`, `.train(False)`, and
  `cleanup_after_operation()` / ComfyUI cleanup callbacks.

### 5. Mandatory stateful pre-commit gate for all ported/adapted work

Before staging or committing any code migrated, converted, or adapted from a
reference, run and pass all five checks against the actual diff:

1. **Naming & Bleed Gate**: Search the diff with `rg` for the reference repo's
   name, acronym, private dict keys, and external widget names; zero unrequested
   matches allowed.
2. **Node-Role Gate**: Verify no new node duplicates or mixes established
   repository roles; every new node has one atomic responsibility.
3. **Constant Gate**: Audit every non-trivial numeric literal in the diff and
   confirm each is a true model invariant, deterministically derived, or wired
   to an explicit node input.
4. **Dead-Path Gate**: Confirm zero imports/branches for uninstalled wheels,
   zero unneeded subprocess/temp-file I/O, and zero global weight caches.
5. **Native Lifecycle Gate**: Confirm zero live instance monkey-patching, zero
   disabled Core prefetch/VRAM features, zero hardcoded global devices, zero
   double CPU allocations, and full UEL + `.train(False)` compliance.

Any failed gate blocks commit until refactored cleanly.

## User-facing copy and node documentation

- Write node `description`s, input/output `tooltip`s, and `README.md` prose in
  plain, practical, jargon-free language for workflow users. These copy rules
  govern wording and tooltips only, never whether a parameter or control should
  exist.
- Explain what a node or control does to the generation or workflow, when to
  connect optional inputs, what the default value provides, and the practical
  effect of raising, lowering, or disabling a setting.
- Avoid internal implementation terms ("cloned model", hook/wrapper names),
  tensor/shape notation (`[B, C, N]`, "variable-length"), and raw paper or math
  jargon in user-facing text.
- Provide explicit `tooltip`s on every user-facing input and output, including
  inputs or outputs inherited from a parent node class when subclassing.

## Comfy Registry static scanner constraints

- Never use `.eval(` anywhere in repository code or tests; the Comfy Registry
  static scanner flags `.eval(` substring matches. Use `.train(False)` on
  `torch.nn.Module` instances when disabling training mode.
- Never import or invoke `subprocess`, `os.system`, or `os.popen` in runtime
  modules (`nodes/`, `__init__.py`); the Comfy Registry security scanner flags
  shell/subprocess execution and can quarantine the entire node pack under
  long-term review.
