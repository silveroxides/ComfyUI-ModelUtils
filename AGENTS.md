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
  to `audit_local/` (or `audit/`, kept untracked/gitignored) and link the file
  in chat with a brief high-level summary.
- When code inspection, upstream Core diffs, or contract checks clearly
  establish that a fix or alignment is needed, decide and implement, verify, and
  commit it directly instead of stopping to ask the user.
- Do not offload code-derivable engineering decisions or obvious fixes onto the
  user. The agent holds full codebase context; offloading creates heavy review
  overhead and delays development.
- Pause to ask only for genuine ambiguity unresolvable from the code, contracts,
  or task goal (e.g., breaking public API/UX tradeoffs, settings changes, or
  destructive actions), or when the user explicitly requests diagnosis/proposals
  only without edits.
- After adding or modifying nodes, widgets, or user-facing behavior, always
  include a short, clear summary naming the exact searchable node IDs, display
  names, new inputs, and wiring so the user can spawn and use them immediately
  without guessing names in ComfyUI search. Put each copyable node ID (or other
  UI search string the user needs to paste) in its own standalone fenced code
  block so the UI provides a one-click copy button instead of forcing manual
  text selection.
- Write chat responses and summaries in clean, short prose paragraphs. Do not
  default to bullet-point list spam, nested lists, or heavy inline-code pill
  density that degrades UI readability.
- Use logic and execute directly: never ask speculative, arbitrary questions or
  offer unrequested meta-options when given a directive.
- Avoid binary over-correction: process context and nuance before taking
  destructive actions.

## Repository-Specific Instructions

Before implementing or reviewing tensor I/O, saving, model merging, LoRA merging,
LoRA application, extraction, or resizing, read and follow
`docs/IMPLEMENTATION_INVARIANTS.md`. That tracked file is the authoritative
repository contract for UEL usage, tensor lifecycle, atomic saving, low-bit
handling, and LoRA alpha normalization.

### Test selection

- Use `tests/run_tests.py` as the repository-owned test selector.
- During iteration, run an exact test or one explicit `--group`.
- Before handoff, run `tests/run_tests.py --changed` once for accumulated changes.
- Use `tests/run_tests.py --final` only as the deliberate broader gate.
- Do not repeat a successful broader gate when no relevant files changed.
- Treat unmapped production source files as errors and update
  `tests/test_groups.toml` instead of silently skipping coverage.
- Stage a new production source before relying on `--changed`, or select its
  intended group explicitly.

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

## Comfy Registry static scanner constraints

- Never use `.eval(` anywhere in repository code or tests; the Comfy Registry
  static scanner flags `.eval(` substring matches. Use `.train(False)` on
  `torch.nn.Module` instances when disabling training mode.
- Never import or invoke `subprocess`, `os.system`, or `os.popen` in runtime
  modules (`nodes/`, `__init__.py`); the Comfy Registry security scanner flags
  shell/subprocess execution and can quarantine the entire node pack under
  long-term review.
