## What changed

<!-- 1-2 plain sentences on what was wrong or missing and what this PR does now. -->

## How it was checked

<!-- Tests run via tests/run_tests.py, ComfyUI workflow tried, and anything not checked. -->

## Who it affects

<!-- Note whether existing saved workflows change behavior or require rewiring. -->

## Checklist

- [ ] `ruff check --select E9,F63,F7` and targeted `tests/run_tests.py` checks pass on touched files
- [ ] `README.md` / `docs/` updated if a node ID, input, output, or user-facing behavior changed
- [ ] No `.eval(` anywhere (including `tests/`), no `subprocess`/`os.system`/`os.popen` in `nodes/` or `__init__.py`, and no direct `safetensors` I/O or `.get_tensor(` in `nodes/`
- [ ] `pyproject.toml` version left alone unless a Comfy Registry release is intended
