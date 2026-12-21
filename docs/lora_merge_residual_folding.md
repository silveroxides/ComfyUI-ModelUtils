# LoRA Merge Rounding & Residual Folding Guide

This guide explains what happens when merging `fp32` LoRAs into `bf16` or `fp16` diffusion models with `LoRAMergeToModel`, and how to use each rounding and residual-folding option.

## Why Precision Loss Happens During Merging

`LoRAMergeToModel` applies LoRA deltas and alpha scaling in `fp32`, then preserves each base tensor's original dtype when writing the merged model (`bf16` stays `bf16`, `fp16` stays `fp16`).

When an update `dW` is small compared to a base weight `W_base`:

- `bf16` has only **7 mantissa bits** (relative step size ~`0.78%` around `W_base`).
- Any element where `|dW| < 0.5 * ULP_bf16(W_base)` rounds straight back to `W_base` and disappears under standard round-to-nearest.
- For heavily overparameterized `fp32` LoRAs (such as rank-128/384 diffusers distill LoRAs), many updates are small and coherent, so the absorbed residual `R = (W_base + dW) - round(W_base + dW)` retains strong low-rank structure.

## Rounding Options (`rounding_mode`, `rounding_seed`)

| Mode | Behavior | When to Use |
| --- | --- | --- |
| `nearest` (default) | Standard round-to-nearest-even into `bf16`/`fp16`. | Default fast merge, or when exporting a residual LoRA to capture lost updates directly. |
| `stochastic` | Unbiased stochastic rounding between adjacent representable `bf16`/`fp16` values (`E[Q] = W_target`). | When merging without an extra residual LoRA and you want to prevent systematic zero-bias on tiny updates across a layer. |

`rounding_seed` seeds the per-layer random generator deterministically so repeated stochastic merges produce identical tensors.

## Residual LoRA Export (`export_residual_lora`)

When enabled, `LoRAMergeToModel` writes a second safetensors file containing the low-rank `fp32` residual factors (`.lora_down.weight`, `.lora_up.weight`, and scalar `.alpha`) under ComfyUI's `loras/` directory:

- Default path: `<output_filename>_residual.safetensors`
- Custom path: set `residual_output_filename` (without extension)
- Layers that round with exact zero residual (or cannot be compressed below full rank) are skipped automatically.
- If zero layers produce a non-empty residual, no empty `.safetensors` file is created.

### One-Shot vs. Alternating Residual Folding (`residual_iterations`)

- **`residual_iterations = 1` (one-shot):** Rounds `W_target` once, computes `R = W_target - Q`, and extracts a low-rank SVD of `R`.
- **`residual_iterations = 2..8` (alternating, default `3`):** Alternates between rounding `W_target - L` into `Q` and factoring `W_target - Q` into a new low-rank `L`. Each step lets base weights shift across `bf16`/`fp16` rounding boundaries so `Q` and `L` jointly minimize `||W_target - (Q + B @ A)||_F`.

### Rank Selection Modes (`residual_rank_mode`)

All modes respect the hard upper bound `residual_max_rank` (default `32`):

| Mode | Behavior | Uses `residual_mode_param`? |
| --- | --- | --- |
| `sv_fro` (default) | Keeps enough singular values to retain `residual_mode_param` of Frobenius energy (up to `residual_max_rank`). | Yes (default `0.999`) |
| `fixed` | Uses exactly `residual_max_rank` (capped by matrix dimension). | No |
| `sv_knee` | Detects the elbow of the singular-value spectrum. | No |
| `sv_cumulative_knee` | Detects the elbow of the cumulative singular-value curve. | No |
| `sv_cumulative` | Keeps singular values until cumulative sum reaches `residual_mode_param`. | Yes |
| `threshold` | Keeps singular values strictly greater than `residual_mode_param`. | Yes |

## Reading `merge_report`

The `ROUNDING & RESIDUAL FOLDING` section of `merge_report` reports:

- **Rounding mode** (and seed when `stochastic`).
- **Residual config** (`mode`, `max_rank`, `param`, `iterations`).
- **Captured layers** vs. **exact-zero skipped** and **full-rank skipped**.
- **Residual rank min/avg/max** across captured layers.
- **Naive rounding loss (`||R_before||_F / ||dW||_F`):** Percentage of the original LoRA delta that naive rounding would have lost.
- **Error remaining (`||R_after||_F / ||R_before||_F`):** Percentage of that rounding error still left after residual folding (lower is better).

## Loading the Residual LoRA in ComfyUI

Load the exported `_residual.safetensors` alongside the merged model using ComfyUI's `LoraLoaderBypassModelOnly` (or `LoraLoaderBypass`):

- Note that ComfyUI's stock bypass hook casts standard inference adapter weights to the base model's `bf16` dtype during `inject()`.
- Even after casting to `bf16`, storing small residual factors separately from `W_base` preserves their relative magnitude because `bf16` shares `fp32`'s 8-bit exponent range, and bypass applies `h(x)` in activation space rather than adding tiny updates into a much larger base weight.
