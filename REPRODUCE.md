# VeriSpec — Experiment Code

Reproduction code for *VeriSpec: Synchronized and Verified Speculative Execution
for Robot-Use Agents*. This is the **speculation layer only**: a framework-level
reproduction of SpecRUA plus the VeriSpec control mechanisms, written as an
overlay onto the upstream [ORA](https://github.com/fast-rua/ORA) harness
(Apache-2.0). ORA itself is not redistributed.

## Provenance

| Item | Value |
|---|---|
| Upstream repository | `fast-rua/ORA` |
| Upstream base commit (branch point) | `4d7a26f7c52a18a9f1af292e967aa8b7a526ac61` |
| Tested head commit | `30f6ec023a5659f91ac15786dafcbdc3578a65c7` |
| Our commits | 19 |
| Files touched | 11 (+3,181 / −4 lines) |
| Evaluation benchmark | LIBERO-Pro, 8 perturbation suites |

## Layout

```
code/ora/agent/native/specrua/   the speculation package (8 files, all new)
code/ora/agent/native/session.py ORA core, modified (see diff below)
code/ora/agent/native/tool_loop.py
code/ora/agent/native/turn_state.py
code-core-touchpoints.diff       the 3 core-file edits as one patch
```

The package is inert unless `SPECRUA_ENABLE=1`, and every hook swallows its own
failures, so the target control loop can never be broken by speculation.

## Module map

| File | Role |
|---|---|
| `hooks.py` | Env-guarded entry points into the native tool loop; no-ops unless enabled |
| `manager.py` | Per-session speculation manager: grounding/placement/pre-grasp workers, adoption, delivery |
| `controller.py` | Anytime-valid gain-law delivery controller and multi-slot evidence registry |
| `sem_match.py` | Physical-instance-invariant semantic query matching, `I(q) = (Color, Spatial, Landmark, Size)` |
| `snapshot.py` | Isolated read-only runtime pinned to one observation snapshot |
| `drafter.py` | OpenAI-compatible chat-completions client for the local drafter |
| `prompts.py` | Worker prompts and delivery headers (adapted from the SpecRUA appendix) |

## Setup

```bash
git clone https://github.com/fast-rua/ORA.git && cd ORA
git checkout 4d7a26f7c52a18a9f1af292e967aa8b7a526ac61
# copy code/ora/agent/native/specrua/ into ora/agent/native/specrua/
git apply code-core-touchpoints.diff
```

Runtime dependencies (started separately):

- **Drafter**: a local vLLM server exposing `/v1/chat/completions`, pointed to by
  `SPECRUA_DRAFTER_URL` (default `http://127.0.0.1:8901/v1`). The reported
  experiments used an FP8-quantized 35B-A3B MoE in non-thinking mode with a
  16,384-token context cap. Note that the chat template rejects any non-leading
  `system` message, so replayed history must be trimmed to first-system plus
  plain user/assistant turns.
- **Resident perception services**: SAM3 segmentation/grounding and
  Contact-GraspNet grasp proposal servers.
- **Target VLM**: any OpenAI-compatible endpoint used by ORA's native provider.

## Evaluation protocol

LIBERO-Pro across eight suites (`spatial`/`object`/`goal`/`libero_10`, each in a
`_task` and a `_swap` variant). Every episode runs under identical budgets:
80 physical robot decisions, 400 VLM calls, 10,000 simulation steps, 3,600 s
wall clock, with multimodal vision preflight and terminal run sealing. Arms are
paired by (task, seed).

## Reading the results honestly

The reported end-to-end deltas on DeepSeek-V4.1-Flash (n = 13 matched triplets)
are: target calls −13.7%, post-grasp calls −22.4%, physical decisions −25.3%,
P90 latency −21.7%, adoption P(hit) 23.1% → 35.0%, fallback crashes 35 → 0,
success 12/13 → 13/13.

**Efficiency significance is not established at this sample size.** Paired
bootstrap over the same data gives calls Δ = −5.23 with 95% CI
[−17.9, +5.2] (crosses zero, Wilcoxon p = 0.944); decisions CI
[−14.8, +2.5] p = 0.889; output tokens CI [−7,347, +23,263] p = 0.422. The
single statistically supported claim in the study is the override ablation:
allowing a weak drafter to override deterministic RGB-D placement rejections
inflates post-grasp calls by 132.1% (Wilcoxon p = 0.0113), and stratifying by
whether an override fired shows success dropping 81.8% → 54.5% only in the
fired subset.

## Out of scope for this release

- **RoboTwin transfer experiments**: the harness is still stabilizing and the
  paired sample is too small to report, so the driver is not included.
- Model weights, benchmark assets, sealed run artifacts, and provider
  credentials. Nothing in this tree contains private endpoints or secrets; the
  drafter URL is an environment-variable default over loopback.

## License

`code/` and `code-core-touchpoints.diff` are derivative works of ORA and are
distributed under the Apache License, Version 2.0 (see
`LICENSE-APACHE-2.0.txt` and `NOTICE`). See the repository root `LICENSE` for
the terms applying to the documentation and figures.
