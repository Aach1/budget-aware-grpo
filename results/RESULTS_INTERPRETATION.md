# Extensions: tool use, joint cost and wall-clock

These experiments go beyond the token-only headline (notebooks v20-v24). **All of them are null or negative results**, reported with intervals so the headline's scope is clear.
Rebuild everything in this folder with `python scripts/make_results.py` (it reads `raw/`, writes `summary/` and `figures/`).

## Start here: three figures

| Figure | What it says |
|---|---|
| ![tool use](figures/tool_use.png) | Left: the model uses the code tool on at most 16% of problems, below the pre-set gate of 20%, so tool-aware training was not built. Right: forcing code-first helps only the untrained base model at cap 240 and is worse for the trained model at cap 600. |
| ![joint cost](figures/joint_cost_beta.png) | Left: a wall-clock penalty (beta = 0.25) shortens outputs beyond the seed-to-seed spread (grey), but a token-only penalty with the same overall strength (orange) does the same. Right: the gap between the longest and the average sample in a group of 8 is not smaller for beta. |
| ![latency](figures/latency.png) | Measured wall-clock tracks tokens: the trained model needs about 0.64x the seconds of the base model, and beta arms need no fewer seconds than their token count implies. |

## Questions, answers and where to look

| Question | Answer | Summary table | Raw per-problem data |
|---|---|---|---|
| Does a small model use a code tool by itself, and does it help? | Rarely (4-16%); where it runs it helps, but those problems are self-selected | `1_tool_use_gate.csv` | `tool_use_native_v20.csv` |
| What if every problem must write code first? | Helps the base model at cap 240 (+0.35); hurts the trained model at cap 600 (-0.12) | `2_code_first_vs_natural_control.csv` | `code_first_v21.csv` |
| Does s1-style "Wait" help? | No: no accuracy gain, up to +87% tokens | `3_wait_extension.csv` | `wait_extension_v21.csv` |
| Is the wall-clock saving real? | Yes, about 36% fewer seconds with 8 parallel samples, in line with the token saving | `4_latency_measured.csv` | `latency_v21_v22.csv` |
| Does a wall-clock term (beta > 0) in the cost beat a token penalty? | No: a matched token-only control reproduces the effect | `5_joint_cost_tokens_accuracy.csv`, `6_joint_cost_group_tail.csv`, `7_joint_cost_decision_tests.csv` | `joint_cost_greedy_v22_v24.csv`, `joint_cost_k8_v22_v24.csv` |

## How to read the files

- `delta_acc` / `estimate` is the first arm minus the reference named in the row; `ci_lo`, `ci_hi` are 95% paired bootstrap intervals over problems (they do **not** include training-seed variance).
- Accuracy differences under about 0.06 are noise for single-seed arms.
- Arms: `headline` = hard cap, lambda = 1, token-only cost (seeds 1-4); `beta0.1`, `beta0.25` = cost `(1-beta)*tokens + beta*wall-clock share`; `token_only_a1.08` = cost `1.08*tokens`, no wall-clock term; `trained` / `base` = headline adapter (seed 1) / untrained model in the tool experiments.

## Setup of each experiment

| Experiment | Problems | Caps | Protocol |
|---|---|---|---|
| Tool use, code-first, Wait (v20, v21) | first 300 test problems | 240, 600 (Wait: 600) | greedy, naive hard cap (cut-off answers score 0), echo on |
| Joint cost, greedy (v22, v24) | first 600 test problems | 240, 420, 600 | greedy, forced answer (s1) |
| Joint cost, 8 samples (v22, v24) | first 200 test problems | 240, 600 | temperature 0.7, top-p 0.95, naive hard cap |
| Latency (v21, v22) | 46 problems after 2 warm-up | 600 | greedy batch 1, and 8 parallel samples; arms measured two at a time on the two GPUs |

## Caveats

- One training seed per arm, except `beta0.25` (2 seeds) and the headline (4 seeds).
- The designed code-first control (`degenerate_control` in the raw file) makes the model invent the output and must not be used for comparisons; the valid control is `control_not_executed` from v20.
- Absolute latencies differ between v21 (59-67 ms per step) and v22 (about 39 ms); only ratios are claimed.
- Per-sample transcripts (jsonl) and training logs are not included; the headline results are in the repository's main `results/`.
