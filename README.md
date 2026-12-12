# Budget-aware GRPO: teaching a small model to reason within a token budget

RL extension of s1-style budget forcing. Qwen2.5-1.5B-Instruct + LoRA is trained with GRPO on a MATH subset to give correct answers within a token cap, then evaluated against the fair baseline (the untrained model with the same cap and a forced final answer), with paired confidence intervals, several seeds, held-out and out-of-distribution problems. The repository also contains the negative results: a per-cap dual controller, budget conditioning, tool use, an s1-style "Wait" extension, and a joint cost with a wall-clock term.

> Status: portfolio / research-training project, not a paper. One model, one task family. Author: `TODO`. Licence: `TODO` (choose before publishing).

## 1. Results at a glance

**Headline** (first 600 test problems; trained = mean of 4 seeds; forced answer = the s1 baseline):

| | cap 240 | cap 420 | cap 600 |
|---|---|---|---|
| base, naive hard cap (reference only) | 0.083 | 0.420 | 0.557 |
| **base + forced answer (the baseline)** | 0.315 | 0.518 | 0.587 |
| trained + forced answer | 0.529 | 0.628 | 0.642 |
| paired gain over the baseline (Δacc) | +0.214 | +0.110 | +0.055 |

- Mean gain **+0.126 [0.100, 0.152]** (95% paired bootstrap over problems); mean raw length **408 → 257 tokens (−37%)**; seed SD 0.008–0.020 (range ≤ 0.042).
- **Generalises:** held-out problems 600–1199 (2 seeds): +0.125 [0.096, 0.152]. Out of distribution at cap 600 (2 seeds): level-1 +0.058, level-5 +0.078, other MATH subjects +0.057 (in distribution +0.059). Length still tracks difficulty (no collapse to a fixed length).
- **Wall-clock follows tokens:** measured trained/base seconds ratio 0.637 [0.562, 0.710] with 8 parallel samples (0.682 [0.596, 0.783] at batch 1); the latency model predicted 0.654–0.656.

**What did not work (all reported with intervals):**

| Idea | Outcome |
|---|---|
| Cost penalty | needed under a hard cap (λ = 0 keeps ~60% of the gain), but its size is not |
| Per-cap dual-ascent controller | no benefit over a constant λ |
| Budget conditioning (length follows the stated cap) | failed in five attempts (length varies by 0.4–4.6 tokens across caps) |
| Self-generated SFT warm start (RFT) | no effect |
| Tool use (code interpreter) | use-rate gate failed twice; forced code-first is worse than the trained policy at cap 600 |
| s1-style "Wait" | no gain, up to +87% tokens |
| Wall-clock term β in a joint cost | indistinguishable from a matched token-only penalty |
| γ (tool-call cost) | not run: needs tool-aware training, which was not built |

## 2. Method

**Reward.** With `T` generated tokens, cap `N ∈ {240, 420, 600}` (budget levels 0.4 / 0.7 / 1.0 of 600) and correctness `acc ∈ {0, 1}`:

```
R = acc − λ · max(0, C / N − 1),     C = α·T + β·W + γ·n_calls
```

The headline uses `α = 1, β = γ = 0` (so `C = T`) and `λ = 1`. Under a **hard cap** the text beyond `N` tokens is removed before the answer is read, so an over-long answer usually scores 0. A per-cap **dual controller** (`--controller dual`) is available as an ablation.

**Training.** Qwen2.5-1.5B-Instruct (fp16), LoRA rank 16 / scale 32 on all attention and MLP projections, TRL `GRPOTrainer`, no KL term (no reference model), `G = 8` samples per prompt, micro-batch 4 × gradient accumulation 4, learning rate 2e-5, 300 steps, max completion 640 tokens. Each prompt states "Token budget: N tokens" (plus an echo sentence).

**Data.** `EleutherAI/hendrycks_math`: algebra, prealgebra, number theory, counting and probability; levels 2–4; gold answers that are integers, decimals or simple fractions (reliable exact checking). About 2,596 training problems (GRPO uses the first 2,000) and about 1,791 test problems in a fixed shuffle (seed 0). Out-of-distribution slices: level 1, level 5, and geometry / intermediate algebra / precalculus.

**Evaluation protocols** (greedy decoding):
- *Naive cap*: cut at `N`; a cut-off answer scores 0. Overstates the gain (it gives +0.32 / +0.19 / +0.08 where the fair comparison gives +0.214 / +0.110 / +0.055).
- *Forced answer* (s1): at the cap the reasoning is closed and the model must answer. **The fair baseline and the headline protocol.**
- *Soft budget*: no truncation; the budget enters only through the penalty and the within-budget rate.

Metrics: strict accuracy, lenient accuracy (last number), raw and billed tokens, cut-off rate, within-budget rate, usage ratio `T/N`, and the length spread across caps (≈ 0 means no conditioning). Intervals are paired bootstraps over test problems and cover test-set sampling, not training variance; seeds supply the latter.

**Joint cost.** `W` is a per-sample wall-clock share in token units. A batch of `G` parallel samples runs until its longest sample ends, so the group latency is `max(T)`; `reward.wallclock_tokens` splits it with the airport-game Shapley value times `G` (identical lengths give `W = T`; the longest sample pays for its tail). A per-sample time would just rescale α, and a group-wide constant cancels in GRPO's within-group advantage, so this is the only form of β that differs from a token penalty. `γ > 0` raises an error unless the trainer supplies `tool_calls`. A latency model (`cost_model.py`) predicts decode time: `t₁·[1 + κ(k−1)]` per step for `k` parallel sequences, `κ` fitted once per GPU (measured on a T4 in fp16: `t₁ = 37.5 ms`, `κ = 0.014`).

## 3. What we did, in order

**A. Pilot (Qwen2.5-0.5B, GSM8K).** Soft penalties exposed four problems: λ stayed at 0 when usage was below the cap; one global λ on the mean usage is satisfied by a budget-blind policy (so one dual variable per cap); base accuracy looked like 3–5% only because answers lacked `\boxed{}` (lenient accuracy 25–32%); and a two-sided cost band plus a per-call tool cost caused a **reward hack** (the policy always wrote a one-line `<code>print(...)</code>`, ≈ 22 tokens, accuracy ≈ 0.27, λ pinned at its limit). Fixes: token-only cost, no lower-bound penalty, a hard cap. The 0.5B model beat the base at every cap (0.32 / 0.33 / 0.35 vs 0.00 / 0.17 / 0.24 at caps 120 / 210 / 300) but its length did not follow the cap: an efficiency regime, not a scaling regime.

**B. Moving to Qwen2.5-1.5B on MATH.** Here base accuracy rises with the cap (≈ 0 at 90 tokens to ≈ 0.5 at 600): a real scaling regime. The 150-token level was infeasible (λ pinned, usage ratio above 2) and became 240.

**C. Design iterations** (≈ 65 problems per cap, SE ≈ 0.06, single seed):
- *Dual controller, plain vs RFT warm start (hard cap):* base 0.08 / 0.43 / 0.52 at caps 240 / 420 / 600; plain GRPO 0.40 / 0.65 / 0.64 on 277 / 267 / 293 tokens; RFT + GRPO 0.25 / 0.62 / 0.60. RFT did not help; training accuracy had not plateaued at step 300.
- *Fixed λ (echo on):* λ = 1 → 0.34 / 0.65 / 0.63 on 266 / 261 / 274 tokens; λ = 0.25 → 0.43 / 0.62 / 0.59 on 239 / 243 / 248. The weaker penalty gave *shorter* outputs, so differences between λ values were noise.
- *Contrastive RFT + gate:* the SFT data carried the contrast (mean 190 / 298 / 400 tokens at caps 240 / 420 / 600), the fine-tuned model did not follow it (spread 42 = the base model's); it failed the pre-set gate (spread ≥ 80), so GRPO from this warm start was not run.
- *Soft vs hard budgets (echo on, seed 0):* soft arms score higher at cap 240 only because nothing is cut off (just 42–46% of answers fit 240 tokens); the cap-only hard arm (λ = 0) had 29% within budget and 71% cut off (accuracy 0.23). Different trade-offs, not comparable on accuracy.

**D. Final evaluation.** Headline arm: hard cap, λ = 1, echo on, 300 steps, seeds 1–4 (seed 0 was lost). Evaluated on 600 test problems with the forced-answer baseline (Section 1).

**E. Ablations and extras** (mostly single-seed):

| Item | Result |
|---|---|
| λ = 0 (cap only) | ≈ 60% of the gain (+0.073); cap 240: 0.188 vs 0.405 (plain protocol) |
| "Be concise" prompt on the base model | Δacc −0.049 [−0.083, −0.018] vs the forced-answer baseline |
| Specialist trained for cap 240 only | 0.508 on 135 tokens: no better than the generalist, much worse at 420 / 600 |
| LoRA scaling dial (adapter × s, no training) | s = 2 at cap 240: 0.530 on 156 tokens (held-out, 2 seeds: 0.527 on 167) vs 0.529 on 206 for the trained model; loses 0.04–0.06 at looser caps; a cheaper operating point, not conditioning |
| Majority vote (seed 1) | at matched total tokens the trained model leads by +0.05 to +0.09; maj@8 0.727 on 1,984 tokens vs 0.702 on 3,250 for the base (−39%, n.s.); at equal k the gap closes (+0.105 at k = 1, +0.025 at k = 4) |

**F. Cost beyond tokens.** The latency model was fitted on a T4 (Section 2): trained/base cost ratio 0.61 in tokens and 0.654–0.656 in parallel wall-clock at k = 8. A direct measurement (cap 600, 46 problems) gave 0.637 [0.562, 0.710], inside the prediction.

**G. Tool use** (evaluation probes only, base model and the seed-1 adapter, 300 problems, naive cap):
- *Stage 1* (`<code>` tags): use rate 2.3% / 4.3%, effect ≈ 0: NO-GO.
- *Stage 1b* (native fenced `python` / `output` protocol; gate: use rate ≥ 0.20): use rates 0.043 / 0.127 (base, caps 240 / 600) and 0.093 / 0.157 (trained); Δacc ≤ +0.023: NO-GO. Where code did run it helped (e.g. base, cap 600: +0.18 [+0.08, +0.32], n = 38) but those problems are self-selected (the model calls code on problems it is failing).
- *Stage 1c, forced code-first* (response prefilled with a code fence, code actually run) vs the natural control:

| model, cap | code-first / control | Δacc | tokens |
|---|---|---|---|
| base, 240 | 0.437 / 0.083 | +0.353 [+0.297, +0.410] | 162 vs 233 |
| base, 600 | 0.510 / 0.503 | +0.007 [−0.060, +0.073] | 210 vs 381 |
| trained, 240 | 0.453 / 0.393 | +0.060 [−0.007, +0.127] | 143 vs 203 |
| trained, 600 | 0.530 / 0.647 | **−0.117 [−0.183, −0.053]** | 167 vs 253 |

  The control we first designed (same prefill, code not run) was *degenerate*: the model invents the output and scores 0.16–0.19, which produced a spurious +0.34. Always compare against the natural control.
- *s1-style "Wait"* (cap 600, ≤ 2 Waits): Δacc −0.020 [−0.053, +0.013] (base), −0.010 [−0.043, +0.023] (trained) at up to +87% tokens; for the base model 74% of runs end cut off.
- Stage 2 (tool-aware RL) was not built because the gate failed; the free joint-cost frontier analysis showed γ matters mainly at tight caps and mostly for the untrained base model.

**H. Joint cost with β > 0 (notebooks v22–v24; hard cap, λ = 1, 300 steps).** Question: does a straggler-aware wall-clock penalty shrink the length tail of 8 parallel samples? Pre-registered rule: attribute an effect to β only if it replicates with a new seed *and* beats a matched token-only control.
- β = 0.1 (α = 0.9): indistinguishable from the reference.
- β = 0.25 (α = 0.75) shortens outputs: mean raw tokens at caps 240 / 420 / 600 are 188 / 215 / 221 (seed 1) and 190 / 218 / 227 (seed 2) against 204.5 / 245.3 / 255.8 for the four headline seeds (seed range 9.6 / 14.4 / 20.1). The effect replicates.
- But a **matched token-only control** (α = 1.08, β = 0; the β = 0.25 arm applies about 8% more length pressure overall) gives 194 / 223 / 230, the group max-minus-mean gap does not differ from β = 0.25 (−1.3 [−9.7, +7.4] at cap 600), and accuracy is identical. **β is closed:** the effect is a tighter effective cap, not a straggler effect.
- *Hypothesis (untested):* α ≠ 1 moves the penalty threshold to `T > N/α`, whereas λ changes only the slope; this would also explain why λ did not matter. Wall-clock follows tokens (β = 0.25: 0.93–0.94 of the reference's seconds).

## 4. Reproducing

```bash
pip install -e .                          # plus: torch, transformers, peft, trl, datasets, pandas (see Section 6)
python -m pytest -q                       # CPU tests (no GPU, no model downloads)

# train the headline arm (fixed λ = 1, hard cap, echo on, 300 steps); one arm per GPU
python -m budget_grpo.train --out-dir runs/headline_s1 --seed 1 --controller fixed --fixed-lambda 1.0
# joint cost / ablation flags: --alpha A --beta B --gamma G   --controller dual   --no-hard-cap   --levels 0.4

# evaluate with the forced-answer baseline protocol (add --adapter "" for the base model)
python -m budget_grpo.evaluate --tag headline+force_s1 --adapter runs/headline_s1 --force-answer --n 600 --out-dir eval/final_eval
# other protocols: --sample-k 8 (majority vote)  --lora-scale 2.0 (dial)  --prompt concise  --start 600 (held-out)  --slice L1|L5|OS
```

`scripts/run_plan.py <plan.json> --gpus 2` runs a job plan, one job per GPU (plans in `plans/`). `make results` rebuilds the headline tables and figures from the raw per-problem CSVs. The notebooks in `notebooks/` are the Kaggle runs (v20–v24 with outputs cleared); the extension analyses are reproduced by:

```bash
python scripts/analyze_stage1_tools.py    # tool use and "Wait" (v20, v21)
python scripts/analyze_joint_cost.py      # β arms, matched control, seed noise, latency (v22, v24)
```

## 5. Repository layout

```
src/budget_grpo/   answers, prompts, rollout, reward (joint cost), controller, cost_model, data, config, train, evaluate, utils,
                   tools, tool_eval, stage1c   (tool-use probes and the Wait / latency probes)
tests/             CPU tests (scoring, reward equivalence, joint cost, controller, rollouts)
scripts/           run_plan.py, analyze_*.py, apply_test_run_plan_patch.py, result rebuild
plans/             job plans (training, ablations, tool feasibility, ...)
results/           per-problem CSVs / transcripts for every experiment above (headline: final_eval/; extensions: stage1b_tools_v20, stage1c_v21, joint_cost_v22, joint_cost_v24)
notebooks/         Kaggle notebooks (outputs cleared)
docs/              COST_MODEL.md, HISTORY.md, SMOKE_TEST_RESULTS.md, EXTENSIONS_V20_V24.md
```

## 6. Compute and environment

Kaggle, two Tesla T4 (15 GB, fp16; no bf16). One training arm takes about 4 h; two arms run in parallel (one per GPU). Versions seen in the runs: Python 3.13, PyTorch 2.11 (CUDA 12.8), transformers 5.16–5.20, TRL 1.16–1.17, PEFT 0.21, datasets 4.8.5. TRL is not preinstalled on Kaggle; do not upgrade `datasets` (a pyarrow binary clash); use a new `--out-dir` per experiment (an old checkpoint is auto-resumed).

## 7. Verification status and caveats

- **Verified on CPU:** scoring, prompts, reward and controller equal to the original script on randomised inputs; every table rebuilds from the raw CSVs; the joint-cost reward with the default weights reproduces the original reward exactly; the tool / Wait rollout loops against a scripted generator.
- **Verified on a GPU:** evaluation in every protocol (96–100% per-problem agreement with the original results); training for 3 steps, resume, the dual controller and a single budget level; all extension runs (v20–v24) ran to completion.
- **Not verified:** a full 300-step run through the *refactored* `train` module compared with the original headline code path (the v22–v24 runs used the refactored module and produced consistent lengths, but they are not a controlled comparison).
- Most ablations are single-seed (λ = 0, specialist, concise prompt, dial, majority vote, the tool probes); the headline has four seeds; intervals cover test-set sampling only; differences below about 0.06 in accuracy are noise at the smaller sample sizes.
- The first 600 test problems informed design choices; the held-out set 600–1199 confirms the headline. Training used the hard-cap reward, not the forced answer.
- Explanations for why the penalty matters under a hard cap, why the controller never separates from a constant λ, and why α ≠ 1 shortens outputs are **hypotheses**, not tested.
- Tool probes use the naive cap; latency measurements use 46 problems, and an earlier measurement's absolute step times (59–67 ms) were not reproduced later (38.7 ms); the cause is untested.
- Limits: one model, one task family, greedy evaluation, token-only training cost; γ and tool-aware training are future work.

## 8. References (2025–2026)

1. N. Muennighoff et al., *s1: Simple test-time scaling*, arXiv:2501.19393, 2025.
2. Y. Sui et al., *Stop overthinking: A survey on efficient reasoning for large language models*, arXiv:2503.16419, 2025.
3. Q. Chen et al., *Towards reasoning era: A survey of long chain-of-thought for reasoning large language models*, Sci. China Inf. Sci. 69(6):161101, 2026.
4. J. Feng et al., *ReTool: Reinforcement learning for strategic tool use in LLMs*, arXiv:2504.11536, 2025.
5. W. Huang et al., *Vision-R1: Incentivizing reasoning capability in multimodal LLMs*, arXiv:2503.06749, 2025.
6. D. Guo et al., *DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning*, arXiv:2501.12948, 2025.

Also used: DeepSeekMath (GRPO, arXiv:2402.03300), LoRA (Hu et al., ICLR 2022), MATH (Hendrycks et al., 2021), Qwen2.5 (arXiv:2412.15115), TRL (von Werra et al.). Verify arXiv identifiers before citing.
