# What this overlay adds to the repository

Copy the contents of this folder over the repository root (paths match: `src/budget_grpo/`, `tests/`, `scripts/`, `results/`, `docs/`, `notebooks/`), then:

```bash
python scripts/apply_test_run_plan_patch.py      # lets the plan-validation test accept plans/tool_feasibility.json (see docstring)
python -m pytest -q                              # existing tests + tests/test_joint_cost.py + tests/test_stage1c_rollouts.py
python scripts/analyze_stage1_tools.py           # reproduces the tool-use / "Wait" tables
python scripts/analyze_joint_cost.py             # reproduces the beta / matched-control decision rule (--json FILE writes every estimate)
```

| Path | Status | Note |
|---|---|---|
| `src/budget_grpo/config.py`, `reward.py`, `train.py` | **modified** | `--alpha/--beta/--gamma`; joint cost in the reward; defaults reproduce the original reward exactly |
| `src/budget_grpo/tools.py`, `tool_eval.py` | new (v20) | sandboxed code execution, fence protocol, tool-use probes |
| `src/budget_grpo/stage1c.py` | new (v21) | code-first, "Wait", latency probes |
| `tests/test_joint_cost.py`, `tests/test_stage1c_rollouts.py` | new | CPU tests (the first needs the repo's `answers`/`rollout`; the second uses a scripted generator) |
| `scripts/analyze_*.py`, `scripts/apply_test_run_plan_patch.py` | new | analyses and the one-off test patch |
| `results/` | new | per-problem CSVs/transcripts for v20-v24 (about 18 MB) |
| `notebooks/` | new | v20, v21, v23, v24 with outputs cleared; v22 was superseded by v23 (same cells plus a test fix) |
| `docs/EXTENSIONS_V20_V24.md` | new | results and provenance |

Checked on CPU against your real `answers.py`, `controller.py`, `data.py`, `evaluate.py`, `prompts.py`, `rollout.py`, `utils.py`, `cost_model.py`: every module imports and the 8 new tests pass (no GPU, no `datasets`/`trl` needed for those).

Unchanged files used by these modules (`answers.py`, `prompts.py`, `controller.py`, `data.py`, `evaluate.py`, `utils.py`, `cost_model.py`) are not included.
Before publishing: choose a licence, add the author name, and check the notebooks for personal Kaggle paths.
