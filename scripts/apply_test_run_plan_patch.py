"""One-off: let tests/test_run_plan.py accept the shipped tool-feasibility plan (module tool_eval, 4 jobs). Run from the repository root.
The repository's plan validation test predates plans/tool_feasibility.json and failed on it (not on any change in this commit)."""
import json
from pathlib import Path

ROOT = Path(".")
plan = json.loads((ROOT / "plans/tool_feasibility.json").read_text())["jobs"]
assert {j["name"] for j in plan} == {"tool_base", "tool_base_control", "tool_trained", "tool_trained_control"} and len(plan) == 4, "unexpected tool feasibility plan"
assert all(j["module"] == "tool_eval" for j in plan)
assert (ROOT / "src/budget_grpo/tool_eval.py").is_file()
path = ROOT / "tests/test_run_plan.py"
source = path.read_text()
for old, new in [
    ('("train", "evaluate", "benchmark")', '("train", "evaluate", "benchmark", "tool_eval")'),
    ('"train_ablations.json": 2, "train_headline.json": 4}', '"train_ablations.json": 2, "train_headline.json": 4, "tool_feasibility.json": 4}'),
]:
    if new not in source:
        assert source.count(old) == 1, f"unexpected validation test source: {old}"
        source = source.replace(old, new, 1)
compile(source, str(path), "exec")
path.write_text(source)
print("tests/test_run_plan.py updated")
