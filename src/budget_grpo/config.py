"""Configuration dataclasses + argparse builders (pure Python; the training / evaluation modules import torch lazily)."""
import argparse
from dataclasses import dataclass, field, asdict

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _levels(s):
    return tuple(float(x) for x in str(s).split(","))


def _bool(p, name, default, help=""):
    p.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=default, help=help)


@dataclass
class TrainConfig:
    out_dir: str = "runs/run"
    seed: int = 0
    model: str = MODEL
    controller: str = "fixed"            # "fixed": constant lambda at every level (headline) | "dual": per-level dual ascent (negative result)
    fixed_lambda: float = 1.0
    alpha: float = 1.0                   # joint cost C = alpha*T + beta*W + gamma*n_calls in token units (see reward.py); alpha=1, beta=gamma=0 = token-only (headline)
    beta: float = 0.0                    # W = wall-clock share of the group's latency, in tokens (straggler-aware)
    gamma: float = 0.0                   # per tool call; needs tool-aware rollouts (stage 2)
    levels: tuple = (0.4, 0.7, 1.0)      # budget levels; caps = level * ref_tokens
    ref_tokens: float = 600.0
    hard_cap: bool = True
    echo: bool = True                    # repeat the budget at the end of the user message
    n_train: int = 2000
    max_steps: int = 300
    save_steps: int = 25
    max_completion_length: int = 640
    num_generations: int = 8
    per_device_bs: int = 4
    grad_accum: int = 4
    lr: float = 2e-5
    max_hours: float = 8.5               # stop and save before a session limit

    def as_dict(self):
        return asdict(self)


def train_parser():
    d = TrainConfig()
    p = argparse.ArgumentParser(description="GRPO training with a token-budget cost penalty (LoRA, Qwen2.5-1.5B-Instruct, MATH subset)")
    p.add_argument("--out-dir", required=True, help="checkpoints, final_adapter/ and train_config.json go here; resumes from the last checkpoint")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--model", default=d.model)
    p.add_argument("--controller", choices=["fixed", "dual"], default=d.controller)
    p.add_argument("--fixed-lambda", type=float, default=d.fixed_lambda)
    for name in ("alpha", "beta", "gamma"):
        p.add_argument(f"--{name}", type=float, default=getattr(d, name), help="joint-cost weight (token units); see reward.py")
    p.add_argument("--levels", type=_levels, default=d.levels, help="comma separated budget levels, e.g. 0.4,0.7,1.0 (0.4 alone = tight-budget specialist)")
    p.add_argument("--ref-tokens", type=float, default=d.ref_tokens)
    _bool(p, "hard-cap", d.hard_cap, "cut responses off at the cap before extracting the answer (budget forcing)")
    _bool(p, "echo", d.echo, "repeat the budget at the end of the user message")
    for name in ("n-train", "max-steps", "save-steps", "max-completion-length", "num-generations", "per-device-bs", "grad-accum"):
        p.add_argument(f"--{name}", type=int, default=getattr(d, name.replace("-", "_")))
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--max-hours", type=float, default=d.max_hours)
    return p


def train_config_from_args(a):
    keys = TrainConfig.__dataclass_fields__.keys()
    return TrainConfig(**{k: getattr(a, k) for k in keys})


@dataclass
class EvalConfig:
    tag: str = "model"
    out_dir: str = "eval/final_eval"
    adapter: str = ""                    # run directory or adapter directory; "" = untrained base model
    model: str = MODEL
    lora_scale: float = 1.0              # multiply the adapter by this before merging (1.0 = the trained model)
    merge: bool = True
    levels: tuple = (0.4, 0.7, 1.0)
    ref_tokens: float = 600.0
    hard_cap: bool = True
    echo: bool = True
    prompt: str = "standard"             # "standard" | "concise" (prompt-only baseline)
    force_answer: bool = False           # s1-style forced answer at the cap
    force_tokens: int = 24
    n: int = 600                         # problems evaluated
    start: int = 0                       # skip the first `start` test problems (held-out evaluation)
    slice: str = ""                      # "" | L1 | L5 | OS
    sample_k: int = 0                    # >0: k sampled completions per problem (majority-vote data) instead of one greedy completion
    sample_temp: float = 0.7
    sample_chunk: int = 50
    batch_size: int = 48
    max_new_tokens: int = 640

    def as_dict(self):
        return asdict(self)

    def validate(self):
        assert self.prompt in ("standard", "concise"), self.prompt
        assert not (self.force_answer and self.sample_k), "force_answer and sample_k cannot be combined"
        assert not self.force_answer or self.hard_cap, "force_answer needs hard_cap"
        assert self.lora_scale == 1.0 or self.adapter, "lora_scale needs an adapter"
        assert not (self.sample_k and self.start), "start is not supported with sample_k"
        assert self.slice in ("", "L1", "L5", "OS"), self.slice
        return self


def eval_parser():
    d = EvalConfig()
    p = argparse.ArgumentParser(description="Evaluate ONE model (base or base + adapter): every problem at every cap; writes per-problem CSVs")
    p.add_argument("--tag", required=True, help="model label used in the output file names; '<group>[+force]_s<seed>' groups seeds in the analysis")
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--adapter", default=d.adapter, help="run dir (uses final_adapter/ or checkpoint-N/) or adapter dir; empty = base model")
    p.add_argument("--model", default=d.model)
    p.add_argument("--lora-scale", type=float, default=d.lora_scale)
    _bool(p, "merge", d.merge, "merge the LoRA weights into the fp16 model before decoding (faster)")
    p.add_argument("--levels", type=_levels, default=d.levels)
    p.add_argument("--ref-tokens", type=float, default=d.ref_tokens)
    _bool(p, "hard-cap", d.hard_cap)
    _bool(p, "echo", d.echo)
    p.add_argument("--prompt", choices=["standard", "concise"], default=d.prompt)
    _bool(p, "force-answer", d.force_answer, "s1-style budget forcing: append a forced \\boxed{ if no answer exists at the cap")
    p.add_argument("--force-tokens", type=int, default=d.force_tokens)
    p.add_argument("--n", type=int, default=d.n)
    p.add_argument("--start", type=int, default=d.start)
    p.add_argument("--slice", choices=["", "L1", "L5", "OS"], default=d.slice)
    p.add_argument("--sample-k", type=int, default=d.sample_k)
    p.add_argument("--sample-temp", type=float, default=d.sample_temp)
    p.add_argument("--sample-chunk", type=int, default=d.sample_chunk)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--max-new-tokens", type=int, default=d.max_new_tokens)
    return p


def eval_config_from_args(a):
    keys = EvalConfig.__dataclass_fields__.keys()
    return EvalConfig(**{k: getattr(a, k) for k in keys}).validate()
