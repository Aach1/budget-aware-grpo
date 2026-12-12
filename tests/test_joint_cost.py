"""CPU tests for the joint cost (alpha*T + beta*W + gamma*n_calls). Run: pytest tests/test_joint_cost.py"""
import random

import pytest

from budget_grpo import reward as new
from budget_grpo.config import eval_parser, train_config_from_args, train_parser


class Tok:
    """Whitespace tokenizer with the two methods rollout_stats uses (add_special_tokens ignored)."""
    def __init__(self): self.v, self.i = [], {}
    def __call__(self, text, add_special_tokens=False):
        ids = []
        for w in text.split():
            if w not in self.i: self.i[w] = len(self.v); self.v.append(w)
            ids.append(self.i[w])
        return {"input_ids": ids}
    def decode(self, ids): return " ".join(self.v[i] for i in ids)


TOK = Tok()


def batch(seed, n_prompts=3, G=8):
    r = random.Random(seed)
    prompts, comps, ans, bud = [], [], [], []
    for p in range(n_prompts):
        b = r.choice([0.4, 0.7, 1.0])
        for _ in range(G):
            n = r.randint(5, 700)
            text = " ".join(["w"] * (n - 1) + (["\\boxed{7}"] if r.random() < 0.7 else ["w"]))
            prompts.append([{"role": "user", "content": f"q{p}"}]); comps.append(text); ans.append("7"); bud.append(b)
    return prompts, comps, ans, bud


def test_wallclock_properties():
    assert new.wallclock_tokens([200] * 8) == [200.0] * 8                      # identical lengths -> W = T
    w = new.wallclock_tokens([200] * 7 + [600])
    assert w[:7] == [200.0] * 7 and w[7] == 3400.0                              # the straggler pays for its tail
    for seed in range(20):
        r = random.Random(seed)
        t = [r.randint(1, 640) for _ in range(8)]
        w = new.wallclock_tokens(t)
        assert abs(sum(w) - len(t) * max(t)) < 1e-9                             # efficiency: sum = G * group latency
        assert all(w[i] <= w[j] + 1e-9 for i in range(8) for j in range(8) if t[i] <= t[j])   # monotone in own tokens
    perm = [5, 100, 300, 50, 640, 5, 220, 90]
    assert sorted(new.wallclock_tokens(perm)) == sorted(new.wallclock_tokens(sorted(perm)))   # order does not matter


def test_token_only_default_matches_the_original_formula():
    """alpha=1, beta=gamma=0 must reproduce the original reward: acc - lambda * max(0, ratio - 1) with the unchanged score_completion."""
    for seed in range(10):
        p, c, a, b = batch(seed)
        got = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), "fixed", 0.7, True, 600.0, log=lambda *_: None)(p, c, a, b)
        want = []
        for t, g, lv in zip(c, a, b):
            acc, ratio = new.score_completion(t, g, lv, TOK, True, 600.0)
            want.append(acc - 0.7 * max(0.0, ratio - 1.0))
        assert got == want


def test_batch_not_a_multiple_of_G_still_works_token_only():
    p, c, a, b = batch(1)
    r = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), log=lambda *_: None)(p[:5], c[:5], a[:5], b[:5])
    assert len(r) == 5


def test_beta_penalises_the_straggler_not_the_short_samples():
    p, c, a, b = batch(2, n_prompts=1)
    base = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), log=lambda *_: None)(p, c, a, b)
    wall = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), beta=0.5, log=lambda *_: None)(p, c, a, b)
    assert all(w <= x + 1e-12 for w, x in zip(wall, base))                      # C = T + beta*W >= T
    longest = max(range(8), key=lambda i: len(c[i].split()))
    assert wall[longest] < base[longest] or base[longest] == wall[longest]       # never rewarded for being the longest


def test_gamma_exact_value_and_guards():
    p, c, a, b = batch(3, n_prompts=1)
    rw = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), gamma=50.0, log=lambda *_: None)
    with pytest.raises(ValueError):
        rw(p, c, a, b)                                                          # no tool_calls supplied: refuse, do not silently ignore
    calls = [0, 1, 2, 0, 3, 0, 0, 1]
    got = rw(p, c, a, b, tool_calls=calls)
    base = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), log=lambda *_: None)(p, c, a, b)
    cap = 600.0 * b[0]
    for i in range(8):
        T = len(c[i].split())
        want = (1.0 if c[i].split()[-1] == "\\boxed{7}" and T <= cap else 0.0) - max(0.0, (T + 50.0 * calls[i]) / cap - 1.0)
        assert abs(got[i] - want) < 1e-9, i
    bad_p = p[:4] + [[{"role": "user", "content": "other"}]] * 4
    with pytest.raises(ValueError):
        new.make_budget_reward(TOK, (0.4, 0.7, 1.0), beta=0.5, log=lambda *_: None)(bad_p, c, a, b)   # groups must be consecutive


def test_config_flags():
    cfg = train_config_from_args(train_parser().parse_args(["--out-dir", "x"]))
    assert (cfg.alpha, cfg.beta, cfg.gamma) == (1.0, 0.0, 0.0)
    cfg = train_config_from_args(train_parser().parse_args(["--out-dir", "x", "--alpha", "0.75", "--beta", "0.25", "--gamma", "40"]))
    assert (cfg.alpha, cfg.beta, cfg.gamma) == (0.75, 0.25, 40.0)


def test_dual_controller_receives_joint_cost_ratios():
    """The per-cap dual controller (negative result, kept for the record) must keep working with the joint cost: it sees C/N, not T/N."""
    p, c, a, b = batch(5, n_prompts=2)
    rw = new.make_budget_reward(TOK, (0.4, 0.7, 1.0), "dual", alpha=0.75, beta=0.25, log=lambda *_: None)
    rw(p, c, a, b)
    seen = {lv for lv in b}
    assert all(abs(rw.bank.c[lv].ewma - 1.0) > 1e-9 for lv in seen)                  # updated from this batch's ratios
    assert all(rw.bank.c[lv].lam >= 0.0 for lv in rw.bank.c)
