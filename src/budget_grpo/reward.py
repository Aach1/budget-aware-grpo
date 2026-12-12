"""GRPO reward: accuracy - lambda_b * max(0, C/budget - 1) with the joint cost C = alpha*T + beta*W + gamma*n_calls, in token units.
T = generated tokens, W = wall-clock share in tokens (wallclock_tokens), n_calls = tool calls. alpha=1, beta=gamma=0 gives C = T,
the token-only cost of the headline runs (no lower-bound penalty). budget = level * REF_TOKENS, so C/budget = C / cap."""
import json
from .answers import correct
from .controller import ControllerBank
from .prompts import cap_for, REF_TOKENS
from .rollout import rollout_stats


def _score(text, gold, level, tokenizer, hard_cap, ref_tokens):
    st = rollout_stats(text, tokenizer, cap_for(level, ref_tokens) if hard_cap else None)
    return float(correct(st["pred"], gold)), st["n_tokens"]


def score_completion(text, gold, level, tokenizer, hard_cap=True, ref_tokens=REF_TOKENS):
    """-> (accuracy in {0,1}, cost/budget ratio). cost = n_tokens / ref_tokens, budget = level."""
    acc, n = _score(text, gold, level, tokenizer, hard_cap, ref_tokens)
    return acc, (n / ref_tokens) / level


def wallclock_tokens(n_tokens):
    """Per-sample wall-clock in token units for one group of G parallel samples. The batch runs until its longest sample ends, so the group
    latency is max(T). Splitting it with the airport-game Shapley value (everyone shares the first stretch, the longest pays for its tail) and
    scaling by G gives W_i with: identical lengths -> W_i = T_i; sum(W) = G * max(T); W_i increasing in T_i. (A group-wide constant would
    cancel in GRPO's within-group advantage; this attribution does not.)"""
    G = len(n_tokens)
    w, acc, prev = [0.0] * G, 0.0, 0
    for rank, i in enumerate(sorted(range(G), key=lambda j: n_tokens[j])):
        acc += (n_tokens[i] - prev) / (G - rank)
        prev, w[i] = n_tokens[i], G * acc
    return w


def joint_costs(n_tokens, alpha=1.0, beta=0.0, gamma=0.0, n_calls=None):
    """C_i = alpha*T_i + beta*W_i + gamma*n_calls_i for the G samples of ONE prompt."""
    W = wallclock_tokens(n_tokens) if beta else [0.0] * len(n_tokens)
    calls = n_calls if n_calls is not None else [0] * len(n_tokens)
    return [alpha * t + beta * w + gamma * c for t, w, c in zip(n_tokens, W, calls)]


def make_budget_reward(tokenizer, levels, controller="fixed", fixed_lambda=1.0, hard_cap=True, ref_tokens=REF_TOKENS,
                       ctrl_path=None, log=print, alpha=1.0, beta=0.0, gamma=0.0, num_generations=8):
    bank = ControllerBank(levels)
    if ctrl_path:
        import os
        if os.path.exists(ctrl_path):                   # resume lambdas after a restart
            bank.load(json.load(open(ctrl_path)))
    G = num_generations

    def budget_reward(prompts, completions, answer, budget, **kw):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        n = len(texts)
        if gamma and "tool_calls" not in kw:            # a silent no-op would look like "gamma has no effect"
            raise ValueError("gamma > 0 needs tool-aware rollouts (stage 2): no tool_calls were supplied")
        if beta and (n % G or any(len({str(p) for p in prompts[g:g + G]}) != 1 for g in range(0, n, G))):
            raise ValueError(f"beta > 0 needs the batch grouped as {G} consecutive completions per prompt")
        lam_of = bank.lam if controller == "dual" else (lambda b: fixed_lambda)
        lam_used = {b: lam_of(b) for b in set(budget)}
        scored = [_score(t, gold, b, tokenizer, hard_cap, ref_tokens) for t, gold, b in zip(texts, answer, budget)]
        accs, toks = [s[0] for s in scored], [s[1] for s in scored]
        calls = kw.get("tool_calls") or [0] * n
        costs = [c for g in range(0, n, G) for c in joint_costs(toks[g:g + G], alpha, beta, gamma, calls[g:g + G])] if (beta or gamma) \
            else [alpha * t for t in toks]              # token-only: no grouping needed (any batch size)
        rewards, by_level = [], {}
        for acc, cost, b in zip(accs, costs, budget):
            ratio = (cost / ref_tokens) / b
            rewards.append(acc - lam_used[b] * max(0.0, ratio - 1.0))
            by_level.setdefault(b, []).append(ratio)
        if controller == "dual":
            bank.update(by_level)
            if ctrl_path:
                json.dump(bank.state(), open(ctrl_path, "w"))
        log(f"[ctrl] acc={sum(accs) / len(accs):.2f} | " + " ".join(
            f"b={b}: r={sum(r) / len(r):.2f} lam={lam_used[b]:.2f}->{lam_of(b):.2f}" for b, r in sorted(by_level.items())))
        return rewards

    budget_reward.bank = bank
    return budget_reward
