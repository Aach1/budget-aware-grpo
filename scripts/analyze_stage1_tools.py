"""Tool-use and "Wait" analyses (Stage 1b = v20, Stage 1c = v21) from the per-problem CSVs under results/. Paired bootstrap CIs over problems.
  python scripts/analyze_stage1_tools.py [--root results]
"""
import argparse
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def boot(x, n=5000):
    x = np.asarray(x, float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return "%+.3f [%+.3f, %+.3f]" % (x.mean(), *np.percentile(m, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--json", default="", help="also write the joint-cost / break-even numbers to this file")
    ap.add_argument("--step-s", type=float, default=0.0375, help="decode seconds per token at batch 1 (stage-0 benchmark) used to turn tool seconds into token units")
    args = ap.parse_args()
    A = args.root
    v20, v21 = f"{A}/stage1b_tools_v20/eval/", f"{A}/stage1c_v21/eval/"
    rd = lambda p: pd.read_csv(p).set_index("pid")
    models = (("base", "base"), ("fixed1.0_s1", "trained"))

    print("== Stage 1b gate (use rate >= 0.20) and effect of executing code (tools - control, same tool prompt), 300 problems")
    for m, lab in models:
        for cap in (240, 600):
            t, c = rd(f"{v20}tool_{m}+tool_cap{cap}.csv"), rd(f"{v20}tool_{m}+toolprompt_cap{cap}.csv")
            used = t.calls > 0
            cond = boot((t.acc - c.acc)[used]) if used.sum() > 3 else "n/a"
            print(f"  {lab:7s} cap {cap}: use rate {used.mean():.3f} | d acc {boot(t.acc - c.acc)} | where code ran (n={used.sum()}): {cond}")

    print("\n== Stage 1c code-first (real execution) vs the Stage 1b natural control (no prefill, no execution), same 300 problems")
    for m, lab in models:
        for cap in (240, 600):
            cf, nat = rd(f"{v21}codefirst_{m}+cf_cap{cap}.csv"), rd(f"{v20}tool_{m}+toolprompt_cap{cap}.csv")
            deg = rd(f"{v21}codefirst_{m}+cfctrl_cap{cap}.csv")
            print(f"  {lab:7s} cap {cap}: code-first {cf.acc.mean():.3f} vs natural {nat.acc.mean():.3f}: d {boot(cf.acc - nat.acc)} | tokens {cf.tokens_billed.mean():.0f} vs {nat.tokens_billed.mean():.0f}"
                  f" | degenerate control (invented output) acc {deg.acc.mean():.3f}")

    print("\n== Joint cost C = tokens + tool seconds / step + gamma * calls (token units): when does code-first stop paying? break-even gamma")
    out = {}
    for m, lab in models:
        for cap in (240, 600):
            nat, cf = rd(f"{v20}tool_{m}+toolprompt_cap{cap}.csv"), rd(f"{v21}codefirst_{m}+cf_cap{cap}.csv")
            c_n = nat.tokens_billed.mean() + nat.tool_seconds.mean() / args.step_s
            c_f = cf.tokens_billed.mean() + cf.tool_seconds.mean() / args.step_s
            be = (c_n - c_f) / (cf.calls.mean() - nat.calls.mean())
            out[f"{lab}/{cap}"] = dict(acc_nat=float(nat.acc.mean()), acc_cf=float(cf.acc.mean()), c0_nat=float(c_n), c0_cf=float(c_f), calls_cf=float(cf.calls.mean()),
                                       tool_s_per_call=float(cf.tool_seconds.mean() / cf.calls.mean()), breakeven_gamma=float(be))
            print(f"  {lab:7s} cap {cap}: acc {nat.acc.mean():.3f} vs {cf.acc.mean():.3f} | C(gamma=0) {c_n:.0f} vs {c_f:.0f} | calls {cf.calls.mean():.2f} | tool s/call {cf.tool_seconds.mean() / cf.calls.mean():.2f} | break-even gamma {be:.0f}")
    if args.json:
        import json
        json.dump(out, open(args.json, "w"), indent=1)

    print("\n== s1-style 'Wait' at cap 600 (acc_first = no extension, acc = after up to 2 Waits), 300 problems")
    for m, lab in models:
        try:
            w = rd(f"{v21}wait_{m}+wait_cap600.csv")
        except FileNotFoundError:
            continue
        print(f"  {lab:7s}: acc {w.acc_first.mean():.3f} -> {w.acc.mean():.3f} d {boot(w.acc - w.acc_first)} | tokens {w.tok_first.mean():.0f} -> {w.tokens_billed.mean():.0f}"
              f" | fixed {int(((w.acc == 1) & (w.acc_first == 0)).sum())} broke {int(((w.acc == 0) & (w.acc_first == 1)).sum())}")


if __name__ == "__main__":
    main()
