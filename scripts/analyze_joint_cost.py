"""Joint-cost experiments (v22 = beta arms, v24 = matched token-only control + seed replication): the pre-registered decision rule, from results/.
  python scripts/analyze_joint_cost.py [--root results]
Greedy forced-answer files: final_<arm>+force_s<seed>_cap<N>.csv (600 problems); 8-sample files: maj_<arm>_s<seed>_cap<N>.csv (200 problems).
"""
import argparse
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
OUT = {}                                  # every interval printed below is also stored here (--json), so write-ups can reuse the exact numbers


def boot(x, n=5000, d=3, key=None):
    x = np.asarray(x, float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    if key:
        OUT[key] = [float(x.mean()), float(lo), float(hi)]
    return f"%+.{d}f [%+.{d}f, %+.{d}f]" % (x.mean(), lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--json", default="", help="also write all estimates and intervals to this file")
    args = ap.parse_args()
    R = args.root
    V22, V24 = f"{R}/joint_cost_v22/", f"{R}/joint_cost_v24/"
    g = lambda p: pd.read_csv(p).set_index("pid")
    force = {"ref1": V22 + "eval/final_ref+force_s1", "b10_1": V22 + "eval/final_beta0.1+force_s1", "b25_1": V22 + "eval/final_beta0.25+force_s1",
             "ref2": V24 + "eval/final_ref+force_s2", "ref3": V24 + "eval/final_ref+force_s3", "ref4": V24 + "eval/final_ref+force_s4",
             "b25_2": V24 + "eval/final_beta0.25+force_s2", "ctrl1": V24 + "eval/final_ctrl_a1.08+force_s1"}
    caps = (240, 420, 600)
    print("== mean raw tokens and accuracy (greedy, forced answer, 600 problems) at caps 240 / 420 / 600")
    tab = {}
    for k, p in force.items():
        d = [g(f"{p}_cap{c}.csv") for c in caps]
        tab[k] = [float(x.tokens_raw.mean()) for x in d]
        OUT[f"tokens/{k}"], OUT[f"acc/{k}"] = tab[k], [float(x.acc.mean()) for x in d]
        print(f"  {k:6s} tokens {[round(x, 1) for x in tab[k]]} acc {[round(x.acc.mean(), 3) for x in d]}")
    refs = np.array([tab[k] for k in ("ref1", "ref2", "ref3", "ref4")])
    OUT["seeds/mean"], OUT["seeds/sd"], OUT["seeds/range"] = refs.mean(0).tolist(), refs.std(0, ddof=1).tolist(), (refs.max(0) - refs.min(0)).tolist()
    print(f"  headline seeds 1-4: mean {refs.mean(0).round(1)} SD {refs.std(0, ddof=1).round(1)} range {(refs.max(0) - refs.min(0)).round(1)}   <- noise scale")

    print("\n== A. replication: beta0.25 seed 2 minus ref seed 2 (paired)")
    for c in caps:
        a, r = g(f"{force['b25_2']}_cap{c}.csv"), g(f"{force['ref2']}_cap{c}.csv")
        print(f"  cap {c}: d tokens {boot(a.tokens_raw - r.tokens_raw, d=1, key=f'A/tokens/{c}')} | d acc {boot(a.acc - r.acc, key=f'A/acc/{c}')}")
    print("\n== B. specificity: beta0.25 seed 1 minus matched token-only control (alpha=1.08, beta=0) seed 1; and control minus ref seed 1")
    for c in caps:
        a, k, r = (g(f"{force[x]}_cap{c}.csv") for x in ("b25_1", "ctrl1", "ref1"))
        print(f"  cap {c}: beta - control: tokens {boot(a.tokens_raw - k.tokens_raw, d=1, key=f'B/tokens/{c}')} acc {boot(a.acc - k.acc, key=f'B/acc/{c}')} || control - ref: tokens {boot(k.tokens_raw - r.tokens_raw, d=1, key=f'C/tokens/{c}')} acc {boot(k.acc - r.acc, key=f'C/acc/{c}')}")

    def grp(p):
        gg = pd.read_csv(p).groupby("pid")
        return pd.DataFrame(dict(gmax=gg.tokens_raw.max(), gmean=gg.tokens_raw.mean(), corr=gg.correct.mean())).assign(gap=lambda x: x.gmax - x.gmean)

    K = {"ref1": V22 + "eval_k8/maj_ref_s1", "b25_1": V22 + "eval_k8/maj_beta0.25_s1", "b10_1": V22 + "eval_k8/maj_beta0.1_s1",
         "ref2": V24 + "eval_k8/maj_ref_s2", "b25_2": V24 + "eval_k8/maj_beta0.25_s2", "ctrl1": V24 + "eval_k8/maj_ctrl_a1.08_s1"}
    print("\n== 8 sampled completions per problem (200 problems): group max, group mean, gap = max - mean (raw tokens)")
    for c in (240, 600):
        G = {k: grp(f"{p}_cap{c}.csv") for k, p in K.items()}
        for kk, v in G.items():
            OUT[f"k8/{c}/{kk}"] = [float(v.gmax.mean()), float(v.gmean.mean()), float(v.gap.mean())]
        print(f" cap {c}: " + "  ".join(f"{k}: max {v.gmax.mean():.0f} mean {v.gmean.mean():.0f} gap {v.gap.mean():.1f}" for k, v in G.items()))
        for name, a, b in (("A  beta0.25 s2 - ref s2", "b25_2", "ref2"), ("B  beta0.25 s1 - ctrl s1", "b25_1", "ctrl1"), ("   ctrl s1 - ref s1", "ctrl1", "ref1"), ("   beta0.1 s1 - ref s1", "b10_1", "ref1")):
            kk = f"k8/{c}/{a}-{b}"
            print(f"   {name}: d gmean {boot(G[a].gmean - G[b].gmean, d=1, key=kk + '/gmean')} | d gmax {boot(G[a].gmax - G[b].gmax, d=1, key=kk + '/gmax')} | d gap {boot(G[a].gap - G[b].gap, d=1, key=kk + '/gap')} | d sample acc {boot(G[a]['corr'] - G[b]['corr'], key=kk + '/acc')}")

    print("\n== measured latency, cap 600 (v22): seconds ratio vs ref")
    L = pd.concat([pd.read_csv(f"{V22}eval_lat/latency_v22_{n}_cap600.csv") for n in ("ref", "beta0.1", "beta0.25")])
    for n in ("beta0.1", "beta0.25"):
        for kind in ("greedy1", "sample8"):
            x = L[(L.model == "v22_ref") & (L.kind == kind)].set_index("pid").seconds
            y = L[(L.model == f"v22_{n}") & (L.kind == kind)].set_index("pid").seconds
            ids = x.index.intersection(y.index)
            xs, ys, m = x[ids].values, y[ids].values, len(ids)
            rs = [ys[i].sum() / xs[i].sum() for i in (rng.integers(0, m, m) for _ in range(3000))]
            OUT[f"lat/{n}/{kind}"] = [float(np.mean(rs)), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]
            print(f"  {n} {kind}: {np.mean(rs):.3f} [{np.percentile(rs, 2.5):.3f}, {np.percentile(rs, 97.5):.3f}]")
    print("\n== v22 (Stage 1) comparison, seed 1: beta0.25 minus ref (8 samples per problem, 200 problems)")
    for c in (240, 600):
        a, b = grp(f"{K['b25_1']}_cap{c}.csv"), grp(f"{K['ref1']}_cap{c}.csv")
        kk = f"k8/{c}/b25_1-ref1"
        print(f" cap {c}: d gmean {boot(a.gmean - b.gmean, d=1, key=kk + '/gmean')} | d gmax {boot(a.gmax - b.gmax, d=1, key=kk + '/gmax')} | d gap {boot(a.gap - b.gap, d=1, key=kk + '/gap')} | d sample acc {boot(a['corr'] - b['corr'], key=kk + '/acc')}")

    if args.json:
        import json
        json.dump(OUT, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
