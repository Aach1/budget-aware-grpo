"""Stage 1c (evaluation only, no training): three probes on top of Stage 1b.
  --mode codefirst  Code-FIRST tool use: the response is prefilled with "```python\\n" so EVERY problem writes code; generation stops at the closing fence
                    (so the code always runs, fixing Stage 1b's missed executions), the REAL output is inserted, the model continues. --max-calls 0 = control
                    (same prefill, code never executed, the model invents the output). Prefill tokens are billed; the inserted "```output" scaffolding is not.
  --mode wait       s1-style budget forcing: when the model finishes before the cap, append "\\nWait" and let it continue (up to --n-wait times, within the cap).
                    One run gives both arms: acc_first (= no extension, same greedy text) and acc (after extension), paired by problem.
  --mode latency    Measured wall-clock per problem (batch 1 greedy, and --k parallel samples) to compare with the cost model in cost_model.py.
Cost = MODEL tokens only (tool output excluded), as in tools.py. Writes <mode>_<tag>_cap<cap>.csv (resume marker, written last) and .jsonl (transcripts).
  python -m budget_grpo.stage1c --mode codefirst --tag base+cf --max-calls 3 --out-dir eval21 --n 300 --levels 0.4,1.0
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .answers import correct, last_boxed, to_val
from .prompts import cap_for, make_messages
from .tools import PROTOCOLS, make_tool_messages, run_code, score_tool_rollout, _ntok

PREFILL, CODE_STOP, WAIT, MIN_ROOM = "```python\n", "```", "\nWait", 20


def _new_state(text="", used=0):
    return dict(text=text, used=used, calls=0, tool_seconds=0.0, tool_errors=0, code_tokens=0, oneliners=0, done=False, cut=False)


def _clip(tok, t, room):
    """-> (text, n_tokens, was_cut): the text clipped to `room` tokens."""
    ids = tok(t, add_special_tokens=False)["input_ids"]
    return (tok.decode(ids[:room]), room, True) if len(ids) > room else (t, len(ids), False)


def run_codefirst_rollouts(gen, tok, prompts, cap, max_calls, label, timeout=3.0, max_chars=400, workers=8, exec_fn=None):
    """Greedy code-first rollouts under a hard cap on MODEL tokens (see module docstring). gen.generate(texts, label, max_new, stop_strings=...) -> [(text, finished)]."""
    exec_fn = exec_fn or (lambda c: run_code(c, timeout, max_chars))
    F = PROTOCOLS["fence"]
    S = [_new_state(PREFILL, _ntok(tok, PREFILL)) for _ in prompts]
    pool = ThreadPoolExecutor(max_workers=workers)
    for rnd in range(max_calls + 1):
        idx = [i for i, s in enumerate(S) if not s["done"] and s["used"] < cap]
        if not idx:
            break
        last = rnd == max_calls
        stop = None if last else [CODE_STOP if rnd == 0 else F["stop"]]
        outs = gen.generate([prompts[i] + S[i]["text"] for i in idx], f"{label} round {rnd}", max(cap - S[i]["used"] for i in idx), stop_strings=stop)
        todo = []
        for i, (t, fin) in zip(idx, outs):
            s, room, block = S[i], cap - S[i]["used"], None
            if rnd == 0 and not last:                                  # the first closing fence ends the prefilled code block
                j = t.find(CODE_STOP)
                if j >= 0:
                    block, t = t[:j].strip("\n"), t[:j + len(CODE_STOP)]
            t, n, cut = _clip(tok, t, room)
            if cut or (not fin and n >= room):                         # the budget ran out inside this round
                s["cut"] = s["done"] = True
            s["text"] += t
            s["used"] += n
            if rnd > 0 and not last and not s["cut"]:
                block = F["parse"](t)
            if block is None or s["cut"] or last:
                s["done"] = True
            else:
                todo.append((i, block))
        for (i, block), r in zip(todo, pool.map(exec_fn, [b for _, b in todo])):
            s = S[i]
            s["calls"] += 1
            s["tool_seconds"] += r["seconds"]
            s["tool_errors"] += int(r["error"])
            s["code_tokens"] += _ntok(tok, block)
            s["oneliners"] += int("\n" not in block.strip())
            s["text"] += f"\n```output\n{r['output']}\n```\n" if rnd == 0 else F["fmt"](r["output"])
    pool.shutdown()
    for s in S:
        if not s["done"] and s["used"] >= cap:
            s["cut"] = True
    return S


def run_wait_rollouts(gen, tok, prompts, cap, n_wait, label):
    """Greedy rollouts; after each natural finish, append "\\nWait" and continue (<= n_wait times, within the cap). Records the answer after round 0 (= no extension)."""
    w_n = _ntok(tok, WAIT)
    S = [dict(text="", used=0, done=False, cut=False, n_wait=0, first_text=None, first_used=0) for _ in prompts]
    for rnd in range(n_wait + 1):
        idx = [i for i, s in enumerate(S) if not s["done"] and s["used"] < cap]
        if not idx:
            break
        outs = gen.generate([prompts[i] + S[i]["text"] for i in idx], f"{label} round {rnd}", max(cap - S[i]["used"] for i in idx))
        for i, (t, fin) in zip(idx, outs):
            s = S[i]
            t, n, cut = _clip(tok, t, cap - s["used"])
            s["text"] += t
            s["used"] += n
            if cut or not fin:                                         # no natural finish: the budget ran out
                s["cut"] = s["done"] = True
            if rnd == 0:
                s["first_text"], s["first_used"] = s["text"], s["used"]
            if s["done"]:
                continue
            if rnd < n_wait and s["used"] + w_n + MIN_ROOM < cap:
                s["text"] += WAIT
                s["used"] += w_n
                s["n_wait"] += 1
            else:
                s["done"] = True
    return S


def score_wait(s, gold):
    first, final = last_boxed(s["first_text"]), last_boxed(s["text"])
    fv, lv = to_val(first) if first is not None else None, to_val(final) if final is not None else None
    return dict(acc_first=float(correct(first, gold)), tok_first=s["first_used"], acc=float(correct(final, gold)), tokens_billed=s["used"],
                n_wait=s["n_wait"], truncated=float(s["cut"]), changed=float(fv != lv))


def run_latency(cfg, gen, tok, questions, level):
    """Measured seconds per problem: greedy batch 1, and cfg.k parallel samples (the batch runs until the longest sample ends). First 2 problems = warm-up, dropped."""
    torch, cap = gen.torch, cap_for(level, cfg.ref_tokens)
    prompts = [tok.apply_chat_template(make_messages(q, level, cfg.hard_cap, cfg.echo, False, cfg.ref_tokens), add_generation_prompt=True, tokenize=False) for q in questions]

    def timed(enc, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = gen.model.generate(**enc, max_new_tokens=cap, use_cache=True, **kw)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    def n_tok(row):
        g = row.tolist()
        return next((p for p, t in enumerate(g) if t in gen.eos), len(g))

    torch.manual_seed(0)
    rows = []
    for j, p in enumerate(prompts):
        enc = tok(p, return_tensors="pt").to(gen.device)
        plen = enc["input_ids"].shape[1]
        out, dt = timed(enc, do_sample=False)
        r1 = dict(kind="greedy1", prompt_tokens=plen, tokens=n_tok(out[0, plen:]), mean_tokens=n_tok(out[0, plen:]), seconds=dt)
        out, dt = timed(enc, do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=cfg.k)
        ns = [n_tok(r[plen:]) for r in out]
        rk = dict(kind=f"sample{cfg.k}", prompt_tokens=plen, tokens=max(ns), mean_tokens=sum(ns) / len(ns), seconds=dt)
        if j >= 2:
            rows += [dict(model=cfg.tag, cap=cap, pid=cfg.start + j, **r) for r in (r1, rk)]
        if (j + 1) % 8 == 0:
            print(f"  [{cfg.tag} latency] {j + 1}/{len(prompts)}", flush=True)
    return rows


def _config_class():
    from dataclasses import dataclass

    from .config import EvalConfig

    @dataclass
    class Stage1cConfig(EvalConfig):
        mode: str = "codefirst"
        max_calls: int = 3
        n_wait: int = 2
        k: int = 8
        tool_timeout: float = 3.0
        max_output_chars: int = 400

    return Stage1cConfig


def csv_path(cfg, level):
    return os.path.join(cfg.out_dir, f"{cfg.mode}_{cfg.tag}_cap{cap_for(level, cfg.ref_tokens)}.csv")


def eval_cap(cfg, gen, tok, questions, golds, level):
    from .utils import atomic_csv
    cap = cap_for(level, cfg.ref_tokens)
    label = f"{cfg.tag} cap {cap}"
    texts = None
    if cfg.mode == "latency":
        rows = run_latency(cfg, gen, tok, questions, level)
    elif cfg.mode == "codefirst":
        prompts = [tok.apply_chat_template(make_tool_messages(q, level, cfg.hard_cap, cfg.echo, cfg.ref_tokens, "fence"), add_generation_prompt=True, tokenize=False) for q in questions]
        S = run_codefirst_rollouts(gen, tok, prompts, cap, cfg.max_calls, label, cfg.tool_timeout, cfg.max_output_chars)
        rows = [dict(model=cfg.tag, cap=cap, pid=cfg.start + i, **score_tool_rollout(s, g, "fence")) for i, (s, g) in enumerate(zip(S, golds))]
        texts = [s["text"] for s in S]
    else:
        prompts = [tok.apply_chat_template(make_messages(q, level, cfg.hard_cap, cfg.echo, False, cfg.ref_tokens), add_generation_prompt=True, tokenize=False) for q in questions]
        S = run_wait_rollouts(gen, tok, prompts, cap, cfg.n_wait, label)
        rows = [dict(model=cfg.tag, cap=cap, pid=cfg.start + i, **score_wait(s, g)) for i, (s, g) in enumerate(zip(S, golds))]
        texts = [s["text"] for s in S]
    if texts:
        with open(os.path.join(cfg.out_dir, f"{cfg.mode}_{cfg.tag}_cap{cap}.jsonl"), "w") as f:
            for r, t, g in zip(rows, texts, golds):
                f.write(json.dumps(dict(pid=r["pid"], gold=g, text=t)) + "\n")
    atomic_csv(pd.DataFrame(rows), csv_path(cfg, level))


def main(argv=None):
    from .config import eval_parser
    from .utils import resolve_adapter
    p = eval_parser()
    p.add_argument("--mode", choices=["codefirst", "wait", "latency"], required=True)
    p.add_argument("--max-calls", type=int, default=3)
    p.add_argument("--n-wait", type=int, default=2)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--tool-timeout", type=float, default=3.0)
    p.add_argument("--max-output-chars", type=int, default=400)
    a = p.parse_args(argv)
    C = _config_class()
    cfg = C(**{k: getattr(a, k) for k in C.__dataclass_fields__}).validate()
    cfg.adapter = resolve_adapter(cfg.adapter)
    os.makedirs(cfg.out_dir, exist_ok=True)
    json.dump(cfg.as_dict(), open(os.path.join(cfg.out_dir, f"stage1cconfig_{cfg.mode}_{cfg.tag}.json"), "w"), indent=1)
    print(f"STAGE1C {cfg.mode} {cfg.tag}: caps {[cap_for(l, cfg.ref_tokens) for l in cfg.levels]} | n={cfg.n} | max_calls={cfg.max_calls} n_wait={cfg.n_wait} | adapter={cfg.adapter or 'none'}", flush=True)
    todo = [lv for lv in cfg.levels if not os.path.exists(csv_path(cfg, lv))]
    if todo:
        from transformers import AutoTokenizer

        from .data import load_eval_problems
        from .evaluate import load_eval_model
        from .tool_eval import ToolGenerator
        tok = AutoTokenizer.from_pretrained(cfg.model)
        tok.padding_side = "left"
        questions, golds = load_eval_problems(cfg.slice, cfg.start, cfg.n)
        gen = ToolGenerator(load_eval_model(cfg), tok, cfg.batch_size)
        for lv in todo:
            eval_cap(cfg, gen, tok, questions, golds, lv)
    else:
        print("all caps already done", flush=True)
    d = pd.concat([pd.read_csv(csv_path(cfg, lv)) for lv in cfg.levels])
    print(d.drop(columns=["model", "pid"]).groupby(["cap", "kind"] if cfg.mode == "latency" else "cap").mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
