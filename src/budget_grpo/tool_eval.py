"""Stage 1 evaluation: tool-use rollouts (see tools.py) for ONE model, every problem at every cap. Evaluation only.
  python -m budget_grpo.tool_eval --tag base+tool --max-calls 3 --out-dir eval/tools --n 300 --levels 0.4,1.0
  python -m budget_grpo.tool_eval --tag base+toolprompt --max-calls 0 ...      (control: same prompt, code never executed)
Writes tool_<tag>_cap<cap>.csv (one row per problem; the CSV is written last and is the resume marker) and tool_<tag>_cap<cap>.jsonl (full transcripts)."""
import json
import os
import time
from dataclasses import dataclass

import pandas as pd

from .config import EvalConfig, eval_parser
from .evaluate import HFGenerator, load_eval_model
from .prompts import cap_for
from .tools import make_tool_messages, run_tool_rollouts, score_tool_rollout
from .utils import atomic_csv, resolve_adapter


@dataclass
class ToolEvalConfig(EvalConfig):
    max_calls: int = 3                  # 0 = prompt-only control (code never executed)
    tool_timeout: float = 3.0
    max_output_chars: int = 400
    protocol: str = "tags"              # "tags" (<code>) or "fence" (native ```python / ```output)


class ToolGenerator(HFGenerator):
    """HFGenerator that can stop at a string (the closing </code> tag). Subclassed so that evaluate.py stays untouched."""

    def generate(self, texts, label, max_new, sample=False, stop_strings=None):
        import gc
        torch = self.torch
        res, i, t0 = [], 0, time.time()
        kw = dict(do_sample=False)
        if stop_strings:
            kw.update(stop_strings=list(stop_strings), tokenizer=self.tok)
        while i < len(texts):
            try:
                enc = self.tok(texts[i:i + self.bs], return_tensors="pt", padding=True).to(self.device)
                plen = enc["input_ids"].shape[1]
                with torch.no_grad():
                    out = self.model.generate(**enc, max_new_tokens=max_new, use_cache=True, **kw)
                for j in range(out.shape[0]):
                    g = out[j, plen:].tolist()
                    pos = next((p for p, t in enumerate(g) if t in self.eos), None)
                    res.append((self.tok.decode(g if pos is None else g[:pos], skip_special_tokens=True), pos is not None))
                i += self.bs
                print(f"  [{label}] {min(i, len(texts))}/{len(texts)} | {(time.time() - t0) / 60:.1f} min", flush=True)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if self.bs == 1:
                    raise
                self.bs = max(1, self.bs // 2)
                print(f"  CUDA OOM -> batch size {self.bs}", flush=True)
        return res


def csv_path(cfg, level):
    return os.path.join(cfg.out_dir, f"tool_{cfg.tag}_cap{cap_for(level, cfg.ref_tokens)}.csv")


def eval_cap_tools(cfg, gen, tok, questions, golds, level):
    cap = cap_for(level, cfg.ref_tokens)
    prompts = [tok.apply_chat_template(make_tool_messages(q, level, cfg.hard_cap, cfg.echo, cfg.ref_tokens, cfg.protocol), add_generation_prompt=True, tokenize=False) for q in questions]
    S = run_tool_rollouts(gen, tok, prompts, cap, cfg.max_calls, f"{cfg.tag} cap {cap}", cfg.tool_timeout, cfg.max_output_chars, protocol=cfg.protocol)
    rows = [dict(model=cfg.tag, cap=cap, pid=cfg.start + i, **score_tool_rollout(s, g, cfg.protocol)) for i, (s, g) in enumerate(zip(S, golds))]
    with open(os.path.join(cfg.out_dir, f"tool_{cfg.tag}_cap{cap}.jsonl"), "w") as f:
        for r, s, g in zip(rows, S, golds):
            f.write(json.dumps(dict(pid=r["pid"], gold=g, text=s["text"])) + "\n")
    atomic_csv(pd.DataFrame(rows), csv_path(cfg, level))


def run_eval(cfg, gen, tok, questions, golds, levels):
    os.makedirs(cfg.out_dir, exist_ok=True)
    for lv in levels:
        eval_cap_tools(cfg, gen, tok, questions, golds, lv)


def main(argv=None):
    p = eval_parser()
    p.add_argument("--max-calls", type=int, default=3)
    p.add_argument("--tool-timeout", type=float, default=3.0)
    p.add_argument("--max-output-chars", type=int, default=400)
    p.add_argument("--protocol", choices=["tags", "fence"], default="tags")
    a = p.parse_args(argv)
    cfg = ToolEvalConfig(**{k: getattr(a, k) for k in ToolEvalConfig.__dataclass_fields__}).validate()
    cfg.adapter = resolve_adapter(cfg.adapter)
    os.makedirs(cfg.out_dir, exist_ok=True)
    json.dump(cfg.as_dict(), open(os.path.join(cfg.out_dir, f"toolconfig_{cfg.tag}.json"), "w"), indent=1)
    print(f"TOOL EVAL {cfg.tag}: caps {[cap_for(l, cfg.ref_tokens) for l in cfg.levels]} | n={cfg.n} start={cfg.start} | max_calls={cfg.max_calls} protocol={cfg.protocol} | adapter={cfg.adapter or 'none'}", flush=True)
    todo = [lv for lv in cfg.levels if not os.path.exists(csv_path(cfg, lv))]
    if todo:
        import torch
        from transformers import AutoTokenizer
        from .data import load_eval_problems
        tok = AutoTokenizer.from_pretrained(cfg.model)
        tok.padding_side = "left"
        questions, golds = load_eval_problems(cfg.slice, cfg.start, cfg.n)
        gen = ToolGenerator(load_eval_model(cfg), tok, cfg.batch_size)
        run_eval(cfg, gen, tok, questions, golds, todo)
    else:
        print("all caps already done, nothing to generate", flush=True)
    d = pd.concat([pd.read_csv(csv_path(cfg, lv)) for lv in cfg.levels])
    print(d.groupby("cap")[["acc", "tokens_billed", "truncated", "calls", "tool_seconds", "tool_errors", "code_attempts", "fenced"]].mean().round(3), flush=True)


if __name__ == "__main__":
    main()
