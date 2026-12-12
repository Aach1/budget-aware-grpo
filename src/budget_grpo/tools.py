"""Stage 1 (tool feasibility): a sandboxed Python tool and a tool-use rollout loop (evaluation only; no training).

Two text protocols (no dependence on chat-template tool support):
  "tags"  the model may write `<code> ... </code>`; generation stops at `</code>`, the code runs, the output is appended as `<output> ... </output>`.
  "fence" Qwen's native tool-integrated style: a ```python block followed by an ```output block. Generation stops at "```output", the code runs, and the REAL
          output replaces the output the model would otherwise invent. (Stage 1 found that the model writes ```python fences in 15-26% of responses and
          hallucinates the ```output block, but almost never uses `<code>` tags.)
COST: only MODEL-generated tokens count (code included, tool output excluded); the hard cap applies to them. Calls, tool seconds and tool errors are recorded.

SECURITY: the sandbox is NOT a security boundary. It uses a subprocess with CPU / memory / file-size limits, a timeout, an empty environment and a
soft network block (`socket` import disabled). Run it on a throw-away machine (a Kaggle session), never on a machine with credentials or data you care about.
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from .answers import correct, last_boxed, to_val
from .prompts import make_messages, system_prompt

TOOL_INSTRUCTIONS = (" You may use Python to compute: write code between <code> and </code> and print() the result; the printed output is "
                     "returned to you between <output> and </output>, then you continue. Give the final answer as \\boxed{}.")
STOP = "</code>"
NUM = re.compile(r"-?\d[\d,]*\.?\d*")
FENCE_INSTRUCTIONS = (" Please integrate natural language reasoning with programs: write Python in a ```python block and print() the result; the interpreter's "
                      "result is returned in an ```output block. Put the final answer within \\boxed{}.")
FENCE_STOP = "```output"


def tool_system_prompt(hard_cap=True, protocol="tags"):
    return system_prompt(hard_cap) + (FENCE_INSTRUCTIONS if protocol == "fence" else TOOL_INSTRUCTIONS)


def make_tool_messages(question, level, hard_cap=True, echo=True, ref_tokens=600, protocol="tags"):
    msgs = make_messages(question, level, hard_cap, echo, False, ref_tokens)
    msgs[0] = dict(msgs[0], content=tool_system_prompt(hard_cap, protocol))
    return msgs


def last_code_block(text):
    """The code of a `<code>...</code>` block that ends the text (what a stop at `</code>` leaves), else None."""
    m = re.search(r"<code>(.*?)</code>\s*$", text, re.S)
    if not m:
        return None
    code = m.group(1).strip("\n")
    code = re.sub(r"^\s*```(?:python)?\s*\n", "", code)
    return re.sub(r"\n\s*```\s*$", "", code)


def last_fenced_block(text):
    """The code of a ```python block that is immediately followed by the trailing "```output" (what a stop at "```output" leaves), else None."""
    m = re.search(r"```python\s*\n(.*?)```\s*```output\s*$", text, re.S)
    return m.group(1).strip("\n") if m else None


PROTOCOLS = {
    "tags": dict(stop=STOP, parse=last_code_block, fmt=lambda out: f"\n<output>\n{out}\n</output>\n", out_re=r"<output>\n(.*?)\n</output>", marker="<code>"),
    "fence": dict(stop=FENCE_STOP, parse=last_fenced_block, fmt=lambda out: f"\n{out}\n```\n", out_re=r"```output\n(.*?)\n```", marker="```python"),
}


_WRAPPER = """import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
sys.modules['socket'] = None
_src = open(sys.argv[1]).read()
exec(compile(_src, 'snippet', 'exec'), {{'__name__': '__main__'}})
"""


def run_code(code, timeout=3.0, max_chars=400, mem_mb=2048):
    """-> dict(output, error, seconds, timed_out). Output = stdout, plus the last stderr line if the code failed; truncated to max_chars."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        user, wrap = os.path.join(d, "user.py"), os.path.join(d, "wrap.py")
        open(user, "w").write(code)
        open(wrap, "w").write(_WRAPPER.format(cpu=int(timeout) + 1, mem=mem_mb << 20))
        try:
            p = subprocess.run([sys.executable, "-I", wrap, user], capture_output=True, text=True, timeout=timeout, cwd=d,
                               env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
            out, err, timed_out = p.stdout, p.returncode != 0, False
            if err:
                tail = [l for l in p.stderr.strip().splitlines() if l.strip()]
                out = out + (tail[-1] if tail else f"Error: exit code {p.returncode}")
        except subprocess.TimeoutExpired:
            out, err, timed_out = f"TimeoutError: exceeded {timeout:g}s", True, True
    out = out.strip()
    if len(out) > max_chars:
        out = out[:max_chars] + "..."
    return dict(output=out, error=err, seconds=time.perf_counter() - t0, timed_out=timed_out)


def _ntok(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def run_tool_rollouts(gen, tok, prompts, cap, max_calls, label="tool", timeout=3.0, max_chars=400, workers=8, exec_fn=None, protocol="tags"):
    """Greedy tool-use rollouts under a hard cap on MODEL tokens. max_calls=0 is the prompt-only control: the same prompt, code is never executed.
    gen.generate(texts, label, max_new, stop_strings=...) -> [(text, finished)]. Returns one dict per prompt with the full text and the cost record."""
    exec_fn = exec_fn or (lambda c: run_code(c, timeout, max_chars))
    P = PROTOCOLS[protocol]
    n = len(prompts)
    S = [dict(text="", used=0, calls=0, tool_seconds=0.0, tool_errors=0, code_tokens=0, oneliners=0, done=False, cut=False) for _ in range(n)]
    pool = ThreadPoolExecutor(max_workers=workers)
    for rnd in range(max_calls + 1):
        idx = [i for i in range(n) if not S[i]["done"] and S[i]["used"] < cap]
        if not idx:
            break
        last_round = rnd == max_calls
        max_new = max(cap - S[i]["used"] for i in idx)
        outs = gen.generate([prompts[i] + S[i]["text"] for i in idx], f"{label} round {rnd}", max_new, stop_strings=None if last_round else [P["stop"]])
        todo = []
        for i, (t, fin) in zip(idx, outs):
            s, room = S[i], cap - S[i]["used"]
            ids = tok(t, add_special_tokens=False)["input_ids"]
            if len(ids) > room:                                         # the budget ran out inside this round
                t, ids, s["cut"], s["done"] = tok.decode(ids[:room]), ids[:room], True, True
            elif not fin and len(ids) >= room:                          # generation stopped because the budget ran out, not because the model finished
                s["cut"], s["done"] = True, True
            s["text"] += t
            s["used"] += len(ids)
            block = None if (last_round or s["cut"]) else P["parse"](t)
            if block is None:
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
            s["text"] += P["fmt"](r["output"])
    pool.shutdown()
    for s in S:
        if not s["done"] and s["used"] >= cap:                          # budget exhausted right after a tool call
            s["cut"] = True
    return S


def score_tool_rollout(s, gold, protocol="tags"):
    """Cost and accuracy record of one rollout (see run_tool_rollouts). `fenced` = the response contains a ```python block (any protocol)."""
    text = s["text"]
    P = PROTOCOLS[protocol]
    pred = last_boxed(text)
    outs = " ".join(re.findall(P["out_re"], text, re.S))
    nums = {to_val(x.replace(",", "")) for x in NUM.findall(outs)} - {None}
    nums_all = NUM.findall(text)
    return dict(acc=float(correct(pred, gold)), acc_lenient=float(correct(pred if pred is not None else (nums_all[-1] if nums_all else None), gold)),
                tokens_raw=s["used"], tokens_billed=s["used"], truncated=float(s["cut"]), within_budget=float(not s["cut"]), forced=0.0,
                calls=s["calls"], tool_seconds=round(s["tool_seconds"], 4), tool_errors=s["tool_errors"], code_tokens=s["code_tokens"], oneliners=s["oneliners"],
                code_attempts=text.count(P["marker"]), fenced=int("```python" in text), answer_in_output=float(pred is not None and to_val(pred) in nums and to_val(pred) is not None))
