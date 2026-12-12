"""CPU test of the Stage-1c rollout loops (code-first and Wait) with a scripted generator and a toy tokenizer."""
import re
from budget_grpo.stage1c import run_codefirst_rollouts, run_wait_rollouts, score_wait, PREFILL
from budget_grpo.tools import score_tool_rollout

class Tok:                                   # whitespace-exact toy tokenizer: ids index a growing vocabulary
    def __init__(self): self.v, self.i = [], {}
    def __call__(self, text, add_special_tokens=False):
        out = []
        for m in re.findall(r"\S+|\s+", text):
            if m not in self.i: self.i[m] = len(self.v); self.v.append(m)
            out.append(self.i[m])
        return {"input_ids": out}
    def decode(self, ids): return "".join(self.v[i] for i in ids)

class Gen:                                   # script(prompt, stop, max_new) -> (text, finished)
    def __init__(self, script): self.script, self.calls = script, []
    def generate(self, texts, label, max_new, stop_strings=None):
        self.calls.append((len(texts), stop_strings))
        return [self.script(t, stop_strings, max_new) for t in texts]

def test_stage1c_rollouts():
    tok, checks = Tok(), []
    def chk(name, ok): checks.append((name, "PASS" if ok else "FAIL"))

    # --- codefirst: P0 writes code then answers; P1 never closes the fence (EOS); P2 runs out of budget inside the code; P3 answers after real output
    def cf_script(prompt, stop, max_new):
        q = prompt.split("Q:")[1].split("\n")[0].strip()
        if "```output" not in prompt:            # round 0
            if q == "p1": return ("print(1) and no fence at all", True)
            if q == "p2": return ("x = [" + " ".join(["1,"] * 400) + "]\n```", False)
            return ("print(6*7)\n```\n\nextra text the model wrote past the stop", False) if stop else ("print(6*7)\n```\n```output\n999\n```\n\\boxed{999}", True)
        return ("The answer is \\boxed{42}.", True)
    prompts = [f"SYS Q: {q}\n" + "ASSIST\n" for q in ("p0", "p1", "p2", "p3")]
    prompts = [p.replace("ASSIST\n", "") + "ASSIST\n" for p in prompts]
    G = Gen(cf_script)
    S = run_codefirst_rollouts(G, tok, prompts, cap=100, max_calls=3, label="t", exec_fn=lambda c: dict(output=str(eval(c.split("(", 1)[1].rsplit(")", 1)[0])), error=False, seconds=0.01))
    chk("p0: one call, REAL output 42 inserted, extra text past the stop discarded", S[0]["calls"] == 1 and "```output\n42\n```" in S[0]["text"] and "extra text" not in S[0]["text"])
    chk("p0: starts with the prefill, model answer after the output is kept", S[0]["text"].startswith(PREFILL) and S[0]["text"].rstrip().endswith("\\boxed{42}."))
    chk("p0: answer scores correct under the fence scorer", score_tool_rollout(S[0], "42", "fence")["acc"] == 1.0)
    chk("p1: no closing fence -> no call, finished, not cut", S[1]["calls"] == 0 and S[1]["done"] and not S[1]["cut"])
    chk("p2: budget exhausted inside the code -> cut, no call", S[2]["cut"] and S[2]["calls"] == 0 and S[2]["used"] == 100)
    chk("p3 behaves like p0", S[3]["calls"] == 1)
    chk("billed tokens include the prefill and exclude the tool output", S[0]["used"] == sum(len(tok(x)["input_ids"]) for x in (PREFILL, "print(6*7)\n```", "The answer is \\boxed{42}.")))
    chk("round-0 stop is the closing fence, later rounds stop at ```output", G.calls[0][1] == ["```"] and G.calls[1][1] == ["```output"])
    G0 = Gen(cf_script)
    S0 = run_codefirst_rollouts(G0, tok, prompts[:1], cap=100, max_calls=0, label="c")
    chk("control (max_calls=0): no stop, no execution, invented 999 kept", S0[0]["calls"] == 0 and G0.calls[0][1] is None and "999" in S0[0]["text"])

    # --- wait: the second round changes a wrong answer to the right one; P1 hits the cap in round 0; P2 has no room left for "Wait"
    def w_script(prompt, stop, max_new):
        q = prompt.split("Q:")[1].split("\n")[0].strip()
        if q == "w1": return ("one two \\boxed{3}", True) if not prompt.rstrip().endswith("Wait") else (" hmm \\boxed{4}", True)
        if q == "w2": return ("a " * 200, False)
        return ("short \\boxed{4}", True)
    wp = [f"SYS Q: {q}\nASSIST\n" for q in ("w1", "w2", "w3")]
    S = run_wait_rollouts(Gen(w_script), tok, wp, cap=60, n_wait=1, label="w")
    r = [score_wait(s, "4") for s in S]
    chk("w1: wrong first answer fixed after Wait (acc_first 0 -> acc 1, changed, n_wait 1)", (r[0]["acc_first"], r[0]["acc"], r[0]["changed"], r[0]["n_wait"]) == (0.0, 1.0, 1.0, 1))
    chk("w1: billed tokens include the appended Wait", r[0]["tokens_billed"] > r[0]["tok_first"])
    chk("w2: cut in round 0 -> truncated, no Wait, tokens == cap", r[1]["truncated"] == 1.0 and r[1]["n_wait"] == 0 and r[1]["tokens_billed"] == 60)
    chk("w3: continues after Wait, answer unchanged", r[2]["n_wait"] == 1 and r[2]["changed"] == 0.0 and r[2]["acc"] == 1.0)
    S = run_wait_rollouts(Gen(w_script), tok, wp[2:], cap=3, n_wait=2, label="w")
    chk("no Wait appended when the cap leaves no room", S[0]["n_wait"] == 0)
    for n, s in checks: print(f"{s:5s} {n}")
    assert all(s == "PASS" for _, s in checks)
