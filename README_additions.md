## Extensions: tool use, joint cost, wall-clock (notebooks v20-v24)

Beyond the token-only headline, we tested (all negative or null, reported with intervals; see [`docs/EXTENSIONS_V20_V24.md`](docs/EXTENSIONS_V20_V24.md)):

- **Tool use** (code interpreter): use rate below the pre-set gate; forced code-first is worse than the trained policy at cap 600.
- **s1-style "Wait"**: no accuracy gain at up to +87% tokens.
- **Joint cost** `C = alpha*tokens + beta*wall-clock + gamma*tool calls` (`--alpha/--beta/--gamma`): a straggler-aware wall-clock term (beta) is indistinguishable from a matched token-only penalty; gamma needs tool-aware training (not built).
- **Measured latency**: the trained model's wall-clock saving follows its token saving.

Reproduce the analyses with `python scripts/analyze_stage1_tools.py` and `python scripts/analyze_joint_cost.py`.
