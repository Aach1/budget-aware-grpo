"""GRPO training (LoRA r=16 on all attention/MLP projections, fp16 base, beta=0 so no reference model).
Reward = accuracy - lambda_b * max(0, cost/budget - 1), cost = alpha*tokens + beta*wall-clock + gamma*tool calls; one budget level is stated in each training prompt.
Resumes from the last checkpoint in --out-dir; the final adapter is saved to <out-dir>/final_adapter."""
import json
import os
import time

from .config import train_config_from_args, train_parser
from .data import build_train_dataset
from .reward import make_budget_reward


def main(argv=None):
    cfg = train_config_from_args(train_parser().parse_args(argv))
    t_start = time.time()
    os.makedirs(cfg.out_dir, exist_ok=True)
    json.dump(cfg.as_dict(), open(os.path.join(cfg.out_dir, "train_config.json"), "w"), indent=1)
    print("OUT_DIR=" + cfg.out_dir, flush=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained(cfg.model)
    tok.padding_side = "left"
    train_ds = build_train_dataset(cfg.seed, cfg.levels, cfg.n_train, cfg.hard_cap, cfg.echo)
    print(train_ds[0]["prompt"][1]["content"][:200], "->", train_ds[0]["answer"], flush=True)
    reward = make_budget_reward(tok, cfg.levels, cfg.controller, cfg.fixed_lambda, cfg.hard_cap, cfg.ref_tokens,
                                ctrl_path=os.path.join(cfg.out_dir, "ctrl_bank.json"),
                                alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma, num_generations=cfg.num_generations)

    class TimeGuard(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if time.time() - t_start > cfg.max_hours * 3600:
                control.should_save = True
                control.should_training_stop = True
            return control

    args = GRPOConfig(
        output_dir=cfg.out_dir, learning_rate=cfg.lr, max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_bs, gradient_accumulation_steps=cfg.grad_accum,
        num_generations=cfg.num_generations, max_completion_length=cfg.max_completion_length,
        beta=0.0,                                  # no KL -> no reference model in memory
        fp16=True, gradient_checkpointing=True,
        logging_steps=1, save_steps=cfg.save_steps, save_total_limit=2,
        report_to="none", seed=cfg.seed,
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    base = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float16)
    base.enable_input_require_grads()
    policy = get_peft_model(base, peft_cfg)
    trainer = GRPOTrainer(model=policy, args=args, reward_funcs=[reward], train_dataset=train_ds,
                          processing_class=tok, callbacks=[TimeGuard()])

    last = get_last_checkpoint(cfg.out_dir)
    if last and int(last.rsplit("-", 1)[-1]) >= cfg.max_steps:
        print(f"Found finished run at {last}; skipping training (use a new --out-dir for a new experiment).", flush=True)
    else:
        print("resuming from:", last, flush=True)
        trainer.train(resume_from_checkpoint=last)
        trainer.save_model(os.path.join(cfg.out_dir, "final_adapter"))
    print("training done; adapter:", os.path.join(cfg.out_dir, "final_adapter"), flush=True)


if __name__ == "__main__":
    main()
