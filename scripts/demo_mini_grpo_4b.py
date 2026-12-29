#!/usr/bin/env python3
"""Stage 4 Mini GRPO Phase B: Real GRPO math & 1-step online policy-gradient demo on 1x RTX 4090.

Reads a group of N online LIBERO rollout episodes sampled from the SAME initial state:
  1. Reports binary terminal rewards r_i in {0.0, 1.0} and runs Fast-RUA's REAL
     `InitialStateSampling` (src/fast_rua/trainer/initial_state_sampling.py) to demonstrate
     adaptive downweighting & recovery probes.
  2. Checks DAPO zero-variance group filtering (std == 0 -> group skipped in real RL).
  3. Builds multi-turn trajectories with exact `response_mask` (1 = ONLY assistant generated
     tokens across all turns; 0 = system, user, tool stdout, and robot.look() images).
  4. Computes GRPO group advantages A_i = (r_i - mean(r)) / (std(r) + eps) and runs 1 real
     REINFORCE/GRPO policy-gradient update on Fast-RUA-4B-SFT (last 4 LM layers, frozen ViT,
     selective logits_to_keep) without overwriting disk weights, printing BEFORE vs AFTER
     mean log-prob per trajectory!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, "/data/maxlium/RUA_test/Fast-RUA/src")
from fast_rua.trainer.initial_state_sampling import InitialStateSampling  # noqa: E402

MODEL_DIR = Path("/data/maxlium/RUA_test/.fast_rua_state/models/Fast-RUA-4B-SFT")
ROLLOUT_ROOT = Path("/data/maxlium/RUA_test/.fast_rua_state/outputs/mini_grpo_rollouts")


def build_multiturn_trajectory(ep_dir: Path, processor, max_tokens: int = 16000) -> dict:
    """Convert one rollout episode directory into a multi-turn token sequence with exact response_mask."""
    result = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
    transcript = json.loads((ep_dir / "transcript.json").read_text(encoding="utf-8"))

    # Collect clean messages and images from transcript (matching rua_harness format)
    # Note: transcript["messages"] uses {"type": "image", "picture": N} or data_url; pictures/ holds pic_NNN.jpg
    pic_files = {p.name: p for p in (ep_dir / "pictures").glob("*")} if (ep_dir / "pictures").is_dir() else {}

    def resolve_pic(part: dict) -> Path | None:
        for key in ("file", "path"):
            if key in part:
                cand = ep_dir / part[key]
                if cand.is_file():
                    return cand
                cand2 = ep_dir / "pictures" / Path(part[key]).name
                if cand2.is_file():
                    return cand2
        if "picture" in part:
            n = int(part["picture"])
            for pat in (f"{n:03d}.jpg", f"{n:04d}.jpg", f"pic_{n:03d}.jpg", f"{n}.jpg", f"{n:03d}.png"):
                if pat in pic_files:
                    return pic_files[pat]
            # Fallback: match prefix
            for name, p in sorted(pic_files.items()):
                if name.startswith(f"{n:03d}") or name.startswith(f"p{n:03d}") or name.startswith(f"{n}_"):
                    return p
        return None

    clean_msgs = []
    images = []
    raw_msgs = transcript if isinstance(transcript, list) else transcript.get("messages", [])
    for m in raw_msgs:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        nm: dict = {"role": role}
        content = m.get("content")
        if isinstance(content, list):
            new_parts = []
            for p in content:
                if isinstance(p, dict) and (p.get("type") in ("image", "image_url") or "picture" in p):
                    pp = resolve_pic(p)
                    if pp is not None:
                        images.append(Image.open(pp).convert("RGB"))
                        new_parts.append({"type": "image"})
                    else:
                        new_parts.append({"type": "text", "text": "[picture omitted]"})
                elif isinstance(p, dict) and p.get("type") == "text":
                    new_parts.append({"type": "text", "text": p.get("text", "")})
                elif isinstance(p, str):
                    new_parts.append({"type": "text", "text": p})
            nm["content"] = new_parts
        else:
            nm["content"] = content if content is not None else ""
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"code": args}
                tcs.append({"id": tc.get("id", "call_0"), "type": "function",
                            "function": {"name": fn.get("name", "python"), "arguments": args}})
            nm["tool_calls"] = tcs
        if role == "tool" and m.get("tool_call_id"):
            nm["tool_call_id"] = m["tool_call_id"]
        clean_msgs.append(nm)

    # Keep only complete prefix up to last assistant turn (so trajectory ends with policy action)
    while clean_msgs and clean_msgs[-1]["role"] != "assistant":
        # pop trailing tool/user after last assistant, and drop its images if any
        popped = clean_msgs.pop()
        if isinstance(popped.get("content"), list):
            n_img = sum(1 for p in popped["content"] if isinstance(p, dict) and p.get("type") == "image")
            if n_img:
                images = images[:-n_img]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "python",
                "description": "Run Python code in the persistent robot session.",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            },
        }
    ]
    full_text = processor.apply_chat_template(
        clean_msgs, tools=tools, enable_thinking=False, tokenize=False, add_generation_prompt=False
    )
    batch = dict(processor(text=[full_text], images=images or None, return_tensors="pt", padding=False))
    ids = batch["input_ids"][0]
    if len(ids) > max_tokens:
        # Trim to earliest prefix of assistant turns that fits comfortably on single 24GB 4090
        while len(clean_msgs) > 3 and len(ids) > max_tokens:
            # Drop last turn (assistant + preceding tool/user)
            popped = clean_msgs.pop()
            if isinstance(popped.get("content"), list):
                n_img = sum(1 for p in popped["content"] if isinstance(p, dict) and p.get("type") == "image")
                if n_img:
                    images = images[:-n_img]
            while clean_msgs and clean_msgs[-1]["role"] != "assistant":
                popped = clean_msgs.pop()
                if isinstance(popped.get("content"), list):
                    n_img = sum(1 for p in popped["content"] if isinstance(p, dict) and p.get("type") == "image")
                    if n_img:
                        images = images[:-n_img]
            full_text = processor.apply_chat_template(
                clean_msgs, tools=tools, enable_thinking=False, tokenize=False, add_generation_prompt=False
            )
            batch = dict(processor(text=[full_text], images=images or None, return_tensors="pt", padding=False))
            ids = batch["input_ids"][0]

    # Build multi-turn response_mask:
    #   1 = ONLY tokens generated by the policy (after `<|im_start|>assistant\n<think>\n\n</think>\n\n` up to `<|im_end|>`)
    #   0 = system, user, images, tool stdout, and empty thinking headers!
    tok = processor.tokenizer
    start_id = tok.convert_tokens_to_ids("<|im_start|>")
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_header = tok.encode("assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    asst_short = tok.encode("assistant\n", add_special_tokens=False)

    tokens = ids.tolist()
    response_mask = torch.zeros_like(ids, dtype=torch.bool)
    n_asst_spans = 0
    i = 0
    while i < len(tokens):
        if tokens[i] == start_id:
            if tokens[i + 1 : i + 1 + len(asst_header)] == asst_header:
                body_start = i + 1 + len(asst_header)
                end_pos = tokens.index(end_id, body_start) + 1
                response_mask[body_start:end_pos] = True
                n_asst_spans += 1
                i = end_pos
                continue
            elif tokens[i + 1 : i + 1 + len(asst_short)] == asst_short:
                body_start = i + 1 + len(asst_short)
                end_pos = tokens.index(end_id, body_start) + 1
                response_mask[body_start:end_pos] = True
                n_asst_spans += 1
                i = end_pos
                continue
        i += 1

    return {
        "ep_dir": ep_dir.name,
        "task": result.get("task"),
        "instruction": result.get("instruction"),
        "success": bool(result.get("success")),
        "reward": 1.0 if result.get("success") else 0.0,
        "turns": int(result.get("turns", 0)),
        "steps": int(result.get("step", 0)),
        "seconds": float(result.get("seconds", 0.0)),
        "end": result.get("end"),
        "n_asst_spans": n_asst_spans,
        "total_tokens": int(len(ids)),
        "policy_tokens": int(response_mask.sum().item()),
        "env_tokens": int((~response_mask).sum().item()),
        "batch": batch,
        "response_mask": response_mask,
    }


def compute_traj_mean_logp(model, batch: dict, response_mask: torch.Tensor, device, *, with_grad: bool = False):
    """Compute per-token log pi(a_t | s_t) strictly on response_mask==1 positions using logits_to_keep."""
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    # Autoregressive shift: position t predicts token t+1
    target_ids = inputs["input_ids"][0, 1:]
    mask_shifted = response_mask[1:].to(device)
    positions = torch.nonzero(mask_shifted, as_tuple=False).flatten()
    targets = target_ids[positions]

    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        outputs = model(**inputs, use_cache=False, logits_to_keep=positions)
        logits = outputs.logits[0]  # [policy_tokens, vocab]

        def chunk_logp_sum(vals, tgt):
            return -F.cross_entropy(vals.float(), tgt, reduction="sum")

        if with_grad:
            logp_sum = sum(
                checkpoint(chunk_logp_sum, logits[i : i + 128], targets[i : i + 128], use_reentrant=False)
                for i in range(0, len(targets), 128)
            )
        else:
            logp_sum = sum(chunk_logp_sum(logits[i : i + 128], targets[i : i + 128]) for i in range(0, len(targets), 128))
        return logp_sum, len(targets)


def main() -> None:
    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)

    ep_dirs = sorted(p.parent for p in ROLLOUT_ROOT.glob("rollout_*/**/result.json"))
    if not ep_dirs:
        raise SystemExit(f"No rollout results found under {ROLLOUT_ROOT}")

    print(f"=== [1/5] 解析 Online Rollout 组（共 N={len(ep_dirs)} 条轨迹，同一初始状态） ===")
    trajs = [build_multiturn_trajectory(d, processor, max_tokens=13500) for d in ep_dirs]
    for idx, t in enumerate(trajs):
        print(
            f"  Traj {idx}: reward={t['reward']:.0f} ({'SUCCESS' if t['success'] else 'FAIL   '}) | "
            f"turns={t['turns']:2d} | steps={t['steps']:3d} | time={t['seconds']:5.1f}s | "
            f"total_tok={t['total_tokens']:5d} | policy_tok(mask=1)={t['policy_tokens']:4d} ({100*t['policy_tokens']/t['total_tokens']:.1f}%) | "
            f"env_tok(mask=0)={t['env_tokens']:5d} | end={t['end']}"
        )

    rewards = [t["reward"] for t in trajs]
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)

    print("\n=== [2/5] 官方 InitialStateSampling 自适应采样器演示 (src/fast_rua/trainer/initial_state_sampling.py) ===")
    sampler = InitialStateSampling(skip_probability=0.8, recovery_groups=1, recovery_min_failures=2, seed=42)
    key = f"libero:{trajs[0]['task']}:seed0"
    sampler.observe(uid="group_0", key=key, values=rewards, rollout_n=len(rewards))
    st = sampler.states[key]
    print(f"  观察该组二元奖励 {rewards} 后状态: downweighted={st.downweighted}, skip_probability={st.skip_probability}")
    if all(r == 1.0 for r in rewards):
        print("  -> 全成功组！自动标为简单题，后续 80% 概率跳过，仅留 20% 概率抽查防遗忘。")
    else:
        print("  -> 未全成功，保持 100% 正常采样权重，继续重点攻克这道题！")

    print("\n=== [3/5] DAPO Group Filter + GRPO 组内相对优势 A_i = (r_i - mu) / (sigma + eps) ===")
    synthetic_fallback = False
    if std_r < 1e-8:
        print(f"  ⚠️ 组内奖励全相同 ({rewards})，方差 sigma=0 -> 正式 RL 中 DAPO filter_groups 会直接丢弃这一组并补采！")
        print("  -> 为了继续演示单步 GRPO 梯度方向，这里按『用更少步数完成 / 更接近成功』演示对照优势值（仅作教学公式展示）：")
        # Rank by (success, -steps) so user still sees +A / -A policy gradient mechanics clearly
        ranks = sorted(range(len(trajs)), key=lambda i: (trajs[i]["reward"], -trajs[i]["steps"]))
        demo_r = [0.0] * len(trajs)
        for i in ranks[len(trajs) // 2 :]:
            demo_r[i] = 1.0
        mean_r = sum(demo_r) / len(demo_r)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in demo_r) / len(demo_r))
        advantages = [(r - mean_r) / (std_r + 1e-6) for r in demo_r]
        synthetic_fallback = True
    else:
        print(f"  ✅ 组内存在成败对比！mu={mean_r:.3f}, sigma={std_r:.3f} -> 通过 DAPO 过滤，进入 GRPO 更新！")
        advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

    for idx, (t, adv) in enumerate(zip(trajs, advantages)):
        direction = "↑ 正强化 (拉高动作代码概率)" if adv > 0 else "↓ 负惩罚 (压低失败代码概率)"
        print(f"  Traj {idx}: reward={t['reward']:.0f} | A_{idx} = {adv:+.3f}  {direction}")

    print("\n=== [4/5] 加载 Fast-RUA-4B-SFT 到 GPU 1 并执行 1 步真实 GRPO (Bypass-Mode REINFORCE) 更新 ===")
    t0 = time.monotonic()
    config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, config=config, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Freeze ViT + lower layers for clean 24GB single-4090 demo; train last 4 LM layers
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        if any(f"language_model.layers.{l}." in name for l in (28, 29, 30, 31)):
            p.requires_grad_(True)
    print(f"  模型加载耗时 {time.monotonic()-t0:.1f}s | 初始显存 {torch.cuda.memory_allocated(device)/2**30:.2f} GiB")

    # 1. Measure mean log-prob BEFORE update
    model.eval()
    before_logp = []
    for idx, t in enumerate(trajs):
        lp_sum, n_tok = compute_traj_mean_logp(model, t["batch"], t["response_mask"], device, with_grad=False)
        before_logp.append(float(lp_sum.item()) / max(n_tok, 1))

    # 2. One GRPO / Bypass-Mode REINFORCE optimizer step (token-mean across group!)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)

    total_policy_tokens = sum(t["policy_tokens"] for t in trajs)
    total_pg_loss = 0.0
    step_t0 = time.monotonic()
    for idx, (t, adv) in enumerate(zip(trajs, advantages)):
        lp_sum, _ = compute_traj_mean_logp(model, t["batch"], t["response_mask"], device, with_grad=True)
        # Bypass-mode REINFORCE / 1-step GRPO objective: L = - (1 / total_policy_tokens) * sum(A_i * log pi(a_t|s_t))
        loss_i = -(adv * lp_sum) / total_policy_tokens
        loss_i.backward()
        total_pg_loss += float(loss_i.detach().item())

    grad_norm = float(torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
    ).item())
    optimizer.step()
    update_s = time.monotonic() - step_t0

    # 3. Measure mean log-prob AFTER update
    model.eval()
    after_logp = []
    for idx, t in enumerate(trajs):
        lp_sum, n_tok = compute_traj_mean_logp(model, t["batch"], t["response_mask"], device, with_grad=False)
        after_logp.append(float(lp_sum.item()) / max(n_tok, 1))

    print(f"\n=== [5/5] GRPO 单步更新前后对比（耗时 {update_s:.1f}s | 峰值显存 {torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB | grad_norm={grad_norm:.3f}） ===")
    print(f"  (说明: {'使用教学对照优势值' if synthetic_fallback else '使用真实 0/1 奖励优势值'}, 不覆盖磁盘原模型)")
    for idx, (t, adv, b, a) in enumerate(zip(trajs, advantages, before_logp, after_logp)):
        delta = a - b
        arrow = "📈 上升" if delta > 0 else "📉 下降"
        print(
            f"  Traj {idx} | reward={t['reward']:.0f} | A={adv:+.3f} | "
            f"mean_logp: {b:.4f} -> {a:.4f} (Δ={delta:+.4f} {arrow})"
        )


if __name__ == "__main__":
    main()
