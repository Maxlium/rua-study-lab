#!/usr/bin/env python3
"""Minimal hands-on Fast-RUA 4B Concise SFT walkthrough on 1x RTX 4090 (24 GB).

Uses Fast-RUA's EXACT official components:
  1. sft/data.py::Decisions         -> real chat template, </think>\n\n boundary check, -100 label mask
  2. Frozen model.model.visual      -> matches sft/train.py line 326
  3. Gradient checkpointing         -> matches sft/train.py
  4. Selective logits_to_keep + CE  -> matches sft/trainer_utils.py::AssistantTrainer.compute_loss

To fit comfortably on a single 24 GB RTX 4090 without multi-node DeepSpeed ZeRO-2,
this learning demo unfreezes the last 4 language-model layers (layers 28..31) with AdamW
and runs 5 optimizer steps (gradient_accumulation_steps=2) without overwriting checkpoints.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, "/data/maxlium/RUA_test/Fast-RUA/sft")
from data import Decisions  # noqa: E402


def main() -> None:
    model_dir = Path("/data/maxlium/RUA_test/.fast_rua_state/models/Fast-RUA-4B-SFT")
    data_dir = Path("/data/maxlium/RUA_test/.fast_rua_state/datasets/mini_sft_demo")
    device = torch.device("cuda:0")

    print("=== [1/4] 加载 Processor & Fast-RUA 官方 Decisions 数据集 ===")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    dataset = Decisions(data_dir / "train.jsonl", processor, max_length=32768)
    print(f"样本总数: {len(dataset)} 条 (来自阶段二 1 条 7 轮成功轨迹)")

    print("\n=== [2/4] 加载 Fast-RUA-4B-SFT (bf16, sdpa) 并冻结视觉编码器 ===")
    t0 = time.monotonic()
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 与官方 train.py 一致：冻结视觉编码器；同时为单卡 24GB 教学演示，只放开语言模型最后 4 层
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        if any(f"language_model.layers.{idx}." in name for idx in (28, 29, 30, 31)):
            p.requires_grad_(True)

    total_params = sum(p.numel() for p in model.parameters())
    visual_params = sum(p.numel() for n, p in model.named_parameters() if "visual" in n)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"加载耗时: {time.monotonic() - t0:.1f}s | 总参数: {total_params/1e9:.2f}B | "
        f"视觉编码器(冻结): {visual_params/1e9:.2f}B | 本次可训练(后4层): {trainable_params/1e6:.1f}M"
    )
    print(f"模型加载后显存: {torch.cuda.memory_allocated(device)/2**30:.2f} GiB")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.0)
    probe_param = next(p for p in model.parameters() if p.requires_grad)
    probe_before = probe_param.detach().view(-1)[:1024].clone()

    print("\n=== [3/4] 实跑 5 步 Concise SFT (GA=2, 仅对非 -100 的监督 token 算 logits 与 CE) ===")
    model.train()
    num_steps = 5
    grad_accum = 2
    row_cursor = 0

    for step in range(1, num_steps + 1):
        step_t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)

        # 预取这一步的 GA 窗口样本，按官方 token-mean 方式先统计本步总监督 token 数
        micro_batches = []
        total_sup_tokens = 0
        for _ in range(grad_accum):
            idx = row_cursor % len(dataset)
            row_cursor += 1
            batch = dataset[idx]
            sup_n = int((batch["labels"][0, 1:] != -100).sum().item())
            total_sup_tokens += sup_n
            micro_batches.append((idx, batch, sup_n))

        step_loss_sum = 0.0
        for idx, batch, sup_n in micro_batches:
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            # --- 与 Fast-RUA/sft/trainer_utils.py::AssistantTrainer.compute_loss 完全一致 ---
            labels = inputs.pop("labels")[0, 1:]                      # 右移 1 位：用位置 t 预测 token t+1
            positions = torch.nonzero(labels != -100, as_tuple=False).flatten()
            outputs = model(**inputs, use_cache=False, logits_to_keep=positions)
            targets = labels[positions]
            logits = outputs.logits[0]                                # 形状仅为 [sup_n, vocab]，省 200x 显存！

            def chunk_ce(values, target):
                return F.cross_entropy(values.float(), target, reduction="sum")

            nll_sum = sum(
                checkpoint(chunk_ce, logits[i : i + 128], targets[i : i + 128], use_reentrant=False)
                for i in range(0, len(targets), 128)
            )
            # 按整步 GA 窗口内所有监督 token 总数做精确归一化（官方 token-mean 策略）
            loss = nll_sum / total_sup_tokens
            loss.backward()
            step_loss_sum += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        ).item())
        optimizer.step()

        peak_gb = torch.cuda.max_memory_allocated(device) / 2**30
        rows_used = [r[0] for r in micro_batches]
        print(
            f"Step {step}/{num_steps} | rows={rows_used} | sup_tokens={total_sup_tokens:3d} | "
            f"loss={step_loss_sum:.4f} | grad_norm={grad_norm:.3f} | "
            f"time={time.monotonic()-step_t0:.2f}s | peak_vram={peak_gb:.2f} GiB",
            flush=True,
        )

    print("\n=== [4/4] 验证权重确实已更新 (不覆盖磁盘原模型) ===")
    probe_after = probe_param.detach().view(-1)[:1024]
    changed = int((probe_after != probe_before).sum().item())
    max_diff = float((probe_after - probe_before).abs().max().item())
    print(f"抽检前 1024 个参数中已更新: {changed}/1024 | 最大绝对变化: {max_diff:.6f}")
    print(f"全程峰值显存: {torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB (单卡 RTX 4090 24 GiB)")


if __name__ == "__main__":
    main()
