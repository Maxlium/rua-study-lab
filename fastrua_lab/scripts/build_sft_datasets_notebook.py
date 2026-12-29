#!/usr/bin/env python3
"""Build and execute a richly formatted, color-highlighted Jupyter Notebook (.ipynb)
analyzing the 3 official Fast-RUA SFT datasets separately, then comparing them side by side:
  1. Fast-RUA-SFT-Action
  2. Fast-RUA-SFT-Action-Reasoning
  3. Fast-RUA-SFT-VQA

Every code cell is executed in a real Python namespace using the local Fast-RUA-4B-SFT
AutoProcessor, and all rich HTML + image + text outputs are embedded directly into
docs/fastrua_sft_datasets_analysis.ipynb so the user can open and read without running anything.
"""

from __future__ import annotations

import contextlib
import io
import json
import traceback
from pathlib import Path
from typing import Any

OUT_NB = Path("/data/maxlium/RUA_test/docs/fastrua_sft_datasets_analysis.ipynb")


def md_cell(text: str) -> dict[str, Any]:
    lines = text.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str, ns: dict[str, Any], exec_count: int) -> dict[str, Any]:
    cleaned = code.strip("\n")
    outputs: list[dict[str, Any]] = []
    stdout_buf = io.StringIO()

    def _emit_html(html_str: str) -> None:
        outputs.append(
            {
                "output_type": "display_data",
                "data": {
                    "text/html": html_str.splitlines(keepends=True),
                    "text/plain": ["<HTML visual output>"],
                },
                "metadata": {},
            }
        )

    ns["show_html"] = _emit_html
    with contextlib.redirect_stdout(stdout_buf):
        try:
            exec(compile(cleaned, f"<cell-{exec_count}>", "exec"), ns, ns)
        except Exception:
            tb = traceback.format_exc()
            raise RuntimeError(f"Cell {exec_count} failed:\n{tb}") from None

    text_out = stdout_buf.getvalue()
    if text_out:
        outputs.insert(
            0,
            {
                "output_type": "stream",
                "name": "stdout",
                "text": text_out.splitlines(keepends=True),
            },
        )

    return {
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": cleaned.splitlines(keepends=True),
    }


CELLS: list[tuple[str, str]] = [
    # =========================================================================
    # PART 0: OVERVIEW & SETUP
    # =========================================================================
    (
        "md",
        """# Fast-RUA 三大官方 SFT 数据集深度解剖手册（带真实输出与彩色高亮）

本 Notebook 直接基于从官方 ModelScope 下载的 **3 份真实 SFT 数据集样本包**（位于 `.fast_rua_state/datasets/official_samples/`）与本地 **`Fast-RUA-4B-SFT`** 的官方 `AutoProcessor`，严格复刻官方 `sft/data.py` 与 `sft/vqa_distill.py` 的处理逻辑，按你的学习顺序分 4 个部分展开：

1. **Part 1 — 单独剖析 `Fast-RUA-SFT-Action`**（论文原版：零废话纯代码）
2. **Part 2 — 单独剖析 `Fast-RUA-SFT-Action-Reasoning`**（后续追加版：简短可见计划 + 代码）
3. **Part 3 — 单独剖析 `Fast-RUA-SFT-VQA`**（50:50 联合训练：通用看图长思考数据）
4. **Part 4 — 三大数据集全景横向对比**（Token 占比、`<think>` 边界机制、双源 Loss 归一化）

每个数据集均严格按 **「宏观统计 + 官方样图 → 形态① 原始 JSONL → 形态② `apply_chat_template` 后文本 → 形态③ 喂进模型的 6 个 PyTorch 张量与逐 Token `-100` 边界」** 四步拆解。

### 颜色高亮图例（贯穿全文）
- <span style="background:#f1f5f9;color:#334155;padding:2px 6px;border-radius:4px;border:1px solid #cbd5e1;">灰蓝色底（`labels = -100`）</span>：**忽略区**（系统提示词、历史对话、图片占位符、工具返回），**不算 Loss、不产生梯度**
- <span style="background:#f3e8ff;color:#6b21a8;padding:2px 6px;border-radius:4px;border:1px solid #d8b4fe;">紫色标签</span>：**模板特殊控制符 / 视觉占位符**（`<|im_start|>`, `<|im_end|>`, `<|vision_start|><|image_pad|><|vision_end|>`）
- <span style="background:#fef3c7;color:#92400e;padding:2px 6px;border-radius:4px;border:1px solid #fcd34d;">橙黄色底</span>：**`<think>` 思考开关区**（空思考框 `<think>\\n\\n</think>\\n\\n` 属于 `-100` 忽略区；VQA 里的思考正文属于监督区！）
- <span style="background:#ccfbf1;color:#115e59;padding:2px 6px;border-radius:4px;border:1px solid #5eead4;">青绿色底（算 Loss）</span>：**`assistant.content` 可见短计划**（主要出现在 `Action-Reasoning`）
- <span style="background:#dcfce7;color:#166534;padding:2px 6px;border-radius:4px;border:1px solid #86efac;">翠绿色底（算 Loss）</span>：**最终监督目标**（`<tool_call>` Python 代码 或 VQA 最终答案 + `<|im_end|>`）
""",
    ),
    (
        "code",
        """# Cell 0: 加载本地 Fast-RUA-4B-SFT 官方 AutoProcessor 与可视化高亮渲染函数
import base64
import html
import io
import json
import statistics
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

MODEL_DIR = Path("/data/maxlium/RUA_test/.fast_rua_state/models/Fast-RUA-4B-SFT")
SAMPLE_ROOT = Path("/data/maxlium/RUA_test/.fast_rua_state/datasets/official_samples")

processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
tokenizer = processor.tokenizer

# 读取一些关键特殊 token ID，后面核对张量会反复用到
special_info = {
    "vocab_size": len(tokenizer),
    "pad_token_id": tokenizer.pad_token_id,
    "eos_token_id (<|im_end|>)": tokenizer.convert_tokens_to_ids("<|im_end|>"),
    "<|im_start|>": tokenizer.convert_tokens_to_ids("<|im_start|>"),
    "<|vision_start|>": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
    "<|image_pad|> (image_token_id)": processor.image_token_id,
    "<|vision_end|>": tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    "<think>": tokenizer.encode("<think>", add_special_tokens=False),
    "</think>": tokenizer.encode("</think>", add_special_tokens=False),
}

# ---- 通用彩色 HTML 渲染辅助函数（不依赖额外库，浅色/深色主题均清晰可读） ----
BASE_BOX = (
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif;"
    "background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;border-radius:10px;padding:18px 20px;margin:12px 0;"
    "line-height:1.75;font-size:16.5px;"
)
CODE_PRE = (
    "font-family:'JetBrains Mono','Fira Code',Consolas,monospace;font-size:15px;white-space:pre-wrap;"
    "word-break:break-word;margin:8px 0;padding:14px 16px;border-radius:8px;line-height:1.65;"
)

def esc(s: str) -> str:
    return html.escape(s)

def fold_long_text(text: str, head: int = 380, tail: int = 240, label: str = "超长文本") -> str:
    if len(text) <= head + tail + 120:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\\n\\n  ... [✂️ {label}中间省略 {omitted:,} 字符 / 原文共 {len(text):,} 字符] ...\\n\\n{text[-tail:]}"

def highlight_special_tokens(s: str) -> str:
    h = esc(s)
    for tok in ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"):
        e = html.escape(tok)
        h = h.replace(
            e,
            f'<span style="background:#f3e8ff;color:#6b21a8;font-weight:700;padding:1px 4px;border-radius:4px;">{e}</span>',
        )
    for tok in ("<think>", "</think>"):
        e = html.escape(tok)
        h = h.replace(
            e,
            f'<span style="background:#fef3c7;color:#92400e;font-weight:700;padding:1px 4px;border-radius:4px;border:1px solid #f59e0b;">{e}</span>',
        )
    for tok in ("<tool_call>", "</tool_call>", "<function=python>", "</function>", "<parameter=code>", "</parameter>"):
        e = html.escape(tok)
        h = h.replace(
            e,
            f'<span style="background:#bbf7d0;color:#14532d;font-weight:700;padding:1px 4px;border-radius:4px;">{e}</span>',
        )
    return h

def img_to_data_uri(path: Path, max_w: int = 260) -> tuple[str, tuple[int, int]]:
    with Image.open(path) as im:
        orig_size = im.size
        im_rgb = im.convert("RGB")
        if im_rgb.width > max_w:
            ratio = max_w / im_rgb.width
            im_rgb = im_rgb.resize((max_w, max(1, int(im_rgb.height * ratio))))
        buf = io.BytesIO()
        im_rgb.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", orig_size

def render_gallery(img_paths: list[Path], title: str) -> str:
    cards = []
    for p in img_paths:
        uri, (w, h) = img_to_data_uri(p, max_w=320)
        cards.append(
            f'<div style="display:inline-block;margin:6px;padding:6px;background:#f8fafc;border:1px solid #cbd5e1;'
            f'border-radius:8px;text-align:center;vertical-align:top;">'
            f'<img src="{uri}" style="max-height:220px;border-radius:4px;display:block;margin:0 auto;"/>'
            f'<div style="font-size:13.5px;color:#475569;margin-top:4px;font-family:monospace;">{esc(p.name[:16])}… ({w}×{h})</div>'
            f'</div>'
        )
    return f'<div style="{BASE_BOX}"><div style="font-weight:700;margin-bottom:6px;color:#1e293b;">{esc(title)}</div>{"".join(cards)}</div>'

def render_kv_cards(title: str, items: list[tuple[str, str, str]], accent: str = "#2563eb") -> str:
    cards = []
    for label, val, sub in items:
        cards.append(
            f'<div style="flex:1;min-width:200px;background:#f8fafc;border:1px solid #e2e8f0;'
            f'border-top:3px solid {accent};border-radius:8px;padding:10px 12px;">'
            f'<div style="font-size:14px;color:#64748b;">{esc(label)}</div>'
            f'<div style="font-size:24px;font-weight:700;color:#0f172a;margin:2px 0;">{esc(val)}</div>'
            f'<div style="font-size:14px;color:#475569;">{esc(sub)}</div>'
            f'</div>'
        )
    return (
        f'<div style="{BASE_BOX}">'
        f'<div style="font-weight:700;font-size:19px;color:{accent};margin-bottom:10px;">{esc(title)}</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:10px;">{"".join(cards)}</div>'
        f'</div>'
    )

def render_tensor_table(batch: dict[str, torch.Tensor], title: str, extra_note: str = "") -> str:
    desc_map = {
        "input_ids": "整条序列的词表整数 ID（其中图像位置已自动展开成 256×图数 个 <|image_pad|> 占位坑）",
        "attention_mask": "注意力掩码（全 1 表示无 padding 补零）",
        "mm_token_type_ids": "多模态类型标记（0 = 文本 token，1 = 视觉图像 token）",
        "pixel_values": "所有图片切成的 Patch 像素张量 [总Patch数, 1536]，送入冻结的 ViT 视觉编码器",
        "image_grid_thw": "每张图的 (时间T, 高H, 宽W) Patch 网格尺寸，用于 2D 视觉位置编码",
        "labels": "监督标签：忽略位置填 -100（不算 Loss），仅目标回复位置填真实 token ID",
    }
    rows_html = []
    for k, v in batch.items():
        if k == "labels":
            sup = int((v != -100).sum().item())
            tot = int(v.numel())
            extra = f"<b>监督 {sup:,}</b> / 忽略 {tot - sup:,} ({100*sup/tot:.2f}% 算 Loss)"
            bg = "#f0fdf4"
        elif k in ("pixel_values", "image_grid_thw"):
            extra = f"数值示例: {v.tolist()[:2]}" if k == "image_grid_thw" else f"min={v.min().item():.2f}, max={v.max().item():.2f}"
            bg = "#faf5ff"
        else:
            extra = f"前 5 个值: {v.view(-1)[:5].tolist()}"
            bg = "#ffffff"
        rows_html.append(
            f'<tr style="background:{bg};">'
            f'<td style="padding:10px 14px;border:1px solid #e2e8f0;font-family:monospace;font-weight:700;color:#0f172a;">{esc(k)}</td>'
            f'<td style="padding:10px 14px;border:1px solid #e2e8f0;font-family:monospace;color:#1d4ed8;">{list(v.shape)}</td>'
            f'<td style="padding:10px 14px;border:1px solid #e2e8f0;font-family:monospace;color:#475569;">{str(v.dtype).replace("torch.","")}</td>'
            f'<td style="padding:10px 14px;border:1px solid #e2e8f0;color:#334155;">{desc_map.get(k, "")}<br/><span style="font-size:14px;color:#64748b;">{extra}</span></td>'
            f'</tr>'
        )
    note_html = f'<div style="margin-top:8px;font-size:15.5px;color:#475569;background:#f8fafc;padding:8px 10px;border-radius:6px;">{extra_note}</div>' if extra_note else ""
    return (
        f'<div style="{BASE_BOX}">'
        f'<div style="font-weight:700;font-size:18.5px;color:#0f172a;margin-bottom:8px;">{esc(title)}</div>'
        f'<table style="width:100%;border-collapse:collapse;font-size:15.5px;">'
        f'<thead><tr style="background:#f1f5f9;text-align:left;">'
        f'<th style="padding:10px 14px;border:1px solid #cbd5e1;">张量键名</th>'
        f'<th style="padding:10px 14px;border:1px solid #cbd5e1;">Shape</th>'
        f'<th style="padding:10px 14px;border:1px solid #cbd5e1;">Dtype</th>'
        f'<th style="padding:10px 14px;border:1px solid #cbd5e1;">含义与真实数值</th>'
        f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table>'
        f'{note_html}</div>'
    )

def render_token_boundary(ids: torch.Tensor, labels: torch.Tensor, boundary_idx: int, title: str,
                          before: int = 10, after: int = 16) -> str:
    lo = max(0, boundary_idx - before)
    hi = min(len(ids), boundary_idx + after)
    chips = []
    for pos in range(lo, hi):
        tid = int(ids[pos].item())
        lid = int(labels[pos].item())
        tok_txt = tokenizer.decode([tid]).replace("\\n", "↵\\n")
        if lid == -100:
            bg, fg, bd, tag = "#f1f5f9", "#475569", "#cbd5e1", "label=-100 (忽略)"
            if "<think>" in tok_txt or "</think>" in tok_txt:
                bg, fg, bd = "#fef3c7", "#92400e", "#f59e0b"
        else:
            bg, fg, bd, tag = "#dcfce7", "#14532d", "#22c55e", f"label={lid} (算Loss!)"
        if pos == boundary_idx:
            chips.append(
                '<span style="display:inline-block;margin:3px 6px;padding:4px 8px;background:#dc2626;color:#fff;'
                'font-weight:700;font-size:14.5px;border-radius:6px;">⚡ 监督分界线 (Loss 从这里开始!) ⚡</span>'
            )
        chips.append(
            f'<span style="display:inline-block;margin:3px;padding:7px 11px;background:{bg};color:{fg};'
            f'border:1px solid {bd};border-radius:6px;font-family:monospace;font-size:15px;vertical-align:top;">'
            f'<b>{esc(tok_txt)}</b><br/>'
            f'<span style="font-size:12.5px;opacity:0.85;">pos={pos} | id={tid} | {tag}</span>'
            f'</span>'
        )
    return (
        f'<div style="{BASE_BOX}">'
        f'<div style="font-weight:700;font-size:18px;color:#0f172a;margin-bottom:6px;">{esc(title)}</div>'
        f'<div style="line-height:2.4;">{"".join(chips)}</div>'
        f'</div>'
    )

rows = "".join(
    f'<tr><td style="padding:9px 14px;border:1px solid #e2e8f0;font-family:monospace;font-weight:600;">{esc(k)}</td>'
    f'<td style="padding:9px 14px;border:1px solid #e2e8f0;font-family:monospace;color:#1d4ed8;">{esc(str(v))}</td></tr>'
    for k, v in special_info.items()
)
show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:19px;color:#1e293b;margin-bottom:8px;">✅ 已加载本地 Fast-RUA-4B-SFT AutoProcessor（Qwen3.5-4B）</div>'
    f'<table style="border-collapse:collapse;font-size:15.5px;">{rows}</table>'
    f'</div>'
)
""",
    ),

    # =========================================================================
    # PART 1: Fast-RUA-SFT-Action
    # =========================================================================
    (
        "md",
        """---
## Part 1：单独剖析数据集 ① —— `Fast-RUA-SFT-Action`（论文原版：零废话纯代码）

- **定位**：论文主实验使用的动作 SFT 数据集，用来训练 `Fast-RUA-4B-SFT` / `9B-SFT` / `27B-SFT`。
- **数据来源**：闭源教师（GPT-6 Astra `xhigh`）在 LIBERO/PRO、RoboCasa、RoboDojo、RoboTwin 2.0 四个仿真基准上跑出的成功轨迹，**把老师的长思考过程全部剥离**，只保留最简洁的 `python(code)` 工具调用。
""",
    ),
    (
        "code",
        """# Cell 1.1: Fast-RUA-SFT-Action 宏观统计（全量 33,932 条 train.index + 255 条 val）与官方真实样图
d_act = SAMPLE_ROOT / "Fast-RUA-SFT-Action"
act_idx = [json.loads(l) for l in (d_act / "train.index.jsonl").read_text().splitlines() if l.strip()]
act_val = [json.loads(l) for l in (d_act / "val.jsonl").read_text().splitlines() if l.strip()]

act_benches = Counter(r["id"].split("/")[0] for r in act_idx)
act_tot_med = int(statistics.median(r["total_tokens"] for r in act_idx))
act_sup_med = int(statistics.median(r["supervised_tokens"] for r in act_idx))
act_val_nonempty = sum(1 for r in act_val if (r["messages"][-1].get("content") or "").strip())

show_html(render_kv_cards(
    "数据集 ① Fast-RUA-SFT-Action 宏观档案（来自官方全量 train.index.jsonl + val.jsonl）",
    [
        ("全量训练决策数", f"{len(act_idx):,}", f"验证集 {len(act_val)} 条 | 唯一图 38,783 张"),
        ("单条总 Token 中位数", f"{act_tot_med:,}", f"最大 {max(r['total_tokens'] for r in act_idx):,} tokens"),
        ("监督 Token 中位数", f"{act_sup_med}", f"仅占总长度的 {100*act_sup_med/act_tot_med:.2f}% !"),
        ("assistant.content 非空率", f"{100*act_val_nonempty/len(act_val):.1f}%", f"验证集仅 {act_val_nonempty}/{len(act_val)} 条带文字，几乎全纯代码"),
    ],
    accent="#2563eb",
))

bench_rows = "".join(
    f'<tr><td style="padding:9px 14px;border:1px solid #e2e8f0;font-family:monospace;font-weight:700;">{b}</td>'
    f'<td style="padding:9px 14px;border:1px solid #e2e8f0;">{c:,} 条</td>'
    f'<td style="padding:9px 14px;border:1px solid #e2e8f0;">{100*c/len(act_idx):.1f}%</td></tr>'
    for b, c in act_benches.most_common()
)
show_html(
    f'<div style="{BASE_BOX}"><div style="font-weight:700;margin-bottom:6px;">四大仿真环境构成（训练集 33,932 条）</div>'
    f'<table style="border-collapse:collapse;font-size:15.5px;">{bench_rows}</table></div>'
)
show_html(render_gallery(sorted((d_act / "sample_images").glob("*.jpg"))[:4], "官方 Fast-RUA-SFT-Action 真实仿真帧抽样（取自 images_00.tar）"))
""",
    ),
    (
        "code",
        """# Cell 1.2: 形态 ① —— Fast-RUA-SFT-Action 原始 JSONL 样本解剖
# 选取官方 val.jsonl 中的 LIBERO 样本：第 1 轮 (ep01241/t000) 和第 2 轮 (ep01241/t001)
act_row0 = next(r for r in act_val if r["id"] == "libero/libero/ep01241/t000")
act_row1 = next(r for r in act_val if r["id"] == "libero/libero/ep01241/t001")

def render_raw_action_row(row: dict, header: str) -> str:
    blocks = [
        f'<div style="font-weight:700;font-size:18.5px;color:#1d4ed8;margin-bottom:6px;">{esc(header)}</div>',
        f'<div style="font-size:15px;color:#475569;margin-bottom:8px;">'
        f'<b>id:</b> <code>{esc(row["id"])}</code> | '
        f'<b>images:</b> {len(row["images"])} 张 | '
        f'<b>tools:</b> {[t["function"]["name"] for t in row["tools"]]} | '
        f'<b>messages:</b> {[m["role"] for m in row["messages"]]}</div>',
    ]
    for i, m in enumerate(row["messages"]):
        role = m["role"]
        is_last = (i == len(row["messages"]) - 1)
        if role == "system":
            body = fold_long_text(m["content"], head=260, tail=180, label="379行系统提示词手册")
            blocks.append(
                f'<div style="margin:6px 0;padding:8px 10px;background:#f1f5f9;border-left:4px solid #64748b;border-radius:6px;">'
                f'<div style="font-weight:700;color:#475569;font-size:15px;">messages[{i}] role="system"（训练时标 -100 忽略）</div>'
                f'<pre style="{CODE_PRE}background:#fff;">{esc(body)}</pre></div>'
            )
        elif role == "user":
            parts = []
            for p in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": str(m["content"])}]):
                if p.get("type") == "image":
                    parts.append(f'🖼️ [IMAGE] {p["image"]}')
                else:
                    parts.append(fold_long_text(p.get("text", ""), head=500, tail=200, label="user文本"))
            blocks.append(
                f'<div style="margin:6px 0;padding:8px 10px;background:#eff6ff;border-left:4px solid #3b82f6;border-radius:6px;">'
                f'<div style="font-weight:700;color:#1d4ed8;font-size:15px;">messages[{i}] role="user"（训练时标 -100 忽略）</div>'
                f'<pre style="{CODE_PRE}background:#fff;">{esc(chr(10).join(parts))}</pre></div>'
            )
        elif role == "tool":
            blocks.append(
                f'<div style="margin:6px 0;padding:8px 10px;background:#f8fafc;border-left:4px solid #94a3b8;border-radius:6px;">'
                f'<div style="font-weight:700;color:#475569;font-size:15px;">messages[{i}] role="tool"（仿真器返回输出，训练时标 -100 忽略）</div>'
                f'<pre style="{CODE_PRE}background:#fff;">{esc(fold_long_text(str(m.get("content","")), head=450, tail=150, label="tool输出"))}</pre></div>'
            )
        elif role == "assistant":
            c_txt = m.get("content") or ""
            tcs = m.get("tool_calls") or []
            code_str = ""
            if tcs:
                arg = tcs[0]["function"]["arguments"]
                code_str = arg.get("code", "") if isinstance(arg, dict) else str(arg)
            bg = "#f0fdf4" if is_last else "#f1f5f9"
            bd = "#16a34a" if is_last else "#94a3b8"
            tag = "★ 最终监督目标（唯一算 Loss 的轮次！）" if is_last else "历史 assistant 轮次（标 -100 忽略）"
            c_badge = (
                '<span style="background:#fee2e2;color:#991b1b;padding:1px 6px;border-radius:4px;font-weight:700;">content = "" (完全空白！)</span>'
                if not c_txt.strip()
                else f'<div style="background:#ccfbf1;color:#115e59;padding:8px 10px;border-radius:6px;margin:6px 0;border:1px solid #5eead4;"><b>assistant.content (可见短计划):</b><br/>{esc(c_txt)}</div>'
            )
            blocks.append(
                f'<div style="margin:6px 0;padding:8px 10px;background:{bg};border-left:4px solid {bd};border-radius:6px;">'
                f'<div style="font-weight:700;color:{bd};font-size:15px;">messages[{i}] role="assistant" — {tag}</div>'
                f'<div style="margin:5px 0;">{c_badge}</div>'
                f'<div style="font-size:14.5px;color:#166534;font-weight:600;margin-top:4px;">assistant.tool_calls[0].function.arguments.code:</div>'
                f'<pre style="{CODE_PRE}background:#dcfce7;color:#14532d;">{esc(code_str)}</pre></div>'
            )
    return f'<div style="{BASE_BOX}">{"".join(blocks)}</div>'

show_html(render_raw_action_row(act_row0, "样本 1A：开局第 0 轮 (libero/libero/ep01241/t000) — 纯代码零废话"))
show_html(render_raw_action_row(act_row1, "样本 1B：同任务第 1 轮 (libero/libero/ep01241/t001) — 上轮代码进历史标 -100，只学本轮新代码"))
""",
    ),
    (
        "code",
        """# Cell 1.3: 形态 ② —— Fast-RUA-SFT-Action 经过 apply_chat_template(enable_thinking=False) 后的文本
# 严格复刻官方 Fast-RUA/sft/data.py 第 103-109 行
opts = dict(tools=act_row0["tools"], enable_thinking=False, tokenize=False)
act_prompt = processor.apply_chat_template(act_row0["messages"][:-1], add_generation_prompt=True, **opts)
act_full   = processor.apply_chat_template(act_row0["messages"],      add_generation_prompt=False, **opts)

assert act_prompt.endswith("<think>\\n\\n</think>\\n\\n")
assert act_full.startswith(act_prompt)
act_answer, act_end, act_trailing = act_full[len(act_prompt):].rpartition("<|im_end|>")
act_target_text = act_answer + act_end

# 为了方便阅读，只折叠 prompt 中间最长的 27KB system 手册，完整展示开头、图像占位符、空 <think> 边界和全部监督目标！
prompt_folded = fold_long_text(act_prompt, head=360, tail=680, label="Prompt 前缀中 27KB 系统手册")

show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:18.5px;color:#1d4ed8;margin-bottom:8px;">'
    f'形态 ②：apply_chat_template(..., enable_thinking=False) 完整边界视图（Action 样本 t000）</div>'
    f'<div style="font-size:15px;color:#475569;margin-bottom:4px;"><b>【第一段】Prompt 前缀（共 {len(act_prompt):,} 字符，全部标为 -100 不算 Loss；注意结尾强制拼出空思考框！）</b></div>'
    f'<pre style="{CODE_PRE}background:#f1f5f9;color:#334155;border:1px solid #cbd5e1;">{highlight_special_tokens(prompt_folded)}</pre>'
    f'<div style="font-size:15px;color:#15803d;margin:8px 0 4px;"><b>【第二段】监督目标区（共 {len(act_target_text)} 字符，labels 填真实 ID，唯一算 Loss 的部分！）</b></div>'
    f'<pre style="{CODE_PRE}background:#dcfce7;color:#14532d;border:2px solid #22c55e;">{highlight_special_tokens(act_target_text)}</pre>'
    f'</div>'
)
""",
    ),
    (
        "code",
        """# Cell 1.4: 形态 ③ —— Fast-RUA-SFT-Action 真正送进 model(**inputs) 的 6 个张量与逐 Token 边界切片
# 选取官方 images_00.tar 中提取的 2 张 512x512 真实仿真帧做多模态编码（与 LIBERO 原图尺寸 512x512 完全一致）
act_512_imgs = [p for p in sorted((d_act / "sample_images").glob("*.jpg")) if Image.open(p).size == (512, 512)][:2]
act_pil_imgs = [Image.open(p).convert("RGB") for p in act_512_imgs]

act_batch = dict(processor(text=[act_full], images=act_pil_imgs, return_tensors="pt", padding=False))
act_ids = act_batch["input_ids"][0]

# 严格复刻官方 Fast-RUA/sft/data.py 第 121-127 行：BPE 边界断言校验 + 构建 labels
tail_ids   = tokenizer.encode("</think>\\n\\n", add_special_tokens=False)
target_ids = tokenizer.encode(act_target_text, add_special_tokens=False)
rest_ids   = tokenizer.encode(act_trailing, add_special_tokens=False)
act_start  = len(act_ids) - len(rest_ids) - len(target_ids)
assert act_ids[act_start - len(tail_ids):].tolist() == tail_ids + target_ids + rest_ids, "BPE boundary mismatch!"

act_labels = torch.full_like(act_batch["input_ids"], -100)
act_labels[0, act_start:act_start + len(target_ids)] = act_ids[act_start:act_start + len(target_ids)]
act_batch["labels"] = act_labels

show_html(render_tensor_table(
    act_batch,
    "形态 ③：Fast-RUA-SFT-Action 喂进 Qwen3_5ForConditionalGeneration 的 6 个真实张量",
    extra_note=(
        f"✅ 已通过官方 <code>sft/data.py</code> BPE 边界断言校验！整条序列共 <b>{len(act_ids):,}</b> tokens，"
        f"其中前 <b>{act_start:,}</b> 个（含 2 张 512×512 展开的 512 个视觉 token + 空 <code>&lt;think&gt;\\n\\n&lt;/think&gt;\\n\\n</code>）全为 <code>-100</code>，"
        f"仅最后 <b>{len(target_ids)}</b> 个（<code>{100*len(target_ids)/len(act_ids):.2f}%</code>）计算交叉熵 Loss。<br/>"
        f"（注：为免下载 2.5 GB 图像分片，此处图像用同数据集 <code>images_00.tar</code> 真实 512×512 帧代入编码，张量维度与原图完全等价。）"
    ),
))
show_html(render_token_boundary(
    act_ids, act_labels[0], act_start,
    "放大镜：Action 样本在监督分界线前后各 Token 的真实 ID 与 Label 切换瞬间",
    before=8, after=18,
))
""",
    ),

    # =========================================================================
    # PART 2: Fast-RUA-SFT-Action-Reasoning
    # =========================================================================
    (
        "md",
        """---
## Part 2：单独剖析数据集 ② —— `Fast-RUA-SFT-Action-Reasoning`（后续追加版：可见短计划 + 代码）

- **定位**：论文发布后作者追加开源的 **进阶 SFT 动作数据集**，可直接替换 `Fast-RUA-SFT-Action` 送入同一个 `sft/train.py`。
- **核心特色**：依然是 **关闭 `<think>`（`enable_thinking=False`）**，但在 **55.6%** 需要动脑的关键轮次里，允许模型在 `<tool_call>` 之前先在 `assistant.content` 里输出 **1–5 句简短的观察/计划**（仅多花几十个 token），用来在复杂多物体/纠错场景下稳定决策。
""",
    ),
    (
        "code",
        """# Cell 2.1: Fast-RUA-SFT-Action-Reasoning 宏观统计（全量 25,860 条 train.index + 284 条 val）与样图
d_reas = SAMPLE_ROOT / "Fast-RUA-SFT-Action-Reasoning"
reas_idx = [json.loads(l) for l in (d_reas / "train.index.jsonl").read_text().splitlines() if l.strip()]
reas_val = [json.loads(l) for l in (d_reas / "val.jsonl").read_text().splitlines() if l.strip()]

reas_tot_med = int(statistics.median(r["total_tokens"] for r in reas_idx))
reas_sup_med = int(statistics.median(r["supervised_tokens"] for r in reas_idx))
reas_val_nonempty = [r for r in reas_val if (r["messages"][-1].get("content") or "").strip()]
avg_content_chars = int(statistics.mean(len(r["messages"][-1]["content"].strip()) for r in reas_val_nonempty))

show_html(render_kv_cards(
    "数据集 ② Fast-RUA-SFT-Action-Reasoning 宏观档案（全量 25,860 条索引 + 284 条 val）",
    [
        ("全量训练决策数", f"{len(reas_idx):,}", f"来自 2,584 条成功轨迹 | 验证集 {len(reas_val)} 条"),
        ("单条总 Token 中位数", f"{reas_tot_med:,}", f"唯一 RGB 图 31,916 张"),
        ("监督 Token 中位数", f"{reas_sup_med}", f"占总长度 {100*reas_sup_med/reas_tot_med:.2f}%（比纯 Action 略多一点短计划）"),
        ("带可见短计划比例", "55.6% (训练)", f"验证集 {len(reas_val_nonempty)}/{len(reas_val)} ({100*len(reas_val_nonempty)/len(reas_val):.1f}%) | 平均仅 {avg_content_chars} 字符!"),
    ],
    accent="#0d9488",
))
show_html(render_gallery(sorted((d_reas / "sample_images").glob("*.jpg"))[:4], "官方 Fast-RUA-SFT-Action-Reasoning 真实仿真帧抽样"))
""",
    ),
    (
        "code",
        """# Cell 2.2: 形态 ① —— Fast-RUA-SFT-Action-Reasoning 原始 JSONL 样本解剖
# 展示 2 条超有代表性的 LIBERO 样本：开局规划 (t000) + 中途感知纠偏 (t002)！
reas_row0 = next(r for r in reas_val if r["id"] == "libero/libero/ep02585/t000")
reas_row2 = next(r for r in reas_val if r["id"] == "libero/libero/ep02585/t002")

show_html(render_raw_action_row(reas_row0, "样本 2A：开局短计划 (libero/libero/ep02585/t000) — 先说 1 句话再写代码"))

# 对多轮的 t002，重点展示它最后两轮的纠偏场景（前面历史折叠成摘要条）
t2_last = reas_row2["messages"][-1]
t2_code = t2_last["tool_calls"][0]["function"]["arguments"]["code"]
show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:18.5px;color:#0f766e;margin-bottom:6px;">'
    f'样本 2B：复杂中途纠偏 (libero/libero/ep02585/t002) — 为什么 Action-Reasoning 这么香！</div>'
    f'<div style="font-size:15px;color:#475569;margin-bottom:8px;">共 {len(reas_row2["messages"])} 条消息、{len(reas_row2["images"])} 张图。前 {len(reas_row2["messages"])-1} 条历史已省略，直接看最终监督轮次：</div>'
    f'<div style="background:#ccfbf1;color:#115e59;padding:10px 12px;border-radius:8px;border:1px solid #5eead4;margin-bottom:8px;">'
    f'<b>assistant.content（2 句极简纠偏观察，仅 {len(t2_last["content"])} 字符）：</b><br/>'
    f'{esc(t2_last["content"])}</div>'
    f'<div style="font-size:15px;font-weight:700;color:#166534;">紧跟其后的 assistant.tool_calls[0].code：</div>'
    f'<pre style="{CODE_PRE}background:#dcfce7;color:#14532d;">{esc(t2_code)}</pre>'
    f'</div>'
)
""",
    ),
    (
        "code",
        """# Cell 2.3: 形态 ② —— Fast-RUA-SFT-Action-Reasoning 经过 apply_chat_template(enable_thinking=False) 后
# 注意看：模板参数跟 Part 1 完全一样 (enable_thinking=False)，尾巴同样是空 <think>\\n\\n</think>\\n\\n！
opts_r = dict(tools=reas_row0["tools"], enable_thinking=False, tokenize=False)
reas_prompt = processor.apply_chat_template(reas_row0["messages"][:-1], add_generation_prompt=True, **opts_r)
reas_full   = processor.apply_chat_template(reas_row0["messages"],      add_generation_prompt=False, **opts_r)

assert reas_prompt.endswith("<think>\\n\\n</think>\\n\\n")
reas_answer, reas_end, reas_trailing = reas_full[len(reas_prompt):].rpartition("<|im_end|>")
reas_target_text = reas_answer + reas_end

# 把监督目标区再拆成两半高亮：青绿 = assistant.content 短计划；翠绿 = <tool_call> 代码
tc_pos = reas_target_text.index("<tool_call>")
reas_prose_part = reas_target_text[:tc_pos]
reas_tool_part  = reas_target_text[tc_pos:]

show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:18.5px;color:#0f766e;margin-bottom:8px;">'
    f'形态 ②：apply_chat_template(..., enable_thinking=False) 完整边界视图（Action-Reasoning t000）</div>'
    f'<div style="font-size:15px;color:#475569;margin-bottom:4px;"><b>【第一段】Prompt 前缀（共 {len(reas_prompt):,} 字符，全部标 -100；注意同样以空 &lt;think&gt; 结尾！）</b></div>'
    f'<pre style="{CODE_PRE}background:#f1f5f9;color:#334155;border:1px solid #cbd5e1;">{highlight_special_tokens(fold_long_text(reas_prompt, head=300, tail=580, label="Prompt 前缀"))}</pre>'
    f'<div style="font-size:15px;color:#0f766e;margin:8px 0 4px;"><b>【第二段 A】监督目标的前半截：assistant.content 可见短计划（算 Loss！）</b></div>'
    f'<pre style="{CODE_PRE}background:#ccfbf1;color:#115e59;border:2px solid #14b8a6;">{esc(reas_prose_part)}</pre>'
    f'<div style="font-size:15px;color:#15803d;margin:8px 0 4px;"><b>【第二段 B】监督目标的后半截：&lt;tool_call&gt; 代码 + &lt;|im_end|&gt;（算 Loss！）</b></div>'
    f'<pre style="{CODE_PRE}background:#dcfce7;color:#14532d;border:2px solid #22c55e;">{highlight_special_tokens(reas_tool_part)}</pre>'
    f'</div>'
)
""",
    ),
    (
        "code",
        """# Cell 2.4: 形态 ③ —— Fast-RUA-SFT-Action-Reasoning 进模型的 6 个张量与逐 Token 边界切片
reas_512_imgs = [p for p in sorted((d_reas / "sample_images").glob("*.jpg")) if Image.open(p).size == (512, 512)][:2]
reas_pil_imgs = [Image.open(p).convert("RGB") for p in reas_512_imgs]

reas_batch = dict(processor(text=[reas_full], images=reas_pil_imgs, return_tensors="pt", padding=False))
reas_ids = reas_batch["input_ids"][0]

r_tail   = tokenizer.encode("</think>\\n\\n", add_special_tokens=False)
r_target = tokenizer.encode(reas_target_text, add_special_tokens=False)
r_rest   = tokenizer.encode(reas_trailing, add_special_tokens=False)
reas_start = len(reas_ids) - len(r_rest) - len(r_target)
assert reas_ids[reas_start - len(r_tail):].tolist() == r_tail + r_target + r_rest

reas_labels = torch.full_like(reas_batch["input_ids"], -100)
reas_labels[0, reas_start:reas_start + len(r_target)] = reas_ids[reas_start:reas_start + len(r_target)]
reas_batch["labels"] = reas_labels

prose_tok_n = len(tokenizer.encode(reas_prose_part, add_special_tokens=False))
code_tok_n = len(r_target) - prose_tok_n

show_html(render_tensor_table(
    reas_batch,
    "形态 ③：Fast-RUA-SFT-Action-Reasoning 喂进模型的 6 个真实张量",
    extra_note=(
        f"✅ 通过官方 BPE 边界校验！总长 <b>{len(reas_ids):,}</b> tokens，监督区共 <b>{len(r_target)}</b> tokens "
        f"（其中可见短计划占 <b>{prose_tok_n}</b> tokens，Python 工具代码占 <b>{code_tok_n}</b> tokens），全部一起算 Loss！"
    ),
))
show_html(render_token_boundary(
    reas_ids, reas_labels[0], reas_start,
    "放大镜：Action-Reasoning 在分界线处如何从 </think>\\\\n\\\\n 立刻进入青绿短计划再进入 <tool_call>",
    before=8, after=24,
))
""",
    ),

    # =========================================================================
    # PART 3: Fast-RUA-SFT-VQA
    # =========================================================================
    (
        "md",
        """---
## Part 3：单独剖析数据集 ③ —— `Fast-RUA-SFT-VQA`（50:50 防遗忘通用看图思考数据）

- **定位**：在 SFT 时与 Action 数据按 **50:50** 混合联合训练（`TEACHER_DATA`），防止小模型微调机器人代码后丧失通用识图与空间推理能力。
- **核心特色（与前两个数据集完全不同！）**：
  1. **没有 `tools` 工具定义**，也没有 27KB 机械臂手册；
  2. **开启完整思考模式（`thinking=True`）**：Prompt 末尾只开 `<think>\\n`（不闭合！），监督区包含 **完整思考链 + `</think>\\n\\n` + 最终答案 + `<|im_end|>`**；
  3. **直接存预分词的 `teacher_ids`**（由 `Qwen/Qwen3.8-27B` 生成），训练时直接 `torch.cat` 拼到 Prompt 后面，完全避免重新分词带来的偏差（见官方 `sft/vqa_distill.py`）。
""",
    ),
    (
        "code",
        """# Cell 3.1: Fast-RUA-SFT-VQA 宏观统计（source.json + 全量 100,722 条 answers.index）与真实样图
d_vqa = SAMPLE_ROOT / "Fast-RUA-SFT-VQA"
vqa_src = json.loads((d_vqa / "source.json").read_text())
vqa_idx_lens = [int(l.split()[1]) for l in (d_vqa / "answers.index").read_text().splitlines() if l.strip()]
vqa_samples = [json.loads(l) for l in (d_vqa / "answers_sample.jsonl").read_text().splitlines() if l.strip()]
vqa_ans_med = int(statistics.median(len(r["teacher_ids"]) for r in vqa_samples))

show_html(render_kv_cards(
    "数据集 ③ Fast-RUA-SFT-VQA 宏观档案（官方全量 source.json + 100,722 条 answers.index）",
    [
        ("全量 VQA 样本数", f"{vqa_src['trainable']:,}", f"教师模型: {vqa_src['model']}"),
        ("总 Token 中位数", f"{int(statistics.median(vqa_idx_lens)):,}", f"答案上限 <= {vqa_src['answer_length_filter']['max_answer_tokens']:,} tokens"),
        ("监督答案 Token 中位数", f"~{vqa_ans_med:,} (抽样)", "远大于 Action 的 ~100 tokens（约 10~20 倍！）"),
        ("思考强度配比", "低/中/极高 均分", f"low {vqa_src['reasoning_effort_counts']['low']:,} / med {vqa_src['reasoning_effort_counts']['medium']:,} / xhigh {vqa_src['reasoning_effort_counts']['xhigh']:,}"),
    ],
    accent="#d97706",
))

topic_rows = "".join(
    f'<tr><td style="padding:9px 14px;border:1px solid #e2e8f0;font-family:monospace;font-weight:700;">{k}</td>'
    f'<td style="padding:9px 14px;border:1px solid #e2e8f0;">{v:,} 条</td>'
    f'<td style="padding:9px 14px;border:1px solid #e2e8f0;">{100*v/vqa_src["trainable"]:.1f}%</td></tr>'
    for k, v in sorted(vqa_src["topics"].items(), key=lambda kv: -kv[1])
)
show_html(
    f'<div style="{BASE_BOX}"><div style="font-weight:700;margin-bottom:6px;">9 大 VQA 子集构成（重点强化空间理解、物体定位与读图推理）</div>'
    f'<table style="border-collapse:collapse;font-size:15.5px;">{topic_rows}</table></div>'
)
show_html(render_gallery(sorted((d_vqa / "sample_images").glob("*.jpg"))[:4], "官方 Fast-RUA-SFT-VQA 真实图片抽样（含 Super-CLEVR 3D 场景）"))
""",
    ),
    (
        "code",
        """# Cell 3.2: 形态 ① —— Fast-RUA-SFT-VQA 原始 answers.jsonl 样本（带精确匹配的真实原图 902.jpg！）
vqa_row = vqa_samples[46]  # Super-CLEVR/train-00000-of-00003/902 —— 精准匹配到 sample_images/902.jpg！
vqa_img_path = d_vqa / "sample_images" / "902.jpg"
vqa_uri, (vw, vh) = img_to_data_uri(vqa_img_path, max_w=420)

user_q = "".join(p["text"] for p in vqa_row["messages"][0]["content"] if p.get("type") == "text").strip()
teacher_decoded = tokenizer.decode(vqa_row["teacher_ids"])
think_part, sep, final_part = teacher_decoded.partition("</think>\\n\\n")

show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:18.5px;color:#b45309;margin-bottom:8px;">'
    f'形态 ①：官方 VQA 原始样本（{esc(vqa_row["id"])}，带 100% 匹配的真实原图！）</div>'
    f'<div style="display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start;">'
    f'<div style="flex:0 0 auto;"><img src="{vqa_uri}" style="border-radius:8px;border:1px solid #cbd5e1;"/>'
    f'<div style="font-size:14px;color:#475569;margin-top:4px;">真实原图: 902.jpg ({vw}×{vh})</div></div>'
    f'<div style="flex:1;min-width:280px;">'
    f'<div style="font-size:15px;color:#475569;margin-bottom:6px;">'
    f'<b>顶层字段：</b><code>{list(vqa_row.keys())}</code><br/>'
    f'<b>topic:</b> <code>{vqa_row["topic"]}</code> | <b>reasoning_effort:</b> <code>{vqa_row["reasoning_effort"]}</code> | '
    f'<b>teacher_ids 长度:</b> <b>{len(vqa_row["teacher_ids"]):,} tokens</b></div>'
    f'<div style="background:#eff6ff;padding:8px 10px;border-left:4px solid #3b82f6;border-radius:6px;margin-bottom:8px;">'
    f'<b>user 提问（标 -100 忽略）：</b><pre style="{CODE_PRE}background:#fff;">{esc(user_q)}</pre></div>'
    f'<div style="background:#fef3c7;padding:8px 10px;border-left:4px solid #f59e0b;border-radius:6px;margin-bottom:8px;">'
    f'<b>teacher_ids 解码前半段 — 思考链（共 {len(think_part):,} 字符，中间折叠，全部算 Loss！）：</b>'
    f'<pre style="{CODE_PRE}background:#fffbeb;">{esc(fold_long_text(think_part, head=420, tail=320, label="VQA 长思考链"))}</pre></div>'
    f'<div style="background:#dcfce7;padding:8px 10px;border-left:4px solid #16a34a;border-radius:6px;">'
    f'<b>teacher_ids 解码后半段 — &lt;/think&gt; 之后的最终答案（算 Loss！）：</b>'
    f'<pre style="{CODE_PRE}background:#f0fdf4;color:#14532d;">{highlight_special_tokens(sep + final_part)}</pre></div>'
    f'</div></div></div>'
)
""",
    ),
    (
        "code",
        """# Cell 3.3: 形态 ② —— Fast-RUA-SFT-VQA 经过 apply_chat_template(enable_thinking=True) 后的文本
# 严格复刻官方 Fast-RUA/sft/vqa_distill.py::encode_prompt(..., thinking=True) + with_teacher_labels()
vqa_prompt = processor.apply_chat_template(
    vqa_row["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
)
assert vqa_prompt.endswith("<think>\\n"), f"Unexpected VQA prompt tail: {vqa_prompt[-40:]!r}"

show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:18.5px;color:#b45309;margin-bottom:8px;">'
    f'形态 ②：VQA 样本 apply_chat_template(..., enable_thinking=True) + teacher_ids 拼接视图</div>'
    f'<div style="font-size:15px;color:#475569;margin-bottom:4px;"><b>【第一段】Prompt 前缀（极短！仅 {len(vqa_prompt)} 字符，标 -100；注意末尾只开了 &lt;think&gt;\\n 没闭合！）</b></div>'
    f'<pre style="{CODE_PRE}background:#f1f5f9;color:#334155;border:1px solid #cbd5e1;">{highlight_special_tokens(vqa_prompt)}</pre>'
    f'<div style="font-size:15px;color:#b45309;margin:8px 0 4px;"><b>【第二段 A】紧接在 &lt;think&gt;\\n 后的思考链（teacher_ids 前半段，全部算 Loss！）</b></div>'
    f'<pre style="{CODE_PRE}background:#fef3c7;color:#78350f;border:2px solid #f59e0b;">{esc(fold_long_text(think_part, head=360, tail=260, label="思考链正文"))}</pre>'
    f'<div style="font-size:15px;color:#15803d;margin:8px 0 4px;"><b>【第二段 B】闭合思考并给出最终答案（teacher_ids 后半段，全部算 Loss！）</b></div>'
    f'<pre style="{CODE_PRE}background:#dcfce7;color:#14532d;border:2px solid #22c55e;">{highlight_special_tokens(sep + final_part)}</pre>'
    f'</div>'
)
""",
    ),
    (
        "code",
        """# Cell 3.4: 形态 ③ —— Fast-RUA-SFT-VQA 进模型的 6 个张量与逐 Token 边界切片（用 100% 匹配原图 902.jpg！）
vqa_pil = Image.open(vqa_img_path).convert("RGB")
vqa_encoded = dict(processor(text=[vqa_prompt], images=[vqa_pil], return_tensors="pt", padding=False))

# 严格复刻官方 Fast-RUA/sft/vqa_distill.py::with_teacher_labels()：直接把 teacher_ids 拼到尾部！
teacher_toks = torch.tensor([vqa_row["teacher_ids"]], dtype=vqa_encoded["input_ids"].dtype)
vqa_start = vqa_encoded["input_ids"].shape[1]
vqa_labels = torch.cat((torch.full_like(vqa_encoded["input_ids"], -100), teacher_toks), dim=1)
vqa_batch = {
    "input_ids": torch.cat((vqa_encoded["input_ids"], teacher_toks), dim=1),
    "attention_mask": torch.cat((vqa_encoded["attention_mask"], torch.ones_like(teacher_toks)), dim=1),
    "mm_token_type_ids": torch.cat((vqa_encoded["mm_token_type_ids"], torch.zeros_like(teacher_toks)), dim=1),
    "pixel_values": vqa_encoded["pixel_values"],
    "image_grid_thw": vqa_encoded["image_grid_thw"],
    "labels": vqa_labels,
}

show_html(render_tensor_table(
    vqa_batch,
    "形态 ③：Fast-RUA-SFT-VQA 喂进模型的 6 个真实张量（100% 真实原图 902.jpg）",
    extra_note=(
        f"🔥 震撼对比！这条 VQA 样本总长 <b>{vqa_batch['input_ids'].shape[1]:,}</b> tokens，"
        f"前面 Prompt 只占 <b>{vqa_start}</b> tokens（<code>-100</code>），"
        f"后面多达 <b>{teacher_toks.shape[1]:,}</b> tokens（高达 <b>{100*teacher_toks.shape[1]/vqa_batch['input_ids'].shape[1]:.1f}%</b>！）都要算 Loss！"
    ),
))
show_html(render_token_boundary(
    vqa_batch["input_ids"][0], vqa_labels[0], vqa_start,
    "放大镜：VQA 样本在分界线处如何从 <think>\\\\n (-100) 立刻切入长思考链 (算 Loss!)",
    before=8, after=18,
))
""",
    ),

    # =========================================================================
    # PART 4: SIDE-BY-SIDE COMPARISON
    # =========================================================================
    (
        "md",
        """---
## Part 4：三大官方 SFT 数据集全景横向对比分析

把前面单独拆解的 3 份数据集放在同一张桌子上横向对比，所有疑惑（**为什么需要三份数据、`<think>` 怎么做到不打架、为什么要写 `0.5 * action_loss + 0.5 * vqa_loss`**）一眼看穿！
""",
    ),
    (
        "code",
        """# Cell 4.1: 三大数据集全景对比矩阵 + 监督 Token 占比可视化 + Loss 加权原理验算
act_sup_n = int((act_batch["labels"] != -100).sum().item())
act_tot_n = int(act_batch["input_ids"].shape[1])
reas_sup_n = int((reas_batch["labels"] != -100).sum().item())
reas_tot_n = int(reas_batch["input_ids"].shape[1])
vqa_sup_n = int((vqa_batch["labels"] != -100).sum().item())
vqa_tot_n = int(vqa_batch["input_ids"].shape[1])

comp_rows = [
    ("定位与用途", "论文主实验 Action SFT（训出 4B/9B/27B-SFT）", "追加进阶版 Action SFT（可直接替换前者）", "50:50 联合训练 VQA 流（防遗忘保视觉泛化）"),
    ("训练集规模", f"{len(act_idx):,} 决策 (4 仿真，38,783 图)", f"{len(reas_idx):,} 决策 (4 仿真，31,916 图)", f"{vqa_src['trainable']:,} 问答 (9 子集，100,722 图)"),
    ("数据生成教师", "GPT-6 Astra (xhigh 采集后剥离思考)", "GPT-6 Astra (xhigh 采集，保留 1~5 句短计划)", "Qwen/Qwen3.8-27B (low/med/xhigh 随机)"),
    ("是否含 tools 手册", "✅ 是（27KB 机械臂手册 + python 工具）", "✅ 是（27KB 机械臂手册 + python 工具）", "❌ 否（纯看图问答）"),
    ("enable_thinking 开关", "False（关思考）", "False（同样关思考！）", "True（开完整思考！）"),
    ("Prompt 末尾边界符", "...assistant\\\\n<think>\\\\n\\\\n</think>\\\\n\\\\n", "...assistant\\\\n<think>\\\\n\\\\n</think>\\\\n\\\\n", "...assistant\\\\n<think>\\\\n"),
    ("算 Loss 的监督内容", "仅 <tool_call>代码</tool_call><|im_end|>", "1~5 句短计划 + <tool_call>代码</tool_call><|im_end|>", "完整思考链 + </think>\\\\n\\\\n + 最终答案 + <|im_end|>"),
    ("全量监督 Token 中位数", f"{act_sup_med} tokens", f"{reas_sup_med} tokens", f"~{vqa_ans_med:,} tokens（约为 Action 的 {vqa_ans_med/act_sup_med:.1f} 倍！）"),
    ("本 Notebook 示例监督占比", f"{act_sup_n}/{act_tot_n:,} ({100*act_sup_n/act_tot_n:.2f}%)", f"{reas_sup_n}/{reas_tot_n:,} ({100*reas_sup_n/reas_tot_n:.2f}%)", f"{vqa_sup_n:,}/{vqa_tot_n:,} ({100*vqa_sup_n/vqa_tot_n:.1f}%)"),
]

trs = "".join(
    f'<tr>'
    f'<td style="padding:10px 14px;border:1px solid #cbd5e1;background:#f8fafc;font-weight:700;color:#1e293b;">{esc(dim)}</td>'
    f'<td style="padding:10px 14px;border:1px solid #cbd5e1;background:#eff6ff;color:#1e3a8a;">{esc(a)}</td>'
    f'<td style="padding:10px 14px;border:1px solid #cbd5e1;background:#f0fdfa;color:#115e59;">{esc(b)}</td>'
    f'<td style="padding:10px 14px;border:1px solid #cbd5e1;background:#fffbeb;color:#78350f;">{esc(c)}</td>'
    f'</tr>'
    for dim, a, b, c in comp_rows
)

def bar_row(name: str, sup: int, tot: int, color: str) -> str:
    pct = 100.0 * sup / tot
    vis_pct = max(pct, 1.2)
    return (
        f'<div style="margin:8px 0;">'
        f'<div style="display:flex;justify-content:space-between;font-size:15.5px;margin-bottom:3px;">'
        f'<b>{esc(name)}</b><span>监督 <b>{sup:,}</b> / 总长 {tot:,} tokens（<b>{pct:.2f}%</b> 算 Loss）</span></div>'
        f'<div style="width:100%;height:18px;background:#e2e8f0;border-radius:9px;overflow:hidden;">'
        f'<div style="width:{vis_pct:.2f}%;height:100%;background:{color};"></div></div></div>'
    )

naive_action_share = 100 * act_sup_med / (act_sup_med + vqa_ans_med)

show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:20px;color:#0f172a;margin-bottom:10px;">📊 三大官方 SFT 数据集全景对比矩阵</div>'
    f'<table style="width:100%;border-collapse:collapse;font-size:15.5px;">'
    f'<thead><tr>'
    f'<th style="padding:8px 10px;border:1px solid #94a3b8;background:#e2e8f0;text-align:left;">对比维度</th>'
    f'<th style="padding:8px 10px;border:1px solid #94a3b8;background:#dbeafe;color:#1e40af;text-align:left;">① Fast-RUA-SFT-Action</th>'
    f'<th style="padding:8px 10px;border:1px solid #94a3b8;background:#ccfbf1;color:#0f766e;text-align:left;">② Fast-RUA-SFT-Action-Reasoning</th>'
    f'<th style="padding:8px 10px;border:1px solid #94a3b8;background:#fef3c7;color:#92400e;text-align:left;">③ Fast-RUA-SFT-VQA</th>'
    f'</tr></thead><tbody>{trs}</tbody></table>'
    f'</div>'
)

show_html(
    f'<div style="{BASE_BOX}">'
    f'<div style="font-weight:700;font-size:18.5px;color:#0f172a;margin-bottom:8px;">📈 直观对比：监督 Token 占比悬殊（这也是 Fast-RUA 两个核心算法技巧的由来！）</div>'
    + bar_row("① Fast-RUA-SFT-Action (t000)", act_sup_n, act_tot_n, "#2563eb")
    + bar_row("② Fast-RUA-SFT-Action-Reasoning (t000)", reas_sup_n, reas_tot_n, "#0d9488")
    + bar_row("③ Fast-RUA-SFT-VQA (Super-CLEVR 902)", vqa_sup_n, vqa_tot_n, "#d97706")
    + f'<div style="margin-top:12px;padding:10px 12px;background:#fef2f2;border-left:4px solid #dc2626;border-radius:6px;font-size:16px;color:#7f1d1d;">'
    f'<b>💡 现场算笔账 —— 为什么必须做“分源独立归一化” (<code>0.5 * action_loss + 0.5 * vqa_loss</code>)？</b><br/>'
    f'1 条 Action 样本中位数仅 <b>{act_sup_med}</b> 个监督 token，而 1 条 VQA 样本中位数约 <b>{vqa_ans_med:,}</b> 个监督 token！<br/>'
    f'如果直接混在一起按所有 token 求平均，机器人 Action 的梯度权重会被稀释到只剩 <b>{naive_action_share:.1f}%</b>，90%+ 的梯度全被 VQA 吞掉！<br/>'
    f'所以 Fast-RUA 在 <code>sft/train.py</code> 里把两类样本的监督 token 数分开统计、各自求平均、再严格 <b>0.5 + 0.5</b> 相加，同时靠 <code>&lt;think&gt;\\n\\n&lt;/think&gt;\\n\\n</code> 与 <code>&lt;think&gt;\\n</code> 两种前缀让模型学会一套权重切换“极速控臂 / 深度看图”两种模式！'
    f'</div></div>'
)
""",
    ),
]


def main() -> None:
    ns: dict[str, Any] = {}
    nb_cells: list[dict[str, Any]] = []
    exec_count = 0

    for kind, src in CELLS:
        if kind == "md":
            nb_cells.append(md_cell(src))
        else:
            exec_count += 1
            print(f"[build_nb] Running code cell {exec_count}...", flush=True)
            nb_cells.append(code_cell(src, ns, exec_count))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Fast-RUA Server (Python 3.12)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.15",
            },
        },
        "cells": nb_cells,
    }

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[build_nb] DONE! Wrote {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(nb_cells)} cells, {exec_count} executed code cells)")


if __name__ == "__main__":
    main()
