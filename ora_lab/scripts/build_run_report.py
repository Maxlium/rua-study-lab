#!/usr/bin/env python3
"""Generate a standalone visual HTML report for an ORA simulation/real run."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


def img_to_data_uri(path: Path, quality: int = 86) -> str:
    if not path.is_file():
        return ""
    with Image.open(path) as im:
        im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def load_run_data(run_dir: Path) -> dict[str, Any]:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "runtime-metrics.json").read_text(encoding="utf-8"))
    finish_path = run_dir / "control" / "policy-finish.json"
    finish = json.loads(finish_path.read_text(encoding="utf-8")) if finish_path.is_file() else {}
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    t0 = events[0]["time"]
    tool_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    steps: list[dict[str, Any]] = []
    buf_tools: list[str] = []
    buf_errs: list[dict[str, Any]] = []

    for e in events:
        et = e.get("type")
        dt = e.get("time", t0) - t0
        if et == "tool_result":
            tname = str(e.get("tool") or "unknown")
            tool_counts[tname] += 1
            buf_tools.append(tname)
        elif et == "tool_error":
            tname = str(e.get("tool") or "unknown")
            code = str((e.get("error") or {}).get("code") or "error")
            error_counts[f"{tname}:{code}"] += 1
            buf_errs.append({
                "t": round(dt, 1),
                "tool": tname,
                "view": (e.get("arguments") or {}).get("view", ""),
                "code": code,
            })
        elif et == "action_submitted":
            act = e["action"]
            steps.append({
                "idx": len(steps),
                "t_submit": round(dt, 1),
                "action": act["action"],
                "obs_id": act["observation_id"],
                "tools": list(buf_tools),
                "errors": list(buf_errs),
            })
            buf_tools, buf_errs = [], []
        elif et == "motion_receipt" and steps:
            rec = e["record"]
            s = steps[-1]
            s["t_done"] = round(dt, 1)
            s["act_s"] = round(float(e.get("duration_s", 0.0)), 2)
            s["steps_used"] = int(rec.get("steps_used", 0))
            s["motion_status"] = str(rec.get("motion_status") or "unknown")
            b = rec.get("before", {}).get("right", {})
            a = rec.get("after", {}).get("right", {})
            s["before_xyz"] = [round(v, 4) for v in b.get("pose_xyz_xyzw", [0, 0, 0])[:3]]
            s["after_xyz"] = [round(v, 4) for v in a.get("pose_xyz_xyzw", [0, 0, 0])[:3]]
            s["before_grip"] = round(float(b.get("gripper", 0.0)), 3)
            s["after_grip"] = round(float(a.get("gripper", 0.0)), 3)

    # Collect observations sorted by index
    obs_root = run_dir / "policy-observations"
    obs_dirs = sorted(obs_root.iterdir()) if obs_root.is_dir() else []

    return {
        "result": result,
        "metrics": metrics,
        "finish": finish,
        "tool_counts": tool_counts,
        "error_counts": error_counts,
        "steps": steps,
        "obs_dirs": obs_dirs,
    }


def classify_phase(idx: int, action: str) -> tuple[str, str]:
    if idx <= 5:
        return ("阶段 1：粗定位与视角探索", "phase1")
    if idx <= 14:
        return ("阶段 2：高度对准与水平推进", "phase2")
    if action == "set_gripper" or idx == 15:
        return ("阶段 3：夹爪精准闭合抓取", "phase3")
    return ("阶段 4：直线拉出与官方验收", "phase4")


def build_trajectory_svg(steps: list[dict[str, Any]]) -> str:
    if not steps:
        return ""
    pts = [steps[0]["before_xyz"]] + [s["after_xyz"] for s in steps]
    grips = [steps[0]["before_grip"]] + [s["after_grip"] for s in steps]
    n = len(pts)

    w, h = 880, 290
    pad_l, pad_r, pad_t, pad_b = 58, 24, 24, 38
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]

    # Normalize X/Y on left plot (top-down / axis curves), Z & Gripper on same normalized grid?
    # Better: 2 side-by-side clean panels: Left = XYZ (cm relative or meters), Right = Gripper aperture
    # Let's render 1 clean multi-series chart for X, Y, Z-1.0 (in cm) so everything is super readable!
    series = [
        ("X (cm)", [v * 100 for v in xs], "#38bdf8"),
        ("Y (cm, 推进/拉出轴)", [v * 100 for v in ys], "#34d399"),
        ("Z - 1.00m (cm, 高度)", [(v - 1.0) * 100 for v in zs], "#f59e0b"),
    ]
    all_vals = [v for _, arr, _ in series for v in arr]
    vmin, vmax = min(all_vals) - 3.0, max(all_vals) + 3.0

    def sx(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * pw

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - vmin) / max(1e-6, vmax - vmin)) * ph

    lines = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="TCP 3D 轨迹变化">']
    # Phase bands
    bands = [
        (0, 6, "rgba(56,189,248,0.08)", "Phase 1 探索"),
        (6, 15, "rgba(168,85,247,0.08)", "Phase 2 对准推进"),
        (15, 16, "rgba(244,63,94,0.16)", "抓"),
        (16, 19, "rgba(34,197,94,0.10)", "Phase 4 拉出"),
    ]
    for a, b, col, lbl in bands:
        x1, x2 = sx(a), sx(min(b, n - 1))
        lines.append(f'<rect x="{x1:.1f}" y="{pad_t}" width="{max(2.0, x2-x1):.1f}" height="{ph}" fill="{col}" />')
        lines.append(f'<text x="{(x1+x2)/2:.1f}" y="{pad_t+14}" text-anchor="middle" fill="#94a3b8" font-size="11">{lbl}</text>')

    # Horizontal grid
    for tick in range(int(vmin // 10) * 10, int(vmax // 10 + 1) * 10 + 1, 10):
        if vmin <= tick <= vmax:
            y = sy(tick)
            lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1" />')
            lines.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{tick}</text>')

    # X axis ticks
    for i in range(n):
        x = sx(i)
        if i in (0, 3, 6, 9, 12, 15, 16, 18, 19):
            lbl = "起" if i == 0 else f"#{i-1}"
            lines.append(f'<text x="{x:.1f}" y="{h-12}" text-anchor="middle" fill="#94a3b8" font-size="11">{lbl}</text>')

    # Series paths + points
    for name, arr, color in series:
        d = " ".join(f"{'M' if i == 0 else 'L'} {sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(arr))
        lines.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" />')
        for i, v in enumerate(arr):
            r = 4.5 if i in (15, 16, n - 1) else 2.8
            lines.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="{r}" fill="{color}" />')

    # Vertical marker for grasp (#15 -> index 16)
    gx = sx(16)
    lines.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t+ph}" stroke="#fb7185" stroke-dasharray="4 3" stroke-width="1.5" />')
    lines.append(f'<text x="{gx+4:.1f}" y="{pad_t+ph-8}" fill="#fda4af" font-size="11">夹爪闭合 (0.99→0.22)</text>')

    # Axis label
    lines.append(f'<text x="14" y="{pad_t+ph/2:.1f}" transform="rotate(-90 14 {pad_t+ph/2:.1f})" text-anchor="middle" fill="#94a3b8" font-size="11">位置 (cm)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_html(run_dir: Path, data: dict[str, Any]) -> str:
    res = data["result"]
    met = data["metrics"]
    fin = data["finish"]
    steps = data["steps"]
    obs_dirs = data["obs_dirs"]
    tool_counts = data["tool_counts"]

    lat = met["latency"]
    work = met["workload"]
    cache = met["cache"]

    wall_s = float(res["wall_duration_s"])
    llm_s = float(lat["agent_turn_s"]["total"])
    tool_s = float(lat["tool_call_s"]["total"])
    sim_s = float(lat["environment_actuation_s"]["total"])
    other_s = max(0.0, wall_s - llm_s - tool_s - sim_s)

    in_tok = int(work["input_tokens"])
    cached_tok = int(work["cached_input_tokens"])
    uncached_tok = int(work["uncached_input_tokens"])
    out_tok = int(work["output_tokens"])
    reason_tok = int(work["reasoning_output_tokens"])
    cache_pct = (cached_tok / in_tok * 100.0) if in_tok else 0.0

    # Keyframe milestones: (obs_idx, title, subtitle)
    keyframe_specs = [
        (0, "Obs 0 · 初始状态", "t=0s · 夹爪张开 (0.98)，开始多视角观测"),
        (1, "Obs 1 · 首次移动", "t=72s · 经历3次深度边界自纠错后接近柜体"),
        (6, "Obs 6 · 调整俯仰/视野", "t=192s · 腕部近距确认中层抽屉把手位置"),
        (8, "Obs 8 · 降至把手高度", "t=230s · 精准下降至 z = 1.02 m"),
        (12, "Obs 12 · 水平推进对准", "t=261s · 零报错稳定沿 -Y 接近把手"),
        (15, "Obs 15 · 套入把手位置", "t=293s · 抵达抓点 y = -0.126 m"),
        (16, "Obs 16 · 夹爪闭合夹紧", "t=298s · 一次抓牢把手 (0.99 → 0.22)"),
        (19, "Obs 19 · 拉开抽屉成功", "t=326s · 直线拉出 14.3 cm · 官方判定成功"),
    ]

    keyframes_html = []
    for obs_idx, title, desc in keyframe_specs:
        if obs_idx < len(obs_dirs):
            od = obs_dirs[obs_idx]
            ag_uri = img_to_data_uri(od / "agentview" / "rgb.png")
            wr_uri = img_to_data_uri(od / "wrist" / "rgb.png")
            keyframes_html.append(f"""
            <div class="kf-card">
              <div class="kf-head"><strong>{html.escape(title)}</strong><span>{html.escape(desc)}</span></div>
              <div class="kf-imgs">
                <figure><img src="{ag_uri}" alt="agentview {obs_idx}" /><figcaption>主视角 (agentview)</figcaption></figure>
                <figure><img src="{wr_uri}" alt="wrist {obs_idx}" /><figcaption>腕部视角 (wrist)</figcaption></figure>
              </div>
            </div>""")

    # Latency bar items
    lat_items = [
        ("大模型思考 (64 次 DeepSeek 调用)", llm_s, "#38bdf8"),
        ("感知/预览工具调用 (109 次)", tool_s, "#a855f7"),
        ("仿真机械臂执行 (19 个动作 / 1297 步)", sim_s, "#22c55e"),
        ("观测渲染 / 管道与封装开销", other_s, "#64748b"),
    ]
    lat_bars_html = []
    for label, sec, color in lat_items:
        pct = sec / wall_s * 100.0
        lat_bars_html.append(f"""
        <div class="bar-row">
          <div class="bar-meta"><span>{html.escape(label)}</span><span><strong>{sec:.1f} s</strong> ({pct:.1f}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>
        </div>""")

    # Tool counts bars
    max_tc = max(tool_counts.values()) if tool_counts else 1
    tool_desc = {
        "mark_point": "RGB-D 点击像素反投影 3D 坐标",
        "preview_move": "动作执行前运动学安全预览",
        "move_pose": "控制末端移动至目标位姿",
        "observe": "获取多视角 RGB + 3D 三视图点云",
        "check_task": "向环境核验当前任务进度",
        "close_gripper": "闭合夹爪抓取目标",
        "finish_episode": "确认成功后提交结束",
    }
    tool_bars_html = []
    for name, cnt in tool_counts.most_common():
        pct = cnt / max_tc * 100.0
        desc = tool_desc.get(name, "")
        tool_bars_html.append(f"""
        <div class="bar-row">
          <div class="bar-meta"><span><code>{html.escape(name)}</code> <small>{html.escape(desc)}</small></span><span><strong>{cnt} 次</strong></span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:#60a5fa;"></div></div>
        </div>""")

    # Step rows
    step_rows_html = []
    for s in steps:
        phase_lbl, phase_cls = classify_phase(s["idx"], s["action"])
        t_summary = Counter(s["tools"])
        tools_str = ", ".join(f"{k}×{v}" for k, v in t_summary.most_common()) or "-"
        err_badge = (
            f'<span class="badge warn">{len(s["errors"])} 次深度边界自纠错</span>'
            if s["errors"]
            else '<span class="badge ok">0 报错</span>'
        )
        act_badge = "grasp" if s["action"] == "set_gripper" else "move"
        xyz = s["after_xyz"]
        step_rows_html.append(f"""
        <tr>
          <td><strong>#{s['idx']:02d}</strong></td>
          <td><span class="phase-pill {phase_cls}">{html.escape(phase_lbl.split('：')[0])}</span></td>
          <td>{s['t_submit']:.1f}s → {s['t_done']:.1f}s</td>
          <td><span class="act-pill {act_badge}">{html.escape(s['action'])}</span></td>
          <td><code>[{xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:.3f}]</code></td>
          <td>{s['before_grip']:.2f} → <strong>{s['after_grip']:.2f}</strong></td>
          <td>{s['steps_used']} 步 ({s['act_s']:.2f}s)</td>
          <td><small>{html.escape(tools_str)}</small></td>
          <td>{err_badge}</td>
        </tr>""")

    traj_svg = build_trajectory_svg(steps)
    verdict_ok = bool(res.get("official_success"))
    run_id = res.get("run_id", run_dir.name)
    finish_reason = fin.get("reason", "")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ORA RUA 运行可视化分析 · {html.escape(run_id)}</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111a2e; --card2: #16223b; --border: #22304f;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e;
    --amber: #f59e0b; --purple: #a855f7; --rose: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.6;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 28px 20px 64px; }}
  header {{
    background: linear-gradient(135deg, #0f1f3d 0%, #16294a 60%, #102a3c 100%);
    border: 1px solid var(--border); border-radius: 16px; padding: 24px 28px; margin-bottom: 22px;
  }}
  .top-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: 0.2px; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 6px; word-break: break-all; }}
  .status-pill {{
    padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 14px;
    background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.4);
  }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 18px; }}
  .kpi {{
    background: rgba(15,23,42,0.7); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 2px; color: #f8fafc; }}
  .kpi .sub {{ font-size: 11px; color: #94a3b8; margin-top: 2px; }}

  section {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px 22px; margin-bottom: 20px;
  }}
  h2 {{ margin: 0 0 14px; font-size: 18px; display: flex; align-items: center; gap: 8px; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }}

  /* Flowchart */
  .flow-wrap {{ overflow-x: auto; padding: 6px 0; }}
  .flow-svg {{ width: 100%; min-width: 820px; height: auto; display: block; }}

  /* Keyframes */
  .kf-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(265px, 1fr)); gap: 14px; }}
  .kf-card {{ background: var(--card2); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }}
  .kf-head {{ display: flex; flex-direction: column; gap: 2px; margin-bottom: 10px; }}
  .kf-head strong {{ font-size: 14px; color: #f8fafc; }}
  .kf-head span {{ font-size: 12px; color: var(--muted); }}
  .kf-imgs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .kf-imgs figure {{ margin: 0; }}
  .kf-imgs img {{ width: 100%; border-radius: 8px; border: 1px solid #2b3c5e; display: block; }}
  .kf-imgs figcaption {{ font-size: 11px; color: var(--muted); text-align: center; margin-top: 4px; }}

  /* Bars */
  .bar-row {{ margin-bottom: 12px; }}
  .bar-meta {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; gap: 8px; }}
  .bar-meta small {{ color: var(--muted); margin-left: 6px; }}
  .bar-track {{ height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; border: 1px solid #1e293b; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}

  /* Chart */
  .chart-svg {{ width: 100%; height: auto; display: block; background: #0c1426; border-radius: 10px; border: 1px solid var(--border); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 10px; font-size: 12px; color: var(--muted); }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}

  /* Table */
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }}
  th {{ color: var(--muted); font-weight: 600; background: #0e172a; position: sticky; top: 0; }}
  tr:hover td {{ background: rgba(56,189,248,0.05); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #bae6fd; }}
  .phase-pill, .act-pill, .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap;
  }}
  .phase1 {{ background: rgba(56,189,248,0.15); color: #7dd3fc; }}
  .phase2 {{ background: rgba(168,85,247,0.16); color: #d8b4fe; }}
  .phase3 {{ background: rgba(244,63,94,0.18); color: #fda4af; }}
  .phase4 {{ background: rgba(34,197,94,0.16); color: #86efac; }}
  .act-pill.move {{ background: #1e293b; color: #cbd5e1; }}
  .act-pill.grasp {{ background: rgba(244,63,94,0.22); color: #fecdd3; }}
  .badge.ok {{ background: rgba(34,197,94,0.12); color: #86efac; }}
  .badge.warn {{ background: rgba(245,158,11,0.18); color: #fcd34d; }}

  .insight-box {{
    background: rgba(56,189,248,0.08); border-left: 4px solid var(--accent);
    padding: 14px 16px; border-radius: 0 10px 10px 0; font-size: 14px;
  }}
  .insight-box ul {{ margin: 8px 0 0; padding-left: 18px; }}
  .insight-box li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="top-row">
      <div>
        <h1>ORA RUA 仿真运行可视化报告 · LIBERO <code>libero_goal/0</code></h1>
        <div class="subtitle">任务：打开柜子中间抽屉（Open the middle drawer of the cabinet） · Run ID: <code>{html.escape(run_id)}</code></div>
      </div>
      <div class="status-pill">{"✓ 官方验收成功 (official_success = true)" if verdict_ok else "未完成"}</div>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">总耗时</div><div class="val">{int(wall_s//60)}m {int(wall_s%60):02d}s</div><div class="sub">{wall_s:.1f} s（官方基准 ~21m）</div></div>
      <div class="kpi"><div class="lbl">机械臂动作数</div><div class="val">{res['decisions']} 步</div><div class="sub">18 次移动 + 1 次闭合（0 拒单）</div></div>
      <div class="kpi"><div class="lbl">大模型调用</div><div class="val">{res['model_calls']} 轮</div><div class="sub">DeepSeek-Flash · 均耗时 {lat['agent_turn_s']['mean']:.2f}s</div></div>
      <div class="kpi"><div class="lbl">工具调用 / 自纠错</div><div class="val">{sum(tool_counts.values())} / 14</div><div class="sub">14 次深度边缘报错全部自动恢复</div></div>
      <div class="kpi"><div class="lbl">Prompt KV-Cache</div><div class="val">{cache_pct:.1f}%</div><div class="sub">未命中输入仅 {uncached_tok:,} tok</div></div>
      <div class="kpi"><div class="lbl">人工干预</div><div class="val">0 次</div><div class="sub">全自主零样本完成</div></div>
    </div>
  </header>

  <section>
    <h2>1. RUA 执行总流程图（含感知自纠错与安全闭环）</h2>
    <div class="flow-wrap">
      <svg viewBox="0 0 1120 340" class="flow-svg" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
          </marker>
          <marker id="arr-warn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b"/>
          </marker>
          <marker id="arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#22c55e"/>
          </marker>
        </defs>

        <!-- Start -->
        <rect x="18" y="110" width="145" height="92" rx="12" fill="#16223b" stroke="#38bdf8" stroke-width="2"/>
        <text x="90" y="140" text-anchor="middle" fill="#f8fafc" font-size="14" font-weight="700">开始 · 任务输入</text>
        <text x="90" y="162" text-anchor="middle" fill="#94a3b8" font-size="11">打开中层抽屉</text>
        <text x="90" y="180" text-anchor="middle" fill="#7dd3fc" font-size="11">Obs 0 多视角+点云</text>

        <!-- Phase 1 -->
        <rect x="200" y="95" width="195" height="122" rx="12" fill="#13233f" stroke="#38bdf8" stroke-width="2"/>
        <text x="297" y="122" text-anchor="middle" fill="#7dd3fc" font-size="13" font-weight="700">阶段 1：粗定位与探索</text>
        <text x="297" y="143" text-anchor="middle" fill="#e2e8f0" font-size="11">Action #00 ~ #05 (0→192s)</text>
        <text x="297" y="162" text-anchor="middle" fill="#94a3b8" font-size="11">mark_point × 40+ 反投影3D</text>
        <text x="297" y="180" text-anchor="middle" fill="#94a3b8" font-size="11">挪近腕部相机确认把手位置</text>
        <text x="297" y="198" text-anchor="middle" fill="#fcd34d" font-size="11">触发 14 次深度边缘纠错</text>

        <!-- Error self-recovery loop above Phase 1 -->
        <rect x="210" y="12" width="175" height="52" rx="10" fill="rgba(245,158,11,0.14)" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4 3"/>
        <text x="297" y="34" text-anchor="middle" fill="#fcd34d" font-size="12" font-weight="700">深度边界自纠错回路</text>
        <text x="297" y="52" text-anchor="middle" fill="#fde68a" font-size="10">depth_discontinuity → 换像素/拉近重测</text>
        <path d="M 255 95 C 255 75, 255 75, 255 64" fill="none" stroke="#f59e0b" stroke-width="1.8" marker-end="url(#arr-warn)"/>
        <path d="M 340 64 C 340 75, 340 75, 340 95" fill="none" stroke="#f59e0b" stroke-width="1.8" marker-end="url(#arr-warn)"/>

        <!-- Phase 2 -->
        <rect x="432" y="95" width="195" height="122" rx="12" fill="#1c193b" stroke="#a855f7" stroke-width="2"/>
        <text x="529" y="122" text-anchor="middle" fill="#d8b4fe" font-size="13" font-weight="700">阶段 2：高度对准与推进</text>
        <text x="529" y="143" text-anchor="middle" fill="#e2e8f0" font-size="11">Action #06 ~ #14 (192→293s)</text>
        <text x="529" y="162" text-anchor="middle" fill="#94a3b8" font-size="11">降至 z = 1.020 m 齐平把手</text>
        <text x="529" y="180" text-anchor="middle" fill="#94a3b8" font-size="11">沿 -Y 渐进推进至 -0.126 m</text>
        <text x="529" y="198" text-anchor="middle" fill="#86efac" font-size="11">零报错 · 每步先 preview_move</text>

        <!-- Phase 3 -->
        <rect x="664" y="95" width="170" height="122" rx="12" fill="#2d1527" stroke="#fb7185" stroke-width="2"/>
        <text x="749" y="122" text-anchor="middle" fill="#fda4af" font-size="13" font-weight="700">阶段 3：夹爪闭合</text>
        <text x="749" y="143" text-anchor="middle" fill="#e2e8f0" font-size="11">Action #15 (298s)</text>
        <text x="749" y="164" text-anchor="middle" fill="#94a3b8" font-size="11">set_gripper (close)</text>
        <text x="749" y="184" text-anchor="middle" fill="#fecdd3" font-size="11">开合度 0.99 → 0.22</text>
        <text x="749" y="201" text-anchor="middle" fill="#86efac" font-size="11">一次稳稳夹住把手</text>

        <!-- Phase 4 -->
        <rect x="871" y="95" width="228" height="122" rx="12" fill="#0f2922" stroke="#22c55e" stroke-width="2"/>
        <text x="985" y="122" text-anchor="middle" fill="#86efac" font-size="13" font-weight="700">阶段 4：直线拉出与验收</text>
        <text x="985" y="143" text-anchor="middle" fill="#e2e8f0" font-size="11">Action #16 ~ #18 (305→331s)</text>
        <text x="985" y="162" text-anchor="middle" fill="#94a3b8" font-size="11">保持 z=1.02m 沿 +Y 拉出 14.3cm</text>
        <text x="985" y="180" text-anchor="middle" fill="#94a3b8" font-size="11">check_task × 2 → finish_episode</text>
        <text x="985" y="198" text-anchor="middle" fill="#4ade80" font-size="12" font-weight="700">✓ official_success = true</text>

        <!-- Connecting arrows -->
        <line x1="163" y1="156" x2="196" y2="156" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="395" y1="156" x2="428" y2="156" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="627" y1="156" x2="660" y2="156" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="834" y1="156" x2="867" y2="156" stroke="#22c55e" stroke-width="2" marker-end="url(#arr-ok)"/>

        <!-- Bottom shared inner loop bar -->
        <rect x="200" y="252" width="899" height="68" rx="12" fill="#0e172a" stroke="#334155" stroke-width="1.5"/>
        <text x="649" y="276" text-anchor="middle" fill="#cbd5e1" font-size="13" font-weight="700">每一步共享的 ORA 安全闭环（重复 19 个决策周期）</text>
        <text x="649" y="300" text-anchor="middle" fill="#94a3b8" font-size="12">① observe 采集双视角 RGB-D + 3D 点云  →  ② DeepSeek 思考 + mark_point 定位  →  ③ preview_move 运动学预览  →  ④ move_pose/set_gripper 执行  →  ⑤ 回执 (Receipt) + 新观测</text>
        <path d="M 529 217 L 529 250" fill="none" stroke="#475569" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#arr)"/>
      </svg>
    </div>
  </section>

  <section>
    <h2>2. 关键帧画面演进（主视角 + 腕部视角实拍）</h2>
    <div class="kf-grid">
      {''.join(keyframes_html)}
    </div>
  </section>

  <section>
    <h2>3. 机械臂末端 (TCP) 3D 轨迹变化（19 个动作）</h2>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i> X 轴左右 (cm)</span>
      <span><i class="dot" style="background:#34d399"></i> Y 轴前后推进/拉出 (cm)</span>
      <span><i class="dot" style="background:#f59e0b"></i> Z 高度偏移 Z-1.00m (cm)</span>
    </div>
    {traj_svg}
  </section>

  <div class="grid2">
    <section>
      <h2>4. 耗时分解（总计 {wall_s:.1f} s）</h2>
      {''.join(lat_bars_html)}
      <p style="font-size:12px;color:var(--muted);margin-top:12px;">
        <strong>结论：</strong>73.5% 的时间花在大模型多轮推理上（平均 {lat['agent_turn_s']['mean']:.2f}s/轮），机械臂仿真执行只占 6.3%。
      </p>
    </section>

    <section>
      <h2>5. 工具调用分布（共 {sum(tool_counts.values())} 次成功 + 14 次深度报错恢复）</h2>
      {''.join(tool_bars_html)}
      <p style="font-size:12px;color:var(--muted);margin-top:12px;">
        <strong>Token 统计：</strong>总输入 {in_tok:,}（KV-Cache 命中 {cached_tok:,}，命中率 <strong>{cache_pct:.1f}%</strong>，实际未命中输入仅 {uncached_tok:,}）；输出 {out_tok:,}（其中思考链 {reason_tok:,}）。
      </p>
    </section>
  </div>

  <section>
    <h2>6. 对我们下一步 UR7e + Pika 实机部署的核心启发</h2>
    <div class="insight-box">
      <strong>这次仿真已经把 ORA 的底层机制和瓶颈完全暴露出来了：</strong>
      <ul>
        <li><strong>为什么前 192 秒花掉了整趟运行 58% 的时间？</strong> 因为 <code>ora local</code> 绑定的是 <code>local_atomic_cpu_v1</code> 精简工具面（仅开放 9 个基础原子工具，并未挂载本机 4090 已装好的 <strong>SAM 3</strong> 和 <strong>Contact-GraspNet</strong>），大模型只能靠 <code>mark_point</code> 手动点 56 次像素去反投影找抽屉把手（还撞了 14 次深度边缘报错）。</li>
        <li><strong>我们刚在 4090 上装好的 GPU 感知服务正好直击痛点：</strong> 到了你的 UR7e + 三路 RealSense 实机上，直接调用已经通过自检的 <strong>SAM 3（文本直接分割目标）+ Contact-GraspNet（直接给 6-DoF 3D 抓取位姿）</strong>，可以把“反复打点探索”压缩到几秒内一步定位！</li>
        <li><strong>安全模式完全可复用到实机：</strong> 注意到模型每执行一次 <code>move_pose</code> 前都先调了 <code>preview_move</code>（18/18 零违规），接入 UR7e 时我们把“电子围栏检查 + 人工批准（<code>ora cell board</code>）”挂在同样的位置，就能保证实机零撞桌。</li>
      </ul>
      <div style="margin-top:8px;color:#94a3b8;font-size:12px;">官方结束说明：{html.escape(finish_reason)}</div>
    </div>
  </section>

  <section>
    <h2>7. 完整 19 步动作执行明细</h2>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>步序</th><th>阶段</th><th>时间窗</th><th>动作</th>
            <th>执行后 TCP (m)</th><th>夹爪开合</th><th>仿真耗时</th><th>本步前工具调用</th><th>自纠错</th>
          </tr>
        </thead>
        <tbody>
          {''.join(step_rows_html)}
        </tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a visual HTML analysis report for an ORA run.")
    parser.add_argument("run_dir", type=Path, help="Path to an ORA run directory")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output HTML file path")
    args = parser.parse_args()

    data = load_run_data(args.run_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(args.run_dir, data), encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
