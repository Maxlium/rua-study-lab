#!/usr/bin/env python3
"""Generate a standalone side-by-side HTML comparison report for 9-tool CPU vs 17-tool GPU ORA runs."""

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


def img_to_data_uri(path: Path, max_w: int = 520, quality: int = 84) -> str:
    if not path.is_file():
        return ""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            new_h = max(1, int(im.height * (max_w / im.width)))
            im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_run(run_dir: Path) -> dict[str, Any]:
    res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "runtime-metrics.json").read_text(encoding="utf-8"))
    fin_p = run_dir / "control" / "policy-finish.json"
    fin = json.loads(fin_p.read_text(encoding="utf-8")) if fin_p.is_file() else {}
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    t0 = events[0]["time"]
    tools: Counter[str] = Counter()
    errors: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    groundings: list[dict[str, Any]] = []
    buf_t: list[str] = []
    buf_e: list[str] = []

    for e in events:
        et = e.get("type")
        dt = (e.get("time") or e.get("finished") or t0) - t0
        if et == "tool_result":
            tname = str(e.get("tool") or "unknown")
            tools[tname] += 1
            buf_t.append(tname)
            if tname == "vision_ground":
                r = e.get("result") or {}
                groundings.append({
                    "t": round(dt, 1),
                    "camera": r.get("camera") or (e.get("arguments") or {}).get("camera", ""),
                    "text": (e.get("arguments") or {}).get("text", ""),
                    "query_id": r.get("query_id") or "",
                    "backend": (r.get("backend") or {}).get("id", "sam3"),
                    "candidates": r.get("candidate_previews") or [],
                })
        elif et == "tool_error":
            code = str((e.get("error") or {}).get("code") or "error")
            errors.append({"t": round(dt, 1), "tool": str(e.get("tool")), "code": code})
            buf_e.append(code)
        elif et == "action_submitted":
            act = e["action"]
            steps.append({
                "idx": len(steps),
                "t0": round(dt, 1),
                "action": act["action"],
                "tools": list(buf_t),
                "errs": list(buf_e),
            })
            buf_t, buf_e = [], []
        elif et == "motion_receipt" and steps:
            rec = e["record"]
            s = steps[-1]
            s["t1"] = round(dt, 1)
            s["act_s"] = round(float(e.get("duration_s", 0.0)), 2)
            s["steps_used"] = int(rec.get("steps_used", 0))
            s["status"] = str(rec.get("execution_status") or rec.get("motion_status") or "ok")
            s["failure_code"] = rec.get("failure_code")
            s["strategy"] = rec.get("motion_strategy") or ""
            b = (rec.get("before") or {}).get("right") or {}
            a = (rec.get("after") or {}).get("right") or {}
            s["before_xyz"] = [round(v, 4) for v in b.get("pose_xyz_xyzw", [0, 0, 0])[:3]]
            s["after_xyz"] = [round(v, 4) for v in a.get("pose_xyz_xyzw", [0, 0, 0])[:3]]
            s["before_grip"] = round(float(b.get("gripper", 0.0)), 2)
            s["after_grip"] = round(float(a.get("gripper", 0.0)), 2)

    obs_dirs = sorted((run_dir / "policy-observations").iterdir()) if (run_dir / "policy-observations").is_dir() else []
    gq_root = run_dir / "openeta-tool-artifacts" / "grounding-queries"
    gq_dirs = sorted(gq_root.iterdir()) if gq_root.is_dir() else []

    return {
        "dir": run_dir,
        "result": res,
        "metrics": met,
        "finish": fin,
        "tools": tools,
        "errors": errors,
        "steps": steps,
        "groundings": groundings,
        "obs_dirs": obs_dirs,
        "gq_dirs": gq_dirs,
    }


def build_dual_trajectory_svg(cpu_steps: list[dict[str, Any]], gpu_steps: list[dict[str, Any]]) -> str:
    """Compare Y (push/pull) and Z (height) trajectories normalized by step progress."""
    def extract(steps: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
        pts = [steps[0]["before_xyz"]] + [s["after_xyz"] for s in steps]
        ys = [p[1] * 100 for p in pts]
        zs = [(p[2] - 1.0) * 100 for p in pts]
        return ys, zs

    cy, cz = extract(cpu_steps)
    gy, gz = extract(gpu_steps)

    w, h = 920, 290
    pad_l, pad_r, pad_t, pad_b = 58, 28, 28, 38
    mid_gap = 46
    pw = (w - pad_l - pad_r - mid_gap) / 2
    ph = h - pad_t - pad_b

    def panel(ox: float, title: str, c_arr: list[float], g_arr: list[float], unit: str) -> str:
        vals = c_arr + g_arr
        vmin, vmax = min(vals) - 3.0, max(vals) + 3.0

        def sx(i: int, n: int) -> float:
            return ox + (i / max(1, n - 1)) * pw

        def sy(v: float) -> float:
            return pad_t + (1.0 - (v - vmin) / max(1e-6, vmax - vmin)) * ph

        out = [f'<rect x="{ox:.1f}" y="{pad_t}" width="{pw:.1f}" height="{ph}" rx="8" fill="#0c1426" stroke="#1e293b"/>']
        out.append(f'<text x="{ox + pw/2:.1f}" y="{pad_t - 9}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="700">{title}</text>')
        step_tick = 10
        for t in range(int(vmin // step_tick) * step_tick, int(vmax // step_tick + 1) * step_tick + 1, step_tick):
            if vmin <= t <= vmax:
                y = sy(t)
                out.append(f'<line x1="{ox:.1f}" y1="{y:.1f}" x2="{ox+pw:.1f}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
                out.append(f'<text x="{ox - 7:.1f}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{t}</text>')

        for pct, lbl in ((0.0, "起点 0%"), (0.5, "进度 50%"), (1.0, "完成 100%")):
            x = ox + pct * pw
            out.append(f'<text x="{x:.1f}" y="{h - 14}" text-anchor="middle" fill="#94a3b8" font-size="10">{lbl}</text>')

        # CPU dashed amber
        d_c = " ".join(f"{'M' if i == 0 else 'L'} {sx(i, len(c_arr)):.1f},{sy(v):.1f}" for i, v in enumerate(c_arr))
        out.append(f'<path d="{d_c}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 3" opacity="0.85"/>')
        for i, v in enumerate(c_arr):
            out.append(f'<circle cx="{sx(i, len(c_arr)):.1f}" cy="{sy(v):.1f}" r="2.4" fill="#f59e0b"/>')

        # GPU solid cyan/green
        d_g = " ".join(f"{'M' if i == 0 else 'L'} {sx(i, len(g_arr)):.1f},{sy(v):.1f}" for i, v in enumerate(g_arr))
        out.append(f'<path d="{d_g}" fill="none" stroke="#38bdf8" stroke-width="3" stroke-linejoin="round"/>')
        for i, v in enumerate(g_arr):
            out.append(f'<circle cx="{sx(i, len(g_arr)):.1f}" cy="{sy(v):.1f}" r="4.2" fill="#38bdf8" stroke="#0b1120" stroke-width="1.2"/>')

        out.append(f'<text x="{ox + 8:.1f}" y="{pad_t + 16}" fill="#94a3b8" font-size="10">单位: {unit}</text>')
        return "\n".join(out)

    p1 = panel(pad_l, "Z 高度变化 (Z - 1.00m)：GPU 版第 1 步一步到位", cz, gz, "cm")
    p2 = panel(pad_l + pw + mid_gap, "Y 推进/拉出轴：GPU 版无反复试探直接抓取拉出", cy, gy, "cm")
    return f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="9工具 vs 17工具 轨迹对比">\n{p1}\n{p2}\n</svg>'


def render_html(cpu: dict[str, Any], gpu: dict[str, Any]) -> str:
    cr, gr = cpu["result"], gpu["result"]
    cm, gm = cpu["metrics"], gpu["metrics"]
    cw, gw = cm["workload"], gm["workload"]
    cl, gl = cm["latency"], gm["latency"]

    c_wall, g_wall = float(cr["wall_duration_s"]), float(gr["wall_duration_s"])
    c_act_s, g_act_s = float(cl["environment_actuation_s"]["total"]), float(gl["environment_actuation_s"]["total"])
    c_llm_s, g_llm_s = float(cl["agent_turn_s"]["total"]), float(gl["agent_turn_s"]["total"])
    c_tool_s, g_tool_s = float(cl["tool_call_s"]["total"]), float(gl["tool_call_s"]["total"])
    c_in, g_in = int(cw["input_tokens"]), int(gw["input_tokens"])
    c_cache = int(cw["cached_input_tokens"]) / max(1, c_in) * 100
    g_cache = int(gw["cached_input_tokens"]) / max(1, g_in) * 100

    # SAM3 visual showcase
    sam3_cards = []
    for idx, gq_dir in enumerate(gpu["gq_dirs"]):
        meta = gpu["groundings"][idx] if idx < len(gpu["groundings"]) else {}
        cam = meta.get("camera", f"camera-{idx}")
        txt = meta.get("text", "")
        t_s = meta.get("t", 0.0)
        ov_uri = img_to_data_uri(gq_dir / "overlay.png", max_w=360)
        c0_uri = img_to_data_uri(gq_dir / "candidate-T0.png", max_w=540)
        sam3_cards.append(f"""
        <div class="sam-card">
          <div class="sam-head">
            <span class="sam-badge">SAM 3 · vision_ground #{idx+1}</span>
            <span class="sam-time">t = {t_s:.1f}s · 相机: <code>{html.escape(cam)}</code></span>
          </div>
          <div class="sam-prompt">文本提示：<code>"{html.escape(txt)}"</code></div>
          <div class="sam-imgs">
            <figure><img src="{ov_uri}" alt="SAM3 overlay {idx}" /><figcaption>整图掩码叠加 (overlay)</figcaption></figure>
            <figure><img src="{c0_uri}" alt="SAM3 top candidate {idx}" /><figcaption>Top-1 候选框放大与坐标标定 (candidate-T0)</figcaption></figure>
          </div>
        </div>""")

    # GPU run 8-observation filmstrip
    gpu_obs_labels = [
        ("Obs 0 · 起点", "t=0s · 初始双视角，随后调 2 次 SAM 3 定位把手"),
        ("Obs 1 · cuRobo 拒绝", "t=222s · #00 不可达被安全拦截 (0 步，未动)"),
        ("Obs 2 · 一步到位预抓取", "t=243s · #01 cuRobo V2 一口气飞抵 z=1.015m"),
        ("Obs 3 · 套入把手", "t=287s · #02 推进至 y=-0.141m 对准把手"),
        ("Obs 4 · 夹爪夹紧", "t=291s · #03 set_gripper 闭合 (0.98→0.24)"),
        ("Obs 5 · 第一段后拉", "t=298s · #04 直线拉至 y=-0.094m"),
        ("Obs 6 · 第二段后拉", "t=317s · #05 直线拉至 y=-0.018m"),
        ("Obs 7 · 拉开成功！", "t=326s · #06 拉至 y=+0.007m · 第183步成功"),
    ]
    kf_html = []
    for i, od in enumerate(gpu["obs_dirs"]):
        title, desc = gpu_obs_labels[i] if i < len(gpu_obs_labels) else (f"Obs {i}", "")
        ag = img_to_data_uri(od / "agentview" / "rgb.png", max_w=280)
        wr = img_to_data_uri(od / "wrist" / "rgb.png", max_w=280)
        kf_html.append(f"""
        <div class="kf-card">
          <div class="kf-head"><strong>{html.escape(title)}</strong><span>{html.escape(desc)}</span></div>
          <div class="kf-imgs">
            <figure><img src="{ag}" alt="gpu agentview {i}" /><figcaption>主视角</figcaption></figure>
            <figure><img src="{wr}" alt="gpu wrist {i}" /><figcaption>腕部视角</figcaption></figure>
          </div>
        </div>""")

    # Tool comparison rows
    all_tools = sorted(set(cpu["tools"]) | set(gpu["tools"]),
                       key=lambda k: -(cpu["tools"].get(k, 0) + gpu["tools"].get(k, 0)))
    tool_cn = {
        "mark_point": "手动点像素反投影 3D",
        "preview_move": "CPU 动作预检",
        "move_pose": "绝对位姿移动",
        "observe": "显式请求多视角观测",
        "compute": "内置 Python 几何/坐标计算 (17工具新增)",
        "geometry_query": "批量像素↔世界坐标查询 (17工具新增)",
        "move_to": "相对/目标直线移动 (17工具新增)",
        "vision_ground": "SAM 3 文本分割定位 (GPU 4090 新增)",
        "check_task": "核验任务是否成功",
        "set_gripper": "控制夹爪开合",
        "close_gripper": "闭合夹爪",
        "finish_episode": "提交结束并封存",
    }
    tool_rows = []
    for t in all_tools:
        c_cnt = cpu["tools"].get(t, 0)
        g_cnt = gpu["tools"].get(t, 0)
        hi = "highlight-row" if t in ("vision_ground", "mark_point", "compute", "geometry_query") else ""
        tool_rows.append(f"""
        <tr class="{hi}">
          <td><code>{html.escape(t)}</code></td>
          <td>{html.escape(tool_cn.get(t, ""))}</td>
          <td><strong>{c_cnt}</strong></td>
          <td><strong>{g_cnt}</strong></td>
        </tr>""")

    # GPU 7-step action detail table
    gpu_step_rows = []
    for s in gpu["steps"]:
        ts = ", ".join(f"{k}×{v}" for k, v in Counter(s["tools"]).most_common()) or "-"
        xyz = s["after_xyz"]
        if s["steps_used"] == 0:
            st_badge = f'<span class="badge warn">cuRobo 安全拦截 ({html.escape(str(s["failure_code"]))})</span>'
        elif s["action"] == "set_gripper":
            st_badge = '<span class="badge grasp">夹紧把手 (0.98→0.24)</span>'
        elif s["idx"] == len(gpu["steps"]) - 1:
            st_badge = '<span class="badge ok">触发官方成功 (第183步)</span>'
        else:
            st_badge = f'<span class="badge ok">{html.escape(s["status"])}</span>'
        gpu_step_rows.append(f"""
        <tr>
          <td><strong>#{s['idx']:02d}</strong></td>
          <td>{s['t0']:.1f}s → {s['t1']:.1f}s</td>
          <td><code>{html.escape(s['action'])}</code></td>
          <td><code>[{xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:.3f}]</code></td>
          <td>{s['before_grip']:.2f} → <strong>{s['after_grip']:.2f}</strong></td>
          <td><strong>{s['steps_used']}</strong> 步 ({s['act_s']:.2f}s)</td>
          <td><small>{html.escape(ts)}</small></td>
          <td>{st_badge}</td>
        </tr>""")

    traj_svg = build_dual_trajectory_svg(cpu["steps"], gpu["steps"])

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ORA RUA 同题对照报告 · 9 工具 CPU vs 17 工具 GPU (SAM 3 + cuRobo V2)</title>
<style>
  :root {{
    --bg:#0b1120; --card:#111a2e; --card2:#16223b; --border:#22304f;
    --text:#e2e8f0; --muted:#94a3b8; --cyan:#38bdf8; --green:#22c55e;
    --amber:#f59e0b; --purple:#a855f7; --rose:#fb7185;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:26px 20px 64px; }}
  header {{
    background:linear-gradient(135deg,#0f1f3d 0%,#152b4f 55%,#0e2d3b 100%);
    border:1px solid var(--border); border-radius:16px; padding:24px 28px; margin-bottom:22px;
  }}
  .top-row {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; }}
  h1 {{ margin:0; font-size:23px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:6px; }}
  .pill-ok {{ padding:6px 14px; border-radius:999px; font-weight:700; font-size:13px; background:rgba(34,197,94,0.16); color:#4ade80; border:1px solid rgba(34,197,94,0.4); }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-top:18px; }}
  .kpi {{ background:rgba(15,23,42,0.72); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); }}
  .kpi .val {{ font-size:21px; font-weight:700; margin-top:3px; color:#f8fafc; }}
  .kpi .delta {{ font-size:12px; color:#4ade80; font-weight:600; margin-top:2px; }}
  .kpi .delta.neutral {{ color:#7dd3fc; }}

  section {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px 22px; margin-bottom:20px; }}
  h2 {{ margin:0 0 14px; font-size:18px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:18px; }}
  .flow-wrap {{ overflow-x:auto; }}
  .flow-svg {{ width:100%; min-width:880px; height:auto; display:block; }}
  .chart-svg {{ width:100%; height:auto; display:block; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:18px; font-size:12px; color:var(--muted); margin-bottom:10px; }}
  .legend span {{ display:inline-flex; align-items:center; gap:6px; }}
  .dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}

  /* SAM3 cards */
  .sam-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:16px; }}
  .sam-card {{ background:var(--card2); border:1px solid #2b4166; border-radius:12px; padding:14px; }}
  .sam-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px; }}
  .sam-badge {{ background:rgba(56,189,248,0.18); color:#7dd3fc; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .sam-time {{ font-size:12px; color:var(--muted); }}
  .sam-prompt {{ font-size:13px; margin-bottom:10px; color:#e2e8f0; }}
  .sam-imgs {{ display:grid; grid-template-columns:1fr 1.45fr; gap:10px; align-items:start; }}
  .sam-imgs figure, .kf-imgs figure {{ margin:0; }}
  .sam-imgs img, .kf-imgs img {{ width:100%; border-radius:8px; border:1px solid #2b3c5e; display:block; }}
  .sam-imgs figcaption, .kf-imgs figcaption {{ font-size:11px; color:var(--muted); text-align:center; margin-top:4px; }}

  /* Keyframes */
  .kf-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(265px,1fr)); gap:14px; }}
  .kf-card {{ background:var(--card2); border:1px solid var(--border); border-radius:12px; padding:12px; }}
  .kf-head {{ display:flex; flex-direction:column; gap:2px; margin-bottom:8px; }}
  .kf-head strong {{ font-size:14px; }}
  .kf-head span {{ font-size:12px; color:var(--muted); }}
  .kf-imgs {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}

  /* Bars */
  .bar-group {{ margin-bottom:14px; }}
  .bar-title {{ font-size:13px; font-weight:600; margin-bottom:5px; display:flex; justify-content:space-between; }}
  .stack-bar {{ display:flex; height:22px; border-radius:8px; overflow:hidden; border:1px solid #1e293b; background:#0f172a; }}
  .seg {{ display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:700; color:#0b1120; white-space:nowrap; overflow:hidden; }}

  /* Tables */
  .tbl-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; vertical-align:middle; }}
  th {{ color:var(--muted); font-weight:600; background:#0e172a; }}
  tr.highlight-row td {{ background:rgba(56,189,248,0.08); }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:#bae6fd; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap; }}
  .badge.ok {{ background:rgba(34,197,94,0.16); color:#86efac; }}
  .badge.warn {{ background:rgba(245,158,11,0.18); color:#fcd34d; }}
  .badge.grasp {{ background:rgba(244,63,94,0.22); color:#fecdd3; }}

  .insight {{ background:rgba(56,189,248,0.08); border-left:4px solid var(--cyan); padding:14px 16px; border-radius:0 10px 10px 0; font-size:14px; }}
  .insight ul {{ margin:8px 0 0; padding-left:18px; }}
  .insight li {{ margin-bottom:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="top-row">
      <div>
        <h1>ORA RUA 同题对照可视化报告：9 工具 CPU 版 vs 17 工具 GPU 版</h1>
        <div class="sub">任务：<code>libero_goal/0</code>（打开柜子中间抽屉，seed 0） · 均使用 DeepSeek-Flash 零样本自主完成</div>
      </div>
      <div class="pill-ok">双双官方验收成功 (official_success = true)</div>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">有效机械臂动作数</div><div class="val">19 步 → 6 步</div><div class="delta">▼ 减少 68%（3.1× 更干脆）</div></div>
      <div class="kpi"><div class="lbl">底层仿真控制步数</div><div class="val">1,297 → 183 步</div><div class="delta">▼ 减少 86%（7.1× 更丝滑）</div></div>
      <div class="kpi"><div class="lbl">大模型调用轮数</div><div class="val">64 轮 → 26 轮</div><div class="delta">▼ 减少 59%</div></div>
      <div class="kpi"><div class="lbl">工具调用 / 报错次数</div><div class="val">109/14 → 25/0</div><div class="delta">▼ 减少 77% · 零报错</div></div>
      <div class="kpi"><div class="lbl">总输入 Token</div><div class="val">4.02M → 2.09M</div><div class="delta">▼ 省一半输入（缓存 93.0%）</div></div>
      <div class="kpi"><div class="lbl">机械臂运动 / 总耗时</div><div class="val">20.9s → 5.3s</div><div class="delta neutral">总墙钟 331s vs 330s（LLM 思考占 83%）</div></div>
    </div>
  </header>

  <section>
    <h2>1. 双轨执行流程图对比（一眼看懂 SAM 3 + cuRobo V2 带来的质变）</h2>
    <div class="flow-wrap">
      <svg viewBox="0 0 1120 355" class="flow-svg" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="a1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1L10 5L0 9z" fill="#f59e0b"/></marker>
          <marker id="a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1L10 5L0 9z" fill="#38bdf8"/></marker>
          <marker id="a3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1L10 5L0 9z" fill="#22c55e"/></marker>
        </defs>

        <!-- Row 1: 9-tool CPU -->
        <text x="16" y="26" fill="#fcd34d" font-size="14" font-weight="700">对照 A · 9 工具精简版（ora local · 无 SAM 3 / 无 cuRobo V2）</text>
        <rect x="16" y="38" width="210" height="104" rx="10" fill="#231c14" stroke="#f59e0b" stroke-width="1.8"/>
        <text x="121" y="64" text-anchor="middle" fill="#fde68a" font-size="13" font-weight="700">① 反复盲点像素定位</text>
        <text x="121" y="85" text-anchor="middle" fill="#cbd5e1" font-size="11">mark_point × 56 次</text>
        <text x="121" y="103" text-anchor="middle" fill="#fca5a5" font-size="11">14 次 depth_discontinuity 报错</text>
        <text x="121" y="122" text-anchor="middle" fill="#94a3b8" font-size="11">耗时 0s → 192s (占58%)</text>

        <rect x="262" y="38" width="240" height="104" rx="10" fill="#231c14" stroke="#f59e0b" stroke-width="1.8"/>
        <text x="382" y="64" text-anchor="middle" fill="#fde68a" font-size="13" font-weight="700">② 15 步试探逼近对准</text>
        <text x="382" y="85" text-anchor="middle" fill="#cbd5e1" font-size="11">Action #00 ~ #14 (move_pose × 15)</text>
        <text x="382" y="103" text-anchor="middle" fill="#94a3b8" font-size="11">每步先 preview_move 逐步挪动</text>
        <text x="382" y="122" text-anchor="middle" fill="#94a3b8" font-size="11">累计 1,187 控制步</text>

        <rect x="538" y="38" width="165" height="104" rx="10" fill="#2d1527" stroke="#fb7185" stroke-width="1.8"/>
        <text x="620" y="68" text-anchor="middle" fill="#fecdd3" font-size="13" font-weight="700">③ 闭合夹爪</text>
        <text x="620" y="90" text-anchor="middle" fill="#cbd5e1" font-size="11">Action #15 (13步)</text>
        <text x="620" y="110" text-anchor="middle" fill="#fda4af" font-size="11">开合度 0.99 → 0.22</text>

        <rect x="739" y="38" width="355" height="104" rx="10" fill="#0f2922" stroke="#22c55e" stroke-width="1.8"/>
        <text x="916" y="64" text-anchor="middle" fill="#86efac" font-size="13" font-weight="700">④ 3 步直线拉出 → 官方成功</text>
        <text x="916" y="86" text-anchor="middle" fill="#cbd5e1" font-size="11">Action #16 ~ #18 (97 步) · 共 1,297 控制步</text>
        <text x="916" y="106" text-anchor="middle" fill="#94a3b8" font-size="11">64 轮 DeepSeek · 109 次工具调用 · 总计 331.3 s</text>
        <text x="916" y="126" text-anchor="middle" fill="#4ade80" font-size="12" font-weight="700">✓ official_success = true</text>

        <line x1="226" y1="90" x2="258" y2="90" stroke="#f59e0b" stroke-width="2" marker-end="url(#a1)"/>
        <line x1="502" y1="90" x2="534" y2="90" stroke="#f59e0b" stroke-width="2" marker-end="url(#a1)"/>
        <line x1="703" y1="90" x2="735" y2="90" stroke="#22c55e" stroke-width="2" marker-end="url(#a3)"/>

        <!-- Divider -->
        <line x1="16" y1="166" x2="1094" y2="166" stroke="#22304f" stroke-dasharray="6 4"/>

        <!-- Row 2: 17-tool GPU -->
        <text x="16" y="194" fill="#7dd3fc" font-size="14" font-weight="700">对照 B · 17 工具 GPU 版（ora run --env libero · RTX 4090 上运行 SAM 3 + Contact-GraspNet + cuRobo V2）</text>
        <rect x="16" y="208" width="248" height="122" rx="10" fill="#10253f" stroke="#38bdf8" stroke-width="2.2"/>
        <text x="140" y="234" text-anchor="middle" fill="#7dd3fc" font-size="13" font-weight="700">① SAM 3 文本直接定位</text>
        <text x="140" y="255" text-anchor="middle" fill="#e2e8f0" font-size="11">vision_ground × 2 (主/腕视角)</text>
        <text x="140" y="274" text-anchor="middle" fill="#cbd5e1" font-size="11">+ geometry_query × 2 + compute</text>
        <text x="140" y="294" text-anchor="middle" fill="#86efac" font-size="11">mark_point 仅 2 次 · 0 报错！</text>
        <text x="140" y="314" text-anchor="middle" fill="#94a3b8" font-size="10">(含长思考链规划整条抓取路径)</text>

        <rect x="296" y="208" width="235" height="122" rx="10" fill="#182044" stroke="#a855f7" stroke-width="2.2"/>
        <text x="413" y="234" text-anchor="middle" fill="#d8b4fe" font-size="13" font-weight="700">② cuRobo V2 安全拦截 + 一步飞抵</text>
        <text x="413" y="255" text-anchor="middle" fill="#fcd34d" font-size="11">#00 不可达 → 0 步安全拦截！</text>
        <text x="413" y="275" text-anchor="middle" fill="#e2e8f0" font-size="11">#01 一步直飞预抓取点 (126 步)</text>
        <text x="413" y="295" text-anchor="middle" fill="#cbd5e1" font-size="11">#02 水平套入把手 (16 步)</text>
        <text x="413" y="314" text-anchor="middle" fill="#94a3b8" font-size="10">TOPP-RA/Ruckig 平滑避障轨迹</text>

        <rect x="563" y="208" width="150" height="122" rx="10" fill="#2d1527" stroke="#fb7185" stroke-width="2.2"/>
        <text x="638" y="246" text-anchor="middle" fill="#fecdd3" font-size="13" font-weight="700">③ 闭合夹爪</text>
        <text x="638" y="269" text-anchor="middle" fill="#e2e8f0" font-size="11">Action #03 (12 步)</text>
        <text x="638" y="290" text-anchor="middle" fill="#fda4af" font-size="11">开合度 0.98 → 0.24</text>

        <rect x="745" y="208" width="349" height="122" rx="10" fill="#0f2922" stroke="#22c55e" stroke-width="2.2"/>
        <text x="919" y="236" text-anchor="middle" fill="#86efac" font-size="13" font-weight="700">④ 3 步快速拉出 → 官方成功</text>
        <text x="919" y="258" text-anchor="middle" fill="#e2e8f0" font-size="11">Action #04 ~ #06 (仅 29 步) · 总计仅 183 步！</text>
        <text x="919" y="278" text-anchor="middle" fill="#cbd5e1" font-size="11">26 轮 DeepSeek · 25 次工具 · 执行仅 5.3 s</text>
        <text x="919" y="298" text-anchor="middle" fill="#94a3b8" font-size="11">总计 330.5 s（动起来后仅 ~100 s 完成！）</text>
        <text x="919" y="318" text-anchor="middle" fill="#4ade80" font-size="12" font-weight="700">✓ official_success = true</text>

        <line x1="264" y1="269" x2="292" y2="269" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#a2)"/>
        <line x1="531" y1="269" x2="559" y2="269" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#a2)"/>
        <line x1="713" y1="269" x2="741" y2="269" stroke="#22c55e" stroke-width="2.2" marker-end="url(#a3)"/>
      </svg>
    </div>
  </section>

  <section>
    <h2>2. RTX 4090 上 SAM 3（<code>vision_ground</code>）实战分割截图</h2>
    <p style="font-size:13px;color:var(--muted);margin:-6px 0 14px;">
      以下为本局中 DeepSeek 实际调用本机 RTX 4090 上 <strong>SAM 3</strong> 返回的原始分割叠加图与 Top-1 候选局部放大图（零手动点像素，直接通过自然语言定位抽屉把手）：
    </p>
    <div class="sam-grid">
      {''.join(sam3_cards)}
    </div>
  </section>

  <section>
    <h2>3. 机械臂 3D 轨迹对比（虚线 = 9 工具 19 步，实线 = 17 工具 GPU 仅 6 步）</h2>
    <div class="legend">
      <span><i class="dot" style="background:#f59e0b"></i> 9 工具 CPU 版（19 步试探，反复上下挪动）</span>
      <span><i class="dot" style="background:#38bdf8"></i> 17 工具 GPU 版（仅 6 步，cuRobo V2 一步直达 z=1.015m）</span>
    </div>
    {traj_svg}
  </section>

  <section>
    <h2>4. 17 工具 GPU 版全流程 8 帧实拍（Obs 0 → Obs 7）</h2>
    <div class="kf-grid">
      {''.join(kf_html)}
    </div>
  </section>

  <div class="grid2">
    <section>
      <h2>5. 耗时结构对比（揭示为什么总耗时都是 ~330s）</h2>
      <div class="bar-group">
        <div class="bar-title"><span>9 工具 CPU 版（总 {c_wall:.1f} s）</span><span>LLM {c_llm_s:.1f}s · 工具 {c_tool_s:.1f}s · 机械臂 {c_act_s:.1f}s</span></div>
        <div class="stack-bar">
          <div class="seg" style="width:{c_llm_s/c_wall*100:.1f}%;background:#38bdf8;">LLM {c_llm_s/c_wall*100:.0f}%</div>
          <div class="seg" style="width:{c_tool_s/c_wall*100:.1f}%;background:#a855f7;">工具</div>
          <div class="seg" style="width:{c_act_s/c_wall*100:.1f}%;background:#22c55e;">动</div>
          <div class="seg" style="width:{max(0,c_wall-c_llm_s-c_tool_s-c_act_s)/c_wall*100:.1f}%;background:#64748b;">其他</div>
        </div>
      </div>
      <div class="bar-group">
        <div class="bar-title"><span>17 工具 GPU 版（总 {g_wall:.1f} s）</span><span>LLM {g_llm_s:.1f}s · 工具 {g_tool_s:.1f}s · 机械臂 {g_act_s:.1f}s</span></div>
        <div class="stack-bar">
          <div class="seg" style="width:{g_llm_s/g_wall*100:.1f}%;background:#38bdf8;">LLM 思考 {g_llm_s/g_wall*100:.0f}% (57k 推理 token)</div>
          <div class="seg" style="width:{g_tool_s/g_wall*100:.1f}%;background:#a855f7;"></div>
          <div class="seg" style="width:{g_act_s/g_wall*100:.1f}%;background:#22c55e;"></div>
          <div class="seg" style="width:{max(0,g_wall-g_llm_s-g_tool_s-g_act_s)/g_wall*100:.1f}%;background:#64748b;"></div>
        </div>
      </div>
      <div class="insight">
        <strong>核心洞察：</strong>
        <ul>
          <li>GPU 版的<strong>物理效率提升了 4~7 倍</strong>（执行时间 `20.9s → 5.3s`，控制步数 `1,297 → 183`），但 <strong>82.6% 时间花在云端 DeepSeek 的长思考链上</strong>（开局规划阶段单轮思考最高 67 秒，输出 57k reasoning tokens）。</li>
          <li>这也直接解释了为什么 <strong>Fast-RUA</strong> 论文要专门针对 RUA 做本地小模型微调与推理加速：感知和规划工具到位后，<strong>真正的延迟瓶颈就在大模型思考本身</strong>！</li>
          <li>关于 <strong>Contact-GraspNet（<code>grasp_plan</code>）</strong>：本局服务已就绪绑定，但 DeepSeek 认为水平抽屉把手可直接用 SAM 3 + <code>compute</code> 几何算准朝向，因此未调用；在抓取不规则物体（如 <code>libero_object/0</code> 碗/瓶/盒）时会主动调用 <code>grasp_plan</code>。</li>
        </ul>
      </div>
    </section>

    <section>
      <h2>6. 工具调用频次对比</h2>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>工具名</th><th>作用说明</th><th>9 工具版</th><th>17 工具 GPU 版</th></tr></thead>
          <tbody>{''.join(tool_rows)}</tbody>
        </table>
      </div>
      <p style="font-size:12px;color:var(--muted);margin-top:10px;">
        KV-Cache 命中率：9 工具版 <strong>{c_cache:.1f}%</strong>（未命中输入 {int(cw['uncached_input_tokens']):,}） vs 17 工具 GPU 版 <strong>{g_cache:.1f}%</strong>（未命中输入 {int(gw['uncached_input_tokens']):,}）。
      </p>
    </section>
  </div>

  <section>
    <h2>7. 17 工具 GPU 版全部 7 个动作指令明细（含 #00 cuRobo 安全拦截）</h2>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>步序</th><th>时间窗</th><th>动作</th><th>执行后 TCP (m)</th><th>夹爪</th><th>控制步 / 耗时</th><th>本步前工具调用</th><th>执行状态</th></tr>
        </thead>
        <tbody>{''.join(gpu_step_rows)}</tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build side-by-side HTML comparison report for 9-tool vs 17-tool ORA runs.")
    parser.add_argument("--cpu-run", type=Path, required=True)
    parser.add_argument("--gpu-run", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    cpu = parse_run(args.cpu_run)
    gpu = parse_run(args.gpu_run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(cpu, gpu), encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
