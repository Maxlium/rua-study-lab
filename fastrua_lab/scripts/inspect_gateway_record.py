#!/usr/bin/env python3
"""Pretty-print Fast-RUA local_gateway captured JSON files (request.json, response.json, result.json).

Usage:
  python3 scripts/inspect_gateway_record.py                          # latest run, turn 00000 (full)
  python3 scripts/inspect_gateway_record.py 00002                    # latest run, turn 00002
  python3 scripts/inspect_gateway_record.py --no-system 00000        # fold the 27KB system prompt
  python3 scripts/inspect_gateway_record.py /path/to/00000           # explicit folder
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

DEFAULT_OUT_ROOT = Path("/data/maxlium/RUA_test/.fast_rua_state/outputs")


def find_latest_gateway_dir() -> Path:
    candidates = sorted(DEFAULT_OUT_ROOT.glob("eval_libero_*/server_logs/gateway_records"))
    if not candidates:
        raise SystemExit(f"未找到 gateway_records 目录: {DEFAULT_OUT_ROOT}")
    return candidates[-1]


def summarize_data_url(url: str) -> str:
    if not url.startswith("data:image/"):
        return url
    header, _, b64 = url.partition(",")
    kb = len(b64) * 3 / 4 / 1024
    dim = ""
    if Image is not None:
        try:
            raw = base64.b64decode(b64)
            with Image.open(io.BytesIO(raw)) as im:
                dim = f", {im.width}x{im.height} {im.format}"
        except Exception:
            pass
    return f"<{header} | base64 已折叠: {len(b64)} 字符 ≈ {kb:.1f} KB{dim}>"


def sanitize_request(req: dict, *, keep_base64: bool = False, fold_system: bool = False) -> dict:
    out = json.loads(json.dumps(req))
    for msg in out.get("messages", []):
        if fold_system and msg.get("role") == "system" and isinstance(msg.get("content"), str):
            text = msg["content"]
            lines = text.splitlines()
            msg["content"] = (
                f"<system prompt 已折叠: 共 {len(lines)} 行 / {len(text)} 字符; "
                "去掉 --no-system 可看全文>"
            )
            continue
        content = msg.get("content")
        if not keep_base64 and isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img = part.get("image_url")
                    if isinstance(img, dict) and isinstance(img.get("url"), str):
                        img["url"] = summarize_data_url(img["url"])
    return out


def hr(title: str) -> None:
    print("\n" + "=" * 88)
    print(f"  {title}")
    print("=" * 88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", nargs="?", default="00000", help="Turn 编号(如 00000) 或完整目录路径")
    ap.add_argument("--no-system", action="store_true", help="折叠超长的 system prompt")
    ap.add_argument("--keep-base64", action="store_true", help="不折叠图片 base64 字符串")
    args = ap.parse_args()

    p = Path(args.target)
    if p.is_dir():
        turn_dir = p
    else:
        turn_dir = find_latest_gateway_dir() / args.target
    if not turn_dir.is_dir():
        raise SystemExit(f"目录不存在: {turn_dir}")

    print(f"查看目录: {turn_dir}")

    # 1. request.json
    req_path = turn_dir / "request.json"
    req = json.loads(req_path.read_text(encoding="utf-8"))
    hr(f"1/3  request.json  (原始大小: {req_path.stat().st_size:,} bytes)")
    sanitized = sanitize_request(req, keep_base64=args.keep_base64, fold_system=args.no_system)

    # 先打印顶层非 messages 字段 + tools，方便一眼看到所有超参
    meta = {k: v for k, v in sanitized.items() if k != "messages"}
    print("--- [A] 顶层超参 & tools 定义 ---")
    print(json.dumps(meta, indent=2, ensure_ascii=False))

    print("\n--- [B] messages 对话内容 (已将换行符还原为真实多行文本，便于阅读) ---")
    for i, msg in enumerate(sanitized.get("messages", [])):
        role = msg.get("role")
        print(f"\n>>> messages[{i}]  role = {role!r}")
        content = msg.get("content")
        if isinstance(content, str):
            print(content)
        elif isinstance(content, list):
            for j, part in enumerate(content):
                ptype = part.get("type")
                if ptype == "text":
                    print(f"  [part {j} | text]:\n{part['text']}")
                elif ptype == "image_url":
                    print(f"  [part {j} | image_url]: {part['image_url']['url']}")
                else:
                    print(f"  [part {j} | {ptype}]: {json.dumps(part, ensure_ascii=False)}")
        else:
            print(json.dumps(msg, indent=2, ensure_ascii=False))

    # 2. response.json
    resp_path = turn_dir / "response.json"
    resp = json.loads(resp_path.read_text(encoding="utf-8"))
    hr(f"2/3  response.json  (原始大小: {resp_path.stat().st_size:,} bytes)")
    print(json.dumps(resp, indent=2, ensure_ascii=False))
    # 顺便把 tool_calls 里转义的 Python 代码还原成可读多行代码
    for ch in resp.get("choices", []):
        for tc in (ch.get("message") or {}).get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                fn_args = json.loads(fn.get("arguments", "{}"))
            except Exception:
                fn_args = {}
            if "code" in fn_args:
                print("\n--- [展开可读版] response.json -> tool_calls[0].function.arguments.code ---")
                print(fn_args["code"])

    # 3. result.json
    res_path = turn_dir / "result.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    hr(f"3/3  result.json  (原始大小: {res_path.stat().st_size:,} bytes)")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
