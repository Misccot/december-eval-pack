#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from december_protocol import MAX_TOKENS_DEFAULT, extract_december_answer, score_objective, system_prompt
from model_call import answer_question

_ROOT = Path(__file__).resolve().parent
_OBJECTIVE = frozenset({"single_choice", "multiple_choice", "true_false", "fill_in_blank"})


def load_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def user_text(rec: dict[str, Any]) -> str:
    lines: list[str] = []
    if rec.get("stem"):
        lines.append(str(rec["stem"]).strip())
    for opt in rec.get("options") or []:
        if not isinstance(opt, dict):
            continue
        key = str(opt.get("key") or "").strip()
        content = str(opt.get("content") or "").strip()
        if content:
            lines.append(f"{key}. {content}" if key else content)
    return "\n".join(lines).strip()


def snapshot(rec: dict[str, Any]) -> dict[str, Any]:
    keys = [str(o["key"]) for o in (rec.get("options") or []) if isinstance(o, dict) and o.get("key")]
    return {"type": rec["type"], "reference_answer": rec.get("reference_answer") or "", "option_keys": keys}




async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(_ROOT / "questions.jsonl"))
    p.add_argument("--output-dir", default=str(_ROOT / "out"))
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS_DEFAULT)
    p.add_argument("--timeout", type=float, default=600.0)
    args = p.parse_args()
    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(in_path)
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout)) as client:
        for i, rec in enumerate(questions, 1):
            system = system_prompt(rec["type"])
            user = user_text(rec)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                content, meta = await answer_question(
                    client,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    platform_model_id=args.model,
                    upstream_model=args.model,
                    messages=messages,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                )
                err = None
            except Exception as exc:  # noqa: BLE001
                content, meta, err = "", {}, str(exc)
            parsed, explanation = extract_december_answer(content)
            is_correct, score_detail = (None, None)
            if rec["type"] in _OBJECTIVE and err is None:
                is_correct, score_detail = score_objective(snapshot(rec), parsed)
            results.append({
                "id": rec["id"],
                "project": rec.get("project"),
                "subject": rec.get("subject"),
                "type": rec["type"],
                "reference_answer": rec.get("reference_answer"),
                "system_prompt": system,
                "user_prompt": user,
                "model": args.model,
                "raw_content": content,
                "parsed_answer": parsed,
                "parsed_explanation": explanation,
                "is_correct": is_correct,
                "score_detail": score_detail,
                "error": err,
                "meta": meta,
            })
            print(f"[{i}/{len(questions)}] {rec['type']} ok={err is None}")
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    detail = out_dir / f"results_{ts}.jsonl"
    with detail.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    sc = [r for r in results if r["type"] == "single_choice" and r["is_correct"] is not None]
    tf = [r for r in results if r["type"] == "true_false" and r["is_correct"] is not None]
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "generated_at": ts,
        "accuracy": {
            "single_choice": sum(1 for r in sc if r["is_correct"]) / len(sc) if sc else None,
            "true_false": sum(1 for r in tf if r["is_correct"]) / len(tf) if tf else None,
        },
        "results_file": detail.name,
    }
    (out_dir / f"summary_{ts}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())