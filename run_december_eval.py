#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from december_protocol import extract_december_answer, score_objective, system_prompt
from model_call import answer_question
from short_answer_pipeline import (
    AGENT1,
    AGENT2,
    AGENT3,
    filled_points,
    json_agent_call,
    rubric_prose,
    validate_check,
    validate_judge,
    validate_rubric,
    weighted_total,
)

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


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_secret(value: str) -> str:
    if value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1], "")
    return value


def rubric_path(out_dir: Path, question_id: str) -> Path:
    return out_dir / "rubrics" / f"{question_id}.json"


async def ensure_rubric(
    client: httpx.AsyncClient,
    *,
    rec: dict[str, Any],
    judge: dict[str, Any],
    out_dir: Path,
    auto_approve: bool,
    judge_max_tokens: int,
) -> dict[str, Any] | None:
    qid = rec["id"]
    path = rubric_path(out_dir, qid)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    qt = user_text(rec)
    check = await json_agent_call(
        client,
        base_url=judge["base_url"],
        api_key=resolve_secret(str(judge.get("api_key") or "EMPTY")),
        judge_model=judge["model"],
        system=AGENT1,
        payload={
            "question_id": qid,
            "question_text": qt,
            "reference_answer": rec.get("reference_answer") or "",
            "attachments": [],
        },
        temperature=0.1,
        max_tokens=judge_max_tokens,
        parse=validate_check,
    )
    if check.get("status") != "PASS":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": "blocked", "check": check}, ensure_ascii=False, indent=2), encoding="utf-8")
        return None
    rubric = await json_agent_call(
        client,
        base_url=judge["base_url"],
        api_key=resolve_secret(str(judge.get("api_key") or "EMPTY")),
        judge_model=judge["model"],
        system=AGENT2,
        payload={
            "question_id": qid,
            "question": qt,
            "reference_answer": rec.get("reference_answer") or "",
            "attachments": [],
            "question_analysis": check,
        },
        temperature=0.1,
        max_tokens=judge_max_tokens,
        parse=validate_rubric,
    )
    rubric["human_approved"] = bool(auto_approve)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rubric, ensure_ascii=False, indent=2), encoding="utf-8")
    return rubric


async def judge_short_answer(
    client: httpx.AsyncClient,
    *,
    rec: dict[str, Any],
    rubric: dict[str, Any],
    model_answer: str,
    model_id: str,
    judge: dict[str, Any],
    judge_max_tokens: int,
) -> dict[str, Any]:
    points = list(rubric.get("scoring_points") or [])
    rubric_text = rubric.get("rubric_text") or rubric_prose(points, float(rubric.get("total_score") or len(points)))
    point_ids = [p["point_id"] for p in points]
    judged = await json_agent_call(
        client,
        base_url=judge["base_url"],
        api_key=resolve_secret(str(judge.get("api_key") or "EMPTY")),
        judge_model=judge["model"],
        system=AGENT3,
        payload={
            "question_id": rec["id"],
            "question_text": user_text(rec),
            "reference_answer": rec.get("reference_answer") or "",
            "attachments": [],
            "rubric_version": rubric.get("rubric_version") or "draft-1",
            "rubric_text": rubric_text,
            "scoring_points": filled_points(points, rubric_text),
            "model_answer": {"model_id": model_id, "content": model_answer},
        },
        temperature=0.0,
        max_tokens=judge_max_tokens,
        parse=lambda raw: validate_judge(raw, point_ids),
    )
    stored = []
    for row in judged["point_results"]:
        stored.append({**row, "ai_score": row["score"]})
    ai_total, ai_max = weighted_total(points, stored)
    return {"ai_total": ai_total, "ai_max": ai_max, "point_results": stored, "rubric_issues": judged.get("rubric_issues") or []}


async def run_one_model(
    client: httpx.AsyncClient,
    *,
    model_cfg: dict[str, Any],
    questions: list[dict[str, Any]],
    out_dir: Path,
    concurrency: int,
    max_tokens: int,
    reasoning_effort: str,
    judge: dict[str, Any],
    judge_max_tokens: int,
    auto_approve_rubric: bool,
) -> list[dict[str, Any]]:
    platform_id = str(model_cfg["id"])
    upstream = str(model_cfg.get("upstream") or platform_id)
    base_url = model_cfg["base_url"]
    api_key = resolve_secret(str(model_cfg.get("api_key") or "EMPTY"))
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = []

    async def answer_one(rec: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            system = system_prompt(rec["type"])
            user = user_text(rec)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            row: dict[str, Any] = {"id": rec["id"], "type": rec["type"], "model": platform_id}
            try:
                content, meta = await answer_question(
                    client,
                    base_url=base_url,
                    api_key=api_key,
                    platform_model_id=platform_id,
                    upstream_model=upstream,
                    messages=messages,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
                row["raw_content"] = content
                row["meta"] = meta
                row["error"] = None
            except Exception as exc:  # noqa: BLE001
                row["raw_content"] = ""
                row["meta"] = {}
                row["error"] = str(exc)
            parsed, explanation = extract_december_answer(row.get("raw_content") or "")
            row["parsed_answer"] = parsed
            row["parsed_explanation"] = explanation
            if rec["type"] in _OBJECTIVE and row["error"] is None:
                ok, detail = score_objective(snapshot(rec), parsed)
                row["is_correct"] = ok
                row["score_detail"] = detail
            return row

    answer_rows = await asyncio.gather(*(answer_one(q) for q in questions))
    by_id = {r["id"]: r for r in answer_rows}

    for rec in questions:
        row = by_id[rec["id"]]
        if rec["type"] != "short_answer" or row.get("error"):
            results.append(row)
            continue
        rubric = await ensure_rubric(
            client,
            rec=rec,
            judge=judge,
            out_dir=out_dir,
            auto_approve=auto_approve_rubric,
            judge_max_tokens=judge_max_tokens,
        )
        if rubric is None or rubric.get("status") == "blocked":
            row["short_eval"] = {"status": "skipped", "reason": "question_check_failed"}
            results.append(row)
            continue
        if not rubric.get("human_approved"):
            row["short_eval"] = {"status": "skipped", "reason": "rubric_not_approved"}
            results.append(row)
            continue
        content = (row.get("raw_content") or "").strip()
        try:
            judged = await judge_short_answer(
                client,
                rec=rec,
                rubric=rubric,
                model_answer=content,
                model_id=platform_id,
                judge=judge,
                judge_max_tokens=judge_max_tokens,
            )
            row["short_eval"] = {"status": "done", **judged}
        except Exception as exc:  # noqa: BLE001
            row["short_eval"] = {"status": "error", "error": str(exc)}
        results.append(row)

    return results


async def main() -> None:
    p = argparse.ArgumentParser(description="12月评测开源流程：按模型串行，题内并发，无真实题库")
    p.add_argument("--config", default=str(_ROOT / "models.example.yaml"))
    p.add_argument("--input", default=str(_ROOT / "demo_questions.jsonl"))
    p.add_argument("--output-dir", default=str(_ROOT / "out"))
    p.add_argument("--auto-approve-rubric", action="store_true", default=True)
    p.add_argument("--no-auto-approve-rubric", action="store_false", dest="auto_approve_rubric")
    args = p.parse_args()
    cfg = load_config(Path(args.config))
    questions = load_questions(Path(args.input))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    concurrency = int(cfg.get("concurrency") or 24)
    max_tokens = int(cfg.get("max_tokens") or 16348)
    reasoning_effort = str(cfg.get("reasoning_effort") or "medium")
    judge = cfg.get("judge") or {}
    judge_max_tokens = int(cfg.get("judge_max_tokens") or max_tokens)
    models = cfg.get("answer_models") or []
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
        for model_cfg in models:
            mid = model_cfg.get("id")
            print(f"=== model {mid} ===")
            rows = await run_one_model(
                client,
                model_cfg=model_cfg,
                questions=questions,
                out_dir=out_dir,
                concurrency=concurrency,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                judge=judge,
                judge_max_tokens=judge_max_tokens,
                auto_approve_rubric=args.auto_approve_rubric,
            )
            detail = out_dir / f"results_{mid}_{ts}.jsonl"
            with detail.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            print(f"wrote {detail}")


if __name__ == "__main__":
    asyncio.run(main())