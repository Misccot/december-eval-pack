#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from december_protocol import extract_december_answer, score_objective, system_prompt
from fill_in_blank_judge import score_fill_in_blank_llm
from model_call import answer_question, safe_result_basename
from question_build import build_december_user, build_user_message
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
from summarize_results import summarize_files

_ROOT = Path(__file__).resolve().parent
_OBJECTIVE_RULE = frozenset({"single_choice", "multiple_choice", "true_false"})


def load_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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
    pack_root: Path,
    auto_approve: bool,
    judge_max_tokens: int,
) -> dict[str, Any] | None:
    qid = rec["id"]
    path = rubric_path(out_dir, qid)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    qt, image_urls, attachments = build_december_user(rec, pack_root=pack_root)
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
            "attachments": attachments,
        },
        temperature=0.1,
        max_tokens=judge_max_tokens,
        parse=validate_check,
        image_urls=image_urls,
    )
    if check.get("status") != "PASS":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"status": "blocked", "check": check}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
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
            "attachments": attachments,
            "question_analysis": check,
        },
        temperature=0.1,
        max_tokens=judge_max_tokens,
        parse=validate_rubric,
        image_urls=image_urls,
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
    pack_root: Path,
) -> dict[str, Any]:
    qt, image_urls, attachments = build_december_user(rec, pack_root=pack_root)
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
            "question_text": qt,
            "reference_answer": rec.get("reference_answer") or "",
            "attachments": attachments,
            "rubric_version": rubric.get("rubric_version") or "draft-1",
            "rubric_text": rubric_text,
            "scoring_points": filled_points(points, rubric_text),
            "model_answer": {"model_id": model_id, "content": model_answer},
        },
        temperature=0.0,
        max_tokens=judge_max_tokens,
        parse=lambda raw: validate_judge(raw, point_ids),
        image_urls=image_urls,
    )
    stored = []
    for row in judged["point_results"]:
        stored.append({**row, "ai_score": int(row["score"])})
    ai_total, ai_max = weighted_total(points, stored)
    return {"ai_total": ai_total, "ai_max": ai_max, "point_results": stored, "rubric_issues": judged.get("rubric_issues") or []}


async def main() -> None:
    p = argparse.ArgumentParser(description="12月评测开源流程：按题轮番，全局并发24，对齐平台答题/多模态/简答/填空LLM裁决")
    p.add_argument("--config", default=str(_ROOT / "models.example.yaml"))
    p.add_argument("--input", default=str(_ROOT / "demo_questions.jsonl"))
    p.add_argument("--output-dir", default=str(_ROOT / "out"))
    p.add_argument("--pack-root", default=str(_ROOT))
    p.add_argument("--auto-approve-rubric", action="store_true", default=True)
    p.add_argument("--no-auto-approve-rubric", action="store_false", dest="auto_approve_rubric")
    args = p.parse_args()
    cfg = load_config(Path(args.config))
    questions = load_questions(Path(args.input))
    out_dir = Path(args.output_dir)
    pack_root = Path(args.pack_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    concurrency = int(cfg.get("concurrency") or 24)
    max_tokens = int(cfg.get("max_tokens") or 16384)
    reasoning_effort = str(cfg.get("reasoning_effort") or "medium")
    judge = cfg.get("judge") or {}
    judge_max_tokens = int(cfg.get("judge_max_tokens") or max_tokens)
    models = cfg.get("answer_models") or []
    sem = asyncio.Semaphore(concurrency)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rubric_cache: dict[str, dict[str, Any] | None] = {}
    rubric_locks: dict[str, asyncio.Lock] = {}
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    async def get_rubric(rec: dict[str, Any]) -> dict[str, Any] | None:
        rid = rec["id"]
        if rid not in rubric_locks:
            rubric_locks[rid] = asyncio.Lock()
        async with rubric_locks[rid]:
            if rid not in rubric_cache:
                rubric_cache[rid] = await ensure_rubric(
                    client,
                    rec=rec,
                    judge=judge,
                    out_dir=out_dir,
                    pack_root=pack_root,
                    auto_approve=args.auto_approve_rubric,
                    judge_max_tokens=judge_max_tokens,
                )
            return rubric_cache[rid]

    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:

        async def answer_model_on_question(rec: dict[str, Any], model_cfg: dict[str, Any]) -> None:
            async with sem:
                platform_id = str(model_cfg["id"])
                upstream = str(model_cfg.get("upstream") or platform_id)
                base_url = model_cfg["base_url"]
                api_key = resolve_secret(str(model_cfg.get("api_key") or "EMPTY"))
                supports_images = bool(model_cfg.get("supports_images", True))
                model_max_tokens = (
                    int(model_cfg["max_tokens"]) if model_cfg.get("max_tokens") is not None else max_tokens
                )
                model_effort = (
                    str(model_cfg["reasoning_effort"])
                    if model_cfg.get("reasoning_effort") is not None
                    else reasoning_effort
                )
                model_temperature = (
                    float(model_cfg["temperature"]) if model_cfg.get("temperature") is not None else None
                )
                model_top_p = float(model_cfg["top_p"]) if model_cfg.get("top_p") is not None else None
                user_text, image_urls, _ = build_december_user(
                    rec, pack_root=pack_root, include_images=supports_images
                )
                messages = [
                    {"role": "system", "content": system_prompt(rec["type"])},
                    {"role": "user", "content": build_user_message(user_text, image_urls)},
                ]
                row: dict[str, Any] = {"id": rec["id"], "type": rec["type"], "model": platform_id}
                try:
                    content, meta = await answer_question(
                        client,
                        base_url=base_url,
                        api_key=api_key,
                        platform_model_id=platform_id,
                        upstream_model=upstream,
                        messages=messages,
                        max_tokens=model_max_tokens,
                        reasoning_effort=model_effort,
                        temperature=model_temperature,
                        top_p=model_top_p,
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
                qtype = rec["type"]
                if row["error"] is None and qtype in _OBJECTIVE_RULE:
                    ok, detail = score_objective(snapshot(rec), parsed)
                    row["is_correct"] = ok
                    row["score_detail"] = detail
                elif row["error"] is None and qtype == "fill_in_blank":
                    ok, detail = await score_fill_in_blank_llm(
                        client,
                        base_url=judge["base_url"],
                        api_key=resolve_secret(str(judge.get("api_key") or "EMPTY")),
                        judge_model=judge["model"],
                        reference_answer=rec.get("reference_answer") or "",
                        model_answer=parsed or "",
                        judge_max_tokens=judge_max_tokens,
                    )
                    row["is_correct"] = ok
                    row["score_detail"] = detail
                elif row["error"] is None and qtype == "short_answer":
                    rubric = await get_rubric(rec)
                    if rubric is None or rubric.get("status") == "blocked":
                        row["short_eval"] = {"status": "skipped", "reason": "question_check_failed"}
                    elif not rubric.get("human_approved"):
                        row["short_eval"] = {"status": "skipped", "reason": "rubric_not_approved"}
                    else:
                        try:
                            judged = await judge_short_answer(
                                client,
                                rec=rec,
                                rubric=rubric,
                                model_answer=(row.get("raw_content") or "").strip(),
                                model_id=platform_id,
                                judge=judge,
                                judge_max_tokens=judge_max_tokens,
                                pack_root=pack_root,
                            )
                            row["short_eval"] = {"status": "done", **judged}
                        except Exception as exc:  # noqa: BLE001
                            row["short_eval"] = {"status": "error", "error": str(exc)}
                by_model[platform_id].append(row)

        for index, rec in enumerate(questions, 1):
            print(f"[题 {index}/{len(questions)}] {rec['id']} {rec['type']}")
            await asyncio.gather(*(answer_model_on_question(rec, m) for m in models))

    written_files: list[Path] = []
    for model_cfg in models:
        mid = str(model_cfg["id"])
        rows = sorted(by_model[mid], key=lambda r: r["id"])
        detail = out_dir / f"results_{safe_result_basename(mid)}_{ts}.jsonl"
        with detail.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        written_files.append(detail)
        print(f"wrote {detail}")

    if written_files:
        _, md = summarize_files(
            written_files,
            questions_path=Path(args.input),
            output_md=out_dir / f"summary_{ts}.md",
            output_json=out_dir / f"summary_{ts}.json",
        )
        print(md)


if __name__ == "__main__":
    asyncio.run(main())