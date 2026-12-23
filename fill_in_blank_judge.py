from __future__ import annotations

import json
import re
from typing import Any

import httpx

from fill_in_blank_score import blank_answers_equivalent, split_fill_in_parts
from model_call import chat_completions

_FILL_IN_BLANK_SYSTEM_PROMPT = (
    "你是材料科学填空题的严格阅卷官。你只输出一个合法 JSON 对象，"
    "禁止任何 markdown 围栏或多余文字。\n\n"
    "【评分规则，必须严格遵守】\n"
    "1. reference.blanks 由程序按分号（; 或 ；）预切，**每空 1 分**。"
    "不得增删、合并、重排空位；total_count 必须等于 blanks 条数。\n"
    "2. 计分：每空 points 只能是 0 或 1；points_total = 各空之和。\n"
    "3. 模型 answer 通常也用分号分隔各空；须按空位顺序提取对应内容再比对。\n"
    "4. 判分标准：数值容差相对 ≤2% 或绝对 ≤0.05；术语语义一致；简写/全称等价。\n"
    "5. has_image=true 的空位一律 points=0。\n\n"
    "【输出 JSON】\n"
    '{"subs":[{"idx":1,"part":1,"type":"numeric|term|mixed","points":0|1,"reason":"一句话"}],'
    '"points_total":0,"total_count":0}\n'
)

_IMAGE_PATTERNS = (
    re.compile(r"!\[.*?\]\([^)]+\)"),
    re.compile(r"\[图片\s*#\d+\]"),
)


def _has_image(text: str) -> bool:
    return any(p.search(text or "") for p in _IMAGE_PATTERNS)


def build_grade_parts(reference_answer: str) -> list[dict[str, Any]]:
    blanks = split_fill_in_parts(reference_answer)
    return [
        {
            "idx": i,
            "part": 1,
            "text": blank,
            "has_image": _has_image(blank),
        }
        for i, blank in enumerate(blanks, 1)
    ]


def _extract_json_obj(content: str) -> dict[str, Any] | None:
    s = (content or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _split_model_blanks(model_answer: str, n: int) -> list[str]:
    parts = split_fill_in_parts(model_answer)
    if len(parts) == n:
        return parts
    if n == 1:
        return [(model_answer or "").strip()]
    return parts


async def score_fill_in_blank_llm(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    judge_model: str,
    reference_answer: str,
    model_answer: str,
    judge_max_tokens: int,
) -> tuple[float | None, dict[str, Any] | None]:
    grade_parts = build_grade_parts(reference_answer)
    if not grade_parts:
        return None, None
    ref_payload = {
        "blanks": [
            {"idx": g["idx"], "text": g["text"], "has_image": g["has_image"]}
            for g in grade_parts
        ]
    }
    user_content = (
        f"【标准答案（按分号预切空位）】\n{json.dumps(ref_payload, ensure_ascii=False)}\n\n"
        f"【模型作答】\n{(model_answer or '').strip() or '（空）'}"
    )
    body = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": _FILL_IN_BLANK_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": judge_max_tokens,
    }
    text, _ = await chat_completions(client, base_url=base_url, api_key=api_key, payload=body)
    parsed = _extract_json_obj(text)
    judged: dict[tuple[int, int], dict[str, Any]] = {}
    if parsed and isinstance(parsed.get("subs"), list):
        for item in parsed["subs"]:
            if isinstance(item, dict) and isinstance(item.get("idx"), int):
                judged[(item["idx"], 1)] = item
    out_subs: list[dict[str, Any]] = []
    points_total = 0.0
    model_blanks = _split_model_blanks(model_answer, len(grade_parts))
    for gp in grade_parts:
        j = judged.get((gp["idx"], 1), {})
        if gp["has_image"]:
            pts = 0.0
            reason = "该空含图片，按规则判错"
        else:
            try:
                pts = 1.0 if float(j.get("points") or 0) >= 0.5 else 0.0
            except (TypeError, ValueError):
                pts = 0.0
            reason = str(j.get("reason") or "")
            if pts < 1.0:
                idx = gp["idx"]
                if 1 <= idx <= len(model_blanks):
                    ok, det = blank_answers_equivalent(gp["text"], model_blanks[idx - 1])
                    if ok:
                        pts = 1.0
                        reason = det or reason
        points_total += pts
        out_subs.append({"idx": gp["idx"], "points": pts, "reason": reason})
    denom = len(grade_parts)
    score = round(points_total / denom, 4) if denom else None
    detail = {
        "kind": "fill_in_blank_llm",
        "score": score,
        "points": points_total,
        "max_points": float(denom),
        "subs": out_subs,
        "judge_model": judge_model,
    }
    is_correct = None if score is None else (score >= 1.0 if score in (0.0, 1.0) else None)
    if score is not None:
        if score >= 1.0:
            is_correct = True
        elif score <= 0.0:
            is_correct = False
    return is_correct, detail